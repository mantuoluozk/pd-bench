"""Single-command CLI for pd-bench: `pd-bench -c config.yaml`."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
from pathlib import Path
from typing import List, Optional

import aiohttp

from .calculator import compute_sizing, load_csv_rows
from .config import BenchConfig, list_scenarios, load_config
from .metrics import MetricsDelta, run_preflight
from .payloads import PayloadBuilder
from .report import (
    append_summary_csv,
    format_step_line,
    load_raw_jsonl,
    load_step_meta,
    plot_role_rows,
    print_sizing_console,
    write_raw_jsonl,
    write_sizing_report,
    write_step_meta,
)
from .runner import (
    derive_rps_sweep,
    run_closed_loop_step,
    run_p_step,
    warmup_prefix_cache,
)
from .stats import aggregate_step


def _timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _scenario_root(cfg: BenchConfig) -> Path:
    return Path(cfg.output_dir) / cfg.scenario_name


def _find_latest_csv(cfg: BenchConfig, role: str) -> Optional[Path]:
    sc_root = _scenario_root(cfg)
    if sc_root.exists():
        matches = sorted(sc_root.glob(f"{role}-*/{role}.csv"))
        if matches:
            return matches[-1]
    root = Path(cfg.output_dir)
    if root.exists():
        matches = sorted(root.glob(f"{role}-*/{role}.csv"))
        if matches:
            return matches[-1]
    return None


def _print_scenarios(config_path: str) -> int:
    items = list_scenarios(config_path)
    print(f"{'Name':<26} {'Mode':<8} {'In/Out':<16} {'P-hit/D-feed':<15} {'SLA'}")
    print("-" * 96)
    for sc in items:
        io_str = "dataset" if sc.dataset_path else f"{sc.input_len}/{sc.output_len}"
        hit_str = f"{sc.p_cache_hit:.0%} / {sc.d_feed_cache_hit:.0%}" if sc.mode == "pd" else f"{sc.p_cache_hit:.0%}"
        sla_parts = []
        if sc.sla.ttft_ms:
            sla_parts.append("TTFT " + ",".join(f"{k}<={v:g}ms" for k, v in sc.sla.ttft_ms.items()))
        if sc.sla.tpot_ms:
            sla_parts.append("TPOT " + ",".join(f"{k}<={v:g}ms" for k, v in sc.sla.tpot_ms.items()))
        print(f"{sc.name:<26} {sc.mode:<8} {io_str:<16} {hit_str:<15} {' | '.join(sla_parts) or '-'}")
    return 0


async def _run_check(session: aiohttp.ClientSession, cfg: BenchConfig, role: str) -> tuple[bool, Optional[str], Optional[int], Optional[dict]]:
    pf = await run_preflight(session, cfg, role=role)
    print(f"\n=== Preflight [{cfg.scenario_name} | role={role}] ===")
    print(f"Router: {cfg.endpoints.router} | Model: {pf.model_id or '(auto)'}")
    print(f"Cache : p_cache_hit={cfg.workload.p_cache_hit:.0%}, d_feed_cache_hit={cfg.workload.d_feed_cache_hit:.0%}")
    for w in pf.warnings:
        print(f"  [WARN] {w}")
    for e in pf.errors:
        print(f"  [ERROR] {e}")
    info = pf.p_info if role in ("p", "single") else pf.d_info
    max_run = info.get("max_running_requests") if isinstance(info, dict) and isinstance(info.get("max_running_requests"), int) else None
    return pf.ok, (cfg.workload.model or pf.model_id), max_run, pf.p_info


async def _run_p_stage(
    session: aiohttp.ClientSession,
    cfg: BenchConfig,
    model_id: Optional[str],
    server_max_running: Optional[int],
) -> Optional[Path]:
    run_dir = _scenario_root(cfg) / f"p-{_timestamp()}"
    raw_dir = run_dir / "raw"
    charts_dir = run_dir / "charts"
    csv_path = run_dir / "p.csv"

    builder = PayloadBuilder(cfg.workload, role="p")
    align_warn = builder.alignment_warning()
    if align_warn:
        print(f"[WARN] {align_warn}")

    ok, msg = await warmup_prefix_cache(session, cfg, builder, model_id=model_id)
    print(f"[WARMUP] {msg}")
    if not ok:
        print("[ERROR] Warmup failed; aborting P benchmark.")
        return None

    req_offset = 0
    rps_list = cfg.sweep.p.rps
    if not rps_list:
        print(f"\n=== Stage 1: P Concurrency Probe ({cfg.sweep.p.probe_concurrency}) ===")
        probe_qps: List[float] = []
        for conc in cfg.sweep.p.probe_concurrency:
            probe_reqs = max(conc * cfg.sweep.p.probe_requests_factor, conc)
            print(f"--> Probing P concurrency={conc} ({probe_reqs} reqs) ...")
            summary, recs, _ = await run_closed_loop_step(
                session, cfg, builder,
                target_concurrency=conc,
                req_offset=req_offset,
                role="p",
                model_id=model_id,
                server_max_running=server_max_running,
                num_requests_override=probe_reqs,
                label_override=f"P-probe conc={conc}",
                trim_warmup_frac_override=0.0,
            )
            req_offset += len(recs) + 1
            print(f"    conc={conc} -> qps={summary.qps:.2f}, in_tps={summary.input_throughput:.0f}, ttft_mean={summary.ttft_mean:.0f}ms, ttft_p90={summary.ttft_p90:.0f}ms")
            if summary.successful_requests > 0:
                probe_qps.append(summary.qps)
        rps_list = derive_rps_sweep(probe_qps, points=cfg.sweep.p.rps_points)
        print(f"--> Derived Stage-2 RPS list from peak QPS {max(probe_qps, default=0.0):.2f}: {rps_list}")

    print(f"\n=== Stage 2: P RPS Baseline Sweep ({rps_list}) ===")
    for rps in rps_list:
        raw_path = raw_dir / f"p_rps{rps:g}.jsonl"
        print(f"\n--> P step: target_rps={rps:g}")
        summary, records, delta = await run_p_step(
            session, cfg, builder,
            target_rps=rps,
            req_offset=req_offset,
            model_id=model_id,
            server_max_running=server_max_running,
            raw_path=str(raw_path),
        )
        req_offset += len(records) + 1
        write_raw_jsonl(raw_path, records)
        write_step_meta(raw_path, delta, server_max_running, None, builder.effective_hit_rate)
        append_summary_csv(csv_path, summary)
        print(format_step_line(summary))
        if cfg.sweep.p.cooldown_s > 0:
            await asyncio.sleep(cfg.sweep.p.cooldown_s)

    rows = load_csv_rows(csv_path)
    plots = plot_role_rows(rows, "p", cfg, charts_dir)
    print(f"\nSaved P CSV: {csv_path}")
    for pl in plots:
        print(f"Saved chart: {pl}")
    return csv_path


async def _run_conc_stage(
    session: aiohttp.ClientSession,
    cfg: BenchConfig,
    role: str,
    model_id: Optional[str],
    server_max_running: Optional[int],
) -> Optional[Path]:
    run_dir = _scenario_root(cfg) / f"{role}-{_timestamp()}"
    raw_dir = run_dir / "raw"
    charts_dir = run_dir / "charts"
    csv_path = run_dir / f"{role}.csv"

    builder = PayloadBuilder(cfg.workload, role=role)
    align_warn = builder.alignment_warning()
    if align_warn:
        print(f"[WARN] {align_warn}")

    ok, msg = await warmup_prefix_cache(session, cfg, builder, model_id=model_id)
    print(f"[WARMUP] {msg}")
    if not ok:
        print(f"[ERROR] Warmup failed; aborting {role.upper()} benchmark.")
        return None

    sw = cfg.sweep.d if role == "d" else cfg.sweep.single
    print(f"\n=== {role.upper()} Steady-State Concurrency Sweep ({sw.concurrency}) ===")
    req_offset = 0
    for conc in sw.concurrency:
        raw_path = raw_dir / f"{role}_conc{conc}.jsonl"
        print(f"\n--> {role.upper()} step: concurrency={conc}")
        summary, records, delta = await run_closed_loop_step(
            session, cfg, builder,
            target_concurrency=conc,
            req_offset=req_offset,
            role=role,
            model_id=model_id,
            server_max_running=server_max_running,
            raw_path=str(raw_path),
        )
        req_offset += len(records) + 1
        write_raw_jsonl(raw_path, records)
        write_step_meta(raw_path, delta, server_max_running, None, builder.effective_hit_rate)
        append_summary_csv(csv_path, summary)
        print(format_step_line(summary))
        if sw.cooldown_s > 0:
            await asyncio.sleep(sw.cooldown_s)

    rows = load_csv_rows(csv_path)
    plots = plot_role_rows(rows, role, cfg, charts_dir)
    print(f"\nSaved {role.upper()} CSV: {csv_path}")
    for pl in plots:
        print(f"Saved chart: {pl}")
    return csv_path


def _recompute_from_raw(csv_path: Path, role: str, cfg: BenchConfig) -> list:
    rows = load_csv_rows(csv_path)
    out = []
    for row in rows:
        raw_str = row.get("raw_path")
        if not raw_str or not Path(raw_str).exists():
            out.append(row)
            continue
        raw_p = Path(raw_str)
        recs = load_raw_jsonl(raw_p)
        meta = load_step_meta(raw_p)
        md = MetricsDelta.from_dict(meta["metrics_delta"]) if meta and "metrics_delta" in meta else None
        srv_max = meta.get("server_max_running") if meta else None
        target_hit = meta.get("target_cache_hit") if meta else None
        target_rps = float(row["target_rps"]) if row.get("target_rps") not in (None, "") else None
        target_conc = int(float(row.get("target_concurrency") or row.get("concurrency") or 0))
        summary = aggregate_step(
            role=role,
            records=recs,
            target_rps=target_rps,
            target_concurrency=target_conc,
            cfg=cfg,
            metrics_delta=md,
            server_max_running=srv_max,
            raw_path=raw_str,
            target_cache_hit_override=target_hit,
        )
        out.append(summary.to_dict())
    return out


def _run_calc(cfg: BenchConfig, p_csv: Optional[Path], d_csv: Optional[Path], use_raw: bool, report_dir: Optional[str]) -> int:
    p_path = p_csv or _find_latest_csv(cfg, "p")
    d_path = d_csv or _find_latest_csv(cfg, "d")
    if not p_path or not p_path.exists():
        print(f"[ERROR] P CSV not found: {p_path}")
        return 2
    if not d_path or not d_path.exists():
        print(f"[ERROR] D CSV not found: {d_path}")
        return 2

    if use_raw:
        p_rows = _recompute_from_raw(p_path, "p", cfg)
        d_rows = _recompute_from_raw(d_path, "d", cfg)
    else:
        p_rows = load_csv_rows(p_path)
        d_rows = load_csv_rows(d_path)

    sizing = compute_sizing(p_rows, d_rows, cfg)
    print_sizing_console(sizing, scenario_name=cfg.scenario_name)

    out_dir = Path(report_dir) if report_dir else _scenario_root(cfg) / f"report-{_timestamp()}"
    charts_dir = out_dir / "charts"
    charts = []
    charts.extend(plot_role_rows(p_rows, "p", cfg, charts_dir))
    charts.extend(plot_role_rows(d_rows, "d", cfg, charts_dir))
    report_md = out_dir / "report.md"
    write_sizing_report(report_md, sizing, cfg, str(p_path), str(d_path), chart_paths=charts)
    print(f"\nSaved report: {report_md}")
    for cp in charts:
        print(f"Saved chart : {cp}")
    return 0


async def _run_pipeline(cfg: BenchConfig, args: argparse.Namespace) -> int:
    only = args.only
    if only == "calc":
        return _run_calc(
            cfg,
            Path(args.p) if args.p else None,
            Path(args.d) if args.d else None,
            args.raw,
            args.report_dir,
        )

    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as session:
        if only == "check":
            role = "single" if cfg.mode == "single" else "p"
            ok, _, _, _ = await _run_check(session, cfg, role=role)
            return 0 if ok else 2

        if only == "single" or (only is None and cfg.mode == "single"):
            ok, model_id, max_run, _ = await _run_check(session, cfg, role="single")
            if not ok and not args.skip_check:
                return 2
            res = await _run_conc_stage(session, cfg, "single", model_id, max_run)
            return 0 if res else 3

        if only == "p" or (only is None and cfg.mode == "p_only"):
            ok, model_id, max_run, _ = await _run_check(session, cfg, role="p")
            if not ok and not args.skip_check:
                return 2
            res = await _run_p_stage(session, cfg, model_id, max_run)
            return 0 if res else 3

        if only == "d":
            ok, model_id, max_run, _ = await _run_check(session, cfg, role="d")
            if not ok and not args.skip_check:
                return 2
            res = await _run_conc_stage(session, cfg, "d", model_id, max_run)
            return 0 if res else 3

        # Full automatic PD pipeline: check -> P (2-stage) -> D -> calc!
        ok_p, model_id, max_run_p, p_info = await _run_check(session, cfg, role="p")
        if not ok_p and not args.skip_check:
            return 2
        p_csv = await _run_p_stage(session, cfg, model_id, max_run_p)
        if not p_csv:
            return 3

        # If P is currently running with --disable-radix-cache while D needs high cache feed, pause cleanly.
        p_disabled = isinstance(p_info, dict) and p_info.get("disable_radix_cache") is True
        if cfg.workload.d_feed_cache_hit > 0.0 and p_disabled:
            print(
                "\n[NEXT] P benchmark finished (no-cache mode). To run D steady-state benchmark,\n"
                "       restart P WITHOUT --disable-radix-cache, then run:\n"
                f"       pd-bench -c {args.config} -s {cfg.scenario_name} --only d\n"
                f"       pd-bench -c {args.config} -s {cfg.scenario_name} --only calc"
            )
            return 0

        ok_d, model_id_d, max_run_d, _ = await _run_check(session, cfg, role="d")
        if not ok_d and not args.skip_check:
            return 2
        d_csv = await _run_conc_stage(session, cfg, "d", model_id_d or model_id, max_run_d)
        if not d_csv:
            return 3

    return _run_calc(cfg, p_csv, d_csv, use_raw=False, report_dir=args.report_dir)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pd-bench",
        description="One-command SGLang PD disaggregation benchmark & sizing tool.",
    )
    p.add_argument("-c", "--config", required=True, help="Path to YAML config file")
    p.add_argument("-s", "--scenario", default=None, help="Scenario name (when YAML defines multiple)")
    p.add_argument("--list", action="store_true", help="List scenarios in YAML and exit")
    p.add_argument(
        "--only",
        choices=("check", "p", "d", "single", "calc"),
        default=None,
        help="Optional: run only one stage instead of the full pipeline",
    )
    p.add_argument("--p", default=None, help="P CSV path (for --only calc)")
    p.add_argument("--d", default=None, help="D CSV path (for --only calc)")
    p.add_argument("--raw", action="store_true", help="Re-score SLA from raw JSONL + meta.json")
    p.add_argument("--report-dir", default=None, help="Custom report output directory")
    p.add_argument("--output-dir", default=None, help="Override results output directory")
    p.add_argument("--skip-check", action="store_true", help="Proceed even if preflight finds errors")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list:
        return _print_scenarios(args.config)
    cfg = load_config(args.config, scenario=args.scenario)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    return asyncio.run(_run_pipeline(cfg, args))

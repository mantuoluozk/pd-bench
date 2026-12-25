"""Single-command CLI for pd-bench: `pd-bench -c config.yaml`."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
from pathlib import Path
from typing import Dict, List, Optional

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
    write_combined_csv,
    write_ponly_report,
    write_sizing_report,
    write_step_meta,
)
from .runner import (
    derive_rps_sweep,
    run_closed_loop_step,
    run_p_step,
    warmup_prefix_cache,
)
from .stats import StepSummary, aggregate_step


def _timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _scenario_root(cfg: BenchConfig) -> Path:
    return Path(cfg.output_dir) / cfg.scenario_name


def _round_rps(v: float) -> float:
    if v >= 10:
        return round(v * 2) / 2.0
    if v >= 1:
        return round(v * 4) / 4.0
    return round(max(0.05, v), 2)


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


def _ttft_blowup_reason(summary: StepSummary, ttft_rules: dict, factor: float = 2.0) -> Optional[str]:
    for metric, limit in ttft_rules.items():
        actual = getattr(summary, f"ttft_{metric}", 0.0)
        if actual >= limit * factor:
            return f"ttft_{metric}={actual:.0f}ms >= {factor:g}x SLA ({limit:g}ms)"
    return None


def should_continue_p_probe(
    prev_best_qps: float,
    cur_summary: StepSummary,
    next_conc: int,
    max_probe_conc: int,
    plateau_ratio: float = 0.05,
    ttft_rules: Optional[dict] = None,
    ttft_stop_factor: float = 2.0,
) -> tuple[bool, str]:
    """Decide whether P Stage-1 concurrency probe should double further."""
    if cur_summary.successful_requests == 0:
        return False, "no successful requests"
    if not cur_summary.valid:
        return False, f"invalid point ({cur_summary.flags})"
    if ttft_rules:
        blowup = _ttft_blowup_reason(cur_summary, ttft_rules, factor=ttft_stop_factor)
        if blowup:
            return False, f"severe queueing ({blowup})"
    if prev_best_qps > 0 and cur_summary.qps <= prev_best_qps * (1.0 + plateau_ratio):
        gain = ((cur_summary.qps / prev_best_qps) - 1.0) * 100.0
        return False, f"QPS plateaued ({gain:+.1f}% <= {plateau_ratio*100:.0f}%)"
    if next_conc > max_probe_conc:
        return False, f"reached max_running_requests/probe ceiling ({max_probe_conc}) while QPS is still scaling — consider increasing --max-running-requests on P"
    return True, "QPS still scaling"


def next_boundary_rps(
    summaries: List[StepSummary],
    max_extra_steps: int = 12,
    extra_used: int = 0,
    min_consec_fails: int = 2,
) -> tuple[Optional[float], str]:
    """Auto-expand or bisect P Stage-2 RPS sweep until PASS and `min_consec_fails` FAILs are confirmed."""
    valid = [s for s in summaries if s.valid and s.target_rps is not None]
    if not valid or extra_used >= max_extra_steps:
        return None, ""
    tried = {round(float(s.target_rps), 4) for s in summaries if s.target_rps is not None}
    ordered = sorted(valid, key=lambda s: float(s.target_rps))
    passing = [s for s in ordered if s.sla_pass]
    failing = [s for s in ordered if not s.sla_pass]

    # Count consecutive trailing FAILs above the highest PASS point to avoid stopping on a single spike.
    if passing:
        best_p = max(float(s.target_rps) for s in passing)
        high_fails = [s for s in ordered if float(s.target_rps) > best_p and not s.sla_pass]
        if len(high_fails) < min_consec_fails:
            max_s = ordered[-1]
            if "CLIENT_BOTTLENECK" in max_s.flags:
                return None, "client send bottleneck reached"
            sorted_rps = [float(s.target_rps) for s in ordered]
            step = (sorted_rps[-1] - sorted_rps[-2]) if len(sorted_rps) >= 2 else max(0.25, sorted_rps[-1] * 0.2)
            cand = _round_rps(sorted_rps[-1] + max(0.25, step))
            if cand <= sorted_rps[-1]:
                cand = round(sorted_rps[-1] + max(0.1, sorted_rps[-1] * 0.15), 2)
            if round(cand, 4) in tried:
                return None, ""
            if not high_fails:
                return cand, f"all points PASS so far; extending upward to rps={cand:g}"
            return cand, f"only {len(high_fails)}/{min_consec_fails} FAIL above PASS; confirming upper boundary at rps={cand:g}"

    # All FAIL -> step downward to find a passing point.
    if failing and not passing:
        min_rps = min(float(s.target_rps) for s in ordered)
        cand = _round_rps(min_rps * 0.70)
        if cand >= min_rps or cand <= 0.05 or round(cand, 4) in tried:
            return None, ""
        return cand, f"all points FAIL so far; stepping downward to rps={cand:g}"

    # Both PASS and confirmed FAILs exist -> refine once if the gap is wide (>25%).
    best_p = max(float(s.target_rps) for s in passing)
    first_f = min((float(s.target_rps) for s in failing if float(s.target_rps) > best_p), default=None)
    if first_f is not None and (first_f - best_p) / max(1e-6, best_p) > 0.25:
        mid = _round_rps((best_p + first_f) / 2.0)
        if best_p < mid < first_f and round(mid, 4) not in tried:
            return mid, f"refining wide PASS/FAIL gap ({best_p:g}..{first_f:g}) at midpoint rps={mid:g}"

    return None, ""


def next_boundary_conc(
    summaries: List[StepSummary],
    max_conc: int,
    max_extra_steps: int = 16,
    extra_used: int = 0,
) -> tuple[Optional[int], str]:
    """Auto-expand D/single concurrency sweep if all points still PASS or all FAIL."""
    valid = [s for s in summaries if s.valid]
    if not valid or extra_used >= max_extra_steps:
        return None, ""
    tried = {s.target_concurrency for s in summaries}
    passing = [s for s in valid if s.sla_pass]
    failing = [s for s in valid if not s.sla_pass]

    if passing and not failing:
        ordered_v = sorted(valid, key=lambda s: s.target_concurrency)
        # Early-stop if D-side KV memory is physically saturated (prealloc queue growing while QPS & running slots plateau).
        if len(ordered_v) >= 2:
            prev_s, last_s = ordered_v[-2], ordered_v[-1]
            prev_pre = prev_s.decode_prealloc_peak or 0.0
            last_pre = last_s.decode_prealloc_peak or 0.0
            if prev_pre >= 4 and last_pre >= 4:
                qps_flat = prev_s.qps > 0 and last_s.qps <= prev_s.qps * 1.05
                run_flat = (
                    prev_s.server_running_mean is not None
                    and last_s.server_running_mean is not None
                    and prev_s.server_running_mean > 0
                    and last_s.server_running_mean <= prev_s.server_running_mean * 1.05
                )
                if qps_flat or run_flat:
                    slot_note = (
                        f", srv_run≈{last_s.server_running_mean:.1f}"
                        if last_s.server_running_mean is not None
                        else ""
                    )
                    return (
                        None,
                        f"KV capacity saturated (DECODE_PREALLOC_QUEUE={int(last_pre)}, "
                        f"QPS plateaued at {last_s.qps:.2f}{slot_note})",
                    )
        cur_max = max(s.target_concurrency for s in valid)
        if max(tried) >= max_conc:
            return None, f"reached server max_running_requests ceiling ({max_conc})"
        # Do not propose a point smaller than an already-tried concurrency (e.g. if higher conc was INVALID).
        base_max = max(tried)
        sorted_c = sorted(tried)
        step = (sorted_c[-1] - sorted_c[-2]) if len(sorted_c) >= 2 else max(8, cur_max // 2)
        cand = min(max_conc, base_max + max(8, step))
        if cand in tried or cand <= base_max:
            return None, ""
        return cand, f"all valid points PASS so far; extending upward to conc={cand}"

    if failing and not passing:
        cur_min = min(s.target_concurrency for s in valid)
        cand = max(1, cur_min // 2)
        if cand in tried or cand >= cur_min:
            return None, ""
        return cand, f"all points FAIL so far; stepping downward to conc={cand}"

    return None, ""


async def _run_check(
    session: aiohttp.ClientSession,
    cfg: BenchConfig,
    role: str,
) -> tuple[bool, Optional[str], Optional[int], Optional[dict]]:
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
    return pf.ok, (cfg.workload.model or pf.model_id), max_run, info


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
        probe_concs = list(cfg.sweep.p.probe_concurrency)
        max_probe_conc = min(server_max_running, 256) if server_max_running else 256
        print(f"\n=== Stage 1: P Concurrency Probe (auto-expand up to {max_probe_conc}) ===")
        probe_qps: List[float] = []
        best_qps = 0.0
        idx = 0
        while idx < len(probe_concs):
            conc = probe_concs[idx]
            idx += 1
            if conc > max_probe_conc:
                print(f"[STOP] Skipping conc={conc} (> ceiling {max_probe_conc}).")
                break
            probe_reqs = max(conc * cfg.sweep.p.probe_requests_factor, 48)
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
                trim_warmup_frac_override=0.15,
            )
            req_offset += len(recs) + 1
            print(
                f"    conc={conc} -> qps={summary.qps:.2f}, in_tps={summary.input_throughput:.0f}, "
                f"ttft_mean={summary.ttft_mean:.0f}ms, ttft_p90={summary.ttft_p90:.0f}ms"
            )
            if summary.successful_requests > 0:
                probe_qps.append(summary.qps)
            prev_best = best_qps
            if summary.qps > best_qps:
                best_qps = summary.qps
            # Auto-double if user's initial list ends while QPS is still growing!
            if idx == len(probe_concs):
                next_c = conc * 2
                keep_going, reason = should_continue_p_probe(prev_best, summary, next_c, max_probe_conc, ttft_rules=cfg.sla.ttft_ms)
                if keep_going:
                    print(f"[AUTO] {reason}; extending probe to conc={next_c}")
                    probe_concs.append(next_c)
                else:
                    tag = "[WARN]" if "consider increasing" in reason else "[STOP]"
                    print(f"{tag} Probe ended: {reason}")
        rps_list = derive_rps_sweep(probe_qps, points=cfg.sweep.p.rps_points)
        print(f"--> Derived Stage-2 RPS list from peak QPS {best_qps:.2f}: {rps_list}")

    print(f"\n=== Stage 2: P RPS Baseline Sweep ({rps_list}) ===")
    summaries: List[StepSummary] = []

    async def _exec_rps(rps: float) -> StepSummary:
        nonlocal req_offset
        raw_path = raw_dir / f"p_rps{rps:g}.jsonl"
        print(f"\n--> P step: target_rps={rps:g}")
        s, records, delta = await run_p_step(
            session, cfg, builder,
            target_rps=rps,
            req_offset=req_offset,
            model_id=model_id,
            server_max_running=server_max_running,
            raw_path=str(raw_path),
        )
        req_offset += len(records) + 1
        write_raw_jsonl(raw_path, records)
        write_step_meta(raw_path, delta, server_max_running, s.window_duration_s if s.role != 'p' else (len(records) / s.scheduled_rps if s.scheduled_rps > 0 else None), builder.effective_hit_rate)
        append_summary_csv(csv_path, s)
        print(format_step_line(s))
        summaries.append(s)
        if cfg.sweep.p.cooldown_s > 0:
            await asyncio.sleep(cfg.sweep.p.cooldown_s)
        return s

    fail_streak = 0
    for rps in rps_list:
        s = await _exec_rps(rps)
        if s.valid and not s.sla_pass:
            fail_streak += 1
            if fail_streak >= 2:
                print(f"[STOP] Early stop P sweep after {fail_streak} consecutive valid FAILs (avoiding overload).")
                break
        elif s.valid and s.sla_pass:
            fail_streak = 0

    # Auto-expand or bisect if the initial RPS sweep did not bracket the SLA boundary.
    extra = 0
    while cfg.sweep.p.auto_expand:
        next_rps, reason = next_boundary_rps(summaries, max_extra_steps=12, extra_used=extra)
        if next_rps is None:
            if reason:
                print(f"[STOP] Auto-expansion stopped: {reason}")
            break
        print(f"\n[AUTO] {reason}")
        await _exec_rps(next_rps)
        extra += 1

    rows = load_csv_rows(csv_path)
    plots = plot_role_rows(rows, "p", cfg, charts_dir)
    best_p = max((s for s in summaries if s.valid and s.sla_pass), key=lambda s: s.qps, default=None)
    if best_p:
        print(f"\n=== P Summary [{cfg.scenario_name}] ===")
        print(f"Best valid PASS: target_rps={best_p.target_rps:g} -> qps={best_p.qps:.2f}, in_tps={best_p.input_throughput:,.0f}, ttft(mean={best_p.ttft_mean:.1f}, p90={best_p.ttft_p90:.1f})ms")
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
    node_info: Optional[dict] = None,
) -> Optional[Path]:
    run_dir = _scenario_root(cfg) / f"{role}-{_timestamp()}"
    raw_dir = run_dir / "raw"
    charts_dir = run_dir / "charts"
    csv_path = run_dir / f"{role}.csv"

    builder = PayloadBuilder(cfg.workload, role=role)
    align_warn = builder.alignment_warning()
    if align_warn:
        print(f"[WARN] {align_warn}")

    warmup_cnt = 2
    if role == "d" and isinstance(node_info, dict) and node_info.get("disable_radix_cache") is False:
        dp_sz = node_info.get("attn_dp_size") or node_info.get("dp_size") or 1
        if isinstance(dp_sz, int) and dp_sz > 1:
            warmup_cnt = max(2, dp_sz)

    ok, msg = await warmup_prefix_cache(session, cfg, builder, model_id=model_id, warmup_count=warmup_cnt)
    print(f"[WARMUP] {msg}")
    if not ok:
        print(f"[ERROR] Warmup failed; aborting {role.upper()} benchmark.")
        return None

    sw = cfg.sweep.d if role == "d" else cfg.sweep.single
    print(f"\n=== {role.upper()} Steady-State Concurrency Sweep ({sw.concurrency}) ===")
    req_offset = 0
    summaries: List[StepSummary] = []

    async def _exec_conc(conc: int) -> StepSummary:
        nonlocal req_offset
        raw_path = raw_dir / f"{role}_conc{conc}.jsonl"
        print(f"\n--> {role.upper()} step: concurrency={conc}")
        s, records, delta = await run_closed_loop_step(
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
        write_step_meta(raw_path, delta, server_max_running, s.window_duration_s if s.role != 'p' else (len(records) / s.scheduled_rps if s.scheduled_rps > 0 else None), builder.effective_hit_rate)
        append_summary_csv(csv_path, s)
        print(format_step_line(s))
        summaries.append(s)
        if sw.cooldown_s > 0:
            await asyncio.sleep(sw.cooldown_s)
        return s

    fail_streak = 0
    for conc in sw.concurrency:
        s = await _exec_conc(conc)
        if s.valid and not s.sla_pass:
            fail_streak += 1
            if fail_streak >= 2:
                print(f"[STOP] Early stop {role.upper()} sweep after {fail_streak} consecutive valid FAILs (avoiding overload).")
                break
        elif s.valid and s.sla_pass:
            fail_streak = 0

    max_conc = server_max_running if server_max_running else max(sw.concurrency) * 4
    extra = 0
    while sw.auto_expand:
        next_c, reason = next_boundary_conc(summaries, max_conc=max_conc, max_extra_steps=16, extra_used=extra)
        if next_c is None:
            if reason:
                print(f"[STOP] Auto-expansion stopped: {reason}")
            break
        print(f"\n[AUTO] {reason}")
        await _exec_conc(next_c)
        extra += 1

    rows = load_csv_rows(csv_path)
    plots = plot_role_rows(rows, role, cfg, charts_dir)
    best_c = max((s for s in summaries if s.valid and s.sla_pass), key=lambda s: s.qps, default=None)
    if best_c:
        print(f"\n=== {role.upper()} Summary [{cfg.scenario_name}] ===")
        print(f"Best valid PASS: conc={best_c.target_concurrency} -> qps={best_c.qps:.2f}, out_tps={best_c.output_throughput:,.0f}, ttft_p90={best_c.ttft_p90:.1f}ms, tpot(mean={best_c.tpot_mean:.2f}, p90={best_c.tpot_p90:.2f})ms")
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
        send_dur = meta.get("send_duration_s") if meta else None
        summary = aggregate_step(
            role=role,
            records=recs,
            target_rps=target_rps,
            target_concurrency=target_conc,
            cfg=cfg,
            metrics_delta=md,
            server_max_running=srv_max,
            send_duration_s=send_dur,
            raw_path=raw_str,
            target_cache_hit_override=target_hit,
        )
        out.append(summary.to_dict())
    return out


def _run_ponly_calc(cfg: BenchConfig, p_csv: Optional[Path], use_raw: bool, report_dir: Optional[str]) -> int:
    p_path = p_csv or _find_latest_csv(cfg, "p")
    if not p_path or not p_path.exists():
        print(f"[ERROR] P CSV not found: {p_path}")
        return 2
    p_rows = _recompute_from_raw(p_path, "p", cfg) if use_raw else load_csv_rows(p_path)
    out_dir = Path(report_dir) if report_dir else _scenario_root(cfg) / f"report-{_timestamp()}"
    charts_dir = out_dir / "charts"
    charts = plot_role_rows(p_rows, "p", cfg, charts_dir)
    summary_csv = write_combined_csv(out_dir / "summary.csv", cfg.scenario_name, p_rows, [])
    report_md = out_dir / "report.md"
    write_ponly_report(report_md, p_rows, cfg, str(p_path), chart_paths=charts)
    print(f"\nSaved report: {report_md}")
    print(f"Saved CSV   : {summary_csv}")
    for cp in charts:
        print(f"Saved chart : {cp}")
    return 0


def _run_calc(cfg: BenchConfig, p_csv: Optional[Path], d_csv: Optional[Path], use_raw: bool, report_dir: Optional[str]) -> int:
    if cfg.mode == "p_only" and d_csv is None:
        return _run_ponly_calc(cfg, p_csv, use_raw, report_dir)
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
    summary_csv = write_combined_csv(out_dir / "summary.csv", cfg.scenario_name, p_rows, d_rows)
    report_md = out_dir / "report.md"
    write_sizing_report(report_md, sizing, cfg, str(p_path), str(d_path), chart_paths=charts)
    print(f"\nSaved report: {report_md}")
    print(f"Saved CSV   : {summary_csv}")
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

    # Keep keepalive_timeout below uvicorn's default 5s so idle sockets are not
    # reused after long prompt-building phases (e.g. 128K single-node warmup).
    conn = aiohttp.TCPConnector(limit=0, keepalive_timeout=2.0)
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
            if not res:
                return 3
            if cfg.mode == "p_only" and only is None:
                return _run_ponly_calc(cfg, res, use_raw=False, report_dir=args.report_dir)
            return 0

        if only == "d":
            ok, model_id, max_run, d_info = await _run_check(session, cfg, role="d")
            if not ok and not args.skip_check:
                return 2
            res = await _run_conc_stage(session, cfg, "d", model_id, max_run, node_info=d_info)
            return 0 if res else 3

        ok_p, model_id, max_run_p, p_info = await _run_check(session, cfg, role="p")
        if not ok_p and not args.skip_check:
            return 2
        p_csv = await _run_p_stage(session, cfg, model_id, max_run_p)
        if not p_csv:
            return 3

        p_disabled = isinstance(p_info, dict) and p_info.get("disable_radix_cache") is True
        if cfg.workload.d_feed_cache_hit > 0.0 and p_disabled:
            print(
                "\n[NEXT] P benchmark finished (no-cache mode). To run D steady-state benchmark,\n"
                "       restart P WITHOUT --disable-radix-cache, then run:\n"
                f"       python3 run.py -c {args.config} -s {cfg.scenario_name} --only d\n"
                f"       python3 run.py -c {args.config} -s {cfg.scenario_name} --only calc"
            )
            return 0

        ok_d, model_id_d, max_run_d, d_info = await _run_check(session, cfg, role="d")
        if not ok_d and not args.skip_check:
            return 2
        d_csv = await _run_conc_stage(session, cfg, "d", model_id_d or model_id, max_run_d, node_info=d_info)
        if not d_csv:
            return 3

    return _run_calc(cfg, p_csv, d_csv, use_raw=False, report_dir=args.report_dir)




def plan_batch_actions(
    scenarios: List[BenchConfig],
    p_cache_disabled: bool,
    existing_p: Dict[str, bool],
    existing_d: Dict[str, bool],
) -> List[tuple[BenchConfig, str, str]]:
    """Decide what action (`p`, `d_calc`, `pd_calc`, `skip`) to run for each scenario under `--all`."""
    plan: List[tuple[BenchConfig, str, str]] = []
    for sc in scenarios:
        has_p = existing_p.get(sc.scenario_name, False)
        has_d = existing_d.get(sc.scenario_name, False)
        if sc.mode == "single":
            plan.append((sc, "skip", "mode=single (run separately on single-node server with -s)"))
            continue
        if p_cache_disabled:
            if sc.workload.p_cache_hit == 0.0:
                if has_p:
                    plan.append((sc, "skip", "no-cache P already completed"))
                else:
                    plan.append((sc, "p", "no-cache P benchmark"))
            else:
                plan.append((sc, "skip", f"requires P prefix cache ({sc.workload.p_cache_hit:.0%}); P currently has --disable-radix-cache"))
        else:
            if sc.mode == "p_only":
                if sc.workload.p_cache_hit == 0.0:
                    plan.append((sc, "skip", "requires P --disable-radix-cache"))
                elif has_p:
                    plan.append((sc, "skip", "p_only already completed"))
                else:
                    plan.append((sc, "p", "cached p_only benchmark"))
            elif sc.workload.p_cache_hit == 0.0:
                if not has_p:
                    plan.append((sc, "skip", "missing no-cache P result; run --all with P --disable-radix-cache first"))
                elif has_d:
                    plan.append((sc, "calc", "P & D results exist; computing sizing"))
                else:
                    plan.append((sc, "d_calc", "P exists; running D + sizing"))
            else:
                if has_p and has_d:
                    plan.append((sc, "calc", "P & D results exist; computing sizing"))
                elif has_p:
                    plan.append((sc, "d_calc", "P exists; running D + sizing"))
                else:
                    plan.append((sc, "pd_calc", "full cached P -> D -> sizing"))
    return plan


async def _run_all(config_path: str, args: argparse.Namespace) -> int:
    sc_infos = list_scenarios(config_path)
    configs = [load_config(config_path, scenario=s.name) for s in sc_infos]
    if args.output_dir:
        for c in configs:
            c.output_dir = args.output_dir

    # Detect current P radix-cache state once
    p_disabled = False
    # Keep keepalive_timeout below uvicorn's default 5s so idle sockets are not
    # reused after long prompt-building phases (e.g. 128K single-node warmup).
    conn = aiohttp.TCPConnector(limit=0, keepalive_timeout=2.0)
    async with aiohttp.ClientSession(connector=conn) as session:
        if configs and configs[0].endpoints.p_metrics:
            from .metrics import fetch_server_info
            p_info = await fetch_server_info(session, configs[0].endpoints.p_metrics)
            if isinstance(p_info, dict) and p_info.get("disable_radix_cache") is True:
                p_disabled = True

        existing_p = {c.scenario_name: _find_latest_csv(c, "p") is not None for c in configs}
        existing_d = {c.scenario_name: _find_latest_csv(c, "d") is not None for c in configs}
        plan = plan_batch_actions(configs, p_disabled, existing_p, existing_d)

        print(f"\n=== Batch Mode (--all) | P disable_radix_cache={p_disabled} ===")
        for sc, act, reason in plan:
            print(f"  - {sc.scenario_name:<26} -> {act:<8} ({reason})")

        summary_rows = []
        failed_scenarios: List[tuple[str, str]] = []
        for sc, act, _ in plan:
            if act == "skip":
                continue
            print(f"\n================ Scenario: {sc.scenario_name} ({act}) ================")
            try:
                if act == "p":
                    ok, mid, max_r, _ = await _run_check(session, sc, role="p")
                    if ok or args.skip_check:
                        p_csv = await _run_p_stage(session, sc, mid, max_r)
                        if p_csv and sc.mode == "p_only":
                            _run_ponly_calc(sc, p_csv, use_raw=False, report_dir=None)
                elif act == "d_calc":
                    ok, mid, max_r, d_info = await _run_check(session, sc, role="d")
                    if ok or args.skip_check:
                        d_csv = await _run_conc_stage(session, sc, "d", mid, max_r, node_info=d_info)
                        if d_csv:
                            p_csv = _find_latest_csv(sc, "p")
                            _run_calc(sc, p_csv, d_csv, use_raw=False, report_dir=None)
                            summary_rows.append((sc, p_csv, d_csv))
                elif act == "pd_calc":
                    ok_p, mid, max_rp, _ = await _run_check(session, sc, role="p")
                    if ok_p or args.skip_check:
                        p_csv = await _run_p_stage(session, sc, mid, max_rp)
                        if p_csv:
                            ok_d, mid_d, max_rd, d_info = await _run_check(session, sc, role="d")
                            if ok_d or args.skip_check:
                                d_csv = await _run_conc_stage(session, sc, "d", mid_d or mid, max_rd, node_info=d_info)
                                if d_csv:
                                    _run_calc(sc, p_csv, d_csv, use_raw=False, report_dir=None)
                                    summary_rows.append((sc, p_csv, d_csv))
                elif act == "calc":
                    p_csv = _find_latest_csv(sc, "p")
                    d_csv = _find_latest_csv(sc, "d")
                    _run_calc(sc, p_csv, d_csv, use_raw=args.raw, report_dir=None)
                    if sc.mode != "p_only":
                        summary_rows.append((sc, p_csv, d_csv))
            except Exception as exc:
                print(f"[ERROR] Scenario {sc.scenario_name} ({act}) failed: {exc}; continuing with next scenario.")
                failed_scenarios.append((sc.scenario_name, str(exc)))

    if failed_scenarios:
        print("\n=== Batch Mode Failures ===")
        for name, err in failed_scenarios:
            print(f"  - {name}: {err}")

    if p_disabled:
        print(
            "\n[NEXT] Batch 1 (no-cache P) finished.\n"
            "       Restart P WITHOUT --disable-radix-cache, then re-run the same command:\n"
            f"       python3 run.py -c {config_path} --all"
        )
    elif summary_rows:
        out_md = Path(configs[0].output_dir) / "suite_summary.md"
        lines = [
            "# PD Suite Summary",
            "",
            "| Scenario | 1P QPS (Goodput / Hit) | 1D QPS (Goodput) | Recommended | Out tok/s/GPU (Cons. / Ceil.) | Total tok/s/GPU (Cons.) |",
            "| :--- | ---: | ---: | :--- | ---: | ---: |",
        ]
        for sc, p_csv, d_csv in summary_rows:
            if not (p_csv and d_csv and p_csv.exists() and d_csv.exists()):
                continue
            try:
                sz = compute_sizing(load_csv_rows(p_csv), load_csv_rows(d_csv), sc)
                rec = sz.recommended
                rec_s = f"{rec.p_nodes}P{rec.d_nodes}D ({rec.total_gpus} GPUs)" if rec else "-"
                out_s = f"{rec.output_tps_per_gpu_conservative:.1f} / {rec.output_tps_per_gpu_ceiling:.1f}" if rec else "-"
                tot_s = f"{rec.total_tps_per_gpu_conservative:,.0f}" if rec else "-"
                p_gp = f"{sz.p_goodput_pct:.0f}%" if sz.p_goodput_pct is not None else "n/a"
                p_hit = f"{sz.p_cache_hit:.1%}" if sz.p_cache_hit is not None else "n/a"
                d_gp = f"{sz.d_goodput_pct:.0f}%" if sz.d_goodput_pct is not None else "n/a"
                lines.append(
                    f"| {sc.scenario_name} | {sz.p_qps:.2f} ({p_gp} / {p_hit}) | {sz.d_qps:.2f} ({d_gp}) | {rec_s} | {out_s} | {tot_s} |"
                )
            except Exception as exc:
                lines.append(f"| {sc.scenario_name} | - | - | error: {exc} | - | - |")
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nSaved suite summary: {out_md}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pd-bench",
        description="One-command SGLang PD disaggregation benchmark & sizing tool.",
    )
    p.add_argument("-c", "--config", required=True, help="Path to YAML config file")
    p.add_argument("-s", "--scenario", default=None, help="Scenario name (when YAML defines multiple)")
    p.add_argument("--list", action="store_true", help="List scenarios in YAML and exit")
    p.add_argument("--all", action="store_true", help="Smart batch mode: run all scenarios matching current P cache state")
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
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(line_buffering=True)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list:
        return _print_scenarios(args.config)
    if args.all:
        return asyncio.run(_run_all(args.config, args))
    cfg = load_config(args.config, scenario=args.scenario)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    return asyncio.run(_run_pipeline(cfg, args))

"""CSV, JSONL/meta writers, console tables, and Markdown report generator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .calculator import SizingResult
from .config import BenchConfig
from .metrics import MetricsDelta
from .plotting import write_curve_plots
from .stats import RequestRecord, StepSummary

CSV_FIELDS = [
    "role",
    "target_rps",
    "target_concurrency",
    "window_duration_s",
    "total_requests",
    "successful_requests",
    "failed_requests",
    "error_rate",
    "qps",
    "goodput_qps",
    "goodput_pct",
    "scheduled_rps",
    "actual_send_rps",
    "input_throughput",
    "output_throughput",
    "actual_concurrency",
    "effective_decode_conc",
    "ttft_mean",
    "ttft_p50",
    "ttft_p90",
    "ttft_p95",
    "ttft_p99",
    "tpot_mean",
    "tpot_p50",
    "tpot_p90",
    "tpot_p95",
    "tpot_p99",
    "itl_p99",
    "e2e_mean",
    "target_cache_hit",
    "actual_cache_hit",
    "server_running_peak",
    "server_running_mean",
    "server_queue_peak",
    "server_token_usage_peak",
    "decode_prealloc_peak",
    "decode_transfer_peak",
    "retracted_delta",
    "transfer_failed_delta",
    "spec_accept_length",
    "sla_pass",
    "sla_violations",
    "valid",
    "flags",
    "raw_path",
]


def meta_path_for(raw_path: Path) -> Path:
    return raw_path.with_suffix(".meta.json")


def write_raw_jsonl(path: Path, records: List[RequestRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")


def write_step_meta(
    raw_path: Path,
    delta: MetricsDelta,
    server_max_running: Optional[int],
    send_duration_s: Optional[float],
    target_cache_hit: float,
) -> Path:
    mp = meta_path_for(raw_path)
    mp.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metrics_delta": delta.to_dict(),
        "server_max_running": server_max_running,
        "send_duration_s": send_duration_s,
        "target_cache_hit": target_cache_hit,
    }
    mp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return mp


def load_step_meta(raw_path: Path) -> Optional[Dict[str, Any]]:
    mp = meta_path_for(raw_path)
    if not mp.exists():
        return None
    return json.loads(mp.read_text(encoding="utf-8"))


def load_raw_jsonl(path: Path) -> List[RequestRecord]:
    out: List[RequestRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(RequestRecord(**json.loads(line)))
    return out


def append_summary_csv(path: Path, summary: StepSummary) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        row = summary.to_dict()
        writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def plot_role_rows(
    rows: List[Dict[str, Any]],
    role: str,
    cfg: BenchConfig,
    charts_dir: Path,
) -> List[Path]:
    def _f(r: Dict[str, Any], k: str) -> float:
        try:
            return float(r.get(k) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _valid(r: Dict[str, Any]) -> bool:
        v = r.get("valid", True)
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in ("true", "1", "yes", "")

    def _emit_plot(
        x_key: str,
        x_lbl: str,
        prefix: str,
        y_lbl: str,
        stem: str,
        title: str,
        rules: Dict[str, float],
    ) -> List[Path]:
        series: Dict[str, List[tuple[float, float]]] = {"mean": [], "p90": [], "p99": []}
        invalid_pts: List[tuple[float, float]] = []
        for r in rows:
            x = _f(r, x_key)
            if x <= 0:
                continue
            if _valid(r):
                series["mean"].append((x, _f(r, f"{prefix}_mean")))
                if f"{prefix}_p90" in r and r.get(f"{prefix}_p90") not in (None, ""):
                    series["p90"].append((x, _f(r, f"{prefix}_p90")))
                if f"{prefix}_p99" in r and r.get(f"{prefix}_p99") not in (None, ""):
                    series["p99"].append((x, _f(r, f"{prefix}_p99")))
            else:
                invalid_pts.append((x, _f(r, f"{prefix}_mean")))
        series = {k: v for k, v in series.items() if v}
        sla_lines = [(f"SLA {k} <= {v:g}ms", v) for k, v in rules.items()]
        return write_curve_plots(
            charts_dir,
            stem=stem,
            title=title,
            x_label=x_lbl,
            y_label=y_lbl,
            series=series,
            sla_lines=sla_lines,
            invalid_points=invalid_pts or None,
        )

    if role == "p":
        has_target_rps = any(r.get("target_rps") not in (None, "") for r in rows)
        if has_target_rps:
            x_key, x_lbl = "target_rps", "Target RPS (req/s)"
            stem, title = "p_ttft_vs_rps", f"[{cfg.scenario_name}] P-node TTFT vs Target RPS"
        else:
            x_key, x_lbl = "qps", "QPS (req/s)"
            stem, title = "p_ttft_vs_qps", f"[{cfg.scenario_name}] P-node TTFT vs QPS"
        return _emit_plot(x_key, x_lbl, "ttft", "TTFT (ms)", stem, title, cfg.sla.ttft_ms)

    x_key = (
        "concurrency"
        if rows and "concurrency" in rows[0] and "target_concurrency" not in rows[0]
        else "target_concurrency"
    )
    x_lbl = "Target Concurrency"
    if role == "single":
        out_paths: List[Path] = []
        if cfg.sla.ttft_ms:
            out_paths.extend(
                _emit_plot(
                    x_key,
                    x_lbl,
                    "ttft",
                    "TTFT (ms)",
                    "single_ttft_vs_conc",
                    f"[{cfg.scenario_name}] SINGLE TTFT vs Concurrency",
                    cfg.sla.ttft_ms,
                )
            )
        if cfg.sla.tpot_ms or not cfg.sla.ttft_ms:
            out_paths.extend(
                _emit_plot(
                    x_key,
                    x_lbl,
                    "tpot",
                    "TPOT (ms)",
                    "single_tpot_vs_conc",
                    f"[{cfg.scenario_name}] SINGLE TPOT vs Concurrency",
                    cfg.sla.tpot_ms,
                )
            )
        return out_paths

    return _emit_plot(
        x_key,
        x_lbl,
        "tpot",
        "TPOT (ms)",
        "d_tpot_vs_conc",
        f"[{cfg.scenario_name}] D TPOT vs Concurrency",
        cfg.sla.tpot_ms,
    )


def format_step_line(s: StepSummary) -> str:
    hit_str = f"{s.actual_cache_hit:.3f}" if s.actual_cache_hit is not None else "n/a"
    verdict = "PASS" if (s.valid and s.sla_pass) else ("INVALID" if not s.valid else "FAIL")
    extra = f" | {s.flags}" if s.flags else (f" | {s.sla_violations}" if s.sla_violations else "")
    if s.role == "p":
        return (
            f"[P rps={s.target_rps}] qps={s.qps:.2f} goodput={s.goodput_pct:.1f}% in_tps={s.input_throughput:.0f} "
            f"ttft(mean={s.ttft_mean:.1f}, p90={s.ttft_p90:.1f}, p99={s.ttft_p99:.1f})ms "
            f"hit={hit_str} err={s.error_rate:.1%} -> {verdict}{extra}"
        )
    run_str = f"{s.server_running_mean:.1f}" if s.server_running_mean is not None else "n/a"
    tag = "D" if s.role == "d" else "SINGLE"
    return (
        f"[{tag} conc={s.target_concurrency}] qps={s.qps:.2f} goodput={s.goodput_pct:.1f}% out_tps={s.output_throughput:.0f} "
        f"ttft(p90={s.ttft_p90:.1f}) tpot(mean={s.tpot_mean:.2f}, p90={s.tpot_p90:.2f}, p99={s.tpot_p99:.2f})ms "
        f"act_conc={s.actual_concurrency:.1f} eff_dec={s.effective_decode_conc:.1f} "
        f"srv_run={run_str} hit={hit_str} -> {verdict}{extra}"
    )


def write_sizing_report(
    out_path: Path,
    sizing: SizingResult,
    cfg: BenchConfig,
    p_csv: str,
    d_csv: str,
    chart_paths: Optional[List[Path]] = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p_extras: List[str] = []
    if sizing.p_goodput_pct is not None:
        p_extras.append(f"goodput={sizing.p_goodput_pct:.1f}%")
    if sizing.p_cache_hit is not None:
        p_extras.append(f"hit={sizing.p_cache_hit:.1%}")
    d_extras: List[str] = []
    if sizing.d_goodput_pct is not None:
        d_extras.append(f"goodput={sizing.d_goodput_pct:.1f}%")
    if sizing.d_cache_hit is not None:
        d_extras.append(f"hit={sizing.d_cache_hit:.1%}")
    if sizing.d_transfer_peak is not None:
        d_extras.append(f"xfer_q_peak={sizing.d_transfer_peak}")
    p_ext_str = f" ({', '.join(p_extras)})" if p_extras else ""
    d_ext_str = f" ({', '.join(d_extras)})" if d_extras else ""

    lines: List[str] = [
        f"# PD Disaggregation Sizing Report — {cfg.scenario_name}",
        "",
        "## 1. Scenario & SLA",
        f"- **Scenario**: `{cfg.scenario_name}` (`mode={cfg.mode}`)",
        f"- **Workload**: input={sizing.input_len}, output={sizing.output_len}, "
        f"p_cache_hit={cfg.workload.p_cache_hit:.2%}, d_feed_cache_hit={cfg.workload.d_feed_cache_hit:.2%}",
        f"- **SLA TTFT (ms)**: `{cfg.sla.ttft_ms or 'none'}`",
        f"- **SLA TPOT (ms)**: `{cfg.sla.tpot_ms or 'none'}`",
        f"- **GPUs / node**: P={sizing.p_gpus_per_node}, D={sizing.d_gpus_per_node}",
        f"- **Source CSV**: P=`{p_csv}`, D=`{d_csv}`",
        "",
        "## 2. Single-Node Limits (Best Valid PASS)",
        f"- **1P**: **{sizing.p_qps:.3f} QPS** ({sizing.p_input_tps:,.0f} input tok/s) — TTFT: {sizing.p_ttft_summary}{p_ext_str}",
        f"- **1D**: **{sizing.d_qps:.3f} QPS** ({sizing.d_output_tps:,.0f} output tok/s) — TPOT: {sizing.d_tpot_summary}{d_ext_str}",
    ]
    if sizing.d_qps_interpolated is not None:
        lines.append(f"- **1D Interpolated SLA Ceiling**: ~{sizing.d_qps_interpolated:.3f} QPS")
    lines.extend([
        f"- **Ideal D/P ratio**: `{sizing.ideal_d_per_p:.2f}`",
        "",
        "## 3. Recommended Validation Ratios & Throughput Estimates (Single-Node)",
        "",
        "| Ratio | Total GPUs | Bottleneck (Headroom) | Cluster QPS (Cons. / Ceil.) | Output tok/s (Cons. / Ceil.) | Output tok/s/GPU (Cons. / Ceil.) | Total tok/s/GPU (Cons.) |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: |",
    ])
    for c in sizing.candidates:
        mark = " **(rec)**" if sizing.recommended and (c.p_nodes, c.d_nodes) == (sizing.recommended.p_nodes, sizing.recommended.d_nodes) else ""
        lines.append(
            f"| {c.p_nodes}P{c.d_nodes}D{mark} | {c.total_gpus} | {c.bottleneck} (+{c.headroom_pct:.1f}%) "
            f"| {c.cluster_qps_conservative:.2f} / {c.cluster_qps_ceiling:.2f} "
            f"| {c.output_tps_conservative:,.0f} / {c.output_tps_ceiling:,.0f} "
            f"| {c.output_tps_per_gpu_conservative:.1f} / {c.output_tps_per_gpu_ceiling:.1f} "
            f"| {c.total_tps_per_gpu_conservative:,.0f} |"
        )
    lines.extend(["", "## 4. Notes"])
    for n in sizing.notes:
        lines.append(f"- {n}")
    if chart_paths:
        lines.extend(["", "## 5. Charts"])
        for cp in chart_paths:
            lines.append(f"- `{cp.name}`")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_sizing_console(sizing: SizingResult, scenario_name: str = "") -> None:
    title = f" ({scenario_name})" if scenario_name else ""
    p_ext = []
    if sizing.p_goodput_pct is not None:
        p_ext.append(f"goodput={sizing.p_goodput_pct:.1f}%")
    if sizing.p_cache_hit is not None:
        p_ext.append(f"hit={sizing.p_cache_hit:.1%}")
    d_ext = []
    if sizing.d_goodput_pct is not None:
        d_ext.append(f"goodput={sizing.d_goodput_pct:.1f}%")
    if sizing.d_cache_hit is not None:
        d_ext.append(f"hit={sizing.d_cache_hit:.1%}")
    print(f"\n=== PD Ratio & Throughput Estimate{title} ===")
    print(f"1P best valid PASS: {sizing.p_qps:.3f} QPS ({sizing.p_input_tps:,.0f} tok/s) | {sizing.p_ttft_summary}" + (f" | {', '.join(p_ext)}" if p_ext else ""))
    print(f"1D best valid PASS: {sizing.d_qps:.3f} QPS ({sizing.d_output_tps:,.0f} tok/s) | {sizing.d_tpot_summary}" + (f" | {', '.join(d_ext)}" if d_ext else ""))
    if sizing.d_qps_interpolated is not None:
        print(f"1D interpolated ceiling: ~{sizing.d_qps_interpolated:.3f} QPS")
    print(f"Ideal D:P = {sizing.ideal_d_per_p:.2f} | conservative discount = {sizing.discount:.2f}")
    print("-" * 92)
    print(f"{'Ratio':<10} {'GPUs':>5} {'Bot':>6} {'QPS(cons/ceil)':>16} {'Out(tok/s/GPU)':>18} {'Total(tok/s/GPU)':>18}")
    for c in sizing.candidates:
        tag = "*" if sizing.recommended and (c.p_nodes, c.d_nodes) == (sizing.recommended.p_nodes, sizing.recommended.d_nodes) else " "
        print(
            f"{tag}{c.p_nodes}P{c.d_nodes}D{'':<4} {c.total_gpus:>5} "
            f"{c.bottleneck:>3}+{c.headroom_pct:<3.0f}% "
            f"{c.cluster_qps_conservative:>6.2f} / {c.cluster_qps_ceiling:<6.2f} "
            f"{c.output_tps_per_gpu_conservative:>6.1f} / {c.output_tps_per_gpu_ceiling:<6.1f} "
            f"{c.total_tps_per_gpu_conservative:>12,.0f}"
        )
    print("-" * 92)
    for n in sizing.notes:
        print(f"Note: {n}")


def write_ponly_report(
    out_path: Path,
    p_rows: List[Dict[str, Any]],
    cfg: BenchConfig,
    p_csv: str,
    chart_paths: Optional[List[Path]] = None,
) -> None:
    """Write a structured Markdown report for `mode: p_only` scenarios."""
    from .calculator import pick_best_row

    out_path.parent.mkdir(parents=True, exist_ok=True)
    p_best, _ = pick_best_row(
        p_rows, "p", cfg.sla.ttft_ms, headroom_ms=cfg.sizing.kv_transfer_headroom_ms
    )
    gpus_p = max(1, cfg.gpus_per_node.p)
    lines: List[str] = [
        f"# Prefill-Only Benchmark Report — {cfg.scenario_name}",
        "",
        "## 1. Scenario & SLA",
        f"- **Scenario**: `{cfg.scenario_name}` (`mode={cfg.mode}`)",
        f"- **Workload**: input={cfg.workload.input_len}, output={cfg.workload.output_len}, "
        f"p_cache_hit={cfg.workload.p_cache_hit:.2%}",
        f"- **SLA TTFT (ms)**: `{cfg.sla.ttft_ms or 'none'}`",
        f"- **GPUs / P node**: {gpus_p}",
        f"- **Source CSV**: P=`{p_csv}`",
        "",
        "## 2. Single-Node Prefill Limit (Best Valid PASS)",
    ]
    if p_best is not None:
        qps = float(p_best.get("qps") or 0.0)
        in_tps = float(p_best.get("input_throughput") or 0.0)
        ttft_m = float(p_best.get("ttft_mean") or 0.0)
        ttft_p90 = float(p_best.get("ttft_p90") or 0.0)
        ttft_p99 = float(p_best.get("ttft_p99") or 0.0)
        gp = float(p_best.get("goodput_pct") or 0.0)
        hit_raw = p_best.get("actual_cache_hit")
        hit_s = f", hit={float(hit_raw):.1%}" if hit_raw not in (None, "") else ""
        lines.extend([
            f"- **1P Best PASS**: **{qps:.3f} QPS** ({in_tps:,.0f} input tok/s, **{in_tps / gpus_p:,.0f} tok/s/GPU**) "
            f"— TTFT: mean={ttft_m:.1f}ms, p90={ttft_p90:.1f}ms, p99={ttft_p99:.1f}ms (goodput={gp:.1f}%{hit_s})",
        ])
    else:
        lines.append("- **1P Best PASS**: None (no valid row passed the configured TTFT SLA)")

    lines.extend([
        "",
        "## 3. Sweep Results",
        "",
        "| Target RPS | QPS | Input tok/s | tok/s/GPU | TTFT Mean (ms) | TTFT P90 (ms) | TTFT P99 (ms) | Goodput (%) | Queue Peak | SLA | Valid |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ])
    ordered = sorted(p_rows, key=lambda r: float(r.get("target_rps") or 0.0))
    for r in ordered:
        in_tps = float(r.get("input_throughput") or 0.0)
        sla_s = "PASS" if str(r.get("sla_pass", "")).lower() == "true" else "FAIL"
        val_s = "VALID" if str(r.get("valid", "true")).lower() == "true" else f"INVALID ({r.get('flags', '')})"
        lines.append(
            f"| {float(r.get('target_rps') or 0):g} | {float(r.get('qps') or 0):.3f} | {in_tps:,.0f} | {in_tps / gpus_p:,.0f} "
            f"| {float(r.get('ttft_mean') or 0):.1f} | {float(r.get('ttft_p90') or 0):.1f} | {float(r.get('ttft_p99') or 0):.1f} "
            f"| {float(r.get('goodput_pct') or 0):.1f}% | {float(r.get('server_queue_peak') or 0):.0f} | {sla_s} | {val_s} |"
        )
    if chart_paths:
        lines.extend(["", "## 4. Charts"])
        for cp in chart_paths:
            lines.append(f"- `{cp.name}`")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_combined_csv(
    out_path: Path,
    scenario_name: str,
    p_rows: List[Dict[str, Any]],
    d_rows: List[Dict[str, Any]],
) -> Path:
    """Write all P and D rows into a single Excel-friendly summary.csv."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["scenario"] + CSV_FIELDS
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for role_tag, rows in (("p", p_rows), ("d", d_rows)):
            for r in rows:
                row_out = {k: r.get(k, "") for k in fields}
                row_out["scenario"] = scenario_name
                if not row_out.get("role"):
                    row_out["role"] = role_tag
                writer.writerow(row_out)
    return out_path

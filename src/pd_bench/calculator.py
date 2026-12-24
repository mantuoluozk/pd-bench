"""PD ratio optimization and cluster throughput estimation."""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import BenchConfig
from .stats import evaluate_sla


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_bool(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or val == "":
        return default
    return str(val).strip().lower() in ("true", "1", "yes")


def load_csv_rows(path: str | Path) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _row_stats(row: Dict[str, Any], prefix: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for m in ("mean", "p50", "p90", "p95", "p99"):
        key = f"{prefix}_{m}"
        if key in row and row[key] != "":
            out[m] = _to_float(row[key])
    return out


def pick_best_row(
    rows: List[Dict[str, Any]],
    role: str,
    rules: Dict[str, float],
    headroom_ms: float = 0.0,
) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Return (best_pass_row, first_fail_row) using valid rows and flexible SLA rules."""
    prefix = "ttft" if role == "p" else "tpot"
    sort_key = "qps"
    passing: List[Dict[str, Any]] = []
    failing: List[Dict[str, Any]] = []

    for row in rows:
        if "valid" in row and not _to_bool(row["valid"], True):
            continue
        if "success" in row and not _to_bool(row["success"], True):
            continue
        qps = _to_float(row.get("qps", 0.0))
        if qps <= 0:
            continue
        stats = _row_stats(row, prefix)
        if any(m not in stats for m in rules):
            continue
        ok, _ = evaluate_sla(stats, rules, headroom_ms=headroom_ms)
        if ok:
            passing.append(row)
        else:
            failing.append(row)

    best_pass = max(passing, key=lambda r: _to_float(r.get(sort_key, 0.0))) if passing else None
    first_fail = None
    if failing:
        if best_pass is not None:
            bp_qps = _to_float(best_pass.get("qps", 0.0))
            higher = [r for r in failing if _to_float(r.get("qps", 0.0)) >= bp_qps]
            first_fail = min(higher, key=lambda r: _to_float(r.get("qps", 0.0))) if higher else None
        else:
            first_fail = min(failing, key=lambda r: _to_float(r.get("qps", 0.0)))
    return best_pass, first_fail


def _interpolate_d_qps(
    best_pass: Optional[Dict[str, Any]],
    first_fail: Optional[Dict[str, Any]],
    rules: Dict[str, float],
) -> Optional[float]:
    if not best_pass or not first_fail or not rules:
        return None
    # Use the tightest single rule for simple linear interpolation estimate.
    best_metric = min(
        rules.items(),
        key=lambda kv: (kv[1] - _to_float(best_pass.get(f"tpot_{kv[0]}", 0.0))) / max(1e-9, kv[1]),
    )[0]
    limit = rules[best_metric]
    y0 = _to_float(best_pass.get(f"tpot_{best_metric}", 0.0))
    y1 = _to_float(first_fail.get(f"tpot_{best_metric}", 0.0))
    x0 = _to_float(best_pass.get("qps", 0.0))
    x1 = _to_float(first_fail.get("qps", 0.0))
    if y1 <= y0 or x1 <= x0 or not (y0 <= limit <= y1):
        return None
    frac = (limit - y0) / (y1 - y0)
    return x0 + frac * (x1 - x0)


@dataclass
class RatioCandidate:
    p_nodes: int
    d_nodes: int
    total_gpus: int
    bottleneck: str
    headroom_pct: float
    cluster_qps_ceiling: float
    cluster_qps_conservative: float
    output_tps_ceiling: float
    output_tps_conservative: float
    output_tps_per_gpu_ceiling: float
    output_tps_per_gpu_conservative: float
    total_tps_per_gpu_conservative: float
    balance_score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SizingResult:
    p_qps: float
    p_input_tps: float
    p_ttft_summary: str
    d_qps: float
    d_output_tps: float
    d_qps_interpolated: Optional[float]
    d_tpot_summary: str
    ideal_d_per_p: float
    discount: float
    input_len: int
    output_len: int
    p_gpus_per_node: int
    d_gpus_per_node: int
    p_goodput_pct: Optional[float] = None
    p_cache_hit: Optional[float] = None
    d_goodput_pct: Optional[float] = None
    d_cache_hit: Optional[float] = None
    d_transfer_peak: Optional[int] = None
    recommended: Optional[RatioCandidate] = None
    candidates: List[RatioCandidate] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def compute_sizing(
    p_rows: List[Dict[str, Any]],
    d_rows: List[Dict[str, Any]],
    cfg: BenchConfig,
) -> SizingResult:
    p_best, _ = pick_best_row(
        p_rows, "p", cfg.sla.ttft_ms, headroom_ms=cfg.sizing.kv_transfer_headroom_ms
    )
    d_best, d_fail = pick_best_row(d_rows, "d", cfg.sla.tpot_ms, headroom_ms=0.0)

    if p_best is None:
        raise ValueError("No valid P row passes the configured TTFT SLA.")
    if d_best is None:
        raise ValueError("No valid D row passes the configured TPOT SLA.")

    p_qps = _to_float(p_best["qps"])
    p_in_tps = _to_float(p_best.get("input_throughput", p_qps * cfg.workload.input_len))
    d_qps = _to_float(d_best["qps"])
    d_out_tps = _to_float(d_best.get("output_throughput", d_qps * cfg.workload.output_len))
    d_interp = _interpolate_d_qps(d_best, d_fail, cfg.sla.tpot_ms)

    ideal = p_qps / d_qps if d_qps > 0 else 0.0
    discount = cfg.sizing.discount
    in_len = int(_to_float(p_best.get("input_length", cfg.workload.input_len)))
    out_len = int(_to_float(d_best.get("output_length", cfg.workload.output_len)))
    if in_len <= 0:
        in_len = cfg.workload.input_len
    if out_len <= 0:
        out_len = cfg.workload.output_len

    # Effective per-D output TPS ratio
    tok_per_req_out = d_out_tps / d_qps if d_qps > 0 else float(out_len)

    max_side = cfg.sizing.max_nodes_per_side
    raw_pairs = set()
    if ideal >= 1.0:
        for p_n in range(1, min(4, max_side) + 1):
            for d_n in (math.floor(p_n * ideal), round(p_n * ideal), math.ceil(p_n * ideal)):
                d_n = max(1, int(d_n))
                if d_n <= max_side:
                    raw_pairs.add((p_n, d_n))
        if not raw_pairs:
            for d_n in (4, 8, 12, max_side):
                if 1 <= d_n <= max_side:
                    raw_pairs.add((1, d_n))
            raw_pairs.add((1, max(1, int(round(ideal)))))
    elif ideal > 0:
        inv = 1.0 / ideal
        for d_n in range(1, min(4, max_side) + 1):
            for p_n in (math.floor(d_n * inv), round(d_n * inv), math.ceil(d_n * inv)):
                p_n = max(1, int(p_n))
                if p_n <= max_side:
                    raw_pairs.add((p_n, d_n))
        if not raw_pairs:
            for p_n in (4, 8, 12, max_side):
                if 1 <= p_n <= max_side:
                    raw_pairs.add((p_n, 1))
            raw_pairs.add((max(1, int(round(inv))), 1))
    else:
        raw_pairs.add((1, 1))

    seen_ratios = set()
    candidates: List[RatioCandidate] = []
    for p_n, d_n in sorted(raw_pairs):
        g = math.gcd(p_n, d_n)
        red = (p_n // g, d_n // g)
        if red in seen_ratios:
            continue
        seen_ratios.add(red)
        rp, rd = red
        cap_p = rp * p_qps
        cap_d = rd * d_qps
        cap_cluster = min(cap_p, cap_d)
        if cap_p <= cap_d:
            bottleneck = "P"
            headroom_pct = ((cap_d - cap_p) / cap_d) * 100.0 if cap_d > 0 else 0.0
        else:
            bottleneck = "D"
            headroom_pct = ((cap_p - cap_d) / cap_p) * 100.0 if cap_p > 0 else 0.0
        total_gpus = rp * cfg.gpus_per_node.p + rd * cfg.gpus_per_node.d
        out_ceil = cap_cluster * tok_per_req_out
        out_cons = out_ceil * discount
        total_cons = cap_cluster * discount * (in_len + tok_per_req_out)
        # Score: maximize per-GPU throughput, gently penalize cluster scale symmetrically.
        minor_side = min(rp, rd)
        score = (out_ceil / total_gpus) * (1.0 - 0.015 * max(0, minor_side - 1))
        candidates.append(
            RatioCandidate(
                p_nodes=rp,
                d_nodes=rd,
                total_gpus=total_gpus,
                bottleneck=bottleneck,
                headroom_pct=round(headroom_pct, 1),
                cluster_qps_ceiling=round(cap_cluster, 3),
                cluster_qps_conservative=round(cap_cluster * discount, 3),
                output_tps_ceiling=round(out_ceil, 1),
                output_tps_conservative=round(out_cons, 1),
                output_tps_per_gpu_ceiling=round(out_ceil / total_gpus, 2),
                output_tps_per_gpu_conservative=round(out_cons / total_gpus, 2),
                total_tps_per_gpu_conservative=round(total_cons / total_gpus, 1),
                balance_score=round(score, 4),
            )
        )

    candidates.sort(key=lambda c: (-c.balance_score, c.total_gpus))
    recommended = candidates[0] if candidates else None

    p_ttft_sum = (
        f"mean={_to_float(p_best.get('ttft_mean')):.1f}ms, "
        f"p90={_to_float(p_best.get('ttft_p90')):.1f}ms, "
        f"p99={_to_float(p_best.get('ttft_p99')):.1f}ms"
    )
    d_tpot_sum = (
        f"mean={_to_float(d_best.get('tpot_mean')):.2f}ms, "
        f"p90={_to_float(d_best.get('tpot_p90')):.2f}ms, "
        f"p99={_to_float(d_best.get('tpot_p99')):.2f}ms"
    )

    p_goodput = _to_opt_float(p_best.get("goodput_pct"))
    p_hit = _to_opt_float(p_best.get("actual_cache_hit"))
    d_goodput = _to_opt_float(d_best.get("goodput_pct"))
    d_hit = _to_opt_float(d_best.get("actual_cache_hit"))
    d_xfer_best = _to_opt_float(d_best.get("decode_transfer_peak"))

    notes: List[str] = []
    if d_interp and d_interp > d_qps * 1.05:
        notes.append(
            f"Interpolated D SLA limit is ~{d_interp:.2f} QPS ({d_interp * tok_per_req_out:.0f} tok/s), "
            f"which is {((d_interp / d_qps) - 1) * 100:.0f}% above the best measured PASS point ({d_qps:.2f} QPS). "
            "Consider testing finer D concurrencies around that point."
        )
    if (
        (p_goodput is not None and p_goodput < 99.5 and "mean" in cfg.sla.ttft_ms)
        or (d_goodput is not None and d_goodput < 99.5 and "mean" in cfg.sla.tpot_ms)
    ):
        notes.append(
            "Goodput% measures per-request compliance against the configured SLA threshold, "
            "which is stricter than aggregate mean SLA (a step can pass mean SLA with <100% goodput)."
        )
    max_xfer_q = max((_to_float(r.get("decode_transfer_peak"), 0.0) for r in d_rows), default=0.0)
    if max_xfer_q >= 4:
        notes.append(
            f"Observed D-side KV transfer queue buildup (peak decode_transfer_queue={int(max_xfer_q)}). "
            "Check P->D RoCE/RDMA bandwidth, QoS, or transfer concurrency tuning."
        )
    max_prealloc_q = max((_to_float(r.get("decode_prealloc_peak"), 0.0) for r in d_rows), default=0.0)
    if max_prealloc_q >= 4:
        valid_d = sorted(
            [r for r in d_rows if _to_bool(r.get("valid", True), True)],
            key=lambda r: _to_float(r.get("target_concurrency", r.get("concurrency", 0))),
        )
        kv_bound = (
            len(valid_d) >= 2
            and _to_float(valid_d[-1].get("decode_prealloc_peak"), 0.0) >= 4
            and _to_float(valid_d[-1].get("qps"), 0.0) <= _to_float(valid_d[-2].get("qps"), 0.0) * 1.05
        )
        if kv_bound:
            eff_slots = _to_float(valid_d[-1].get("server_running_mean"), 0.0)
            slot_str = f" (effective running slots ~{eff_slots:.1f})" if eff_slots > 0 else ""
            drc_hint = (
                " For cached long-context workloads, enabling --disaggregation-decode-enable-radix-cache on D "
                "can share prefix KV pages and unlock higher concurrency."
                if cfg.workload.p_cache_hit >= 0.5 and cfg.workload.input_len >= 32768
                else ""
            )
            notes.append(
                f"D-side appears KV-capacity bound{slot_str}: peak decode_prealloc_queue={int(max_prealloc_q)} "
                f"and QPS plateaued at higher concurrency. Increase KV memory headroom or DP size to scale further.{drc_hint}"
            )
        else:
            notes.append(
                f"Observed D-side KV prealloc queue buildup (peak decode_prealloc_queue={int(max_prealloc_q)}). "
                "Consider increasing D KV memory headroom or reducing max concurrency."
            )
    d_spec_lens = [_to_opt_float(r.get("spec_accept_length")) for r in d_rows]
    d_spec_vals = [v for v in d_spec_lens if v is not None and v > 0]
    if d_spec_vals and not cfg.workload.dataset_path:
        avg_sal = sum(d_spec_vals) / len(d_spec_vals)
        notes.append(
            f"Speculative decoding active on D (measured avg accept length={avg_sal:.2f} on synthetic prompts). "
            "On real-world workloads with higher acceptance rates, D throughput will be higher "
            "(or set a fixed SGLANG_SIMULATE_ACC_LEN to simulate real-world acceptance rates)."
        )
    max_kv_usage = max((_to_float(r.get("server_token_usage_peak"), 0.0) for r in d_rows), default=0.0)
    if max_kv_usage >= 0.95:
        notes.append(
            f"Peak D-side KV token usage reached {max_kv_usage:.0%}; near retraction threshold."
        )
    if cfg.sizing.kv_transfer_headroom_ms > 0:
        notes.append(
            f"Included {cfg.sizing.kv_transfer_headroom_ms:.0f}ms TTFT headroom for real-cluster KV transfer."
        )
    notes.append(
        f"Conservative numbers apply discount={discount:.2f} to account for router skew, "
        "arrival jitter, and KV transfer overhead in multi-node PD."
    )

    return SizingResult(
        p_qps=round(p_qps, 3),
        p_input_tps=round(p_in_tps, 1),
        p_ttft_summary=p_ttft_sum,
        d_qps=round(d_qps, 3),
        d_output_tps=round(d_out_tps, 1),
        d_qps_interpolated=round(d_interp, 3) if d_interp is not None else None,
        d_tpot_summary=d_tpot_sum,
        ideal_d_per_p=round(ideal, 2),
        discount=discount,
        input_len=in_len,
        output_len=out_len,
        p_gpus_per_node=cfg.gpus_per_node.p,
        d_gpus_per_node=cfg.gpus_per_node.d,
        p_goodput_pct=round(p_goodput, 1) if p_goodput is not None else None,
        p_cache_hit=round(p_hit, 4) if p_hit is not None else None,
        d_goodput_pct=round(d_goodput, 1) if d_goodput is not None else None,
        d_cache_hit=round(d_hit, 4) if d_hit is not None else None,
        d_transfer_peak=int(d_xfer_best) if d_xfer_best is not None else None,
        recommended=recommended,
        candidates=candidates[:6],
        notes=notes,
    )

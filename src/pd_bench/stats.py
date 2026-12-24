"""Exact latency/throughput aggregation, flexible SLA evaluation, and anomaly flags."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .config import BenchConfig
from .metrics import MetricsDelta


@dataclass
class RequestRecord:
    req_index: int
    t_send: float
    t_first: Optional[float]
    t_end: float
    prompt_tokens: int
    expected_prompt_tokens: int
    completion_tokens: int
    expected_output_tokens: int
    cached_tokens: Optional[int]
    ttft_ms: Optional[float]
    tpot_ms: Optional[float]
    e2e_ms: float
    itl_ms: List[float] = field(default_factory=list)
    success: bool = False
    error: str = ""
    in_steady_window: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def summarize_dist(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "min": min(values),
        "max": max(values),
    }


def evaluate_sla(
    stats: Dict[str, float],
    rules: Dict[str, float],
    headroom_ms: float = 0.0,
    label_prefix: str = "",
) -> tuple[bool, List[str]]:
    """Evaluate ONLY the metrics specified in rules (e.g. mean only, p90 only, or multiple)."""
    violations: List[str] = []
    for metric, limit in rules.items():
        key = f"{label_prefix}{metric}" if label_prefix else metric
        if metric not in stats:
            violations.append(f"{key}: missing metric")
            continue
        actual = stats[metric] + headroom_ms
        if actual > limit:
            if headroom_ms > 0:
                violations.append(
                    f"{key}={actual:.2f}ms (raw={stats.get(metric, 0.0):.2f}+{headroom_ms:.0f}) > {limit:.2f}ms"
                )
            else:
                violations.append(f"{key}={actual:.2f}ms > {limit:.2f}ms")
    return len(violations) == 0, violations


@dataclass
class StepSummary:
    role: str
    target_rps: Optional[float]
    target_concurrency: int
    window_duration_s: float
    total_requests: int
    successful_requests: int
    failed_requests: int
    error_rate: float
    qps: float
    goodput_qps: float
    goodput_pct: float
    scheduled_rps: float
    actual_send_rps: float
    input_throughput: float
    output_throughput: float
    actual_concurrency: float
    effective_decode_conc: float
    ttft_mean: float
    ttft_p50: float
    ttft_p90: float
    ttft_p95: float
    ttft_p99: float
    tpot_mean: float
    tpot_p50: float
    tpot_p90: float
    tpot_p95: float
    tpot_p99: float
    itl_p99: float
    e2e_mean: float
    target_cache_hit: float
    actual_cache_hit: Optional[float]
    server_running_peak: Optional[float]
    server_running_mean: Optional[float]
    server_queue_peak: Optional[float]
    server_token_usage_peak: Optional[float]
    decode_prealloc_peak: Optional[float]
    decode_transfer_peak: Optional[float]
    retracted_delta: Optional[float]
    transfer_failed_delta: Optional[float]
    sla_pass: bool
    sla_violations: str
    valid: bool
    flags: str
    raw_path: str = ""
    spec_accept_length: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def aggregate_step(
    role: str,
    records: List[RequestRecord],
    target_rps: Optional[float],
    target_concurrency: int,
    cfg: BenchConfig,
    metrics_delta: Optional[MetricsDelta] = None,
    server_max_running: Optional[int] = None,
    send_duration_s: Optional[float] = None,
    raw_path: str = "",
    target_cache_hit_override: Optional[float] = None,
) -> StepSummary:
    steady = [r for r in records if r.in_steady_window]
    if not steady:
        steady = records

    total = len(steady)
    ok_recs = [r for r in steady if r.success]
    fail_recs = [r for r in steady if not r.success]
    err_rate = (len(fail_recs) / total) if total > 0 else 1.0

    span_recs = ok_recs if ok_recs else steady
    if span_recs:
        win_start = min(r.t_send for r in span_recs)
        win_end = max(r.t_end for r in span_recs)
        win_dur = max(1e-6, win_end - win_start)
    else:
        win_dur = 1e-6

    qps = len(ok_recs) / win_dur if win_dur > 0 else 0.0
    if send_duration_s and send_duration_s > 0:
        scheduled_rps = len(records) / send_duration_s
    else:
        scheduled_rps = total / win_dur if win_dur > 0 else 0.0
    if len(records) >= 2:
        send_span = max(r.t_send for r in records) - min(r.t_send for r in records)
        actual_send_rps = (len(records) - 1) / send_span if send_span > 1e-6 else scheduled_rps
    else:
        actual_send_rps = scheduled_rps

    total_in = sum(r.prompt_tokens for r in ok_recs)
    total_out = sum(r.completion_tokens for r in ok_recs)
    in_tps = total_in / win_dur
    out_tps = total_out / win_dur

    total_busy_s = sum(r.e2e_ms / 1000.0 for r in ok_recs)
    actual_conc = total_busy_s / win_dur if win_dur > 0 else 0.0

    ttft_vals = [r.ttft_ms for r in ok_recs if r.ttft_ms is not None]
    tpot_vals = [r.tpot_ms for r in ok_recs if r.tpot_ms is not None]
    e2e_vals = [r.e2e_ms for r in ok_recs]
    all_itls: List[float] = []
    for r in ok_recs:
        all_itls.extend(r.itl_ms)

    ttft = summarize_dist(ttft_vals)
    tpot = summarize_dist(tpot_vals)
    e2e = summarize_dist(e2e_vals)
    itl = summarize_dist(all_itls)

    eff_decode_conc = out_tps * (tpot["mean"] / 1000.0) if tpot["mean"] > 0 else 0.0

    # Per-request Goodput: fraction of requests meeting per-request TTFT / TPOT limits
    ttft_lim = min(cfg.sla.ttft_ms.values()) if cfg.sla.ttft_ms else None
    tpot_lim = min(cfg.sla.tpot_ms.values()) if cfg.sla.tpot_ms else None
    headroom = cfg.sizing.kv_transfer_headroom_ms if role == "p" else 0.0
    good_count = 0
    for r in ok_recs:
        ok_req = True
        if role in ("p", "single") and ttft_lim is not None:
            if r.ttft_ms is None or (r.ttft_ms + headroom) > ttft_lim:
                ok_req = False
        if role in ("d", "single") and tpot_lim is not None:
            if r.tpot_ms is None or r.tpot_ms > tpot_lim:
                ok_req = False
        if ok_req:
            good_count += 1
    goodput_pct = (good_count / total) * 100.0 if total > 0 else 0.0
    goodput_qps = good_count / win_dur if win_dur > 0 else 0.0

    violations: List[str] = []
    flags: List[str] = []
    if not ok_recs:
        flags.append("NO_SUCCESS")

    missing_ttft = role in ("p", "single") and bool(cfg.sla.ttft_ms) and not ttft_vals
    missing_tpot = role in ("d", "single") and bool(cfg.sla.tpot_ms) and not tpot_vals
    if missing_ttft:
        flags.append("MISSING_TTFT_SAMPLES")
        violations.append("ttft: no valid samples")
    if missing_tpot:
        flags.append("MISSING_TPOT_SAMPLES")
        violations.append("tpot: no valid samples")

    if role == "p":
        ok_p, v_p = evaluate_sla(ttft, cfg.sla.ttft_ms, headroom_ms=cfg.sizing.kv_transfer_headroom_ms, label_prefix="ttft_")
        sla_pass = ok_p and not missing_ttft
        violations.extend(v_p)
    elif role == "d":
        ok_d, v_d = evaluate_sla(tpot, cfg.sla.tpot_ms, label_prefix="tpot_")
        sla_pass = ok_d and not missing_tpot
        violations.extend(v_d)
    else:
        ok_p, v_p = evaluate_sla(ttft, cfg.sla.ttft_ms, label_prefix="ttft_")
        ok_d, v_d = evaluate_sla(tpot, cfg.sla.tpot_ms, label_prefix="tpot_")
        sla_pass = ok_p and ok_d and not missing_ttft and not missing_tpot
        violations.extend(v_p + v_d)
    if err_rate > cfg.workload.max_error_rate:
        flags.append(f"ERROR_RATE_HIGH({err_rate:.1%})")
    timeout_fails = [
        r for r in fail_recs
        if (r.error and "timeout" in r.error.lower())
        or (r.e2e_ms >= cfg.workload.request_timeout_s * 950.0)
    ]
    if timeout_fails:
        flags.append(f"TIMEOUT_OUTLIER({len(timeout_fails)})")

    if role in ("d", "single") and ok_recs and not cfg.workload.dataset_path:
        mismatched = sum(
            1 for r in ok_recs if r.completion_tokens != r.expected_output_tokens
        )
        if mismatched / len(ok_recs) > 0.05:
            flags.append(f"OUTPUT_LEN_MISMATCH({mismatched}/{len(ok_recs)})")

    target_hit = (
        target_cache_hit_override
        if target_cache_hit_override is not None
        else cfg.workload.target_hit_rate(role)
    )
    want_cache = target_hit > 0.0
    actual_hit: Optional[float] = None
    if metrics_delta is not None:
        if metrics_delta.counter_reset:
            flags.append("COUNTER_RESET")
        actual_hit = metrics_delta.actual_cache_hit_rate
        if metrics_delta.delta_retracted_total and metrics_delta.delta_retracted_total > 0:
            flags.append(f"KV_RETRACTION({int(metrics_delta.delta_retracted_total)})")
        if (
            (metrics_delta.delta_transfer_failed and metrics_delta.delta_transfer_failed > 0)
            or (metrics_delta.delta_bootstrap_failed and metrics_delta.delta_bootstrap_failed > 0)
        ):
            flags.append("TRANSFER_FAILED")
        if metrics_delta.peak_token_usage is not None and metrics_delta.peak_token_usage >= 0.95:
            flags.append(f"TOKEN_USAGE_CRITICAL({metrics_delta.peak_token_usage:.2f})")
        if metrics_delta.peak_decode_prealloc is not None and metrics_delta.peak_decode_prealloc >= 4:
            flags.append(f"DECODE_PREALLOC_QUEUE({int(metrics_delta.peak_decode_prealloc)})")
        if metrics_delta.peak_decode_transfer is not None and metrics_delta.peak_decode_transfer >= 4:
            flags.append(f"DECODE_TRANSFER_QUEUE({int(metrics_delta.peak_decode_transfer)})")

    if cfg.endpoints.p_metrics is not None and not cfg.workload.dataset_path:
        if actual_hit is None:
            if want_cache:
                flags.append("CACHE_COUNTER_MISSING")
        else:
            if want_cache:
                if abs(actual_hit - target_hit) > cfg.workload.cache_hit_tol:
                    flags.append(
                        f"CACHE_HIT_MISMATCH({actual_hit:.3f}!={target_hit:.3f})"
                    )
            else:
                if actual_hit > 0.005:
                    flags.append(f"UNEXPECTED_CACHE_HIT({actual_hit:.3f})")

    if role == "p" and target_rps is not None and target_rps > 0:
        if actual_send_rps < 0.95 * target_rps:
            flags.append(f"CLIENT_BOTTLENECK({actual_send_rps:.2f}<{target_rps:.2f})")

    if role in ("d", "single") and target_concurrency > 0:
        if server_max_running is not None and server_max_running < target_concurrency:
            flags.append(f"MAX_RUNNING_CAPPED({server_max_running}<{target_concurrency})")
        min_ratio = cfg.sweep.d.min_conc_ratio if role == "d" else cfg.sweep.single.min_conc_ratio
        effective_conc = actual_conc
        if metrics_delta is not None and metrics_delta.mean_running_reqs is not None:
            effective_conc = max(actual_conc, metrics_delta.mean_running_reqs)
        if effective_conc < min_ratio * target_concurrency:
            flags.append(
                f"CONC_NOT_SATURATED({effective_conc:.1f}<{min_ratio * target_concurrency:.1f})"
            )

    hard_prefixes = (
        "NO_SUCCESS",
        "MISSING_TTFT_SAMPLES",
        "MISSING_TPOT_SAMPLES",
        "ERROR_RATE_HIGH",
        "CACHE_COUNTER_MISSING",
        "CACHE_HIT_MISMATCH",
        "UNEXPECTED_CACHE_HIT",
        "CLIENT_BOTTLENECK",
        "MAX_RUNNING_CAPPED",
        "CONC_NOT_SATURATED",
        "KV_RETRACTION",
        "TRANSFER_FAILED",
        "COUNTER_RESET",
    )
    valid = not any(f.startswith(hard_prefixes) for f in flags)

    return StepSummary(
        role=role,
        target_rps=target_rps,
        target_concurrency=target_concurrency,
        window_duration_s=round(win_dur, 2),
        total_requests=total,
        successful_requests=len(ok_recs),
        failed_requests=len(fail_recs),
        error_rate=round(err_rate, 4),
        qps=round(qps, 4),
        goodput_qps=round(goodput_qps, 4),
        goodput_pct=round(goodput_pct, 2),
        scheduled_rps=round(scheduled_rps, 4),
        actual_send_rps=round(actual_send_rps, 4),
        input_throughput=round(in_tps, 2),
        output_throughput=round(out_tps, 2),
        actual_concurrency=round(actual_conc, 2),
        effective_decode_conc=round(eff_decode_conc, 2),
        ttft_mean=round(ttft["mean"], 2),
        ttft_p50=round(ttft["p50"], 2),
        ttft_p90=round(ttft["p90"], 2),
        ttft_p95=round(ttft["p95"], 2),
        ttft_p99=round(ttft["p99"], 2),
        tpot_mean=round(tpot["mean"], 2),
        tpot_p50=round(tpot["p50"], 2),
        tpot_p90=round(tpot["p90"], 2),
        tpot_p95=round(tpot["p95"], 2),
        tpot_p99=round(tpot["p99"], 2),
        itl_p99=round(itl["p99"], 2),
        e2e_mean=round(e2e["mean"], 2),
        target_cache_hit=round(target_hit, 4),
        actual_cache_hit=round(actual_hit, 4) if actual_hit is not None else None,
        server_running_peak=metrics_delta.peak_running_reqs if metrics_delta else None,
        server_running_mean=(
            round(metrics_delta.mean_running_reqs, 2)
            if metrics_delta and metrics_delta.mean_running_reqs is not None
            else None
        ),
        server_queue_peak=metrics_delta.peak_queue_reqs if metrics_delta else None,
        server_token_usage_peak=(
            round(metrics_delta.peak_token_usage, 4)
            if metrics_delta and metrics_delta.peak_token_usage is not None
            else None
        ),
        decode_prealloc_peak=metrics_delta.peak_decode_prealloc if metrics_delta else None,
        decode_transfer_peak=metrics_delta.peak_decode_transfer if metrics_delta else None,
        retracted_delta=metrics_delta.delta_retracted_total if metrics_delta else None,
        transfer_failed_delta=(
            (metrics_delta.delta_transfer_failed or 0.0)
            + (metrics_delta.delta_bootstrap_failed or 0.0)
            if metrics_delta
            and (
                metrics_delta.delta_transfer_failed is not None
                or metrics_delta.delta_bootstrap_failed is not None
            )
            else None
        ),
        spec_accept_length=(
            round(metrics_delta.mean_spec_accept_length, 3)
            if metrics_delta and metrics_delta.mean_spec_accept_length is not None
            else None
        ),
        sla_pass=sla_pass,
        sla_violations="; ".join(violations),
        valid=valid,
        flags="; ".join(flags),
        raw_path=raw_path,
    )

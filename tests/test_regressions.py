from pd_bench.calculator import compute_sizing
from pd_bench.config import BenchConfig, EndpointsConfig, GpusConfig, SLAConfig, SizingConfig, WorkloadConfig
from pd_bench.payloads import _template_overheads
from pd_bench.stats import RequestRecord, aggregate_step


def test_send_rps_uses_all_sent_records_not_just_steady():
    """Regression: trimming warmup must not falsely trigger CLIENT_BOTTLENECK."""
    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        workload=WorkloadConfig(input_len=100, output_len=1, p_cache_hit=0.0, allow_fake_prompt=True),
        sla=SLAConfig(ttft_ms={"mean": 1000.0}),
    )
    # 10 total sent over 10s (actual send_rps = 1.0 == target_rps = 1.0),
    # with first 3 requests trimmed as warmup (only 7 steady).
    recs = [
        RequestRecord(
            req_index=i, t_send=float(i), t_first=float(i) + 0.1, t_end=float(i) + 0.15,
            prompt_tokens=100, expected_prompt_tokens=100,
            completion_tokens=1, expected_output_tokens=1,
            cached_tokens=0, ttft_ms=100.0, tpot_ms=None, e2e_ms=150.0,
            success=True, in_steady_window=(i >= 3),
        )
        for i in range(10)
    ]
    s = aggregate_step("p", recs, target_rps=1.0, target_concurrency=16, cfg=cfg, send_duration_s=10.0)
    assert s.scheduled_rps == 1.0 and abs(s.actual_send_rps - 1.0) < 1e-6
    assert "CLIENT_BOTTLENECK" not in s.flags


def test_calculator_symmetric_for_p_heavy_nocache_ratios():
    """Regression: when P is much slower than D (e.g. 5P1D / 6P1D), search must find >4 P nodes."""
    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        gpus_per_node=GpusConfig(p=8, d=8),
        workload=WorkloadConfig(input_len=102400, output_len=1024, p_cache_hit=0.0, allow_fake_prompt=True),
        sla=SLAConfig(ttft_ms={"mean": 4000.0}, tpot_ms={"mean": 20.0}),
        sizing=SizingConfig(discount=0.90),
    )
    p_rows = [{"qps": "0.20", "input_throughput": "20480", "ttft_mean": "3500", "valid": "True"}]
    d_rows = [{"concurrency": "64", "qps": "1.00", "output_throughput": "1024", "tpot_mean": "17.0", "valid": "True"}]
    res = compute_sizing(p_rows, d_rows, cfg)
    assert res.recommended is not None
    assert (res.recommended.p_nodes, res.recommended.d_nodes) == (5, 1)


def test_template_overheads_split_pre_and_post():
    """Regression: pre_overhead and post_overhead must be separated so prefix aligns to page_size."""
    class _FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [101, 102, 103] if "PDBENCH_MARKER_XYZ" in text else [1, 2]

        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True):
            # 4 pre tokens + 3 marker tokens + 5 post tokens
            return [10, 11, 12, 13, 101, 102, 103, 20, 21, 22, 23, 24]

    pre, post = _template_overheads(_FakeTok())
    assert pre == 4
    assert post == 5


def test_vllm_prometheus_metrics_auto_detected():
    from pd_bench.metrics import MetricsSnapshot, compute_delta

    vllm_before = """
vllm:num_requests_running{model_name="m"} 12.0
vllm:num_requests_waiting{model_name="m"} 0.0
vllm:kv_cache_usage_perc{model_name="m"} 0.45
vllm:num_preemptions_total{model_name="m"} 1.0
vllm:prefix_cache_hits_total{model_name="m"} 900.0
vllm:prefix_cache_queries_total{model_name="m"} 1000.0
"""
    vllm_after = """
vllm:num_requests_running{model_name="m"} 24.0
vllm:num_requests_waiting{model_name="m"} 2.0
vllm:kv_cache_usage_perc{model_name="m"} 0.72
vllm:num_preemptions_total{model_name="m"} 3.0
vllm:prefix_cache_hits_total{model_name="m"} 1800.0
vllm:prefix_cache_queries_total{model_name="m"} 2000.0
"""
    b = MetricsSnapshot.from_text(vllm_before)
    a = MetricsSnapshot.from_text(vllm_after)
    d = compute_delta(b, a, [b, a])
    assert d.actual_cache_hit_rate == 0.9
    assert d.peak_running_reqs == 24.0
    assert d.peak_queue_reqs == 2.0
    assert d.peak_token_usage == 0.72
    assert d.delta_retracted_total == 2.0


def test_goodput_and_uniform_arrival_config(tmp_path):
    from pd_bench.config import load_config

    import math

    # Default arrival is uniform (burstiness = inf)
    f_def = tmp_path / "def.yaml"
    f_def.write_text(
        "endpoints:\n  router: http://127.0.0.1:30000\nallow_fake_prompt: true\n"
        "sla: { ttft_mean: 200 }\n",
        encoding="utf-8",
    )
    cfg = load_config(f_def)
    assert math.isinf(cfg.sweep.p.burstiness)

    # Explicit poisson arrival sets burstiness = 1.0
    f_p = tmp_path / "p.yaml"
    f_p.write_text(
        "endpoints:\n  router: http://127.0.0.1:30000\nallow_fake_prompt: true\n"
        "sweep:\n  p:\n    arrival: poisson\n",
        encoding="utf-8",
    )
    assert load_config(f_p).sweep.p.burstiness == 1.0

    recs = [
        RequestRecord(0, 0.0, 0.1, 0.12, 100, 100, 1, 1, 0, 100.0, None, 120.0, success=True),
        RequestRecord(1, 0.5, 0.65, 0.68, 100, 100, 1, 1, 0, 150.0, None, 180.0, success=True),
        RequestRecord(2, 1.0, 1.35, 1.38, 100, 100, 1, 1, 0, 350.0, None, 380.0, success=True),
        RequestRecord(3, 1.5, 1.65, 1.68, 100, 100, 1, 1, 0, 150.0, None, 180.0, success=True),
    ]
    s = aggregate_step("p", recs, target_rps=2.0, target_concurrency=16, cfg=cfg, send_duration_s=2.0)
    assert s.goodput_pct == 75.0
    assert s.goodput_qps > 0


def test_empty_tpot_samples_never_pass_sla():
    """Regression: 200 OK responses with only 1 token (tpot_ms=None) must FAIL SLA and be INVALID."""
    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        workload=WorkloadConfig(input_len=100, output_len=16, p_cache_hit=0.0, allow_fake_prompt=True),
        sla=SLAConfig(tpot_ms={"mean": 20.0}),
    )
    recs = [
        RequestRecord(i, float(i), float(i) + 0.1, float(i) + 0.12, 100, 100, 1, 16, 0, 100.0, None, 120.0, success=True)
        for i in range(4)
    ]
    s = aggregate_step("d", recs, None, 4, cfg)
    assert s.sla_pass is False
    assert s.valid is False
    assert "MISSING_TPOT_SAMPLES" in s.flags


def test_cache_counter_missing_and_semaphore_bottleneck_are_invalid():
    """Regression: missing cache counter and post-semaphore dispatch slowdown must mark INVALID."""
    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000", p_metrics="http://127.0.0.1:32024"),
        workload=WorkloadConfig(input_len=100, output_len=1, p_cache_hit=0.90, allow_fake_prompt=True),
        sla=SLAConfig(ttft_ms={"mean": 500.0}),
    )
    # Scheduled in 2.0s (scheduled_rps=2.0 == target_rps=2.0), but semaphore delayed real HTTP t_send over 6.0s (actual_send_rps=0.5)!
    recs = [
        RequestRecord(i, i * 2.0, i * 2.0 + 0.1, i * 2.0 + 0.12, 100, 100, 1, 1, None, 100.0, None, 120.0, success=True)
        for i in range(4)
    ]
    s = aggregate_step("p", recs, target_rps=2.0, target_concurrency=4, cfg=cfg, send_duration_s=2.0)
    assert s.scheduled_rps == 2.0
    assert s.actual_send_rps == 0.5
    assert s.valid is False
    assert "CLIENT_BOTTLENECK" in s.flags
    assert "CACHE_COUNTER_MISSING" in s.flags


def test_tp_replicated_gauges_not_multiplied_by_tp_size():
    """Regression: SGLang exports num_running_reqs/token_usage per tp_rank; must not sum across ranks."""
    from pd_bench.metrics import MetricsSnapshot

    prom = "\n".join(
        [
            f'sglang:num_running_reqs{{engine_type="prefill",tp_rank="{r}"}} 1.0'
            for r in range(8)
        ]
        + [
            f'sglang:token_usage{{engine_type="prefill",tp_rank="{r}"}} 0.25'
            for r in range(8)
        ]
    )
    snap = MetricsSnapshot.from_text(prom, engine_type="prefill")
    assert snap.running_reqs == 1.0
    assert snap.token_usage == 0.25


def test_dp_sharded_gauges_sum_across_dp_ranks():
    """Regression: D node with dp_rank=0..7 reports per-DP running_reqs; must sum to 32 while keeping token_usage <= 1.0."""
    from pd_bench.metrics import MetricsSnapshot

    prom = "\n".join(
        [
            f'sglang:num_running_reqs{{dp_rank="{r}",engine_type="decode",pp_rank="0",tp_rank="{r}"}} 4.0'
            for r in range(8)
        ]
        + [
            f'sglang:token_usage{{dp_rank="{r}",engine_type="decode",pp_rank="0",tp_rank="{r}"}} 0.07'
            for r in range(8)
        ]
    )
    snap = MetricsSnapshot.from_text(prom, engine_type="decode")
    assert snap.running_reqs == 32.0
    assert snap.token_usage == 0.07


def test_conc_expansion_skips_past_invalid_higher_point():
    """Regression: if conc=16 PASS and conc=32 INVALID, auto-expand must go >32, not back to 24."""
    from pd_bench.cli import next_boundary_conc
    from test_auto_expand import _mk_summary

    s = [
        _mk_summary(role="d", conc=16, sla_pass=True, valid=True),
        _mk_summary(role="d", conc=32, sla_pass=True, valid=False, flags="CONC_NOT_SATURATED"),
    ]
    nxt, _ = next_boundary_conc(s, max_conc=256)
    assert nxt == 48


def test_sizing_report_notes_include_transfer_queue_and_kv_usage():
    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        gpus_per_node=GpusConfig(p=8, d=8),
        workload=WorkloadConfig(input_len=102400, output_len=1024, p_cache_hit=0.90, allow_fake_prompt=True),
        sla=SLAConfig(ttft_ms={"mean": 4000.0}, tpot_ms={"mean": 20.0}),
    )
    p_rows = [{"qps": "3.63", "input_throughput": "371974", "ttft_mean": "2581", "valid": "True"}]
    d_rows = [{
        "concurrency": "48", "qps": "1.78", "output_throughput": "1821", "tpot_mean": "17.64",
        "decode_transfer_peak": "14", "server_token_usage_peak": "0.96", "valid": "True",
    }]
    res = compute_sizing(p_rows, d_rows, cfg)
    joined = " ".join(res.notes)
    assert "decode_transfer_queue=14" in joined
    assert "96%" in joined


def test_offline_csv_missing_required_sla_column_never_passes():
    """Regression: CSV row missing e.g. tpot_p99 must be skipped as unverified, never treated as 0."""
    from pd_bench.calculator import pick_best_row
    from pd_bench.stats import evaluate_sla

    ok, viol = evaluate_sla({"mean": 15.0}, {"p99": 30.0}, label_prefix="tpot_")
    assert ok is False and "missing metric" in viol[0]

    rows = [
        {"qps": "2.0", "tpot_mean": "15.0", "valid": "True"},  # missing tpot_p99 -> unverified
        {"qps": "1.5", "tpot_mean": "16.0", "tpot_p99": "25.0", "valid": "True"},
    ]
    best, _ = pick_best_row(rows, "d", {"p99": 30.0})
    assert best is not None and best["qps"] == "1.5"


def test_preflight_d_kv_estimate_accounts_for_dp_size():
    """Regression: D max_total_num_tokens is per DP rank; dp_size=8 / attn_dp_size=8 must not false-warn at conc=64."""
    from pd_bench.metrics import inspect_server_info

    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        workload=WorkloadConfig(input_len=102400, output_len=1024, p_cache_hit=0.90, d_feed_cache_hit=0.99, allow_fake_prompt=True),
    )
    # 64 / 8 = 8 reqs/rank -> 827K << 5.8M -> no KV warning (both dp_size=8 and attn_dp_size=8 with dp_size=1)
    _, warns_dp8 = inspect_server_info(
        {"max_running_requests": 256, "disable_radix_cache": True, "max_total_num_tokens": 5800704, "dp_size": 8},
        "d", cfg, 64, test_role="d",
    )
    assert not any("max_total_num_tokens" in w for w in warns_dp8)

    _, warns_attn_dp8 = inspect_server_info(
        {"max_running_requests": 256, "disable_radix_cache": True, "max_total_num_tokens": 5800704, "dp_size": 1, "attn_dp_size": 8},
        "d", cfg, 128, test_role="d",
    )
    assert not any("max_total_num_tokens" in w for w in warns_attn_dp8)

    # dp_size=1 -> 64 * 103424 = 6.6M > 95% of 5.8M -> warns
    _, warns_dp1 = inspect_server_info(
        {"max_running_requests": 256, "disable_radix_cache": True, "max_total_num_tokens": 5800704, "dp_size": 1},
        "d", cfg, 64, test_role="d",
    )
    assert any("max_total_num_tokens" in w for w in warns_dp1)


def test_report_surfaces_goodput_cache_hit_and_mean_sla_note(tmp_path):
    from pd_bench.report import write_sizing_report

    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        gpus_per_node=GpusConfig(p=8, d=8),
        workload=WorkloadConfig(input_len=102400, output_len=1024, p_cache_hit=0.90, allow_fake_prompt=True),
        sla=SLAConfig(ttft_ms={"mean": 4000.0}, tpot_ms={"mean": 20.0}),
    )
    p_rows = [{
        "qps": "3.63", "input_throughput": "371974", "ttft_mean": "2581",
        "goodput_pct": "100.0", "actual_cache_hit": "0.900", "valid": "True",
    }]
    d_rows = [{
        "concurrency": "48", "qps": "1.78", "output_throughput": "1821", "tpot_mean": "17.64",
        "goodput_pct": "77.9", "actual_cache_hit": "0.999", "decode_transfer_peak": "14", "valid": "True",
    }]
    res = compute_sizing(p_rows, d_rows, cfg)
    assert res.p_goodput_pct == 100.0
    assert res.d_goodput_pct == 77.9
    assert any("Goodput%" in n for n in res.notes)

    md = tmp_path / "report.md"
    write_sizing_report(md, res, cfg, "p.csv", "d.csv")
    text = md.read_text(encoding="utf-8")
    assert "goodput=100.0%" in text
    assert "hit=90.0%" in text
    assert "goodput=77.9%" in text
    assert "xfer_q_peak=14" in text


def test_extreme_ratio_fallback_candidates():
    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        gpus_per_node=GpusConfig(p=8, d=8),
        workload=WorkloadConfig(input_len=512, output_len=8192, p_cache_hit=0.0, allow_fake_prompt=True),
        sla=SLAConfig(ttft_ms={"p90": 2000.0}, tpot_ms={"p90": 35.0}),
    )
    p_rows = [{"qps": "59.36", "input_throughput": "30513", "ttft_p90": "1325.9", "valid": "True"}]
    d_rows = [{"concurrency": "256", "qps": "0.756", "output_throughput": "6186", "tpot_p90": "33.57", "valid": "True"}]
    res = compute_sizing(p_rows, d_rows, cfg)
    assert res.recommended is not None
    assert len(res.candidates) >= 4
    labels = {f"{c.p_nodes}P{c.d_nodes}D" for c in res.candidates}
    assert "1P16D" in labels
    assert "1P79D" in labels


def test_server_running_mean_prevents_false_conc_not_saturated():
    from pd_bench.metrics import MetricsDelta

    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        workload=WorkloadConfig(input_len=512, output_len=8192, p_cache_hit=0.0, allow_fake_prompt=True),
        sla=SLAConfig(tpot_ms={"p90": 35.0}),
    )
    # 10 requests over 10s with 4.3s e2e => actual_conc = 4.3 (< 0.7 * 10 = 7.0), but server_running_mean = 8.4
    recs = [
        RequestRecord(
            req_index=i, t_send=0.0 + i * 0.5, t_first=0.1 + i * 0.5, t_end=4.3 + i * 0.5,
            prompt_tokens=512, expected_prompt_tokens=512, completion_tokens=8192,
            expected_output_tokens=8192, cached_tokens=None, ttft_ms=100.0, tpot_ms=15.0,
            e2e_ms=4300.0, success=True, in_steady_window=True,
        )
        for i in range(10)
    ]
    delta = MetricsDelta(mean_running_reqs=8.4, peak_running_reqs=10.0)
    summary = aggregate_step(
        role="d", records=recs, target_rps=None, target_concurrency=10, cfg=cfg,
        metrics_delta=delta, server_max_running=64,
    )
    assert summary.valid
    assert not any(f.startswith("CONC_NOT_SATURATED") for f in summary.flags)


def test_single_timeout_outlier_does_not_collapse_qps():
    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        workload=WorkloadConfig(input_len=512, output_len=1, p_cache_hit=0.0, request_timeout_s=600.0, max_error_rate=0.05, allow_fake_prompt=True),
        sla=SLAConfig(ttft_ms={"p90": 2000.0}),
    )
    recs = [
        RequestRecord(
            req_index=i, t_send=i * 0.1, t_first=i * 0.1 + 1.0, t_end=i * 0.1 + 1.0,
            prompt_tokens=512, expected_prompt_tokens=512, completion_tokens=1,
            expected_output_tokens=1, cached_tokens=None, ttft_ms=1000.0, tpot_ms=None,
            e2e_ms=1000.0, success=True, in_steady_window=True,
        )
        for i in range(50)
    ]
    # Add 1 stuck 600s timeout failure (2% error rate <= 5%)
    recs.append(
        RequestRecord(
            req_index=50, t_send=1.0, t_first=None, t_end=601.0,
            prompt_tokens=512, expected_prompt_tokens=512, completion_tokens=0,
            expected_output_tokens=1, cached_tokens=None, ttft_ms=None, tpot_ms=None,
            e2e_ms=600000.0, success=False, error="TimeoutError", in_steady_window=True,
        )
    )
    summary = aggregate_step(role="p", records=recs, target_rps=10.0, target_concurrency=512, cfg=cfg)
    assert summary.window_duration_s < 10.0
    assert summary.qps > 5.0
    assert "TIMEOUT_OUTLIER(1)" in summary.flags


def test_kv_capacity_saturation_early_stop():
    from pd_bench.cli import next_boundary_conc
    from pd_bench.stats import StepSummary

    def _d(conc: int, qps: float, prealloc: float, srv_run: float) -> StepSummary:
        return StepSummary(
            role="d", target_rps=None, target_concurrency=conc, window_duration_s=60.0,
            total_requests=conc * 3, successful_requests=conc * 3, failed_requests=0, error_rate=0.0,
            qps=qps, goodput_qps=qps, goodput_pct=100.0, scheduled_rps=qps, actual_send_rps=qps,
            input_throughput=qps * 102400, output_throughput=qps * 1024, actual_concurrency=conc * 0.9,
            effective_decode_conc=12.0, ttft_mean=2000.0, ttft_p50=2000.0, ttft_p90=22000.0,
            ttft_p95=23000.0, ttft_p99=24000.0, tpot_mean=16.7, tpot_p50=16.7, tpot_p90=17.1,
            tpot_p95=17.2, tpot_p99=17.4, itl_p99=50.0, e2e_mean=20000.0, target_cache_hit=0.99,
            actual_cache_hit=0.99, server_running_peak=16.0, server_running_mean=srv_run,
            server_queue_peak=0.0, server_token_usage_peak=0.80, decode_prealloc_peak=prealloc,
            decode_transfer_peak=4.0, retracted_delta=0.0, transfer_failed_delta=0.0,
            spec_accept_length=4.5, sla_pass=True, sla_violations="", valid=True,
            flags=f"DECODE_PREALLOC_QUEUE({int(prealloc)})",
        )

    cand, reason = next_boundary_conc([_d(16, 0.65, 0.0, 14.7), _d(24, 0.64, 9.0, 15.6), _d(32, 0.66, 17.0, 15.6)], max_conc=128)
    assert cand is None
    assert "KV capacity saturated" in reason


def test_warmup_calibrate_effective_hit_rate():
    from pd_bench.config import WorkloadConfig
    from pd_bench.payloads import PayloadBuilder

    wl = WorkloadConfig(input_len=200, output_len=200, page_size=64, d_feed_cache_hit=0.99, allow_fake_prompt=True)
    b = PayloadBuilder(wl, role="d")
    assert b.prefix_len == 192
    assert abs(b.effective_hit_rate - 0.96) < 1e-6
    msg = b.calibrate_effective_hit_rate(216)
    assert msg is not None
    assert abs(b.effective_hit_rate - (192 / 216)) < 1e-6


def test_tail_watchdog_cancels_orphan():
    import asyncio
    from pd_bench.runner import _await_with_tail_watchdog
    from pd_bench.stats import RequestRecord

    async def _run():
        records = []
        async def _fast(i: int):
            await asyncio.sleep(0.01)
            records.append(RequestRecord(
                req_index=i, t_send=0.0, t_first=0.01, t_end=0.02,
                prompt_tokens=10, expected_prompt_tokens=10, completion_tokens=1, expected_output_tokens=1,
                cached_tokens=None, ttft_ms=10.0, tpot_ms=None, e2e_ms=20.0, success=True,
            ))
        async def _stuck():
            await asyncio.sleep(10.0)

        tasks = [asyncio.create_task(_fast(i)) for i in range(99)] + [asyncio.create_task(_stuck())]
        cancelled = await _await_with_tail_watchdog(tasks, records, total_reqs=100, min_done_frac=0.99, min_grace_s=0.15)
        return cancelled

    assert asyncio.run(_run()) == 1


def test_spec_accept_length_metrics_and_note():
    from pd_bench.calculator import compute_sizing
    from pd_bench.config import BenchConfig, EndpointsConfig, SLAConfig, WorkloadConfig
    from pd_bench.metrics import MetricsSnapshot, compute_delta, inspect_server_info

    prom = 'sglang:spec_accept_length{dp_rank="0"} 3.4\nsglang:spec_accept_length{dp_rank="1"} 3.8\n'
    snap = MetricsSnapshot.from_text(prom)
    assert snap.spec_accept_length is not None
    assert abs(snap.spec_accept_length - 3.6) < 1e-6
    delta = compute_delta(snap, snap, [snap])
    assert delta.mean_spec_accept_length is not None
    assert abs(delta.mean_spec_accept_length - 3.6) < 1e-6

    # Also verify exact counter-ratio derivation: delta(generation_tokens_total) / delta(spec_verify_calls_total)
    s0 = MetricsSnapshot.from_text(
        'sglang:generation_tokens_total{engine_type="decode"} 1000.0\n'
        'sglang:spec_verify_calls_total{engine_type="decode"} 250.0\n',
        engine_type="decode",
    )
    s1 = MetricsSnapshot.from_text(
        'sglang:generation_tokens_total{engine_type="decode"} 2800.0\n'
        'sglang:spec_verify_calls_total{engine_type="decode"} 650.0\n',
        engine_type="decode",
    )
    d_ratio = compute_delta(s0, s1)
    assert d_ratio.mean_spec_accept_length is not None
    assert abs(d_ratio.mean_spec_accept_length - 4.5) < 1e-6

    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:8000"),
        workload=WorkloadConfig(input_len=102400, output_len=1024, allow_fake_prompt=True),
        sla=SLAConfig(ttft_ms={"mean": 4000.0}, tpot_ms={"mean": 20.0}),
    )
    _, warns = inspect_server_info({"speculative_algorithm": "EAGLE", "disable_radix_cache": True}, "d", cfg, 16, test_role="d")
    assert any("SGLANG_SIMULATE_ACC_LEN" in w for w in warns)
    assert any("disaggregation-decode-enable-radix-cache" in w for w in warns)

    p_rows = [{"role": "p", "qps": 1.0, "input_throughput": 102400, "ttft_mean": 1500, "ttft_p90": 1800, "ttft_p99": 2000, "valid": True}]
    d_rows = [{"role": "d", "target_concurrency": 8, "qps": 0.5, "output_throughput": 512, "tpot_mean": 18.0, "tpot_p90": 19.0, "tpot_p99": 19.5, "spec_accept_length": 3.6, "valid": True}]
    sz = compute_sizing(p_rows, d_rows, cfg)
    assert any("SGLANG_SIMULATE_ACC_LEN" in n and "3.60" in n for n in sz.notes)


def test_ponly_report_and_pil_png(tmp_path):
    from pd_bench.config import BenchConfig, EndpointsConfig, SLAConfig, WorkloadConfig
    from pd_bench.plotting import _write_pil_png, write_curve_plots
    from pd_bench.report import write_ponly_report

    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:8000"),
        workload=WorkloadConfig(input_len=131072, output_len=1, p_cache_hit=0.90, allow_fake_prompt=True),
        sla=SLAConfig(ttft_ms={"p90": 20000.0}),
        scenario_name="test_ponly",
        mode="p_only",
    )
    p_rows = [
        {"role": "p", "target_rps": 0.75, "qps": 0.75, "input_throughput": 98304, "ttft_mean": 3000, "ttft_p90": 4500, "ttft_p99": 5000, "goodput_pct": 100.0, "actual_cache_hit": 0.90, "server_queue_peak": 0, "sla_pass": True, "valid": True},
    ]
    charts = write_curve_plots(tmp_path / "charts", "p_ttft_vs_rps", "P TTFT", "RPS", "TTFT (ms)", {"p90": [(0.75, 4500.0)]}, sla_lines=[("SLA p90<=20000", 20000.0)])
    assert len(charts) == 1 and charts[0].suffix == ".png" and charts[0].exists()
    pil_png = _write_pil_png(tmp_path / "pil_test.png", "PIL Test", "RPS", "TTFT", {"p90": [(0.5, 2000.0), (1.0, 4000.0)]}, sla_lines=[("SLA", 5000.0)])
    assert pil_png is not None and pil_png.exists() and pil_png.stat().st_size > 100

    md = tmp_path / "report.md"
    write_ponly_report(md, p_rows, cfg, "p.csv", chart_paths=charts)
    txt = md.read_text(encoding="utf-8")
    assert "Prefill-Only Benchmark Report" in txt
    assert "0.750 QPS" in txt


def test_warmup_prefix_cache_dp_count(monkeypatch):
    import asyncio
    from pd_bench import runner
    from pd_bench.config import BenchConfig, EndpointsConfig, SLAConfig, WorkloadConfig
    from pd_bench.payloads import PayloadBuilder
    from pd_bench.stats import RequestRecord

    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:8000"),
        workload=WorkloadConfig(input_len=1024, output_len=16, page_size=64, d_feed_cache_hit=0.99, allow_fake_prompt=True),
        sla=SLAConfig(tpot_ms={"mean": 20.0}),
    )
    builder = PayloadBuilder(cfg.workload, role="d")
    calls = []

    async def _fake_send(session, url, payload, req_index, expected_prompt_tokens, expected_output_tokens, timeout_s, steady_checker):
        calls.append(req_index)
        return RequestRecord(
            req_index=req_index, t_send=0.0, t_first=0.01, t_end=0.02,
            prompt_tokens=expected_prompt_tokens, expected_prompt_tokens=expected_prompt_tokens,
            completion_tokens=1, expected_output_tokens=1, cached_tokens=None,
            ttft_ms=10.0, tpot_ms=None, e2e_ms=20.0, success=True,
        )

    monkeypatch.setattr(runner, "_send_one_chat", _fake_send)
    ok, msg = asyncio.run(runner.warmup_prefix_cache(None, cfg, builder, warmup_count=8))
    assert ok is True
    assert "x8" in msg
    assert len(calls) == 8

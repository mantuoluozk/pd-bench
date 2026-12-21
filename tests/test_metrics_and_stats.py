from pd_bench.config import BenchConfig, EndpointsConfig, SLAConfig, WorkloadConfig
from pd_bench.metrics import MetricsDelta, MetricsSnapshot, compute_delta, inspect_server_info
from pd_bench.stats import RequestRecord, aggregate_step, evaluate_sla


SAMPLE_PROM = """
sglang:cached_tokens_total{cache_source="device",engine_type="prefill",model_name="m"} 900.0
sglang:cached_tokens_total{cache_source="host",engine_type="prefill",model_name="m"} 100.0
sglang:prompt_tokens_total{engine_type="prefill",is_streaming="true",model_name="m"} 2000.0
sglang:num_running_reqs{engine_type="decode"} 42.0
sglang:token_usage{engine_type="decode"} 0.96
sglang:num_decode_prealloc_queue_reqs{engine_type="decode"} 5.0
sglang:num_decode_transfer_queue_reqs{engine_type="decode"} 6.0
"""


def test_prometheus_parsing_and_delta():
    before = MetricsSnapshot(cached_tokens=100.0, prompt_tokens=1000.0)
    after = MetricsSnapshot.from_text(SAMPLE_PROM, engine_type="prefill")
    delta = compute_delta(before, after, [MetricsSnapshot.from_text(SAMPLE_PROM, engine_type="decode")])
    assert delta.actual_cache_hit_rate == 0.9
    assert delta.peak_running_reqs == 42.0
    assert delta.peak_decode_transfer == 6.0
    assert MetricsDelta.from_dict(delta.to_dict()).actual_cache_hit_rate == 0.9
    assert compute_delta(MetricsSnapshot(cached_tokens=500.0), MetricsSnapshot(cached_tokens=10.0)).counter_reset is True


def test_flexible_sla_mean_or_p90_only():
    dist = {"mean": 3000.0, "p50": 2800.0, "p90": 4500.0, "p99": 6000.0}
    assert evaluate_sla(dist, {"mean": 4000.0})[0] is True
    ok, viol = evaluate_sla(dist, {"p90": 4000.0})
    assert ok is False and "p90=4500.00ms > 4000.00ms" in viol[0]


def test_inspect_server_info_pd_cache_semantics():
    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        workload=WorkloadConfig(p_cache_hit=0.0, d_feed_cache_hit=0.99, page_size=256, input_len=1024, output_len=128, allow_fake_prompt=True),
    )
    errs_p, _ = inspect_server_info({"disable_radix_cache": False}, "p", cfg, 32, test_role="p")
    assert any("disable_radix_cache=false" in e for e in errs_p)
    errs_d, warns_d = inspect_server_info(
        {"max_running_requests": 32, "disable_radix_cache": True, "tokenizer_worker_num": 16},
        "d", cfg, 64, test_role="d",
    )
    assert any("max_running_requests=32" in e for e in errs_d)
    assert not any("disable_radix_cache" in e for e in errs_d)
    assert any("tokenizer_worker_num=16" in w for w in warns_d)


def test_aggregate_flags():
    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000", p_metrics="http://127.0.0.1:32024"),
        workload=WorkloadConfig(p_cache_hit=0.90, d_feed_cache_hit=0.99, cache_hit_tol=0.02, input_len=1000, output_len=10, allow_fake_prompt=True),
        sla=SLAConfig(tpot_ms={"mean": 20.0}),
    )
    recs = [
        RequestRecord(i, 0.0, 0.1, 1.1, 1000, 1000, 10, 10, 800, 100.0, 15.0, 1100.0, success=True)
        for i in range(4)
    ]
    md = MetricsDelta(actual_cache_hit_rate=0.80, delta_retracted_total=2.0, peak_token_usage=0.97, peak_decode_prealloc=4.0, peak_decode_transfer=5.0)
    s = aggregate_step("d", recs, None, 32, cfg, metrics_delta=md, server_max_running=16)
    assert s.valid is False
    for flag in ("CACHE_HIT_MISMATCH", "KV_RETRACTION", "MAX_RUNNING_CAPPED", "CONC_NOT_SATURATED", "TOKEN_USAGE_CRITICAL", "DECODE_PREALLOC_QUEUE", "DECODE_TRANSFER_QUEUE"):
        assert flag in s.flags

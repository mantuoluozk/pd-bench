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
    assert s.send_rps == 1.0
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

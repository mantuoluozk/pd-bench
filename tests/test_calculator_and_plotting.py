from pd_bench.calculator import compute_sizing
from pd_bench.config import BenchConfig, EndpointsConfig, GpusConfig, SLAConfig, SizingConfig, WorkloadConfig
from pd_bench.plotting import write_svg_curve
from pd_bench.report import write_sizing_report


def test_sizing_and_report(tmp_path):
    cfg = BenchConfig(
        endpoints=EndpointsConfig(router="http://127.0.0.1:30000"),
        gpus_per_node=GpusConfig(p=8, d=8),
        workload=WorkloadConfig(input_len=102400, output_len=1024, p_cache_hit=0.90, d_feed_cache_hit=0.99, allow_fake_prompt=True),
        sla=SLAConfig(ttft_ms={"mean": 4000.0}, tpot_ms={"mean": 20.0}),
        sizing=SizingConfig(discount=0.90),
        scenario_name="long_100k_1k_cache90",
    )
    p_rows = [
        {"qps": "3.48", "input_throughput": "355899.85", "ttft_mean": "2475.23", "ttft_p90": "3023.45", "ttft_p99": "3389.43", "valid": "True"},
        {"qps": "3.82", "input_throughput": "390870.31", "ttft_mean": "4444.50", "ttft_p90": "7471.88", "ttft_p99": "8283.67", "valid": "True"},
    ]
    d_rows = [
        {"concurrency": "64", "qps": "1.03", "output_throughput": "1052.45", "tpot_mean": "17.10", "tpot_p90": "21.16", "tpot_p99": "47.63", "valid": "True"},
        {"concurrency": "96", "qps": "1.30", "output_throughput": "1328.27", "tpot_mean": "27.26", "tpot_p90": "33.81", "tpot_p99": "59.13", "valid": "True"},
        {"concurrency": "128", "qps": "9.99", "output_throughput": "9999.0", "tpot_mean": "10.00", "valid": "False"},
    ]
    res = compute_sizing(p_rows, d_rows, cfg)
    assert res.recommended is not None and (res.recommended.p_nodes, res.recommended.d_nodes) == (1, 3)
    svg = write_svg_curve(tmp_path / "p.svg", "P TTFT", "QPS", "TTFT (ms)", {"mean": [(3.48, 2475.23)]}, [("SLA", 4000.0)])
    assert svg.exists() and "<svg" in svg.read_text(encoding="utf-8")
    md = tmp_path / "report.md"
    write_sizing_report(md, res, cfg, "p.csv", "d.csv", [svg])
    assert "1P3D" in md.read_text(encoding="utf-8")

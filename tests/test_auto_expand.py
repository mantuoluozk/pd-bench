from pd_bench.cli import (
    next_boundary_conc,
    next_boundary_rps,
    should_continue_p_probe,
)
from pd_bench.stats import StepSummary


def _mk_summary(
    role: str = "p",
    rps=None,
    conc: int = 16,
    qps: float = 1.0,
    sla_pass: bool = True,
    valid: bool = True,
    flags: str = "",
) -> StepSummary:
    return StepSummary(
        role=role,
        target_rps=rps,
        target_concurrency=conc,
        window_duration_s=10.0,
        total_requests=10,
        successful_requests=10,
        failed_requests=0,
        error_rate=0.0,
        qps=qps,
        goodput_qps=qps if sla_pass else 0.0,
        goodput_pct=100.0 if sla_pass else 0.0,
        scheduled_rps=rps or qps,
        actual_send_rps=rps or qps,
        input_throughput=qps * 1000,
        output_throughput=qps * 100,
        actual_concurrency=float(conc),
        effective_decode_conc=float(conc),
        ttft_mean=100.0,
        ttft_p50=100.0,
        ttft_p90=120.0,
        ttft_p95=130.0,
        ttft_p99=140.0,
        tpot_mean=15.0,
        tpot_p50=15.0,
        tpot_p90=17.0,
        tpot_p95=18.0,
        tpot_p99=19.0,
        itl_p99=20.0,
        e2e_mean=500.0,
        target_cache_hit=0.9,
        actual_cache_hit=0.9,
        server_running_peak=float(conc),
        server_running_mean=float(conc),
        server_queue_peak=0.0,
        server_token_usage_peak=0.5,
        decode_prealloc_peak=0.0,
        decode_transfer_peak=0.0,
        retracted_delta=0.0,
        transfer_failed_delta=0.0,
        sla_pass=sla_pass,
        sla_violations="",
        valid=valid,
        flags=flags,
    )


def test_p_probe_auto_double_and_stop():
    ok, _ = should_continue_p_probe(2.0, _mk_summary(qps=2.5), next_conc=64, max_probe_conc=128)
    assert ok is True

    # Plateaued (<5% gain)
    ok, reason = should_continue_p_probe(2.5, _mk_summary(qps=2.58), next_conc=64, max_probe_conc=128)
    assert ok is False and "plateaued" in reason

    # Severe TTFT blowup (>= 2x SLA) stops probe even if QPS grew
    ok, reason = should_continue_p_probe(2.0, _mk_summary(qps=3.0), next_conc=64, max_probe_conc=128, ttft_rules={"mean": 50.0})
    assert ok is False and "severe queueing" in reason

    # Ceiling reached
    ok, reason = should_continue_p_probe(2.0, _mk_summary(qps=3.0), next_conc=256, max_probe_conc=128)
    assert ok is False and "ceiling" in reason and "max-running-requests" in reason

    # Invalid stops immediately
    ok, _ = should_continue_p_probe(2.0, _mk_summary(qps=3.0, valid=False, flags="KV_RETRACTION(1)"), next_conc=64, max_probe_conc=128)
    assert ok is False


def test_rps_auto_expand_and_bisect():
    # All PASS -> expand upward
    s_pass = [_mk_summary(rps=2.0, sla_pass=True), _mk_summary(rps=3.0, sla_pass=True)]
    nxt, reason = next_boundary_rps(s_pass)
    assert nxt is not None and nxt > 3.0 and "upward" in reason

    # Client bottleneck stops upward expansion
    s_bot = [_mk_summary(rps=2.0, sla_pass=True), _mk_summary(rps=3.0, sla_pass=True, flags="CLIENT_BOTTLENECK")]
    nxt, _ = next_boundary_rps(s_bot)
    assert nxt is None

    # All FAIL -> step downward
    s_fail = [_mk_summary(rps=4.0, sla_pass=False), _mk_summary(rps=5.0, sla_pass=False)]
    nxt, reason = next_boundary_rps(s_fail)
    assert nxt is not None and nxt < 4.0 and "downward" in reason

    # Single FAIL above PASS -> confirm with another higher point first
    s_one_fail = [_mk_summary(rps=3.0, sla_pass=True), _mk_summary(rps=3.25, sla_pass=False)]
    nxt, reason = next_boundary_rps(s_one_fail)
    assert nxt is not None and nxt > 3.25 and "1/2" in reason

    # Two confirmed FAILs + wide PASS/FAIL gap -> bisect midpoint
    s_gap = [_mk_summary(rps=2.0, sla_pass=True), _mk_summary(rps=4.0, sla_pass=False), _mk_summary(rps=4.5, sla_pass=False)]
    nxt, reason = next_boundary_rps(s_gap)
    assert nxt is not None and 2.0 < nxt < 4.0 and "midpoint" in reason

    # Tight bracket with 2 confirmed FAILs -> stop
    s_tight = [_mk_summary(rps=3.0, sla_pass=True), _mk_summary(rps=3.25, sla_pass=False), _mk_summary(rps=3.5, sla_pass=False)]
    nxt, _ = next_boundary_rps(s_tight)
    assert nxt is None


def test_conc_auto_expand():
    s_pass = [_mk_summary(role="d", conc=16, sla_pass=True), _mk_summary(role="d", conc=32, sla_pass=True)]
    nxt, _ = next_boundary_conc(s_pass, max_conc=128)
    assert nxt == 48

    # Respects server max_running_requests ceiling
    s_cap = [_mk_summary(role="d", conc=32, sla_pass=True), _mk_summary(role="d", conc=64, sla_pass=True)]
    nxt, reason = next_boundary_conc(s_cap, max_conc=64)
    assert nxt is None and "ceiling" in reason

    # All FAIL -> step down
    s_fail = [_mk_summary(role="d", conc=16, sla_pass=False), _mk_summary(role="d", conc=32, sla_pass=False)]
    nxt, _ = next_boundary_conc(s_fail, max_conc=128)
    assert nxt == 8


def test_plan_batch_actions_two_pass_flow():
    from pd_bench.cli import plan_batch_actions
    from pd_bench.config import BenchConfig, EndpointsConfig, WorkloadConfig

    ep = EndpointsConfig(router="http://127.0.0.1:30000")
    sc_nc = BenchConfig(ep, workload=WorkloadConfig(p_cache_hit=0.0, allow_fake_prompt=True), scenario_name="nc", mode="pd")
    sc_c = BenchConfig(ep, workload=WorkloadConfig(p_cache_hit=0.9, allow_fake_prompt=True), scenario_name="cached", mode="pd")
    sc_po = BenchConfig(ep, workload=WorkloadConfig(p_cache_hit=0.9, allow_fake_prompt=True), scenario_name="po", mode="p_only")
    sc_s = BenchConfig(ep, workload=WorkloadConfig(p_cache_hit=0.0, allow_fake_prompt=True), scenario_name="single", mode="single")

    # Pass 1: P has --disable-radix-cache -> only runs no-cache P
    p1 = {sc.scenario_name: act for sc, act, _ in plan_batch_actions([sc_nc, sc_c, sc_po, sc_s], True, {}, {})}
    assert p1 == {"nc": "p", "cached": "skip", "po": "skip", "single": "skip"}

    # Pass 2: P restarted WITHOUT --disable-radix-cache, nc already has P CSV -> runs nc d_calc, cached pd_calc, po p
    p2 = {sc.scenario_name: act for sc, act, _ in plan_batch_actions([sc_nc, sc_c, sc_po, sc_s], False, {"nc": True}, {})}
    assert p2 == {"nc": "d_calc", "cached": "pd_calc", "po": "p", "single": "skip"}

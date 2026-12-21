import asyncio
import json

import aiohttp
from aiohttp import web

from pd_bench.config import BenchConfig, DSweepConfig, EndpointsConfig, PSweepConfig, SLAConfig, SweepConfig, WorkloadConfig
from pd_bench.metrics import run_preflight
from pd_bench.payloads import PayloadBuilder
from pd_bench.report import load_step_meta, write_raw_jsonl, write_step_meta
from pd_bench.runner import derive_rps_sweep, run_closed_loop_step, run_p_step, warmup_prefix_cache


def _make_mock_chat_app(prefix_cache_enabled: bool = True, max_running: int = 64):
    state = {"prompt_tokens": 0.0, "cached_tokens": 0.0}

    async def health(_req):
        return web.json_response({"status": "ok"})

    async def models(_req):
        return web.json_response({"data": [{"id": "mock-chat"}]})

    async def server_info(_req):
        return web.json_response({"max_running_requests": max_running, "disable_radix_cache": not prefix_cache_enabled, "page_size": 64, "tokenizer_worker_num": 4})

    async def metrics(_req):
        body = (
            f'sglang:prompt_tokens_total{{engine_type="prefill"}} {state["prompt_tokens"]}\n'
            f'sglang:cached_tokens_total{{cache_source="device",engine_type="prefill"}} {state["cached_tokens"]}\n'
            'sglang:num_running_reqs{engine_type="decode"} 4\n'
            'sglang:token_usage{engine_type="decode"} 0.25\n'
            'sglang:num_retracted_requests_total{engine_type="decode"} 0\n'
        )
        return web.Response(text=body)

    async def chat_completions(req):
        data = await req.json()
        in_len = 256
        out_len = int(data["max_tokens"])
        cached = int(in_len * 0.75) if prefix_cache_enabled else 0
        state["prompt_tokens"] += in_len
        state["cached_tokens"] += cached

        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        for i in range(1, out_len + 1):
            await asyncio.sleep(0.002)
            chunk = {"choices": [{"delta": {"content": "ok "}}]}
            if i == out_len:
                chunk["usage"] = {"prompt_tokens": in_len, "completion_tokens": out_len, "prompt_tokens_details": {"cached_tokens": cached}}
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/server_info", server_info)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/chat/completions", chat_completions)
    return app


def test_derive_rps_sweep():
    rps = derive_rps_sweep([1.0, 2.0, 3.5], points=6)
    assert len(rps) >= 4
    assert min(rps) <= 2.25 and max(rps) >= 3.75


def test_end_to_end_chat_mock_with_probe_and_meta(tmp_path):
    async def _run():
        app = _make_mock_chat_app(prefix_cache_enabled=True, max_running=64)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"

        cfg = BenchConfig(
            endpoints=EndpointsConfig(router=base, p_metrics=base, d_metrics=base),
            workload=WorkloadConfig(input_len=256, output_len=8, page_size=64, p_cache_hit=0.75, d_feed_cache_hit=0.75, cache_hit_tol=0.05, allow_fake_prompt=True),
            sla=SLAConfig(ttft_ms={"mean": 500.0}, tpot_ms={"p90": 50.0}),
            sweep=SweepConfig(
                p=PSweepConfig(num_requests=6, max_concurrency=8, trim_warmup_s=0.0),
                d=DSweepConfig(concurrency=[4], num_requests=8, trim_warmup_frac=0.25, min_conc_ratio=0.5),
            ),
            live_interval_s=0.05,
        )

        async with aiohttp.ClientSession() as session:
            pf = await run_preflight(session, cfg, role="p")
            assert pf.ok is True and pf.model_id == "mock-chat"

            pb_p = PayloadBuilder(cfg.workload, "p")
            ok, _ = await warmup_prefix_cache(session, cfg, pb_p, model_id="mock-chat")
            assert ok is True

            # Stage 1 probe
            probe, _, _ = await run_closed_loop_step(session, cfg, pb_p, 4, 0, role="p", model_id="mock-chat", num_requests_override=6, trim_warmup_frac_override=0.0)
            assert probe.successful_requests == 6 and probe.qps > 0

            # Stage 2 RPS
            sp, recs_p, dp = await run_p_step(session, cfg, pb_p, 20.0, 100, model_id="mock-chat", server_max_running=64)
            assert sp.successful_requests == 6 and sp.actual_cache_hit == 0.75 and sp.valid and sp.sla_pass

            raw_p = tmp_path / "p.jsonl"
            write_raw_jsonl(raw_p, recs_p)
            write_step_meta(raw_p, dp, 64, None, pb_p.effective_hit_rate)
            assert load_step_meta(raw_p)["metrics_delta"]["actual_cache_hit_rate"] == 0.75

            pb_d = PayloadBuilder(cfg.workload, "d")
            sd, _, _ = await run_closed_loop_step(session, cfg, pb_d, 4, 200, role="d", model_id="mock-chat", server_max_running=64)
            assert sd.successful_requests == 6  # 8 total, first 2 (25%) trimmed!
            assert sd.actual_cache_hit == 0.75 and sd.valid and sd.sla_pass

        await runner.cleanup()

    asyncio.run(_run())

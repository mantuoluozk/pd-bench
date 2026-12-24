"""Native async aiohttp /v1/chat/completions runner with live monitoring and 2-stage P auto-probe."""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

from .config import BenchConfig
from .metrics import (
    MetricsDelta,
    MetricsSampler,
    MetricsSnapshot,
    compute_delta,
    fetch_metrics,
)
from .payloads import PayloadBuilder
from .stats import RequestRecord, StepSummary, aggregate_step


async def _send_one_chat(
    session: aiohttp.ClientSession,
    url: str,
    payload: Dict[str, Any],
    req_index: int,
    expected_prompt_tokens: int,
    expected_output_tokens: int,
    timeout_s: float,
    steady_checker: Optional[Any] = None,
) -> RequestRecord:
    t_send = time.perf_counter()
    in_steady = steady_checker() if callable(steady_checker) else True
    t_first: Optional[float] = None
    last_tok_t: Optional[float] = None
    itl_ms: List[float] = []
    prompt_tokens = expected_prompt_tokens
    completion_tokens = 0
    chunk_tokens = 0
    cached_tokens: Optional[int] = None
    error = ""
    success = False

    try:
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with session.post(url, json=payload, timeout=timeout) as resp:
            if resp.status != 200:
                body = (await resp.text())[:240]
                error = f"HTTP {resp.status}: {body}"
            else:
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    now = time.perf_counter()
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            completion_tokens = int(usage["completion_tokens"])
                        details = usage.get("prompt_tokens_details") or {}
                        if isinstance(details, dict) and details.get("cached_tokens") is not None:
                            cached_tokens = int(details["cached_tokens"])
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content") or delta.get("reasoning_content")
                        if content:
                            chunk_tokens += 1
                            if t_first is None:
                                t_first = now
                                last_tok_t = now
                            else:
                                if last_tok_t is not None:
                                    itl_ms.append((now - last_tok_t) * 1000.0)
                                last_tok_t = now
                if completion_tokens == 0:
                    completion_tokens = chunk_tokens
                success = t_first is not None
                if not success and not error:
                    error = "Empty SSE stream (no content delta received)"
    except asyncio.TimeoutError:
        error = f"Timeout after {timeout_s}s"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    t_end = time.perf_counter()
    ttft_ms = (t_first - t_send) * 1000.0 if t_first is not None else None
    tpot_ms: Optional[float] = None
    if t_first is not None and completion_tokens > 1:
        tpot_ms = (t_end - t_first) * 1000.0 / (completion_tokens - 1)
    e2e_ms = (t_end - t_send) * 1000.0

    return RequestRecord(
        req_index=req_index,
        t_send=t_send,
        t_first=t_first,
        t_end=t_end,
        prompt_tokens=prompt_tokens,
        expected_prompt_tokens=expected_prompt_tokens,
        completion_tokens=completion_tokens,
        expected_output_tokens=expected_output_tokens,
        cached_tokens=cached_tokens,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        e2e_ms=e2e_ms,
        itl_ms=itl_ms,
        success=success,
        error=error,
        in_steady_window=in_steady,
    )


async def warmup_prefix_cache(
    session: aiohttp.ClientSession,
    cfg: BenchConfig,
    builder: PayloadBuilder,
    model_id: Optional[str] = None,
    warmup_count: int = 2,
) -> Tuple[bool, str]:
    if not cfg.workload.uses_prefix_cache(builder.role):
        return True, f"role={builder.role} cache_hit=0% (skipped prefix warmup)"
    url = f"{cfg.endpoints.router}/v1/chat/completions"
    payload = builder.warmup_payload(model_id=model_id)
    exp_in, _ = builder.expected_lengths(0)
    total_warmups = max(2, int(warmup_count))
    cal_msg: Optional[str] = None

    # First 2 warmups sequentially: 1st warms P prefix, 2nd sends full-length prompt (max_tokens=1)
    # to measure exact server prompt_tokens including chat_template overhead and calibrate effective_hit_rate.
    for i in range(2):
        if i == 1 and builder.dataset_rows is None:
            pl = dict(builder.build(-999, model_id=model_id))
            pl["max_tokens"] = 1
        else:
            pl = payload
        rec = await _send_one_chat(
            session,
            url,
            pl,
            req_index=-(i + 1),
            expected_prompt_tokens=builder.prefix_len or exp_in or 512,
            expected_output_tokens=1,
            timeout_s=min(cfg.workload.request_timeout_s, 180.0),
            steady_checker=lambda: False,
        )
        if not rec.success:
            return False, f"Warmup request {i+1} failed: {rec.error}"
        if i == 1 and rec.prompt_tokens > 0:
            cal_msg = builder.calibrate_effective_hit_rate(rec.prompt_tokens)

    # Extra concurrent warmups (e.g. for D-side Decode RadixCache across multiple DP ranks).
    if total_warmups > 2:
        extra_tasks = [
            _send_one_chat(
                session,
                url,
                payload,
                req_index=-(i + 1),
                expected_prompt_tokens=builder.prefix_len or exp_in or 512,
                expected_output_tokens=1,
                timeout_s=min(cfg.workload.request_timeout_s, 180.0),
                steady_checker=lambda: False,
            )
            for i in range(2, total_warmups)
        ]
        extra_recs = await asyncio.gather(*extra_tasks)
        for idx_e, rec in enumerate(extra_recs, start=3):
            if not rec.success:
                return False, f"Warmup request {idx_e} failed: {rec.error}"

    msg = f"Warmed prefix KV cache ({builder.prefix_len} tokens x{total_warmups})"
    if cal_msg:
        msg += f" | {cal_msg}"
    return True, msg


def _next_interval(rng: random.Random, rps: float, burstiness: float) -> float:
    if rps <= 0 or math.isinf(rps):
        return 0.0
    if burstiness <= 0 or math.isinf(burstiness):
        return 1.0 / rps
    return rng.gammavariate(burstiness, 1.0 / (rps * burstiness))


def auto_p_num_requests(target_rps: float, explicit: Optional[int]) -> int:
    if explicit is not None:
        return max(1, explicit)
    return max(64, min(1024, int(round(target_rps * 30.0))))


def auto_d_num_requests(conc: int, waves: int, min_requests: int, explicit: Optional[int]) -> int:
    if explicit is not None:
        return max(1, explicit)
    return max(min_requests, waves * conc)


def derive_rps_sweep(probe_qps_values: List[float], points: int = 6) -> List[float]:
    """Derive a clean Stage-2 RPS list spanning 0.60x..1.15x of the Stage-1 observed peak QPS."""
    valid = [q for q in probe_qps_values if q > 0]
    if not valid:
        return [1.0, 2.0, 3.0]
    q_max = max(valid)
    lo = max(0.1, q_max * 0.60)
    hi = q_max * 1.15
    if points <= 1:
        return [round(q_max, 2)]
    step = (hi - lo) / (points - 1)
    vals = []
    for i in range(points):
        v = lo + i * step
        # Round nicely based on magnitude
        if v >= 10:
            v = round(v * 2) / 2.0
        elif v >= 1:
            v = round(v * 4) / 4.0
        else:
            v = round(v, 2)
        if v > 0 and v not in vals:
            vals.append(v)
    return sorted(vals)


class _LiveProgress:
    """Prints live terminal status every `interval_s` so users can monitor runs in real time."""

    def __init__(
        self,
        label: str,
        role: str,
        total_reqs: int,
        t0: float,
        interval_s: float,
        p_sampler: Optional[MetricsSampler],
        d_sampler: Optional[MetricsSampler],
        records: List[RequestRecord],
        state: Dict[str, Any],
    ) -> None:
        self.label = label
        self.role = role
        self.total_reqs = total_reqs
        self.t0 = t0
        self.interval_s = interval_s
        self.p_sampler = p_sampler
        self.d_sampler = d_sampler
        self.records = records
        self.state = state
        self._stop = asyncio.Event()
        self._task: Optional[asyncio.Task[None]] = None

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
                break
            except asyncio.TimeoutError:
                pass
            elapsed = max(0.1, time.perf_counter() - self.t0)
            done = len(self.records)
            ok = [r for r in self.records if r.success]
            err = done - len(ok)
            inflight = int(self.state.get("inflight", 0))
            qps = len(ok) / elapsed
            srv_parts: List[str] = []
            ps = self.p_sampler.samples[-1] if (self.p_sampler and self.p_sampler.samples) else None
            ds = self.d_sampler.samples[-1] if (self.d_sampler and self.d_sampler.samples) else None
            snap = ds if (self.role == "d" and ds is not None) else ps
            if snap is not None:
                if snap.running_reqs is not None:
                    srv_parts.append(f"run={int(snap.running_reqs)}")
                if snap.queue_reqs is not None:
                    srv_parts.append(f"q={int(snap.queue_reqs)}")
                if snap.token_usage is not None:
                    srv_parts.append(f"kv={snap.token_usage:.0%}")
                if snap.retracted_total is not None and snap.retracted_total > 0:
                    srv_parts.append(f"retr={int(snap.retracted_total)}")
            srv_str = (" " + " ".join(srv_parts)) if srv_parts else ""
            if self.role == "p":
                ttft_vals = [r.ttft_ms for r in ok if r.ttft_ms is not None]
                lat_str = f"ttft={sum(ttft_vals)/len(ttft_vals):.0f}ms" if ttft_vals else "ttft=-"
            else:
                tpot_vals = [r.tpot_ms for r in ok if r.tpot_ms is not None]
                out_tps = sum(r.completion_tokens for r in ok) / elapsed
                lat_str = (
                    f"out={out_tps:.0f}t/s tpot={sum(tpot_vals)/len(tpot_vals):.1f}ms"
                    if tpot_vals
                    else f"out={out_tps:.0f}t/s tpot=-"
                )
            print(
                f"  [{self.label} | {elapsed:5.1f}s] {done}/{self.total_reqs} inflight={inflight} "
                f"err={err} qps={qps:.2f} {lat_str}{srv_str}",
                flush=True,
            )

    def start(self) -> None:
        if self.interval_s > 0:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task
            self._task = None


async def _take_delayed_snapshot(
    session: aiohttp.ClientSession,
    url: Optional[str],
    engine_type: Optional[str],
    delay_s: float,
    done_event: asyncio.Event,
) -> Optional[MetricsSnapshot]:
    if not url:
        return None
    if delay_s > 0:
        try:
            await asyncio.wait_for(done_event.wait(), timeout=delay_s)
            return None
        except asyncio.TimeoutError:
            pass
    return await fetch_metrics(session, url, engine_type)


async def _await_with_tail_watchdog(
    tasks: List[asyncio.Task[None]],
    records: List[RequestRecord],
    total_reqs: int,
    min_done_frac: float = 0.99,
    min_grace_s: float = 60.0,
) -> int:
    """Await tasks, cancelling stalled tail orphans once >=99% of requests have finished."""
    if not tasks:
        return 0
    threshold = max(1, int(math.ceil(total_reqs * min_done_frac)))
    max_tail = max(2, total_reqs - threshold)
    pending = set(tasks)
    tail_started_at: Optional[float] = None
    grace_s: Optional[float] = None
    cancelled = 0

    while pending:
        done_cnt = len(tasks) - len(pending)
        if done_cnt >= threshold and len(pending) <= max_tail:
            now = time.perf_counter()
            if tail_started_at is None:
                tail_started_at = now
                e2es = sorted(r.e2e_ms / 1000.0 for r in records if r.success and r.e2e_ms > 0)
                p99_s = e2es[int(0.99 * (len(e2es) - 1))] if e2es else 10.0
                grace_s = max(min_grace_s, 5.0 * p99_s)
            remaining_wait = (tail_started_at + (grace_s or min_grace_s)) - now
            if remaining_wait <= 0:
                for t in list(pending):
                    t.cancel()
                    cancelled += 1
                await asyncio.gather(*pending, return_exceptions=True)
                print(
                    f"  [WARN] Cancelled {cancelled} stalled tail request(s) after "
                    f"{grace_s or min_grace_s:.1f}s grace window (>=99% completed).",
                    flush=True,
                )
                break
            wait_step = min(1.0, remaining_wait)
        else:
            wait_step = 1.0
        _, pending = await asyncio.wait(pending, timeout=wait_step)
    return cancelled


async def run_p_step(
    session: aiohttp.ClientSession,
    cfg: BenchConfig,
    builder: PayloadBuilder,
    target_rps: float,
    req_offset: int,
    model_id: Optional[str] = None,
    server_max_running: Optional[int] = None,
    raw_path: str = "",
) -> Tuple[StepSummary, List[RequestRecord], MetricsDelta]:
    """Stage-2 P benchmark: open-loop arrival at target RPS with live monitoring."""
    url = f"{cfg.endpoints.router}/v1/chat/completions"
    total_reqs = auto_p_num_requests(target_rps, cfg.sweep.p.num_requests)
    sem = asyncio.Semaphore(cfg.sweep.p.max_concurrency)
    rng = random.Random(cfg.workload.seed + int(target_rps * 1000))

    t0 = time.perf_counter()
    est_send_s = total_reqs / max(1e-6, target_rps)
    trim_s = min(cfg.sweep.p.trim_warmup_s, est_send_s * 0.20)
    steady_start_t = t0 + trim_s

    p_init = await fetch_metrics(session, cfg.endpoints.p_metrics, "prefill") if cfg.endpoints.p_metrics else None
    done_ev = asyncio.Event()
    snap_task = asyncio.create_task(
        _take_delayed_snapshot(session, cfg.endpoints.p_metrics, "prefill", trim_s, done_ev)
    )
    p_sampler = MetricsSampler(session, cfg.endpoints.p_metrics, "prefill", interval_s=1.0)
    p_sampler.start()

    records: List[RequestRecord] = []
    state = {"inflight": 0}
    live = _LiveProgress(
        label=f"P rps={target_rps:g}",
        role="p",
        total_reqs=total_reqs,
        t0=t0,
        interval_s=cfg.live_interval_s,
        p_sampler=p_sampler,
        d_sampler=None,
        records=records,
        state=state,
    )
    live.start()

    tasks: List[asyncio.Task[None]] = []
    try:
        send_t0 = time.perf_counter()
        next_send_t = send_t0
        for idx in range(total_reqs):
            ri = req_offset + idx
            payload = builder.build(ri, model_id=model_id)
            exp_in, exp_out = builder.expected_lengths(ri)

            async def _launch(pl: Dict[str, Any], r_idx: int, e_in: int, e_out: int) -> None:
                async with sem:
                    state["inflight"] += 1
                    t_start = time.perf_counter()
                    try:
                        rec = await _send_one_chat(
                            session, url, pl, r_idx, e_in, e_out,
                            cfg.workload.request_timeout_s,
                            steady_checker=lambda: time.perf_counter() >= steady_start_t,
                        )
                        records.append(rec)
                    except asyncio.CancelledError:
                        t_now = time.perf_counter()
                        records.append(
                            RequestRecord(
                                req_index=r_idx,
                                t_send=t_start,
                                t_first=None,
                                t_end=t_now,
                                prompt_tokens=e_in,
                                expected_prompt_tokens=e_in,
                                completion_tokens=0,
                                expected_output_tokens=e_out,
                                cached_tokens=None,
                                ttft_ms=None,
                                tpot_ms=None,
                                e2e_ms=(t_now - t_start) * 1000.0,
                                success=False,
                                error="Timeout: cancelled by tail watchdog",
                                in_steady_window=t_start >= steady_start_t,
                            )
                        )
                    finally:
                        state["inflight"] -= 1

            tasks.append(asyncio.create_task(_launch(payload, ri, exp_in, exp_out)))
            delay = _next_interval(rng, target_rps, cfg.sweep.p.burstiness)
            if delay > 0 and idx < total_reqs - 1:
                next_send_t += delay
                wait = next_send_t - time.perf_counter()
                if wait > 0:
                    await asyncio.sleep(wait)
                else:
                    await asyncio.sleep(0)

        send_duration_s = time.perf_counter() - send_t0
        await _await_with_tail_watchdog(tasks, records, total_reqs)
    finally:
        done_ev.set()
        await live.stop()
        await p_sampler.stop()

    p_steady = await snap_task
    p_before = p_steady if p_steady is not None else p_init
    p_after = await fetch_metrics(session, cfg.endpoints.p_metrics, "prefill") if cfg.endpoints.p_metrics else None
    delta = compute_delta(p_before, p_after, p_sampler.samples)

    summary = aggregate_step(
        role="p",
        records=records,
        target_rps=target_rps,
        target_concurrency=cfg.sweep.p.max_concurrency,
        cfg=cfg,
        metrics_delta=delta,
        server_max_running=server_max_running,
        send_duration_s=send_duration_s,
        raw_path=raw_path,
        target_cache_hit_override=builder.effective_hit_rate,
    )
    return summary, records, delta


async def run_closed_loop_step(
    session: aiohttp.ClientSession,
    cfg: BenchConfig,
    builder: PayloadBuilder,
    target_concurrency: int,
    req_offset: int,
    role: str = "d",
    model_id: Optional[str] = None,
    server_max_running: Optional[int] = None,
    raw_path: str = "",
    num_requests_override: Optional[int] = None,
    label_override: Optional[str] = None,
    trim_warmup_frac_override: Optional[float] = None,
) -> Tuple[StepSummary, List[RequestRecord], MetricsDelta]:
    """Closed-loop concurrency runner used for P Stage-1 probe, D steady-state, and single-node mode."""
    url = f"{cfg.endpoints.router}/v1/chat/completions"
    sw = cfg.sweep.d if role == "d" else cfg.sweep.single
    total_reqs = (
        num_requests_override
        if num_requests_override is not None
        else auto_d_num_requests(target_concurrency, sw.waves, sw.min_requests, sw.num_requests)
    )
    trim_frac = trim_warmup_frac_override if trim_warmup_frac_override is not None else sw.trim_warmup_frac
    warmup_count = int(total_reqs * trim_frac) if total_reqs > 4 else 0

    t0 = time.perf_counter()
    p_eng = "prefill" if role in ("p", "d") else None
    p_init = await fetch_metrics(session, cfg.endpoints.p_metrics, p_eng) if cfg.endpoints.p_metrics else None
    d_url = cfg.endpoints.d_metrics if role == "d" else cfg.endpoints.p_metrics
    d_eng = "decode" if role == "d" else p_eng
    d_init = await fetch_metrics(session, d_url, d_eng) if d_url else None

    p_sampler = MetricsSampler(session, cfg.endpoints.p_metrics, p_eng, interval_s=1.0)
    d_sampler = MetricsSampler(session, d_url, d_eng, interval_s=1.0) if role == "d" else None
    p_sampler.start()
    if d_sampler:
        d_sampler.start()

    records: List[RequestRecord] = []
    state = {"idx": 0, "inflight": 0, "steady_snapped": warmup_count == 0}
    snaps: Dict[str, Optional[MetricsSnapshot]] = {"p": p_init if warmup_count == 0 else None, "d": d_init if warmup_count == 0 else None}
    lock = asyncio.Lock()

    live = _LiveProgress(
        label=label_override or f"{role.upper()} conc={target_concurrency}",
        role="p" if role == "p" else "d",
        total_reqs=total_reqs,
        t0=t0,
        interval_s=cfg.live_interval_s,
        p_sampler=p_sampler,
        d_sampler=d_sampler,
        records=records,
        state=state,
    )
    live.start()

    async def _worker() -> None:
        while True:
            async with lock:
                if state["idx"] >= total_reqs:
                    return
                my_idx = state["idx"]
                state["idx"] += 1
                is_steady = my_idx >= warmup_count
                need_snap = is_steady and not state["steady_snapped"]
                if need_snap:
                    state["steady_snapped"] = True
            if need_snap:
                snaps["p"] = await fetch_metrics(session, cfg.endpoints.p_metrics, p_eng) if cfg.endpoints.p_metrics else None
                snaps["d"] = await fetch_metrics(session, d_url, d_eng) if d_url else None
            ri = req_offset + my_idx
            payload = builder.build(ri, model_id=model_id)
            exp_in, exp_out = builder.expected_lengths(ri)
            state["inflight"] += 1
            try:
                rec = await _send_one_chat(
                    session, url, payload, ri, exp_in, exp_out,
                    cfg.workload.request_timeout_s,
                    steady_checker=lambda flag=is_steady: flag,
                )
                records.append(rec)
            finally:
                state["inflight"] -= 1

    try:
        workers = [asyncio.create_task(_worker()) for _ in range(min(target_concurrency, total_reqs))]
        await asyncio.gather(*workers)
    finally:
        await live.stop()
        await p_sampler.stop()
        if d_sampler:
            await d_sampler.stop()

    p_before = snaps["p"] if snaps["p"] is not None else p_init
    d_before = snaps["d"] if snaps["d"] is not None else d_init
    p_after = await fetch_metrics(session, cfg.endpoints.p_metrics, p_eng) if cfg.endpoints.p_metrics else None
    d_after = await fetch_metrics(session, d_url, d_eng) if d_url else None

    p_delta = compute_delta(p_before, p_after, p_sampler.samples if role == "p" else None)
    d_delta = compute_delta(d_before, d_after, d_sampler.samples if d_sampler else p_sampler.samples)
    combined = MetricsDelta(
        delta_cached_tokens=p_delta.delta_cached_tokens,
        delta_prompt_tokens=p_delta.delta_prompt_tokens,
        actual_cache_hit_rate=p_delta.actual_cache_hit_rate,
        delta_retracted_total=d_delta.delta_retracted_total,
        delta_bootstrap_failed=(
            (p_delta.delta_bootstrap_failed or 0.0) + (d_delta.delta_bootstrap_failed or 0.0)
            if (p_delta.delta_bootstrap_failed is not None or d_delta.delta_bootstrap_failed is not None)
            else None
        ),
        delta_transfer_failed=(
            (p_delta.delta_transfer_failed or 0.0) + (d_delta.delta_transfer_failed or 0.0)
            if (p_delta.delta_transfer_failed is not None or d_delta.delta_transfer_failed is not None)
            else None
        ),
        counter_reset=p_delta.counter_reset or d_delta.counter_reset,
        peak_running_reqs=d_delta.peak_running_reqs,
        mean_running_reqs=d_delta.mean_running_reqs,
        peak_queue_reqs=d_delta.peak_queue_reqs,
        peak_token_usage=d_delta.peak_token_usage,
        peak_decode_prealloc=d_delta.peak_decode_prealloc,
        peak_decode_transfer=d_delta.peak_decode_transfer,
        mean_spec_accept_length=d_delta.mean_spec_accept_length,
        sample_count=d_delta.sample_count,
    )

    summary = aggregate_step(
        role=role,
        records=records,
        target_rps=None,
        target_concurrency=target_concurrency,
        cfg=cfg,
        metrics_delta=combined,
        server_max_running=server_max_running,
        raw_path=raw_path,
        target_cache_hit_override=builder.effective_hit_rate,
    )
    return summary, records, combined

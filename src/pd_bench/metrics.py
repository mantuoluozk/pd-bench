"""Prometheus metrics parsing, background sampling, and SGLang server inspection."""

from __future__ import annotations

import asyncio
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

from .config import BenchConfig

_SAMPLE_RE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|NaN|\+Inf|-Inf)(?:\s+\d+)?$'
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')

# SGLang Prometheus metrics
CACHED_TOKENS_METRIC = "sglang:cached_tokens_total"
PROMPT_TOKENS_METRIC = "sglang:prompt_tokens_total"
RUNNING_REQS_METRIC = "sglang:num_running_reqs"
QUEUE_REQS_METRIC = "sglang:num_queue_reqs"
TOKEN_USAGE_METRIC = "sglang:token_usage"
USED_TOKENS_METRIC = "sglang:num_used_tokens"
RETRACTED_TOTAL_METRIC = "sglang:num_retracted_requests_total"
RETRACTED_REQS_METRIC = "sglang:num_retracted_reqs"
BOOTSTRAP_QUEUE_METRIC = "sglang:num_prefill_bootstrap_queue_reqs"
PREFILL_INFLIGHT_METRIC = "sglang:num_prefill_inflight_queue_reqs"
DECODE_PREALLOC_METRIC = "sglang:num_decode_prealloc_queue_reqs"
DECODE_TRANSFER_METRIC = "sglang:num_decode_transfer_queue_reqs"
BOOTSTRAP_FAILED_METRIC = "sglang:num_bootstrap_failed_reqs_total"
TRANSFER_FAILED_METRIC = "sglang:num_transfer_failed_reqs_total"
PREFILL_RETRIES_METRIC = "sglang:num_prefill_retries_total"
GENERATION_TOKENS_METRIC = "sglang:generation_tokens_total"
SPEC_VERIFY_CALLS_METRIC = "sglang:spec_verify_calls_total"
SPEC_ACCEPT_LEN_METRICS = (
    "sglang:spec_accept_length",
    "sglang:avg_spec_accept_length",
    "sglang:spec_decode_avg_accept_len",
)

# vLLM Prometheus metrics (v0 & v1 engine naming)
VLLM_CACHED_METRICS = ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")
VLLM_PROMPT_METRICS = ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total")
VLLM_RUNNING_METRICS = ("vllm:num_requests_running",)
VLLM_QUEUE_METRICS = ("vllm:num_requests_waiting",)
VLLM_USAGE_METRICS = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
VLLM_PREEMPT_METRICS = ("vllm:num_preemptions_total",)


@dataclass
class PromSample:
    name: str
    labels: Dict[str, str]
    value: float


def parse_prometheus_text(text: str) -> List[PromSample]:
    samples: List[PromSample] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE_RE.match(line)
        if not m:
            continue
        name, label_str, val_str = m.group(1), m.group(2) or "", m.group(3)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if math.isnan(val):
            continue
        labels: Dict[str, str] = {}
        if label_str:
            for lm in _LABEL_RE.finditer(label_str):
                labels[lm.group(1)] = lm.group(2).replace('\\"', '"').replace("\\\\", "\\")
        samples.append(PromSample(name=name, labels=labels, value=val))
    return samples


def _filter_engine(samples: List[PromSample], name: str, engine_type: Optional[str]) -> List[PromSample]:
    matched = [s for s in samples if s.name == name]
    if not matched:
        return []
    if engine_type is not None:
        filtered = [s for s in matched if s.labels.get("engine_type") == engine_type]
        if filtered:
            return filtered
        if any("engine_type" in s.labels for s in matched):
            return []
    return matched


def sum_metric(
    samples: List[PromSample],
    name: str,
    engine_type: Optional[str] = None,
) -> Optional[float]:
    matched = _filter_engine(samples, name, engine_type)
    if not matched:
        return None
    return sum(s.value for s in matched)


def gauge_metric(
    samples: List[PromSample],
    name: str,
    engine_type: Optional[str] = None,
    mode: str = "sum_dp",
) -> Optional[float]:
    """Aggregate gauges accurately across both TP/CP replication and DP sharding.

    - Within each `(dp_rank, pp_rank)` group, take `max` (avoids multiplying TP/CP-replicated values).
    - Across distinct DP groups:
      - `mode="sum_dp"` for request/token counts (`running_reqs`, `queue_reqs`, etc.).
      - `mode="max"` for ratio gauges (`token_usage`).
    """
    matched = _filter_engine(samples, name, engine_type)
    if not matched:
        return None
    if mode == "max":
        return max(s.value for s in matched)
    groups: Dict[Tuple[str, str], float] = {}
    for s in matched:
        key = (s.labels.get("dp_rank", "0"), s.labels.get("pp_rank", "0"))
        if key not in groups or s.value > groups[key]:
            groups[key] = s.value
    if mode == "mean_dp":
        return sum(groups.values()) / len(groups) if groups else None
    return sum(groups.values())


@dataclass
class MetricsSnapshot:
    cached_tokens: Optional[float] = None
    prompt_tokens: Optional[float] = None
    running_reqs: Optional[float] = None
    queue_reqs: Optional[float] = None
    token_usage: Optional[float] = None
    used_tokens: Optional[float] = None
    retracted_total: Optional[float] = None
    retracted_reqs: Optional[float] = None
    bootstrap_queue: Optional[float] = None
    prefill_inflight: Optional[float] = None
    decode_prealloc: Optional[float] = None
    decode_transfer: Optional[float] = None
    bootstrap_failed_total: Optional[float] = None
    transfer_failed_total: Optional[float] = None
    prefill_retries_total: Optional[float] = None
    generation_tokens_total: Optional[float] = None
    spec_verify_calls_total: Optional[float] = None
    spec_accept_length: Optional[float] = None

    @classmethod
    def from_text(cls, text: str, engine_type: Optional[str] = None) -> "MetricsSnapshot":
        s = parse_prometheus_text(text)

        def _first(names: Tuple[str, ...], eng: Optional[str] = None) -> Optional[float]:
            for n in names:
                v = sum_metric(s, n, eng)
                if v is not None:
                    return v
            return None

        def _first_gauge(names: Tuple[str, ...], eng: Optional[str] = None, mode: str = "mean_dp") -> Optional[float]:
            for n in names:
                v = gauge_metric(s, n, eng, mode=mode)
                if v is not None and v > 0:
                    return v
            return None

        is_vllm = any(x.name.startswith("vllm:") for x in s) and not any(
            x.name.startswith("sglang:") for x in s
        )
        if is_vllm:
            return cls(
                cached_tokens=_first(VLLM_CACHED_METRICS),
                prompt_tokens=_first(VLLM_PROMPT_METRICS),
                running_reqs=_first(VLLM_RUNNING_METRICS),
                queue_reqs=_first(VLLM_QUEUE_METRICS),
                token_usage=_first(VLLM_USAGE_METRICS),
                retracted_total=_first(VLLM_PREEMPT_METRICS),
            )
        return cls(
            cached_tokens=sum_metric(s, CACHED_TOKENS_METRIC, engine_type),
            prompt_tokens=sum_metric(s, PROMPT_TOKENS_METRIC, engine_type),
            running_reqs=gauge_metric(s, RUNNING_REQS_METRIC, engine_type),
            queue_reqs=gauge_metric(s, QUEUE_REQS_METRIC, engine_type),
            token_usage=gauge_metric(s, TOKEN_USAGE_METRIC, engine_type, mode="max"),
            used_tokens=gauge_metric(s, USED_TOKENS_METRIC, engine_type),
            retracted_total=sum_metric(s, RETRACTED_TOTAL_METRIC, engine_type),
            retracted_reqs=gauge_metric(s, RETRACTED_REQS_METRIC, engine_type),
            bootstrap_queue=gauge_metric(s, BOOTSTRAP_QUEUE_METRIC, engine_type),
            prefill_inflight=gauge_metric(s, PREFILL_INFLIGHT_METRIC, engine_type),
            decode_prealloc=gauge_metric(s, DECODE_PREALLOC_METRIC, engine_type),
            decode_transfer=gauge_metric(s, DECODE_TRANSFER_METRIC, engine_type),
            bootstrap_failed_total=sum_metric(s, BOOTSTRAP_FAILED_METRIC, engine_type),
            transfer_failed_total=sum_metric(s, TRANSFER_FAILED_METRIC, engine_type),
            prefill_retries_total=sum_metric(s, PREFILL_RETRIES_METRIC, engine_type),
            generation_tokens_total=sum_metric(s, GENERATION_TOKENS_METRIC, engine_type),
            spec_verify_calls_total=sum_metric(s, SPEC_VERIFY_CALLS_METRIC, engine_type),
            spec_accept_length=_first_gauge(SPEC_ACCEPT_LEN_METRICS, engine_type, mode="mean_dp"),
        )


def _counter_delta(before: Optional[float], after: Optional[float]) -> Tuple[Optional[float], bool]:
    if before is None or after is None:
        return None, False
    if after < before:
        return None, True
    return after - before, False


@dataclass
class MetricsDelta:
    delta_cached_tokens: Optional[float] = None
    delta_prompt_tokens: Optional[float] = None
    actual_cache_hit_rate: Optional[float] = None
    delta_retracted_total: Optional[float] = None
    delta_bootstrap_failed: Optional[float] = None
    delta_transfer_failed: Optional[float] = None
    delta_prefill_retries: Optional[float] = None
    counter_reset: bool = False
    peak_running_reqs: Optional[float] = None
    mean_running_reqs: Optional[float] = None
    peak_queue_reqs: Optional[float] = None
    peak_token_usage: Optional[float] = None
    peak_decode_prealloc: Optional[float] = None
    peak_decode_transfer: Optional[float] = None
    peak_bootstrap_queue: Optional[float] = None
    peak_prefill_inflight: Optional[float] = None
    mean_spec_accept_length: Optional[float] = None
    sample_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MetricsDelta":
        valid_keys = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid_keys})


def compute_delta(
    before: Optional[MetricsSnapshot],
    after: Optional[MetricsSnapshot],
    series: Optional[List[MetricsSnapshot]] = None,
) -> MetricsDelta:
    out = MetricsDelta()
    if before is not None and after is not None:
        dc, r1 = _counter_delta(before.cached_tokens, after.cached_tokens)
        dp, r2 = _counter_delta(before.prompt_tokens, after.prompt_tokens)
        dr, r3 = _counter_delta(before.retracted_total, after.retracted_total)
        dbf, r4 = _counter_delta(before.bootstrap_failed_total, after.bootstrap_failed_total)
        dtf, r5 = _counter_delta(before.transfer_failed_total, after.transfer_failed_total)
        dpr, r6 = _counter_delta(before.prefill_retries_total, after.prefill_retries_total)
        dgen, _ = _counter_delta(before.generation_tokens_total, after.generation_tokens_total)
        dver, _ = _counter_delta(before.spec_verify_calls_total, after.spec_verify_calls_total)
        out.counter_reset = any((r1, r2, r3, r4, r5, r6))
        out.delta_cached_tokens = dc
        out.delta_prompt_tokens = dp
        out.delta_retracted_total = dr
        out.delta_bootstrap_failed = dbf
        out.delta_transfer_failed = dtf
        out.delta_prefill_retries = dpr
        if dc is not None and dp is not None and dp > 0:
            out.actual_cache_hit_rate = dc / dp
        if dgen is not None and dver is not None and dver > 0 and dgen > 0:
            out.mean_spec_accept_length = dgen / dver
    if series:
        out.sample_count = len(series)

        def _vals(attr: str) -> List[float]:
            return [getattr(s, attr) for s in series if getattr(s, attr) is not None]

        for attr, target in (
            ("running_reqs", "peak_running_reqs"),
            ("queue_reqs", "peak_queue_reqs"),
            ("token_usage", "peak_token_usage"),
            ("decode_prealloc", "peak_decode_prealloc"),
            ("decode_transfer", "peak_decode_transfer"),
            ("bootstrap_queue", "peak_bootstrap_queue"),
            ("prefill_inflight", "peak_prefill_inflight"),
        ):
            vs = _vals(attr)
            if vs:
                setattr(out, target, max(vs))
        rr = _vals("running_reqs")
        if rr:
            out.mean_running_reqs = sum(rr) / len(rr)
        sal = [v for v in _vals("spec_accept_length") if v > 0]
        if sal and out.mean_spec_accept_length is None:
            out.mean_spec_accept_length = sum(sal) / len(sal)
    return out


async def fetch_metrics(
    session: aiohttp.ClientSession,
    base_url: str,
    engine_type: Optional[str] = None,
    timeout_s: float = 10.0,
) -> Optional[MetricsSnapshot]:
    url = f"{base_url.rstrip('/')}/metrics"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            if resp.status != 200:
                return None
            text = await resp.text()
            return MetricsSnapshot.from_text(text, engine_type=engine_type)
    except Exception:
        return None


async def fetch_server_info(
    session: aiohttp.ClientSession,
    base_url: str,
    timeout_s: float = 10.0,
) -> Optional[Dict[str, Any]]:
    base = base_url.rstrip("/")
    for path in ("/server_info", "/get_server_info"):
        try:
            async with session.get(f"{base}{path}", timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
                if resp.status == 200:
                    data = await resp.json(content_type=None)
                    if isinstance(data, dict):
                        return data
        except Exception:
            continue
    return None


async def fetch_model_id(
    session: aiohttp.ClientSession,
    router_url: str,
    timeout_s: float = 10.0,
) -> Optional[str]:
    base = router_url.rstrip("/")
    try:
        async with session.get(f"{base}/v1/models", timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            if resp.status == 200:
                data = await resp.json(content_type=None)
                items = data.get("data") if isinstance(data, dict) else None
                if items and isinstance(items, list) and isinstance(items[0], dict):
                    return str(items[0].get("id"))
    except Exception:
        pass
    try:
        async with session.get(f"{base}/get_model_info", timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            if resp.status == 200:
                data = await resp.json(content_type=None)
                if isinstance(data, dict) and data.get("model_path"):
                    return str(data["model_path"])
    except Exception:
        pass
    return None


class MetricsSampler:
    """Periodically polls Prometheus metrics during a benchmark step."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: Optional[str],
        engine_type: Optional[str] = None,
        interval_s: float = 1.0,
    ) -> None:
        self.session = session
        self.base_url = base_url
        self.engine_type = engine_type
        self.interval_s = interval_s
        self.samples: List[MetricsSnapshot] = []
        self._stop = asyncio.Event()
        self._task: Optional[asyncio.Task[None]] = None

    async def _loop(self) -> None:
        if not self.base_url:
            return
        while not self._stop.is_set():
            snap = await fetch_metrics(self.session, self.base_url, self.engine_type)
            if snap is not None:
                self.samples.append(snap)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                continue

    def start(self) -> None:
        if self.base_url and self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task
            self._task = None


@dataclass
class PreflightResult:
    ok: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    model_id: Optional[str] = None
    p_info: Optional[Dict[str, Any]] = None
    d_info: Optional[Dict[str, Any]] = None


def inspect_server_info(
    info: Dict[str, Any],
    node_role: str,
    cfg: BenchConfig,
    target_max_conc: int,
    test_role: str = "p",
) -> Tuple[List[str], List[str]]:
    """Validate SGLang flags with accurate PD cache semantics.

    - P node cache expectation comes from `p_cache_hit` (when test_role in {"p","single"})
      or `d_feed_cache_hit` (when test_role == "d").
    - D node normally keeps `--disable-radix-cache` ON in ALL PD scenarios; never require
      radix cache to be enabled on D.
    """
    errors: List[str] = []
    warnings: List[str] = []

    max_running = info.get("max_running_requests")
    if isinstance(max_running, (int, float)) and max_running > 0:
        if max_running < target_max_conc:
            msg = (
                f"[{node_role.upper()}] max_running_requests={int(max_running)} < target max concurrency "
                f"{target_max_conc} (requests will queue outside the batch and distort TPOT/throughput)."
            )
            if node_role == "d" or test_role == "single":
                errors.append(msg)
            else:
                warnings.append(msg)

    disable_rc = info.get("disable_radix_cache")
    if node_role == "p":
        want_cache = cfg.workload.uses_prefix_cache(test_role)
        # Skip strict cache-flag enforcement for dataset replay unless user explicitly asked for cache hit.
        if not cfg.workload.dataset_path or want_cache:
            if not want_cache:
                if disable_rc is False:
                    errors.append(
                        f"[P] test_role={test_role} expects 0% cache hit, but P server reports "
                        "disable_radix_cache=false (start P with --disable-radix-cache)."
                    )
                elif disable_rc is None:
                    warnings.append(
                        "[P] could not confirm disable_radix_cache from server_info; "
                        "verify P was started with --disable-radix-cache."
                    )
            else:
                if disable_rc is True:
                    hit = cfg.workload.target_hit_rate(test_role)
                    errors.append(
                        f"[P] test_role={test_role} expects {hit:.0%} prefix cache hit, "
                        "but P server reports disable_radix_cache=true."
                    )
    elif node_role == "d":
        long_cached = cfg.workload.p_cache_hit >= 0.5 and cfg.workload.input_len >= 32768
        if disable_rc is False:
            if long_cached:
                dp_sz = info.get("attn_dp_size") or info.get("dp_size") or 1
                dp_hint = f" (ensure >= {dp_sz} warmup requests cover all DP ranks)" if isinstance(dp_sz, int) and dp_sz > 1 else ""
                warnings.append(
                    f"[D] Decode RadixCache is enabled (disable_radix_cache=false) for long-context cached workload{dp_hint}; "
                    "do NOT combine with D-side HiCache."
                )
            else:
                warnings.append(
                    "[D] server reports disable_radix_cache=false. For uncached or short-context workloads, "
                    "D normally runs with --disable-radix-cache to avoid radix-tree overhead."
                )
        elif disable_rc is True and long_cached:
            warnings.append(
                f"[D] Long-context cached scenario (input={cfg.workload.input_len}, cache_hit={cfg.workload.p_cache_hit:.0%}) "
                "has D-side radix cache disabled. Consider enabling --disaggregation-decode-enable-radix-cache "
                "(and SGLANG_EXPERIMENTAL_DSV4_DECODE_RADIX_CACHE=1 where required, without D-side HiCache) "
                "to share prefix KV memory on D and reduce P->D KV transfer."
            )

    page_size = info.get("page_size")
    if isinstance(page_size, int) and page_size > 0 and page_size != cfg.workload.page_size:
        warnings.append(
            f"[{node_role.upper()}] server page_size={page_size} differs from config page_size="
            f"{cfg.workload.page_size}; update config for exact prefix alignment."
        )

    tok_workers = info.get("tokenizer_worker_num")
    if isinstance(tok_workers, int) and tok_workers > 7:
        warnings.append(
            f"[{node_role.upper()}] tokenizer_worker_num={tok_workers} (>7). On GPUs/HCUs with "
            "max_proc_per_quantum=8, each tokenizer worker may open a runtime context on device 0 "
            "and cause severe runlist oversubscription / slowdown."
        )

    max_tokens = info.get("max_total_num_tokens")
    if node_role == "d" and isinstance(max_tokens, int) and max_tokens > 0 and not cfg.workload.dataset_path:
        attn_dp = info.get("attn_dp_size")
        dp_size = attn_dp if isinstance(attn_dp, int) and attn_dp > 1 else info.get("dp_size")
        dp = dp_size if isinstance(dp_size, int) and dp_size > 1 else 1
        per_dp_conc = math.ceil(target_max_conc / dp)
        est_kv = per_dp_conc * (cfg.workload.input_len + cfg.workload.output_len)
        if est_kv > max_tokens * 0.95:
            dp_note = f", dp={dp}" if dp > 1 else ""
            warnings.append(
                f"[D] estimated peak KV tokens ({per_dp_conc} * {cfg.workload.input_len + cfg.workload.output_len} "
                f"= {est_kv:,}{dp_note}) exceeds 95% of max_total_num_tokens ({max_tokens:,}). "
                "Expect KV preemption/retraction at high concurrency."
            )

    spec_algo = info.get("speculative_algorithm")
    if (
        (node_role == "d" or test_role == "single")
        and spec_algo
        and str(spec_algo).lower() not in ("none", "null", "false")
        and not cfg.workload.dataset_path
    ):
        warnings.append(
            f"[{node_role.upper()}] speculative_algorithm={spec_algo} with synthetic prompts: "
            "acceptance length is typically lower on synthetic text than on real-world workloads "
            "(throughput will be higher on real datasets, or you can set a fixed SGLANG_SIMULATE_ACC_LEN "
            "on D to simulate real-world acceptance length)."
        )

    return errors, warnings


async def run_preflight(
    session: aiohttp.ClientSession,
    cfg: BenchConfig,
    role: Optional[str] = None,
) -> PreflightResult:
    res = PreflightResult()
    test_role = role or ("single" if cfg.mode == "single" else "p")

    model_id = cfg.workload.model or await fetch_model_id(session, cfg.endpoints.router)
    if model_id:
        res.model_id = model_id
    else:
        res.warnings.append(
            f"Could not auto-detect model id from {cfg.endpoints.router} (/v1/models or /get_model_info)."
        )

    p_max_conc = max(cfg.sweep.p.probe_concurrency) if cfg.sweep.p.probe_concurrency else 32
    d_max_conc = max(cfg.sweep.d.concurrency) if cfg.sweep.d.concurrency else 64
    single_max_conc = max(cfg.sweep.single.concurrency) if cfg.sweep.single.concurrency else 64

    if test_role == "single":
        target_conc = single_max_conc
    elif test_role == "d":
        target_conc = d_max_conc
    else:
        target_conc = p_max_conc

    check_p = True
    check_d = test_role == "d" or (cfg.mode == "pd" and test_role != "single")

    if check_p and cfg.endpoints.p_metrics:
        p_info = await fetch_server_info(session, cfg.endpoints.p_metrics)
        res.p_info = p_info
        if p_info is None:
            res.warnings.append(f"[P] cannot read /server_info from {cfg.endpoints.p_metrics}")
        else:
            errs, warns = inspect_server_info(p_info, "p", cfg, target_conc, test_role=test_role)
            res.errors.extend(errs)
            res.warnings.extend(warns)
    elif not cfg.endpoints.p_metrics:
        res.warnings.append(
            "endpoints.p_metrics is not configured; cache hit rate and P server flags cannot be verified."
        )

    if check_d and cfg.endpoints.d_metrics:
        d_info = await fetch_server_info(session, cfg.endpoints.d_metrics)
        res.d_info = d_info
        if d_info is None:
            res.errors.append(f"[D] unreachable or cannot read /server_info from {cfg.endpoints.d_metrics}")
        else:
            errs, warns = inspect_server_info(d_info, "d", cfg, d_max_conc, test_role="d")
            res.errors.extend(errs)
            res.warnings.extend(warns)
    elif check_d and not cfg.endpoints.d_metrics:
        res.warnings.append(
            "endpoints.d_metrics is not configured; D max_running_requests, retractions, and KV queues cannot be verified."
        )

    router_ok = False
    for path in ("/health", "/health_generate", "/v1/models"):
        try:
            async with session.get(
                f"{cfg.endpoints.router}{path}",
                timeout=aiohttp.ClientTimeout(total=5.0),
            ) as resp:
                if resp.status < 500:
                    router_ok = True
                    break
        except Exception:
            continue
    if not router_ok:
        res.errors.append(f"Router endpoint unreachable: {cfg.endpoints.router}")

    res.ok = len(res.errors) == 0
    return res

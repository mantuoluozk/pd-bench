"""Minimal configuration schema for single- and multi-scenario PD benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

VALID_METRICS = ("mean", "p50", "p90", "p95", "p99")
VALID_MODES = ("pd", "p_only", "single")


@dataclass
class EndpointsConfig:
    router: str
    p_metrics: Optional[str] = None
    d_metrics: Optional[str] = None

    def normalized(self) -> "EndpointsConfig":
        return EndpointsConfig(
            router=self.router.rstrip("/"),
            p_metrics=self.p_metrics.rstrip("/") if self.p_metrics else None,
            d_metrics=self.d_metrics.rstrip("/") if self.d_metrics else None,
        )


@dataclass
class GpusConfig:
    p: int = 8
    d: int = 8


@dataclass
class WorkloadConfig:
    api: str = "chat"              # Default: /v1/chat/completions (realistic chat template)
    model: Optional[str] = None
    input_len: int = 102400
    output_len: int = 1024
    dataset_path: Optional[str] = None
    page_size: int = 256
    p_cache_hit: float = 0.90
    d_feed_cache_hit: float = 0.99
    cache_hit_tol: float = 0.02
    tokenizer_path: Optional[str] = None
    allow_fake_prompt: bool = False  # Only for unit tests without a local HF tokenizer
    seed: int = 42
    ignore_eos: bool = True
    request_timeout_s: float = 600.0
    max_error_rate: float = 0.02

    def target_hit_rate(self, role: str) -> float:
        if role == "d":
            return self.d_feed_cache_hit
        return self.p_cache_hit

    def uses_prefix_cache(self, role: str) -> bool:
        return self.target_hit_rate(role) > 0.0

    def output_len_for(self, role: str) -> int:
        return 1 if role == "p" else self.output_len

    def aligned_prefix_len(self, role: str) -> int:
        rate = self.target_hit_rate(role)
        if rate <= 0.0:
            return 0
        raw = int(round(self.input_len * rate))
        aligned = (raw // self.page_size) * self.page_size if self.page_size > 1 else raw
        return max(0, min(aligned, max(0, self.input_len - 1)))


@dataclass
class SLAConfig:
    ttft_ms: Dict[str, float] = field(default_factory=dict)
    tpot_ms: Dict[str, float] = field(default_factory=dict)

    def rules_for(self, role: str) -> Dict[str, float]:
        if role == "p":
            return self.ttft_ms
        if role == "d":
            return self.tpot_ms
        return {}


@dataclass
class PSweepConfig:
    probe_concurrency: List[int] = field(default_factory=lambda: [4, 8, 16, 32])
    probe_requests_factor: int = 3
    rps: Optional[List[float]] = None     # None => auto-derived from Stage 1 probe!
    rps_points: int = 6
    num_requests: Optional[int] = None    # None => adaptive (max(rps*30, 64), capped at 1024)
    max_concurrency: int = 512
    trim_warmup_s: float = 5.0
    burstiness: float = float("inf")      # inf = uniform (default); 1.0 = poisson
    cooldown_s: float = 3.0
    auto_expand: bool = True


@dataclass
class DSweepConfig:
    concurrency: List[int] = field(default_factory=lambda: [16, 32, 48, 64, 96])
    waves: int = 4                        # Steady-state waves: num_requests = max(waves * conc, min_requests)
    min_requests: int = 36
    num_requests: Optional[int] = None    # Optional explicit override
    trim_warmup_frac: float = 0.20        # Trim first 20% of requests (warmup ramp)
    min_conc_ratio: float = 0.70
    cooldown_s: float = 3.0
    auto_expand: bool = True


@dataclass
class SweepConfig:
    p: PSweepConfig = field(default_factory=PSweepConfig)
    d: DSweepConfig = field(default_factory=DSweepConfig)
    single: DSweepConfig = field(default_factory=lambda: DSweepConfig(concurrency=[16, 32, 64, 128]))


@dataclass
class SizingConfig:
    discount: float = 0.90
    max_nodes_per_side: int = 16
    kv_transfer_headroom_ms: float = 0.0


@dataclass
class BenchConfig:
    endpoints: EndpointsConfig
    gpus_per_node: GpusConfig = field(default_factory=GpusConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    sla: SLAConfig = field(default_factory=SLAConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    sizing: SizingConfig = field(default_factory=SizingConfig)
    output_dir: str = "results"
    scenario_name: str = "default"
    mode: str = "pd"
    live_interval_s: float = 2.0


@dataclass
class ScenarioInfo:
    name: str
    mode: str
    input_len: int
    output_len: int
    dataset_path: Optional[str]
    p_cache_hit: float
    d_feed_cache_hit: float
    sla: SLAConfig


def _validate_sla_map(name: str, data: Any) -> Dict[str, float]:
    if not data:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"sla.{name} must be a mapping like {{mean: 4000}} or {{p90: 4000}}")
    out: Dict[str, float] = {}
    for k, v in data.items():
        key = str(k).lower().strip()
        if key not in VALID_METRICS:
            raise ValueError(f"Unknown SLA metric '{k}' in sla.{name}; allowed: {VALID_METRICS}")
        val = float(v)
        if val <= 0:
            raise ValueError(f"sla.{name}.{key} must be > 0, got {val}")
        out[key] = val
    return out


def _parse_sla(raw_sla: Any) -> SLAConfig:
    """Supports both flat (`ttft_mean: 4000`, `tpot_p90: 35`) and nested (`ttft_ms: {mean: 4000}`)."""
    if not raw_sla:
        return SLAConfig()
    if not isinstance(raw_sla, dict):
        raise ValueError("sla must be a mapping")
    ttft = _validate_sla_map("ttft_ms", raw_sla.get("ttft_ms"))
    tpot = _validate_sla_map("tpot_ms", raw_sla.get("tpot_ms"))
    for k, v in raw_sla.items():
        key = str(k).lower().strip()
        if key in ("ttft_ms", "tpot_ms"):
            continue
        if key.startswith("ttft_"):
            metric = key[5:]
            if metric not in VALID_METRICS:
                raise ValueError(f"Unknown SLA metric '{k}'; allowed suffixes: {VALID_METRICS}")
            val = float(v)
            if val <= 0:
                raise ValueError(f"sla.{k} must be > 0, got {val}")
            ttft[metric] = val
        elif key.startswith("tpot_"):
            metric = key[5:]
            if metric not in VALID_METRICS:
                raise ValueError(f"Unknown SLA metric '{k}'; allowed suffixes: {VALID_METRICS}")
            val = float(v)
            if val <= 0:
                raise ValueError(f"sla.{k} must be > 0, got {val}")
            tpot[metric] = val
        else:
            raise ValueError(f"Unknown SLA key '{k}'; use ttft_mean/ttft_p90/tpot_mean/tpot_p90 or ttft_ms/tpot_ms")
    return SLAConfig(ttft_ms=ttft, tpot_ms=tpot)


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    out.update({k: v for k, v in override.items() if v is not None})
    return out


def _read_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a YAML mapping: {p}")
    return raw


def _parse_p_sweep(raw: Dict[str, Any]) -> PSweepConfig:
    probe_raw = raw.get("probe_concurrency", [4, 8, 16, 32])
    probe_list = [int(x) for x in probe_raw]
    rps_raw = raw.get("rps")
    rps_list = [float(x) for x in rps_raw] if isinstance(rps_raw, list) and rps_raw else None
    if rps_list and any(x <= 0 for x in rps_list):
        raise ValueError("sweep.p.rps values must be > 0")
    return PSweepConfig(
        probe_concurrency=probe_list,
        probe_requests_factor=int(raw.get("probe_requests_factor", 3)),
        rps=rps_list,
        rps_points=int(raw.get("rps_points", 6)),
        num_requests=int(raw["num_requests"]) if raw.get("num_requests") is not None else None,
        max_concurrency=int(raw.get("max_concurrency", 512)),
        trim_warmup_s=float(raw.get("trim_warmup_s", 5.0)),
        burstiness=(
            1.0
            if str(raw.get("arrival", "")).lower().strip() == "poisson"
            else (
                float("inf")
                if str(raw.get("arrival", "")).lower().strip() == "uniform"
                else float(raw.get("burstiness", float("inf")))
            )
        ),
        cooldown_s=float(raw.get("cooldown_s", 3.0)),
        auto_expand=bool(raw.get("auto_expand", True)),
    )


def _parse_d_sweep(raw: Dict[str, Any], default_conc: List[int]) -> DSweepConfig:
    conc_raw = raw.get("concurrency", default_conc)
    conc_list = [int(x) for x in conc_raw]
    if not conc_list or any(x <= 0 for x in conc_list):
        raise ValueError("concurrency must be a non-empty list of positive integers")
    return DSweepConfig(
        concurrency=conc_list,
        waves=int(raw.get("waves", 4)),
        min_requests=int(raw.get("min_requests", 36)),
        num_requests=int(raw["num_requests"]) if raw.get("num_requests") is not None else None,
        trim_warmup_frac=float(raw.get("trim_warmup_frac", 0.20)),
        min_conc_ratio=float(raw.get("min_conc_ratio", 0.70)),
        cooldown_s=float(raw.get("cooldown_s", 3.0)),
        auto_expand=bool(raw.get("auto_expand", True)),
    )


def _build_bench_config(raw: Dict[str, Any], sc_raw: Optional[Dict[str, Any]] = None) -> BenchConfig:
    ep_raw = raw.get("endpoints") or {}
    if not ep_raw.get("router"):
        raise ValueError("endpoints.router is required")
    endpoints = EndpointsConfig(
        router=str(ep_raw["router"]),
        p_metrics=str(ep_raw["p_metrics"]) if ep_raw.get("p_metrics") else None,
        d_metrics=str(ep_raw["d_metrics"]) if ep_raw.get("d_metrics") else None,
    ).normalized()

    gpu_raw = raw.get("gpus_per_node") or {}
    gpus = GpusConfig(p=int(gpu_raw.get("p", 8)), d=int(gpu_raw.get("d", 8)))

    sc = sc_raw or {}
    mode = str(sc.get("mode", raw.get("mode", "pd"))).lower().strip()
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got '{mode}'")
    scenario_name = str(sc.get("name", raw.get("name", "default"))).strip() or "default"

    # Merge top-level options (clean top-level keys without forcing a bloated `defaults:` block)
    top_wl = {
        k: raw[k]
        for k in ("api", "model", "tokenizer_path", "page_size", "cache_hit_tol", "seed", "ignore_eos", "allow_fake_prompt")
        if k in raw
    }
    defaults = _merge(top_wl, raw.get("defaults") or {})
    wl_base = _merge(defaults, raw.get("workload") or {})
    wl_sc = {
        k: sc[k]
        for k in (
            "api", "model", "input_len", "output_len", "dataset_path", "page_size",
            "cache_hit", "p_cache_hit", "d_feed_cache_hit", "cache_hit_tol",
            "tokenizer_path", "allow_fake_prompt", "seed", "ignore_eos",
            "request_timeout_s", "max_error_rate",
        )
        if k in sc
    }
    wl_raw = _merge(wl_base, wl_sc)

    api = str(wl_raw.get("api", "chat")).lower().strip()
    if api != "chat":
        raise ValueError(
            "pd-bench uses '/v1/chat/completions' (api='chat') so prompts match real chat-template "
            "workloads without garbage outputs from raw '/generate'."
        )

    if "p_cache_hit" in wl_raw:
        p_cache_hit = float(wl_raw["p_cache_hit"])
    elif "cache_hit" in wl_raw:
        p_cache_hit = float(wl_raw["cache_hit"])
    else:
        p_cache_hit = 0.0

    d_feed_cache_hit = float(wl_raw.get("d_feed_cache_hit", 0.99))
    for label, rate in (("p_cache_hit", p_cache_hit), ("d_feed_cache_hit", d_feed_cache_hit)):
        if not (0.0 <= rate < 1.0):
            raise ValueError(f"{label} must be in [0.0, 1.0), got {rate}")

    tokenizer_path = str(wl_raw["tokenizer_path"]) if wl_raw.get("tokenizer_path") else None
    dataset_path = str(wl_raw["dataset_path"]) if wl_raw.get("dataset_path") else None
    allow_fake = bool(wl_raw.get("allow_fake_prompt", False))
    if not dataset_path and not tokenizer_path and not allow_fake:
        raise ValueError(
            "tokenizer_path is required to build accurate natural-text chat prompts "
            "(prevents BPE length mismatch). Set top-level `tokenizer_path: /path/to/model`."
        )

    workload = WorkloadConfig(
        api="chat",
        model=str(wl_raw["model"]) if wl_raw.get("model") else None,
        input_len=int(wl_raw.get("input_len", 102400)),
        output_len=int(wl_raw.get("output_len", 1024)),
        dataset_path=dataset_path,
        page_size=int(wl_raw.get("page_size", 256)),
        p_cache_hit=p_cache_hit,
        d_feed_cache_hit=d_feed_cache_hit,
        cache_hit_tol=float(wl_raw.get("cache_hit_tol", 0.02)),
        tokenizer_path=tokenizer_path,
        allow_fake_prompt=allow_fake,
        seed=int(wl_raw.get("seed", 42)),
        ignore_eos=bool(wl_raw.get("ignore_eos", True)),
        request_timeout_s=float(wl_raw.get("request_timeout_s", 600.0)),
        max_error_rate=float(wl_raw.get("max_error_rate", 0.02)),
    )

    sla = _parse_sla(sc.get("sla") if "sla" in sc else raw.get("sla"))

    sw_base = raw.get("sweep") or {}
    sw_sc = sc.get("sweep") or {}
    sw_p = _parse_p_sweep(_merge(sw_base.get("p") or {}, sw_sc.get("p") or {}))
    sw_d = _parse_d_sweep(_merge(sw_base.get("d") or {}, sw_sc.get("d") or {}), [16, 32, 48, 64, 96])
    sw_single = _parse_d_sweep(_merge(sw_base.get("single") or {}, sw_sc.get("single") or {}), [16, 32, 64, 128])
    # Shorthand: scenario-level `p_rps` or `d_concurrency` or `concurrency`
    if "p_rps" in sc and sc["p_rps"]:
        sw_p.rps = [float(x) for x in sc["p_rps"]]
    if "d_concurrency" in sc and sc["d_concurrency"]:
        sw_d.concurrency = [int(x) for x in sc["d_concurrency"]]
    if "concurrency" in sc and sc["concurrency"]:
        if mode == "single":
            sw_single.concurrency = [int(x) for x in sc["concurrency"]]
        else:
            sw_d.concurrency = [int(x) for x in sc["concurrency"]]

    sz_raw = _merge(raw.get("sizing") or {}, sc.get("sizing") or {})
    sizing = SizingConfig(
        discount=float(sz_raw.get("discount", raw.get("discount", 0.90))),
        max_nodes_per_side=int(sz_raw.get("max_nodes_per_side", 16)),
        kv_transfer_headroom_ms=float(sz_raw.get("kv_transfer_headroom_ms", 0.0)),
    )
    if not (0.0 < sizing.discount <= 1.0):
        raise ValueError(f"discount must be in (0, 1], got {sizing.discount}")

    return BenchConfig(
        endpoints=endpoints,
        gpus_per_node=gpus,
        workload=workload,
        sla=sla,
        sweep=SweepConfig(p=sw_p, d=sw_d, single=sw_single),
        sizing=sizing,
        output_dir=str(sc.get("output_dir", raw.get("output_dir", "results"))),
        scenario_name=scenario_name,
        mode=mode,
        live_interval_s=float(raw.get("live_interval_s", 2.0)),
    )


def list_scenarios(path: str | Path) -> List[ScenarioInfo]:
    raw = _read_yaml(path)
    sc_list = raw.get("scenarios")
    if not sc_list:
        cfg = _build_bench_config(raw)
        return [
            ScenarioInfo(
                name=cfg.scenario_name,
                mode=cfg.mode,
                input_len=cfg.workload.input_len,
                output_len=cfg.workload.output_len,
                dataset_path=cfg.workload.dataset_path,
                p_cache_hit=cfg.workload.p_cache_hit,
                d_feed_cache_hit=cfg.workload.d_feed_cache_hit,
                sla=cfg.sla,
            )
        ]
    return [
        ScenarioInfo(
            name=cfg.scenario_name,
            mode=cfg.mode,
            input_len=cfg.workload.input_len,
            output_len=cfg.workload.output_len,
            dataset_path=cfg.workload.dataset_path,
            p_cache_hit=cfg.workload.p_cache_hit,
            d_feed_cache_hit=cfg.workload.d_feed_cache_hit,
            sla=cfg.sla,
        )
        for cfg in (_build_bench_config(raw, item) for item in sc_list)
    ]


def load_config(path: str | Path, scenario: Optional[str] = None) -> BenchConfig:
    raw = _read_yaml(path)
    sc_list = raw.get("scenarios")
    if not sc_list:
        return _build_bench_config(raw)
    if scenario is None:
        if len(sc_list) == 1:
            return _build_bench_config(raw, sc_list[0])
        names = [str(x.get("name", "<unnamed>")) for x in sc_list]
        raise ValueError(
            f"Config defines {len(sc_list)} scenarios; pass -s <name>. Available: {', '.join(names)}"
        )
    for item in sc_list:
        if str(item.get("name")) == scenario:
            return _build_bench_config(raw, item)
    names = [str(x.get("name", "<unnamed>")) for x in sc_list]
    raise ValueError(f"Scenario '{scenario}' not found. Available: {', '.join(names)}")

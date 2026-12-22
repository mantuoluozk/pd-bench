<div align="center">

# pd-bench

**Single-node Prefill/Decode (PD) disaggregation benchmarking and ratio sizing for SGLang & vLLM.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Engines](https://img.shields.io/badge/Engines-SGLang%20%7C%20vLLM-orange)
![CI](https://github.com/mantuoluozk/pd-bench/actions/workflows/ci.yml/badge.svg)

**English** | [简体中文](README_zh.md)

Measure single-node Prefill and Decode limits with automated validation, derive recommended `xPyD` ratios to validate, and generate reproducible reports and SVG curves from one YAML file and one command.

</div>

---

## Features

- **Standard `/v1/chat/completions` traffic**: Builds coherent natural-text prompts calibrated locally via `tokenizer_path` so chat templates and token lengths match real serving traffic.
- **Two-stage P sizing and steady-state D sweeps**: All P single-node requests use `output_len: 1` (both Stage 1 and Stage 2) to eliminate Decode interference.
  1. **P Stage 1 (Probe)**: Sweeps concurrency (`4 → 8 → 16 → 32`, auto-doubling while QPS keeps scaling `> 5%` and stops early on `>= 2×` TTFT SLA queueing or `max_running_requests`).
  2. **P Stage 2 (RPS baseline)**: Evaluates open-loop RPS across `0.60×–1.15× Q_max` (`uniform` by default; `poisson` optional), auto-extending until `2` consecutive FAILs confirm the upper boundary and bisecting wide PASS/FAIL gaps.
  3. **D (Steady state)**: Runs closed-loop multi-wave concurrency (default `max(4 × conc, 36)` requests) with P feeding at `99%` prefix cache hit (`d_feed_cache_hit: 0.99`) so P never bottlenecks D, auto-extending up to `max_running_requests` if needed, with 20% warmup trimming and aligned Prometheus snapshots.
- **Explicit PD prefix-cache checks**: Verifies P-side `disable_radix_cache` and Prometheus `Δcached_tokens / Δprompt_tokens`, while keeping D-side `--disable-radix-cache` compliant. For uncached scenarios (`cache_hit: 0.0`), D single-node testing feeds through P at `99%` cache hit by default so P does not bottleneck D.
- **Real-time monitoring**: Prints `inflight`, `err`, `qps`, `ttft`/`tpot`, `run`, `q`, `kv%`, and `retr` every 2 seconds while running.
- **Flexible SLA, Goodput & offline re-scoring**: Specify only the metrics you need in `ms` using `ttft_<metric>` / `tpot_<metric>` (supported: `mean`, `p50`, `p90`, `p95`, `p99`), e.g. `sla: { ttft_p90: 4000, tpot_p90: 20 }`. Nested form (`ttft_ms: { p90: 4000 }`) also works. Per-request **Goodput (`goodput_pct` / `goodput_qps`)** is reported automatically, and `raw/*.jsonl` + `*.meta.json` are saved for offline re-evaluation.
- **SGLang & vLLM compatible**: Standard `/v1/chat/completions` traffic with automatic Prometheus detection for both `sglang:*` and `vllm:*` metrics.
- **Zero-dependency charts & CSV export**: Generates self-contained `.svg` curves automatically (plus `.png` when `matplotlib` is installed), along with per-stage `p.csv`/`d.csv` and a combined `summary.csv` ready for spreadsheets.

```text
  config.yaml ──► Preflight Check ──► P (Probe → RPS) ──► D (Steady Conc) ──► xPyD Ratio + Report + SVG
```

---

## Quick Start

### 1. Clone (Zero-Install in SGLang Containers)

```bash
git clone https://github.com/mantuoluozk/pd-bench.git
cd pd-bench
```

Inside an SGLang container, `aiohttp`, `PyYAML`, and `transformers` are normally pre-installed—no installation is required. On a bare machine without them, install all optional dependencies with one command:

```bash
pip install -e ".[all]"
```

### 2. Config (`my_model.yaml`)

```yaml
endpoints:
  router: http://<ROUTER_HOST>:30000
  p_metrics: http://<P_HOST>:32024
  d_metrics: http://<D_HOST>:32026

tokenizer_path: /path/to/model

scenarios:
  - name: long_100k_1k_cache90
    input_len: 102400
    output_len: 1024
    cache_hit: 0.90
    sla: { ttft_mean: 4000, tpot_mean: 20 }
```

See [`configs/suite_example.yaml`](configs/suite_example.yaml) for a multi-scenario suite covering uncached, prefix-cached, single-node (`mode: single`), prefill-only (`mode: p_only`), and JSONL dataset replay.

### 3. Run

```bash
cd pd-bench
python3 run.py -c configs/quickstart.yaml
```

For multi-scenario YAML files, select a scenario with `-s`:

```bash
python3 run.py -c configs/suite_example.yaml -s long_100k_1k_cache90
```

Outputs are saved under `results/<scenario>/`:

```text
results/long_100k_1k_cache90/
├── p-<ts>/      { p.csv, raw/*.jsonl, raw/*.meta.json, charts/p_ttft_vs_rps.svg }
├── d-<ts>/      { d.csv, raw/*.jsonl, raw/*.meta.json, charts/d_tpot_vs_conc.svg }
└── report-<ts>/ { report.md, summary.csv, charts/*.svg }
```

---

## Example Output

```text
=== Stage 1: P Concurrency Probe ([4, 8, 16, 32]) ===
  [P-probe conc=8  |   4.0s] 6/16 inflight=8 err=0 qps=1.50 ttft=2180ms run=6 q=0 kv=38%
  [P-probe conc=16 |   6.0s] 18/32 inflight=16 err=0 qps=3.00 ttft=2940ms run=10 q=2 kv=52%
--> Derived Stage-2 RPS list from peak QPS 3.50: [2.0, 2.5, 2.75, 3.25, 3.5, 4.0]

=== D Steady-State Concurrency Sweep ([16, 32, 48, 64, 96]) ===
  [D conc=48 |  12.0s] 16/192 inflight=48 err=0 qps=1.78 out=1821t/s tpot=17.6ms run=48 q=0 kv=12%
[D conc=48] qps=1.78 goodput=77.9% out_tps=1821 ttft(p90=3408.6) tpot(mean=17.64, p90=21.15, p99=24.09)ms -> PASS

=== PD Ratio & Throughput Estimate (long_100k_1k_cache90) ===
1P best valid PASS: 3.632 QPS (371,974 tok/s) | mean=2581.4ms, p90=3028.7ms, p99=3339.7ms
1D best valid PASS: 1.778 QPS (1,821 tok/s)   | mean=17.64ms,  p90=21.15ms,  p99=24.09ms
--------------------------------------------------------------------------------------------
Ratio       GPUs    Bot   QPS(cons/ceil)     Out(tok/s/GPU)   Total(tok/s/GPU)
*1P2D        24   D+2%     3.20 / 3.56        136.5 / 151.7        13,791
 4P9D       104   P+9%    13.08 / 14.53       128.8 / 143.1        13,005
 3P7D        80   P+12%    9.81 / 10.90       125.5 / 139.5        12,680
```

---

## Real Benchmark Example (100K / 1K, 90% Prefix Cache)

Single-node estimates on an 8×GPU-per-node disaggregated SGLang `0.5.18` setup (`ttft_mean <= 4000ms`, `tpot_mean <= 20ms`, `hit=0.900` on P, `hit=0.990` feed on D, `err=0.0%`):

| Metric | 1P Best Valid PASS | 1D Best Valid PASS | Recommended Validation Ratio | Output tok/s/GPU (Cons. / Ceil.) | Total tok/s/GPU (Cons.) |
| :--- | ---: | ---: | :--- | ---: | ---: |
| **Result** | **3.632 QPS** (`371,974 tok/s`, `ttft_mean=2581ms`) | **1.778 QPS** (`1,821 tok/s`, `tpot_mean=17.64ms`) | **`1P2D` (24 GPUs, D +2%)** | **`136.5 / 151.7`** | **`13,791`** |

<p align="center">
  <img src="docs/examples/p_ttft_vs_rps.svg" width="49%" alt="P-node TTFT vs Target RPS" />
  <img src="docs/examples/d_tpot_vs_conc.svg" width="49%" alt="D-node TPOT vs Concurrency" />
</p>

## Optional Flags

| Command | Purpose |
| :--- | :--- |
| `python3 run.py -c configs/suite_example.yaml --list` | List scenarios defined in a YAML file |
| `python3 run.py -c configs/suite_example.yaml --all` | Smart batch mode: runs all scenarios matching P's current cache state (2 runs, 1 P restart) |
| `python3 run.py -c my.yaml --only check` | Run preflight health and server-flag checks only |
| `python3 run.py -c my.yaml --only p` / `d` / `single` | Run a single stage |
| `python3 run.py -c my.yaml --only calc --raw` | Re-evaluate SLA from `raw/*.jsonl` and `*.meta.json` |
| `python3 run.py -c my.yaml --only calc --p p.csv --d d.csv` | Compute ratios offline from existing CSV files |

> **Uncached scenarios (`cache_hit: 0.0`)**: P runs with `--disable-radix-cache` during the P test. For the D test, restart P without `--disable-radix-cache` so it can serve the `99%` cache-hit feed. `run.py` detects this state automatically and prints the next command after P finishes.

---

## Server-Side Checklist

Key SGLang PD settings and pitfalls to verify on P, D, and Router nodes before benchmarking:

1. **Keep `--disable-radix-cache` on D nodes**: In standard PD disaggregation, prefix matching and KV reuse happen on P. D receives ready KV blocks and normally runs with `--disable-radix-cache` in both cached and uncached business scenarios.
2. **Match P-side cache flag to the test stage**: For cached P tests, leave radix cache enabled on P. For uncached P tests (`cache_hit: 0.0`), start P with `--disable-radix-cache`. When running the single-node D test for an uncached scenario, re-enable radix cache on P so the `99%` cache-hit feed can saturate D.
3. **Size `--max-running-requests` above target concurrency**: Set `--max-running-requests` at least equal to your maximum sweep concurrency (ideally `1.5×–2×` headroom). If it is too low, requests queue outside the active batch, depressing actual concurrency and skewing TPOT and throughput.
4. **Enable `--enable-metrics` and `--enable-cache-report`**: Required for queue/KV/retraction sampling and exact Prometheus cache-hit verification. Note that `sglang:cached_tokens_total` is only exported after at least one full KV page hit (handled automatically by the 2× warmup).
5. **Watch `--tokenizer-worker-num` on accelerators with process limits**: On devices with `max_proc_per_quantum=8`, tokenizer workers that inherit GPU visibility can open runtime contexts on device 0, causing runlist oversubscription and severe slowdown. Keep `--tokenizer-worker-num <= 7` unless device visibility is explicitly isolated.
6. **Verify lossless RDMA / RoCE QoS across P and D**: Ensure matching `MTU`, DSCP/TC, and PFC configuration on both nodes, and verify `--disaggregation-ib-device` only lists healthy links. Misconfigured QoS shows up as `transfer` queue buildup or slow TTFT.
7. **Check Router, bootstrap, and Prometheus ports**: Before restarting `sglang_router`, ensure no stale router process holds its metrics port (e.g. `29000`, which causes `Address already in use`), and confirm P/D bootstrap ports are reachable across nodes.
8. **Monitor KV memory headroom and retractions**: At long context lengths (e.g. `100K`), watch `sglang:token_usage` and `sglang:num_retracted_requests_total`. Once KV retraction begins, TPOT and throughput degrade sharply.

## Validity Checks

Rows that fail hard checks are marked `INVALID`, excluded from ratio sizing, and plotted as `x`:

| Flag | Meaning |
| :--- | :--- |
| `CACHE_HIT_MISMATCH` / `CACHE_COUNTER_MISSING` / `UNEXPECTED_CACHE_HIT` | Prometheus cache hit rate deviated or counter missing |
| `MISSING_TTFT_SAMPLES` / `MISSING_TPOT_SAMPLES` | Required SLA metric had zero valid samples |
| `CLIENT_BOTTLENECK` | Actual HTTP send rate (post-semaphore) fell below 95% of target RPS |
| `MAX_RUNNING_CAPPED` | Server `max_running_requests < target_concurrency` |
| `CONC_NOT_SATURATED` | Mean in-flight concurrency stayed below target threshold |
| `KV_RETRACTION` | `sglang:num_retracted_requests_total` increased |
| `TRANSFER_FAILED` | Bootstrap or KV transfer error counter increased |
| `ERROR_RATE_HIGH` | Request error rate exceeded 2% |
| `TOKEN_USAGE_CRITICAL` / `DECODE_TRANSFER_QUEUE` | Warnings surfaced in step summaries |

<details>
<summary><b>Advanced YAML options</b> (optional)</summary>

```yaml
gpus_per_node: { p: 8, d: 8 }     # GPUs per node
page_size: 256                    # KV cache page alignment
cache_hit_tol: 0.02               # allowed hit-rate drift (±2%)
discount: 0.90                    # conservative factor for multi-node PD sizing
sweep:
  p:
    arrival: uniform              # uniform (default, smooth baseline) | poisson (bursty traffic)
    probe_concurrency: [4, 8, 16, 32]
    rps: [2.75, 3.0, 3.25, 3.5]   # explicit RPS list skips Stage-1 probe
  d:
    concurrency: [16, 32, 48, 64, 96]
    waves: 4                      # requests = max(waves * conc, 36)
```

</details>

---

## License

[MIT](LICENSE)

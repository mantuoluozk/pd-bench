<div align="center">

# ⚡ pd-bench

**One-command, verifiable Prefill/Decode (PD) disaggregation benchmarking & cluster sizing for SGLang.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![SGLang](https://img.shields.io/badge/SGLang-0.5.18-orange)
![CI](https://github.com/mantuoluozk/pd-bench/actions/workflows/ci.yml/badge.svg)

**English** | [简体中文](README_zh.md)

Stop guessing PD ratios from noisy benchmarks. Give `pd-bench` a 12-line YAML and get verified **P/D limits, optimal `xPyD` ratios, throughput estimates, and SVG curves** in one command.

</div>

---

## ✨ Why pd-bench?

Most single-node PD benchmarks disagree with real multi-node clusters because of silent measurement bugs. `pd-bench` builds verification straight into the loop:

- **Realistic chat traffic, zero garbage tokens**: Uses `/v1/chat/completions` with coherent, tokenizer-calibrated natural prose (not raw `/generate` random IDs that inflate throughput or skip chat templates).
- **2-stage P auto-sizing + steady-state D**: No more blind RPS guessing or manual `duration_s` tuning.
  1. **P Stage 1 (Probe)**: Steps concurrency (`4 → 8 → 16 → 32`) to discover peak QPS (`Q_max`).
  2. **P Stage 2 (Baseline)**: Sweeps open-loop Poisson RPS across `0.60× ~ 1.15× Q_max`.
  3. **D (Steady-State)**: Sweeps closed-loop multi-wave concurrency (with automatic warmup trimming).
- **Strict PD cache semantics**: Verifies P's `disable_radix_cache` flag and real Prometheus `Δcached_tokens / Δprompt_tokens`, while respecting that **D stays `--disable-radix-cache`**. Even in no-cache scenarios, D testing automatically feeds via P at `99%` hit rate so P never bottlenecks D.
- **Live terminal monitoring**: Prints real-time `inflight`, `err`, `qps`, `ttft`/`tpot`, `srv_run`, `queue`, `kv%`, and `retraction` every 2 seconds.
- **Flexible SLA & lossless re-scoring**: Specify only the metrics you care about (`ttft_p90`, `ttft_mean`, `tpot_mean`, etc.). Every run saves `raw/*.jsonl` + `*.meta.json` so changing SLOs never wastes GPU time.
- **Zero-dependency charts**: Outputs crisp `.svg` curves automatically (plus `.png` when `matplotlib` is installed).

```text
  config.yaml ──► Preflight Check ──► P (Probe → RPS) ──► D (Steady Conc) ──► Optimal xPyD + Report + SVG
```

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/mantuoluozk/pd-bench.git
cd pd-bench
pip install -e ".[tokenizer]"
```

> Optional extras: `pip install -e ".[tokenizer,plot,dev]"` for PNG charts and `pytest`.

### 2. Minimal Config (`my_model.yaml`)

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

> See [`configs/suite_example.yaml`](configs/suite_example.yaml) for a 7-scenario suite covering no-cache, prefix-cache, single-node (`mode: single`), prefill-only (`mode: p_only`), and JSONL dataset replay.

### 3. Run One Command

```bash
pd-bench -c my_model.yaml
```

If your YAML contains multiple scenarios, select one with `-s`:

```bash
pd-bench -c configs/suite_example.yaml -s long_100k_1k_cache90
```

Results are written to `results/<scenario>/`:

```text
results/long_100k_1k_cache90/
├── p-<ts>/      { p.csv, raw/*.jsonl, raw/*.meta.json, charts/p_ttft_vs_qps.svg }
├── d-<ts>/      { d.csv, raw/*.jsonl, raw/*.meta.json, charts/d_tpot_vs_conc.svg }
└── report-<ts>/ { report.md, charts/*.svg }
```

---

## 📟 Live Output Example

```text
=== Stage 1: P Concurrency Probe ([4, 8, 16, 32]) ===
  [P-probe conc=8  |   4.0s] 6/16 inflight=8 err=0 qps=1.50 ttft=2180ms run=6 q=0 kv=38%
  [P-probe conc=16 |   6.0s] 18/32 inflight=16 err=0 qps=3.00 ttft=2940ms run=10 q=2 kv=52%
--> Derived Stage-2 RPS list from peak QPS 3.50: [2.0, 2.5, 2.75, 3.25, 3.5, 4.0]

=== D Steady-State Concurrency Sweep ([16, 32, 48, 64, 96]) ===
  [D conc=64 |  12.0s] 14/192 inflight=64 err=0 qps=1.03 out=1052t/s tpot=17.1ms run=64 q=0 kv=74%
[D conc=64] qps=1.03 out_tps=1052 ttft(p90=3100.0) tpot(mean=17.10, p90=21.16, p99=47.63)ms -> PASS

=== PD Ratio & Throughput Estimate (long_100k_1k_cache90) ===
1P best valid PASS: 3.480 QPS (355,900 tok/s) | mean=2475.2ms, p90=3023.4ms, p99=3389.4ms
1D best valid PASS: 1.030 QPS (1,052 tok/s)   | mean=17.10ms,  p90=21.16ms,  p99=47.63ms
--------------------------------------------------------------------------------------------
Ratio       GPUs    Bot   QPS(cons/ceil)     Out(tok/s/GPU)   Total(tok/s/GPU)
*1P3D        32   D+11%    2.78 / 3.09         88.8 / 98.7          8,988
 3P10D      104   D+1%     9.27 / 10.30        91.1 / 101.2         9,218
 2P7D        72   P+4%     6.26 / 6.96         88.9 / 98.8          8,998
```

---

## 🛠️ Optional Flags

| Command | Purpose |
| :--- | :--- |
| `pd-bench -c suite.yaml --list` | List all scenarios in a multi-scenario YAML |
| `pd-bench -c my.yaml --only check` | Run preflight health/flag checks only |
| `pd-bench -c my.yaml --only p` / `d` / `single` | Re-run a single stage |
| `pd-bench -c my.yaml --only calc --raw` | Re-evaluate new SLO thresholds from `raw/*.jsonl + *.meta.json` |
| `pd-bench -c my.yaml --only calc --p p.csv --d d.csv` | Size ratios offline from existing CSV files |

> **No-cache scenario note (`cache_hit: 0.0`)**: P must run with `--disable-radix-cache` during the P test, then be restarted **without** `--disable-radix-cache` so it can feed D at `99%` cache hit. `pd-bench` detects this automatically and pauses cleanly after P with the exact next command.

---

## 🔍 Automatic Validity Checks

Rows failing hard checks are marked `INVALID`, excluded from ratio sizing, and plotted as `x`:

| Flag | Meaning |
| :--- | :--- |
| `CACHE_HIT_MISMATCH` / `UNEXPECTED_CACHE_HIT` | Prometheus hit rate drifted from target |
| `MAX_RUNNING_CAPPED` | Server `max_running_requests < target_concurrency` |
| `CONC_NOT_SATURATED` | Client average in-flight concurrency stayed below target |
| `KV_RETRACTION` | `sglang:num_retracted_requests_total` increased |
| `TRANSFER_FAILED` | Bootstrap or KV transfer error counter increased |
| `ERROR_RATE_HIGH` | Request error rate exceeded 2% |
| `CLIENT_BOTTLENECK` / `TOKEN_USAGE_CRITICAL` / `DECODE_TRANSFER_QUEUE` | Soft warnings printed in summary |

<details>
<summary><b>Advanced optional YAML keys</b> (defaults work out of the box)</summary>

```yaml
gpus_per_node: { p: 8, d: 8 }     # default: 8 / 8
page_size: 256                    # KV cache page alignment
cache_hit_tol: 0.02               # allowed hit-rate drift (±2%)
discount: 0.90                    # conservative factor for real multi-node PD
sweep:
  p:
    probe_concurrency: [4, 8, 16, 32]
    rps: [2.75, 3.0, 3.25, 3.5]   # set manually to skip Stage-1 probe
  d:
    concurrency: [16, 32, 48, 64, 96]
    waves: 3                      # requests = max(waves * conc, 36)
```

</details>

---

## License

[MIT](LICENSE)

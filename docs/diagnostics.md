# Preflight Checks & Diagnostics Guide

`pd-bench` runs two layers of automatic health checks: **Preflight checks** before a run starts, and **per-step diagnostic flags** after each sweep point. Severe issues block startup or mark the step `INVALID` (excluded from ratio sizing and plotted as `x`) so dirty runs never pollute capacity reports.

---

## 1. Preflight Checks (Before Benchmarking)

Executed automatically before each run (or standalone via `python3 run.py -c my.yaml --only check`) by inspecting Router, P, and D `/server_info`:

| Check | Level | Trigger Condition | Recommended Action |
| :--- | :---: | :--- | :--- |
| Router / D unreachable | `ERROR` | Cannot reach Router or D `/server_info` | Verify server liveness, ports, firewall, and container networking |
| P-side RadixCache mismatch | `ERROR` | `cache_hit: 0.0` with `disable_radix_cache=false`, or cached scenario with `disable_radix_cache=true` | Restart P with the matching `--disable-radix-cache` flag (D-stage always needs P cache enabled for the 99% feed) |
| D-side RadixCache enabled | `WARN` | Standard PD disaggregation with `disable_radix_cache=false` on D | Keep `--disable-radix-cache` on D unless explicitly benchmarking D-side incremental KV cache |
| `max_running_requests` too low | `ERROR` / `WARN` | Server `max_running_requests < target_concurrency` | Increase `--max-running-requests` to `1.5×–2×` of max target concurrency |
| KV memory near limit | `WARN` | Estimated peak KV tokens (accounting for `attn_dp_size`) > 95% of `max_total_num_tokens` | Lower max sweep concurrency, raise `--mem-fraction-static`, or review DP/TP settings |
| `page_size` mismatch | `WARN` | Server KV `page_size` differs from YAML `page_size` | Align YAML `page_size` with server for exact prefix cache hit rate |
| `tokenizer_worker_num > 7` | `WARN` | Server `tokenizer_worker_num > 7` | On accelerators with `max_proc_per_quantum=8`, workers inheriting GPU visibility can oversubscribe device 0 runlists; keep `<= 7` unless isolated |
| Missing metrics endpoints | `WARN` | `p_metrics` or `d_metrics` omitted in YAML | Configure both endpoints and enable `--enable-metrics --enable-cache-report` on servers |

---

## 2. Runtime Diagnostic Flags (`flags`)

Printed at the end of each step log and recorded in the `flags` column of `summary.csv`.

### 2.1 Hard Failures (Marked `INVALID`)

| Flag | Trigger Condition | Common Cause & Remediation |
| :--- | :--- | :--- |
| `TRANSFER_FAILED` | `transfer_failed` or `bootstrap_failed` counter increased | P→D RDMA/RoCE KV transfer or bootstrap handshake failed. Check `--disaggregation-ib-device`, bootstrap port reachability, `MTU`/PFC/DSCP, and mooncake logs |
| `KV_RETRACTION(N)` | `sglang:num_retracted_requests_total` increased | D-side KV cache pressure triggered request retraction/recompute. Reduce max concurrency or raise `--mem-fraction-static` |
| `CACHE_HIT_MISMATCH` | Measured Prometheus hit rate drifted beyond `cache_hit_tol` (default ±2%) | Check `page_size` alignment, P-side KV memory capacity for warmup prefixes, or external traffic evicting cached blocks |
| `UNEXPECTED_CACHE_HIT` | Uncached (`0%`) run observed > 0.5% cache hit | P was not started with `--disable-radix-cache` or shared prefixes leaked |
| `CACHE_COUNTER_MISSING` | Cached run could not read `sglang:cached_tokens_total` | Enable `--enable-metrics --enable-cache-report` on P (the tool sends 2× warmup requests to expose the counter) |
| `CLIENT_BOTTLENECK` | P-stage `actual_send_rps < 0.95 × target_rps` | Client CPU/network saturated or `sweep.p.max_concurrency` semaphore too small; raise `max_concurrency` or use a less loaded client host |
| `MAX_RUNNING_CAPPED` | Server `max_running_requests < target_concurrency` (D / single) | Increase server `--max-running-requests` |
| `CONC_NOT_SATURATED` | Mean in-flight concurrency fell below `min_conc_ratio × target_concurrency` | Very short requests, upstream queueing, or P-feed bottleneck; check `waves`, Router, and P supply |
| `ERROR_RATE_HIGH` | Request error rate exceeded `max_error_rate` (default 2%) | Inspect `raw/*.jsonl` for HTTP status codes / errors (timeouts, OOM, Router 503) |
| `NO_SUCCESS` / `MISSING_TTFT_SAMPLES` / `MISSING_TPOT_SAMPLES` | Zero successful requests or missing SLA samples in steady window | Check server health, streaming responses, and ensure `trim_warmup_s` is shorter than the step window |
| `COUNTER_RESET` | Prometheus monotonic counter reset during the step | Server crashed or restarted mid-step; inspect server logs and re-run |

### 2.2 Informational Warnings (Still `VALID`, Worth Inspecting)

| Flag | Trigger Condition | Meaning & What to Check |
| :--- | :--- | :--- |
| `DECODE_TRANSFER_QUEUE(N)` | Peak D-side KV transfer queue ≥ 4 | Expected at high concurrency on long contexts (e.g. 100K) under 1P→1D feed; if seen at low concurrency or with severe TTFT spikes, check RDMA bandwidth, QoS/PFC, or degraded links |
| `DECODE_PREALLOC_QUEUE(N)` | Peak D-side KV prealloc queue ≥ 4 | D-side KV memory tightening or bursty admissions; watch alongside `TOKEN_USAGE_CRITICAL` and `KV_RETRACTION` |
| `TOKEN_USAGE_CRITICAL(x)` | Peak `sglang:token_usage` ≥ 0.95 | KV memory near exhaustion; higher concurrency risks `KV_RETRACTION` |
| `OUTPUT_LEN_MISMATCH(a/b)` | > 5% of successful requests did not match target `output_len` | Server ignored `ignore_eos`, hit `max_model_len`, or stopped early |

---

## 3. Server-Side Quick Checklist

1. **Cache flags**: Match P's `--disable-radix-cache` to the test stage (enabled for cached P & all D-stage feeds; disabled for uncached P). On D, keep `--disable-radix-cache` for uncached or short-context workloads, and consider enabling `--disaggregation-decode-enable-radix-cache` (with `SGLANG_EXPERIMENTAL_DSV4_DECODE_RADIX_CACHE=1`, without D-side HiCache, and with sufficient warmup across DP ranks) for long-context cached workloads (e.g. 40K/100K/128K @ 90%) to share prefix KV memory and cut P->D transfer.
2. **Concurrency & KV headroom**: Set `--max-running-requests` to `1.5×–2×` of max sweep concurrency and watch `sglang:token_usage` / retractions on long contexts.
3. **Metrics**: Enable `--enable-metrics` on P/D and `--enable-cache-report` on P. This automatically exposes prefix cache hit rate, queue/KV metrics, and speculative decoding `spec_accept_length` (derived from `Δsglang:generation_tokens_total / Δsglang:spec_verify_calls_total` or `sglang:spec_accept_length`, with no extra server flags needed).
4. **Speculative decoding with synthetic prompts**: When speculative decoding (MTP/EAGLE/DSPARK) is enabled on D, synthetic prompts yield lower acceptance length than real text, giving a conservative throughput lower bound; throughput will be higher on real-world datasets (`dataset_path`), or you can set a fixed `SGLANG_SIMULATE_ACC_LEN` during pure performance benchmarking to simulate real-world acceptance rates.
5. **Tokenizer workers**: On devices with `max_proc_per_quantum=8`, keep `--tokenizer-worker-num <= 7` unless device visibility is isolated.
6. **RDMA / RoCE QoS**: Verify matching `MTU`, DSCP/TC, and PFC across P and D, and only list healthy links in `--disaggregation-ib-device`.
7. **Port hygiene**: Clean up stale `sglang_router` processes before restart (avoiding metrics port `Address already in use`) and verify cross-node bootstrap port connectivity.

---

## 4. Known Blind Spots

- **Degraded (but non-failing) RDMA links**: A link falling back to slow speeds or experiencing congestion without errors won't emit `TRANSFER_FAILED`; instead look for elevated `DECODE_TRANSFER_QUEUE` and higher TTFT.
- **Kernel / CUDA-Graph misconfiguration**: Suboptimal kernel configs or undersized `--cuda-graph-max-bs` do not trigger error flags and should be diagnosed via TPOT/throughput baselines or profiling traces.

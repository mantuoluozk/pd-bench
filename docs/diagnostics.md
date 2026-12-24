# Preflight Checks & Diagnostics Guide

`pd-bench` runs two layers of automatic health checks: **Preflight checks** before a run starts, and **per-step diagnostic flags** after each sweep point. Severe issues block startup or mark the step `INVALID` (excluded from ratio sizing and plotted as `x`) so dirty runs never pollute capacity reports.

---

## 1. Preflight Checks (Before Benchmarking)

Executed automatically before each run (or standalone via `python3 run.py -c my.yaml --only check`) by inspecting Router, P, and D `/server_info`:

| Check | Level | Trigger Condition | Recommended Action |
| :--- | :---: | :--- | :--- |
| Router / D unreachable | `ERROR` | Cannot reach Router or D `/server_info` | Verify server liveness, ports, firewall, and container networking |
| P-side RadixCache mismatch | `ERROR` | `cache_hit: 0.0` with `disable_radix_cache=false`, or cached scenario with `disable_radix_cache=true` | Restart P with the matching `--disable-radix-cache` flag (D-stage always needs P cache enabled for the 99% feed) |
| D-side RadixCache (scenario-aware) | `WARN` | Uncached/short workload with `disable_radix_cache=false`, OR long-context cached workload (`>= 32K`, `hit >= 50%`) with `disable_radix_cache=true` | Keep `--disable-radix-cache` for uncached/short workloads; for long-context cached workloads consider `--disaggregation-decode-enable-radix-cache` (never combine with D-side HiCache) |
| Speculative decoding on synthetic prompts | `WARN` | `speculative_algorithm` enabled on D without `dataset_path` | Synthetic prompts yield lower `spec_accept_length` (conservative lower bound); real-world traffic achieves higher throughput, or use `dataset_path` / `SGLANG_SIMULATE_ACC_LEN` to align acceptance rate |
| `max_running_requests` too low | `ERROR` / `WARN` | Server `max_running_requests < target_concurrency` | Increase `--max-running-requests` to `1.5×–2×` of max target concurrency |
| KV memory near limit | `WARN` | Estimated peak KV tokens (accounting for `attn_dp_size`) > 95% of `max_total_num_tokens` | Lower max sweep concurrency, raise `--mem-fraction-static`, or review DP/TP settings |
| `page_size` mismatch | `WARN` | Server KV `page_size` differs from `page_size` in the benchmark `.yaml` config (defaults to `256` if omitted) | Safe to ignore for uncached runs; for cached runs, set `page_size` in your `.yaml` config to match the server for exact prefix hit rates |
| `tokenizer_worker_num > 7` | `WARN` | Server `tokenizer_worker_num > 7` | On accelerators with `max_proc_per_quantum=8`, workers inheriting GPU visibility can oversubscribe device 0 runlists; keep `<= 7` unless isolated |
| Missing metrics endpoints | `WARN` | `endpoints.p_metrics` or `endpoints.d_metrics` omitted in the benchmark `.yaml` config | Add both endpoints in your `.yaml` config and start servers with `--enable-metrics --enable-cache-report` |

---

## 2. Runtime Diagnostic Flags (`flags`)

Printed at the end of each step log and recorded in the `flags` column of `summary.csv`.

### 2.1 Hard Failures (Marked `INVALID`)

| Flag | Trigger Condition | Common Cause & Remediation |
| :--- | :--- | :--- |
| `TRANSFER_FAILED` | `transfer_failed` or `bootstrap_failed` counter increased | P→D RDMA/RoCE KV transfer or bootstrap handshake failed. Check `--disaggregation-ib-device`, bootstrap port reachability, `MTU`/PFC/DSCP, and mooncake logs |
| `KV_RETRACTION(N)` | `sglang:num_retracted_requests_total` increased | D-side KV cache pressure triggered request retraction/recompute. Reduce max concurrency or raise `--mem-fraction-static` |
| `CACHE_HIT_MISMATCH` | Measured Prometheus hit rate drifted beyond `cache_hit_tol` (default ±2%) | Check `page_size` alignment, P-side KV memory capacity for warmup prefixes, or external traffic evicting cached blocks (warmup automatically calibrates `chat_template` overhead via server `prompt_tokens`) |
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
| `TIMEOUT_OUTLIER(N)` | `N` failed/timed-out tail requests exceeded the steady-state completion window | Excluded from `window_duration_s` so a single hung request does not collapse step QPS; inspect `raw/*.jsonl` if `N` grows |

---

## 3. Server-Side Parameter Checklist (by Node Role)

### 3.1 Prefill (P) Node

| Parameter / Flag | Recommended Setting | Notes |
| :--- | :--- | :--- |
| Prefix cache flag | Uncached P stage: `--disable-radix-cache`<br/>Cached P stage & **all D stages**: enabled (omit flag) | D-stage testing feeds through P at 99% cache hit so P never bottlenecks D |
| `--enable-metrics --enable-cache-report` | **Required** | Exposes actual cache hit rate, queue depth, and KV usage for `pd-bench` |
| `--page-size` | Match `page_size` in benchmark `.yaml` (defaults to `256`, e.g. `64` / `256`) for cached runs | Mismatch breaks prefix page alignment and lowers actual hit rate (ignored for uncached runs) |
| `--max-running-requests` / `--max-prefill-tokens` | `>= 128` for high-RPS workloads; chunk `16384~32768` | Prevents premature queuing on P during short-input high-RPS sweeps |
| `--tokenizer-worker-num` | `4~8` for long contexts (`<= 7` on devices with `max_proc_per_quantum=8` unless isolated) | Parallelizes CPU tokenization to avoid single-process ingress bottlenecks |

### 3.2 Decode (D) Node

| Parameter / Flag | Recommended Setting | Notes |
| :--- | :--- | :--- |
| Prefix cache flag | **Uncached / short contexts**: `--disable-radix-cache`<br/>**Long-context cached (`>= 32K`, `hit >= 50%`)**: `export SGLANG_EXPERIMENTAL_DSV4_DECODE_RADIX_CACHE=1` + `--disaggregation-decode-enable-radix-cache` | Shares prefix KV pages on D (unlocking higher concurrency on tight-VRAM GPUs) and cuts P→D KV transfer; **never combine with D-side HiCache**, and warm up `>= dp_size` requests across DP ranks |
| `--max-running-requests` & `--cuda-graph-max-bs` | Total `>= 1.5×–2×` max sweep concurrency; `cuda-graph-max-bs >= ceil(max_conc / dp_size)` | Avoids batch capping or falling back to eager mode at high concurrency |
| `--mem-fraction-static` / KV capacity | Keep `ceil(conc / dp_size) × (in + out) <= max_total_num_tokens` | Insufficient KV causes `DECODE_PREALLOC_QUEUE` buildup or `KV_RETRACTION` |
| `--enable-metrics` | **Required** | Exposes running concurrency, queues, KV usage, and speculative decoding `spec_accept_length` (auto-derived from `Δgeneration_tokens_total / Δspec_verify_calls_total`, no extra server flag needed) |
| `--tokenizer-worker-num` / `--detokenizer-worker-num` | `4~8` / `4` for long contexts (`<= 7` if HCU unisolated); **never** set `--enable-tokenizer-batch-encode` with DP Attention | Prevents CPU tokenization/detokenization stalls under high concurrency |
| Speculative decoding (MTP / EAGLE / DSPARK) | Keep default for production/eval; optionally use `dataset_path` or `SGLANG_SIMULATE_ACC_LEN` for pure perf sizing | Synthetic prompts yield lower `spec_accept_length` (conservative lower bound); real-world workloads with higher acceptance rates achieve higher throughput, or set `SGLANG_SIMULATE_ACC_LEN` to simulate target acceptance rates |

### 3.3 Router & Cluster Networking

| Item | What to Verify |
| :--- | :--- |
| **RDMA / RoCE QoS** | Verify matching `MTU`, DSCP/TC, and PFC across P and D; list only healthy NICs in `--disaggregation-ib-device` |
| **Port & process hygiene** | Clean up stale P / D / `sglang_router` processes before restart to avoid `Address already in use` on serving/metrics/bootstrap ports, and confirm cross-node bootstrap reachability |

---

## 4. Known Blind Spots

- **Degraded (but non-failing) RDMA links**: A link falling back to slow speeds or experiencing congestion without errors won't emit `TRANSFER_FAILED`; instead look for elevated `DECODE_TRANSFER_QUEUE` and higher TTFT.
- **Kernel / CUDA-Graph misconfiguration**: Suboptimal kernel configs or undersized `--cuda-graph-max-bs` do not trigger error flags and should be diagnosed via TPOT/throughput baselines or profiling traces.

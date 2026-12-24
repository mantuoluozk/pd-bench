# Preflight 体检与诊断排障指南

`pd-bench` 内置了两层自动检查：**压测前体检（Preflight）** 与 **每档压测后诊断（Flags）**。严重异常会自动拦截启动，或在结果中标记为 `INVALID`（剔除出配比计算，并在曲线图上以 `x` 标出），避免“脏数据”误导容量规划。

---

## 1. 压测前自动体检（Preflight）

每次运行前都会自动检查 Router、P、D 的 `/server_info` 与连通性（也可单独执行 `python3 run.py -c my.yaml --only check`）：

| 检查项 | 级别 | 触发条件 | 排查与修复建议 |
| :--- | :---: | :--- | :--- |
| Router / D 节点不可达 | `ERROR` | 无法访问 Router 或 D `/server_info` | 检查服务是否存活、端口监听、防火墙与容器网络 |
| P 端 RadixCache 配反 | `ERROR` | 测 `cache_hit: 0.0` 时 P 未开启 `--disable-radix-cache`，或测有缓存场景时 P 开启了 `--disable-radix-cache` | 按当前阶段重启 P 端调整 `--disable-radix-cache`；测无缓存场景的 D 阶段需开启 P 缓存以 `99%` 喂料 |
| D 端开启了 RadixCache | `WARN` | 标准 PD 分离下 D 端 `disable_radix_cache=false` | 若非专门测试 D 端增量缓存特性，D 端通常建议加 `--disable-radix-cache` |
| `max_running_requests` 不足 | `ERROR` / `WARN` | 服务端 `max_running_requests < 目标并发` | 调大 `--max-running-requests` 至目标最大并发的 `1.5×–2×` |
| KV 显存接近上限 | `WARN` | 按 `attn_dp_size` 估算的峰值 KV tokens 超过 `max_total_num_tokens` 的 95% | 降低最大压测并发、调大 `--mem-fraction-static` 或检查是否开启了合理的 DP/TP 切分 |
| `page_size` 不一致 | `WARN` | 服务端 KV `page_size` 与 YAML 中 `page_size` 不同 | 修改 YAML 中 `page_size` 与服务端保持一致，保证前缀命中率对齐 |
| `tokenizer_worker_num > 7` | `WARN` | 服务端分词器进程数超过 7 | 在存在 `max_proc_per_quantum=8` 限制的 GPU/HCU 上，未隔离卡可见性时会抢占 0 号卡 runlist 导致数倍降速，建议保持 `<= 7` |
| 未配置 `p_metrics` / `d_metrics` | `WARN` | YAML 未填写 Prometheus 指标端点 | 补全 `endpoints.p_metrics` 与 `endpoints.d_metrics`，并在服务端开启 `--enable-metrics --enable-cache-report` |

---

## 2. 压测日志诊断标签（`flags`）

每档结束后，日志末尾和 `summary.csv` 的 `flags` 列会输出异常标签。标记为 **硬错误（`INVALID`）** 的档位不会参与配比计算。

### 2.1 硬错误（直接判 `INVALID`）

| 标签 | 触发条件 | 常见根因与处理建议 |
| :--- | :--- | :--- |
| `TRANSFER_FAILED` | `transfer_failed` 或 `bootstrap_failed` 计数增长 | P→D 的 RoCE/RDMA 传输失败或 bootstrap 建连失败。检查 `--disaggregation-ib-device` 网卡健康状态、bootstrap 端口互通、`MTU`/PFC/DSCP 配置及 mooncake 日志 |
| `KV_RETRACTION(N)` | `sglang:num_retracted_requests_total` 增长 | D 端 KV Cache 显存不足触发抢占回退。降低并发上限或提高 `--mem-fraction-static` |
| `CACHE_HIT_MISMATCH` | 实测 Prometheus 缓存命中率偏离目标超过 `cache_hit_tol`（默认 ±2%） | 检查 `page_size` 对齐、P 端显存是否足够容纳预热前缀、是否有多余外部流量打入导致缓存被淘汰 |
| `UNEXPECTED_CACHE_HIT` | 0% 缓存场景实测命中率 > 0.5% | P 端未加 `--disable-radix-cache` 或残留了共享前缀 |
| `CACHE_COUNTER_MISSING` | 有缓存场景但读不到 `sglang:cached_tokens_total` | 确认 P 端已开启 `--enable-metrics --enable-cache-report`（工具会自动发 2 次预热以触发该指标暴露） |
| `CLIENT_BOTTLENECK` | P 端实际发包速率 `actual_send_rps < 0.95 × target_rps` | 压测机 CPU/网络达到瓶颈或并发信号量 `max_concurrency` 过小；可适当调大 `sweep.p.max_concurrency` 或换负载更低的压测机 |
| `MAX_RUNNING_CAPPED` | D / 单机模式下服务端 `max_running_requests < target_concurrency` | 调大服务端 `--max-running-requests` |
| `CONC_NOT_SATURATED` | 客户端平均在途并发低于目标并发阈值（默认 `min_conc_ratio`） | 请求耗时极短或受上游排队/网卡阻塞导致并发打不满，检查 `waves`、Router 或 P 端供水能力 |
| `ERROR_RATE_HIGH` | 请求失败率超过 `max_error_rate`（默认 2%） | 查看 `raw/*.jsonl` 中的 HTTP 状态码与报错信息（常见为超时、OOM、Router 503） |
| `NO_SUCCESS` / `MISSING_TTFT_SAMPLES` / `MISSING_TPOT_SAMPLES` | 稳态窗口内无成功请求，或缺少 TTFT/TPOT 有效样本 | 检查服务是否异常、流式输出是否正常、以及 `trim_warmup_s` 是否长于整个窗口 |
| `COUNTER_RESET` | Prometheus 累计计数器在单档压测期间回退归零 | 压测中途服务端发生重启或崩溃拉起，需排查服务端日志后重测 |

### 2.2 提示告警（不判 `INVALID`，但需关注）

| 标签 | 触发条件 | 含义与排查方向 |
| :--- | :--- | :--- |
| `DECODE_TRANSFER_QUEUE(N)` | D 端等待接收 KV 传输的请求队列峰值 ≥ 4 | 100K 等长上下文高并发下 1P 供 1D 出现一定积压属正常物理瓶颈；若低并发即严重积压或伴随 TTFT 飙升，需排查 P→D RDMA 带宽、QoS/PFC 或网卡降速 |
| `DECODE_PREALLOC_QUEUE(N)` | D 端 KV 预分配排队峰值 ≥ 4 | D 端 KV 显存趋紧或批量建连集中涌入，结合 `TOKEN_USAGE_CRITICAL` 与 `KV_RETRACTION` 综合观察 |
| `TOKEN_USAGE_CRITICAL(x)` | `sglang:token_usage` 峰值 ≥ 0.95 | KV 显存已逼近上限，继续提高并发极易触发 `KV_RETRACTION` |
| `OUTPUT_LEN_MISMATCH(a/b)` | 超过 5% 的成功请求实际输出 token 数不等于目标 `output_len` | 服务端未正确处理 `ignore_eos`、触发了 `max_model_len` 截断或模型提前结束输出 |

---

## 3. 服务端部署高频核对清单

压测前建议快速确认以下 6 项：

1. **缓存开关**：P 端按场景切换（有缓存开启、无缓存 P 阶段加 `--disable-radix-cache`、D 阶段始终开启以 99% 喂料）；D 端在**无缓存或短上下文场景**保持 `--disable-radix-cache`，在**长上下文高缓存场景（如 40K/100K/128K @ 90%）**建议开启 `--disaggregation-decode-enable-radix-cache`（配套 `SGLANG_EXPERIMENTAL_DSV4_DECODE_RADIX_CACHE=1`，严禁与 D 端 HiCache 同开，且多 DP Rank 需充分预热），可大幅节省 D 端前缀显存并减少 P→D 跨机 KV 传输。
2. **并发与显存**：`--max-running-requests` 至少设为目标最大并发的 `1.5×–2×`；长上下文关注 `sglang:token_usage` 与 `retraction`。
3. **指标开关**：P/D 均开启 `--enable-metrics`，P 端开启 `--enable-cache-report`。开启后工具会自动采集前缀缓存命中率、队列/KV 指标，以及投机解码（MTP/EAGLE/DSPARK）的平均接受长度 `spec_accept_length`（通过 `Δsglang:generation_tokens_total / Δsglang:spec_verify_calls_total` 或 `sglang:spec_accept_length` 自动计算，无需额外服务端参数）。
4. **投机解码压测口径**：当 D 端开启投机解码且使用随机合成 prompt 压测时，实际接受长度通常低于真实文本场景，测得吞吐偏保守；切换真实业务数据集（`dataset_path`）时接受率变高、吞吐会相应提升，也可在纯性能压测时通过设置固定模拟接受长度（`SGLANG_SIMULATE_ACC_LEN`）模拟真实场景接受率。
5. **分词器进程数**：海光 HCU 等受 `max_proc_per_quantum=8` 限制的设备，未隔离卡可见性时建议 `--tokenizer-worker-num <= 7`。
6. **RDMA / RoCE 网络**：核对 P/D 两端 `MTU`、DSCP/TC、PFC 一致性，`--disaggregation-ib-device` 仅列健康网卡。
7. **端口清理**：重启 `sglang_router` 前清理残留进程，避免指标端口（如 `29000`）报 `Address already in use`，并确保 P/D `bootstrap` 端口跨机互通。

---

## 4. 两个需要注意的诊断盲区

- **RDMA 降速但未断连**：若链路未报错只是降速（例如误走 TCP 或网卡限速），不会触发 `TRANSFER_FAILED`，但会表现为 `DECODE_TRANSFER_QUEUE` 偏大与 TTFT 异常拉长。
- **算子 / 图捕获等性能配置问题**：如 `cuda-graph-max-bs` 过小、算子未命中调优配置等不会触发错误标签，需通过 TPOT/吞吐基线对比或采集 trace 定位。

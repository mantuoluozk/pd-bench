# Preflight 体检与诊断排障指南

`pd-bench` 内置了两层自动检查：**压测前体检（Preflight）** 与 **每档压测后诊断（Flags）**。严重异常会自动拦截启动，或在结果中标记为 `INVALID`（剔除出配比计算，并在曲线图上以 `x` 标出），避免“脏数据”误导容量规划。

---

## 1. 压测前自动体检（Preflight）

每次运行前都会自动检查 Router、P、D 的 `/server_info` 与连通性（也可单独执行 `python3 run.py -c my.yaml --only check`）：

| 检查项 | 级别 | 触发条件 | 排查与修复建议 |
| :--- | :---: | :--- | :--- |
| Router / D 节点不可达 | `ERROR` | 无法访问 Router 或 D `/server_info` | 检查服务是否存活、端口监听、防火墙与容器网络 |
| P 端 RadixCache 配反 | `ERROR` | 测 `cache_hit: 0.0` 时 P 未开启 `--disable-radix-cache`，或测有缓存场景时 P 开启了 `--disable-radix-cache` | 按当前阶段重启 P 端调整 `--disable-radix-cache`；测无缓存场景的 D 阶段需开启 P 缓存以 `99%` 喂料 |
| D 端 RadixCache（按场景提示） | `WARN` | 无缓存/短文本场景开启了 D 端缓存，或长上下文高缓存（`>= 32K` 且 `hit >= 50%`）场景关闭了 D 端缓存 | 无缓存/短文本建议保持 `--disable-radix-cache`；长上下文高缓存场景可开启 `--disaggregation-decode-enable-radix-cache` 共享前缀显存（严禁与 D 端 HiCache 同开） |
| 投机解码 + 合成语料提示 | `WARN` | D 端开启了 `speculative_algorithm` 且未配置 `dataset_path` | 合成语料下实测 `spec_accept_length` 偏低（偏保守下界）；真实场景接受率更高时吞吐会相应提升，也可配 `dataset_path` 或 `SGLANG_SIMULATE_ACC_LEN` 对齐 |
| `max_running_requests` 不足 | `ERROR` / `WARN` | 服务端 `max_running_requests < 目标并发` | 调大 `--max-running-requests` 至目标最大并发的 `1.5×–2×` |
| KV 显存接近上限 | `WARN` | 按 `attn_dp_size` 估算的峰值 KV tokens 超过 `max_total_num_tokens` 的 95% | 降低最大压测并发、调大 `--mem-fraction-static` 或检查是否开启了合理的 DP/TP 切分 |
| `page_size` 不一致 | `WARN` | 服务端 KV `page_size` 与压测配置文件（`.yaml`，不写时默认 `256`）中的 `page_size` 不同 | 无缓存场景可忽略；有缓存场景建议在 `.yaml` 顶层补上 `page_size` 与服务端保持一致，保证前缀命中率对齐 |
| `tokenizer_worker_num > 7` | `WARN` | 服务端分词器进程数超过 7 | 在存在 `max_proc_per_quantum=8` 限制的 GPU/HCU 上，未隔离卡可见性时会抢占 0 号卡 runlist 导致数倍降速，建议保持 `<= 7` |
| 未配置 `p_metrics` / `d_metrics` | `WARN` | 压测配置文件（`.yaml`）的 `endpoints` 中未填写 Prometheus 指标端点 | 在 `.yaml` 中补全 `endpoints.p_metrics` 与 `endpoints.d_metrics`，并在服务端开启 `--enable-metrics --enable-cache-report` |

---

## 2. 压测日志诊断标签（`flags`）

每档结束后，日志末尾和 `summary.csv` 的 `flags` 列会输出异常标签。标记为 **硬错误（`INVALID`）** 的档位不会参与配比计算。

### 2.1 硬错误（直接判 `INVALID`）

| 标签 | 触发条件 | 常见根因与处理建议 |
| :--- | :--- | :--- |
| `TRANSFER_FAILED` | `transfer_failed` 或 `bootstrap_failed` 计数增长 | P→D 的 RoCE/RDMA 传输失败或 bootstrap 建连失败。检查 `--disaggregation-ib-device` 网卡健康状态、bootstrap 端口互通、`MTU`/PFC/DSCP 配置及 mooncake 日志 |
| `KV_RETRACTION(N)` | `sglang:num_retracted_requests_total` 增长 | D 端 KV Cache 显存不足触发抢占回退。降低并发上限或提高 `--mem-fraction-static` |
| `CACHE_HIT_MISMATCH` | 实测 Prometheus 缓存命中率偏离目标超过 `cache_hit_tol`（默认 ±2%） | 检查 `page_size` 对齐、P 端显存是否足够容纳预热前缀、是否有多余外部流量打入导致缓存被淘汰（工具已在预热阶段按服务端实测 `prompt_tokens` 自动校准 chat template 额外开销） |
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
| `TIMEOUT_OUTLIER(N)` | 有 `N` 条超时/异常长尾失败请求超出正常稳态窗口 | 已自动剔除出窗口时长计算，避免单条卡死请求拉垮整档 QPS；若数量持续偏高需检查 `raw/*.jsonl` |

---

## 3. 服务端部署参数速查（按节点角色分组）

### 3.1 P 端（Prefill 节点）

| 参数 / 开关 | 推荐配置 | 说明与注意事项 |
| :--- | :--- | :--- |
| 前缀缓存开关 | 无缓存 P 单测：`--disable-radix-cache`<br/>有缓存 P 单测 & **所有 D 单测**：不加（开启） | D 单测默认由 P 端以 99% 缓存命中喂料，避免 P 成为瓶颈 |
| `--enable-metrics --enable-cache-report` | **必开** | 供 `pd-bench` 校验真实前缀命中率、队列深度与 KV 使用率 |
| `--page-size` | 有缓存场景建议与压测 `.yaml` 的 `page_size` 一致（默认 `256`，如 `64` / `256`） | 不一致会导致共享前缀页未对齐、实际命中率偏低（无缓存场景可忽略） |
| `--max-running-requests` / `--max-prefill-tokens` | 高 RPS 场景建议 `>= 128`；chunk 按显存设 `16384~32768` | 避免高 RPS 短文本压测在 P 端提前排队 |
| `--tokenizer-worker-num` | 长文本建议 `4~8`（海光 HCU 等受 `max_proc_per_quantum=8` 限制设备建议 `<= 7`） | 释放多核 CPU 并行分词，避免单进程事件循环成为长上下文入口瓶颈 |

### 3.2 D 端（Decode 节点）

| 参数 / 开关 | 推荐配置 | 说明与注意事项 |
| :--- | :--- | :--- |
| 前缀缓存开关 | **无缓存 / 短文本**：`--disable-radix-cache`<br/>**长上下文高缓存（`>= 32K` 且 `hit >= 50%`）**：`export SGLANG_EXPERIMENTAL_DSV4_DECODE_RADIX_CACHE=1` + `--disaggregation-decode-enable-radix-cache` | 长上下文高缓存场景开启后可在 D 端共享前缀显存（如 96G 卡打破 16 槽硬顶）并减少 P→D 跨机 KV 传输；**严禁与 D 端 HiCache 同时开启**，多 DP Rank 需充分预热（`>= dp_size`） |
| `--max-running-requests` & `--cuda-graph-max-bs` | 总并发 `>=` 目标扫描上限的 `1.5×–2×`；`cuda-graph-max-bs >= ceil(目标最大并发 / dp_size)` | 避免请求被截流在 batch 外或高并发退化为 eager 模式导致 TPOT 突增 |
| `--mem-fraction-static` / KV 容量 | 确保 `ceil(conc / dp_size) × (in + out) <= max_total_num_tokens` | 显存不足会触发 `DECODE_PREALLOC_QUEUE` 排队或 `KV_RETRACTION` 抢占 |
| `--enable-metrics` | **必开** | 自动暴露运行并发、队列/KV 指标，以及投机解码 `spec_accept_length`（通过 `Δgeneration_tokens_total / Δspec_verify_calls_total` 自动计算，无需额外服务端参数） |
| `--tokenizer-worker-num` / `--detokenizer-worker-num` | 长文本高并发建议 `4~8` / `4`（HCU 未隔离设备时 `<= 7`）；DP Attention 下**严禁** `--enable-tokenizer-batch-encode` | 防止 CPU 分词/解词拖慢高并发流式回包 |
| 投机解码压测口径（MTP / EAGLE / DSPARK） | 生产/精度测试保持默认；纯性能压测可按需使用 `dataset_path` 或 `SGLANG_SIMULATE_ACC_LEN` | 随机合成 prompt 下实测 `spec_accept_length` 偏低（吞吐偏保守）；切换真实场景接受率更高时吞吐会相应提升，也可设固定 `SGLANG_SIMULATE_ACC_LEN` 模拟真实场景接受率 |

### 3.3 Router 与跨机网络通用核对

| 检查项 | 核对要点 |
| :--- | :--- |
| **RDMA / RoCE 网络** | 核对 P/D 两端 `MTU`、DSCP/TC、PFC 一致性，`--disaggregation-ib-device` 仅列健康网卡 |
| **端口与进程清理** | 重启 `sglang_router` 或 P/D 前清理残留进程，避免服务/指标/bootstrap 端口报 `Address already in use`，并确认跨机 `bootstrap` 端口互通 |

---

## 4. 两个需要注意的诊断盲区

- **RDMA 降速但未断连**：若链路未报错只是降速（例如误走 TCP 或网卡限速），不会触发 `TRANSFER_FAILED`，但会表现为 `DECODE_TRANSFER_QUEUE` 偏大与 TTFT 异常拉长。
- **算子 / 图捕获等性能配置问题**：如 `cuda-graph-max-bs` 过小、算子未命中调优配置等不会触发错误标签，需通过 TPOT/吞吐基线对比或采集 trace 定位。

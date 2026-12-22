<div align="center">

# pd-bench

**面向 SGLang 与 vLLM 的单机 Prefill/Decode（PD）分离压测与配比估算工具。**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Engines](https://img.shields.io/badge/Engines-SGLang%20%7C%20vLLM-orange)
![CI](https://github.com/mantuoluozk/pd-bench/actions/workflows/ci.yml/badge.svg)

[English](README.md) | **简体中文**

一份精简 YAML，一条命令完成单机 P/D 摸底、有效性校验、推荐联测 `xPyD` 配比估算、吞吐预估与 SVG 曲线输出。

</div>

---

## 核心特性

- **标准 `/v1/chat/completions` 请求链路**：基于本地 `tokenizer_path` 生成连贯英文文本，完整覆盖 chat template 与精确长度校准，贴近真实在线流量。
- **P 两阶段自动定基线 + D 稳态并发压测**：P 单测（阶段 1 和阶段 2）统一将输出设为 `1` token（`output_len: 1`），排除 Decode 干扰。
  1. **P 阶段 1（并发探路）**：按并发 `4 → 8 → 16 → 32` 探测峰值 QPS（`Q_max`）；若吞吐仍在增长（`> 5%`）且未严重排队（`< 2×` TTFT SLA），自动倍增直到饱和或触及 `max_running_requests`。
  2. **P 阶段 2（RPS 精测）**：围绕 `0.60× ~ 1.15× Q_max` 发起开环 RPS 压测（默认匀速 `uniform`，可选泊松 `poisson`）；自动扩点直到出现连续 `2` 个有效 `FAIL` 确认上界，PASS/FAIL 间隔过大时自动二分补测。
  3. **D（稳态并发）**：闭环多波次压测（默认 `max(4 × conc, 36)` 条请求），默认由 P 端以 `99%` 前缀缓存命中率喂料（`d_feed_cache_hit: 0.99`）避免 P 成为瓶颈，全部 PASS 时自动向高并发扩点至 `max_running_requests`，剔除前 20% 预热请求并对齐 Prometheus 窗口。
- **严谨的 PD 前缀缓存校验**：校验 P 端 `disable_radix_cache` 状态与 Prometheus `Δcached_tokens / Δprompt_tokens` 实际命中率；D 端在所有场景下按 PD 常规部署保持 `--disable-radix-cache`。无缓存场景（`cache_hit: 0.0`）单测 D 时，默认由 P 端以 `99%` 命中喂料，避免 P 成为 D 的瓶颈。
- **实时终端监控**：压测期间每 2 秒打印 `inflight`、`err`、`qps`、`ttft`/`tpot`、服务端 `run`/`q`/`kv%`/`retr`。
- **灵活 SLA、Goodput 与离线重算**：在 `sla` 中直接按 `ttft_<指标>` / `tpot_<指标>` 填写所需阈值（单位 `ms`，支持 `mean` / `p50` / `p90` / `p95` / `p99`），例如 `sla: { ttft_p90: 4000, tpot_p90: 20 }`，也支持嵌套写法 `ttft_ms: { p90: 4000 }`。自动统计逐请求达标率 **Goodput（`goodput_pct` / `goodput_qps`）**，保存 `raw/*.jsonl` 与 `*.meta.json`，调整 SLA 时可直接离线重算。
- **兼容 SGLang 与 vLLM**：基于标准 `/v1/chat/completions` 接口，自动识别 `sglang:*` 与 `vllm:*` Prometheus 指标（含 vLLM 队列、KV 使用率、抢占重算与前缀缓存命中率）。
- **零依赖可视化与 CSV 导出**：默认输出 `.svg` 曲线图（安装 `matplotlib` 后同步输出 `.png`），同时导出分阶段 `p.csv`/`d.csv` 以及合并后的 `summary.csv`，方便直接用 Excel 查看和汇总。

```text
  config.yaml ──► 环境与参数体检 ──► P（并发探路 → RPS 精测） ──► D（稳态并发） ──► xPyD 配比 + 报告 + SVG
```

---

## 快速开始

### 1. 拉取代码（SGLang 容器内零安装）

```bash
git clone https://github.com/mantuoluozk/pd-bench.git
cd pd-bench
```

SGLang 容器内通常已预装 `aiohttp`、`PyYAML` 和 `transformers`，无需任何安装即可直接运行。如果在未预装依赖的裸机客户端上运行，一条命令安装全部依赖：

```bash
pip install -e ".[all]"
```

### 2. 配置（`my_model.yaml`）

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

多场景模板见 [`configs/suite_example.yaml`](configs/suite_example.yaml)，涵盖无缓存、固定前缀命中、单机非 PD（`mode: single`）、Prefill Only（`mode: p_only`）以及 JSONL 数据集回放。

### 3. 运行

```bash
cd pd-bench
python3 run.py -c configs/quickstart.yaml
```

多场景配置通过 `-s` 指定场景名：

```bash
python3 run.py -c configs/suite_example.yaml -s long_100k_1k_cache90
```

结果输出在 `results/<scenario>/`：

```text
results/long_100k_1k_cache90/
├── p-<ts>/      { p.csv, raw/*.jsonl, raw/*.meta.json, charts/p_ttft_vs_rps.svg }
├── d-<ts>/      { d.csv, raw/*.jsonl, raw/*.meta.json, charts/d_tpot_vs_conc.svg }
└── report-<ts>/ { report.md, summary.csv, charts/*.svg }
```

---

## 输出示例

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

## 实测示例（100K / 1K，90% 前缀缓存）

基于单机 8 卡 SGLang `0.5.18` PD 分离单测推算（非 24 卡多机联测结果）（`ttft_mean <= 4000ms`、`tpot_mean <= 20ms`、P 实测命中 `0.900`、D 喂料命中 `0.990`、错误率 `0.0%`）：

| 指标 | 1P 最高有效 PASS | 1D 最高有效 PASS | 推荐联测配比 | 单卡 Output tok/s（保守 / 上限） | 单卡 Total tok/s（保守） |
| :--- | ---: | ---: | :--- | ---: | ---: |
| **结果** | **3.632 QPS**（`371,974 tok/s`，`ttft_mean=2581ms`） | **1.778 QPS**（`1,821 tok/s`，`tpot_mean=17.64ms`） | **`1P2D`（24 卡，D 余量 +2%）** | **`136.5 / 151.7`** | **`13,791`** |

<p align="center">
  <img src="docs/examples/p_ttft_vs_rps.svg" width="49%" alt="P 端 TTFT 随目标 RPS 变化曲线" />
  <img src="docs/examples/d_tpot_vs_conc.svg" width="49%" alt="D 端 TPOT 随并发变化曲线" />
</p>

## 可选参数

| 命令 | 用途 |
| :--- | :--- |
| `python3 run.py -c configs/suite_example.yaml --list` | 列出配置文件中的全部场景 |
| `python3 run.py -c configs/suite_example.yaml --all` | 智能批跑：按当前 P 缓存状态自动分 2 批跑完所有场景（仅重启 1 次 P）并汇总总表 |
| `python3 run.py -c my.yaml --only check` | 仅执行连通性与服务端参数检查 |
| `python3 run.py -c my.yaml --only p` / `d` / `single` | 单独运行某一阶段 |
| `python3 run.py -c my.yaml --only calc --raw` | 变更 SLA 后基于 `raw/*.jsonl` 与 `*.meta.json` 离线重算 |
| `python3 run.py -c my.yaml --only calc --p p.csv --d d.csv` | 基于已有 CSV 离线计算配比并出图 |

> **无缓存场景（`cache_hit: 0.0`）**：P 阶段需开启 `--disable-radix-cache`；D 阶段需重启 P 端并移除 `--disable-radix-cache` 以提供 `99%` 命中喂料。工具会在 P 阶段结束后自动检测并提示后续命令。

---

## 服务端配置与排查要点

压测前建议逐条核对 P、D 和 Router 节点的以下配置（均为实测中高频踩坑点）：

1. **D 端保持 `--disable-radix-cache`**：PD 分离架构中前缀匹配与 KV 复用全部在 P 端完成；D 端只负责接收 KV 和执行 decode，无论业务是否命中前缀缓存，D 端通常都应开启 `--disable-radix-cache`。
2. **P 端按测试阶段切换缓存开关**：测有缓存场景时 P 端开启前缀缓存；测无缓存场景 P 阶段时 P 端必须加 `--disable-radix-cache`；但单测 D 阶段时仍需重启 P 端去掉该开关，以 `99%` 命中率喂满 D。
3. **调大 `--max-running-requests`**：至少大于等于压测目标最大并发（建议留出 `1.5×–2×` 余量）。设置过小会让请求堵在调度队列外，造成实际在途并发上不去、TPOT 偏低或吞吐失真。
4. **开启 `--enable-metrics` 与 `--enable-cache-report`**：否则无法采集队列、显存、回退计数及真实缓存命中率。`sglang:cached_tokens_total` 仅在至少出现一次完整 KV page 命中后才暴露（工具会自动发 2 次预热触发）。
5. **注意 `--tokenizer-worker-num` 与加速卡进程上限**：在存在 `max_proc_per_quantum=8` 限制的 GPU/HCU 上，继承了卡可见性的分词器子进程会在 0 号卡打开上下文，易引发 runlist 超订和数倍降速；若未隔离卡可见性，建议保持 `--tokenizer-worker-num <= 7`。
6. **检查 P/D 间 RoCE / RDMA 网络与 QoS**：确认两端网卡 `MTU`、DSCP/TC 与 PFC 队列配置一致，`--disaggregation-ib-device` 仅包含健康可用网卡；QoS 或丢包异常通常表现为 `transfer` 队列堆积或 TTFT 抖动。
7. **确认 Router、bootstrap 与指标端口无残留占用**：重启 `sglang_router` 前清理残留进程，避免指标端口（如 `29000`）报 `Address already in use`；并确认 P/D 的 `bootstrap` 端口跨机互通。
8. **关注长上下文 KV 显存墙与 `retraction`**：长序列（如 `100K`）高并发下重点关注 `sglang:token_usage` 与 `sglang:num_retracted_requests_total`；一旦出现抢占回退，TPOT 和吞吐会明显恶化。

## 有效性校验

未通过硬性校验的测试点会标记为 `INVALID`，不参与配比计算，并在曲线图中以 `x` 标出：

| 标记 | 含义 |
| :--- | :--- |
| `CACHE_HIT_MISMATCH` / `CACHE_COUNTER_MISSING` / `UNEXPECTED_CACHE_HIT` | Prometheus 缓存命中率偏离或指标缺失（未验证） |
| `MISSING_TTFT_SAMPLES` / `MISSING_TPOT_SAMPLES` | 配置了 SLA 但有效样本为空 |
| `CLIENT_BOTTLENECK` | 信号量排队后的实际 HTTP 发出速率低于目标 RPS 的 95% |
| `MAX_RUNNING_CAPPED` | 服务端 `max_running_requests < 目标并发` |
| `CONC_NOT_SATURATED` | 客户端平均在途并发低于目标阈值 |
| `KV_RETRACTION` | `sglang:num_retracted_requests_total` 增长 |
| `TRANSFER_FAILED` | Bootstrap 或 KV 传输失败计数增长 |
| `ERROR_RATE_HIGH` | 请求错误率超过 2% |
| `TOKEN_USAGE_CRITICAL` / `DECODE_TRANSFER_QUEUE` | 阶段摘要中的告警提示 |

<details>
<summary><b>高级可选配置项</b></summary>

```yaml
gpus_per_node: { p: 8, d: 8 }     # 单机卡数
page_size: 256                    # KV cache 页对齐大小
cache_hit_tol: 0.02               # 允许命中率偏差（±2%）
discount: 0.90                    # 多机 PD 估算保守系数
sweep:
  p:
    arrival: uniform              # uniform（默认，匀速到达，适合基准演示）| poisson（泊松到达，模拟线上波动）
    probe_concurrency: [4, 8, 16, 32]
    rps: [2.75, 3.0, 3.25, 3.5]   # 显式指定则跳过阶段 1 并发探路
  d:
    concurrency: [16, 32, 48, 64, 96]
    waves: 4                      # 请求数 = max(waves * conc, 36)
```

</details>

---

## 开源协议

[MIT](LICENSE)

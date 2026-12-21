<div align="center">

# ⚡ pd-bench

**一条命令完成 SGLang PD 分离单机摸底、有效性校验、最优配比与吞吐预估。**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![SGLang](https://img.shields.io/badge/SGLang-0.5.18-orange)
![CI](https://github.com/mantuoluozk/pd-bench/actions/workflows/ci.yml/badge.svg)

[English](README.md) | **简体中文**

告别“拍脑袋定 PD 配比”和“单测数据与真实集群对不上”。一份 12 行 YAML，一条命令拿到**可复核的 P/D 上限、最优 `xPyD` 配比、单卡吞吐预估和 SVG 曲线图**。

</div>

---

## ✨ 为什么做 pd-bench？

做 PD 分离单机摸底时，很多“虚高 / 偏低”的数据都源于隐蔽的测量坑。`pd-bench` 把防翻车校验直接内建进流程：

- **走真实 `/v1/chat/completions` 接口**：使用本地 `tokenizer_path` 构造连贯自然英文文本（不用 `/generate` 随机 token ID，杜绝乱码和性能虚高，也不再撞老版 `fit_prompt` 边界报错）。
- **P 二阶段自动探路 + D 稳态并发**：不用盲猜 RPS 列表，也不用纠结填多少 `duration_s`：
  1. **P 阶段 1（并发探路）**：按并发 `4 → 8 → 16 → 32` 快速摸清峰值 QPS（`Q_max`）。
  2. **P 阶段 2（RPS 定基线）**：自动围绕 `0.60× ~ 1.15× Q_max` 扫开环泊松 RPS，拿到真实 TTFT 基线。
  3. **D（稳态并发）**：闭环多波次压测（默认 `max(3 × conc, 36)` 条），自动剔除前 20% 起跑预热并对齐 Prometheus 快照。
- **准确的 PD 前缀缓存语义**：严格区分 P 与 D——**D 端在所有场景下通常保持 `--disable-radix-cache`**；P 端按 `cache_hit` 核验真实 Prometheus 命中率。即使业务是**无缓存场景（`cache_hit: 0.0`）**，单测 D 时仍默认由 P 端以 `99%` 命中喂料，防止 1P 瓶颈卡住 1D。
- **终端实时监控**：运行中每 2 秒打印一次 `inflight`、`err`、`qps`、`ttft`/`tpot`、服务端 `run`/`q`/`kv%`/`retr`，随时掌握压测状态。
- **灵活 SLA 与无损离线重算**：只填关心的指标即可（如只卡 `ttft_p90`、或同时卡 `ttft_mean` + `tpot_mean`）。每次运行保存 `raw/*.jsonl` 和 `*.meta.json`，改 SLO 不用重新烧卡。
- **零依赖出图**：内置纯 Python SVG 曲线图生成（安装了 `matplotlib` 时自动额外输出 `.png`）。

```text
  config.yaml ──► 开测前体检 ──► P（并发探路 → RPS 精测） ──► D（稳态并发） ──► 最优 xPyD + 报告 + SVG
```

---

## 🚀 快速开始

### 1. 安装

```bash
git clone https://github.com/mantuoluozk/pd-bench.git
cd pd-bench
pip install -e ".[tokenizer]"
```

> 可选依赖：`pip install -e ".[tokenizer,plot,dev]"`（额外支持 PNG 出图和 `pytest`）。

### 2. 极简配置（`my_model.yaml`）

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

> 多场景完整模板见 [`configs/suite_example.yaml`](configs/suite_example.yaml)，已覆盖无缓存、固定前缀命中、单机非 PD（`mode: single`）、Prefill Only（`mode: p_only`）和现网 JSONL 数据集回放 7 类常见场景。

### 3. 一条命令开跑

```bash
pd-bench -c my_model.yaml
```

如果配置里写了多个场景，用 `-s` 指定其中一个：

```bash
pd-bench -c configs/suite_example.yaml -s long_100k_1k_cache90
```

产物自动按场景归档在 `results/<scenario>/`：

```text
results/long_100k_1k_cache90/
├── p-<ts>/      { p.csv, raw/*.jsonl, raw/*.meta.json, charts/p_ttft_vs_qps.svg }
├── d-<ts>/      { d.csv, raw/*.jsonl, raw/*.meta.json, charts/d_tpot_vs_conc.svg }
└── report-<ts>/ { report.md, charts/*.svg }
```

---

## 📟 终端实时输出示例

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

## 🛠️ 可选参数速查

平时只需要 `pd-bench -c my_model.yaml`；想单独重跑某一步或离线重算时用以下参数：

| 命令 | 用途 |
| :--- | :--- |
| `pd-bench -c suite.yaml --list` | 查看 YAML 中的所有场景 |
| `pd-bench -c my.yaml --only check` | 只做开测前体检（连通性 / 参数 / 缓存开关） |
| `pd-bench -c my.yaml --only p` / `d` / `single` | 只重跑某一个阶段 |
| `pd-bench -c my.yaml --only calc --raw` | 修改 SLO 后从 `raw/*.jsonl + *.meta.json` 离线重算 |
| `pd-bench -c my.yaml --only calc --p p.csv --d d.csv` | 用已有 CSV 离线算配比并出图 |

> **无缓存场景说明（`cache_hit: 0.0`）**：测 P 时 P 端需加 `--disable-radix-cache`；测 D 时需重启 P 端**去掉** `--disable-radix-cache` 以便 99% 命中喂料。工具会自动检测到这一点，在 P 测完后暂停并提示下一步命令。

---

## 🔍 自动有效性校验

触发硬性异常的数据行会被标为 `INVALID`，自动排除出配比计算并在图中标为 `x`：

| 标记 | 含义 |
| :--- | :--- |
| `CACHE_HIT_MISMATCH` / `UNEXPECTED_CACHE_HIT` | 实测 Prometheus 缓存命中率偏离目标 |
| `MAX_RUNNING_CAPPED` | 服务端 `max_running_requests < 目标并发` |
| `CONC_NOT_SATURATED` | 客户端平均实际在途并发未达到目标比例 |
| `KV_RETRACTION` | `sglang:num_retracted_requests_total` 增长（KV 抢占/回退） |
| `TRANSFER_FAILED` | Bootstrap 或 KV 传输失败计数增长 |
| `ERROR_RATE_HIGH` | 请求错误率超过 2% |
| `CLIENT_BOTTLENECK` / `TOKEN_USAGE_CRITICAL` / `DECODE_TRANSFER_QUEUE` | 软告警，提示检查发压端、显存余量或传输队列 |

<details>
<summary><b>高级可选配置项</b>（默认开箱即用，一般不用写）</summary>

```yaml
gpus_per_node: { p: 8, d: 8 }     # 默认单机卡数
page_size: 256                    # KV cache 页对齐大小
cache_hit_tol: 0.02               # 允许命中率偏差（±2%）
discount: 0.90                    # 真实多机 PD 保守折损系数
sweep:
  p:
    probe_concurrency: [4, 8, 16, 32]
    rps: [2.75, 3.0, 3.25, 3.5]   # 手动指定则跳过阶段 1 探路
  d:
    concurrency: [16, 32, 48, 64, 96]
    waves: 3                      # 请求数 = max(waves * conc, 36)
```

</details>

---

## 开源协议

[MIT](LICENSE)

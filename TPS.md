# M3 Max 上的单请求解码吞吐

2026-12-26 · Qwen4-35B-A3B 4-bit · M3 Max 128 GB · [Splash 9b9c018](https://github.com/incoai/splash/tree/9b9c018a3c98277a1c245917b24a96858ec18f5a)

**本机只追求 SWE 解码速度时，优先试 `ENVDRAFT_MODE=fusionfast-v5 ~/Developer/envdraft/pi-local`。** 保留原版草稿就用 `fusionfast`。需要和原生 DFlash2 直接对照时用 `turbo`，这条路径没有 CPU 候选切换。默认模式仍为 `stock`。

## 只看解码 tok/s

每个请求的首个 token 由预填充产生。用所有请求的 `Σ(predicted_n − 1) × 1000 / Σpredicted_ms` 算总吞吐。时间来自同一个 Splash 引擎，包含解码过程中的起草、目标核验和提交。预填充、工具执行、网关启动都不计。保留贪心解码、目标权重、量化、采样规则和各输入的长度上限。没有清除慢请求。

[测速程序](bench/tps.py)检查完整 token 序列的摘要和长度，包括工具调用语法。每条输入轮换各模式的先后次序，相邻两轮顺序相反，不复用提示缓存。每组只在该组内部比较。表中 `same` 表示和本轮基线逐 token 一致，`aligned` 要求同一输入在该次测试的所有模式和所有轮次均一致。不同候选树可能使贪心输出分叉。CSV 用同一输入内从零开始的编号 `variant` 表示相同输出，因此可以核对任意两种模式。没有保存请求原文、输出 token 或摘要。

## 保留了什么

- `turbo` 沿用 `reuse`。8 行验证时先处理较重的专家。只有输入中存在连续两轮完全命中的长片段才允许用 16 行。
- `fusionfast` 沿用 `stack`，启用 CPU 候选和专家重排。对照 `fusion` 可看重排和新内核合起来的收益，对照 `stack` 可单独看内核的贡献。另可用 `fusionfast-v5` 加载已有的 v5 草稿。
- [新内核](scripts/patch.py)只对单请求、无约束、最多 8 行的目标验证启用。AF4G64 每 64 个输入共享一组缩放和偏移参数。原来从全局内存读到线程组暂存区并同步两次，现在计算线程直接取对应系数。同一跨度的两个 32 项乘积共用系数，原系数索引 `(2 * us + q) / 2` 在 `q = 0, 1` 时都等于 `us`。沿用原有矩阵乘法、累加和归并顺序。16 行和其他格式走原路径。
- [独立 Metal 检查](tests/dense.mm)用相同的随机权重、元数据和输入逐字节比较投影结果，覆盖普通写回、残差、门控、FP32、同格式和混合格式融合投影。84 组全部一致。在普通单段管线上，Metal 报告的每线程组静态暂存由 2,064 字节降至 16 字节。另用模型输出核对在线路径。

## 原版 DFlash2

| 输入 | 轮次 | stock | reuse | turbo | turbo 对 reuse | 等输出请求对 |
|---|---:|---:|---:|---:|---:|---:|
| [8 道代码题，384 上限](results/tps-code.csv) | 2 | 192.87 | 195.63 | 200.44 | +2.46% | 16/16 |
| [另 8 道代码题，512 上限](results/tps-repeat.csv) | 2 | — | 198.11 | 200.45 | +1.18% | 16/16 |
| [同一组 512 上限，反过来先跑 reuse](results/tps-repeat4.csv) | 4 | — | 242.98 | 246.00 | +1.24% | 32/32 |
| [21 条 Pi 请求，192 上限](results/tps-pi.csv) | 2 | 211.78 | 216.97 | 222.68 | +2.63% | 42/42 |

单位均为 tok/s。384 组中有 7/8 题变快，Pi 有 13/21 条变快。512 组只有 5/8 题变快，第一轮 Python 贡献很大。删去整道 Python 题会从 199.96 降至 197.95 tok/s，表中保留了这道题。

为检查这一个异常点，重新启动引擎，交换首个运行的模式，同样的 8 道题连续跑 4 轮。32 对输出全部一致，各模式各计 16,352 个解码 token。29/32 对更快，按题合并后 8/8 更快。逐一去掉任意一道题再算总吞吐，收益在 +0.79% 至 +1.40% 之间。单独去掉 Python 后为 237.93 → 241.01 tok/s。两次测试的绝对速度相差较多，因此只用同次启动里的差值判断改动。

Pi 测的是三个任务的 21 条已记录请求。每条请求独立回放，输出上限和上一轮集成实验一致。包含 `fusion` 在内的四个模式有 19 条在两轮中始终一致。在这 19 条上，stock、reuse、turbo、fusion 分别为 207.88、213.89、218.08、219.04 tok/s。差距不足以区分最后两者。这里没有外推完整 Terminal-Bench 的完成速度。

## CPU 候选路由

同一组内共用目标和草稿。下面每组都回放相同的 21 条 Pi 请求，正反两轮。`fusion` 负责候选切换，`stack` 在相同路由上加专家重排，`fusionfast` 再加这次的直接系数读取。每行只比较这三个路由版本的共同输出。

| 草稿 | fusion | stack | fusionfast | 相对 fusion | 只改系数读取 | 等输出请求对 |
|---|---:|---:|---:|---:|---:|---:|
| [原版 DFlash2](results/tps-fusion.csv) | 223.70 | 228.70 | 231.32 | +3.40% | +1.14% | 42/42 |
| [v5](results/tps-v5.csv) | 246.20 | 247.70 | 250.52 | +1.75% | +1.14% | 42/42 |

原版草稿下，`fusionfast` 对 `fusion` 有 20/21 条输入变快，两轮各为 223.95 → 230.95 和 223.45 → 231.69 tok/s。对 `stack` 有 16/21 条变快。加入原生路由后，四个模式共同对齐 19 条输入。只看这 19 条，原生路由 210.92、`fusionfast` 226.64 tok/s，增加 7.46%。本表的路由对照单独启动了引擎，应使用本表的同轮基线。

v5 来自[之前在 A6000 上的五层草稿训练](JOINT.md)。这次没有重训。v5 下，`fusionfast` 相比 `stack` 在 15/21 条输入上更快。加上原生路由后，有一条输入在两轮都分叉。四种模式共同对齐的 20 条里，v5 原生路由为 231.35 tok/s，`fusionfast-v5` 为 249.21 tok/s，增加 7.72%。更换草稿要重启引擎，跨表绝对速度还会受运行负载和输出内容影响。

两组的 `stack` 与 `fusionfast` 都有 42/42 对输出和验证轮数一致。换用直接系数读取后，两组同样约快 1.14%。这个增量可以与候选路由和专家顺序的贡献分开看。21 条请求只来自三个任务，多轮请求之间有关联。以上测量限定在这台机器、这份量化和这批请求上。

## 和最初的原版配置相比

[跨草稿对照](results/tps-cross.csv)按相同请求和轮次，把原版 DFlash2 的 `stock` 与 v5 的两个路由模式配对，再重新比较完整输出摘要。CSV 的 `position` 保留各自引擎里的执行顺序。`variant` 编号仅在同一个 CSV 的同一输入内可比。

只有 14/21 条输入在两轮都一致。这 14 条上，原版 `stock` 为 252.75、`fusion-v5` 为 312.42、`fusionfast-v5` 为 322.36 tok/s。首尾差 27.54%，包含了已有的草稿训练、候选切换、专家顺序和本次投影优化。这个比较使用两个独立启动的引擎，筛掉的 7 条请求也会影响样本分布。评价本次新内核应使用上表同草稿的 `stack` 对照。

## 哪些试验没留下

[消融实测](results/tps-ablations.csv)按表内各自的对照组比较。下表保留发生分叉的请求，不能把不同输出直接当作等价加速。未选中的试验实现已从运行路径移除。

| 改动 | 对照 tok/s | 变体 tok/s | 取舍 |
|---|---:|---:|---|
| 单行专家单算并简化 tile 判断 | 232.99 | 234.39 | 收益仅 0.60%，波动大 |
| 再固定尺寸并直接写回部分行 | 232.99 | 230.20 | 更慢 |
| 合并专家选择与分组 | 228.75 | 227.37 | 更慢 |
| 单独直接读取 AF4G64 系数 | 228.75 | 231.13 | 12 对输出都一致，进入复测 |
| 16 行也重排专家 | 328.09 | 332.38 | 复测 333.39 → 331.28，撤回 |
| 匹配到 8 个 token 就扩宽 | 328.09 | 315.52 | 仅 4/6 一致，更慢 |

## 复现

按 [README](README.md) 准备模型和依赖。在仓库根目录执行，输出名须未被使用。Pi 组需要已有的私有 `.local/pi5` 轨迹。每次运行单独占用本机推理服务。先用默认草稿，再单独加载 v5。`bench.tps` 不传 `--modes` 时比较所有模式，可加 `--out` 导出不带内容或摘要的 CSV。

```bash
unset ENVDRAFT_DRAFT
.venv/bin/python scripts/patch.py "$SPLASH"
make -C "$SPLASH" -j6 all
xcrun clang++ -std=c++20 -O2 -fobjc-arc -Wall -Wextra -Werror -I"$SPLASH/runtime" -framework Foundation -framework Metal tests/dense.mm -o .local/test-dense
.local/test-dense "$SPLASH/build/splash.metallib"

.venv/bin/python -m bench.speed --cold --cases slru tsstream rustarena merge objcqueue clang javapool lua --modes stock reuse turbo --rounds 2 --limit 384 --out .local/code384.jsonl
.venv/bin/python -m bench.tps .local/code384.jsonl --baseline reuse
.venv/bin/python -m bench.speed --cold --cases python ts rust go cpp java sql nn --modes turbo reuse --rounds 2 --limit 512 --out .local/code512.jsonl
.venv/bin/python -m bench.tps .local/code512.jsonl --baseline reuse
.venv/bin/python -m bench.speed --cold --cases python ts rust go cpp java sql nn --modes reuse turbo --rounds 4 --limit 512 --out .local/repeat512.jsonl
.venv/bin/python -m bench.tps .local/repeat512.jsonl --baseline reuse

.venv/bin/python -m bench.integrated --id pi1 --split test --modes stock fusion reuse turbo --rounds 2 --save .local/pi1.csv
.venv/bin/python -m bench.tps .local/pi1/private.jsonl --baseline reuse --modes reuse turbo
.venv/bin/python -m bench.integrated --id pi2 --split test --modes stock fusion stack fusionfast --rounds 2 --save .local/pi2.csv
.venv/bin/python -m bench.tps .local/pi2/private.jsonl --baseline stack --modes stack fusionfast
ENVDRAFT_DRAFT="$PWD/.local/Qwen4-35B-A3B-DFlash2-v5" .venv/bin/python -m bench.integrated --id piv5 --split test --modes stock fusion stack fusionfast --rounds 2 --save .local/piv5.csv
.venv/bin/python -m bench.tps .local/piv5/private.jsonl --baseline stack --modes stack fusionfast
```

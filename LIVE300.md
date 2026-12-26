# 裸 Pi 的 300 tok/s 实验

2026-12-26，Apple M3 Max 128 GB，Qwen4-35B-A3B 4-bit，Splash 9b9c018，单请求，贪心，关闭思考。**七次启动都卡在第三题，完整实跑仍未达标。** 继续保留 `toolwide-v5` 做速度对照，默认入口仍是 `stock`。

## 真实仓库维护

每个版本从干净的 Pi 容器开始，依次执行[三道仓库任务](bench/commit_jobs.py)，分别抽取共用函数、修正速度检查的退出条件、支持单模式运行。每题只给起始提交中的一个文件。原始 4096 token 上限、65 秒时限、工具权限、隐藏检查、目标模型和目标验证全部保留。每次调用的第一个 token 属于预填充。按 1000 × 总解码 token / 总解码毫秒合并，工具时间和预填充时间另列。

[逐题记录](results/swe-live-costs.csv)中，前两题全部通过，第三题每次都在重复工具调用期间超时。超时的计数留空。**下表的两题合计只用于定位瓶颈，七次都没有整批成绩。** 验收仍需在三次连续重启中每批完整通过速度要求。各版输出轨迹有变化，表中差值不能直接当作相同工作量的加速比。

| 版本 | 抽取函数 | 退出条件 | 单模式 | 前两题合计 tok/s | 每轮解码 token | 每轮毫秒 |
|---|---:|---:|---|---:|---:|---:|
| toolwide + v5 | 269.69 | 274.84 | 超时 | 273.87 | 6.27 | 22.88 |
| toolwide + v6 | 248.87 | 198.14 | 超时 | 224.62 | 5.19 | 23.10 |
| budget + v5 | 267.88 | 206.34 | 超时 | 245.07 | 5.67 | 23.13 |
| segments + v5 + 16 行直接读取系数 | 260.90 | 194.35 | 超时 | 222.12 | 5.04 | 22.69 |
| toolwide + v7 | 253.13 | 199.12 | 超时 | 230.31 | 5.18 | 22.51 |
| ast + v5，第一次 | 160.93 | 96.61 | 超时 | 130.30 | 5.49 | 42.15 |
| ast + v5，重跑 | 284.08 | 188.76 | 超时 | 241.09 | 5.49 | 22.78 |

两次 AST 实跑的前两题共 13 次请求，逐个比较完整 token 和验证轮数，全都一致。第一题都是 250 轮，第二题都是 227 轮。两次的耗时差异很大。第一次有明显的后台负载，未隔离其他进程和热状态，不能把波动归因给其中一项。

## 同一批固定输入复测

在 [21 条真实 Pi 请求](SWE300.md)上，每轮独立启动，逐请求冷缓存，保留原来的请求顺序与上限。[v5 复测](results/swe-live-replay.csv)三轮分别为 288.09、290.59、296.09 tok/s，原记录是 300.43、306.55、307.62。对照本机原始轨迹，63 次请求逐一核对完整 token、轮数都一致，每轮 2,290 个解码 token、370 轮、3,503 行。三轮共 54 次工具调用和 9 次正常结束。总解码从 22.537 变为 23.564 秒，GPU 计时从 22.319 变为 22.910 秒。复测三次启动均记录到系统热状态为 fair。两个时段的后台负载没有固定，也没有在同一时段交错运行两个提交的二进制程序，无法把差异归给某一项改动。

[budget + v5 + 16 行直接读取系数](results/swe-live-replay-budget.csv)用同样的顺序和上限，63 次请求逐条对照 v5 完整 token 都一致。每轮从 370 次验证、3,503 行减到 369 次、3,479 行，只省 1 轮。三次速度 180.73、284.68、278.75 tok/s。第一轮 GPU 时间为 12.411 秒，后两轮为 7.900 和 8.091 秒，同样存在明显波动。完整保留三轮结果，未观察到稳定加速。

## 把目标换算成每轮预算

v5 完成的两题解码 9,398 个 token，1,500 轮，34,316.148 ms。要在相同轮数和耗时下达到 300，每轮需从 6.265 增至 6.863 个 token。若提交量不变，每轮需从 22.877 降至 20.884 ms，约省 8.7%。末尾的目标验证命令缓冲区合计 31,012.955 ms，占 90.37%。即使其余时间全部消失，按这一轨迹也只有约 303 tok/s。该缓冲区包括目标前向、验证和提交等工作。GPU 时间、墙钟时间及各命令可重叠，不相加。

[上下文诊断](results/context-cost.csv)以固定的短计数输出隔离宽度和输入长度。在输出一致的样本上，2K → 16K 时，8 行从 20.48 变为 21.10 ms，16 行从 29.69 变为 30.36 ms。24K 下有一次 8 行提前结束，已保留为 variant 1，余下一次为 22.94 ms。这个探针有意限制输出，不能报作 SWE 速度。

[Metal 分项测量](results/swe-live-metal.json)使用训练集的 order 第六次请求，2,033 个输入 token，原生路径和 v5 草稿。原生 8 行时，MoE 专家核 6.17 ms，两项主要投影 4.62 和 1.98 ms。16 行时对应 11.03、5.83 和 3.26 ms。按管线重放计时只用于排序，不能直接与整轮相加。实验内核让 16 行的 AF4G64 投影直接读系数。168 对独立投影逐字节一致。四次交错运行，每次 48 轮，完整输出摘要相同，平均 GPU 时间 28.875 → 28.378 ms。首尾对照自身差 1.822 ms，暂不默认开启。

## 哪些做法能多留下 token

- [budget](bench/fit_budget.py) 使用 Pi5 和 Pi6 的 172 条训练及开发请求，禁止读取测试项目的请求内容。每步先真实执行窄验证，结束后再算同一回答上连续查找最多能多命中多少。排除提前结束而无法判断、验证行数不符和输出截断的样本。扩宽按多花 8 ms、每毫秒 0.3 token 计价。树只看当步已有信息。[开发集 51 个可比较位置](results/budget-fit.json)有 4 个选择变化，共多留 11 个 token，少扩宽两次。
- [segments](native/EnvDraft.hpp) 在先解释再调用工具的回答中，跟踪已提交的工具起止标记，随时切换校准和匹配位置。实跑同时用了 16 行直接读取系数，无法分离两项贡献。
- [ast](router/ast_candidates.py) 从 Pi 已看见的 Python 源码提取函数、装饰器、类、模块依赖，构建转义的编辑块、测试导入和命令前缀。候选只做分词和匹配，不执行代码。上限 7,000 字符，沿用原有 token 总预算。读完文件后优先尝试可覆盖路径的编辑候选。
- [v6 与 v7](results/swe-live-drafts.json) 都只更新 DFlash2 草稿。v6 在一张 A6000 上训练 704 步，每步重新挑选候选，强调第一个未命中的 token。测试集 281 个固定位置上 v5 留下 1,373 个 token，v6 留下 1,400 个，v7 留下 1,383 个。外部 976 个位置上分别为 4,131、4,158、4,098。固定位置无法反映新回答会走到哪里。
- [v7 的新增数据](tuning/maintenance.py)来自另外七个文件上原版草稿的裸 Pi 实跑，事后检查通过五个，排除 bank 与 toolslab。训练新增 45 次请求、10,046 个输出 token、2,136 轮验证，包含 11 次编辑。用 v5 初始化秩 64 的 MLX 适配器，结合 Pi5 的训练项目，重置优化器，总计 3,614 个训练样本，2 轮 302 步。开发集 134 个无查找位置，初始 654，更新后最佳 648。实跑仍检查了更新后的最佳点，未替换 v5。

## 宽度选择还剩多少空间

[事后估算](results/budget-limit.json)对原有 172 次请求和新增 45 次请求分别计算。每轮存在足够长的候选时，假设能提前知道 16 行会保留多少，只累计超过时间成本的正收益。新增这组的 1,975 轮中有 875 次可比。窄验证要多提交约 2,316 个 token 才够 300 tok/s。按每次多 8 ms，事后全选对可净增约 1,955 个，仍差约 361 个。把成本改为 6 或 10 ms，仍差 138 或 580 个。原有 172 条请求在 8 ms 时差 2,926 个。

这些数字按同一条窄轨迹计算。连续两步的收益可能重叠，真实扩宽还会改变后续锚点。不能把它当作整机上限。新增轨迹只用于诊断和训练，未参与验收。下一步应同时降低目标投影成本并改善查找之外的神经候选，优先对比同输出下的轮数和毫秒。

## 复跑

先按 [README](README.md) 准备对应模型、Splash 和 Pi 容器。以下示例使用本机已有的私有训练数据和适配器，输出请用新路径。原始消息、token 序列、模型和容器快照不入库。测速与训练串行运行。

```bash
.venv/bin/python scripts/patch.py "$SPLASH"
make -C "$SPLASH" -j8 all
export DOCKER_CONTEXT=colima-envdraft
export ENVDRAFT_DRAFT="$PWD/.local/Qwen4-35B-A3B-DFlash2-v5"
.venv/bin/python -m bench.swe300_live --repo --mode toolwide --costs --save .local/check-live.csv
.venv/bin/python -m bench.swe300 --id checkcold --mode toolwide --save .local/check-cold.csv
ENVDRAFT_DIRECT16=1 .venv/bin/python -m bench.swe300 --id checkbudget --mode budget --save .local/check-budget.csv
.venv/bin/python -m bench.context_cost contextcheck
.venv/bin/python -m bench.collect_budget .local/costcheck .local/pi5 .local/pi6
.venv/bin/python -m bench.fit_budget .local/costcheck/steps.csv --out .local/check.inc
.venv/bin/python -m bench.budget_limit .local/costcheck
unset ENVDRAFT_DRAFT
.venv/bin/python -m tuning.maintenance .local/maintenancecheck
.venv/bin/python -m tuning.joint .local/pi5 .local/v7check --extra .local/maintenancecheck --initial .local/gpu-result-9626/adapter.safetensors --rank 64 --batch 24 --epochs 2 --lr 0.000035
```

实跑用 `--mode budget`、`--mode ast` 或 `--mode segments --direct16` 分别测试以上变体。`--draft` 指向要测的草稿目录。v6 使用 [v5 训练入口](JOINT.md)并加 `--adaptive --epochs 4`。

# 从 DFlash2 的全部候选直接构树

M3 Max · 128 GB · Qwen4-35B-A3B 4-bit · [Splash 9b9c018](https://github.com/incoai/splash/tree/9b9c018a3c98277a1c245917b24a96858ec18f5a) · 温度 0 · 关闭 thinking · 并发 1 · 2026-12-26

## 目标和实测口径

最初预估 330 tok/s，八条 Pi 请求约 356 tok/s。估计使用[旧轨迹](results/oracle-holdout.csv)的 1,038 个状态，假设在每个状态都预先知道下一个正确前缀，最多验证七个候选，且每步耗时不变。将 6,269 个可保留 token 除以 [heavy 的 18.998 秒](results/verify-final.csv)，得到 329.99。Splash 单独计算由预填充产生的首 token。两个截断请求的末步各多保留了一个起点，[统一计数后](results/optimistic.csv)是 6,267 / 18.998，即 329.89。Pi 子集是 3,463 / 9.736，即 355.68。

这个推算重复利用了原轨迹的后续状态。一次接受更多 token 之后，下一轮的起点、候选和耗时都会变。该数字用于估算优化空间，不能当作可执行策略的速度或理论上限。实测用每次输出数减一，求和后除以所有请求的解码时间。预填充、工具和 Pi 进程启动时间另计。

## 只看当前候选能学到多少

在原来 13 个训练请求上补了 [32 道生成题](bench/prompts.py)，按请求顺序每五个取一个调参。训练用 6,085 个状态的 258,431 个候选，正例 26,763 个。只有真实前缀仍在候选里的行才有标签。一旦真实 token 不在该行，后面各行停止参与训练。用 1,747 个调参状态选择输出分数的缩放和偏置。用于回放的 12 个请求没有进入训练和调参，但已用于[前几轮评测](VERIFY.md)。

- [模型](bench/direct.py)根据条件概率、边际概率、相邻位置置信度、排名和 token 特征等 24 个输入，经过 12 个 ReLU 隐藏单元计算每条边的分数。使用路径上对数概率之和，每次从所有已打开的分支选一个节点。一个父节点的 16 个候选都能参与，七个位置可以分给同一条长路径，也可以分叉。
- [Metal 实现](native/Direct.metal)在设备上一次构树，直接使用草稿分数。仅在单请求、无约束、贪心、固定 8 行、完整七层草稿且没有上下文候选的适用步骤中启用。保留目标模型验证。其余步骤沿用原选树。在 8,585 棵离线树上，编译后的 Metal 输出与 NumPy 的 token、父节点、深度和祖先位图逐项一致。这个核对只验证选树实现。
- [留出状态](results/direct-fit.csv)中符合条件的 753 步从 3,046 增至 3,066 个保留 token，54 步改善，39 步变差。7 步超过原 16 节点候选树的最佳前缀。若每步都选对，这些状态最多可以多保留 1,187 个，实得 20 个，约为可用增量的 1.7%。只动这部分状态，即使全对也仅预估 311.57 tok/s。另有 279 步带上下文匹配，6 步不满足条件。
- [历史特征对照](results/context-fit.csv)额外使用起点前最多 256 个生成 token 的频数和相邻关系。调参集两种模型均为 6,834，留出集从 3,066 增至 3,078。该对照只在线下运行。

## 实际解码

`heavy` 是[上轮](VERIFY.md)的多行专家优先调度。`direct` 在此基础上换构树策略。`widthheavy` 保留原构树，预测到长匹配收益时把验证宽度扩至 16。`directwide` 同时启用两项。

同一批 4 条一般请求和 8 条 Pi 请求，均冷预填充，每条上限 512 个 token。各模式先预热，再交错执行。按完整输出 token ID 的 SHA-256 和长度与当轮 heavy 配对。

| 轮次 | 策略 | 混合 tok/s | Pi tok/s | 每步 ms | 每步输出 | 完整输出相同 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [1](results/direct1.csv) | heavy | 249.87 | 277.31 | 18.245 | 4.559 | 12/12 |
| 1 | direct | 252.29 | 288.59 | 18.255 | 4.606 | 4/12 |
| 1 | directwide | 258.23 | 300.46 | 18.528 | 4.785 | 2/12 |
| [2](results/direct2.csv) | heavy | 227.71 | 234.77 | 20.020 | 4.559 | 12/12 |
| 2 | direct | 229.10 | 238.18 | 20.103 | 4.606 | 4/12 |
| 2 | widthheavy | 233.39 | 242.17 | 20.288 | 4.735 | 8/12 |
| 2 | directwide | 234.35 | 248.60 | 20.416 | 4.785 | 2/12 |

同一策略两轮的验证步数、保留数与输出摘要相同，第二轮后半段单步时间明显上升，原因未确认。重排候选可改变浮点运算路径，贪心下仍然会有分叉。第二轮 directwide 比 widthheavy 高 0.4%，现有数据不足以证明学习选树对在线速度有独立收益。

有一条可复核的加速。regex-log-ar-p3@4 的 451 个输出 token 完全相同。两轮从 65 步降到 47 步，解码分别从 1,253 到 1,076 ms 和从 1,708 到 1,489 ms。第二轮只用 widthheavy 也是 47 步。扩宽能利用这里的长匹配。

[另外六道新问题](results/direct-fresh.csv)只用于线上检验，每条上限 640。heavy 为 213.24 tok/s，widthheavy 为 211.79，二者六条输出一致，共 1,029 步。direct 和 directwide 各用了 1,071 步，分别为 204.09 和 205.83 tok/s，均无一条输出与 heavy 完全相同。默认保持 stock。需要更保守的加速选项可以试 heavy。

## 本地 Pi 实跑

[Terminal-Bench 2.0 的 log-summary-date-ranges](results/directlive.csv)，裸 Pi 通过本地网关调用同一个模型，首次正序、第二次反序。单行对照跑一次。全部九次均通过原题 2/2 测试。计时从 Pi 启动到退出，包含预填充和工具调用，不含容器准备及评分。仅覆盖一题。

| 策略 | 整题秒数 | 输出 token | 工具调用 | 解码 tok/s |
| --- | ---: | ---: | ---: | ---: |
| ar | 14.683 | 1,037 | 4 | 85.74 |
| heavy | 5.812 / 5.852 | 943 | 3 | 294.15 / 286.94 |
| direct | 5.727 / 5.741 | 937 | 3 | 293.41 / 293.96 |
| widthheavy | 5.707 / 5.633 | 921 | 3 | 287.36 / 289.52 |
| directwide | 5.767 / 5.802 | 956 | 3 | 293.85 / 292.63 |

ar 每步只用一行，仍维护草稿 KV。最快整题均值 5.67 秒，相对 ar 约 2.59 倍，主要收益来自已有的投机解码。不同模式之间的回复和工具参数摘要、生成长度有差异，几十毫秒的差距不能据此归因于某个内核。

## 验证计算

用四道短题各 320 个 token 尝试改变 8 行密集投影沿 K 维的并行分块。heavy 平均 17.690 ms/步。[分块数上限设为 1、2、4](results/dense-splits.csv) 时分别为 24.731、20.827、19.045 ms。对输入维度至少 2,048 且输出维度小于 65,536 的寄存器投影，[把分块数尽可能翻倍或增至四倍](results/dense-grid.csv) 时分别为 17.651 和 17.908 ms，最多 16 块，并保持分块对齐。各变体均未完全复现对照组的输出。已撤下这些实验性改动。

另做了[专家计算对照](results/strips.csv)。对一到两行的 4-bit 专家投影，同时算两组或四组各 32 项的点积，按原顺序合并。六个请求各输出 384 个 token，两个变体均逐 token 相同，验证轮数均为 618。吞吐从 197.72 降至 192.16 和 191.35 tok/s。未保留这两种内核。

## 连续命中才扩宽

`sustain` 保留 heavy 的八行选树和调度。只有最近两轮的上下文候选都完整通过、当前已匹配至少 32 个 token，且匹配位置后还有至少 31 个已知 token，才尝试让目标直接验证起点和 15 个后续 token。当前块与下一块的候选都够用时，可以跳过起草和预跑。若目标拒绝候选，下一轮重新按八行验证。规则只读取当前请求已有的上下文与已提交的输出。采样或强制路径禁用这项扩宽。

[相同 12 条请求](results/sustain.csv)合计从 249.30 到 250.73 tok/s。11 条逐 token 一致，在这 11 条上从 248.36 到 251.43 tok/s。两条长匹配 regex-log-ar-p3@3 和 @4 都对齐，合计从 348.85 到 420.26 tok/s，验证步数由 93 降至 67。@0 有一处明显分叉，输出由 352 个 token 变成 238 个。

再对照[前几轮用过的另外六条 Pi 请求](results/sustain-extra.csv)，每条上限 384 个 token。六条均对齐，从 275.93 到 290.69 tok/s，验证步数从 436 降到 390。提升集中在 cancel-async-tasks-ar-p1@2 和 polyglot-c-py-ar-p3@1 两条，分别为 518.19 与 521.70 tok/s。上轮其他扩宽策略在这两条上也已达到类似速度，详见[原实验](SPEED.md)。

[本地 Pi 交替复测](results/sustainlive.csv)中，heavy 和 sustain 各运行两次，均通过 2/2 测试。可见回复和工具参数摘要相同，均输出 943 个 token，170 步共验证 1,360 行。没有触发扩宽，5.828 和 5.791 秒的均值差异不作为加速证据。

## 只从输入中扩宽

@0 的早期轨迹中出现过本次回复内部的长匹配。为避免在这种匹配上切换验证形状，增加 `reuse`，它限定 31 个可用候选必须都位于输入提示内。普通八行策略和模型的生成逻辑不变。这个规则是在看过测试结果后加入的，下面的复测衡量已知请求的表现。

[18 条请求都改用 512 个 token 上限](results/reuse.csv)，先跑原来 12 条，再跑额外 6 条。原来 12 条中的 8 条 Pi 请求从 278.70 到 285.87 tok/s。重放核对完整 token ID。最后一列仅比较摘要和长度都一致的请求。

| 请求 | heavy tok/s | reuse tok/s | 验证步数 | 相同输出 | 等输出吞吐变化 |
| --- | ---: | ---: | --- | ---: | ---: |
| 原 12 条 | 250.06 | 252.07 | 1,038 → 1,012 | 12/12 | +0.80% |
| 额外 6 条 | 268.25 | 289.22 | 518 → 457 | 5/6 | +8.63% |
| 总计 | 256.21 | 264.08 | 1,556 → 1,469 | 17/18 | +2.84% |

其中 cancel-async-tasks-ar-p2@2 分叉。17 条等输出请求的合计速度从 260.91 到 268.33 tok/s，加上预填充后的请求速度提升 1.36%。长匹配时两条 regex-log 请求各约 413 tok/s，cancel-async-tasks-ar-p1@2 约 536 tok/s，polyglot-c-py-ar-p3@1 约 487 tok/s。不能把长匹配速度当成普通生成速度。

### 离目标有多远

原来 12 条的 reuse 在 18.773 秒内产出 4,732 个解码 token。要到 330 tok/s，需要把总解码时间压到 14.34 秒。若每轮接受量不变，每步须从 18.55 ms 降到 14.17 ms。若每步耗时不变，平均每步须从 4.68 个解码 token 提至 6.12 个。现在仅目标验证阶段就花了 17.144 秒，单纯省去草稿的全部耗时也达不到目标。

### 换八条 Pi 请求

在决定 `reuse` 规则之后，从四个任务的单行对照轨迹各取两个此前未在直接解码实验中用过的请求。取 cancel-async-tasks 和 log-summary-date-ranges 的 p1，另两个任务用 p3。在每条轨迹中从序号 1 开始按顺序选未在先前本地测速记录里出现的前两条。每条上限 512。任务本身已见过，部分工具调用还会产生相同输出。

[逐请求记录](results/unseen.csv)中，原版 DFlash2 的 stock 与 reuse 全部逐 token 对齐。单行 ar 为 84.81 tok/s，和 stock 只有 4 条输出相同。下表的“请求”列按整批冷请求总时间计算，包含预填充。去重时用 stock 的完整 token 摘要和长度决定保留哪些请求，各策略只比较相同的一批输入。

| 范围 | stock tok/s | reuse tok/s | 验证步数 | 解码吞吐增幅 | 请求速度增幅 |
| --- | ---: | ---: | --- | ---: | ---: |
| 8 条全量 | 359.88 | 436.25 | 341 → 235 | 21.22% | 5.98% |
| 组内去重后 7 条 | 352.07 | 420.41 | 286 → 206 | 19.41% | 5.60% |
| 再排除与前 18 条输出重合的请求，剩 5 条 | 319.94 | 349.81 | 167 → 144 | 9.33% | 1.91% |

八条中有四条是长匹配，贡献了全部 106 步的减少。后五条中只有一条减少了验证步数。这组请求的速度超过了初始预估，用于设定目标的原 12 条仍未达标。

```bash
.venv/bin/python -m bench.speed_report results/unseen.csv
.venv/bin/python -m bench.speed_report results/unseen.csv --unique
.venv/bin/python -m bench.speed_report results/unseen.csv --exclude-seen results/reuse.csv
```

### 裸 Pi 最终对照

[再次跑 log-summary-date-ranges](results/reuselive.csv)。单行 ar 14.878 秒，stock 两次为 5.938 和 6.925 秒，reuse 为 5.850 和 5.843 秒。5 次均通过 2/2 测试。stock 和 reuse 的可见回复、操作摘要相同，都用了 170 步、1,360 行，均没有长匹配扩宽。stock 的第二次解码耗时从 3.308 秒增至 4.139 秒。样本小、耗时波动明显，不把这两轮整题差距归功于扩宽。相对 ar，reuse 的整题均值快约 2.54 倍，工具调用次数从 4 次变为 3 次。


单独检查了宿主机 Pi 的简短问答。要求只输出 2+3 的结果时，带 Pi 系统消息的回答包含额外文字。取一次请求保持消息不变，分别用 stock、heavy、reuse 重放，均为相同的 34 个 token，均未按要求只输出数字。显式关闭思考也相同。只传用户消息时三种模式都返回了单独的数字 5。未改 Pi 系统提示、截断文字或重写回复。

## 复现

按 [README](README.md) 准备本机模型与引擎。原始轨迹、提示和工具输出只留在被忽略的 `.local`，重放需要本机已有的请求记录。单独试用不需要训练或收集轨迹，编译会带上本次小网络的权重。

```bash
ENVDRAFT_MODE=reuse ./pi-local
ENVDRAFT_MODE=directwide ./pi-local --no-tools -p '解释数据库写入日志的工作方式'
```

以下使用 bash。在 [VERIFY.md](VERIFY.md) 复现段运行到完成 train 和 test 的 `--capture` 命令，保留 `test_cases` 数组和 `SPLASH` 环境变量，再继续。可以替换为自己的录制请求，或使用内置生成题。每次测速都要使用新的输出名。历史计时文件只适用于完全复现原输出的请求，若换用自己的轨迹，传入自己的配对结果。加载本地训练数据时，目录旁要有同名的 JSONL 元数据文件。

```bash
py=.venv/bin/python
extra=($("$py" -c 'from bench.prompts import TRAIN; print(*TRAIN)'))
"$py" -m bench.speed --cases "${extra[@]}" --modes stock --limit 896 --cold \
  --capture .local/extra --out .local/extra.jsonl
"$py" -m bench.direct .local/train .local/extra --test .local/test \
  --weights .local/net.npz --out .local/fit.csv --metal .local/Direct.inc
"$py" -m bench.direct .local/train .local/extra --test .local/test --history \
  --weights .local/context.npz --out .local/context.csv
"$py" -m bench.ceiling .local/test results/verify-final.csv --out .local/estimate.csv
cmp .local/Direct.inc native/Direct.inc

# 核对设备实际构树与 CPU 参考
set -o pipefail
xcrun clang++ -I"$SPLASH/runtime" -std=c++20 -O2 -fobjc-arc -Wall -Wextra -Werror \
  -framework Foundation -framework Metal tests/direct.mm -o .local/check
"$py" -m bench.check_direct .local/net.npz .local/train .local/extra .local/test \
  | .local/check "$SPLASH/build/splash.metallib"

# 每组脚本都会自己启停引擎，依次运行
"$py" -m bench.speed --cases "${test_cases[@]}" --cold --limit 512 \
  --modes heavy direct directwide --out .local/d1.jsonl
"$py" -m bench.speed --cases "${test_cases[@]}" --cold --limit 512 \
  --modes widthheavy directwide direct heavy --out .local/d2.jsonl
"$py" -m bench.speed --cases rtimer packets tsform wm globber rdb --cold --limit 640 \
  --modes heavy direct directwide widthheavy --out .local/extra6.jsonl
more=(cancel-async-tasks-ar-p1@2 polyglot-c-py-ar-p3@1 cancel-async-tasks-ar-p2@2 cancel-async-tasks-ar-p1@1 polyglot-c-py-ar-p3@0 cancel-async-tasks-ar-p2@1)
"$py" -m bench.speed --cases "${test_cases[@]}" --cold --limit 512 \
  --modes sustain heavy --out .local/s1.jsonl
"$py" -m bench.speed --cases "${more[@]}" --cold --limit 384 \
  --modes heavy sustain --out .local/s2.jsonl
"$py" -m bench.speed --cases "${test_cases[@]}" "${more[@]}" --cold --limit 512 \
  --modes heavy reuse --out .local/paired18.jsonl
"$py" -m bench.speed_report .local/paired18.jsonl --baseline heavy --out .local/paired18.csv
next_cases=(cancel-async-tasks-ar-p1@3 log-summary-date-ranges-ar-p1@1 regex-log-ar-p3@2 polyglot-c-py-ar-p3@3 cancel-async-tasks-ar-p1@4 log-summary-date-ranges-ar-p1@3 regex-log-ar-p3@5 polyglot-c-py-ar-p3@5)
"$py" -m bench.speed --cases "${next_cases[@]}" --cold --limit 512 \
  --modes ar stock reuse --out .local/next8.jsonl
"$py" -m bench.speed_report .local/next8.jsonl --baseline stock --out .local/next8.csv
```

若自行重训得到不同权重，把新的 `.inc` 替换到 `native/Direct.inc` 后再按 README 应用补丁和编译，确保 CPU 和 GPU 使用相同参数。历史特征仅供离线比较。整题复测参考 [README 中的启动和评分说明](README.md#裸-pi-与-terminal-bench)，在单独的固定行数引擎和网关就绪后依次执行以下命令。

```bash
.venv/bin/python bench/smoke.py stock reuse ar
.venv/bin/python bench/run.py log-summary-date-ranges --id again1 --modes stock reuse ar
.venv/bin/python bench/run.py log-summary-date-ranges --id again2 --modes reuse stock
.venv/bin/python -m bench.report --ids again1 again2 --out .local/again.csv
```

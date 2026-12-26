# 在 M3 Max 上缩短 Qwen4 的投机验证

2026-12-26 · 单请求 · Qwen4-35B-A3B 4-bit · DFlash2 · 贪心解码 · [Splash 9b9c018](https://github.com/incoai/splash/tree/9b9c018a3c98277a1c245917b24a96858ec18f5a)

当前建议试 `ENVDRAFT_MODE=heavy ./pi-local`。只调整目标模型运行专家的次序，保留原有的草稿、接受规则和生成设置。默认 `stock` 仍可直接作对照。

## 同样的 token，验证能省多少时间

每步验证 8 行时，40 层的每一层都给每行选择 8 个路由专家。同一个专家拿到多行就可以一起算。[8,720 次逐层采样](results/experts.csv)覆盖 Go、中文和一条 Pi 请求，包含 24 个 token 的预热。每次平均用到 28.23 个路由专家，另有一个共享专家。共 246,161 个路由专家计算块，其中 123,490 个只有一行，50,198 个有两行。采样会插入 CPU 等待，计时实验关闭了它。

Splash 对一两行使用列向量计算，三行以上用分块矩阵乘。原先按专家编号分配工作，处理所有行的共享专家在最后。现在利用原有的 GPU 前缀和，把共享专家和三行以上的专家排在前面。只改计算块的编号，不改专家选择、输入行、加权合并顺序和目标验证。这个实验检验的是提交次序的影响，不能据此断定硬件的实际执行顺序或空闲时间。

| 实验 | 配对数 | 原顺序 tok/s | 多行优先 tok/s | 解码增幅 | 多行优先更快 | 完整输出相同 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [初测，6 个输入各两轮](results/order1.csv) | 12 | 193.04 | 197.64 | 2.38% | 12 | 12 |
| [留出集，4 个一般请求和 8 个 Pi 请求](results/verify.csv) | 12 | 245.36 | 249.47 | 1.67% | 11 | 12 |
| [编译期特化，8 个输入各两轮](results/order2.csv) | 16 | 205.52 | 209.11 | 1.75% | 15 | 16 |
| [特化后的留出集，交换顺序](results/verify-final.csv) | 12 | 245.62 | 249.09 | 1.41% | 10 | 12 |

首轮反过来让一两行优先，吞吐 192.93 tok/s。第三组把双行、单行再分开，吞吐 207.84 tok/s。简单的两档排序在这几组里表现更好。首两组根据运行时参数排序，后两组把调度方式变成 Metal 函数常量，原顺序也独立编译。第三组的 1,906 个验证步骤，目标阶段平均从 16.665 ms 降到 16.356 ms，整步从 18.258 ms 降到 17.944 ms。

最终留出集每步目标阶段从 16.969 ms 降到 16.710 ms。单看其中八条 Pi 请求，吞吐从 273.11 到 276.08 tok/s，7 条更快。混合请求加上冷预填充后的总耗时只缩短约 0.4%。

固定宽度下各模式轮换请求顺序。每次输入用独立的缓存标识，每个模式先预热。吞吐用每次生成数减去预填充送出的首 token 后求和，除以总解码时间。回放按完整 token ID 的 SHA-256 和长度配对，包括工具调用和截断部分。四组放在一起，52 对中有 48 对更快，52 对的输出、验证步数和接受数全部一致。等量的 21,212 个解码 token 合计耗时从 97.159 秒降到 95.422 秒，吞吐提高 1.82%。各实验之间有重复输入，不能把这些配对当成同样数量的独立任务。

还试了每个下投影工作组最多轮询多少次才把任务交给最后完成的上投影工作组。[三条短请求](results/polls.csv)在 512、默认 4096、16384 次上分别为 185.71、185.84、185.70 tok/s，没有改默认值。128 次那轮同时重编了分组内核，测得 147.13 tok/s，不能把下降幅度单独归给轮询次数。重测时可以在启动前设置 `ENVDRAFT_POLLS`，每次单独启动一个引擎。

## 自适应行数的波动

在最终编译版本上，用相同顺序的 12 个输入分别启动独立引擎。两轮启动日志中的初始行数耗时表相同，后续引擎会根据运行中的接受情况和耗时继续调整。只有单路、无约束、最多八行且所有专家驻留的对应计算路径才切换顺序。

| 启动顺序 | auto tok/s | auto-heavy tok/s | 验证步数 | 完整输出一致 |
| --- | ---: | ---: | --- | ---: |
| [先 auto-heavy](results/verify-final.csv) | 230.08 | 258.63 | 1,006 对 933 | 2/12 |
| [先 auto](results/auto-order.csv) | 238.34 | 232.05 | 992 对 1,009 | 3/12 |

第二轮方向翻转。初次看到的 12.4% 提升无法复现，不能归因于专家顺序，也不能用两轮数据推断启动顺序是原因。日常试用优先选择固定预算的 `heavy`。

## 从候选到正确前缀

对 [13 条训练请求](results/oracle-train.csv) 和 [12 条留出请求](results/oracle-holdout.csv) 分别记录 2,421 和 1,038 步。训练中的 Pi 请求取自 cancel-async-tasks 和 polyglot-c-py，留出请求取自 log-summary-date-ranges 和 regex-log。一般请求的题目也分开。只记录原策略实际遇到的状态，不喂入其他模式的后续输出。

一轮先有目标模型已给出的起点，剩下七行可验证七个候选。用实际后续 token 沿树逐层寻找，父路径错误就不算命中。对每个状态同时计算三个事后上限，保持七个候选的验证预算，允许事先知道哪条路径正确。保留该步实际可用的上下文候选，不把未执行草稿的旧缓冲区算入。停止符和已超出请求预算的部分均不计。逐轮复算原策略与引擎返回的保留数完全相同。

| 每步保留 token，含起点 | 实际 8 行 | 从已有的最多 16 个节点挑 | 允许每个前驱的前 4 名 | 每个位置全部 16 个候选 |
| --- | ---: | ---: | ---: | ---: |
| 训练集 | 4.191 | 4.605 | 5.166 | 5.636 |
| 留出集 | 4.561 | 5.047 | 5.661 | 6.039 |
| 留出集中的 Pi 请求 | 5.240 | 5.788 | 6.394 | 6.750 |

留出集 258 步已到预算或结束位置。其余 780 步在正确前缀中断时，285 步的下一个正确节点已在树里，146 步需要沿前四名继续展开，122 步还需开放第五到第十六名，227 步在该位置没有可用的正确延续。

现成树最多能从 4,734 个保留 token 增加到 5,239 个。放开到完整候选最多 6,269 个，额外空间的约三分之二在现成树外。这里用的是原轨迹上的同一批起点。实际改选会改变下一轮的起点、运行时间以及浮点计算路径。推算出来的 32.4% 空间不能当成实测速度提升。

## 学习选树能拿到多少

[训练器](bench/tree.py)用节点概率、深度、兄弟竞争、子节点和路径等 16 个特征学习排序。把七个名额的硬截断换成总和为七的平滑权重，直接奖励被选中的正确前缀。每个子节点的得分不超过祖先，平分时让原来靠前的节点先入选。固定行数的离线实验把耗时视作常量，模型没有预测不同树形的实际 GPU 成本。四折按请求分组，只用训练集选正则强度。

[训练和留出结果](results/tree-fit.csv)中，留出集有 991 步可重排，正确的非起点节点从 3,379 增至 3,404。52 步多收，36 步少收，净增 25 个，只用到现成树内 505 个额外位置的约 5%。[Metal 实现](native/Tree.metal)在 GPU 上选取并重建父节点和祖先掩码。[独立校验](tests/prune.mm)对 3,230 棵真实树逐字节比对节点、父子关系、分数与容量，全部吻合。

[真实解码](results/verify.csv)从 245.36 到 246.85 tok/s，只有 3/12 个输出与原策略完全相同。输出差异出现在重新选择验证路径后。保留 `tree` 为实验选项。独立启动的原生 `auto` 在这组请求中为 228.40 tok/s，2/12 个输出与固定 8 行相同。

## 裸 Pi 跑 Terminal-Bench

[全部 16 次执行](results/expert-live.csv)均为 Terminal-Bench 2.0 的同一道 log-summary-date-ranges，在独立容器中启动未经修改的 Pi 1.11.0。每次 2/2 测试通过。表中为整题算术平均时间和按解码总耗时合并的吞吐。整题包含预填充、工具和进程开销，排除容器创建和评分。

| 模式 | 次数 | 平均整题秒数 | 解码 tok/s |
| --- | ---: | ---: | ---: |
| 逐 token 对照 ar | 1 | 14.765 | 84.91 |
| 固定 8 行 stock | 3 | 5.851 | 283.88 |
| 固定 8 行 heavy | 3 | 5.755 | 290.17 |
| tree | 1 | 5.763 | 291.19 |
| width | 2 | 5.787 | 283.55 |
| widthheavy | 2 | 5.752 | 284.97 |
| 上游 auto | 2 | 5.869 | 278.74 |
| auto-heavy | 2 | 5.829 | 285.43 |

ev1 到 ev3 使用固定配置。stock 与 heavy 各三次，全部为 943 个输出 token、170 步验证、3 次工具调用。可见回复与工具参数摘要、操作摘要均相同，整题依次节省 124、113、51 ms。整题均值省 1.64%，解码吞吐提高 2.22%。width 与 widthheavy 之间的两对摘要也一致，差距只有几十毫秒。整题摘要没有覆盖全部内部 token，完整 token 配对见单独的回放实验。

eva1、eva2 在另一个使用自适应行数的引擎里交替运行，CSV 中的 stock 和 heavy 对应 auto 和 auto-heavy。行数和后续路径会因在线校准改变，两对输出均不同。ar 使用同一个 4-bit 目标模型，每轮只走一行，仍有 Splash 的草稿 KV 维护。相对这一次 ar，heavy 约有 3.42 倍解码吞吐、2.57 倍整题速度，主要来自已有的 DFlash2 和上下文候选。单题结果不外推到整个榜单。

## 复现

先按 [README](README.md) 准备引擎和权重。下面以本机存有的 Pi 请求为例，按需替换为自己的请求或只用内置题。原始工具消息、候选、输出及权重都只存放在被忽略的 `.local`。脚本拒绝覆盖已存在的运行记录。下面每组命令使用新的输出名。

```bash
export SPLASH=/tmp/research/speculative-m3/repos/splash
.venv/bin/python scripts/patch.py "$SPLASH"
make -C "$SPLASH" -j6 all
train=(go sql cpp essay java nn cn cancel-async-tasks-ar-p1@1 cancel-async-tasks-ar-p2@2 cancel-async-tasks-ar-p1@5 polyglot-c-py-ar-p3@0 polyglot-c-py-ar-p3@2 polyglot-c-py-ar-p3@4)
test_cases=(python ts zh rust log-summary-date-ranges-ar-p1@2 log-summary-date-ranges-ar-p1@4 log-summary-date-ranges-ar-p2@2 log-summary-date-ranges-ar-p2@3 regex-log-ar-p3@0 regex-log-ar-p3@1 regex-log-ar-p3@3 regex-log-ar-p3@4)
.venv/bin/python -m bench.speed --cases "${train[@]}" --modes stock --limit 1024 --cold --capture .local/train --out .local/train.jsonl
.venv/bin/python -m bench.speed --cases "${test_cases[@]}" --modes stock --limit 512 --cold --capture .local/test --out .local/test.jsonl
.venv/bin/python -m bench.lattice .local/train --out .local/train.csv
.venv/bin/python -m bench.lattice .local/test --out .local/test.csv
.venv/bin/python -m bench.tree .local/train --test .local/test --out .local/Tree.inc --results .local/fit.csv
```

上面的训练只输出一份新权重。要部署它，更新 `native/Tree.inc` 后重新执行补丁和编译命令，再作独立的逐行校验。校验程序从标准输入接收本地候选和期望输出。正式测速时不传 `--capture`，也不开启专家直方图。

```bash
xcrun clang++ -std=c++20 -O2 -fobjc-arc -Wall -Wextra -Werror -framework Foundation -framework Metal tests/prune.mm -o .local/test-prune
.venv/bin/python -m bench.check_tree .local/train .local/test | .local/test-prune "$SPLASH/build/splash.metallib"
ENVDRAFT_EXPERT_STATS="$PWD/.local/tiles.txt" .venv/bin/python -m bench.speed --cases go cn cancel-async-tasks-ar-p1@1 --cold --limit 240 --modes stock --out .local/tiles.jsonl
.venv/bin/python -m bench.experts .local/tiles.txt --out .local/tiles.csv
.venv/bin/python -m bench.speed --cases python ts zh rust go sql cn nn --modes stock heavy tiers --rounds 2 --cold --limit 448 --out .local/buckets.jsonl
.venv/bin/python -m bench.speed --cases "${test_cases[@]}" --modes stock tree heavy --cold --limit 512 --out .local/learned.jsonl
.venv/bin/python -m bench.speed --cases "${test_cases[@]}" --modes heavy stock --cold --limit 512 --out .local/paired.jsonl
.venv/bin/python -m bench.speed --cases "${test_cases[@]}" --profile auto --modes heavy --cold --limit 512 --out .local/adaptive-heavy.jsonl
.venv/bin/python -m bench.speed --cases "${test_cases[@]}" --profile auto --modes stock --cold --limit 512 --out .local/adaptive.jsonl
.venv/bin/python -m bench.speed_report .local/paired.jsonl .local/adaptive-heavy.jsonl .local/adaptive.jsonl --out .local/final.csv
.venv/bin/python -m bench.speed --cases "${test_cases[@]}" --profile auto --modes stock --cold --limit 512 --out .local/auto-first.jsonl
.venv/bin/python -m bench.speed --cases "${test_cases[@]}" --profile auto --modes heavy --cold --limit 512 --out .local/auto-second.jsonl
.venv/bin/python -m bench.speed_report .local/auto-first.jsonl .local/auto-second.jsonl --baseline auto --out .local/reverse.csv
```

整题先按 README 启动独立的 Colima 实例、贪心网关和 `WIDE=1 VERIFY=all` 引擎。下列前 3 组共用同一引擎。最后 2 组要先切换到 `WIDE=0 VERIFY=auto` 新引擎。使用新的实验 ID，避免复用会话。

```bash
.venv/bin/python bench/smoke.py stock heavy tree widthheavy ar
.venv/bin/python bench/run.py log-summary-date-ranges --id try1 --modes stock heavy widthheavy width tree ar
.venv/bin/python bench/run.py log-summary-date-ranges --id try2 --modes width widthheavy heavy stock
.venv/bin/python bench/run.py log-summary-date-ranges --id try3 --modes heavy stock
# 更换引擎后再继续
.venv/bin/python bench/smoke.py stock heavy
.venv/bin/python bench/run.py log-summary-date-ranges --id trya1 --modes stock heavy
.venv/bin/python bench/run.py log-summary-date-ranges --id trya2 --modes heavy stock
.venv/bin/python -m bench.report --ids try1 try2 try3 trya1 trya2 --out .local/trials.csv
```

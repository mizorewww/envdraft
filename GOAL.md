# SWE 投机解码集成实验

启动于 2026-12-26，基线 [dada5c8](https://github.com/mizorewww/envdraft/commit/dada5c86439c6439e3c3620cead77f296c208ab1)。设备为 Apple M3 Max，目标模型为本机 4 bit Qwen4 35B-A3B，推理引擎为 [Splash 9b9c018](https://github.com/incoai/splash/tree/9b9c018a3c98277a1c245917b24a96858ec18f5a)，保留原生目标验证与裸 Pi 工具。

## 当前目标

2026-12-27，第三阶段从 `5b11ed3` 继续。M3 Max、4 bit Qwen4 35B-A3B、裸 Pi、单路请求。**三次连续重启，每次真实整批解码至少 340 tok/s，期望 340–360，冲刺 400。** 沿用第二阶段的计时、三项真实维护任务与超时处理，逐轮报告通过情况。保留冷启动的 21 请求回归。冷回放、成功任务子集和 Metal 分项各自独立，不能替代完整实跑。

先重测基线。Gemini 4 Neon XHigh 在独立 worktree 设计 8 行 AF4G64 投影，主线分析其余目标计算和草稿接受率。用同一设备串行测量，先校验正确性再比较完整速度，单项有收益才合并评估。每个改动单独提交。本地实验不改变默认的 `stock`。

## 第二阶段目标

2026-12-26 第二阶段，从 `e9808e0` 接着优化。**裸 Pi 在真实源码上连续三次重启，每轮整批单请求解码都超过 300 tok/s**。以 340–350 为设计余量。第一组用 [三个 EnvDraft 改动](bench/commit_jobs.py)，每轮轮换顺序，保留原始文件、提示、贪心、4096 上限、65 秒时限与隐藏测试。模型仍是 Qwen4-35B-A3B 4-bit，所有提交的 token 仍由目标模型验证。超时或任务缺失的轮次没有整批成绩。测试结果、重复和超时单列，不能靠重复或截断达标。固定回放、跨仓库和 Terminal-Bench 分开报告。

先把每轮总耗时分为目标模型、草稿、预先起草和其余部分，比较同一前缀、不同上下文长度与持续负载。原来的两个完成任务平均 6.34 token / 23.50 ms，旧回放每轮 20.30 ms，差异可能有多个来源。随后测量 8 / 16 行、CPU 编辑候选、提前起草与按成本选择候选的收益。对照分析候选覆盖上限，再决定草稿训练与内核改动。每个可复现实验独立提交，最终重跑已选组合。原始对话、代码快照和 token 轨迹留在本地。

### 当前状态

[第二阶段实测](LIVE300.md)仍未达标。七次实跑中，两题通过，单模式任务七次超时，整批均无成绩。v5 在完成的两题共 9,398 个解码 token 上为 273.87 tok/s。平均每轮 22.88 ms，对应 300 tok/s 所需的提交量为 6.86，实测 6.27。新训练和路由保留为独立对照，速度基线仍用 `toolwide-v5`。

原 21 条请求也已复测，三轮分别为 288.09、290.59、296.09 tok/s。63 次的完整 token 和验证轮数逐条与第一次实验一致。原记录成立，持续稳定性没有得到复测支持。

新组合 `budget-v5` 加 16 行直接读取系数，完整输出不变，每轮仅从 370 次验证减至 369 次，三轮速度 180.73、284.68、278.75 tok/s。固定路径上宽度选择的空间有限，下一阶段同时看 8 行目标投影耗时和神经候选在新增代码上的连续命中。保持原三题、原时限和计分规则。

## 第一阶段回放目标

2026-12-26，[实测记录](SWE300.md)使用 `110af0c` 的 `toolwide-v5`，整批 300.43 / 306.55 / 307.62 tok/s。以下三轮回放条件已通过。裸 Pi 从头运行时，三个维护项目有一题超时，Terminal-Bench 日志题合计 282.87 tok/s，异步题超时。完整实跑未稳定过线。

在 M3 Max 的单用户 SWE 请求上，**连续三次独立启动，每次整批解码都超过 300 tok/s**。目标模型保持 Qwen4-35B-A3B 4-bit，贪心、关闭思考。基线为提交 `4422ead` 的 `fusionfast-v5`。旧 [TPS.md](TPS.md) 在 192 token 上限的全量成绩为 250.52。其 14 条跨草稿等输出子集达到 322.36，不能用来验收。

- 持续回归使用 `.local/pi5` 中 `test` 的三条完整 Pi 维护轨迹。共 21 条原始请求，覆盖读取、执行、编辑、修复失败和最终答复。逐请求独立冷缓存，恢复录制时 4096 的输出上限，保留所有分叉和短回答。每次重新启动引擎并改变请求顺序。旧 192 上限只作历史对照。
- 只计引擎从首 token 到结束的解码时间，按 `1000 × Σ(n − 1) / Σpredicted_ms` 计算每轮和每个项目的吞吐。每轮另报最慢项目、输出长度、验证次数和输出一致性。慢样本、分叉、工具失败都记录。漏请求、复用答案、截取快段、关闭目标验证或更换问题都不能用于达标。
- 这三题在开发中已经反复使用，属于回归集。用其他真实 Pi 任务检查迁移，单列新任务的完整工具运行和结果。没有观察到的工作负载不作保证。原始代码、请求、token 序列及权重留在本机。
- 优先在可复现实测中减少目标验证时间和验证次数，按独立改动提交。首轮先测完整输入，随后单独比较候选来源、动态宽度和目标内核，再验收可部署的组合。保持单请求，不把并发吞吐、Pi Pulse 字符估计或预填充算进成绩。

## 上一阶段目标

在正确完成相同任务的前提下，用真实任务反馈训练能逐轮选择候选来源的路由器。在单用户本机上交付一个可运行、可回退、可复训的集成入口。比较同一台机器上的 stock（原生 DFlash2 加 lookup）、上一版 swe、无投机 ar，以及各项消融。研究目标沿用上一轮的数字，解码对 stock 达到 1.30×、整题达到 1.20×、整题对 ar 达到 3×、通过率不下降、无收益时额外 CPU 成本低于 1%。这些是验收指标，结题时逐项说明达到、未达到或证据不足。

## 上一阶段结论

A 到 G 都已实现或做完对照。两个可选入口共用同一套路由。fusion 使用原版 DFlash2，fusion-v5 加载本机训练草稿。日常入口仍为 stock。保留这项选择的依据是通过率和端到端收益均未得到充分验证。项目没有更改用户的 Pi 配置。

| 目标 | 结论 |
|---|---|
| 解码 1.30× | 未达到。Pi 留出重放中，fusion 在 19/21 条等输出上为 1.035×，v5 加路由在 14/21 条上为 1.271×。两组样本不同 |
| 整题对 stock 1.20× | 未稳定达到。数据合并一次为 1.33×，但输出明显变短，日志题两轮平均为 0.993×。等输出的调用方改名题为 1.027× |
| 整题对 ar 3× | 未证实。日志题约 2.51×。数据合并中 ar 有一项测试失败 |
| 通过率不下降 | 本轮有限样本未观察到相对 stock 的丢分。两道 Terminal-Bench 和三道文件任务不足以证明普遍等价。Python 文件题两版都失败 |
| 无切换 CPU 增量低于 1% | 11 条无切换缓存轨迹上的 CPU 回放达到，最大 0.665%。不覆盖编译器冷启动和无上限工作区 |

H1 有支持。部分 CPU 来源超出 lookup 的覆盖，且出现了输出相同、验证轮次确实更少的编译器案例。H2 证据不足。历史反馈树在开发集解码快于无历史方案，固定前缀的开发集得分反而落后，尚不能证明优于简单竞争策略。H3 只在交接微基准成立，整请求未复现。H4 未证实普遍的同质量整题加速。因此保留普通文件交接、原生验证预算和单个神经草稿，把共享映射、重排和跳过起草留给消融。

跨任务复测给出了最重要的反例。完全相同的短输出更容易留下，较长、较难的序列被筛掉，前缀缓存和工具调用也会掩盖解码收益。观察到的部分加速可能来自温度、运行顺序和生成路径差异。v5 合并题与编译器高度规则的回归题也不能代表普通 SWE。更换目标量化、分词器、Pi 的工具模板或 Splash 的验证策略后，均应重测。若继续投入，优先在新项目上记录每条来源实际替换和节省的轮次，把分叉、末尾截断及整题评分一起作为拒绝低收益候选的训练信号。

## 工作包和取舍

| 编号 | 研究和实现 | 证据与退出条件 |
|---|---|---|
| A | Diff、patch、Python AST、作用域变换，保留 TypeScript 语义候选 | 对照原文和纯替换。只用当前可见文件和编辑意图。测作用域误改、增量匹配、生成成本 |
| B | 工具 schema、Shell、路径、序列化、括号与调用栈候选 | 在真实 Pi 轨迹与控制输入上测匹配和新增可提交长度。拒绝把通用原文复制当新增收益 |
| C | 仓库检索、片段索引和 trace cache | 比较按相关性检索、原生 lookup 与历史重放。隔离工作区，限制读取和容量，测冷启动与缓存命中 |
| D | 验证轮级 tournament 选择器、不同长度历史反馈、置信度与深度 | 用真实 token 和候选分歧训练，按任务分离训练和检验。对比原生、最长匹配与学习决策，统计真实采用次数 |
| E | CPU 预取、异步有序提交、共享内存交接、节流和投机预算 | 比较原子文件与共享缓冲区，验证序号、超时、容量和失效。没有证据表明平台特有优势时不作外推 |
| F | 连续命中时省略多余神经起草，比较多路径验证与多种神经草稿 | 固定目标验证，优先用现有分支、扩宽及神经权重作为独立对照。分叉或收益不稳定的组合留作消融 |
| G | 集成、裸 Pi、Terminal-Bench 和独立复核 | 给出一个命令、复训与回归测试、逐项原始结果、资源清理、未覆盖范围，核对远端版本 |

## 实验约定

1. 子任务可并行开发与 CPU 离线测量。主进程独占本机推理端口和 GPU，串行做在线配对。实验不改目标权重，不提前执行预测工具。
2. 从 Pi 编程轨迹、历史请求和受控任务开始，按需增加新任务。训练只用本次明确分配的训练拆分。开发集用于调参，最终按任务留出，历史题重复测量只算回归。记录样本、模型、缓存、token 上限、计时区间和运行顺序。
3. 只有当前前缀可影响线上决策。仅在离线打标签时使用后续 token。离线潜力、等输出请求、整题成功率与墙钟时间分开列。回放保留失败和分叉记录，不把输出缩短算成等价提速。
4. 核对真实输出 token、文件或官方测试、工具行为。系统默认保留 stock。加速不明确的策略可在实验入口切换。出现错误、竞态、未授权读取或不受控 CPU 开销时，先处理原因再决定是否纳入。
5. 每项形成可审查的证据或明确的否定结果。优先追加能区分原因的实验，记录负结果与缺口。私有代码、输入、模型、密钥和生成结果不进入发布数据，只提交实现、脱敏统计和复现说明。

## 为什么从 CPU 设计出发

SWE 有两个不同的预测问题。第一，当前工具状态能否让 CPU 提前算出有用的内容。第二，已经看到模型生成的真实前缀后，下一轮该把有限的验证位置让给谁。即使 TypeScript 能准确算出整份改名后的代码，模型也可能先解释、分几次编辑、改用另一种工具。把这两个决定分开，才有机会把不合适的草稿及时丢掉。

| 研究线索 | 本次采用的机制 | 要验证的风险 |
|---|---|---|
| [McFarling 的选择器 §8](https://www.ece.ucdavis.edu/~akella/270W05/mcfarling93combining.pdf#page=16) 和 [TAGE §3](https://jilp.org/vol8/v8paper1.pdf) | 只评估与原生 lookup 在前七步有分歧的候选，用近 1、2、4、8 轮的反馈作为特征 | 相同预测无需竞争。这里训练的是回归树，未实现完整的带标签历史表 |
| [反馈式预取 §2.2](https://hps.ece.utexas.edu/pub/srinath_hpca07.pdf#page=3) 和 [访问与执行解耦](https://www.cs.cmu.edu/afs/cs/academic/class/15740-f19/www/papers/1982-smith-dae.pdf) | CPU 与 prefill 重叠，候选有上限，检查何时就绪、是否被采用、是否省轮次 | 发布更快可能只省下已经被遮盖的时间。未直接测缓存污染 |
| [按序提交](https://american.cs.ucdavis.edu/academic/readings/papers/smithpleszkun.pdf) 和 [Trace Cache](https://www.eecs.harvard.edu/cs146-246/micro.trace-cache.pdf) | 按请求号检查候选，仅从当前消息及已授权文本取内容。缓存偏移和检索特征，按真实前缀重新定位 | 跨请求串用文本、提前执行工具、拼接分叉路径的 KV 都会破坏正确性 |
| [Apple 共享存储](https://developer.apple.com/documentation/metal/mtlresourceoptions/storagemodeshared) 和 [DuoDecoding v1](https://arxiv.org/abs/2503.00784v1) | CPU 做符号计算、检索和选择，GPU 做神经草稿与目标验证。单槽映射只用于两个 CPU 进程之间 | 仍有锁、复制、分词和索引成本。没有直接共享 Metal buffer，也没有跨平台对照，不能归因于统一内存 |

[SpecRouter v1](https://arxiv.org/html/2612.00644v1) 已讨论按收益和代价选择草稿，[SpecBranch v4](https://arxiv.org/abs/2506.01979v4) 涉及分支并行，[EfficientEdit v2](https://arxiv.org/abs/2506.02780v2) 已结合代码复用和编辑。这里检验的是一个更窄的问题。普通 Pi 用工具工作时，基于眼前代码和作用域生成的候选，能否在已有 DFlash2 与 lookup 之外省掉真实的目标验证轮次。未验证首创性。

## 集成版本如何工作

1. [网关](router/gateway.py)为请求分配序号，先发布等待标记，模型即可开始预填充。[第一层路由](router/swe.py)用已训练的请求级树，在符号改名、整词替换、格式转换与跳过之间选择。只有可见信息满足条件时才调用常驻 TypeScript 服务。
2. [CPU 候选](router/fusion.py)由 Python AST、严格单段补丁、工具 XML、Shell、路径、检索、最近的操作和第一层选择共同组成。按来源分配空间，最多 96 段共 12,288 个 ID，含 4 个状态值。超过容量的整段丢弃。默认不扫描工作目录。可在独立进程启动时给定一份有界文本快照，使用方法见 [README](README.md#集成版)。
3. [原生端](native/EnvDraft.hpp)最多检查 32 次就绪状态，读取后验证请求号、模式、总容量和词表。用三元组找候选，向前比较最多 64 个 token。固定的 Qwen tokenizer 将工具起始标记编码为单个 248058，该标记可单独起匹配。索引中每次最多查看 96 个位置，每个来源最多 16 个。
4. [轮级选择器](native/Fusion.hpp)以当前前缀、剩余长度、原生匹配、同意票、工具状态、来源和最近反馈预测净增量。得分超过 0.25 的最高分候选才有资格替换额外送入验证树的 lookup 分支。其余情况保留原生路径。所有来源的历史只按已提交且可见的非锚点部分更新，短提交只给出部分证据。每次请求重新开始。
5. [Splash 补丁](scripts/patch.py)保留语法约束和目标验证。默认每轮最多 8 行，包含目标提供的锚点。选择计数 switched 发生在构树前，matched 包括恰好和神经树一致的提交前缀，两者都不能直接解释成节约量。即使贪心，候选、树形和浮点路径的变化也能改变后续输出。

## A、B、C 的独立对照

各实验都取同一批 Pi5 消息。下表的开发集有 15 个请求、238 个原生验证轮。其中 235 轮有可比较的后续 token。不同来源会命中同一段，数值不可相加。

| 来源 | 数据和结论 |
|---|---|
| [Python 与 patch](results/editlab.csv) | 计入所有 238 轮。开发集相对已提交前缀可事后多匹配 68 个 token，盲选损失 9 个。只给原文加工具包裹也有 68 个。作用域隔离的 8 个合成改名题中 AST 全中，普通替换全错。严格单段补丁两者均为 8/8 |
| [工具、Shell 与语法](results/toolslab.csv) | 235 轮里有 54 轮可超过原提交，共多 198 个，盲选损失 18 个。再扣除 lookup 已能覆盖的部分余 168，和记录中的更大候选集合对照余 81。12/15 请求有机会。通用括号闭合没有独立增量 |
| [仓库与历史检索](results/retrievelab.csv) | 在 3/15 个请求中，相对已提交树和原生复制的较好者，事后可多 61 个 token，盲选损失 16 个。对照原文和空工具框架后余 38。激活时冷、暖检索中位约 36、31 微秒，另有分词成本 |

## D 的训练记录

- 训练来自 14 个 Pi 编程任务的 87 个请求、同一训练任务中换提示得到的 70 个请求，以及 57 个受控输入。共 214 个请求、5,358 轮。开发集 3 个独立任务 15 个请求，测试为 duration、groups、leaderboard 共 3 个任务 21 个请求。没有用开发或测试标签拟合树。它们是本次路由器的留出任务，以前的研究也曾使用这些任务。
- [离线打标器](bench/coach.cpp)与服务端使用同一份 C++ 匹配及反馈代码。标签为原生验证锚点之后，候选连续匹配数减原来接受数，最多看七个后续 token。它无法重现换树后的分叉、后续锚点、验证耗时及工具反馈。用 3,804 条训练候选观测训练两棵深度上限 7、每叶至少 10 条样本的回归树，分别使用 23 和 28 项特征。种子为 71，部署只用 [导出的 C++ 分支](native/Fusion.inc)。
- [冻结标签](results/cycle-labels.json)仅含数值特征、来源、拆分和计数，可重新生成部署权重。[统计](results/cycle.csv)中的 longest_unconditional 只要求匹配至少 4 个，历史记录没有原生向后匹配长度。在线 pool 还要求不短于原生。两者分列。

| 固定验证前缀上的净匹配增量，单位为 token | 开发 238 轮 | 测试 462 轮 |
|---|---:|---:|
| 事后选择最优或跳过 | 226 | 314 |
| 最长匹配 | 110 | 157 |
| 学习选择，不含历史 | 175 | 219 |
| 学习选择，含历史 | 161 | 224 |

首次训练后补了跨文件 Python 函数导入识别。用完整代码重新收集原始训练轨迹，新增候选集中在 7 条训练用 Python 输入，有 4,057 条训练观测。[追加训练对照](results/cycle-extended.csv)的历史版在开发集从 161 降至 140，无历史版从 175 降至 169。保留已冻结的第一版权重，增强后的来源可供在线选择。原始消息、输出 ID、模型、编辑后的代码都不入库。

## E 和 F 的成本

[交接测试](results/shared-bank.csv)每档随机轮换 150 次，计发布和独立进程读取快照的合计中位时间。反复重建映射最初更慢，最终让发布端保持一个有容量上限的映射。读端拿不到共享锁立即跳过，检查序号、模式、长度、权限和文件类型，复制有效载荷后释放锁。原子文件是正式集成版的默认交接方式。

| ID 数量 | 原子文件 | 共享映射 |
|---:|---:|---:|
| 128 | 196 μs | 60 μs |
| 1,024 | 200 μs | 63 μs |
| 8,192 | 292 μs | 132 μs |
| 65,536 | 888 μs | 652 μs |

[额外 CPU 时间](results/fusion-cpu.csv)在 36 个历史 Pi 请求的原始轮次上测量。Python 进程 CPU 取 15 次，C++ 线程 CPU 取 41 次，分别统计各段中位数后求和并扣除 stock。11 个没有发生切换的请求，中位额外 1.262 ms。用各自原始 stock 请求墙钟归一化，中位 0.162%，最差 0.665%，按总时间 0.183%。这里原来有缓存，关闭预跑以采集训练轨迹，不能把同名冷缓存重放套作分母。测试含一次等待标记读取，无额外轮询、HTTP 或 Node 冷启动。这是局部 CPU 预算结果，不能据此保证用户看到的延迟只增 0.162%。

[多种神经草稿与验证树](results/fusion-drafts.csv)用已有原生记录和 [复算器](bench/draft_comparison.py)比较，只配对同一路径与同一批数据。11 个工具反馈请求中，244 个可比较验证位置的原版保留量为 1,031，v4、v4b、v5 分别为 1,079、1,084、1,090。若事后按请求知道哪份权重最好，原版加三份权重可到 1,107。扩大已记录树到 16 位置的上限为 1,170。逐位置预知更大候选格中的正确路径可到 1,512。它忽略了扩宽成本和未来不可见性。对另 18 个外部请求，v5 只有 9 个与原版输出一致，等输出解码 1.015×、整请求 0.949×。不能靠多加载几份权重直接解决问题。

[本机校验的 v5 训练记录](results/fusion-v5-training.json)来自前次 A6000 的 DFlash2 五层适配。4,220 条训练样本、158 条开发样本、秩 64、12,229,248 个可训练参数、5 轮共 880 个优化步，按开发目标选第 352 步。详情见 [训练方法](JOINT.md#集群上的秩-64-实验)。这次新增训练针对 CPU 选择器，没有再次修改目标模型。v5 和上游草稿分别启动独立推理进程，未把多个神经模型同时放进每轮的关键路径。

## 在线结果

M3 Max 128 GB，Pi 1.11.0，[目标权重](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209)，[原版草稿](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe)。贪心、关闭思考、单请求、保留正常预跑。stock 是上游的 DFlash2 与原生 lookup。ar 用同一目标逐 token 解码。swe 为上一版请求级选择器。fusion 为全部来源加轮级反馈。均从同一个带测量补丁的引擎运行。

### 独立请求重放

每条输入使用独立冷缓存，按输入轮换配置顺序。Pi 上限 192 token，受控变换 512。重放不执行工具。解码倍数为相同输出子集 stock 解码总毫秒除以实验版解码总毫秒，整请求还包括预填充及网关。只有完整输出 ID 序列一致才算等输出。这个筛选会偏向短且容易的请求。[全量汇总](results/fusion-summary.csv)同时保留所有请求的总耗时和分叉计数。

| 对照 | 相同输出 | 相同子集验证轮次 | 解码倍数 | 整请求倍数 |
|---|---:|---:|---:|---:|
| [开发 Pi](results/fusion-dev.csv) 的 fusion | 13/15 | 184 → 170 | 1.079 | 1.058 |
| 开发 Pi 的 pool，仅按长度 | 14/15 | 190 → 179 | 1.058 | 1.051 |
| 开发 Pi 的 static，无历史 | 13/15 | 184 → 174 | 1.028 | 1.030 |
| 开发 Pi 的 shared，共享映射 | 13/15 | 184 → 170 | 1.071 | 1.047 |
| 开发 Pi 的 tail，长连续验证后省略神经起草 | 13/15 | 184 → 170 | 1.045 | 1.030 |
| 开发 Pi 的 stack，加高负载专家优先调度 | 13/15 | 184 → 170 | 1.088 | 1.034 |
| 开发 Pi 的 tree，已有的学习选树 | 11/15 | 121 → 122 | 0.936 | 1.027 |
| [留出 Pi](results/fusion-test.csv) 的 swe | 21/21 | 441 → 441 | 0.995 | 0.995 |
| 留出 Pi 的 fusion | 19/21 | 364 → 349 | 1.035 | 0.998 |
| [留出变换](results/fusion-edit.csv) 的 swe | 22/22 | 347 → 323 | 1.084 | 1.043 |
| 留出变换的 fusion | 22/22 | 347 → 321 | 1.088 | 1.045 |
| 留出变换的 tail | 22/22 | 347 → 321 | 1.081 | 1.041 |

- 开发 CSV 另含 7 个训练用合成案例，作为回归单列，未计入 15 条 Pi。pool、tree 的相同子集不同，不能按这些比值直接排位。tail 在开发 Pi 手动省略了 4 轮神经起草，在留出变换省略 10 轮，没看到稳定的时间优势。
- 留出 Pi 的 19 条等输出请求有 1,580 个首 token 之后的生成 token，解码从 7.057 秒降到 6.819 秒，约 224 → 232 token/s。整请求从 26.885 秒变成 26.942 秒。全部 21 条的请求总时长从 30.826 秒变成 30.850 秒。两条分叉均到达 192 token 上限，不能判断任务成败。这批输入上一版 swe 没有切换。fusion 选择了 72 次，其中 patch 35、Python 10、工具 3、Shell 8、read 16。
- 22 个受控变换中各版严格答案均为 16/22，最主要的 3 个 JSON 错例恰好也有明显加速。只计输出一致且正确的 16 条，fusion 解码为 1.067×，整请求 1.032×。其中 4 个跨模块 Python 改名都正确，62 → 60 轮。3 个混合同名 TypeScript 改名均正确，99 → 98 轮。相同 token 并不保证正确。
- [换 v5 的同权重对照](results/fusion-v5.csv)中，在 v5 自己的 stock 上再加路由，20/21 等输出，373 → 359 轮，解码 1.027×，整请求 1.009×。
- [同时换草稿与路由](results/fusion-weights.csv)以原版 stock 为参照。21 条中 14 条相同，只有原版总输出的 816/1,983。154 → 119 轮，解码 3.040 → 2.393 秒，为 1.271×。请求 17.338 → 16.768 秒，为 1.034×。把四种组合都限制到相同的 13 条，原版 stock、原版 fusion、v5 stock、v5 fusion 分别用 129、117、106、99 轮。主要贡献来自神经草稿。跨进程复测顺序和机器温度也会影响毫秒数。

### 首轮优势是否能迁移

在查看上述 21 条的结果后，发现其中三个首轮请求的四种配置输出完全一致。原版 stock 37 轮，v5 加 fusion 21 轮，解码 734 → 418 ms。这三个请求均来自同一 Pi 修复任务族，首个动作很相似。

据此追加反证。保留同一 Pi 系统消息和工具 schema，把用户输入换成 [五道固定版本 Terminal-Bench 题](bench/tasks.txt) 的原始指令。只看首次响应，最多 192 token，每题两次顺序对调，不执行工具。[原版](results/fusion-first.csv)、[v5](results/fusion-first-v5.csv) 与 [跨权重配对](results/fusion-first-weights.csv) 显示，原版 stock 和 v5 加 fusion 只有两道题在两次试验中逐 token 相同，合计 4/10 对。这四对从 84 轮降至 82 轮，解码反而从 1.728 秒升到 1.761 秒。其余三题输出分叉。不同进程存在温度、频率和运行顺序影响。没有足够证据支持普遍的首轮提速。

### G · 裸 Pi 与整题

以下计时范围从启动 Pi 到其退出。模型服务已启动，容器准备和评分不计入。Pi 运行在本机的独立 Colima 容器，使用原生工具。保留对话缓存，任务之间隔离。先让 Pi 结束，再提供隐藏测试或题目原版测试。原始 token 审计保持预跑，和逐轮正文、参数、工具行为一并核对。相同题目的重复测量不增加独立题目数。

| 原版 DFlash2 下的题目 | stock 平均秒 | fusion 平均秒 | 质量与路径 |
|---|---:|---:|---|
| [TypeScript 只迁移调用方](results/fusion-handoff.csv) | 3.129 | 3.046 | 回归题，交错两轮。结果都正确，每次 4 次工具操作、416 token，输出一致。80 → 71 轮，解码 1.667 → 1.513 秒 |
| [新 Python 作用域改名](results/fusion-live.csv) | 2.386 | 2.229 | 两轮均未通过，293 → 299 token，工具参数不同。不能算成功提速 |
| [新 TypeScript 跨文件改名](results/fusion-live.csv) | 3.393 | 3.401 | 两轮均通过，工具参数相同，输出 token 不同。89 → 90 轮 |
| [Terminal-Bench 日志统计](results/fusion-terminal.csv) | 6.061 | 6.105 | 两轮均 2/2，943 → 938 token，170 → 168 轮。swe 用 5.962 秒，ar 用 15.296 秒 |
| [Terminal-Bench 数据合并](results/fusion-merge.csv) | 30.893 | 23.270 | 单次均 3/3，12 → 11 次请求，14 → 13 次工具操作，4,947 → 4,069 token，1,106 → 826 轮。ar 用 72.725 秒，只过 2/3 |

[追加诊断](results/fusion-diagnose.csv)保留原来的严格文件测试。Python 有同名参数、同名对象方法和回调注册。原版、上一版 swe 和 fusion 的输出语法树都和目标不同，差异超出空白；没有据此认定每一处都导致语义错误。CPU 生成器的单测可以精确产生目标，目标模型仍能拒绝正确草稿。新 TypeScript 题里编译器候选就绪一次，fusion 没选到编译器，swe 选到 3 次。调用方回归题里编译器则两次都被选中，首次准备 177.8 ms、热启动 6.8 ms。要区分能正确生成候选、被选择和成功省轮这三件事。

日志题对 ar 的整题比值约 2.51×，对 stock 慢 0.73%。数据合并任务中 fusion 完成时间只有 stock 的 75.3%，两次走了不同路径。单次节省 7.62 秒，不能把 1.33× 全部归因于解码。ar 的冲突报告值测试未过，不能作为等质量的速度基线。使用的是本地缓存的两道题和原版测试，未运行全量 Terminal-Bench。

[v5 日志题](results/fusion-terminal-v5.csv)两轮都过 2/2。同一 v5 草稿下，未接路由平均 6.773 秒，接入后 6.555 秒。[v5 数据合并](results/fusion-merge-v5.csv)先跑 fusion 再跑 stock，均过 3/3。分别用 33.483 和 33.573 秒。两道题都发生输出分叉。跨权重比较的温度和顺序没有完全配平，后期 v5 合并题还与 CPU 检查有过短暂重叠。结论限于没有观察到稳定的整题收益。

## 复现

先按 [README](README.md#本机复现) 安装固定版本的权重和 Splash。下列命令在私有仓库根目录运行。本机已设置 v5 的本地权重链接，其他机器若要用 v5 请先按 [JOINT.md](JOINT.md#集群上的秩-64-实验) 生成并指定草稿目录。两种启动方式都沿用用户当前工作目录。首次启动检查补丁和编译产物。

```bash
ENVDRAFT_MODE=fusion ~/Developer/envdraft/pi-local
ENVDRAFT_MODE=fusion-v5 ~/Developer/envdraft/pi-local
```

只要已提交的特征就能重训和复核，不用下载私人轨迹。导出结果应与提交版本逐字节相同。下面的 .local 是本地私有目录，仓库根目录中执行。

```bash
uu-mkdir -p .local
.venv/bin/python -m router.fit_cycle --labels results/cycle-labels.json --metrics .local/check.csv --out .local/check.inc
diff -q native/Fusion.inc .local/check.inc
diff -q results/cycle.csv .local/check.csv
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m bench.fusion_summary results/fusion-{dev,test,edit,v5,first,first-v5}.csv --save .local/summary.csv
diff -q results/fusion-summary.csv .local/summary.csv
```

需要原始 Pi 轨迹或本机推理的部分按下列顺序运行。Pi5、Pi6 的采集和标注见 [JOINT.md](JOINT.md#复现实验)。原始请求、任务结果、模型权重均留在本机。bench.draft_comparison 还用到之前各版草稿的私有结果。输出目录、测量 ID 和 CSV 请为每次运行选新名字，避免复用缓存和覆盖旧实验。下面用 run2 举例。已存在 .local/ftrain 时跳过采集。每次运行引擎必须独占 18381 和 18382。

```bash
export SPLASH=/tmp/research/speculative-m3/repos/splash
.venv/bin/python scripts/patch.py "$SPLASH"
make -C "$SPLASH" -j4 all
.venv/bin/python -m bench.editlab --out .local/editlab-run2.csv
.venv/bin/python -m bench.toolslab --out .local/toolslab-run2.csv
.venv/bin/python -m bench.retrievelab --out .local/retrieval-run2.csv
.venv/bin/python -m bench.shared_bank --out .local/shared-run2.csv
.venv/bin/python -m bench.fusion_cpu --out .local/overhead-run2.csv
.venv/bin/python -m bench.draft_comparison --out .local/drafts-run2.csv
.venv/bin/python -m bench.fusion_capture .local/ftrain
.venv/bin/python -m router.fit_cycle .local/pi5 .local/pi6 .local/ftrain --out .local/extended.inc --metrics .local/extended.csv
.venv/bin/python -m bench.integrated --id devrun2 --split dev --modes stock fusion pool static tail shared stack tree --save .local/dev-run2.csv
.venv/bin/python -m bench.integrated --id testrun2 --split test --modes stock swe fusion --save .local/test-run2.csv
.venv/bin/python -m bench.integrated --id editrun2 --split edit --modes stock swe fusion tail --save .local/edit-run2.csv
.venv/bin/python -m bench.integrated --id firstrun2 --split first --modes stock fusion --rounds 2 --save .local/first-run2.csv
draft="$PWD/.local/Qwen4-35B-A3B-DFlash2-v5"
ENVDRAFT_DRAFT="$draft" .venv/bin/python -m bench.integrated --id tunedrun2 --split test --modes stock fusion --save .local/tuned-run2.csv
ENVDRAFT_DRAFT="$draft" .venv/bin/python -m bench.integrated --id firsttunedrun2 --split first --modes stock fusion --rounds 2 --save .local/first-tuned-run2.csv
.venv/bin/python -m bench.fusion_weights .local/testrun2 .local/tunedrun2 --save .local/weights-run2.csv
.venv/bin/python -m bench.fusion_weights .local/firstrun2 .local/firsttunedrun2 --save .local/first-weights-run2.csv
```

裸 Pi 依赖 [本地容器和评分环境](README.md#裸-pi-与-terminal-bench)。下列入口自行启动网关和模型。不要同时手动开服务。归档的 fusion-live.csv 是第一次实测，其后增加了语法树诊断和就绪字段，fusion-diagnose.csv 包含这些新字段。

```bash
colima start --profile envdraft --activate=false
.venv/bin/python -m bench.swe_live .local/handoffrun2 --rounds 2 --fresh --mode fusion
.venv/bin/python -m bench.fusion_live --id liverun2 --modes stock fusion --repeat 2 --save .local/live-run2.csv
.venv/bin/python -m bench.fusion_live --id diagrun2 --modes stock swe fusion --repeat 1 --save .local/diag-run2.csv
.venv/bin/python -m bench.fusion_terminal --id logrun2 --rounds 2 --modes stock swe fusion ar --save .local/log-run2.csv
.venv/bin/python -m bench.fusion_terminal --id mergerun2 --tasks multi-source-data-merger --rounds 1 --modes stock fusion ar --save .local/merge-run2.csv
ENVDRAFT_DRAFT="$draft" .venv/bin/python -m bench.fusion_terminal --id tunedlogrun2 --rounds 2 --modes stock fusion --save .local/log-v5-run2.csv
ENVDRAFT_DRAFT="$draft" .venv/bin/python -m bench.fusion_terminal --id tunedmergerun2 --tasks multi-source-data-merger --rounds 1 --modes fusion stock --save .local/merge-v5-run2.csv
```

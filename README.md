# EnvDraft

在 M3 Max 上给 Qwen4 35B-A3B 加速。当前实验只改 Splash 的投机解码，保留目标权重、目标验证和 Pi 的工具行为。最新的[五层联合训练](JOINT.md)用裸 Pi 的多轮工具轨迹训练草稿，并在 M3 Max 上测量整题耗时。此前的 [DFlash2 末层微调](TRAIN.md) 比较了三组草稿权重、同位置接受量与裸 Pi 任务耗时。[全候选构树实测与速度预估](DIRECT.md) 对比了学习构树和长匹配扩宽策略。另见 [M3 Max 专家调度和 DFlash2 选树实验](VERIFY.md) 和 [验证宽度、耗时和输出一致性](SPEED.md)。之前的 [候选来源实验](RESULTS.md) 和 [Terminal-Bench 结果](results/terminal.csv) 仍可查阅。

## 本机直接使用

已安装下面的依赖和模型后，可以从任意工作目录启动本机的 Pi。当前工作目录是工具操作的位置，按实际需要选择。默认走 stock，输出贪心，关闭 thinking。交互式调用启用原版工具，调试时可以传 `--no-tools`。可通过 `ENVDRAFT_MODE` 切换策略，`ENVDRAFT_SEED=42` 启用采样。临时配置与本地模型进程随 Pi 退出回收，不改变已有 Pi 配置。单机独占端口 18381 和 18382。此入口不开启基准的原始请求录制。

```bash
~/Developer/envdraft/pi-local
ENVDRAFT_MODE=heavy ~/Developer/envdraft/pi-local
ENVDRAFT_MODE=reuse ~/Developer/envdraft/pi-local
ENVDRAFT_MODE=auto ~/Developer/envdraft/pi-local
ENVDRAFT_MODE=hybrid ~/Developer/envdraft/pi-local --no-tools -p '只回答 2+3 的结果'
```

`reuse` 只在输入中有经过连续验证的长匹配时扩宽。18 个请求中有 17 个和 `heavy` 的完整输出一致。

`direct` 在没有上下文匹配时用小网络直接分配七个验证位置。`directwide` 再对长匹配启用扩宽策略。这两个实验选项会改变部分生成路径，见 [实测和限制](DIRECT.md)。

`heavy` 启用先算多行专家的调度，保留原有选树策略。`auto` 在启动时选用上游的自适应验证策略，`auto-heavy` 额外启用专家调度。其余模式在 `--verify-rows all` 下运行。

当默认的临时 Splash 检出已被系统清理，启动器会重新获取固定源码并编译。初次运行还需完整安装说明中的本机环境与模型。当前实现只适合串行本地实验。

在本机用独立的微调草稿启动，用绝对路径指定权重。未设置时仍加载上游草稿模型。生成权重的方法和适用范围见 [训练复现](TRAIN.md#复现)。

```bash
ENVDRAFT_DRAFT="$HOME/Developer/envdraft/.local/Qwen4-35B-A3B-DFlash2-of-v3" ~/Developer/envdraft/pi-local
```

## 直接测解码速度

下面的脚本独占本机 18381 和 18382 端口，启动与关闭引擎。执行前需按下文完成编译，选择新的输出名。它只向本地接口发送推理请求，不执行生成的工具调用。

```bash
export SPLASH=/tmp/research/speculative-m3/repos/splash
.venv/bin/python -m bench.speed --cold --cases python ts rust zh --modes stock width hybrid --rounds 2 --out .local/general.jsonl
.venv/bin/python -m bench.speed_report .local/general.jsonl
.venv/bin/python -m bench.speed --cold --cases edit --limit 1280 --modes stock width hybrid --rounds 3 --out .local/edit.jsonl
.venv/bin/python -m bench.speed --cold --cases edit --limit 1280 --profile auto --modes stock --rounds 3 --out .local/auto.jsonl
.venv/bin/python -m bench.speed_report .local/edit.jsonl .local/auto.jsonl --baseline width --out .local/edit.csv
```

`edit` 要求完整输出仓库的 `router/bank.py`，仅修改一行预算。脚本逐字符检查文件，只忽略末尾换行。还可以传入本地录制的 `任务标签@请求序号`，序号从零开始。原始会话留在本机。验证宽度可作为数字传入，例如 `--modes stock 4 6 7 10 12 16`。不加 `--cold` 会先预热该输入，再复用对应缓存。比较时各组的输入、生成预算和缓存命中量应当一致。

`hybrid` 只对单路、贪心、无约束的普通解码生效。它与 `width` 共用选择宽度的学习树。选中 16 行且存在完整候选时，直接交给目标模型验证，省去这轮神经起草。如果还有足够的后续候选，就省去预跑下一轮草稿。只要验证没有全部通过，按目标模型给出的下一个 token 继续解码。更改验证布局仍可能让浮点运算的结果分叉，默认保留 `stock`。

## 其他候选来源和对照组

每一轮，Splash 已经有一条来自当前前缀的复制候选。另一个索引只收当前请求中已经可见的消息，保存原文、JSON 转义、去缩进、heredoc 正文和可推导的 TypeScript 变换。使用 Pi 的 read 结果和已经出现的单处 edit 映射，在内存 TypeScript Language Service 中寻找符号引用。它不读取用户目录，不运行模型生成的代码。没有完整依赖图时语义候选可能错误。所有替换均走原生验证器。

在最近三个 token 命中额外索引时，第一棵回归树使用原有匹配长度、可用候选长度、已生成位置和三元组桶大小预测继续搜索可能多匹配几个 token。第二棵树看到扩展匹配的长度、来源类型与候选重合度后预测相对原有候选的净匹配增量。树由 Python 训练并导出 C++。没有手工指定“读文件时只能复制”。第一版的两棵树只控制额外后缀搜索和替换，是否保留神经草稿仍由 Splash 原有选择器判断。生成替代视图、可能的 TS 查询、分词和建索引的开销目前都在门控之前。模型没有学习硬件时间或使用目标隐藏态。

| 模式 | 同一份 4-bit 目标权重，单并发 |
| --- | --- |
| ar | 每轮一行，不运行神经起草或复制，保留 Splash 的草稿 KV 维护 |
| neural | 不用 prompt lookup，保留 DFlash2 和引擎固有的强制语法逻辑 |
| stock | 上游 DFlash2 与现有 lookup 策略，保留本实验公共的计数逻辑 |
| heavy | 先运行共享专家和三行以上的专家，再运行一到两行的专家 |
| light | 先运行一到两行的专家，作反向对照 |
| tiers | 先运行共享专家和三行以上专家，再双行、单行 |
| tree | 用学习到的节点分数在 GPU 选出七个父子相连的候选，仍由目标验证 |
| widthheavy | 在 width 基础上对最多八行的验证步骤启用 heavy |
| direct | 在 heavy 基础上用小网络从每层 16 个候选直接构树 |
| directwide | 在 direct 基础上对上下文长匹配启用 width |
| sustain | 在 heavy 基础上，连续两次完整命中、前缀至少 32 个 token 且后续候选充足时直接验证 16 行 |
| reuse | 只允许 sustain 从传入提示中扩宽，排除本次回复的自匹配 |
| longer | 增加整个候选库，只在后缀严格更长时替换 |
| learned | 相同候选库，用两棵学习树选择 |
| length32 | 原有候选可延展到 15 个 token 且已匹配至少 32 个时，尝试 16 行验证 |
| width | 使用另一棵树估计第 9 到 16 行的额外匹配量，超过 5 才扩到 16 行 |
| fast | 连续两轮的候选全收，且前缀匹配至少 24 个 token，才直接验证长候选 |
| guarded | 在 fast 的基础上等待至少 64 个 token 的前缀匹配 |
| hybrid | 用 width 的预测来决定何时直接验证长候选 |

以上五种选宽策略只用已有前缀查找，不支付额外分词或 TypeScript 成本。它们需要以 `WIDE=1` 启动引擎。树的输入包括匹配长度、来源距离、当前生成位置、历史长度、候选起点在输入还是输出、候选内部 token 变化和相对输入边界的距离。学习目标是下一段的匹配量，无法直接预测延迟。将长复制与原版默认的 `VERIFY=auto` 分开对照，后者本来就能依据硬件成本和历史接受率改变验证宽度。

原版策略和逐 token 对照使用同一二进制。单行对照不代表独立 MLX、llama.cpp 或 BF16 模型的最快实现。主实验用 `--verify-rows all`，通常每轮 8 行。本次锁定的上游版本在该设置下关闭自动行数校准和接受率更新。相同输入可能因不同验证行数引起数值分叉。

## 本机复现

使用 Apple Silicon、Xcode Metal Toolchain、Python 3.13、uv、Node/npm、Git。模型文件与派生原始记录都在忽略的 .local 内。权重可能超过 32 GB。数据集和模型 revision 仅用于复现本实验。允许新数据与新模型，另存版本和结果即可。

```bash
mkdir -p .local
uv venv --python 3.13
uv pip install -r requirements.txt
npm ci --ignore-scripts
.venv/bin/python scripts/weights.py
export SPLASH=/tmp/research/speculative-m3/repos/splash
# 在新机器上获取底座。已有对应检出时跳过 clone。
git clone --depth 1 https://github.com/incoai/splash "$SPLASH"
git -C "$SPLASH" fetch --depth 1 origin 9b9c018a3c98277a1c245917b24a96858ec18f5a
git -C "$SPLASH" checkout --detach FETCH_HEAD
.venv/bin/python scripts/patch.py "$SPLASH"
make -C "$SPLASH" -j8 all install-environment
.venv/bin/python -m unittest discover -s tests
xcrun clang++ -std=c++20 -Wall -Wextra -Werror tests/adapter.cpp -o .local/test-native
.local/test-native .local/test.bin
scripts/serve.sh
```

网关跟引擎在本机运行。在另一个终端执行下面命令。按请求传送候选的文件适配器只适用于独占的本地串行基准。不能供多人共用，不要并发向不同网关或原生端口发请求。网关只绑定 loopback。只有需要重放的公开或自建输入才启用 --capture，它会在本机保存完整请求。所有原始数据、工具参数、任务答案和凭据都不应提交。

```bash
.venv/bin/python -m router.gateway --capture
# 另一个终端
.venv/bin/python bench/smoke.py
```

训练复现使用 [OpenFrontier](https://huggingface.co/datasets/aimar00/OpenFrontier-10K/tree/a130bc6298412a468154910823a5adf918837b6a) 的主集。基于 prompt 摘要分组，使用指定领域按 md5 排序的前 640 行中的训练组，第一轮开发集只用于调整样本权重。正式离线评估从后 640 行取未见过的组。对自然回答和基于已有文本生成的换壳、缩进对照分开报告。训练中没有使用 Terminal-Bench 轨迹、测试或答案。重训会改写 Policy.inc，需要重新打补丁、编译并重启。

```bash
curl -fL https://huggingface.co/datasets/aimar00/OpenFrontier-10K/resolve/a130bc6298412a468154910823a5adf918837b6a/data/default/train-00000-of-00001.parquet -o .local/of.parquet
.venv/bin/python router/train.py .local/of.parquet .local/Qwen4-35B-A3B-4bit/tokenizer.json
```

## 裸 Pi 与 Terminal-Bench

使用 Harbor 0.28.0 客户端下载 terminal-bench/terminal-bench-2 官方包的四个任务。新增的多源数据合并题按[五层训练复现步骤](JOINT.md#复现实验)单独构建。任务哈希在 bench/tasks.txt，构建任务原始 Dockerfile，再加入 Linux arm64 版 Pi 1.11.0 和 Node。使用这个独立 Colima profile，无需共享个人主目录。容器可联网，不挂入任何模型目录或 API 密钥。没有自定义 Pi 工具、插件、项目上下文、skills 或 MCP。模型在 Mac Metal 运行，Pi 及工具运行在本地任务容器。不是官方榜单提交。

```bash
uv tool install harbor==0.28.0
"$(uv tool dir)/harbor/bin/python" bench/fetch.py cancel-async-tasks log-summary-date-ranges regex-log polyglot-c-py
colima start --profile envdraft --cpu 5 --memory 9 --disk 65 --vm-type vz --activate=false --mount "$PWD/.local:ro"
npm install --prefix .local/pi --os=linux --cpu=arm64 --libc=glibc --force --no-audit --no-fund --ignore-scripts @earendil-works/pi-coding-agent@1.11.0 node-linux-arm64@24.24.0
uv pip install --target .local/pytest --python-platform aarch64-unknown-linux-gnu --python-version 3.13 pytest==8.4.1 pytest-json-ctrf==0.3.5
uv python install --install-dir .local/standalone --no-bin cpython-3.13.18-linux-aarch64-gnu
bash bench/images.sh
.venv/bin/python bench/run.py log-summary-date-ranges --id demo --modes learned longer stock ar
.venv/bin/python bench/report.py --ids demo --out .local/demo.csv
```

每次实验都要使用新 ID，以免复制先前的缓存。每个任务和每个策略独立一份 KV cache salt，题内连续请求可以复用。采样版网关使用 `--seed 42 --port 18383`，运行命令前加 `ENVDRAFT_PORT=18383`。温度 1.0、top-k 20、top-p 0.95，均来自本地 generation_config.json。不要与贪心组混合求平均。

计时从启动容器中的 Pi 命令到退出，包含请求、工具、网关和模型准备时间，排除镜像创建、容器启动和评分。Pi 退出后才加入任务原有测试。使用相同 Python 与 pytest 依赖离线执行 test_outputs.py，保留 cancel 任务 test.py 的复制步骤。Ubuntu 任务在评分时加入独立 Python，替代联网安装。参见 bench/run.py 的完整评分命令。测试未完成、未正常退出和不通过必须分开报告。

## 额外候选到底有多少空间

先用以下命令编译两个离线工具。它们直接链接上游 LookupIndex。配置与代码严格对应本次实验，原始消息和大模型文件不用上传。

```bash
scripts/offline.sh
.venv/bin/python -m bench.actions --ids demo --out .local/actions-demo.csv
"$SPLASH/.venv/bin/python" -m bench.margin log-summary-date-ranges-ar-demo --output .local/margin-demo.csv
.venv/bin/python -m router.width .local/of.parquet .local/Qwen4-35B-A3B-4bit/tokenizer.json
```

actions 以 Pi 的一次生成归类，整轮 token 包括附带说明。正文在分词前解析为原始命令或文件内容，按前一条已知历史中连续至少 8 个相同 token 的区间取并集。来源拆分为已生成的消息与工具回传，两列可重叠。多工具调用、最终答案和压缩请求不参与正文统计。

margin 使用相邻请求重建工具回合，要求先前消息一致，聊天模板渲染的输入与输出 token 数也要与运行时相等。末尾去掉模板添加的换行。该核对不能证明 token ID 逐一相同。每次只向原生查找器喂入本位置之前可见的 token。按每个位置统计 stock、longer 和 learned 的后续匹配长度之和。oracle 假定知道现有复制候选和附加索引的最长后缀候选中哪个更好。7 和 15 分别表示最多可草拟几个 token。位置重叠，数值不可解释为节省的实际 token 或时间。DFlash2 不参与这项离线比较。

第一版 Python 训练时仅用最近 16 个命中近似原生查找，也遗漏输入末尾的一个位置，特征长度按 7 截断。部分转义样本的来源标签与实装不同。迭代时保留这版权重，以便重现实测。第二版宽度模型直接使用原生查找与部署时相同的特征代码。它按提示摘要划分训练和留出组，在自然回答、合成逐行修改和 heredoc 复制上分别评估。Terminal-Bench 仍只用于评估。

## 观察与复核

```bash
.venv/bin/python -m bench.replay log-summary-date-ranges-ar-demo --out demo --limit 256
.venv/bin/python bench/report.py --replay .local/demo.jsonl
.venv/bin/python -m bench.workloads --runs 1 --out stress
.venv/bin/python bench/report.py --replay .local/stress.jsonl
```

重放只发送已记录的请求，不执行工具。每条独立冷 KV，轮换策略顺序。只核对可见文本与工具参数摘要及 token 数，不声称逐 token 完全等同。stress 是设计出来的复制、转义、重命名和自由生成场景，不能当实战平均值。

相关实现与对照包括 [Splash](https://github.com/incoai/splash/tree/9b9c018a3c98277a1c245917b24a96858ec18f5a)、[Cursor](https://cursor.com/blog/instant-apply)、[SpecRouter](https://arxiv.org/abs/2612.00644v1)、[AgSpec](https://arxiv.org/abs/2610.01108v2)、[DraftBridge](https://arxiv.org/abs/2612.23924v1)。本实验没有复现 SpecRouter 的隐藏状态或硬件校准模型。

## 同一批真实请求，比较验证宽度

关闭原来的引擎，保留端口 18382 的贪心网关。为新一轮选择没有用过的实验 ID。以下脚本会先后启动和关闭两个本地引擎，先使用可扩宽的 all 配置，再使用上游 auto。每个引擎启动后先预热一次。模式的请求顺序在同一实例内轮换，auto 独立运行时不能交错。不要在引擎启动期间使用其他客户端。

```bash
.venv/bin/python -m bench.width_pair log-summary-date-ranges-ar-demo --id demo --limit 256
# 独立启动含宽度路由的引擎，再开另一个终端运行 Pi
WIDE=1 scripts/serve.sh
.venv/bin/python bench/run.py regex-log polyglot-c-py --id p3 --modes ar stock learned width
.venv/bin/python bench/report.py --ids p1 p2 p3
.venv/bin/python -m bench.actions --ids p1 p2 p3
.venv/bin/python -m bench.phases --ids p1 p2 p3
.venv/bin/python -m bench.loops --ids p1 p2 p3
.venv/bin/python scripts/plot.py
```

用 `bench.phases` 将完成的实验按 Pi 事件分解为普通生成、生成摘要和摘要之后的第一轮。逐个检查输出长度。如果有重试、取消或日志丢失导致无法一一对齐，脚本停止以免混淆阶段。用 `bench.compare` 从本机 JSONL 生成不带内容的 CSV。其 matched 列要求同一位置各组的输出 token 数，以及可见文本和工具参数拼接后的摘要相等。执行次数较少，不能用来声明稳定提升。

## 检查采样轨迹的第一次分叉

在使用相同 seed 的两条已录制轨迹上，先重建 Qwen4 实际输入并对照每条推理日志的输入长度。随后对首次分叉位置的单条 stock 输入做多次独立冷重放。仅后一步需要正在运行的 all 引擎和以 `--seed 42 --port 18383` 启动的网关。它没有还原之前的缓存或重新运行整题。

```bash
"$SPLASH/.venv/bin/python" -m bench.first_change cancel-async-tasks-stock-p2 cancel-async-tasks-learned-p2
.venv/bin/python -m bench.branch cancel-async-tasks-stock-p2 cancel-async-tasks-learned-p2 --output .local/branch-repeat.csv
```

## 本次重放与受控变换

```bash
.venv/bin/python -m bench.compare .local/replay1.jsonl --out .local/replay-repeat.csv
.venv/bin/python -m bench.pairs .local/allw1.jsonl .local/autow1.jsonl --out .local/paired.csv
.venv/bin/python -m bench.targets --runs 4 --out .local/targets-repeat.csv
```

pairs 给出 stock 总解码时间除以对照组总解码时间、单请求比值的中位数以及含预填充的总时间比。全部输入都保留，另列输出长度和可见摘要一致的子集。输入由同一个请求对象复制给各组。targets 在第一次重命名示例返回过短的情况下额外提供一次用户指令和完整文件，要求输出所有行。该实验使用人为构造的四份新数据，每个场景交替调换 longer 与 learned 的顺序，分别报告缓存和未缓存的成本。两个场景都用代码检查输出是否满足精确要求。均不执行生成的代码。


`bench.loops` 只比较已完成工具调用的名称、参数、完整返回对象和错误标记。它寻找连续重复的整段操作，报告最长的完整重复区间，长度相同时取周期较短的那一个。block_turn_tokens 是这些操作所在的助手回合输出量，包含说明和首次执行。内容相同的写入仍可能有文件副作用，重复读取也可能用于轮询，因此这个计数不能证明可以安全跳过动作。代码只记录观察，不干预 Pi。

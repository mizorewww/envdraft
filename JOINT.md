# 用裸 Pi 的多轮轨迹训练 DFlash2

2026-12-26 · M3 Max 128 GB · [Qwen4-35B-A3B 4-bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209) · [DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe) · [Splash](https://github.com/incoai/splash/tree/9b9c018a3c98277a1c245917b24a96858ec18f5a) · Pi 1.11.0

这轮关注工具返回后，草稿能否一次多猜对几个 token，减少大模型验证的次数。保留原版为默认值。两次原生复测中，7 个能逐 token 配对的不同输出都合计少用了 11 轮验证，另外 7 个不同输出无法做等量对比。完整任务还不能证明有稳定加速。

## 数据如何产生

[采集](tuning/rollout.py)让没有额外插件的 Pi 在新容器里运行工具。题目来自[20 个自写 Python 维护项目](tuning/projects.py)。每题有一份能复现问题的公开测试。Pi 退出后才给容器加入额外断言。训练和测量均使用单并发、贪心、关闭 thinking。没有拿 Terminal-Bench 的问题、输出或评分做训练。项目划分在采集前确定，所有轮次跟随项目。原始对话、工具结果、激活和权重放在忽略目录。

| v4 的[项目划分](results/joint-tasks.csv) | 项目通过数 | 模型请求 | 工具返回后的请求 | 工具调用 | 生成 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 14/14 | 87 | 73 | 85 | 7,208 |
| 验证 | 2/3 | 15 | 12 | 15 | 1,094 |
| 测试 | 3/3 | 21 | 18 | 21 | 2,193 |

v4b 让相同 14 个训练项目再跑一遍，要求 Pi 自己写回归测试、展示失败、修复、复测。[9 次完整通过，5 次在 65 秒超时](results/joint-augmented.csv)。只加入完整的 70 个请求，其中 61 个在工具返回后，合计 11,932 个新 token。未按测试分数筛选完整轨迹。新增的完整轨迹来自能及时完成的项目，存在选择偏差。生成内容由基模负责，没有添加重复检测或改变 Pi 的指令执行策略。

## 怎么训练

仅在显式打开采集时，[Splash 补丁](scripts/patch.py)关闭预跑，保存每次起草前的 8×2048 输入、五层已提交的 KV 增量和原版输出。[读取器](tuning/contexts.py)校验序列摘要、每步锚点、缓存长度和位置，按请求重建最多 2,047 个历史位置。当前块用因果遮罩，后续 token 只用于监督和条件分数里的前一项真值。完整块最多给出七个标签，相邻块监督范围可能交叠。

[MLX 复现](tuning/stack.py)包含五层的注意力、旋转位置编码、两处动态卷积和 MLP。[低秩更新](tuning/network.py)覆盖每层 Q、O、gate、up、down 和两处卷积核投影，另训卷积系数和归一化增益。固定目标模型、草稿的历史 K/V 相关权重、候选选择器和词表头。用记录的原版隐藏状态加两次前向之差，减少训练与原生引擎之间的数值偏差。导出时合并进 BF16 权重，校验改动的 61 个张量，没有新增推理分支。

沿用[末层实验](TRAIN.md)的 v2 损失。全词表交叉熵权重 0.25，候选池内条件交叉熵权重 0.65，再减 0.25 倍的期望连续命中数。每组 64 个权重模拟 4-bit 量化，反向用直通梯度。两次本机训练都从原版开始，秩 8、1,620,608 个可训练参数、批量 24、3 轮、峰值学习率 0.00045、种子 318。检查点按验证集工具返回后同位置重建的保留数选择，剔除与训练集整条输出相同的请求。

| 本机训练 | 有标签步骤 | 最佳步 / 总步 | 验证保留数，134 步 | 初始化校验的最大相对隐藏状态误差 |
| --- | ---: | ---: | ---: | ---: |
| [v4](results/joint-training.json) | 1,572 | 198 / 198 | 621 → 654 | 2.71% |
| [v4b](results/joint-training-v4b.json) | 4,220 | 352 / 528 | 621 → 647 | 2.55% |

## 相同起点的离线回放

[重新构树](tuning/assess.py)时，两版从同一个位置出发。只取完整八行、无查找候选的神经起草步骤，保留数含锚点。每个分组剔除与训练或验证中完整回复相同的请求。单次保留数的上升不会按比例转化为实际速度，在线每次命中会改变下一步的起点。

| 分组 | 请求 / 步骤 | 原生记录 | MLX 原版 | [v4](results/joint-v4.csv) | [v4b](results/joint-v4b.csv) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 留出项目，工具后 | 11 / 244 | 1,031 | 1,031 | 1,079 (+4.66%) | 1,084 (+5.14%) |
| Terminal-Bench 首次请求 | 4 / 107 | 466 | 466 | 493 | 492 |
| Terminal-Bench 工具后 | 12 / 414 | 1,866 | 1,868 | 1,908 (+2.14%) | 1,907 (+2.09%) |
| 普通生成 | 4 / 455 | 1,716 | 1,720 | 1,721 | 1,708 |

18 条外部工具后请求有 6 条缺少合格的神经起草步骤，仍参加原生测速。12 条入表请求中，v4 在 regex-log 多保留 21 个，cancel-async-tasks 多 13 个，log-summary-date-ranges 多 6 个。这些请求只来自三道题，多次实验复用，不能当作 12 个独立任务。在[上次](TRAIN.md)的 8 个 Pi 请求上原版为 1,332，v4 为 1,359，v4b 为 1,362。普通生成里 v4b 退步。

## 原生引擎测速

测速恢复预跑，关闭训练采集。每个请求冷缓存，最多 512 个 token，先测哪一版在请求之间交替。吞吐用总输出 token 减去每条预填充给出的首个 token，再除以总解码时间。匹配要求完整 token ID 长度和 SHA-256 均相同。两次复测固定使用第一轮的原版输出去重，保留每组第一次出现的请求。两轮每个版本各自的输出、长度、周期数均可复现。

| 工具后请求 | 解码 tok/s 原版 → v4 | 验证轮数 | 逐 token 一致数 | 一致子集的整请求加速比 |
| --- | ---: | ---: | ---: | ---: |
| [第一轮](results/joint-speed.csv) 全部 | 254.32 → 268.91 | 1,000 → 989 | 11/18 | 1.052× |
| 第一轮去重 | 232.38 → 247.77 | 771 → 760 | 7/14 | 1.044× |
| 第一轮去重且输出相同 | 245.39 → 264.89 | 324 → 313 | 7/7 | 1.044× |
| [反序复测](results/joint-reverse.csv) 全部 | 289.84 → 300.47 | 1,000 → 989 | 11/18 | 1.003× |
| 反序复测去重 | 264.34 → 278.82 | 771 → 760 | 7/14 | 1.014× |
| 反序复测去重且输出相同 | 277.48 → 293.87 | 324 → 313 | 7/7 | 1.014× |

相同输出的 7 条里有 4 条少用验证轮数，2 条持平，1 条多用一轮。合计少 3.40%，两轮解码吞吐分别提高 7.94% 和 5.91%。原版本身的运行时间也有波动。相同输出是事后筛选的子集，不能把这个增幅外推到所有请求。首轮所有 26 条中有 12 条输出相同，验证总轮数反而从 1,677 变为 1,710。旧的 12 条混合请求吞吐从 196.99 到 202.57 tok/s，距离[理想化预测](DIRECT.md)还有差距。

7 条相同输出共计 1,873 个解码 token。每轮产出从 5.781 提高到 5.984，固定每轮耗时时相当于吞吐提高 3.51%。两轮实际平均时长从 23.56 到 22.59 ms、20.83 到 20.36 ms。时长变化也贡献了部分速度差。两次原版目标阶段均约占 GPU 计时的 93%。设备负载和树形会影响每轮时间，目前没有将二者分开。

[扩充后的 v4b](results/joint-speed-v4b.csv)使用同一批 18 个工具后请求。对照 306.33、v4b 308.24 tok/s，验证轮数从 1,000 增至 1,051，输出有 9 条相同。按第一轮原版输出去重后的 14 条从 282.09 到 283.63 tok/s，验证轮数 771 → 822。相同输出的 5 条上，240 → 231 轮，吞吐 293.27 → 313.44 tok/s。v4 与 v4b 的相同输出子集不同。如果再限制为三版输出都一致的 4 条，原版、v4、v4b 分别是 154、144、147 轮。扩充数据后没有观察到一致的额外收益。

## 裸 Pi 完成任务

计时从启动容器内的 Pi 到退出，包含预填充、工具执行、网关和模型时间，不含构建、容器启动和评分。每次都从新容器开始，任务内可以重用缓存。逐 token 对照使用同一个二进制的 ar 模式，不做草稿提议或查找，仍维护草稿 KV。因此与 ar 的差异包括整套 DFlash2 的作用，不能归功于微调。

在[三个自写留出项目](results/joint-live.csv)中，按原版、v4、v4、原版运行，两边各 6 次都通过。总耗时 35.20 → 25.84 秒，总输出 4,386 → 3,586 个 token，工具调用 42 → 36 次。最明显的是 duration，每次从 1,222 个 token 减到 814 个，工具从 8 次变为 6 次。任务路径和设备运行时间的变化都影响耗时，不能当作等量工作下的模型加速。

| [Terminal-Bench 2.0 日志汇总](results/joint-live-tb.csv) | 通过运行 | 各次耗时，秒 | 每次生成 token | 每次验证轮数 |
| --- | ---: | ---: | ---: | ---: |
| 单行 ar | 1/1 | 14.954 | 1,037 | 1,032 |
| 原版 DFlash2 | 2/2 | 7.015、6.229 | 943 | 170 |
| v4 | 2/2 | 6.604、6.464 | 949 | 172 |

该题每次都通过 2/2 项检查。v4 均值比原版少 0.088 秒，低于原版重复运行的差距，验证还多了两轮。表中的结果只属于这些题和这些运行。

### 新题的验证

[数据合并题](results/joint-merge.csv)在训练结束后加入，使用 Terminal-Bench 2.0 的 multi-source-data-merger。此前尝试构建 fix-git 时，它依赖的上游 Git 仓库返回 404，未产生该题成绩。数据合并题按原版、v4、v4b、v4b、v4、原版、ar 顺序执行。各次工具参数均有变化，无法把通过率差异归因于更换草稿。

| 版本 | 运行 | 官方检查 | 耗时，秒 | 生成 token | 验证轮数 | 解码 tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ar | mergejoint6 | 3/3 | 166.935 | 13,127 | 13,100 | 84.31 |
| 原版 | mergejoint1 | 3/3 | 27.949 | 5,278 | 1,146 | 237.15 |
| 原版 | mergejoint6 | 0/3 | 119.138 | 15,405 | 2,052 | 374.73 |
| v4 | mergejoint2 | 3/3 | 28.815 | 5,688 | 1,219 | 243.26 |
| v4 | mergejoint5 | 3/3 | 18.412 | 3,424 | 707 | 251.44 |
| v4b | mergejoint3 | 2/3 | 25.193 | 4,436 | 1,002 | 228.80 |
| v4b | mergejoint4 | 3/3 | 34.547 | 6,421 | 1,457 | 229.01 |

原版第二次达到长度上限，v4b 第一次在冲突报告里缺少 source_a。两条都保留。最高吞吐 374.73 tok/s 恰好出现在未通过的运行。即使只看两次通过的 v4，也有 2,264 个 token 的生成量差异。

## 复现实验

按 [README](README.md) 安装并构建已打补丁的 Splash、模型、容器和 Pi 环境，另装 MLX。训练文件很大，采集和测速请分开运行。在仓库根目录执行，使用新的采集目录和测量 ID。训练目录已有 last.safetensors 时从上次完成的步数恢复。

```bash
export SPLASH=/tmp/research/speculative-m3/repos/splash
colima start --profile envdraft --activate=false
.venv/bin/python -um tuning.rollout .local/pi5
.venv/bin/python -um tuning.rollout .local/pi6 --regressions
.venv/bin/python -um tuning.joint .local/pi5 .local/stack-v4
.venv/bin/python -um tuning.joint .local/pi5 .local/stack-v4b --extra .local/pi6
```

回放引用本机已有的原始 Pi 请求，私有日志没有提交。新环境可先按 README 运行单行 ar，替换对应的任务和轮次标签。两个额外的 p2 请求来自旧的采样轨迹。可以用现有的本机采集直接重测。

```bash
cases=()
for task in log-summary-date-ranges-ar-p1 regex-log-ar-p3 cancel-async-tasks-ar-p1 polyglot-c-py-ar-p3; do
    for i in 0 1 2 3 4; do cases+=("$task@$i"); done
done
cases+=(log-summary-date-ranges-ar-p2@2 log-summary-date-ranges-ar-p2@3 python ts zh rust)
ENVDRAFT_TRAIN_STACK=1 ENVDRAFT_ACTIVATIONS=1 .venv/bin/python -um bench.speed \
  --cases "${cases[@]}" --modes stock --cold --limit 512 \
  --capture .local/posthold --out .local/posthold.jsonl
v4=.local/Qwen4-35B-A3B-DFlash2-agent-v4
.venv/bin/python -um tuning.assess .local/stack-v4/best.safetensors "$v4" \
  --source .local/pi5 --external .local/posthold --out .local/check-v4.csv
.venv/bin/python -um tuning.assess .local/stack-v4b/best.safetensors "${v4}b" \
  --source .local/pi5 --extra .local/pi6 --external .local/posthold --out .local/check-v4b.csv
.venv/bin/python -um tuning.compare "$v4" .local/check-speed --cases "${cases[@]}" --limit 512
.venv/bin/python -um tuning.trials "$v4" --id retryjoint --out .local/retryjoint.csv
.venv/bin/python -m tuning.joint_report results/joint-speed.csv results/joint-reverse.csv
```

下面的命令为第二道官方题准备单独的判分依赖。模型在题目原始的 Python 3.11 环境里操作，评分时才拷入独立的 Python 3.13 和固定版本的包。

```bash
"$(uv tool dir)/harbor/bin/python" bench/fetch.py multi-source-data-merger
uv pip install --target .local/pytest-merge --python-platform aarch64-unknown-linux-gnu \
  --python-version 3.13 pytest==8.4.1 pytest-json-ctrf==0.3.5 pandas==2.3.3 pyarrow==22.0.0
bash bench/images.sh multi-source-data-merger
.venv/bin/python -um tuning.live "$v4" "${v4}b" --task multi-source-data-merger \
  --id retrymerge --out .local/retrymerge.csv
```

## 集群上的秩 64 实验

[独立 PyTorch 训练器](tuning/cuda_fit.py)使用 v4b 的训练数据，12,229,248 个可训练参数，批量 24，峰值学习率 0.00012，共 5 轮、880 步。用开发集上加权的训练目标选点。每步记录损失，每 100 步和轮末保存检查点，支持 gpuhub 中断恢复。量化是对 MLX 的近似，选点也与本机不同，不能单独归因于秩。最终仍需在本机合并权重和运行原生测量。

[打包](tuning/stage.py)只读取训练和验证轨迹。训练数据目录为私有，只向作业只读挂载 samples.npz、weights.npz、init.npz 和 config.json。代码目录放 cuda_fit.py 和平台提供的 gpuhub.py。可通过[传输工具](tuning/portable.py)对样本按行无损去重，集群端以 weights.json 中的固定版本重建模型。两端逐张量核对摘要，14 个样本数组和 80 个权重数组均须相同。训练器只依赖标准库、NumPy、PyTorch 和 gpuhub.py。重建权重另需 safetensors，打包需要 zstd，解包需要 Python zstandard。

```bash
.venv/bin/python -m tuning.stage .local/pi5 .local/gpu5-data --extra .local/pi6
.venv/bin/python -m tuning.portable .local/gpu5-data
```

在已挂载数据的工作目录中运行训练器即可。

```bash
python -u cuda_fit.py --inputs "$DATA" --batch 24 --epochs 5 --lr 0.00012
```

取回 outputs/best.npz 后，本机按同一份采集校验并转换。

```bash
.venv/bin/python -m tuning.stage .local/pi5 .local/adapter-r64.safetensors \
  --extra .local/pi6 --adapter .local/best.npz
.venv/bin/python -m tuning.assess .local/adapter-r64.safetensors .local/Qwen4-35B-A3B-DFlash2-agent-v5 \
  --source .local/pi5 --extra .local/pi6 --external .local/posthold --out .local/check-v5.csv
```

[后处理](tuning/finish.py)可以一次性等待指定作业，并将结果下载到本机私有目录。它核对项目和训练来源，转换并做同位置回放。提供 --cases 时会再跑冷请求对照，需要本机可用且 Splash 端口空闲。它不会提交新作业，也不会修改默认草稿。

```bash
.venv/bin/python -um tuning.finish "$JOB_ID" --workdir envdraft-gpu5 \
  --source .local/pi5 --extra .local/pi6 --external .local/posthold \
  --cases results/joint-reverse.csv
```

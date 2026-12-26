# 在 M3 Max 上微调 DFlash2 末层

2026-12-26 · 128 GB · [Qwen4-35B-A3B 4-bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209) · [DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe) · [Splash](https://github.com/incoai/splash/tree/9b9c018a3c98277a1c245917b24a96858ec18f5a) · 单并发贪心，关闭 thinking。

保留上游草稿作为默认值。对 46 个输出无重合的请求，在相同生成位置重新构树，三版的保留数分别增加 0.90%、2.32%、1.91%。收益集中在短的单轮工具调用。最接近实际负载的 8 条 Pi 回放上，三版的保留数变化为 −0.53%、+0.08%、−1.13%。裸 Pi 单题通过，但观测到的耗时差小于同组原版重复运行的波动或伴随回复变化。

下一步优先采集真实工具执行后的下一次生成，用完整任务划分训练与评估。分别统计第一次调用、看到工具输出后的续写和长代码生成，检查要减少的验证轮数出现在哪个阶段。仅在这批单轮数据上追加轮数缺少依据。

## 训练方法

目标是每次验证保留更多 token，同时保留已有的起草开销。只训练 137,216 个参数。给第 5 层 MLP 下投影加秩 16 的低秩更新，另训它的两项卷积系数和最终 RMSNorm 的逐通道增益。导出时把更新合入 BF16 权重，逐张量核对只改变这三处。目标模型、选择器、验证器和 Pi 保持原样。新草稿可由原来的推理路径直接加载。

从 [OpenFrontier-10K](https://huggingface.co/datasets/aimar00/OpenFrontier-10K/tree/a130bc6298412a468154910823a5adf918837b6a) 的 terminal_code 和 engineering_swe 取 126 个不同题面，按 SHA-256 排序。只用题面，本机 Qwen4 在原版草稿和目标验证下生成了 33,846 个 token。84 条附加本地录制的 Pi 系统消息与工具定义，42 条用普通用户消息。没有沿用录制请求的任务或答案，也不执行这些生成的调用。模型只见到单轮提问。真实 Pi 回放还包含之前的回答和工具返回。

[采集代码](tuning/capture.py) 单独打开运行时记录，在草稿头之前将末层的四个张量拷入独立的 GPU 缓冲区。关闭下一轮预跑，记录步骤偏移、锚点和序列摘要，跳过强制步骤和没有后续标签的步骤。对齐后共有 61,819 个带标签的位置。相邻步骤的未来最多七个 token 可以重叠，切分以整个请求为单位。训练时不向隐藏状态输入未来 token，只在计算条件损失时使用前一项标签。

[MLX 训练](tuning/fit.py) 重现 Splash 加载时对投影做的 4-bit 分组量化，每组 64 个权重，反向用直通梯度。用原始隐藏状态加上新旧投影经卷积后的差值，保留原始数值误差。第一次校验的隐藏状态相对误差为 0.214%，单点和转移分数的平均绝对误差分别是 0.0101 和 0.0080。

每次从上游草稿初始化，Adam，批量 24，3 轮，峰值学习率 0.0012，随机种子 318，低秩项的实际系数为 2。每轮在四分之一、一半与结束时做验证。用验证集全词表负对数似然加 0.35 倍条件负对数似然选择检查点，独立保存最后一次更新和优化器状态。

- [v1](results/finetune-training-v1.json) 使用全部 248,320 个词的交叉熵，加上 0.35 倍原草稿前 16 个候选上的条件交叉熵。真实前缀中断后停止累加条件损失。早期位置的损失权重更高，存在复制候选的步骤权重下降。
- [v2](results/finetune-training-v2.json) 把两项系数改为 0.25 和 0.65，再减去 0.25 倍的期望连续命中数。后者将真实路径的条件概率逐项连乘后求和，在第一次候选缺失处截断。它近似单条采样路径，实际引擎会构造多个分支。与 v1 对比时同时改变了权重和奖励。
- [v3](results/finetune-training-v3.json) 保留 v2 损失，修正切分。前两版每九条留第一条，碰巧全部是带工具定义的请求。v3 在九条内轮换验证位置。112 条训练请求有 75 条带工具，14 条验证请求有 9 条带工具。前两版为 70 和 14。各自训练与验证互斥。不同切分的验证分数不可直接比较。外部评估始终独立于梯度更新和检查点选择。

## 怎样解释测量

[离线回放](tuning/prefix.py) 在同一批冻结的草稿输入和 Qwen4 真实后续上，重新生成两版的候选、条件概率与七个验证节点。限于固定八行且没有复制分支的完整步骤。统计保留数，包括每步共同的锚点。用原生候选与原生概率重放时，3,085 步的保留数与真实记录全部一致。用 MLX 从中间层重算原版时有 17 步不同，总数 11,211，原生实测 11,209。结果两侧均用同一种 MLX 算法以减小偏差。区间使用种子 318、整条请求有放回抽样 10,000 次，取第 2.5 和 97.5 百分位。每对数据只有一次原始采集，区间仅反映请求构成的波动。

[实际解码](tuning/compare.py) 用 stock 的固定八行、原生查找器和验证器，恢复预跑，关闭全部训练采集。每对权重分别预热，交替决定哪一版先测，每条独立冷缓存，预算 512 个 token。吞吐用输出 token 数减去每条预填充的第一个 token，求和除以总解码时间。相同输出要求原始 token 序列的长度与 SHA-256 都一致。换树会改变验证批次，数值差异可令贪心生成分叉。相同输出子集倾向于短回复，也不能代替全量结果。

[整题](tuning/live.py) 用裸 Pi 在独立容器里实际调用工具，按 Terminal-Bench 2.0 的 log-summary-date-ranges 评分。记录从 Pi 启动到退出的耗时，含预填充和工具执行，不含容器准备和评分。单行 ar 不做神经提议或复制，仍维护草稿 KV。它是同一套引擎的逐 token 对照。

## 相同生成位置的结果

| 草稿 | 最佳步 / 总步数 | 验证首选命中率 | 验证条件命中率 | 同位置保留数，全部 48 条 | 剔除重合输出后 46 条的增幅和 95% 重采样区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [v1](results/finetune-fixed-v1.csv) | 336 / 1,008 | 46.95% → 47.34% | 77.90% → 78.47% | 11,211 → 11,350 | +0.90% [−0.22%, +2.46%] |
| [v2](results/finetune-fixed-v2.csv) | 672 / 1,008 | 46.95% → 47.19% | 77.90% → 78.40% | 11,211 → 11,511 | +2.32% [+0.83%, +4.26%] |
| [v3](results/finetune-fixed-v3.csv) | 648 / 972 | 40.23% → 41.45% | 74.41% → 76.41% | 11,211 → 11,468 | +1.91% [+0.51%, +3.68%] |

验证首选命中率按所有有效位置的词表分数计算，并列最高也记一次命中。条件命中率只看原版候选池内仍可到达的真实路径，使用前一项真实标签。线上没有这些标签。v3 的验证集包含普通请求，难度不同。验证数据来自模型选择过程。

外部评估取 36 条 OpenFrontier 新请求、8 条真实 Pi 回放和 4 条生成题。前两版做完后才决定修正切分，v3 沿用了同一批题。所有版本都用相同的 48 条外部请求比较，不能视为三次独立验证。检查[完整输出是否重合](results/finetune-index.csv)时发现两个新题生成的 46 个 token 与采集源中的回复一样。两条都去掉后，保留 3,068 步。各版验证集也有两条回复与同版训练集完全相同。题面互斥不保证工具调用不同。用于在线测速的 24 条均未与采集源的完整输出重合。

| 分组 | 请求数 | 原版保留数 | v1 | v2 | v3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenFrontier 带 Pi 工具，去重后不超过 128 token | 15 | 895 | +20.22% | +22.91% | +21.90% |
| OpenFrontier 带 Pi 工具，去重后超过 128 token | 7 | 2,967 | −1.28% | +0.57% | +0.34% |
| OpenFrontier 普通请求 | 12 | 4,221 | +0.19% | +2.27% | +1.97% |
| 真实 Pi 回放 | 8 | 1,332 | −0.53% | +0.08% | −1.13% |
| 普通生成题 | 4 | 1,716 | −2.56% | −3.55% | −3.55% |

按原版输出长度事后分组。前 15 条都有成对的工具调用标记，后 7 条都没有。因此无法区分长度、工具格式和内容的影响。真实 Pi 回放中也有 7 条带完整工具调用标记，在这 7 条上 v2 的保留数从 1,125 变为 1,120。数据支持的判断是，收益集中在单轮、短工具调用场景。还没有证据表明这套训练能稳定加速实际的多轮编码过程。

## 实际解码结果

每格左侧为同轮原版，右侧为新草稿，单位 tok/s。旧的 12 条混合请求由 4 条普通生成题和 8 条 Pi 回放组成。末列只比较完整输出相同的子集，分别给出解码和含预填充请求的速度变化。

| 草稿 | 全部 24 条 | 12 条 OpenFrontier | 旧的 12 条混合 | 其中 8 条 Pi | 相同输出数，解码 / 请求 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [v1](results/finetune-v1.csv) | 215.89 → 230.88 | 184.26 → 214.13 | 242.42 → 241.47 | 271.75 → 276.23 | 7/24，+5.91% / +3.08% |
| [v2](results/finetune-v2.csv) | 205.11 → 212.74 | 174.27 → 196.07 | 231.20 → 225.13 | 262.21 → 264.09 | 10/24，+4.97% / +3.45% |
| [v3](results/finetune-v3.csv) | 215.14 → 227.37 | 184.60 → 201.31 | 240.51 → 247.69 | 265.91 → 272.89 | 8/24，+10.78% / +4.02% |

原版三次的 24 条完整输出和验证轮数都与单独采集的一致，测速时长有波动。24 条原版输出也没有任何一个与采集源的输出完全相同。此前 [330 tok/s 混合、356 tok/s Pi 的预估](DIRECT.md) 使用事先知道正确前缀的假设。当前三组权重在对应请求上都没达到该速度。

## 裸 Pi 完成任务

共 12 次运行，全部通过该题的 2/2 项测试。下表的时间以秒为单位，验证轮数按一次运行统计。同一组重复两次得到的生成长度、工具参数摘要与验证轮数一致。

| 对照 | 草稿及运行标签 | 任务耗时 | 输出 token | 验证轮数 | 解码 tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| [A](results/finetune-live-v1.csv) | 单行 ft4 | 14.571 | 1,037 | 1,032 | 87.50 |
| A | 原版 ft1、ft4 | 6.059 / 5.945 | 943 | 170 | 283.21 / 281.59 |
| A | v1 ft2、ft3 | 5.837 / 5.877 | 946 | 169 | 287.20 / 287.30 |
| [B](results/finetune-live-v23.csv) | 单行 ftr6 | 14.806 | 1,037 | 1,032 | 84.96 |
| B | 原版 ftr1、ftr6 | 6.300 / 5.891 | 943 | 170 | 268.74 / 286.63 |
| B | v2 ftr2、ftr5 | 6.138 / 5.919 | 943 | 170 | 271.99 / 284.74 |
| B | v3 ftr3、ftr4 | 5.911 / 5.911 | 951 | 172 | 281.52 / 282.13 |

v1 工具参数与原版相同，可见回复摘要不同。v2 和 B 组原版的可见回复与工具参数摘要相同，平均用时相差 67 ms，同一轮内原版两次的差异为 409 ms。v3 连工具参数也变了。所有投机模式都用了 3 次工具调用，单行用了 4 次。任务耗时约为单行的四成，大部分收益来自已经存在的投机解码。

## 复现

先按 [README](README.md#本机复现) 安装权重、固定版本 Splash 和基础依赖，下载同一份 OpenFrontier 主集到 `.local/of.parquet`。该文件 SHA-256 为 `e1fc054c69ebbd75961202e16813c9392b533954eefb47d4ab82b743f8cb35cb`。从仓库根目录使用 bash。下面的命令会自己启动引擎，执行前先停掉独立运行的网关和引擎。每次采集、导出和重放都使用新名称。原始输入、激活、权重与请求日志放在本机的 `.local/`，仓库只保留代码、摘要和计数。

```bash
export SPLASH=/tmp/research/speculative-m3/repos/splash
unset ENVDRAFT_DRAFT
py=.venv/bin/python
uv pip install --python "$py" -r tuning/requirements.txt
"$py" scripts/patch.py "$SPLASH"
make -C "$SPLASH" -j4 all install-environment

"$py" -m tuning.capture .local/of.parquet .local/oftrain --count 126 --limit 448
"$py" -m tuning.fit .local/oftrain .local/df2-of-v1 --split legacy
"$py" -m tuning.fit .local/oftrain .local/df2-of-v2 --split legacy --prefix-loss
"$py" -m tuning.fit .local/oftrain .local/df2-of-v3 --split rotating --prefix-loss
for v in v1 v2 v3; do
    "$py" -m tuning.export ".local/df2-of-$v/best.safetensors" ".local/Qwen4-35B-A3B-DFlash2-of-$v"
done
```

默认从录制的 `cancel-async-tasks-ar-p1@1` 取 Pi 第一条系统消息与工具定义。用 `--template 自己的标签@序号` 指定本机录制的同类请求，或用 `--template ''` 全部改用普通请求，后者将得到不同的训练数据。原始录制不进 Git。采集程序不执行模型生成的工具调用。采集时保留验证步骤的额外数据，因此不能直接作为测速。126 条请求的采集目录约 1.6 GiB。训练器会将激活放入统一内存。

默认轮换切分。中断训练后用完全相同的命令恢复，`last.safetensors` 含参数、Adam 状态和步骤，`best.safetensors` 只含选中的微调参数和元数据。使用两条短请求在第 3 步暂停、重启并训练至第 10 步，与一口气完成 10 步的参数、动量和验证记录完全相同。可用 `--pause-at 3` 复测，再移除该选项重跑。导出时会拒绝覆盖已有目录。导出摘要见 [v1](results/finetune-export-v1.json)、[v2](results/finetune-export-v2.json)、[v3](results/finetune-export-v3.json)。

复用 [VERIFY 的同一组请求](VERIFY.md)，或换为本机已有的录制标签。省去所有带 @ 的标签仍可跑普通生成题和 OpenFrontier。保留三次独立的原版对照，避免跨轮相除。

```bash
test_cases=(python ts zh rust log-summary-date-ranges-ar-p1@2 log-summary-date-ranges-ar-p1@4 log-summary-date-ranges-ar-p2@2 log-summary-date-ranges-ar-p2@3 regex-log-ar-p3@0 regex-log-ar-p3@1 regex-log-ar-p3@3 regex-log-ar-p3@4)
"$py" -m tuning.capture .local/of.parquet .local/ft-holdout --start 600 --count 36 --limit 512 --extra "${test_cases[@]}"
for v in v1 v2 v3; do
    adapter=".local/df2-of-$v/best.safetensors"
    "$py" -m tuning.prefix .local/oftrain "$adapter" --out ".local/dev-$v.csv"
    "$py" -m tuning.prefix .local/ft-holdout "$adapter" --subset all --out ".local/fixed-$v.csv"
    "$py" -m tuning.compare ".local/Qwen4-35B-A3B-DFlash2-of-$v" ".local/pair-$v" \
        --cases "${test_cases[@]}" --data .local/of.parquet --start 600 --count 12 --limit 512
    "$py" -m bench.speed_report ".local/pair-$v/paired.jsonl" --baseline base --out ".local/online-$v.csv"
done
"$py" -m tuning.report .local/fixed-v{1,2,3}.csv --index .local/summary-index.csv \
    --from-runs .local/oftrain.jsonl .local/ft-holdout.jsonl
```

不加载模型也能直接分析本次的 [去重记录](results/finetune-index.csv) 和固定位置测试。

```bash
.venv/bin/python -m tuning.report results/finetune-fixed-v{1,2,3}.csv --index results/finetune-index.csv
.venv/bin/python -m bench.speed_report results/finetune-v2.csv --baseline base
```

[裸 Pi 环境](README.md#裸-pi-与-terminal-bench) 就绪后，启动专用 Colima，确认 18381 和 18382 空闲。使用新的运行标签重复测试。脚本按顺序启动原版及各组权重，随后倒序复测，最后用原版运行单行对照。

```bash
colima start --profile envdraft --activate=false
.venv/bin/python -m tuning.live .local/Qwen4-35B-A3B-DFlash2-of-v1 --id repeatA --out .local/live-a.csv
.venv/bin/python -m tuning.live .local/Qwen4-35B-A3B-DFlash2-of-v{2,3} --id repeatB --out .local/live-b.csv
colima stop --profile envdraft
```

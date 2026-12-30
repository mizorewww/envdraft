# EnvDraft

[English](README.md) · [快速开始](#快速开始) · [在自己的 Mac 上测速](#在自己的-mac-上测速)

**EnvDraft 让 Qwen4 在 Mac 上更快地生成代码修改。** 它在 Apple Silicon 上运行 4 bit 的 Qwen4-35B-A3B，提供本地 OpenAI Chat Completions 接口。支持自定义模型地址的编辑器和编程助手都可以接入。

在一台 M3 Max 上，[同一次 Python 重构](bench/REPLAY.md#fresh-clone-of-v100)，原版 [Splash](https://github.com/incoai/splash) 用了 **3.68 秒**，EnvDraft 用了 **2.10 秒**。两边生成的 793 个 token 完全相同。这里只计解码时间。

## 为什么改代码能快这么多？

把一个函数里的几行抽出来单独写成函数，文件只多了六行。编辑器却需要两段完整的文本，才能知道要把哪一段换成什么。于是模型先写了 29 行原文，又写了 35 行新代码。**刚刚读过的 29 行，一行不落地写了两遍。**

EnvDraft 基于 Mac 上的推理引擎 Splash。原版 Splash 已经会让一个小模型先猜接下来的几个 token，再交给 Qwen4 并行检查。这种方法叫投机解码。

有了刚读过的代码，很多时候连猜都可以省掉。EnvDraft 从编辑器发来的文件内容里找出可能要用的片段，提前处理好工具参数里的引号和换行，交给 Qwen4 一次核对最多 32 个位置。需要新写的部分，再让[专门为改代码微调过的小模型](models/README.md)起草。只改几个字、能复用的内容很少时，未必能提速。

## 快速开始

```sh
git clone --depth 1 https://github.com/mizorewww/envdraft.git
cd envdraft
```

下面三条命令任选一条，都可以直接运行。

| 想做什么 | 命令 |
| --- | --- |
| 在自己的编辑器里用 Qwen4 | `./envdraft serve` |
| 在自己的 Mac 上对比原版和修改版 | `./envdraft replay` |
| 用现成的[计时记录](evidence/)复算速度，任何装了 Python 3 的电脑都能离线跑 | `./envdraft report` |

前两条命令首次运行时会自动编译 Splash、下载权重。请放在路径不含空格的目录里。需要 macOS 26.4 或更高版本、[带 Metal 4 工具链的 Xcode](engine/README.md) 和 [uv](https://docs.astral.sh/uv/)（可用 `brew install uv` 安装）。权重约占 34 GB 磁盘空间，另需给编译和缓存留空间。测试机的统一内存为 128 GB，能跑起来的最低内存还没测过。

## 接入编辑器

运行 `./envdraft serve`，等终端出现 `Qwen4 available`。保持服务运行，在编辑器里填入下面的配置。

| 设置 | 填写内容 |
| --- | --- |
| 接口类型 | OpenAI Chat Completions |
| 服务地址 | `http://127.0.0.1:18382/v1` |
| 模型名 | `qwen4` |
| 客户端要求填写 API Key 时 | `local-only` |

服务只监听本机，无需鉴权，一次处理一个请求。由编辑器决定把哪些文件发给模型，再把返回的修改写回文件。

<details>
<summary>不用编辑器，另开一个终端试着改一段代码</summary>

```sh
curl -fsS http://127.0.0.1:18382/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4",
    "messages": [{
      "role": "user",
      "content": "Subtract a new discount argument. Return only Python code.\n\ndef total(price, tax):\n    return price + tax"
    }],
    "stream": false,
    "max_tokens": 128
  }' | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
```

这次模型返回了下面的函数。终端只会打印结果，不会改动文件。

```python
def total(price, tax, discount=0):
    return price + tax - discount
```

</details>

## 在自己的 Mac 上测速

如果开着服务，先按 Ctrl-C 停掉，再运行 `./envdraft replay`。它会把[开头那次提取函数的请求](bench/REPLAY.md)分别交给两个版本，每个版本跑两次，第二轮交换顺序。四次回复连同编辑参数完全一致，才会输出速度比。

```text
Four matching outputs. Pooled stock 215.23 tok/s, v131 378.17 tok/s, 1.76x.
```

这里的 `stock` 是原版 Splash 1.9.2，`v131` 是 EnvDraft。上面的 1.76 倍只比较首个 token 之后的生成速度。读取输入、调用工具和跑测试的时间都没算进去。换台机器、换一段代码，结果也会变。

要看模型自己读文件、改代码、跑命令的表现，可以用 `./envdraft benchmark` 在 Docker 里跑[三道代码维护题](bench/README.md#three-live-tasks)。还需要安装 npm。这组只测 EnvDraft。九次尝试有六次通过测试，没做对的那道题反而生成了最多的 token。[分题数据和超时记录](evidence/README.md)单独列出。

[源码补丁](engine/v131.patch) · [编译和许可](engine/README.md) · [模型文件](models/README.md) · [反馈问题](https://github.com/mizorewww/envdraft/issues) · [技术推导](https://mizore.blog/posts/qwen4-350-tokens-per-second-on-m3-max/)

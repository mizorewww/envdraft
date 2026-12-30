# EnvDraft

[中文说明](README.zh-CN.md) · [Quick start](#quick-start) · [Speed test](#speed-test)

**EnvDraft speeds up code edits with Qwen4 on Apple Silicon.** It runs the 4-bit Qwen4-35B-A3B model on your Mac and gives your editor a local OpenAI Chat Completions endpoint.

On an M3 Max, generating [the same Python edit](bench/REPLAY.md#fresh-clone-of-v100) took **3.68 seconds with stock [Splash](https://github.com/incoai/splash) and 2.10 seconds with EnvDraft**. Both produced the same 793 tokens. Only decoding was timed.

## Why code edits?

Extracting a helper added six lines to a 29-line function. The editor needed the exact text to replace and the replacement, so the model wrote 29 old lines followed by 35 new ones. **Every original line appeared twice.**

Splash, the inference engine EnvDraft builds on, already uses a small model to guess the next few tokens. Qwen4 checks those guesses in parallel. This is called *speculative decoding*.

EnvDraft also finds likely continuations in the code your editor sent. It prepares them in the format the editor expects, including escaped quotes and newlines. Qwen4 can verify up to 32 positions at once. A [draft model tuned for code edits](models/README.md) guesses the parts that need new code. Short edits with little reuse may see no speedup.

## Quick start

```sh
git clone --depth 1 https://github.com/mizorewww/envdraft.git
cd envdraft
```

Choose one command. Each works straight after cloning.

| I want to… | Run |
| --- | --- |
| Use Qwen4 in my editor | `./envdraft serve` |
| Compare EnvDraft with stock Splash on my Mac | `./envdraft replay` |
| Check the [recorded measurements](evidence/) offline with Python 3 on any computer | `./envdraft report` |

`serve` and `replay` automatically build Splash and download the models.

- **Software**  macOS 26.4 or later, [Xcode with Metal 4](engine/README.md) and [uv](https://docs.astral.sh/uv/) (`brew install uv`).
- **Storage**  A checkout path without spaces and about **34 GB of disk space** for weights plus room for builds.
- **Memory**  The test Mac had **128 GB of unified memory**. The minimum memory requirement is untested.

## Use it in your editor

Run `./envdraft serve` and leave the terminal open. Once it prints `Qwen4 available`, enter these settings in a client that supports a custom API URL.

| Setting | Value |
| --- | --- |
| API | OpenAI Chat Completions |
| Base URL | `http://127.0.0.1:18382/v1` |
| Model | `qwen4` |
| API key, if the client requires one | `local-only` |

The server handles one request at a time on localhost without authentication. Your editor chooses which files to send and applies the edits.

<details>
<summary>Try an edit from a second terminal without installing an editor</summary>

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

The server returned this function without changing any files.

```python
def total(price, tax, discount=0):
    return price + tax - discount
```

</details>

## Speed test

Stop any running server with Ctrl-C and run `./envdraft replay`. It sends the [function extraction request](bench/REPLAY.md) twice to each engine in opposite orders. It only reports a speedup when all four replies match, including the exact edit arguments.

```text
Four matching outputs. Pooled stock 215.23 tok/s, v131 378.17 tok/s, 1.76x.
```

Here `stock` means Splash 1.9.2 and `v131` means EnvDraft. The ratio compares generation speed after the first token. It excludes reading the prompt, executing tools and running tests. Results vary with the hardware and the edit.

For a [full coding session](bench/README.md#three-live-tasks), `./envdraft benchmark` runs three tasks using EnvDraft alone. It requires Docker and npm. Six of nine attempts passed. The failed task generated most of the tokens. [Task results and timeouts](evidence/README.md) are reported separately.

[Source patch](engine/v131.patch) · [Build and license](engine/README.md) · [Model files](models/README.md) · [Issues](https://github.com/mizorewww/envdraft/issues) · [Technical write-up](https://mizore.blog/en/posts/qwen4-350-tokens-per-second-on-m3-max/)

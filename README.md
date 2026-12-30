# EnvDraft

A small overlay on [Splash 1.9.2](https://github.com/incoai/splash/tree/9b9c018a3c98277a1c245917b24a96858ec18f5a) for running Qwen4-35B-A3B with a coding agent on Apple Silicon. It leaves the target weights alone. It adds an edit-aware candidate index, a tuned DFlash2 draft, a longer history for that draft and an option to verify 32 positions at once.

[中文文章](https://mizore.blog/posts/qwen4-350-tokens-per-second-on-m3-max/) · [English article](https://mizore.blog/en/posts/qwen4-350-tokens-per-second-on-m3-max/) · [Measurements](evidence/README.md) · [Patch](engine/v131.patch)

先运行 `./envdraft report` 可以离线复算文章里的结果。用 Apple Silicon Mac 实测时，`./envdraft replay` 会自动编译原版和修改版，回放文中提取函数的那条请求。要让 Pi 自己完成三道题，再准备 Docker 和 npm，运行 `./envdraft benchmark`。下方同时列出了原始实验和发布前复测，耗时取决于硬件和实际生成的内容。

## Recalculate the numbers on any machine

```sh
git clone --branch v1.0.0 --depth 1 \
  https://github.com/mizorewww/envdraft.git
cd envdraft
./envdraft report
```

This takes Python 3 and the included CSVs. It runs offline. The report includes the unsuccessful runs and the cases where the generated outputs differed.

## Run the model on a Mac

The experiment used an M3 Max with 128 GB of unified memory. Use a checkout path without spaces. You need macOS 26.4 or newer, a recent Xcode with the Metal 4 toolchain, Git, `uv` and about 34 GB of model files plus space for builds and caches. The [build notes](engine/README.md) describe the compiler requirements. Check that `xcrun -sdk macosx metal -v` works first.

```sh
./envdraft replay
```

This builds two copies of the same Splash revision, one unmodified and one with the [patch](engine/v131.patch). It fetches [pinned public weights](models/README.md), verifies their hashes and merges a 48.9 MB training delta into DFlash2. Then it [replays the function extraction](bench/REPLAY.md) in the article twice per build, reversing the order. Check the prompt length, generated tokens and output agreement before comparing rates. The tool call is never executed.

To verify a smaller edit, run `./envdraft smoke`. Add `--compare` to check both builds, down to the edited file. A short edit can perform about the same on either build. To serve the model locally, run `./envdraft serve` and follow the [Pi client instructions](bench/README.md).

Live commands prepare missing dependencies on first use. Run `./envdraft setup` to repeat setup and recheck the weights. Downloads resume on retry. To reuse local copies, set `ENVDRAFT_MODEL_CACHE` to the parent of the two named model directories before setup. Existing files in the Hugging Face cache are also considered. Builds and weights stay under `.local/` and the Python environment under `.venv/`.

## Let Pi solve the three tasks

Start an ARM64 Docker engine on the Mac and install npm (tested with npm 11). The first run builds a Pi 1.11.0 image from the locked dependencies. Each task runs in a disposable container with network access to the local model, no host mounts and no host agent credentials. See [isolation and scoring](bench/README.md) before running generated shell commands. Stop any running EnvDraft server first.

```sh
./envdraft benchmark --rounds 1
./envdraft benchmark
```

The full command restarts the engine three times and rotates the tasks. The three tasks are snapshots of real maintenance work in this project. They cover extracting a fixture, preserving failures in a CSV and supporting a single benchmark configuration. They were reused during development. Each attempt gets 65 seconds. Results go in a new CSV in `.local/`. A timeout leaves the round incomplete. The full command returns a nonzero status for an incomplete round or a round below 340 tok/s. Functional correctness has its own column.

## How to interpret the measurements

| Measurement on the original M3 Max | Net decode rate | Scope |
| --- | ---: | --- |
| Function extraction, stock Splash | 224.77 tok/s | Same edit, 793 tokens per run |
| Function extraction, EnvDraft | 373.16 tok/s | Same edit, 793 tokens per run |
| Three Pi tasks × three rounds, EnvDraft | 352.04 tok/s | All 9 attempts, 6 passed |
| Only the successful Pi attempts | 268.92 tok/s | 6 attempts |

On the release build the [same paired replay](bench/REPLAY.md) produced four matching outputs at 207.62 and 342.78 tok/s respectively, a **1.65×** speedup.

The opening comparison is a controlled replay. The live Pi run measures EnvDraft alone. The first token of each response comes from prefill, so decode rate is `sum(tokens − requests) / sum(decode seconds)`. It excludes prefill and tool time. The failed task produced 76.5% of the output. The three live tasks can take different paths even with greedy decoding.

A later rebuild completed one round at 358.84 tok/s and timed out on the third task in the next two rounds. The [evidence](evidence/) keeps these measurements separate. Treat 352.04 as the outcome of one recorded experiment. Rerunning it can give a different result.

On the same Mac, the [release check](evidence/release.csv) ran at **292.19 tok/s** in round one and **276.51 tok/s** in round three. The second round timed out on `single`, so the run has no aggregate speed. Six of nine attempts passed.

## What lives here

- [engine/](engine/) has one patch, a builder and a small CPU regression test. The builder fetches the upstream source into a disposable checkout. The unmodified control uses the same commit.
- [router/](router/) prepares likely tool arguments from context and exposes a local, single-client chat endpoint. The target model verifies the proposals.
- [models/](models/) pins the weights and reconstructs the v19 draft. The release contains the training delta, with no target weights or training transcripts.
- [bench/](bench/) and [pi/](pi/) contain the replay, checks, task snapshots and locked Pi environment. [evidence/](evidence/) contains numerical records for offline verification.

The default `splash` branch contains the runnable overlay. The [earlier experiments](https://github.com/mizorewww/envdraft/tree/9cc6c986230a1c4f6a843f8c6753bd6db8e8ca76) and [training loss](https://github.com/mizorewww/envdraft/blob/9cc6c986230a1c4f6a843f8c6753bd6db8e8ca76/tuning/fit.py#L70-L194) are preserved separately. You only need this release to run inference. See the [upstream notices](engine/THIRD_PARTY_NOTICES), [Splash license](engine/LICENSE) and [model sources](models/README.md).


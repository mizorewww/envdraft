# Test code edits and full coding sessions

To time a single Python edit on both engines, start with [the paired speed test](REPLAY.md). To see whether the model can finish a task, run the [three live tasks](#three-live-tasks). Only the live tasks need Docker or npm.

Use the [Mac setup](../README.md#quick-start) and run commands from the repository root. Each command starts its own inference server on `127.0.0.1:18381` and a local client endpoint on `127.0.0.1:18382`. Stop an existing server with Ctrl-C first.

## Quick check

```sh
./envdraft smoke
```

This supplies a synthetic file read, asks Qwen4 for one `edit` call, applies it to an in-memory string and compares the entire resulting file. It never executes model output. The single-turn speed is only a sanity check.

To run the same check against unmodified Splash as well, use the comparison option.

```sh
./envdraft smoke --compare
```

Both runs use the same target, greedy settings, warm-up and chat request. Stock Splash runs first with the original DFlash2 and automatic verification width. The patched server runs second with v19, the CPU candidates and wide verification. This compares the two complete configurations on one example. It cannot attribute a speedup to any one change.

The command checks the assistant text, finish reason, tool names and arguments, ignoring generated call IDs. It separately checks the resulting file against the expected source. A mismatch in either check exits with status 1. Matching outputs here say nothing about other prompts or internal token IDs.

## Try it interactively

```sh
./envdraft serve
```

Use `http://127.0.0.1:18382/v1`, model `qwen4`, with an OpenAI chat-completions client. The gateway forces greedy decoding. It does not authenticate clients. Keep both ports private. The [Pi provider example](../pi/models.json) uses `local-only` as a placeholder.

For Pi 1.11.0, run the following in a second terminal at the repository root. Use a fresh agent directory to leave your Pi settings untouched. This short local test disables tools.

```sh
export PI_CODING_AGENT_DIR="$(mktemp -d)"
cp pi/models.json "$PI_CODING_AGENT_DIR/"
pi --provider splash --model qwen4 --no-tools --no-session --no-extensions \
  --no-skills --no-mcp --no-prompt-templates --no-context-files --thinking off \
  -p 'What is speculative decoding? Answer in one sentence.'
```

## Three live tasks

[Pi](https://pi.dev/) is a command-line coding agent. It asks the local model which file to read, what to edit and which commands to run. The benchmark gives it three small Python maintenance tasks. The model works on each task from scratch. Separate tests check whether the change works.

| Task | Expected behavior |
| --- | --- |
| `extract` | Move the test setup into a reusable function while preserving the original behavior. |
| `exit` | On a failed benchmark, keep the CSV row and return a nonzero exit code. |
| `single` | Run just one selected configuration and keep the existing comparison mode working. |

The benchmark measures EnvDraft alone. Check the test result alongside the decode rate. The model can generate a long script very quickly and still miss an edge case.

Use a local Linux ARM64 Docker daemon on your Mac. The runner uses the current Docker context. For Colima choose its context via `DOCKER_CONTEXT` if needed. The first run needs npm (tested with 11.21.3) to install the [locked Linux dependencies](../pi/package-lock.json) with lifecycle scripts disabled. It builds a local `envdraft-pi:1.11.0` image from the [pinned Python base](../pi/Dockerfile) and reuses it on later runs. No host Pi installation, credentials, private traces or Git history are needed.

Run `./envdraft benchmark` for all nine attempts, or `./envdraft benchmark --rounds 1` for one pass through the tasks.

Each task runs in a new container with one CPU, 2 GB RAM, dropped capabilities, no host mounts and no host agent configuration. The container has network access to reach the local model via `host.lima.internal` on Colima or `host.docker.internal` elsewhere. Generated code and the hidden checks run **inside that container**. Use a trusted local Docker setup and network. Only the bundled source file, prompt and local provider config are supplied before Pi finishes. Hidden checks arrive afterward, and the runner removes its own container on exit.

The [prompts and checks](commit_jobs.py) cover real, single-file changes. Pi can read, edit, write and run shell commands. Each round restarts Splash, sends one unscored warm-up, then rotates the three tasks in order. There is a 65-second Pi limit per task and 10 seconds for its checks.

## Reading the CSV

The runner writes a timestamped CSV in `.local/`. Use `--save .local/my-run.csv` to choose a new name. Each row pairs all Pi assistant turns with Splash's native request counters and audited token counts. `passed` records functional correctness separately from throughput. The repetitions columns count identical tool calls with identical observations, including error status.

```text
decode tok/s = 1000 × sum(tokens − requests) / sum(decode_ms)
```

The first token of every assistant turn comes from prefill. Decode timing excludes prefill, tool execution and waiting. `agent_s` includes them. Pool counts and times across rows, including failed checks. A timeout leaves timing cells empty and invalidates the round. The complete three-round command exits with status 1 if a round is incomplete or falls below 340 tok/s. Partial runs check for timeouts without applying that speed threshold.

The workload is small. Real Pi interactions can take different paths, and long copy-heavy turns can dominate the aggregate. Check each task, the test results and the wall times alongside the pooled speed.

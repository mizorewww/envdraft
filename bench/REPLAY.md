# Compare two engines on the same Python edit

Given a Python file and the instruction to extract a helper function, how long does each engine take to generate the exact same edit? On a [supported Mac](../README.md#quick-start), stop any running EnvDraft server and run the following from the repository root. The command automatically prepares the models and builds both versions of Splash.

```sh
./envdraft replay
```

The request was captured when [Pi](https://pi.dev/), a terminal coding agent, had just read
`rollout.py` and was about to ask Qwen4 for an edit. The command rebuilds that input
from the [task](commit_jobs.py), [initial file](fixtures/rollout.py.txt),
and [standard Pi prompt and tools](replay/pi.json). It needs neither Docker
nor a Pi installation. It never executes a tool, applies an edit or runs the
task's tests. Use the [live benchmark](README.md) to measure the whole task.

The two pairs run in opposite orders. Stock Splash uses the original DFlash2
draft. The v131 overlay uses the v19 draft and the live candidate gateway.
Each of the four runs starts a new server, warms it on an unrelated request
and requires zero cached tokens on the measured turn. The same JSON goes to
both servers in a pair, with a fresh cache namespace for each pair.

Each row reports input tokens, decoded tokens, decode time and tok/s.
Splash emits the first token during prefill. The script reads the remaining
count from `metrics.decode.tokens` and cross-checks it against the completion
count minus one. It divides total decoded tokens by total decode time per
engine. The ratio is printed only when all four streams complete with one
`edit` call, matching counts, identical text and reasoning, and byte-identical
argument strings. Server-generated response IDs are ignored. A mismatch stops
the comparison and exits nonzero.

## Fresh clone of v1.0.0

This is the run shown on the [project home page](../README.md). It used an
anonymous checkout of [v1.0.0](https://github.com/mizorewww/envdraft/releases/tag/v1.0.0)
on the M3 Max listed below. We built both engines from source, verified the
cached public model files and downloaded the draft update from the release.
The merged draft matched its [published checksum](../models/README.md).

| Run | Engine | Input tokens | Decoded tokens | Decode time | Tokens/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Splash | 3,827 | 793 | 3,547.330 ms | 223.55 |
| 2 | EnvDraft | 3,827 | 793 | 2,120.993 ms | 373.88 |
| 3 | EnvDraft | 3,827 | 793 | 2,072.868 ms | 382.56 |
| 4 | Splash | 3,827 | 793 | 3,821.376 ms | 207.52 |

All four edits matched. Each engine decoded 1,586 tokens in total.
Dividing 7,368.706 ms by 4,193.861 ms gives **1.76×**. The mean decode
times per edit were 3.68 s and 2.10 s. These are measurements from one
machine. The comparison checks output agreement and has no speed threshold.

## Separate pre-release check on 2026-12-30

We reran the public command on an Apple M3 Max with 40 GPU cores and
128 GiB of unified memory, running macOS 27.2.1 and Xcode 27.3 (27C47).
The harness used Python 3.12.13. Both Splash servers used Python 3.13.14
and the [same upstream revision](../engine/README.md). Each ran the same
[4-bit Qwen4-35B-A3B target](../models/README.md) with one request at a time,
greedy decoding, reasoning off and a 32,768-token context limit. Stock used
`--verify-rows auto`. The v131 overlay used `--verify-rows all` and the
[benchmark flags](engine.py).

All four completions matched. Each had 3,827 uncached input tokens and
793 decoded tokens after the first emission.

| Order | Server and draft | Decode time | Decode throughput |
| ---: | --- | ---: | ---: |
| 1 | Stock Splash with DFlash2 | 3,789.314 ms | 209.27 tok/s |
| 2 | v131 with v19 | 2,290.312 ms | 346.24 tok/s |
| 3 | v131 with v19 | 2,336.563 ms | 339.39 tok/s |
| 4 | Stock Splash with DFlash2 | 3,849.757 ms | 205.99 tok/s |

Across the two pairs, stock reached 207.62 tok/s and v131 reached 342.78 tok/s,
a 1.65× speedup for this single edit. These measurements are independent of
the original blog run. The check has no speed threshold. Other workloads
and chip temperature can affect your times. The live task also includes
other model turns, file reads, tool execution and validation.

## Input provenance

The [Pi 1.11.0 npm package](https://www.npmjs.com/package/@earendil-works/pi-coding-agent/v/1.11.0)
is pinned in [package-lock.json](../pi/package-lock.json). Its standard
[system prompt](https://github.com/earendil-works/pi/blob/968e93846beaa5c881d32ed95dd8b7be072e323f/packages/coding-agent/src/core/system-prompt.ts)
and [four coding tools](https://github.com/earendil-works/pi/tree/968e93846beaa5c881d32ed95dd8b7be072e323f/packages/coding-agent/src/core/tools)
were regenerated using `buildSystemPrompt` and `createCodingToolDefinitions`
with the original container paths, provider `splash` and model `qwen4`.
These portions in `replay/pi.json` are copyright © 2026 Earendil Inc.,
distributed under the [MIT license](replay/LICENSE) from the
[upstream release](https://github.com/earendil-works/pi/blob/968e93846beaa5c881d32ed95dd8b7be072e323f/LICENSE).

The fixture retains the original JSON field order. Both sides of the synthetic
`read` use a fixed 39-character ID. Rendering with the pinned Qwen4 tokenizer
confirmed that this replacement leaves all 3,827 input token IDs unchanged.
The script checks the serialized request before starting any server.

For a model-free check of the fixture, stream parser and comparison gate, run
`.venv/bin/python -m unittest discover -s bench/replay`.

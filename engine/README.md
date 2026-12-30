# Splash overlay

[This patch](v131.patch) applies to [Splash 1.9.2 at `9b9c018`](https://github.com/incoai/splash/tree/9b9c018a3c98277a1c245917b24a96858ec18f5a).
The build uses upstream Make targets and the Python dependencies pinned by Splash.
The model weights and Pi are separate from this step.

## Build from the repository root

```sh
python3 engine/build.py
python3 engine/build.py --stock
```

The second command is optional. It produces an unmodified control from the same
commit. The two launchers are `.local/splash/splash` and
`.local/splash-stock/splash`. Once the [models](../models/README.md) are ready,
run the [comparison](../bench/README.md) through the benchmark harness. It sets
the engine flags, supplies the per-request proposals and selects the matching
draft for each build.

[Splash's build requirements](https://github.com/incoai/splash/blob/9b9c018a3c98277a1c245917b24a96858ec18f5a/docs/README.md)
are Apple Silicon, macOS 26.4 or later, Xcode 26 or later, Python 3.12–3.14
and a Metal 4 compiler supporting `uint4b_format`. The stock Metal component
in Xcode 26.2 lacks that feature. Use a checkout path without spaces for Make.

## Inspect and rebuild

```sh
python3 engine/build.py --check
python3 engine/build.py --apply-only
git -C .local/splash diff --cached --stat
python3 engine/build.py -j 4
```

The first command fetches the pinned commit if missing. On a clean checkout
it checks that the patch applies. On a patched checkout it verifies the Git
tree and checks that the patch reverses cleanly. The second command stages the
patch in the nested Splash checkout. Both commands work without Metal or model
weights. Repeat builds reuse that checkout. If you edited it, use a fresh path
such as `--out .local/another-build`. The builder never resets a checkout.

### Check the router without model weights

After `--apply-only`, replay a deterministic synthetic fixture against the
reference signature recorded with the full v131 implementation.

```sh
xcrun clang++ -std=c++20 -O2 -I.local/splash/runtime engine/test_router.cpp -o .local/test-router
.local/test-router
```

This CPU test covers 36,864 routing steps in modes 0 and 29 plus 512 history
updates. It checks host-side decisions and bookkeeping. Use the live comparison
for token output and speed on the actual model.

## What changes in v131

- `runtime/model/EnvDraft.hpp` reads a bounded token bank for one request.
  `Fusion.hpp` matches continuations and scores them with the frozen decision
  tree in `Fusion.inc`. The tool policy can resolve ties on a shared prefix.
- `Runtime.cpp` can skip DFlash2 when an eligible chain fills the step. The
  target still checks the candidates. The 32-row path needs a matching
  31-token continuation and, in the published configuration, a previous
  fully accepted copy of at least 16 rows and a match length of at least 64.
- `History.hpp` and the history kernels in `sampling.metal` use block scores
  from the target to select old context for the draft. The published run
  refreshes that selection after 128 tokens and appends recent rows in between.
- Changes to the Metal kernels and operator dispatch handle 32-row verification,
  route and group experts, load affine coefficients and inputs in registers,
  and reduce shared memory in the chained eight-row MoE kernel.

This is a single-request, greedy Qwen4-35B-A3B experiment. The verifier's
compile-time maximum goes from 16 to 32 rows per lane. The maximum batch
width drops from 64 to 32 to stay within 1,024 threads. Test with one lane.
Mode 0 warms the patched engine. Mode 29 runs ToolWide. The baseline uses
the separate stock build. The public patch omits training captures and unused
experimental policies. It includes the inference-time router parameters.

## Attribution

The patch modifies portions of [Inco AI's Splash](https://github.com/incoai/splash)
for the EnvDraft experiment. Every changed source file carries a modification
notice. [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) are
copied verbatim from the pinned upstream tree. The checkout also retains
upstream's per-file notices.

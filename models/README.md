# Rebuild the v19 draft

From the repository root, after installing the top-level requirements, run

```sh
.venv/bin/python models/prepare.py
```

This downloads the trained delta and the two pinned public models over HTTPS.
No Hugging Face token is required. Allow about 34 GB for the model files,
plus space for Splash and its caches. Rerun the command to resume an interrupted
download. It checks the size and SHA-256 of every file in [weights.json](weights.json)
and verifies the merged draft. A failed check leaves the file in place for inspection.

| Input | Revision | Source |
| --- | --- | --- |
| Qwen4-35B-A3B 4-bit | [8f55c01](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209) | [MLX Community, Apache-2.0](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) |
| Qwen4-35B-A3B DFlash2 | [c5a9152](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe) | [Inco AI, Apache-2.0](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) |
| [EnvDraft v19 delta](https://github.com/mizorewww/envdraft/releases/download/v1.0.0/envdraft-v19.safetensors) | v1.0.0 | Trained for this experiment and provided for reproduction |

## Use local files

The script looks for the exact revisions in the Hugging Face Hub cache.
You can also give it a directory containing `Qwen4-35B-A3B-4bit/` and
`Qwen4-35B-A3B-DFlash2/` and a copy of the delta. Existing local inputs
are linked into `.local/`, so keep the originals in place.

```sh
.venv/bin/python models/prepare.py --offline \
  --cache-dir /path/to/models --adapter /path/to/envdraft-v19.safetensors
```

An HTTPS mirror can be supplied with `--adapter-url`. The checksum stays fixed.
Use `--local-dir` to test reconstruction in a different directory. The benchmark
expects the default `.local/` location.

## What gets merged

The release asset contains 96 FP32 tensors (12,229,248 trainable parameters)
from local Pi coding trajectories. It contains the rank-64 factors, convolution
offsets and norm updates for the five draft blocks. The training traces, optimizer
state and upstream weights are excluded. The script merges these updates in
FP32 and writes the resulting BF16 weights to `.local/stack-v19/draft/`.
It leaves the target and stock draft unchanged.

The following SHA-256 values identify the released delta and the exact draft
used for the reported run. Removing the training metadata from the delta changed
its file hash while preserving all tensor values.

```text
582bd7a1039dca52e187be2fafd0bc29435945af406b8fcf8f2f6516054806da  envdraft-v19.safetensors
3951eaecd888b1a9a26e11a0f555adb73d72f24a001786d2c96da05f7486ee4c  stack-v19/draft/model.safetensors
```

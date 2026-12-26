#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SPLASH:?set SPLASH to the patched checkout}"
state="${ENVDRAFT_STATE:-$PWD/.local}"
export ENVDRAFT_BANK="$state/request.bin" ENVDRAFT_STATS="$state/native.tsv"
if [[ "${WIDE:-0}" == 1 ]]; then export ENVDRAFT_WIDE=1; fi
exec "$SPLASH/splash" serve --model mlx-community/Qwen4-35B-A3B-4bit \
  --model-dir "$PWD/.local/Qwen4-35B-A3B-4bit" --draft-model "${ENVDRAFT_DRAFT:-$PWD/.local/Qwen4-35B-A3B-DFlash2}" \
  --language-only --served-model-name qwen4 --announce-served-name --host 127.0.0.1 --port 18381 \
  --max-concurrent-requests 1 --max-context 32768 --max-cache-disk 0 --ple-memory off \
  --verify-rows "${VERIFY:-all}" --reasoning-effort none --sampling-default temperature=0

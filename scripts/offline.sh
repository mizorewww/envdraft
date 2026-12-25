#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
: "${SPLASH:?set SPLASH to the pinned checkout}"
mkdir -p .local
for name in audit width_labels; do
  xcrun clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I "$SPLASH/runtime" "native/$name.cpp" "$SPLASH/runtime/model/LookupProposals.cpp" -o ".local/$name"
done

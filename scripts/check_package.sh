#!/usr/bin/env bash
set -euo pipefail

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp build/micromojo.mojoc tests/consumer.mojo "$tmp/"
cd "$tmp"
mojo build -O0 --target-accelerator=none -I . consumer.mojo -o debug-consumer
./debug-consumer
mojo run --target-accelerator=none -I . consumer.mojo
mojo run -I . consumer.mojo

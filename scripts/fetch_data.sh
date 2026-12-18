#!/usr/bin/env bash
# Optional corpus for experimenting beyond the small bundled example.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/TinyStories
base=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
for name in TinyStoriesV2-GPT4-train.txt TinyStoriesV2-GPT4-valid.txt; do
  file="data/TinyStories/$name"
  if [[ ! -s "$file" ]]; then
    curl --fail --location --retry 3 --continue-at - --output "$file.part" "$base/$name"
    mv "$file.part" "$file"
  fi
done

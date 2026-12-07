#!/usr/bin/env bash
# Recompute MolFormer / ESM-2 / pathway text features.
# Requires internet access and downloads the pretrained encoders.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}/models/CPD"

python feature_extractor.py \
  --kg_dir knowledge_graph \
  --output_dir kg_features \
  "$@"

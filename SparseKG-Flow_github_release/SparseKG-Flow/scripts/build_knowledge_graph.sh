#!/usr/bin/env bash
# Rebuild the knowledge graph from drug metadata.
# Requires internet access to ChEMBL / UniProt / STRING / KEGG.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}/models/CPD"

python build_graph.py \
  --metadata drug_metadata.csv \
  --output_dir knowledge_graph \
  "$@"

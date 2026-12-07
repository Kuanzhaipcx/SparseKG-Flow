#!/usr/bin/env bash
# Example prediction/evaluation command for a trained CPD run.
#
# Required environment variables:
#   STATE_ROOT  path to the State repository (contains baselines/)
#   RUN_DIR     training output dir, e.g. ${STATE_ROOT}/debug/cpd_tahoe
set -euo pipefail

: "${STATE_ROOT:?Please export STATE_ROOT=/path/to/state}"
: "${RUN_DIR:?Please export RUN_DIR=/path/to/debug/cpd_tahoe}"

cd "${STATE_ROOT}/baselines"

python -m state_sets_reproduce.train.get_predictions \
  --output-dir "${RUN_DIR}" \
  --checkpoint "${CHECKPOINT:-last.ckpt}" \
  --profile "${PROFILE:-full}"

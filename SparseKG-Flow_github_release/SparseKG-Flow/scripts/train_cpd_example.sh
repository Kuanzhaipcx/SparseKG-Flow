#!/usr/bin/env bash
# Example CPD training command on top of the State training code.
#
# Required environment variables:
#   STATE_ROOT     path to the State repository (contains baselines/)
#   CPD_ROOT       path to the CPD package (this directory copied under
#                  baselines/state_sets_reproduce/models/CPD)
#   CPD_DATA_TOML  task split TOML, e.g. task_unseen_drugs.toml
#
# Optional:
#   OUTPUT_DIR     default: ${STATE_ROOT}/debug
#   RUN_NAME       default: cpd_tahoe
set -euo pipefail

: "${STATE_ROOT:?Please export STATE_ROOT=/path/to/state}"
: "${CPD_ROOT:?Please export CPD_ROOT=/path/to/baselines/state_sets_reproduce/models/CPD}"
: "${CPD_DATA_TOML:?Please export CPD_DATA_TOML=/path/to/task_unseen_drugs.toml}"

OUTPUT_DIR="${OUTPUT_DIR:-${STATE_ROOT}/debug}"
RUN_NAME="${RUN_NAME:-cpd_tahoe}"

cd "${STATE_ROOT}/baselines"

python -m state_sets_reproduce.train \
  data=perturbation_cpd \
  data.kwargs.toml_config_path="${CPD_DATA_TOML}" \
  data.kwargs.embed_key=X_hvg \
  data.kwargs.output_space=gene \
  data.kwargs.basal_mapping_strategy=random \
  data.kwargs.num_workers=8 \
  data.kwargs.batch_col=sample \
  data.kwargs.pert_col=drugname_drugconc \
  data.kwargs.cell_type_key=cell_name \
  data.kwargs.control_pert="[('DMSO_TF', 0.0, 'uM')]" \
  data.kwargs.perturbation_features_file="${CPD_ROOT}/kg_features/drug_features_pertkey.pt" \
  data.kwargs.knowledge_graph_dir="${CPD_ROOT}/knowledge_graph" \
  model=cpd \
  model.kwargs.knowledge_graph_dir="${CPD_ROOT}/knowledge_graph" \
  model.kwargs.protein_feature_cache="${CPD_ROOT}/kg_features/target_features_esm2.pt" \
  model.kwargs.pathway_feature_cache="${CPD_ROOT}/kg_features/pathway_features_text.pt" \
  training=cpd \
  training.batch_size="${BATCH_SIZE:-128}" \
  output_dir="${OUTPUT_DIR}" \
  name="${RUN_NAME}" \
  use_wandb=false

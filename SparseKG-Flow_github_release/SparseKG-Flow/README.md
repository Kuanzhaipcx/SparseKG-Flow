# SparseKG-Flow: A Virtual Cell Generative Architecture Unifying Structural Causal Models and Knowledge Graph Priors for Single-Cell Drug Perturbation Prediction (此存储库所用模型名为初版模型名CPD)

SparseKG-Flow is a perturbation-response model for chemical perturbations. It combines:

1. **Sparse causal encoder** (`encoder.py`, `gate_module.py`)  
   Encodes control expression into `z_content` and maps the drug feature into a
   sparse intervention vector `z_style` with a Gumbel-Softmax top-k gate.
2. **Physio-knowledge adapter** (`adaptor.py`)  
   Propagates information over a heterogeneous `drug → target → pathway`
   knowledge graph with `HeteroConv` + `GATConv`, producing `z_knowledge`.
3. **Causally-guided rectified-flow decoder** (`diffusion_module.py`)  
   Predicts the perturbation delta in residual space, anchored on the control
   expression, with a gene-wise sparse mask.

The trainable entry point is `models/CPD/lightning.py::CPDPerturbationModel`.
It is a PyTorch Lightning module written for the
[State](https://github.com/ArcInstitute/state) training pipeline.

> This repository contains **code and data-processing scripts only**.
> No model checkpoints/weights are included. The `kg_features/*.pt` files are
> precomputed **node feature caches** (MolFormer, ESM-2, MiniLM), not trained
> CPD weights.

### 中文快速开始

1. `pip install -r requirements.txt`，并按 State 官方说明安装 State / `cell_load`。
2. 把 `models/CPD/` 复制到 `state/baselines/state_sets_reproduce/models/CPD/`，
   并在 `models/__init__.py` 中加入 `from .CPD import CPDPerturbationModel`。
3. 应用 `patches/cell_load_cpd.patch`，让 dataloader 额外返回 `drug_ids`。
4. 把 `configs/` 下三个 yaml 复制到 State 对应的 `configs/` 目录，并设置：
   ```bash
   export CPD_ROOT=/abs/path/to/state/baselines/state_sets_reproduce/models/CPD
   export CPD_DATA_TOML=/abs/path/to/task_unseen_drugs.toml
   ```
5. 训练：`bash scripts/train_cpd_example.sh`；
   预测：`bash scripts/predict_cpd_example.sh`。

---

## 1. What is included

```text
CPD/
├── configs/
│   ├── model/cpd.yaml                 # CPD model hyper-parameters
│   ├── training/cpd.yaml              # optimisation / schedule
│   └── data/perturbation_cpd.yaml     # State dataloader config for CPD
├── models/CPD/
│   ├── __init__.py
│   ├── lightning.py                   # CPDPerturbationModel (main entry)
│   ├── encoder.py                     # Module A: sparse causal encoder
│   ├── gate_module.py                 # Gumbel-Softmax sparse gate
│   ├── adaptor.py                     # Module B: heterogeneous KG adapter
│   ├── diffusion_module.py            # Module C: rectified flow + sparse mask
│   ├── feature_extractor.py           # MolFormer / ESM-2 / pathway features
│   ├── build_graph.py                 # drug-target-pathway KG construction
│   ├── patch.py                       # add UniProt IDs to an existing KG
│   ├── drug_metadata.csv              # Tahoe-style drug metadata
│   ├── drug_metadata_sc3.csv          # SciPlex3 drug metadata
│   ├── knowledge_graph/               # bundled KG (nodes.json + edges.json)
│   └── kg_features/                   # bundled precomputed node features
├── data_preprocessing/
│   └── split.py                       # build unseen-cell / unseen-drug TOMLs
├── patches/
│   └── cell_load_cpd.patch            # required cell_load integration
├── scripts/
│   ├── build_knowledge_graph.sh
│   ├── extract_kg_features.sh
│   ├── train_cpd_example.sh
│   └── predict_cpd_example.sh
└── requirements.txt
```

Not included on purpose: ablation variants (`ablation.py`, source-ablated
graphs, ablation summaries), external-validation scripts, checkpoints,
`wandb/` runs, and generated figures.

---

## 2. Dependencies and State setup

CPD reuses State's training loop, data module, checkpointing, and evaluation.
State itself is **not** vendored here.

### 2.1 Install Python dependencies

```bash
pip install -r requirements.txt
```

You also need a working State installation. Follow State's own instructions,
then make sure the `cell_load` package is importable.

### 2.2 Place CPD inside State

Copy the model directory into the State baseline package:

```bash
cp -r models/CPD \
  /path/to/state/baselines/state_sets_reproduce/models/CPD
```

Add the model import to
`baselines/state_sets_reproduce/models/__init__.py`:

```python
from .CPD import CPDPerturbationModel
```

If your State copy currently wraps CPD with an ablation factory, replace that
branch in `baselines/state_sets_reproduce/train/__main__.py` with a direct
constructor:

```python
elif model_type.lower() == "cpd":
    return CPDPerturbationModel(
        input_dim=var_dims["input_dim"],
        output_dim=var_dims["output_dim"],
        pert_dim=var_dims["pert_dim"],
        gene_dim=gene_dim,
        pert_names=var_dims["pert_names"],
        **module_config,
    )
```

### 2.3 Patch `cell_load` so that CPD receives `drug_ids`

CPD needs one extra batch field, `drug_ids` (the KG node id of each
perturbation). The dataloader must also know where `nodes.json` lives.
Apply the bundled patch:

```bash
# If you work from a cell-load source checkout:
cd /path/to/cell-load/src
git apply /path/to/CPD/patches/cell_load_cpd.patch
pip install -e .

# If cell-load is already installed in site-packages:
cd "$(python -c 'import cell_load, os; print(os.path.dirname(os.path.dirname(cell_load.__file__)))')"
patch -p1 < /path/to/CPD/patches/cell_load_cpd.patch
```

The patch does three things:

1. adds a `knowledge_graph_dir` constructor argument;
2. loads `drug name → DRUG_X` from `knowledge_graph/nodes.json`;
3. wraps the collate function so every batch contains `drug_ids`.

`pert_emb` (the 768-d drug feature) is already produced by State when
`data.kwargs.perturbation_features_file` is set.

### 2.4 Configure paths

The configs use `${oc.env:CPD_ROOT}` so that no absolute path is hard-coded:

```bash
export CPD_ROOT=/path/to/state/baselines/state_sets_reproduce/models/CPD
export CPD_DATA_TOML=/path/to/task_unseen_drugs.toml
```

Copy the configs into State:

```bash
cp configs/model/cpd.yaml     /path/to/state/baselines/state_sets_reproduce/configs/model/
cp configs/training/cpd.yaml  /path/to/state/baselines/state_sets_reproduce/configs/training/
cp configs/data/perturbation_cpd.yaml \
   /path/to/state/baselines/state_sets_reproduce/configs/data/
```

---

## 3. Data preparation

CPD expects State-style `.h5ad` data with:

- an expression embedding (default `X_hvg`, 5000 HVGs);
- a perturbation column (default `drugname_drugconc`, Tahoe format
  `[('Drug', dose, 'uM')]`);
- a cell-type column (`cell_name`);
- a batch column (`sample`);
- a control label (`DMSO_TF`).

### 3.1 Build train/test task TOMLs

`data_preprocessing/split.py` generates zero-shot/few-shot splits for unseen
cells and unseen drugs:

```bash
python data_preprocessing/split.py \
  --metadata_parquet /path/to/obs_metadata.parquet \
  --data_h5 /path/to/tahoe_h5_dir \
  --output_dir /path/to/splits \
  --n_test_cells 10 \
  --n_test_drugs 50
```

This produces `task_unseen_cells.toml` and `task_unseen_drugs.toml`. Point
`CPD_DATA_TOML` to the task you want to train on.

### 3.2 Drug features (`pert_emb`)

The dataloader needs a `dict[str, Tensor]` mapping **the raw perturbation
string** to a 768-d MolFormer feature:

```text
kg_features/drug_features_pertkey.pt
  key:   "[('Bortezomib', 0.5, 'uM')]"
  value: FloatTensor[768]
```

`kg_features/drug_features_molformer.pt` is the same kind of cache but keyed by
KG node id (`DRUG_0`, `DRUG_1`, ...); it is useful when building the knowledge
graph. For a new dataset, run `feature_extractor.py` to obtain MolFormer
features from the SMILES in your drug metadata, then remap the keys to the
perturbation strings used in your `pert_col`.

### 3.3 Knowledge graph

Two options:

**A. Use the bundled graph (recommended for the Tahoe setup)**

```text
models/CPD/knowledge_graph/
├── nodes.json    # drug / target / pathway nodes
├── edges.json    # drug→target and target→pathway edges
└── statistics_report.txt
```

**B. Rebuild it from scratch**

```bash
# Edit drug_metadata.csv if needed. Online APIs are queried.
bash scripts/build_knowledge_graph.sh

# Add / refresh UniProt IDs on an existing graph
python models/CPD/patch.py --graph_dir models/CPD/knowledge_graph
```

The builder uses ChEMBL for drug–target edges and STRING + KEGG for
target–pathway edges. Network access and patience are required.

### 3.4 Node features

The bundled caches are already aligned with the bundled graph:

```text
kg_features/
├── drug_features_molformer.pt   # 379 x 768, MolFormer, key = DRUG_X
├── drug_features_pertkey.pt     # 970 x 768, MolFormer, key = raw perturbation
├── target_features_esm2.pt      # 1280-d ESM-2, key = UniProt / target id
└── pathway_features_text.pt     # 384-d MiniLM, key = PATHWAY_*
```

To regenerate them:

```bash
# Optional: provide a UniProt FASTA to avoid online sequence lookup
bash scripts/extract_kg_features.sh --uniprot_fasta /path/to/uniprot.fasta
```

Missing target/pathway keys fall back to random vectors at runtime, so a small
coverage gap does not crash training.

---

## 4. Training

Minimal command (also see `scripts/train_cpd_example.sh`):

```bash
cd /path/to/state/baselines

python -m state_sets_reproduce.train \
  data=perturbation_cpd \
  data.kwargs.toml_config_path="$CPD_DATA_TOML" \
  data.kwargs.embed_key=X_hvg \
  data.kwargs.output_space=gene \
  data.kwargs.perturbation_features_file="$CPD_ROOT/kg_features/drug_features_pertkey.pt" \
  data.kwargs.knowledge_graph_dir="$CPD_ROOT/knowledge_graph" \
  model=cpd \
  model.kwargs.knowledge_graph_dir="$CPD_ROOT/knowledge_graph" \
  model.kwargs.protein_feature_cache="$CPD_ROOT/kg_features/target_features_esm2.pt" \
  model.kwargs.pathway_feature_cache="$CPD_ROOT/kg_features/pathway_features_text.pt" \
  training=cpd \
  training.batch_size=128 \
  output_dir=/path/to/debug \
  name=cpd_tahoe \
  use_wandb=false
```

Or:

```bash
export STATE_ROOT=/path/to/state
export CPD_ROOT=/path/to/state/baselines/state_sets_reproduce/models/CPD
export CPD_DATA_TOML=/path/to/task_unseen_drugs.toml
bash scripts/train_cpd_example.sh
```

Important knobs:

| Argument | Meaning |
| --- | --- |
| `model.kwargs.x_dimension` | must equal the number of HVGs used by the data |
| `training.batch_size` | original 2048; lower it for a single GPU |
| `training.max_steps` | original 250000 |
| `model.kwargs.latent_dimension` | 256 |
| `model.kwargs.sparse_top_k` | number of active gate dimensions (10) |
| `model.kwargs.lr` / `weight_decay` | 1e-4 / 1e-5 |

The model writes `config.yaml` and checkpoints under
`${output_dir}/${name}/`, exactly like other State baselines.

---

## 5. Prediction / evaluation

```bash
cd /path/to/state/baselines

python -m state_sets_reproduce.train.get_predictions \
  --output-dir /path/to/debug/cpd_tahoe \
  --checkpoint last.ckpt \
  --profile full
```

Or:

```bash
export STATE_ROOT=/path/to/state
export RUN_DIR=/path/to/state/debug/cpd_tahoe
bash scripts/predict_cpd_example.sh
```

`CPDPerturbationModel.predict_step` now uses the control expression, drug
feature and `drug_ids` only; the observed target expression is returned for
evaluation but is **not** used in the prediction.

---

## 6. Input/output contract

Inside `training_step` / `predict_step` the batch must contain:

| Key | Shape | Description |
| --- | --- | --- |
| `ctrl_cell_emb` | `[B, x_dimension]` | control expression |
| `pert_cell_emb` | `[B, x_dimension]` | target expression (training / eval only) |
| `pert_emb` | `[B, 768]` | MolFormer drug feature |
| `drug_ids` | `list[str]` | KG node id, e.g. `DRUG_12` |

`CPDPerturbationModel` returns `(predicted_expr, extra)` where `extra` contains
`z_content`, `z_style`, `z_knowledge`, and `gates`.

---

## 7. Troubleshooting

- **`KnowledgeGraphManager: FileNotFoundError nodes.json`**  
  `knowledge_graph_dir` is wrong. Set it in both the data config and the model
  config.

- **`CPD模型需要 pert_emb 和 drug_ids`**  
  The `cell_load` patch was not applied, or
  `perturbation_features_file` is not set.

- **`KeyError` / all-zero drug features**  
  The keys in `drug_features_pertkey.pt` must exactly match the perturbation
  strings in `pert_col`, including dose and unit.

- **CUDA OOM**  
  Reduce `training.batch_size` and/or `model.kwargs.x_dimension`.

- **Slow first batch**  
  Loading ESM-2/MolFormer feature caches and building drug subgraphs is done
  lazily. For evaluation, use `precompute_knowledge_vectors(dataloader, device)`
  once before prediction.

---

## 8. Data sources

- Drug–target associations: ChEMBL
- Protein annotations / sequences: UniProt
- Pathways: STRING and KEGG
- Drug structures: metadata CSV (SMILES), PubChem CIDs
- Drug features: MolFormer (`ibm/MoLFormer-XL-both-10pct`)
- Target features: ESM-2 (`facebook/esm2_t33_650M_UR50D`)
- Pathway features: `all-MiniLM-L6-v2`

Please respect the licenses and terms of use of the original databases and
pretrained models.

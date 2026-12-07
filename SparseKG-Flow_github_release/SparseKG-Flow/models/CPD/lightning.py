import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import pearsonr
import math
import json
import os
import logging
from tqdm import tqdm
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default data locations are resolved relative to this package so that the
# bundled knowledge graph and feature caches work without editing paths.
_CPD_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))

from ..base import PerturbationModel

from .gate_module import GumbelSoftmaxGate
from .encoder import SparseCausalEncoder
from .adaptor import PhysioKnowledgeAdapter
from .diffusion_module import RectifiedFlowDiffusion, GeneSparseMask

# 导入知识图谱加载器
try:
    from torch_geometric.nn import GATConv, HeteroConv
    from torch_geometric.data import HeteroData

    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    print("Warning: PyTorch Geometric not available. Knowledge graph will be disabled.")


# ============================================================================
# Knowledge Graph Loader
# ============================================================================

class KnowledgeGraphManager:

    def __init__(self, graph_dir: str):
        self.graph_dir = graph_dir
        self._load_graph()

    def _load_graph(self):
        # 加载原始数据
        with open(os.path.join(self.graph_dir, 'nodes.json'), 'r') as f:
            self.nodes = json.load(f)
        with open(os.path.join(self.graph_dir, 'edges.json'), 'r') as f:
            self.edges = json.load(f)

        # 节点名称 -> 整数索引（直接从nodes.json的key顺序建立）
        self.drug_to_idx    = {k: i for i, k in enumerate(self.nodes['drug'].keys())}
        self.target_to_idx  = {k: i for i, k in enumerate(self.nodes['target'].keys())}
        self.pathway_to_idx = {k: i for i, k in enumerate(self.nodes['pathway'].keys())}
        # Cache files use target UniProt IDs and pathway node IDs as keys,
        # while subgraphs carry compact integer indices. Keep the reverse
        # lookup tables so feature retrieval uses the cache's actual keys.
        self.target_node_ids = list(self.nodes['target'].keys())
        self.pathway_node_ids = list(self.nodes['pathway'].keys())
        self.target_feature_keys = [
            self.nodes['target'][node_id].get('uniprot_id') or node_id
            for node_id in self.target_node_ids
        ]
        self.pathway_feature_keys = list(self.pathway_node_ids)

        # 药物真实名称(小写) -> DRUG_X
        self.name_to_drug_id = {}
        for drug_id, info in self.nodes['drug'].items():
            name = info.get('name', '').strip().lower()
            if name:
                self.name_to_drug_id[name] = drug_id

        # drug_id(DRUG_X) -> 该药物的所有靶点整数索引列表
        # 直接从edges.json建立，避免使用hetero_data的float edge_index
        self.drug_to_targets: Dict[str, List[int]] = {}
        for edge in self.edges['drug_target']:
            drug_name, target_name = edge[0], edge[1]
            if drug_name not in self.drug_to_targets:
                self.drug_to_targets[drug_name] = []
            if target_name in self.target_to_idx:
                self.drug_to_targets[drug_name].append(
                    self.target_to_idx[target_name]
                )

        # target整数索引 -> 该靶点的所有pathway整数索引列表
        self.target_to_pathways: Dict[int, List[int]] = {}
        for edge in self.edges['target_pathway']:
            target_name, pathway_name = edge[0], edge[1]
            if target_name in self.target_to_idx and pathway_name in self.pathway_to_idx:
                t_idx = self.target_to_idx[target_name]
                p_idx = self.pathway_to_idx[pathway_name]
                if t_idx not in self.target_to_pathways:
                    self.target_to_pathways[t_idx] = []
                self.target_to_pathways[t_idx].append(p_idx)

        print(f"✓ 知识图谱加载完成: "
              f"{len(self.drug_to_idx)}药物, "
              f"{len(self.target_to_idx)}靶点, "
              f"{len(self.pathway_to_idx)}通路, "
              f"{len(self.edges['drug_target'])}药物-靶点边, "
              f"{len(self.edges['target_pathway'])}靶点-通路边")

    def resolve_drug_id(self, raw_drug_id: str) -> Optional[str]:
        """扰动字符串 -> DRUG_X"""
        import ast, re
        try:
            parsed = ast.literal_eval(raw_drug_id)
            if isinstance(parsed, list) and len(parsed) > 0:
                drug_name = str(parsed[0][0]).strip()
            else:
                drug_name = raw_drug_id
        except Exception:
            match = re.search(r"\('([^']+)'", raw_drug_id)
            drug_name = match.group(1).strip() if match else raw_drug_id

        # 精确匹配
        result = self.name_to_drug_id.get(drug_name.lower())
        if result:
            return result

        return None

    def get_drug_subgraph(self, raw_drug_id: str) -> HeteroData:
        """构建单个药物的子图，edge_index全部使用正确的int64类型"""
        drug_id = self.resolve_drug_id(raw_drug_id)

        if drug_id is None or drug_id not in self.drug_to_targets:
            return self._create_empty_subgraph()

        target_indices = self.drug_to_targets.get(drug_id, [])
        if not target_indices:
            return self._create_empty_subgraph()

        # 收集pathway索引
        pathway_indices_set = set()
        for t_idx in target_indices:
            for p_idx in self.target_to_pathways.get(t_idx, []):
                pathway_indices_set.add(p_idx)
        pathway_indices = list(pathway_indices_set)

        # 重新映射到子图局部索引
        target_old_to_new = {old: new for new, old in enumerate(target_indices)}
        pathway_old_to_new = {old: new for new, old in enumerate(pathway_indices)}
        drug_idx_global = self.drug_to_idx[drug_id]

        # 构建子图
        subgraph = HeteroData()
        subgraph['drug'].num_nodes = 1
        subgraph['target'].num_nodes = len(target_indices)
        subgraph['pathway'].num_nodes = len(pathway_indices)

        # drug->target 正向边
        dt_src = [0] * len(target_indices)
        dt_dst = list(range(len(target_indices)))
        subgraph['drug', 'binds', 'target'].edge_index = torch.tensor(
            [dt_src, dt_dst], dtype=torch.long  # ← 明确指定long
        )

        # target->drug 反向边（让drug节点能接收靶点信息）
        subgraph['target', 'bound_by', 'drug'].edge_index = torch.tensor(
            [dt_dst, dt_src], dtype=torch.long
        )

        # target->pathway 边
        if pathway_indices:
            tp_src, tp_dst = [], []
            for t_old, t_new in target_old_to_new.items():
                for p_old in self.target_to_pathways.get(t_old, []):
                    if p_old in pathway_old_to_new:
                        tp_src.append(t_new)
                        tp_dst.append(pathway_old_to_new[p_old])
            if tp_src:
                subgraph['target', 'regulates', 'pathway'].edge_index = torch.tensor(
                    [tp_src, tp_dst], dtype=torch.long
                )

        # 保存原始索引供特征提取使用
        subgraph.target_indices  = torch.tensor(target_indices,  dtype=torch.long)
        subgraph.pathway_indices = torch.tensor(pathway_indices, dtype=torch.long)
        subgraph.drug_idx        = drug_idx_global

        return subgraph

    def _create_empty_subgraph(self) -> HeteroData:
        """创建空子图（用于没有靶点信息的药物）"""
        subgraph = HeteroData()
        subgraph['drug'].num_nodes = 1
        subgraph['target'].num_nodes = 0
        subgraph['pathway'].num_nodes = 0
        subgraph.target_indices = torch.tensor([])
        subgraph.pathway_indices = torch.tensor([])
        return subgraph

    def get_batch_subgraphs(self, drug_ids: List[str]) -> List[HeteroData]:
        """批量获取药物子图"""
        return [self.get_drug_subgraph(drug_id) for drug_id in drug_ids]


# ============================================================================
# Feature Extractors (Placeholder for MolFormer & ESM-2)
# ============================================================================

class ProteinFeatureCache:
    """
    蛋白质特征缓存
    预先计算ESM-2特征并缓存
    """

    def __init__(self, cache_file: Optional[str] = None):
        self.cache_file = cache_file
        self.features = {}
        self.index_keys = None
        self.hit_count = 0
        self.miss_count = 0
        if cache_file and os.path.exists(cache_file):
            self._load(cache_file)

    def _load(self, cache_file: str):
        self.features = torch.load(cache_file)
        self.cache_file = cache_file
        print(f"✓ 加载蛋白质特征缓存: {len(self.features)} 个蛋白质 <- {cache_file}")

    def switch_dataset(self, new_cache_file: str):
        """切换到新数据集，清除旧缓存并加载新特征"""
        self.features.clear()
        if new_cache_file and os.path.exists(new_cache_file):
            self._load(new_cache_file)
        else:
            print(f"Warning: 缓存文件不存在: {new_cache_file}，将使用随机特征 fallback")

    def set_index_keys(self, index_keys: List[str]):
        """Map graph integer node indices to cache identifiers."""
        self.index_keys = list(index_keys)

    def reset_stats(self):
        self.hit_count = 0
        self.miss_count = 0

    def stats(self) -> Dict[str, int]:
        return {"hits": self.hit_count, "misses": self.miss_count}

    def get_features(self, target_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        获取蛋白质特征

        Args:
            target_ids: [N] 靶点索引
            device: 目标设备

        Returns:
            features: [N, 1280] ESM-2特征
        """
        features = []
        for tid in target_ids.cpu().numpy():
            index = int(tid)
            key = (
                self.index_keys[index]
                if self.index_keys is not None and index < len(self.index_keys)
                else index
            )
            if key in self.features:
                self.hit_count += 1
                features.append(self.features[key])
            else:
                self.miss_count += 1
                # 使用随机特征作为fallback
                features.append(torch.randn(1280))

        return torch.stack(features).to(device)

    def save_cache(self, save_path: str):
        """保存缓存"""
        torch.save(self.features, save_path)
        print(f"✓ 保存蛋白质特征缓存: {save_path}")


class PathwayFeatureCache:
    """
    通路特征缓存
    """

    def __init__(self, pathway_dim: int = 512, cache_file: Optional[str] = None):
        self.pathway_dim = pathway_dim
        self.cache_file = cache_file
        self.features = {}
        self.index_keys = None
        self.hit_count = 0
        self.miss_count = 0
        if cache_file and os.path.exists(cache_file):
            self._load(cache_file)

    def _load(self, cache_file: str):
        self.features = torch.load(cache_file)
        self.cache_file = cache_file
        print(f"✓ 加载通路特征缓存: {len(self.features)} 个通路 <- {cache_file}")

    def switch_dataset(self, new_cache_file: str):
        """切换到新数据集，清除旧缓存并加载新特征"""
        self.features.clear()
        if new_cache_file and os.path.exists(new_cache_file):
            self._load(new_cache_file)
        else:
            print(f"Warning: 缓存文件不存在: {new_cache_file}，将使用随机特征 fallback")

    def set_index_keys(self, index_keys: List[str]):
        """Map graph integer node indices to cache identifiers."""
        self.index_keys = list(index_keys)

    def reset_stats(self):
        self.hit_count = 0
        self.miss_count = 0

    def stats(self) -> Dict[str, int]:
        return {"hits": self.hit_count, "misses": self.miss_count}

    def get_features(self, pathway_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        获取通路特征

        Args:
            pathway_ids: [N] 通路索引
            device: 目标设备

        Returns:
            features: [N, pathway_dim] 通路特征
        """
        features = []
        for pid in pathway_ids.cpu().numpy():
            index = int(pid)
            key = (
                self.index_keys[index]
                if self.index_keys is not None and index < len(self.index_keys)
                else index
            )
            if key in self.features:
                self.hit_count += 1
                features.append(self.features[key])
            else:
                self.miss_count += 1
                # 使用随机特征作为fallback
                features.append(torch.randn(self.pathway_dim))

        return torch.stack(features).to(device)

class CPDPerturbationModel(PerturbationModel):
    """
    CPD 模型的完整版 PyTorch Lightning 实现
    集成真实的Drug-Target-Pathway知识图谱
    """

    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            pert_dim: int,
            gene_dim: int,
            pert_names: List[str],
            # CPD 特定参数
            x_dimension: int = 5000,
            latent_dimension: int = 256,
            gene_embed_dim: int = 512,
            drug_dimension: int = 768,
            target_dimension: int = 1280,
            pathway_dimension: int = 384,
            n_transformer_layers: int = 6,
            n_attention_heads: int = 8,
            sparse_top_k: int = 10,
            # 知识图谱路径（默认指向本包自带的数据）
            knowledge_graph_dir: str = os.path.join(_CPD_PACKAGE_DIR, "knowledge_graph"),
            protein_feature_cache: str = os.path.join(
                _CPD_PACKAGE_DIR, "kg_features", "target_features_esm2.pt"
            ),
            pathway_feature_cache: str = os.path.join(
                _CPD_PACKAGE_DIR, "kg_features", "pathway_features_text.pt"
            ),
            # 训练参数
            lr: float = 1e-4,
            weight_decay: float = 1e-5,
            beta_sparsity: float = 0.001,
            # 微调控制
            freeze_encoder_adapter: bool = False,
            # 其他参数
            embed_key: str = "X_pca",
            output_space: str = "gene",
            gene_names: List[str] = None,
            control_pert: str = "control",
            hidden_dim=None,
            **kwargs
    ):
        super().__init__(
            input_dim=input_dim,
            hidden_dim=[gene_embed_dim],
            output_dim=output_dim,
            pert_dim=pert_dim,
            output_space=output_space,
            **kwargs,
        )
        self.save_hyperparameters()
        self._z_knowledge_cache: Dict[str, torch.Tensor] = {}

        # 加载知识图谱
        self.kg_manager = KnowledgeGraphManager(knowledge_graph_dir)

        # 加载蛋白质和通路特征缓存
        self.protein_cache = ProteinFeatureCache(protein_feature_cache)
        self.pathway_cache = PathwayFeatureCache(
            pathway_dim=pathway_dimension,
            cache_file=pathway_feature_cache
        )
        self._configure_feature_cache_keys()

        self._build_networks()

        if freeze_encoder_adapter:
            for param in self.causal_encoder.parameters():
                param.requires_grad = False
            for param in self.knowledge_adapter.parameters():
                param.requires_grad = False
            # Unfreeze LayerNorm in cell_encoder (recalibrated) + adapter output layers
            for module in self.causal_encoder.cell_encoder.modules():
                if isinstance(module, torch.nn.LayerNorm):
                    for param in module.parameters():
                        param.requires_grad = True
            for param in self.knowledge_adapter.output_proj.parameters():
                param.requires_grad = True
            for param in self.knowledge_adapter.fusion.parameters():
                param.requires_grad = True

    def _configure_feature_cache_keys(self):
        """Connect compact graph indices to cache string identifiers."""
        self.protein_cache.set_index_keys(self.kg_manager.target_feature_keys)
        self.pathway_cache.set_index_keys(self.kg_manager.pathway_feature_keys)

    def feature_cache_stats(self) -> Dict[str, Dict[str, int]]:
        return {
            "target": self.protein_cache.stats(),
            "pathway": self.pathway_cache.stats(),
        }

    def reset_feature_cache_stats(self):
        self.protein_cache.reset_stats()
        self.pathway_cache.reset_stats()

    def switch_dataset(
            self,
            protein_cache_file: Optional[str] = None,
            pathway_cache_file: Optional[str] = None,
            knowledge_graph_dir: Optional[str] = None,
    ):
        """
        切换到新数据集时调用，自动清除所有与数据集相关的缓存。

        Args:
            protein_cache_file:    新数据集的蛋白质特征文件（.pt）
            pathway_cache_file:    新数据集的通路特征文件（.pt）
            knowledge_graph_dir:   新数据集的知识图谱目录（含 nodes.json/edges.json）
        """
        # 1. 清空知识向量的推理缓存（最容易被遗忘的）
        self._z_knowledge_cache.clear()

        # 2. 切换蛋白质特征
        if protein_cache_file is not None:
            self.protein_cache.switch_dataset(protein_cache_file)

        # 3. 切换通路特征
        if pathway_cache_file is not None:
            self.pathway_cache.switch_dataset(pathway_cache_file)

        # 4. 可选：切换知识图谱结构本身
        if knowledge_graph_dir is not None:
            self.kg_manager = KnowledgeGraphManager(knowledge_graph_dir)

        self._configure_feature_cache_keys()
        self.reset_feature_cache_stats()
        print("✓ 数据集切换完成，所有特征缓存已更新")

    def _log_normalize_expression(self, X, target_sum=1e4):
        if X.max() <= 25.0:
            X = torch.exp(X) - 1

        # 裁剪负值，避免NaN
        X = torch.clamp(X, min=0.0)

        counts_per_cell = X.sum(dim=1, keepdim=True)
        counts_per_cell = torch.where(
            counts_per_cell > 0,
            counts_per_cell,
            torch.ones_like(counts_per_cell)
        )
        counts_per_cell = counts_per_cell / target_sum
        X = torch.true_divide(X, counts_per_cell)
        X = torch.log(X + 1)
        return X

    def _build_networks(self):
        """构建网络组件"""

        # Module A: 稀疏因果编码器
        self.causal_encoder = SparseCausalEncoder(
            n_genes=self.hparams.x_dimension,
            gene_embed_dim=self.hparams.gene_embed_dim,
            latent_dim=self.hparams.latent_dimension,
            drug_encoder_dim=self.hparams.drug_dimension,
            n_layers=self.hparams.n_transformer_layers,
            n_heads=self.hparams.n_attention_heads,
            dropout=0.1,
            sparse_top_k=self.hparams.sparse_top_k
        )

        # Module B: 生物物理知识适配器（完整版）
        self.knowledge_adapter = PhysioKnowledgeAdapter(
            drug_feat_dim=self.hparams.drug_dimension,
            target_feat_dim=self.hparams.target_dimension,
            pathway_feat_dim=self.hparams.pathway_dimension,
            hidden_dim=self.hparams.latent_dimension,
            num_heads=4,
            num_layers=2,
            dropout=0.1
        )

        # Module C: 因果引导的扩散解码器
        self.diffusion_decoder = RectifiedFlowDiffusion(
            n_genes=self.hparams.x_dimension,
            latent_dim=self.hparams.latent_dimension,
            hidden_dim=512,  # 可调，比 UNet 参数少很多
            n_blocks=6,
            dropout=0.1,
        )
        self.gene_sparse_mask = GeneSparseMask(
            n_genes=self.hparams.x_dimension,
            drug_dim=self.hparams.drug_dimension,
            latent_dim=self.hparams.latent_dimension
        )


    def _extract_knowledge_vectors(
            self,
            drug_ids: List[str],
            drug_features: torch.Tensor
    ) -> torch.Tensor:
        """
        提取批次中所有药物的知识向量

        Args:
            drug_ids: List[str] 药物ID列表
            drug_features: [batch, drug_dim] 药物特征

        Returns:
            z_knowledge_batch: [batch, latent_dim] 批次知识向量
        """
        batch_size = len(drug_ids)
        device = drug_features.device

        z_knowledge_list = []

        for i, drug_id in enumerate(drug_ids):
            if drug_id in self._z_knowledge_cache:
                z_knowledge_list.append(self._z_knowledge_cache[drug_id])
                continue
            # 1. 获取该药物的子图
            subgraph = self.kg_manager.get_drug_subgraph(drug_id)

            # 2. 提取当前药物的特征
            drug_feat = drug_features[i:i + 1]  # [1, drug_dim]

            # 3. 获取靶点和通路特征
            if subgraph['target'].num_nodes > 0:
                target_features = self.protein_cache.get_features(
                    subgraph.target_indices, device
                )  # [N_targets, 1280]
            else:
                target_features = torch.empty(0, self.hparams.target_dimension, device=device)

            if subgraph['pathway'].num_nodes > 0:
                pathway_features = self.pathway_cache.get_features(
                    subgraph.pathway_indices, device
                )  # [N_pathways, 512]
            else:
                pathway_features = torch.empty(0, self.hparams.pathway_dimension, device=device)

            # 4. 通过知识适配器提取知识向量
            z_knowledge = self.knowledge_adapter(
                subgraph,
                drug_feat,
                target_features,
                pathway_features
            )  # [1, latent_dim]
            # self._z_knowledge_cache[drug_id] = z_knowledge.detach()

            z_knowledge_list.append(z_knowledge)

        # 拼接成batch
        z_knowledge_batch = torch.cat(z_knowledge_list, dim=0)  # [batch, latent_dim]

        return z_knowledge_batch

    def forward(
            self,
            expr: torch.Tensor,
            pert_emb: torch.Tensor,
            drug_ids: List[str],
            target_expr: Optional[torch.Tensor] = None,
            **kwargs
    ) -> Tuple[torch.Tensor, Dict]:
        """
        完整版前向传播

        Args:
            expr: (batch_size, x_dimension) - 未扰动的基因表达
            pert_emb: (batch_size, drug_dimension) - 药物嵌入 (MolFormer特征)
            drug_ids: List[str] - 药物ID列表（用于检索知识图谱）
            target_expr: (batch_size, x_dimension) - 目标表达（训练时）

        Returns:
            predicted_expr, additional_outputs
        """

        # Step 1: 因果编码
        z_content, z_style, gates = self.causal_encoder(
            expr, pert_emb, training=self.training
        )

        # Step 2: 知识图谱编码（完整版）
        z_knowledge = self._extract_knowledge_vectors(drug_ids, pert_emb)

        # Step 3: 扩散生成/训练
        if target_expr is not None:
            diffusion_loss = self.diffusion_decoder(
                target_expr, z_content, z_style, z_knowledge, ctrl_expr=expr
            )

            additional_outputs = {
                'diffusion_loss': diffusion_loss,
                'gates': gates,
                'z_content': z_content,
                'z_style': z_style,
                'z_knowledge': z_knowledge
            }

            with torch.no_grad():
                predicted_expr = self.diffusion_decoder.sample(
                    z_content, z_style, z_knowledge, ctrl_expr=expr
                )
                delta = predicted_expr - expr
                # 用稀疏掩码过滤 delta，让模型集中在显著基因上
                mask = self.gene_sparse_mask(pert_emb, z_knowledge)
                mask_scale = 0.2 + 0.8 * mask  # 值域 [0.2, 1.0]
                delta_masked = delta * mask_scale
                predicted_expr = expr + delta_masked

            return predicted_expr, additional_outputs

        else:
            # 纯推理：不需要 target_expr，直接从 control 表达 + 药物条件采样
            predicted_expr = self.diffusion_decoder.sample(
                z_content, z_style, z_knowledge, ctrl_expr=expr
            )
            # 与训练分支保持一致：用稀疏掩码过滤预测偏移
            mask = self.gene_sparse_mask(pert_emb, z_knowledge)
            mask_scale = 0.2 + 0.8 * mask  # 值域 [0.2, 1.0]
            predicted_expr = expr + (predicted_expr - expr) * mask_scale

            additional_outputs = {
                'gates': gates,
                'z_content': z_content,
                'z_style': z_style,
                'z_knowledge': z_knowledge
            }

            return predicted_expr, additional_outputs

    def _compute_loss(
            self,
            expr: torch.Tensor,
            pred: torch.Tensor,
            target: torch.Tensor,
            pert_emb: torch.Tensor,
            z_knowledge: torch.Tensor,
            additional_outputs: Dict
    ) -> Tuple[torch.Tensor, Dict]:
        """计算损失"""

        diffusion_loss = additional_outputs['diffusion_loss']
        sparsity_loss = self.causal_encoder.drug_gate.l1_weight
        # 改为：log 压缩 + 软阈值，保留大基因的优先级但不过于集中
        de_weight = torch.log1p((target - expr).abs())  # log 压缩尖锐分布
        de_weight = de_weight / de_weight.mean()  # 归一化
        weighted_recon = ((pred - target) ** 2 * de_weight).mean()

        # 真实显著位置的掩码（变化超过阈值的基因）
        # sig_mask = ((target - expr).abs() > 0.1).float()
        # 对这些位置的预测误差额外惩罚
        # sig_loss = (((pred - target) ** 2) * sig_mask).mean()
        # mean_loss = F.mse_loss(pred.mean(dim=-1), target.mean(dim=-1))
        # std_loss = F.mse_loss(pred.std(dim=-1), target.std(dim=-1))
        # dist_loss = mean_loss + 0.1 * std_loss
        # threshold = 0.1
        # pred_sig_soft = torch.sigmoid((pred - expr).abs() / threshold - 1)
        # real_sig_soft = torch.sigmoid((target - expr).abs() / threshold - 1)

        # 惩罚预测的显著性总量少于真实值
        # count_loss = F.relu(real_sig_soft.sum(dim=-1) - pred_sig_soft.sum(dim=-1)).mean()
        mask = self.gene_sparse_mask(pert_emb, additional_outputs['z_knowledge'])
        sparsity_mask_loss = mask.mean()  # L1 正则，推动掩码稀疏

        total_loss = (
                diffusion_loss  # 主损失，不动
                + self.hparams.beta_sparsity * sparsity_loss  # 门控稀疏，不动
                + 0.05 * weighted_recon  # log1p 加权 MSE，保留
                + 0.001 * sparsity_mask_loss  # 新增掩码稀疏
        )

        loss_dict = {
            'loss': total_loss,
            'diffusion_loss': diffusion_loss,
            'sparsity_loss': sparsity_loss,
            'recon_loss': weighted_recon,
            'sparsity_mask_loss': sparsity_mask_loss
        }

        return total_loss, loss_dict

    @torch.no_grad()
    def precompute_knowledge_vectors(self, dataloader, device):
        """推理前调用一次，预计算所有drug的知识向量"""
        # 清空旧缓存（训练时已填充的向量用的是训练中间权重，需重算）

        # 第一步：收集所有唯一drug_id及其pert_emb
        drug_id_to_emb: Dict[str, torch.Tensor] = {}

        # Use num_workers=0 to avoid CUDA initialization error in forked workers
        from torch.utils.data import DataLoader as _DL
        single_proc_loader = _DL(
            dataloader.dataset,
            batch_sampler=dataloader.batch_sampler,
            collate_fn=dataloader.collate_fn,
            num_workers=0,
            pin_memory=False,
        )

        # 只需要收集KG中存在的药物，一旦全部收集完即可停止
        total_kg_drugs = len(self.kg_manager.drug_to_idx)
        collected_kg_drug_ids: set = set()
        logger.info("扫描dataloader收集drug_id...")
        for batch in tqdm(single_proc_loader, desc="收集drug_ids"):
            drug_ids = batch.get('drug_ids', [])
            pert_emb = batch.get('pert_emb')
            if pert_emb is None:
                continue
            pert_emb = pert_emb.to(device)
            for i, drug_id in enumerate(drug_ids):
                if drug_id not in drug_id_to_emb:
                    drug_id_to_emb[drug_id] = pert_emb[i:i + 1].clone()
                    resolved = self.kg_manager.resolve_drug_id(drug_id)
                    if resolved is not None:
                        collected_kg_drug_ids.add(resolved)
            # 一旦KG中所有药物都收集完，提前退出
            if len(collected_kg_drug_ids) >= total_kg_drugs:
                break

        # 第二步：批量计算知识向量
        logger.info(f"计算 {len(drug_id_to_emb)} 个药物的知识向量...")
        for drug_id, drug_feat in tqdm(drug_id_to_emb.items(), desc="计算知识向量"):
            if drug_id in self._z_knowledge_cache:
                continue

            subgraph = self.kg_manager.get_drug_subgraph(drug_id)

            target_features = (
                self.protein_cache.get_features(subgraph.target_indices, device)
                if subgraph['target'].num_nodes > 0
                else torch.empty(0, self.hparams.target_dimension, device=device)
            )
            pathway_features = (
                self.pathway_cache.get_features(subgraph.pathway_indices, device)
                if subgraph['pathway'].num_nodes > 0
                else torch.empty(0, self.hparams.pathway_dimension, device=device)
            )

            z_knowledge = self.knowledge_adapter(
                subgraph, drug_feat, target_features, pathway_features
            )
            self._z_knowledge_cache[drug_id] = z_knowledge.detach()

        logger.info(f"预计算完成，共缓存 {len(self._z_knowledge_cache)} 个药物知识向量")

    def training_step(self, batch, batch_idx):
        """训练步骤"""
        expr = batch['ctrl_cell_emb']
        expr_target = batch['pert_cell_emb']
        pert_emb = batch.get('pert_emb', None)
        drug_ids = batch.get('drug_ids', None)

        if pert_emb is None or drug_ids is None:
            raise ValueError("CPD模型需要 pert_emb 和 drug_ids")

        # 前向传播
        pred, additional_outputs = self(
            expr, pert_emb, drug_ids, target_expr=expr_target
        )

        # 计算损失
        loss, loss_dict = self._compute_loss(expr, pred, expr_target, pert_emb, additional_outputs['z_knowledge'], additional_outputs)

        # 温度退火
        if batch_idx % 100 == 0:
            total_steps = self.trainer.max_steps or 10000
            self.causal_encoder.drug_gate.anneal_temperature(
                self.global_step, total_steps
            )

        # 记录
        for key, value in loss_dict.items():
            self.log(f'train_{key}', value, on_step=True, on_epoch=True,
                     prog_bar=True, sync_dist=True)

        self.log('temperature', self.causal_encoder.drug_gate.tau,
                 prog_bar=False, sync_dist=True)

        return loss

    def validation_step(self, batch, batch_idx):
        if torch.rand(1).item() > 0.1:
            return None
        """验证步骤"""
        expr = batch['ctrl_cell_emb']
        expr_target = batch['pert_cell_emb']
        pert_emb = batch.get('pert_emb', None)
        drug_ids = batch.get('drug_ids', None)

        if pert_emb is None or drug_ids is None:
            raise ValueError("CPD模型需要 pert_emb 和 drug_ids")

        pred, additional_outputs = self(
            expr, pert_emb, drug_ids, target_expr=expr_target
        )

        loss, loss_dict = self._compute_loss(expr, pred, expr_target, pert_emb, additional_outputs['z_knowledge'], additional_outputs)

        metrics = self._compute_metrics(pred, expr_target)

        # self.log('val_loss', loss, prog_bar=True, sync_dist=True)
        for key, value in loss_dict.items():
            self.log(f'val_{key}', value, sync_dist=True)
        for key, value in metrics.items():
            self.log(f'val_{key}', value, sync_dist=True)

        return loss

    def predict_step(self, batch, batch_idx, **kwargs):
        """
        Typically used for final inference. We'll replicate old logic:
         returning 'preds', 'X', 'pert_name', etc.
        """
        expr = batch['ctrl_cell_emb']
        pert_emb = batch.get('pert_emb', None)
        drug_ids = batch.get('drug_ids', None)

        if pert_emb is None or drug_ids is None:
            raise ValueError("CPD模型需要 pert_emb 和 drug_ids")

        # 纯推理分支：真实标签只用于评估，不参与预测
        pred, additional_outputs = self(
            expr, pert_emb, drug_ids, target_expr=None
        )

        # output_key = "mu"
        #
        # x_pred = getattr(pred, output_key)

        return {
            "preds": pred,
            "X": batch.get("pert_cell_emb", None),
            "ctrl_cell_barcode": batch.get("ctrl_cell_barcode", None),
            "pert_name": batch.get("pert_name", None),
            "cell_type": batch.get("cell_type", None),
            "batch_name": batch.get("batch_name", None),
        }

    def _compute_metrics(
            self,
            pred: torch.Tensor,
            target: torch.Tensor
    ) -> Dict[str, float]:
        """计算评估指标"""
        pred_np = pred.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()

        metrics = {}

        metrics['mse'] = np.mean((pred_np - target_np) ** 2)

        cell_corrs = []
        for i in range(len(pred_np)):
            try:
                corr, _ = pearsonr(pred_np[i], target_np[i])
                if not np.isnan(corr):
                    cell_corrs.append(corr)
            except:
                pass

        if cell_corrs:
            metrics['mean_pearson'] = np.mean(cell_corrs)

        return metrics

    def configure_optimizers(self):
        """配置优化器，仅优化 requires_grad=True 的参数"""
        trainable = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable,
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=10,
            T_mult=2,
            eta_min=1e-6
        )

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'interval': 'epoch',
                'frequency': 1
            }
        }

    def get_latent_representations(
            self,
            expr: torch.Tensor,
            pert_emb: torch.Tensor,
            drug_ids: List[str]
    ) -> Dict[str, torch.Tensor]:
        """提取潜在表示"""
        with torch.no_grad():
            z_content, z_style, gates = self.causal_encoder(
                expr, pert_emb, training=False
            )
            z_knowledge = self._extract_knowledge_vectors(drug_ids, pert_emb)

        return {
            'z_content': z_content,
            'z_style': z_style,
            'z_knowledge': z_knowledge,
            'gates': gates
        }
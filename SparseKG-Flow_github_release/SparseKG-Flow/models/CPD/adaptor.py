import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, HeteroConv
from torch_geometric.data import HeteroData
import numpy as np
import math
from typing import Optional, Tuple, Dict, List
try:
    from torch_geometric.nn import GATConv, HeteroConv
    from torch_geometric.data import HeteroData

    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    print("Warning: PyTorch Geometric not available. Knowledge graph will be disabled.")

class PhysioKnowledgeAdapter(nn.Module):
    """模块B：生物物理知识适配器（完整版，使用真实知识图谱）"""

    def __init__(
            self,
            drug_feat_dim=768,
            target_feat_dim=1280,
            pathway_feat_dim=512,
            hidden_dim=256,
            num_heads=4,
            num_layers=2,
            dropout=0.1
    ):
        super().__init__()

        if not TORCH_GEOMETRIC_AVAILABLE:
            raise ImportError("需要安装PyTorch Geometric: pip install torch-geometric")

        self.hidden_dim = hidden_dim

        # 节点特征投影
        self.drug_proj = nn.Linear(drug_feat_dim, hidden_dim)
        self.target_proj = nn.Linear(target_feat_dim, hidden_dim)
        self.pathway_proj = nn.Linear(pathway_feat_dim, hidden_dim)

        # 异质图注意力网络
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim * num_heads
            out_dim = hidden_dim

            self.gat_layers.append(
                HeteroConv({
                    ('drug', 'binds', 'target'): GATConv(
                        in_dim, out_dim, heads=num_heads,
                        add_self_loops=False, dropout=dropout, concat=True
                    ),
                    ('target', 'regulates', 'pathway'): GATConv(
                        in_dim, out_dim, heads=num_heads,
                        add_self_loops=False, dropout=dropout, concat=True
                    ),
                    # pathway→target 反向边：让通路语义流回靶点，再经 target→drug 到达药物节点
                    ('pathway', 'regulated_by', 'target'): GATConv(
                        in_dim, out_dim, heads=num_heads,
                        add_self_loops=False, dropout=dropout, concat=True
                    ),
                    # 反向边，让靶点信息聚合回药物节点
                    ('target', 'bound_by', 'drug'): GATConv(
                        in_dim, out_dim, heads=num_heads,
                        add_self_loops=False, dropout=dropout, concat=True
                    ),
                }, aggr='sum')
            )

        # 输出投影
        self.num_heads = num_heads
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * num_heads, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.fallback_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 默认知识向量
        self.default_knowledge = nn.Parameter(torch.randn(1, hidden_dim) * 0.01)

    def forward(self, subgraph, drug_features, target_features, pathway_features):
        device = drug_features.device

        # ── 始终计算药物自身的特征表示 ──────────────────────────────
        # drug_features是MolFormer/分子指纹，天然具有高区分度
        drug_self = self.drug_proj(drug_features)  # [1, hidden_dim]

        # 空子图：直接用药物自身特征
        if subgraph['target'].num_nodes == 0:
            return self.fallback_proj(drug_self)

        # ── 有靶点：走图结构路径 ─────────────────────────────────────
        target_h = self.target_proj(target_features)
        x_dict = {
            'drug': drug_self,
            'target': target_h,
        }
        if subgraph['pathway'].num_nodes > 0:
            x_dict['pathway'] = self.pathway_proj(pathway_features)

        edge_index_dict = {
            ('drug', 'binds', 'target'): subgraph['drug', 'binds', 'target'].edge_index.to(device),
            ('target', 'bound_by', 'drug'): subgraph['target', 'bound_by', 'drug'].edge_index.to(device),
        }
        if subgraph['pathway'].num_nodes > 0 and ('target', 'regulates', 'pathway') in subgraph.edge_types:
            tp_ei = subgraph['target', 'regulates', 'pathway'].edge_index.to(device)
            edge_index_dict[('target', 'regulates', 'pathway')] = tp_ei
            # 反向边：让通路语义经 pathway→target→drug 两跳传回药物节点
            edge_index_dict[('pathway', 'regulated_by', 'target')] = tp_ei.flip(0)

        # 图注意力
        for gat_layer in self.gat_layers:
            x_dict = gat_layer(x_dict, edge_index_dict)
            for node_type in x_dict:
                x_dict[node_type] = F.elu(x_dict[node_type])

        # 图结构给出的drug表示
        z_graph = self.output_proj(x_dict['drug'])  # [1, hidden_dim]

        # ── 关键修复：残差融合，保留药物自身的高区分度特征 ────────────
        # drug_self提供分子结构区分度，z_graph提供生物机制语义
        # 用可学习权重平衡两者
        z_knowledge = self.fusion(
            torch.cat([z_graph, drug_self], dim=-1)
        )  # [1, hidden_dim]

        return z_knowledge
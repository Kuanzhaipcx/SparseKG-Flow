import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, HeteroConv
from torch_geometric.data import HeteroData
import numpy as np
import math
from typing import Optional, Tuple, Dict, List
class GumbelSoftmaxGate(nn.Module):
    """
    Gumbel-Softmax门控机制
    实现稀疏的因果干预向量，强制模型学习药物的稀疏靶点机制
    """

    def __init__(self, input_dim, latent_dim, top_k=10, tau_init=1.0, tau_min=0.5):
        """
        Args:
            input_dim: 输入维度（如MolFormer的768维）
            latent_dim: 潜在空间维度
            top_k: 选择的top-k个维度（对应稀疏靶点数）
            tau_init: 初始温度
            tau_min: 最小温度
        """
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.top_k = top_k
        self.tau = tau_init
        self.tau_min = tau_min

        # 投影层：将药物特征映射到潜在空间
        self.projection = nn.Sequential(
            nn.Linear(input_dim, latent_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim * 2, latent_dim)
        )

        # 门控logits：学习哪些维度是重要的
        self.gate_logits = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        # L1正则化权重（用于loss计算）
        self.register_buffer('l1_weight', torch.tensor(0.0))

    def anneal_temperature(self, step, total_steps):
        """温度退火：训练过程中逐渐降低温度，使门控更加离散"""
        self.tau = max(
            self.tau_min,
            self.tau * math.exp(-step / total_steps * 5)
        )

    def forward(self, z_drug, training=True):
        """
        Args:
            z_drug: [batch, input_dim] 药物特征（来自MolFormer）
            training: 是否训练模式

        Returns:
            z_style: [batch, latent_dim] 稀疏干预向量
            gates: [batch, latent_dim] 门控权重（用于可视化和正则化）
        """
        batch_size = z_drug.size(0)

        # 1. 投影到潜在空间
        z_projected = self.projection(z_drug)

        # 2. 生成门控logits
        logits = self.gate_logits(z_drug)  # [batch, latent_dim]

        # 3. 应用Gumbel-Softmax采样
        if training:
            # Gumbel噪声
            gumbel_noise = -torch.log(-torch.log(
                torch.rand_like(logits) + 1e-8
            ) + 1e-8)

            # Softmax with temperature
            logits_with_noise = (logits + gumbel_noise) / self.tau
            gates = F.softmax(logits_with_noise, dim=-1)

            # Top-k mask（软约束）
            _, top_indices = torch.topk(logits, self.top_k, dim=-1)
            topk_mask = torch.zeros_like(logits)
            topk_mask.scatter_(-1, top_indices, 1.0)

            # 软硬结合：训练时用soft gates，但加入top-k引导
            gates = gates * topk_mask + gates * (1 - topk_mask) * 0.1

        else:
            # 推理时使用hard top-k
            _, top_indices = torch.topk(logits, self.top_k, dim=-1)
            gates = torch.zeros_like(logits)
            gates.scatter_(-1, top_indices, 1.0)

        # 4. 生成稀疏干预向量
        z_style = gates * z_projected

        # 5. 计算L1正则项（用于loss）
        self.l1_weight = torch.sum(torch.abs(gates))

        return z_style, gates
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, HeteroConv
from torch_geometric.data import HeteroData
import numpy as np
import math
from typing import Optional, Tuple, Dict, List
from .gate_module import GumbelSoftmaxGate
class SparseCausalEncoder(nn.Module):
    """
    模块A：稀疏因果编码器

    功能：
    1. 将细胞基因表达编码为内容向量 z_content（细胞固有状态）
    2. 将药物SMILES编码为稀疏干预向量 z_style（药物扰动）
    3. 实现因果解耦：z_content独立于药物，z_style捕获稀疏靶点机制
    """

    def __init__(
            self,
            n_genes,
            gene_embed_dim=512,
            latent_dim=256,
            drug_encoder_dim=768,  # MolFormer输出维度
            n_layers=6,
            n_heads=8,
            dropout=0.1,
            sparse_top_k=10
    ):
        """
        Args:
            n_genes: 基因数量
            gene_embed_dim: 基因嵌入维度
            latent_dim: 潜在空间维度
            drug_encoder_dim: 药物编码器维度（如MolFormer的768）
            n_layers: Transformer层数
            n_heads: 注意力头数
            dropout: Dropout率
            sparse_top_k: 稀疏门控的top-k值
        """
        super().__init__()

        self.n_genes = n_genes
        self.latent_dim = latent_dim

        # # 基因嵌入
        # self.gene_embedding = nn.Embedding(n_genes, gene_embed_dim)
        #
        # # 细胞编码器（Transformer）
        # encoder_layer = nn.TransformerEncoderLayer(
        #     d_model=gene_embed_dim,
        #     nhead=n_heads,
        #     dim_feedforward=gene_embed_dim * 4,
        #     dropout=dropout,
        #     activation='gelu',
        #     batch_first=True
        # )
        # self.cell_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        #
        # # 细胞状态投影
        # self.cell_projector = nn.Sequential(
        #     nn.Linear(gene_embed_dim, latent_dim * 2),
        #     nn.ReLU(),
        #     nn.Linear(latent_dim * 2, latent_dim)
        # )
        # 轻量 MLP encoder，参数量约为 Transformer 的 1/10
        self.cell_encoder = nn.Sequential(
            nn.Linear(n_genes, gene_embed_dim),
            nn.LayerNorm(gene_embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gene_embed_dim, gene_embed_dim),
            nn.LayerNorm(gene_embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gene_embed_dim, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim)
        )

        # 药物稀疏门控（需要外部的MolFormer特征作为输入）
        self.drug_gate = GumbelSoftmaxGate(
            input_dim=drug_encoder_dim,
            latent_dim=latent_dim,
            top_k=sparse_top_k
        )

        # # 位置编码
        # self.register_buffer(
        #     'position_ids',
        #     torch.arange(n_genes).expand((1, -1))
        # )

    def encode_cell(self, gene_expression):
        """
        编码细胞状态 → z_content

        Args:
            gene_expression: [batch, n_genes] 基因表达值

        Returns:
            z_content: [batch, latent_dim] 细胞内容向量
        """
        # batch_size = gene_expression.size(0)
        #
        # # 1. 基因ID嵌入
        # gene_ids = self.position_ids.expand(batch_size, -1)
        # gene_embeds = self.gene_embedding(gene_ids)  # [batch, n_genes, embed_dim]
        #
        # # 2. 加入表达值信息
        # expression_values = gene_expression.unsqueeze(-1)  # [batch, n_genes, 1]
        # gene_embeds = gene_embeds * (1 + expression_values)  # 调制
        #
        # # 3. Transformer编码
        # encoded = self.cell_encoder(gene_embeds)  # [batch, n_genes, embed_dim]
        #
        # # 4. 全局池化 + 投影
        # z_content = torch.mean(encoded, dim=1)  # [batch, embed_dim]
        # z_content = self.cell_projector(z_content)  # [batch, latent_dim]
        z_content = self.cell_encoder(gene_expression)  # [B, latent_dim]

        return z_content

    def encode_drug(self, drug_features, training=True):
        """
        编码药物 → z_style（稀疏干预向量）

        Args:
            drug_features: [batch, drug_encoder_dim] 药物特征（来自MolFormer）
            training: 是否训练模式

        Returns:
            z_style: [batch, latent_dim] 稀疏干预向量
            gates: [batch, latent_dim] 门控权重
        """
        z_style, gates = self.drug_gate(drug_features, training=training)
        return z_style, gates

    def forward(self, gene_expression, drug_features, training=True):
        """
        完整的因果编码流程

        Args:
            gene_expression: [batch, n_genes]
            drug_features: [batch, drug_encoder_dim]
            training: bool

        Returns:
            z_content: [batch, latent_dim] 细胞内容
            z_style: [batch, latent_dim] 药物干预
            gates: [batch, latent_dim] 门控权重
        """
        z_content = self.encode_cell(gene_expression)
        z_style, gates = self.encode_drug(drug_features, training=training)

        return z_content, z_style, gates
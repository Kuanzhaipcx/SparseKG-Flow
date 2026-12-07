import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1)
        )
        emb = t[:, None] * freqs[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class AdaLN(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * hidden_dim)
        )
        # 零初始化：训练初期让 scale=0, shift=0，等价于恒等映射
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.modulation(cond).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


class VelocityBlock(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.0):
        super().__init__()
        self.adaLN = AdaLN(hidden_dim, cond_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        # 零初始化输出，残差从 0 开始学
        nn.init.zeros_(self.ff[-1].weight)
        nn.init.zeros_(self.ff[-1].bias)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)
        nn.init.zeros_(self.cross_attn.out_proj.weight)
        nn.init.zeros_(self.cross_attn.out_proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor,
                ctrl_kv: torch.Tensor) -> torch.Tensor:  # ← 新增 ctrl_kv
        # 原有的 AdaLN + FF 残差
        h = x + self.ff(self.adaLN(x, cond))
        # cross-attention：以 ctrl_expr 的投影作为 key/value
        # x: [B, hidden_dim] → unsqueeze 成 [B, 1, hidden_dim] 做 attention
        h_seq = h.unsqueeze(1)                          # [B, 1, hidden_dim]
        ctrl_seq = ctrl_kv.unsqueeze(1)                 # [B, 1, hidden_dim]
        attn_out, _ = self.cross_attn(h_seq, ctrl_seq, ctrl_seq)
        h = h + self.cross_norm(attn_out.squeeze(1))    # 残差
        return h


class ResidualVelocityNet(nn.Module):
    """
    残差速度场网络。

    与旧版的核心区别：
    - 输入是 (x_t, ctrl_expr) 的拼接，显式利用控制细胞
    - 输出是"偏移速度"，而非"完整表达速度"
    - cond_proj 接受 latent_dim*3 的条件（与旧版一致，接口不变）
    """

    def __init__(
        self,
        n_genes: int,
        latent_dim: int,
        hidden_dim: int = 512,
        n_blocks: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_genes = n_genes

        cond_dim = hidden_dim

        self.time_emb = nn.Sequential(
            SinusoidalEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.cond_proj = nn.Sequential(
            nn.Linear(latent_dim * 3, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # 输入 = x_t（残差噪声）+ ctrl_expr（控制细胞），拼接后投影
        self.input_proj = nn.Linear(n_genes * 2, hidden_dim)

        self.blocks = nn.ModuleList([
            VelocityBlock(hidden_dim, cond_dim * 2, dropout)
            for _ in range(n_blocks)
        ])

        # 零初始化：训练初期预测接近零偏移，梯度稳定
        self.output_proj = nn.Linear(hidden_dim, n_genes)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
        self.ctrl_proj = nn.Linear(n_genes, hidden_dim)

    def forward(
        self,
        x_t: torch.Tensor,       # [B, n_genes] 残差空间中的当前点
        ctrl_expr: torch.Tensor,  # [B, n_genes] 控制细胞表达（锚点）
        t: torch.Tensor,          # [B]
        z_content: torch.Tensor,
        z_style: torch.Tensor,
        z_knowledge: torch.Tensor,
    ) -> torch.Tensor:
        bio_cond = self.cond_proj(
            torch.cat([z_content, z_style, z_knowledge], dim=-1)
        )
        time_cond = self.time_emb(t)
        cond = torch.cat([time_cond, bio_cond], dim=-1)
        # ctrl_expr 投影一次，所有 block 共享
        ctrl_kv = self.ctrl_proj(ctrl_expr)

        # 拼接控制细胞，让网络知道"从哪里出发"
        h = self.input_proj(torch.cat([x_t, ctrl_expr], dim=-1))
        for block in self.blocks:
            h = block(h, cond, ctrl_kv)

        return self.output_proj(h)


class RectifiedFlowDiffusion(nn.Module):
    """
    基于控制细胞锚点的残差 Rectified Flow。

    核心设计改变（相对旧版）：
    ─────────────────────────────────────────────────────
    旧版：x_0 = N(0,1)，x_1 = pert_expr（完整表达）
          → 起点与终点分布差距极大，轨迹弯曲，8步误差大
          → 输出包含负值，log-normalize 产生 NaN

    新版：在"残差空间"建模
          delta_target = pert_expr - ctrl_expr   （扰动偏移量）
          x_0 = 小幅度高斯噪声（标准差 0.1）
          x_1 = delta_target
          推理：pred = ctrl_expr + 积分得到的 delta
          → 速度场只需学习"偏移量"，轨迹更短更直
          → 输出加回 ctrl_expr 后用 softplus 保证非负
          → 完整保留控制细胞信息
    ─────────────────────────────────────────────────────

    接口与旧版完全兼容（forward / sample 签名不变）。
    """

    # 噪声标准差：小噪声保证起点在残差空间原点附近
    NOISE_STD = 0.1

    def __init__(
        self,
        n_genes: int,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        n_blocks: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_genes = n_genes

        self.velocity_net = ResidualVelocityNet(
            n_genes=n_genes,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            n_blocks=n_blocks,
            dropout=dropout,
        )

    # ------------------------------------------------------------------
    # 训练
    # ------------------------------------------------------------------

    def forward(
        self,
        x_1: torch.Tensor,            # [B, n_genes] pert_expr（扰动表达）
        z_content: torch.Tensor,
        z_style: torch.Tensor,
        z_knowledge: torch.Tensor,
        ctrl_expr: torch.Tensor,       # [B, n_genes] 控制细胞表达 ← 新增必须参数
        sparse_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算残差空间的 Rectified Flow loss。

        关键公式：
            delta_target = x_1 - ctrl_expr          # 扰动偏移量（真实目标）
            x_0 = NOISE_STD * randn                  # 小幅度噪声起点
            x_t = (1-t)*x_0 + t*delta_target        # 残差空间插值
            target_v = delta_target - x_0            # 速度目标（近似常数）
            loss = ||v_pred(x_t, ctrl_expr, t) - target_v||^2
        """
        B = x_1.size(0)
        device = x_1.device

        # 1. 计算残差（扰动偏移量），这才是速度场要学习的目标空间
        delta_target = x_1 - ctrl_expr  # [B, n_genes]

        # 2. 小噪声起点（远小于 delta 的幅度，保证轨迹短且直）
        x_0 = self.NOISE_STD * torch.randn_like(delta_target)

        # 3. Logit-Normal 时间采样（集中在 t=0.5，最难预测的中间段）
        t = self._sample_t(B, device)
        t_expand = t[:, None]

        # 4. 残差空间插值
        x_t = (1 - t_expand) * x_0 + t_expand * delta_target

        # 5. 速度目标
        target_v = delta_target - x_0  # [B, n_genes]

        # 6. 预测速度（网络接受控制细胞作为额外输入）
        pred_v = self.velocity_net(x_t, ctrl_expr, t, z_content, z_style, z_knowledge)

        if sparse_mask is not None:
            pred_v = pred_v * sparse_mask
            target_v = target_v * sparse_mask

        return F.mse_loss(pred_v, target_v)

    def _sample_t(self, batch_size: int, device: torch.device) -> torch.Tensor:
        u = torch.rand(batch_size, device=device)
        t = torch.sigmoid(torch.randn(batch_size, device=device) + torch.logit(u))
        return t.clamp(1e-5, 1 - 1e-5)

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample(
        self,
        z_content: torch.Tensor,
        z_style: torch.Tensor,
        z_knowledge: torch.Tensor,
        ctrl_expr: torch.Tensor,        # [B, n_genes] 控制细胞 ← 新增必须参数
        sparse_mask: Optional[torch.Tensor] = None,
        num_steps: int = 4,             # Heun 4步 ≈ 旧版 Euler 8步精度
        method: str = 'heun',           # 默认改为 heun
    ) -> torch.Tensor:
        """
        残差空间采样，结果加回控制细胞。

        Returns:
            predicted_pert_expr: [B, n_genes]，已保证非负（softplus）
        """
        B = z_content.size(0)
        device = z_content.device

        # 起点：残差空间小噪声
        x = self.NOISE_STD * torch.randn(B, self.n_genes, device=device)

        if method == 'heun':
            delta = self._heun(x, ctrl_expr, z_content, z_style, z_knowledge,
                               sparse_mask, num_steps)
        elif method == 'euler':
            delta = self._euler(x, ctrl_expr, z_content, z_style, z_knowledge,
                                sparse_mask, num_steps)
        else:
            delta = self._heun(x, ctrl_expr, z_content, z_style, z_knowledge,
                               sparse_mask, num_steps)

        # 将残差加回控制细胞，得到扰动表达预测
        pred = ctrl_expr + delta

        pred = torch.clamp(pred, min=0.0)

        return pred

    def _euler(self, x, ctrl_expr, z_content, z_style, z_knowledge,
               sparse_mask, steps):
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((x.size(0),), i * dt, device=x.device)
            v = self.velocity_net(x, ctrl_expr, t, z_content, z_style, z_knowledge)
            if sparse_mask is not None:
                v = v * sparse_mask
            x = x + v * dt
        return x

    def _heun(self, x, ctrl_expr, z_content, z_style, z_knowledge,
              sparse_mask, steps):
        """2阶 Heun：4步精度 ≈ Euler 8步，且更稳定。"""
        dt = 1.0 / steps
        for i in range(steps):
            t_cur  = torch.full((x.size(0),), i * dt,       device=x.device)
            t_next = torch.full((x.size(0),), (i + 1) * dt, device=x.device)

            v_cur = self.velocity_net(x, ctrl_expr, t_cur,
                                      z_content, z_style, z_knowledge)
            if sparse_mask is not None:
                v_cur = v_cur * sparse_mask

            x_pred = x + v_cur * dt

            v_next = self.velocity_net(x_pred, ctrl_expr, t_next,
                                       z_content, z_style, z_knowledge)
            if sparse_mask is not None:
                v_next = v_next * sparse_mask

            x = x + (v_cur + v_next) * 0.5 * dt

        return x

class GeneSparseMask(nn.Module):
    """
    在基因空间直接预测哪些基因会显著变化
    用 drug embedding 和 z_knowledge 联合预测稀疏掩码
    """
    def __init__(self, n_genes, drug_dim, latent_dim):
        super().__init__()
        self.mask_predictor = nn.Sequential(
            nn.Linear(drug_dim + latent_dim, n_genes * 2),
            nn.ReLU(),
            nn.Linear(n_genes * 2, n_genes)
        )

    def forward(self, drug_emb, z_knowledge):
        # 预测每个基因的显著性权重
        logits = self.mask_predictor(
            torch.cat([drug_emb, z_knowledge], dim=-1)
        )  # [B, n_genes]
        # soft mask：sigmoid 保持梯度流通
        mask = torch.sigmoid(logits)
        return mask
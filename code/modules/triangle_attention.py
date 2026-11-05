"""
轻量级三角注意力
===============
用于 [B, N, M, D] 配对特征的行列自适应加权池化 → [B, D]
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightTriangleAttention(nn.Module):
    """
    轻量级三角注意力：
    1. 行注意力：沿列维度 softmax，学习每行中哪些位置重要
    2. 列注意力：沿行维度 softmax，学习哪些行重要
    3. 输出 [B, D]
    """

    def __init__(
        self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.row_attn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.col_attn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

        param_count = sum(p.numel() for p in self.parameters())
        print(
            f"[LightweightTriangleAttention] input_dim={input_dim}, "
            f"hidden_dim={hidden_dim}, params={param_count:,}"
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(
        self, z: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            z:    [B, N, M, D]
            mask: [B, N, M]  True = 忽略
        Returns:
            output:       [B, D]
            attn_weights: (row_weights [B, N, M], col_weights [B, N])
        """
        B, N, M, D = z.shape
        device = z.device
        LARGE_NEG = -1e4

        if mask is None:
            mask = torch.zeros(B, N, M, dtype=torch.bool, device=device)

        valid_mask = ~mask
        # ---- 行注意力 ----
        row_scores = self.row_attn(z).squeeze(-1)  # [B, N, M]
        row_scores = row_scores * valid_mask.float() + LARGE_NEG * mask.float()
        row_weights = F.softmax(row_scores, dim=-1)

        row_all_masked = mask.all(dim=-1, keepdim=True)  # [B, N, 1]
        row_weights = self.dropout(row_weights)

        z_masked = z * valid_mask.unsqueeze(-1).float()
        row_pooled = (z_masked * row_weights.unsqueeze(-1)).sum(dim=2)  # [B, N, D]

        global_mean = z.mean(dim=[1, 2]).unsqueeze(1).expand(-1, N, -1)
        row_pooled = torch.where(row_all_masked, global_mean, row_pooled)

        # ---- 列注意力 ----
        col_scores = self.col_attn(row_pooled).squeeze(-1)  # [B, N]
        row_valid = ~mask.all(dim=-1)
        col_scores = col_scores * row_valid.float() + LARGE_NEG * (~row_valid).float()
        col_weights = F.softmax(col_scores, dim=-1)
        col_weights = self.dropout(col_weights)

        output = (row_pooled * col_weights.unsqueeze(-1)).sum(dim=1)
        output = torch.clamp(output, min=-100, max=100)

        return output, (row_weights, col_weights)


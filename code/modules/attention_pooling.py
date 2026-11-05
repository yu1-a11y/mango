"""
注意力池化模块
=============
AttentionPooling  – 用于 3D 特征 [B, N, D] 的多尺度注意力池化
AttentionPooling4D – 用于 4D 特征 [B, N, N, D] 的空间注意力池化
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    """
    多尺度注意力池化：将变长序列 [B, N, D] 聚合为 [B, output_dim]
    支持 attention + mean + max 三路融合。
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_self_attention: bool = False,
        use_multiscale: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        self.use_self_attention = use_self_attention
        self.use_multiscale = use_multiscale

        # 调整 num_heads 使 input_dim 可整除
        if use_self_attention and input_dim % num_heads != 0:
            self.num_heads = 1
            for h in [8, 4, 2, 1]:
                if input_dim % h == 0:
                    self.num_heads = h
                    break
            print(
                f"[AttentionPooling] Adjusted num_heads to {self.num_heads} "
                f"for input_dim={input_dim}"
            )

        # 可选自注意力
        if self.use_self_attention:
            self.self_attn = nn.MultiheadAttention(
                embed_dim=input_dim,
                num_heads=self.num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.norm1 = nn.LayerNorm(input_dim)

        # 注意力权重
        hidden_dim = max(16, input_dim // 8)
        self.pool_attn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        # 多尺度融合 / 单路
        if self.use_multiscale:
            fusion_input_dim = input_dim * 3
            self.fusion = nn.Sequential(
                nn.Linear(fusion_input_dim, output_dim * 2),
                nn.LayerNorm(output_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(output_dim * 2, output_dim),
            )
        else:
            self.proj = nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

        param_count = sum(p.numel() for p in self.parameters())
        print(
            f"[AttentionPooling] input_dim={input_dim}, output_dim={output_dim}, "
            f"self_attn={use_self_attention}, multiscale={use_multiscale}, "
            f"params={param_count:,}"
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:    [B, N, D]
            mask: [B, N] True = 忽略 (padding)
        Returns:
            output:       [B, output_dim]
            attn_weights: [B, N]
        """
        B, N, D = x.shape
        x_orig = x

        # 可选自注意力
        if self.use_self_attention:
            attn_out, _ = self.self_attn(x, x, x, key_padding_mask=mask)
            x = self.norm1(x + self.dropout(attn_out))

        # 注意力权重
        pool_scores = self.pool_attn(x).squeeze(-1)  # [B, N]
        if mask is not None:
            pool_scores = pool_scores.masked_fill(mask, float("-inf"))

        attn_weights = F.softmax(pool_scores, dim=-1)

        if mask is not None:
            all_masked = mask.all(dim=-1, keepdim=True)
            uniform = torch.ones_like(attn_weights) / N
            attn_weights = torch.where(all_masked, uniform, attn_weights)

        attn_pooled = (x_orig * attn_weights.unsqueeze(-1)).sum(dim=1)

        if self.use_multiscale:
            mean_pooled = x_orig.mean(dim=1)
            if mask is not None:
                x_masked = x_orig.clone()
                x_masked[mask.unsqueeze(-1).expand_as(x_orig)] = float("-inf")
                max_pooled = x_masked.amax(dim=1)
                max_pooled = torch.where(
                    all_masked.squeeze(-1).unsqueeze(-1), mean_pooled, max_pooled
                )
            else:
                max_pooled = x_orig.amax(dim=1)
            multi_features = torch.cat([attn_pooled, mean_pooled, max_pooled], dim=-1)
            output = self.fusion(multi_features)
        else:
            output = self.proj(attn_pooled)

        return output, attn_weights


class AttentionPooling4D(nn.Module):
    """用于 4D 特征 [B, N, N, D] 的空间注意力池化 → [B, output_dim]"""

    def __init__(self, input_dim: int, output_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        hidden_dim = max(32, input_dim // 4)
        self.spatial_attn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self._init_weights()
        print(
            f"[AttentionPooling4D] input_dim={input_dim}, output_dim={output_dim}"
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N1, N2, D = x.shape
        x_flat = x.view(B, N1 * N2, D)
        attn_scores = self.spatial_attn(x_flat).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=-1)
        pooled = (x_flat * attn_weights.unsqueeze(-1)).sum(dim=1)
        output = self.proj(pooled)
        attn_weights_2d = attn_weights.view(B, N1, N2)
        return output, attn_weights_2d


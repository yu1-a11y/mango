"""
Pair Decomposition 模块
=======================
基于 mol_type 将 z_affinity 分解为 PP / PL / LP 三种配对，
对每种配对应用三角注意力，最终融合。

降维调整: hidden_dim 默认从 32 降至 16，减少参数量。
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .triangle_attention import LightweightTriangleAttention


class PairDecompositionModule(nn.Module):
    """
    z_affinity [B, N, N, D] → PP / PL / LP 分解 → 三角注意力 → 融合 → [B, output_dim]
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 48,
        hidden_dim: int = 16,
        dropout: float = 0.1,
        use_iptm: bool = True,
        pair_branch_mode: str = "all",
        pair_branch_pp_residual_weight: float = 1.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_iptm = use_iptm
        self.pair_branch_mode = str(pair_branch_mode).strip().lower()
        self.pair_branch_pp_residual_weight = float(pair_branch_pp_residual_weight)
        if self.pair_branch_mode not in {"all", "pl_only", "pl_dominant_pp_residual"}:
            raise ValueError(f"Unsupported pair_branch_mode: {pair_branch_mode}")
        if self.pair_branch_pp_residual_weight < 0:
            raise ValueError(
                f"pair_branch_pp_residual_weight must be non-negative, got {pair_branch_pp_residual_weight}"
            )

        self.attn_PP = LightweightTriangleAttention(input_dim, hidden_dim, dropout)
        self.attn_PL = LightweightTriangleAttention(input_dim, hidden_dim, dropout)
        self.attn_LP = LightweightTriangleAttention(input_dim, hidden_dim, dropout)

        fusion_input_dim = input_dim * 3
        if use_iptm:
            fusion_input_dim += 1

        # 融合网络：渐进降维 fusion_input → output_dim*2 → output_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, output_dim * 2),
            nn.LayerNorm(output_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
        )
        self._init_weights()

        param_count = sum(p.numel() for p in self.parameters())
        print(
            f"[PairDecompositionModule] input_dim={input_dim}, "
            f"output_dim={output_dim}, hidden_dim={hidden_dim}, "
            f"use_iptm={use_iptm}, pair_branch_mode={self.pair_branch_mode}, "
            f"pair_branch_pp_residual_weight={self.pair_branch_pp_residual_weight:.3f}, params={param_count:,}"
        )

    def _init_weights(self):
        for m in self.fusion.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def decompose_pairs(
        self, z_affinity: torch.Tensor, mol_type: torch.Tensor
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        is_protein = mol_type == 0
        is_ligand = mol_type == 3

        pp_valid = is_protein.unsqueeze(-1) & is_protein.unsqueeze(1)
        pl_valid = is_protein.unsqueeze(-1) & is_ligand.unsqueeze(1)
        lp_valid = is_ligand.unsqueeze(-1) & is_protein.unsqueeze(1)

        mask_PP = ~pp_valid
        mask_PL = ~pl_valid
        mask_LP = ~lp_valid

        return z_affinity, z_affinity, z_affinity, mask_PP, mask_PL, mask_LP

    def forward(
        self,
        z_affinity: torch.Tensor,
        mol_type: torch.Tensor,
        iptm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            z_affinity: [B, N, N, D]
            mol_type:   [B, N]
            iptm:       [B] 可选
        Returns:
            output:         [B, output_dim]
            attention_info: dict
        """
        z_PP, z_PL, z_LP, mask_PP, mask_PL, mask_LP = self.decompose_pairs(
            z_affinity, mol_type
        )

        feat_PP, attn_PP = self.attn_PP(z_PP, mask_PP)
        feat_PL, attn_PL = self.attn_PL(z_PL, mask_PL)
        feat_LP, attn_LP = self.attn_LP(z_LP, mask_LP)

        feat_PP = torch.clamp(feat_PP, -100, 100)
        feat_PL = torch.clamp(feat_PL, -100, 100)
        feat_LP = torch.clamp(feat_LP, -100, 100)

        if self.pair_branch_mode == "pl_only":
            zero_feat = torch.zeros_like(feat_PL)
            feat_PP = zero_feat
            feat_LP = zero_feat
        elif self.pair_branch_mode == "pl_dominant_pp_residual":
            feat_PP = feat_PP * self.pair_branch_pp_residual_weight
            feat_LP = torch.zeros_like(feat_PL)

        combined = torch.cat([feat_PP, feat_PL, feat_LP], dim=-1)

        if self.use_iptm and iptm is not None:
            if iptm.dim() == 1:
                iptm = iptm.unsqueeze(-1)
            iptm = torch.clamp(iptm, 0, 1)
            combined = torch.cat([combined, iptm], dim=-1)

        output = self.fusion(combined)
        output = torch.clamp(output, -100, 100)

        attention_info = {
            "attn_PP": attn_PP, "attn_PL": attn_PL, "attn_LP": attn_LP,
            "mask_PP": mask_PP, "mask_PL": mask_PL, "mask_LP": mask_LP,
        }
        return output, attention_info

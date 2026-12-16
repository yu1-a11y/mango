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
        use_interface_pl_pooling: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_iptm = use_iptm
        self.pair_branch_mode = str(pair_branch_mode).strip().lower()
        self.pair_branch_pp_residual_weight = float(pair_branch_pp_residual_weight)
        self.use_interface_pl_pooling = bool(use_interface_pl_pooling)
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

        if self.use_interface_pl_pooling:
            # Chemical descriptors determine only attention over verified 6 A
            # PL contacts. The pooled values and activity backbone remain z.
            self.local_pl_norm = nn.LayerNorm(input_dim)
            self.local_pl_score = nn.ModuleList([
                nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))
                for _ in range(2)
            ])
            # Start with a visible but bounded 10% contact contribution.
            # The earlier zero-gate pilot never activated this path enough
            # to test the representation (best alpha was only 0.0006).
            self.local_pl_gate = nn.Parameter(torch.tensor(0.5493061443340549))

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
        pl_contact_indices: Optional[torch.Tensor] = None,
        pl_contact_masks: Optional[torch.Tensor] = None,
        pl_contact_features: Optional[torch.Tensor] = None,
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

        if self.use_interface_pl_pooling:
            if pl_contact_indices is None or pl_contact_masks is None or pl_contact_features is None:
                raise ValueError("Chemical PL pooling requires validated contact indices, masks and features")
            if (pl_contact_indices.ndim != 4 or pl_contact_indices.shape[1] != 2
                    or pl_contact_indices.shape[-1] != 2
                    or pl_contact_masks.shape != pl_contact_indices.shape[:3]
                    or pl_contact_features.shape != (*pl_contact_masks.shape, 16)
                    or pl_contact_indices.shape[0] != z_affinity.shape[0]):
                raise ValueError("Chemical PL contact shape mismatch")
            pair_index = pl_contact_indices.long()
            valid = pl_contact_masks.bool()
            if torch.any(pair_index[valid] < 0) or torch.any(pair_index[valid] >= z_affinity.shape[1]):
                raise ValueError("Chemical PL contact token index out of range")
            batch_index = torch.arange(z_affinity.shape[0], device=z_affinity.device)[:, None, None]
            local_z = z_affinity[batch_index, pair_index[..., 0], pair_index[..., 1]]
            local_z = self.local_pl_norm(local_z)
            side_features = []
            for side in (0, 1):
                side_mask = valid[:, side]
                # Only ligand atom chemistry (element, aromaticity, donor/acceptor,
                # charge and local bond environment) determines contact weights.
                scores = self.local_pl_score[side](pl_contact_features[:, side].float()).squeeze(-1)
                scores = scores.masked_fill(~side_mask, -1e4)
                weights = torch.softmax(scores, dim=-1) * side_mask
                weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                side_features.append((local_z[:, side] * weights.unsqueeze(-1)).sum(dim=1))
            side_present = valid.any(dim=-1).float()
            local_pool = (side_features[0] + side_features[1]) / side_present.sum(dim=1, keepdim=True).clamp_min(1)
            # The gate is capped at 20% so the old PL representation remains dominant.
            feat_PL = feat_PL + (0.20 * torch.tanh(self.local_pl_gate)) * (local_pool - feat_PL)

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
        if self.use_interface_pl_pooling:
            attention_info["chemical_pl_gate"] = (0.20 * torch.tanh(self.local_pl_gate)).detach()
            attention_info["interface_pl_contact_counts"] = pl_contact_masks.sum(dim=-1).detach()
        return output, attention_info

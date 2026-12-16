"""
预测头模块
=========
LightweightAffinityMLP  – 连续回归头（降维版）
OrdinalRegressionHead   – 有序回归头（降维版，渐进式降维保留中间层）

降维策略（防过拟合，适配 ~1000 样本）:
  原始: input → 256 → 256(res) → 128 → 128(res) → bottleneck → 32 → 1  (~130K)
  现在: input → 2x  → 2x(res)  →  x  →  x(res)  → bottleneck → 16 → 1  (~24K @ input=48)
  其中 x = input_dim，2x = 2*input_dim，所有层按比例缩放，残差结构保留。
"""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 连续回归 MLP（降维版）
# =====================================================================
class LightweightAffinityMLP(nn.Module):
    """从 Affinity Head 中间表示预测连续亲和力值（渐进降维）"""

    def __init__(self, input_dim: int, bottleneck_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        h1 = input_dim * 2   # e.g., 96 for input=48
        h2 = input_dim       # e.g., 48

        self.network = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h2, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(bottleneck_dim, 16),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
            nn.Linear(16, 1),
        )
        self.output_scale = nn.Parameter(torch.tensor(1.0))
        self.output_bias = nn.Parameter(torch.tensor(0.0))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    if m.out_features == 1:
                        nn.init.uniform_(m.bias, -0.1, 0.1)
                    else:
                        nn.init.constant_(m.bias, 0)

        param_count = sum(p.numel() for p in self.parameters())
        print(f"[LightweightAffinityMLP] input={input_dim}, h1={h1}, h2={h2}, "
              f"bottleneck={bottleneck_dim}, params={param_count:,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.network(x).squeeze(-1)
        return raw * self.output_scale + self.output_bias


# =====================================================================
# 有序回归头（降维版）
# =====================================================================
class OrdinalRegressionHead(nn.Module):
    """
    有序回归头 – 累积概率模型（降维 + 渐进压缩版）

    P(Y ≤ k | x) = σ((latent - θ_k) / T)
    P(Y = k | x) = P(Y ≤ k) − P(Y ≤ k−1)

    网络结构（以 input_dim=48, bottleneck_dim=32 为例）:
      48 → 96 → 96(残差) → 48 → 48(残差) → 32 → 16 → 1
    每步降幅 ≤ 2×，保留残差连接，避免信息骤降。
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 6,
        bottleneck_dim: int = 32,
        dropout: float = 0.2,
        min_threshold_gap: float = 0.3,
        temperature: float = 1.0,
        learnable_latent_affine: bool = True,
        learnable_temperature: bool = True,
        target_cond_dim: int = 0,
        n_targets: int = 0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.num_thresholds = num_classes - 1
        self.min_threshold_gap = min_threshold_gap

        # 渐进降维尺寸（按 input_dim 比例）
        h1 = input_dim * 2   # 宽层，捕获充分特征（如 96）
        h2 = input_dim       # 中间层（如 48）

        # 可学习温度（softplus 保证正值）
        self._temperature_raw = nn.Parameter(torch.tensor(0.0), requires_grad=learnable_temperature)

        # ---- 特征提取网络（渐进降维 + 残差） ----
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 残差块 1（在 h1 维度内）
        self.res_block1 = nn.Sequential(
            nn.Linear(h1, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 降至 h2
        self.down1 = nn.Sequential(
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 残差块 2（在 h2 维度内）
        self.res_block2 = nn.Sequential(
            nn.Linear(h2, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        # 降至 bottleneck
        self.down2 = nn.Sequential(
            nn.Linear(h2, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        # 最终投影至 16
        self.final_proj = nn.Sequential(
            nn.Linear(bottleneck_dim, 16),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
        )

        # 潜在连续值输出
        self.latent_output = nn.Linear(16, 1)
        self.latent_scale = nn.Parameter(torch.tensor(0.5), requires_grad=learnable_latent_affine)
        self.latent_bias = nn.Parameter(torch.tensor(1.0), requires_grad=learnable_latent_affine)

        # ---- 阈值参数（delta 参数化，严格递减）----
        if num_classes == 3:
            expected_thresholds = torch.tensor([1.5, -0.5])
        else:
            expected_thresholds = torch.tensor([2.5, 1.5, 0.5, -0.5, -1.5])
        self.threshold_base = nn.Parameter(expected_thresholds[0].clone())

        initial_deltas = []
        for i in range(len(expected_thresholds) - 1):
            gap = expected_thresholds[i] - expected_thresholds[i + 1]
            if gap > min_threshold_gap:
                delta_val = math.log(math.exp(gap - min_threshold_gap) - 1.0 + 1e-6)
            else:
                delta_val = 0.0
            initial_deltas.append(delta_val)
        self.threshold_deltas = nn.Parameter(
            torch.tensor(initial_deltas, dtype=torch.float32)
        )

        # ---- 靶点条件化阈值偏移（可选，消融项 (2)）----
        # 每个靶点学习一组阈值偏移 delta_t ∈ R^{K-1}，加在共享 base 阈值上:
        #   θ_k(target) = θ_k^base + tanh(scale) * delta_t[k]
        # 零初始化 + 零 scale gate → warmstart 时行为与旧模型完全一致。
        self.target_cond_dim = int(target_cond_dim or 0)
        if self.target_cond_dim > 0 and int(n_targets or 0) > 0:
            self.target_embedding = nn.Embedding(int(n_targets) + 1, self.target_cond_dim)
            self.threshold_target_proj = nn.Linear(
                self.target_cond_dim, self.num_thresholds, bias=False
            )
            nn.init.zeros_(self.threshold_target_proj.weight)
            self.threshold_target_scale = nn.Parameter(torch.tensor(0.0))
        else:
            self.target_embedding = None
            self.threshold_target_proj = None
            self.threshold_target_scale = None

        self._init_weights()

        param_count = sum(p.numel() for p in self.parameters())
        print(
            f"[OrdinalRegressionHead] input={input_dim}, h1={h1}, h2={h2}, "
            f"bottleneck={bottleneck_dim}, num_classes={num_classes}, "
            f"params={param_count:,}"
        )
        print(
            f"[OrdinalRegressionHead] 初始阈值: "
            f"{self.get_ordered_thresholds().detach().numpy()}"
        )

    @property
    def temperature(self) -> torch.Tensor:
        return F.softplus(self._temperature_raw) + 0.1

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m is self.latent_output:
                    nn.init.xavier_uniform_(m.weight, gain=0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                else:
                    nn.init.kaiming_normal_(
                        m.weight, mode="fan_in", nonlinearity="relu"
                    )
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def get_ordered_thresholds(self) -> torch.Tensor:
        device = self.threshold_base.device
        gaps = F.softplus(self.threshold_deltas) + self.min_threshold_gap
        thresholds = torch.zeros(self.num_thresholds, device=device)
        thresholds[0] = self.threshold_base
        for i in range(1, self.num_thresholds):
            thresholds[i] = thresholds[i - 1] - gaps[i - 1]
        return thresholds

    def get_threshold_gaps(self) -> torch.Tensor:
        thresholds = self.get_ordered_thresholds()
        return thresholds[:-1] - thresholds[1:]

    def get_class_intervals(self) -> Dict[int, tuple]:
        thresholds = self.get_ordered_thresholds().detach().cpu().numpy()
        intervals = {}
        intervals[0] = (float(thresholds[0]), float("inf"))
        for k in range(1, self.num_classes - 1):
            intervals[k] = (float(thresholds[k]), float(thresholds[k - 1]))
        intervals[self.num_classes - 1] = (float("-inf"), float(thresholds[-1]))
        return intervals

    def forward(
        self,
        x: torch.Tensor,
        target_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: [B, input_dim]
            target_idx: [B] 可选，启用靶点条件化阈值时传入（0 = 未知靶点）
        Returns:
            dict: latent, cumprobs, probs, pred_class, thresholds, latent_raw
        """
        B = x.shape[0]
        device = x.device

        # 渐进降维特征提取（带残差）
        h = self.input_proj(x)          # [B, h1]
        h = h + self.res_block1(h)      # 残差（h1 维度内）
        h = self.down1(h)               # [B, h2]
        h = h + self.res_block2(h)      # 残差（h2 维度内）
        h = self.down2(h)               # [B, bottleneck]
        h = self.final_proj(h)          # [B, 16]

        latent_raw = self.latent_output(h).squeeze(-1)  # [B]
        latent = latent_raw * torch.abs(self.latent_scale) + self.latent_bias

        thresholds = self.get_ordered_thresholds().to(device)  # [K-1]
        if (
            target_idx is not None
            and self.target_embedding is not None
            and self.threshold_target_proj is not None
        ):
            t_emb = self.target_embedding(target_idx)                     # [B, D]
            delta = self.threshold_target_proj(t_emb)                     # [B, K-1]
            scale = torch.tanh(self.threshold_target_scale)
            thresholds = thresholds.unsqueeze(0) + scale * delta          # [B, K-1]
        T = self.temperature

        cumprobs = torch.sigmoid(
            (latent.unsqueeze(1) - thresholds) / T
        )  # [B, K-1]（thresholds 为 [K-1] 或 [B, K-1]，均可广播）

        probs = torch.zeros(B, self.num_classes, device=device)
        probs[:, 0] = cumprobs[:, 0]
        for k in range(1, self.num_classes - 1):
            probs[:, k] = cumprobs[:, k] - cumprobs[:, k - 1]
        probs[:, -1] = 1.0 - cumprobs[:, -1]

        probs = probs.clamp(min=1e-7)
        probs = probs / probs.sum(dim=1, keepdim=True)

        pred_class = probs.argmax(dim=1)

        return {
            "latent": latent,
            "cumprobs": cumprobs,
            "probs": probs,
            "pred_class": pred_class,
            "thresholds": thresholds,
            "latent_raw": latent_raw,
        }

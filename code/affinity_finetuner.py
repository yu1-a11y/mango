#!/usr/bin/env python3
"""
Boltz2 Affinity Finetuner（重构 + 性能提升版）
==============================================
核心改动:
  1. 代码拆分：模块化为 modules/ 和 visualization.py
  2. 多任务联合损失 (CL-BCE + Focal/CE + MSE + RankingLoss)
  3. s_inputs 特征融合（pair + single → 更丰富表示）
  4. 可学习温度 + 残差 OrdinalHead
  5. CosineAnnealing + WarmRestarts 学习率调度
  6. 增强正则化（更高 weight_decay, R-Drop）
"""
import os
import tempfile
import json
import warnings
from typing import Dict, List, Optional
import csv

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch.serialization import add_safe_globals
except ImportError:
    def add_safe_globals(*args, **kwargs):
        return None
import omegaconf
import pytorch_lightning as pl
from pytorch_lightning import LightningModule
import numpy as np
from scipy.stats import pearsonr

# ===== 自定义模块 =====
from modules.utils import (
    LOG_IC50_TO_CLASS,
    log_ic50_to_class,
    HAS_SKLEARN,
    HAS_SCIPY_SPEARMAN,
)
from modules.attention_pooling import AttentionPooling, AttentionPooling4D
from modules.triangle_attention import LightweightTriangleAttention
from modules.pair_decomposition import PairDecompositionModule
from modules.heads import LightweightAffinityMLP, OrdinalRegressionHead
from modules.losses import (
    ordinal_cross_entropy_loss,
    ordinal_focal_loss,
    ordinal_focal_loss_adaptive,
    cumulative_link_bce_loss,
    compute_ranking_loss,
    ordinal_aware_label_smoothing,
    threshold_gap_regularization,
    multi_task_ordinal_loss,
    soft_target_ce_loss,
)
from visualization import (
    generate_best_epoch_visualizations,
    generate_training_curves,
)

# sklearn 可选
if HAS_SKLEARN:
    from sklearn.metrics import (
        confusion_matrix, classification_report, cohen_kappa_score,
        balanced_accuracy_score, f1_score
    )
if HAS_SCIPY_SPEARMAN:
    from scipy.stats import spearmanr

warnings.filterwarnings(
    "ignore",
    message="y_pred contains classes not in y_true",
    category=UserWarning,
    module=r"sklearn\.metrics\._classification",
)
warnings.filterwarnings(
    "ignore",
    message="y_pred contains classes not in y_true",
    category=UserWarning,
)

# Boltz2
try:
    from boltz.model.models.boltz2 import Boltz2
except Exception as e:
    Boltz2 = None
    print("[WARN] Could not import Boltz2; ensure PYTHONPATH is set.", e)


# =====================================================================
# 新增：单表示融合投影（融合 s_inputs 信息）★
# =====================================================================
class SingleRepProjection(nn.Module):
    """将 s_inputs [B, N, C] → [B, proj_dim] 并与 pair 表示融合"""

    def __init__(self, input_dim: int, proj_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.pool_attn = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        self.proj = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, s: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        Args:
            s:    [B, N, C]
            mask: [B, N] True=忽略
        Returns:
            [B, proj_dim]
        """
        scores = self.pool_attn(s).squeeze(-1)  # [B, N]
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        w = F.softmax(scores, dim=-1)
        pooled = (s * w.unsqueeze(-1)).sum(dim=1)  # [B, C]
        return self.proj(pooled)


# =====================================================================
# 消融项 (1): 2D 辅助分支（Morgan 指纹 + 靶点条件化，零初始化门控）
# =====================================================================
class TwoDimAux(nn.Module):
    """2D 化学指纹辅助分支。

    设计原则:
    * z 特征为主干（pair decomposition 输出），2D 为补充 —— 输出经零初始化
      gate 接入，warmstart 时行为与原模型完全一致，梯度可自行打开门控;
    * 靶点条件化用 tanh 缩放的零初始化残差，避免破坏指纹投影初始化;
    * 输出维度小 (aux_dim)，防止 2D 路径稀释主干信号。
    """

    def __init__(
        self,
        fp_dim: int = 2048,
        aux_dim: int = 64,
        n_targets: int = 0,
        target_cond_dim: int = 8,
        dropout: float = 0.25,
        gate_init: float = -10.0,
    ):
        super().__init__()
        self.fp_dim = int(fp_dim)
        self.aux_dim = int(aux_dim)
        self.fp_proj = nn.Sequential(
            nn.Linear(self.fp_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, self.aux_dim),
            nn.LayerNorm(self.aux_dim),
            nn.GELU(),
        )
        if int(n_targets or 0) > 0:
            self.target_embedding = nn.Embedding(int(n_targets) + 1, int(target_cond_dim))
            self.target_proj = nn.Linear(int(target_cond_dim), self.aux_dim, bias=False)
            nn.init.zeros_(self.target_proj.weight)
            self.target_scale = nn.Parameter(torch.tensor(0.0))
        else:
            self.target_embedding = None
            self.target_proj = None
            self.target_scale = None
        # 零初始化门控: sigmoid(-10)≈4.5e-5，初始输出≈0，warmstart 安全;
        # gate_init 可调（如 -4 → sigmoid≈0.018），用于消融 gate 打开速度的影响
        self.gate_logit = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, fp_2d: torch.Tensor, target_idx: torch.Tensor) -> torch.Tensor:
        h = self.fp_proj(fp_2d)  # [B, aux_dim]
        if (
            target_idx is not None
            and self.target_embedding is not None
            and self.target_proj is not None
        ):
            t_emb = self.target_embedding(target_idx)          # [B, D]
            t_delta = self.target_proj(t_emb)                  # [B, aux_dim]
            scale = torch.tanh(self.target_scale)
            h = h + scale * t_delta
        gate = torch.sigmoid(self.gate_logit)
        return gate * h


# =====================================================================
# 热力学 ΔG 辅助分支（单点 MM-GBSA，per-target z-scored）
# =====================================================================
class ThermoAux(nn.Module):
    """热力学 ΔG 辅助分支（标量 ΔG_binding + 是否存在标志）。

    设计原则:
    * ΔG 为主干（z + PP）之外的补充标量信号（GSPT1 用裁剪口袋、IKZF1 用全结构的单点 MM-GBSA）;
    * 输入 [dg_std, has_thermo]（dg_std 为按靶点 z-score 的 ΔG，has_thermo=1 表示该样本有 ΔG，
      0 表示缺失/非 GSPT1/IKZF1 靶点，此时输入 [0,0]）;
    * 输出经 gate 接入，gate_init=-10 时 warmstart 行为与原模型一致（sigmoid(-10)≈4.5e-5）；
      与 2D 分支同构，便于消融对比（zero-init vs open 注入）。
    """

    def __init__(self, aux_dim: int = 32, dropout: float = 0.25, gate_init: float = -10.0):
        super().__init__()
        self.aux_dim = int(aux_dim)
        self.proj = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, self.aux_dim),
            nn.LayerNorm(self.aux_dim),
            nn.GELU(),
        )
        self.gate_logit = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, dg: torch.Tensor) -> torch.Tensor:
        h = self.proj(dg)  # [B, aux_dim]
        gate = torch.sigmoid(self.gate_logit)
        return gate * h


# =====================================================================
# 主 LightningModule
# =====================================================================
class Boltz2AffinityFinetune(LightningModule):
    def __init__(
        self,
        boltz2_checkpoint: str,
        lr: float = 1e-3,
        weight_decay: float = 0.015,          # ★ 回退正则: 0.03 → 0.015
        total_steps: int = 1000,
        affinity_ensemble: bool = True,
        affinity_mw_correction: bool = False,
        use_kernels: bool = False,
        output_dir: Optional[str] = None,
        model_config: Optional[Dict] = None,
        bottleneck_dim: int = 64,             # ★ 回退正则: 32 → 64 (恢复容量)
        dropout: float = 0.25,                # ★ 回退正则: 0.4 → 0.25
        # 注意力池化
        attention_output_dim: int = 64,
        attention_num_heads: int = 4,
        use_self_attention: bool = False,
        # Pair Decomposition
        use_pair_decomposition: bool = True,
        use_iptm: bool = True,
        pair_branch_mode: str = "all",
        pair_branch_pp_residual_weight: float = 1.0,
        use_interface_pl_pooling: bool = False,
        # 有序回归
        use_ordinal_regression: bool = False,
        num_classes: int = 6,
        class_weights: Optional[List[float]] = None,
        focal_loss_gamma: float = 1.5,
        use_focal_loss: bool = True,
        distance_penalty: float = 0.5,
        min_threshold_gap: float = 0.6,
        # ===== 新增参数 =====
        use_multi_task_loss: bool = True,       # ★ 多任务联合损失
        regression_loss_weight: float = 0.30,   # ★ 回归损失权重 (方案2: 回归优先)
        ranking_loss_weight: float = 0.10,      # ★ 排序损失权重 (方案2: 同步提高)
        ranking_margin: float = 0.5,            # ★ 排序 margin
        # ★ 方案1: 两阶段训练 (方案2: 延长 stage1、加重 stage1 回归)
        stage1_epochs: int = 30,              # ★ 回退正则: 20 → 30 (给回归充分预热)
        stage1_regression_weight: float = 0.5,
        stage1_ranking_weight: float = 0.20,
        stage2_regression_weight: Optional[float] = None,  # None 则用 regression_loss_weight
        stage2_ranking_weight: Optional[float] = None,      # None 则用 ranking_loss_weight
        # ★ 方案3: 按类自适应 Focal gamma
        use_adaptive_focal_gamma: bool = True,
        threshold_reg_weight: float = 0.01,     # ★ 阈值正则权重
        threshold_min_gap: float = 0.6,         # ★ 阈值最小间距（防止类别区间坍塌）
        label_smoothing: float = 0.1,           # ★ 标签平滑系数
        label_smoothing_tau: float = 1.0,       # ★ 距离感知衰减温度
        use_single_rep_fusion: bool = True,     # ★ 是否融合 s_inputs
        single_rep_dim: int = 384,              # ★ s_inputs 维度
        cosine_T_max: int = 20,                 # ★ CosineAnnealing 周期
        cosine_eta_min: float = 1e-6,           # ★ CosineAnnealing 最小学习率
        # ★ PartB 新增：相邻类 latent mean 的 hinge margin（拉开类间距，压窄类内 std）
        inter_class_margin: float = 0.0,        # >0 启用，建议 0.5–0.8
        margin_loss_weight: float = 0.0,        # EMA center margin 在总 loss 中的权重
        intra_class_var_weight: float = 0.0,    # 旧版 batch-local 类内 std 软惩罚（clean-latent 默认关闭）
        use_ema_class_centers: bool = False,
        ema_center_momentum: float = 0.90,
        center_pull_weight: float = 0.0,
        class_anchor_weight: float = 0.0,
        freeze_latent_affine: bool = False,
        freeze_ordinal_temperature: bool = False,
        freeze_affinity_backbone: bool = False,
        partial_unfreeze_adapters: bool = False,
        use_aux_3class_head: bool = False,
        aux_3class_loss_weight: float = 0.0,
        use_pp_quality_features: bool = False,
        pp_feature_proj_dim: int = 16,
        use_pp_quality_aux_head: bool = False,
        pp_quality_aux_loss_weight: float = 0.0,
        # ===== 消融项 (1)(2) 新增参数 =====
        use_2d_aux: bool = False,                    # 2D Morgan 指纹辅助分支
        fp_2d_dim: int = 2048,
        fp_aux_dim: int = 64,
        two_dim_gate_init: float = -10.0,            # 2D 门控 logit 初值（-4 时开局贡献≈1.8%）
        two_dim_pretrained_ckpt: Optional[str] = None,  # 预训练 2D 编码器 checkpoint（warmstart fp_proj）
        two_dim_freeze_encoder: bool = True,         # 是否冻结预训练后的 fp_proj
        two_dim_residual_init_std: float = 0.0,      # 残差投影初始化 std（0=零初始化；>0=小随机）
        # ===== 热力学 ΔG 辅助分支 =====
        use_thermo_aux: bool = False,                # 单点 MM-GBSA ΔG_binding 辅助分支
        thermo_aux_dim: int = 32,                    # 热力学分支隐维
        thermo_gate_init: float = -10.0,             # 热力学门控 logit 初值（sigmoid(-10)≈4.5e-5，warmstart 兼容）
        thermo_residual_init_std: float = 0.0,       # 热力学残差投影初始化 std（0=零初始化；>0=小随机=open 注入）
        thermo_isolated_train: bool = False,          # 隔离训练：只训 thermo 分支 + 序数头，其余全部冻结
        thermo_branch_lr: float = 1e-3,              # 隔离训练模式下 ΔG 分支专属 lr
        use_target_conditional_thresholds: bool = False,  # 靶点条件化阈值
        latent_mixup_prob: float = 0.0,              # latent mixup 概率（mid-only 时对中类样本恒为 1）
        latent_mixup_alpha: float = 0.4,             # Beta(α, α) 插值系数分布
        latent_mixup_mid_only: bool = True,          # 只对 3 类中活性样本做 mixup
        latent_mixup_lowmid_boundary: bool = False,  # 低/中边界交叉 mixup（A+B 臂）
        latent_mixup_midhigh_boundary: bool = False,  # 中/高边界交叉 mixup（IKZF1 限定, zt9）
        latent_mixup_loss_weight: float = 0.5,
        primary_target_vocab: Optional[List[str]] = None,
        use_target_conditioning_head: bool = False,
        target_condition_dim: int = 8,
        target_boost_targets: Optional[List[str]] = None,
        target_boost_weight: float = 1.0,
        target_middle_boost_targets: Optional[List[str]] = None,
        target_middle_boost_weight: float = 1.0,
        target_specific_3class_targets: Optional[List[str]] = None,
        target_specific_3class_min_samples: int = 6,
        target_specific_middle_recall_targets: Optional[List[str]] = None,
        target_specific_middle_recall_weight: float = 0.0,
        use_target_low_nonlow_branch: bool = False,
        target_low_nonlow_targets: Optional[List[str]] = None,
        target_low_nonlow_loss_weight: float = 0.0,
        use_target_high_nonhigh_branch: bool = False,
        target_high_nonhigh_targets: Optional[List[str]] = None,
        target_high_nonhigh_loss_weight: float = 0.0,
        target_high_nonhigh_force_threshold: float = 0.80,
        use_target_mid_low_branch: bool = False,
        target_mid_low_targets: Optional[List[str]] = None,
        target_mid_low_loss_weight: float = 0.0,
        use_targetwise_ranking: bool = False,
        ranking_targets: Optional[List[str]] = None,
        gspt1_ranking_weight: float = 0.10,
        ikzf1_ranking_weight: float = 0.10,
        disable_validation_rethreshold: bool = False,
        disable_posthoc_threshold_optimization: bool = False,
        stage2_monitor_merged3_primary: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["boltz2_checkpoint", "output_dir"])

        # ---- 基本参数 ----
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.total_steps = int(total_steps)
        self.affinity_ensemble = bool(affinity_ensemble)
        self.affinity_mw_correction = bool(affinity_mw_correction)
        self.use_kernels = bool(use_kernels)
        self.bottleneck_dim = int(bottleneck_dim)
        self.dropout = float(dropout)

        # ---- 注意力池化参数 ----
        self.attention_output_dim = int(attention_output_dim)
        self.attention_num_heads = int(attention_num_heads)
        self.use_self_attention = bool(use_self_attention)

        # ---- Pair Decomposition ----
        self.use_pair_decomposition = bool(use_pair_decomposition)
        self.use_iptm = bool(use_iptm)
        self.pair_branch_mode = str(pair_branch_mode).strip().lower()
        self.pair_branch_pp_residual_weight = float(pair_branch_pp_residual_weight)
        self.use_interface_pl_pooling = bool(use_interface_pl_pooling)

        # ---- 有序回归参数 ----
        self.use_ordinal_regression = bool(use_ordinal_regression)
        self.num_classes = int(num_classes)
        self.focal_loss_gamma = float(focal_loss_gamma)
        self.use_focal_loss = bool(use_focal_loss)
        self.distance_penalty = float(distance_penalty)
        self.min_threshold_gap = float(min_threshold_gap)

        # ---- 新增参数 ----
        self.use_multi_task_loss = bool(use_multi_task_loss)
        self.regression_loss_weight = float(regression_loss_weight)
        self.ranking_loss_weight = float(ranking_loss_weight)
        self.stage1_epochs = int(stage1_epochs)
        self.stage1_regression_weight = float(stage1_regression_weight)
        self.stage1_ranking_weight = float(stage1_ranking_weight)
        self.stage2_regression_weight = float(stage2_regression_weight) if stage2_regression_weight is not None else float(regression_loss_weight)
        self.stage2_ranking_weight = float(stage2_ranking_weight) if stage2_ranking_weight is not None else float(ranking_loss_weight)
        self.use_adaptive_focal_gamma = bool(use_adaptive_focal_gamma)
        # ★ PartB 新增：类间 margin / 类内方差软惩罚
        self.inter_class_margin = float(inter_class_margin)
        self.margin_loss_weight = float(margin_loss_weight)
        self.intra_class_var_weight = float(intra_class_var_weight)
        self.use_ema_class_centers = bool(use_ema_class_centers)
        self.ema_center_momentum = float(ema_center_momentum)
        self.center_pull_weight = float(center_pull_weight)
        self.class_anchor_weight = float(class_anchor_weight)
        self.freeze_latent_affine = bool(freeze_latent_affine)
        self.freeze_ordinal_temperature = bool(freeze_ordinal_temperature)
        self.ranking_margin = float(ranking_margin)
        self.threshold_reg_weight = float(threshold_reg_weight)
        self.threshold_min_gap = float(threshold_min_gap)
        self.label_smoothing = float(label_smoothing)
        self.label_smoothing_tau = float(label_smoothing_tau)
        self.use_single_rep_fusion = bool(use_single_rep_fusion)
        self.single_rep_dim = int(single_rep_dim)
        self.cosine_T_max = int(cosine_T_max)
        self.freeze_affinity_backbone = bool(freeze_affinity_backbone)
        self.partial_unfreeze_adapters = bool(partial_unfreeze_adapters)
        self.use_aux_3class_head = bool(use_aux_3class_head)
        self.aux_3class_loss_weight = float(aux_3class_loss_weight)
        self.use_pp_quality_features = bool(use_pp_quality_features)
        self.pp_feature_proj_dim = int(pp_feature_proj_dim)
        self.use_pp_quality_aux_head = False
        self.pp_quality_aux_loss_weight = 0.0
        # ---- 消融项 (1)(2) ----
        self.use_2d_aux = bool(use_2d_aux)
        self.fp_2d_dim = int(fp_2d_dim)
        self.fp_aux_dim = int(fp_aux_dim)
        self.two_dim_gate_init = float(two_dim_gate_init)
        self.two_dim_pretrained_ckpt = two_dim_pretrained_ckpt
        self.two_dim_freeze_encoder = bool(two_dim_freeze_encoder)
        self.two_dim_residual_init_std = float(two_dim_residual_init_std)
        # ---- 热力学 ΔG 辅助分支 ----
        self.use_thermo_aux = bool(use_thermo_aux)
        self.thermo_aux_dim = int(thermo_aux_dim)
        self.thermo_gate_init = float(thermo_gate_init)
        self.thermo_residual_init_std = float(thermo_residual_init_std)
        self.thermo_isolated_train = bool(thermo_isolated_train)
        self.thermo_branch_lr = float(thermo_branch_lr)
        self.thermo_input_dim = 4  # [dg_std, has_thermo, pocket_std, has_pocket]
        self.use_target_conditional_thresholds = bool(use_target_conditional_thresholds)
        self.latent_mixup_prob = float(latent_mixup_prob)
        self.latent_mixup_alpha = float(latent_mixup_alpha)
        self.latent_mixup_mid_only = bool(latent_mixup_mid_only)
        self.latent_mixup_lowmid_boundary = bool(latent_mixup_lowmid_boundary)
        self.latent_mixup_midhigh_boundary = bool(latent_mixup_midhigh_boundary)
        self.latent_mixup_loss_weight = float(latent_mixup_loss_weight)
        self.pp_feature_input_dim = 5
        self.pp_quality_target_dim = 6
        self.primary_target_vocab = sorted({str(x).strip() for x in (primary_target_vocab or []) if str(x).strip()})
        self._primary_target_to_index = {name: i + 1 for i, name in enumerate(self.primary_target_vocab)}
        self.use_target_conditioning_head = bool(use_target_conditioning_head) and len(self.primary_target_vocab) > 0
        self.target_condition_dim = int(target_condition_dim)
        self.target_boost_targets = sorted({str(x).strip() for x in (target_boost_targets or []) if str(x).strip()})
        self.target_boost_weight = float(target_boost_weight)
        self.target_middle_boost_targets = sorted({str(x).strip() for x in (target_middle_boost_targets or []) if str(x).strip()})
        self.target_middle_boost_weight = float(target_middle_boost_weight)
        self.target_specific_3class_targets = sorted({str(x).strip() for x in (target_specific_3class_targets or []) if str(x).strip()})
        self.target_specific_3class_min_samples = int(target_specific_3class_min_samples)
        self.target_specific_middle_recall_targets = sorted({str(x).strip() for x in (target_specific_middle_recall_targets or []) if str(x).strip()})
        self.target_specific_middle_recall_weight = float(target_specific_middle_recall_weight)
        self.use_target_low_nonlow_branch = bool(use_target_low_nonlow_branch)
        self.target_low_nonlow_targets = sorted({str(x).strip() for x in (target_low_nonlow_targets or []) if str(x).strip()})
        self.target_low_nonlow_loss_weight = float(target_low_nonlow_loss_weight)
        self.use_target_high_nonhigh_branch = bool(use_target_high_nonhigh_branch)
        self.target_high_nonhigh_targets = sorted({str(x).strip() for x in (target_high_nonhigh_targets or []) if str(x).strip()})
        self.target_high_nonhigh_loss_weight = float(target_high_nonhigh_loss_weight)
        self.target_high_nonhigh_force_threshold = float(target_high_nonhigh_force_threshold)
        self.use_target_mid_low_branch = bool(use_target_mid_low_branch)
        self.target_mid_low_targets = sorted({str(x).strip() for x in (target_mid_low_targets or []) if str(x).strip()})
        self.target_mid_low_loss_weight = float(target_mid_low_loss_weight)
        self.use_targetwise_ranking = bool(use_targetwise_ranking)
        self.ranking_targets = sorted({str(x).strip() for x in (ranking_targets or []) if str(x).strip()})
        self.gspt1_ranking_weight = float(gspt1_ranking_weight)
        self.ikzf1_ranking_weight = float(ikzf1_ranking_weight)
        self.disable_validation_rethreshold = bool(disable_validation_rethreshold)
        self.disable_posthoc_threshold_optimization = bool(disable_posthoc_threshold_optimization)
        self.stage2_monitor_merged3_primary = bool(stage2_monitor_merged3_primary)
        self.target_mid_low_head = None
        self.cosine_eta_min = float(cosine_eta_min)

        # ---- 类别权重 ----
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            self.class_weights = torch.ones(num_classes, dtype=torch.float32)

        anchor_values = [float(self.num_classes // 2 - i) for i in range(self.num_classes)]
        self.register_buffer("_class_anchor_positions", torch.tensor(anchor_values, dtype=torch.float32))
        self.register_buffer("_ema_class_centers", torch.zeros(self.num_classes, dtype=torch.float32))
        self.register_buffer("_ema_class_initialized", torch.zeros(self.num_classes, dtype=torch.bool))

        # ★ 方案3: 按类自适应 gamma
        # 极端类(0,5)准确率已高 → 低gamma即可; 中间少数类(1,2,4) → 中gamma;
        # 类别3是最大类且训练难度中等 → 低gamma保持稳定
        # 注意: gamma不能太高，否则minority类反而不稳定(如之前class4=0%)
        self.focal_gamma_per_class = torch.tensor(
            [1.5, 2.0, 2.0, 1.5, 2.0, 1.5][:num_classes], dtype=torch.float32
        )

        print(f"[INFO] 有序回归模式: {'启用' if self.use_ordinal_regression else '禁用'}")
        if self.use_ordinal_regression:
            print(f"[INFO] 类别数: {self.num_classes}")
            print(f"[INFO] 类别权重: {[f'{w:.3f}' for w in self.class_weights.tolist()]}")
            print(f"[INFO] 使用 Focal Loss: {self.use_focal_loss}, gamma={self.focal_loss_gamma}, 自适应gamma={self.use_adaptive_focal_gamma}")
            print(f"[INFO] 距离惩罚权重: {self.distance_penalty}")
            print(f"[INFO] 多任务联合损失: {self.use_multi_task_loss}")
            if self.use_multi_task_loss:
                print(f"[INFO]   两阶段: Stage1(0-{self.stage1_epochs}) reg={self.stage1_regression_weight} rank={self.stage1_ranking_weight}, "
                      f"Stage2 reg={self.stage2_regression_weight} rank={self.stage2_ranking_weight}")
                print(f"[INFO]   阈值正则权重={self.threshold_reg_weight}, 最小阈值间距={self.threshold_min_gap}")
            if self.margin_loss_weight > 0 and self.inter_class_margin > 0:
                print(f"[INFO]   ★ EMA center margin: margin={self.inter_class_margin}, "
                      f"weight={self.margin_loss_weight}, momentum={self.ema_center_momentum:.2f}")
            if self.use_ema_class_centers and self.center_pull_weight > 0:
                print(f"[INFO]   ★ EMA center pull: weight={self.center_pull_weight:.3f}")
            if self.class_anchor_weight > 0:
                print(f"[INFO]   ★ class-anchor: weight={self.class_anchor_weight:.3f}, anchors={self._class_anchor_positions.tolist()}")
            if self.freeze_latent_affine or self.freeze_ordinal_temperature:
                print(f"[INFO]   ★ 冻结 ordinal 校准: latent_affine={self.freeze_latent_affine}, temperature={self.freeze_ordinal_temperature}")
            if self.use_aux_3class_head and self.aux_3class_loss_weight > 0:
                print(f"[INFO]   ★ 3类辅助头: 启用, loss_weight={self.aux_3class_loss_weight}")
            if self.use_pp_quality_features:
                print(f"[INFO]   ★ PP结构质量输入: 启用, proj_dim={self.pp_feature_proj_dim}")
            if self.use_pp_quality_aux_head and self.pp_quality_aux_loss_weight > 0:
                print(f"[INFO]   ★ PP/ipTM辅助回归头: 启用, loss_weight={self.pp_quality_aux_loss_weight}")
            if self.use_target_conditioning_head:
                print(f"[INFO]   ★ PrimaryTarget 条件化 head: 启用, vocab={len(self.primary_target_vocab)}, dim={self.target_condition_dim}")
            if self.target_boost_targets and self.target_boost_weight > 1.0:
                print(f"[INFO]   ★ 难靶点3类加权: {self.target_boost_targets}, weight={self.target_boost_weight:.2f}")
            if self.target_middle_boost_targets and self.target_middle_boost_weight > 1.0:
                print(f"[INFO]   ★ 中活性定向加权: {self.target_middle_boost_targets}, weight={self.target_middle_boost_weight:.2f}")
            if self.target_specific_3class_targets:
                print(f"[INFO]   ★ 靶点定向3类校准: {self.target_specific_3class_targets}")
            if self.target_specific_middle_recall_targets and self.target_specific_middle_recall_weight > 0.0:
                print(f"[INFO]   ★ 中活性召回偏置校准: {self.target_specific_middle_recall_targets}, weight={self.target_specific_middle_recall_weight:.2f}")
            if self.use_target_low_nonlow_branch and self.target_low_nonlow_targets and self.target_low_nonlow_loss_weight > 0.0:
                print(f"[INFO]   ★ 低vs非低 两步分支: {self.target_low_nonlow_targets}, loss_weight={self.target_low_nonlow_loss_weight:.2f}")
            if self.use_target_high_nonhigh_branch and self.target_high_nonhigh_targets and self.target_high_nonhigh_loss_weight > 0.0:
                print(f"[INFO]   ★ 高vs非高 两步分支: {self.target_high_nonhigh_targets}, loss_weight={self.target_high_nonhigh_loss_weight:.2f}, force_threshold={self.target_high_nonhigh_force_threshold:.2f}")
            if self.use_target_mid_low_branch and self.target_mid_low_targets and self.target_mid_low_loss_weight > 0.0:
                print(f"[INFO]   ★ 中vs低 两步分支: {self.target_mid_low_targets}, loss_weight={self.target_mid_low_loss_weight:.2f}")
            if self.use_targetwise_ranking and self.ranking_targets:
                print(f"[INFO]   ★ 靶点内排序损失: {self.ranking_targets}, GSPT1={self.gspt1_ranking_weight:.2f}, IKZF1={self.ikzf1_ranking_weight:.2f}, margin={self.ranking_margin:.2f}")
            print(f"[INFO] s_inputs 特征融合: {self.use_single_rep_fusion}")

        # ===== 指标存储 =====
        self._train_loss_per_step: List[float] = []
        self._train_losses_this_epoch: List[float] = []
        self._val_loss_per_epoch: List[float] = []
        self._val_losses_this_epoch: List[float] = []
        self._train_preds: List[float] = []
        self._train_targets: List[float] = []
        self._val_preds_this_epoch: List[float] = []
        self._val_targets_this_epoch: List[float] = []
        self._val_r_per_epoch: List[float] = []
        self._train_r_per_epoch: List[float] = []
        self._test_preds: List[float] = []
        self._test_targets: List[float] = []
        self._test_losses: List[float] = []
        self._test_records: List[Dict] = []
        self._test_run_name: str = "test"
        self._ext_adapt_eval_loader = None
        # 异常值
        self._sample_errors: List[Dict] = []
        self._outlier_threshold_multiplier: float = 2.5
        self._detected_outliers: List[Dict] = []
        # 有序回归
        self._train_pred_classes: List[int] = []
        self._train_true_classes: List[int] = []
        self._val_pred_classes_this_epoch: List[int] = []
        self._val_true_classes_this_epoch: List[int] = []
        # ★ 训练后阈值优化用：收集 latent 和真实类别
        self._val_latents_this_epoch: List[float] = []
        self._val_true_classes_for_opt: List[int] = []
        self._best_val_latents: List[float] = []
        self._best_val_true_classes_for_opt: List[int] = []
        self._optimized_thresholds: Optional[np.ndarray] = None
        self._merged_3class_thresholds: Optional[np.ndarray] = None
        self._merged_3class_results: Optional[dict] = None
        self._target_specific_merged3_thresholds: Dict[str, np.ndarray] = {}
        self._val_accuracy_per_epoch: List[float] = []
        self._val_mae_per_epoch: List[float] = []
        self._val_kappa_per_epoch: List[float] = []
        self._train_accuracy_per_epoch: List[float] = []
        self._train_mae_per_epoch: List[float] = []
        # 最佳 epoch
        self._best_val_loss = float('inf')
        self._best_epoch = -1
        self._best_monitor_score = float("-inf")
        self._best_monitor_name = "stage2_hybrid_monitor" if self.freeze_affinity_backbone else "val_r"
        self._best_val_preds: List[float] = []
        self._best_val_targets: List[float] = []
        self._best_val_pred_classes: List[int] = []
        self._best_val_true_classes: List[int] = []
        self._best_optimized_thresholds: Optional[np.ndarray] = None
        self._best_train_preds: List[float] = []
        self._best_train_targets: List[float] = []
        # ★ 训练后阈值优化：收集 latent 值
        self._val_latents_this_epoch: List[float] = []
        self._val_true_classes_for_opt: List[int] = []
        self._best_val_latents: List[float] = []
        self._best_val_true_classes_for_opt: List[int] = []
        self._optimized_thresholds: Optional[np.ndarray] = None
        self._merged_3class_thresholds: Optional[np.ndarray] = None
        self._merged_3class_results: Optional[dict] = None
        # 中间特征
        self._intermediate_features: Optional[torch.Tensor] = None
        self._fallback_proj: Optional[nn.Linear] = None
        self._dim_adapter: Optional[nn.Linear] = None

        # ===== 输出目录 =====
        if not output_dir:                              # ★ None 或空串都视为未设置
            output_dir = os.getcwd()
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self._train_stream_path = os.path.join(self.output_dir, "train_loss_stream.txt")
        self._train_stream_fh = None  # 延迟打开，避免 SWA deepcopy pickle 报错

        # ===== 加载 Boltz-2 =====
        print(f"[INFO] Loading Boltz2 checkpoint from {boltz2_checkpoint} ...")
        try:
            add_safe_globals([omegaconf.dictconfig.DictConfig])
        except Exception:
            pass

        ckpt = torch.load(boltz2_checkpoint, map_location="cpu", weights_only=False)
        try:
            if isinstance(ckpt, dict) and "hyper_parameters" in ckpt:
                hparams = ckpt["hyper_parameters"]
                if isinstance(hparams, dict) and "diffusion_process_args" in hparams:
                    diff_args = hparams["diffusion_process_args"]
                    diff_args.pop("mse_rotational_alignment", None)
                    diff_args.pop("use_inference_model_cache", None)
        except Exception:
            pass

        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as tmp:
            path = tmp.name
            torch.save(ckpt, path)

        try:
            if Boltz2 is None:
                raise RuntimeError("Boltz2 model class not available.")
            if model_config is not None:
                model_args = model_config
            elif "hyper_parameters" in ckpt:
                model_args = ckpt["hyper_parameters"]
            else:
                raise ValueError("No model configuration provided")

            self.model: Boltz2 = Boltz2.load_from_checkpoint(
                path, map_location="cpu", strict=False, **model_args
            )
        finally:
            try:
                os.remove(path)
            except Exception:
                pass

        print(f"[INFO] Boltz2 模型加载成功")

        # ===== 冻结 Boltz-2 =====
        frozen_count = 0
        for p in self.model.parameters():
            p.requires_grad = False
            frozen_count += 1
        self.model.eval()
        print(f"[INFO] 已冻结所有 {frozen_count:,} 个 Boltz-2 参数")

        # ===== Affinity 模块 =====
        has_affinity_module = hasattr(self.model, "affinity_module")
        has_affinity_modules_12 = hasattr(self.model, "affinity_module1") and hasattr(self.model, "affinity_module2")

        if not has_affinity_module and not has_affinity_modules_12:
            raise RuntimeError("No affinity modules found in model")

        self.has_dual_affinity = has_affinity_modules_12

        # ===== 注册 Hook =====
        print("[INFO] ===== 注册特征提取钩子 =====")

        def hook_fn(module, input, output):
            try:
                if isinstance(output, torch.Tensor):
                    if output.numel() > 1 and output.shape[-1] > 1:
                        if self._intermediate_features is None:
                            self._intermediate_features = output.detach()
                        elif output.dim() == 2 and self._intermediate_features.dim() > 2:
                            self._intermediate_features = output.detach()
                        elif output.dim() == 3 and self._intermediate_features.dim() == 4:
                            self._intermediate_features = output.detach()
            except Exception as e:
                print(f"[HOOK ERROR] {e}")

        hook_handles = []
        if has_affinity_module:
            affinity_mod = self.model.affinity_module
            for name, module in affinity_mod.named_children():
                if 'to_affinity' in name or 'output' in name or 'final' in name:
                    continue
                handle = module.register_forward_hook(hook_fn)
                hook_handles.append(handle)
            if len(hook_handles) == 0:
                layers = list(affinity_mod.children())
                if len(layers) >= 2:
                    hook_handles.append(layers[-2].register_forward_hook(hook_fn))

        if has_affinity_modules_12:
            for _, affinity_mod in [("affinity_module1", self.model.affinity_module1),
                                    ("affinity_module2", self.model.affinity_module2)]:
                for name, module in affinity_mod.named_children():
                    if 'to_affinity' in name or 'output' in name or 'final' in name:
                        continue
                    hook_handles.append(module.register_forward_hook(hook_fn))

        self._hook_handles = hook_handles
        print(f"[INFO] 总共注册了 {len(hook_handles)} 个钩子")

        # ===== 特征维度检测 =====
        self._lazy_init_attention = False
        self._attention_initialized = False
        self._raw_feature_dim = 128
        self._raw_feature_ndim = 3
        self._feature_type = "3D"
        self._use_fallback_features = False

        # 虚拟前向传播
        try:
            dummy_seq_dim = 384
            try:
                if has_affinity_module:
                    for name, module in self.model.affinity_module.named_modules():
                        if isinstance(module, nn.Linear):
                            if 's_to_z' in name or 's_input' in name.lower():
                                dummy_seq_dim = module.in_features
                                break
            except Exception:
                pass

            with torch.no_grad():
                B, N, A = 1, 64, 32
                dummy_s = torch.randn(B, N, dummy_seq_dim)
                dummy_z = torch.randn(B, N, N, 128)
                dummy_x = torch.randn(B, 1, A, 3)
                dummy_feats = {
                    'mol_type': torch.zeros(B, N, dtype=torch.long),
                    'affinity_token_mask': torch.ones(B, N, dtype=torch.bool),
                    'affinity_mw': torch.tensor(0.0),
                    'token_to_rep_atom': torch.zeros(B, N, A),
                    'token_pad_mask': torch.zeros(B, N, dtype=torch.bool),
                    'atom_pad_mask': torch.zeros(B, A, dtype=torch.bool),
                }
                self.model.eval()
                if has_affinity_module:
                    _ = self.model.affinity_module(
                        s_inputs=dummy_s, z=dummy_z, x_pred=dummy_x,
                        feats=dummy_feats, multiplicity=1, use_kernels=False,
                    )
                elif has_affinity_modules_12:
                    _ = self.model.affinity_module1(
                        s_inputs=dummy_s, z=dummy_z, x_pred=dummy_x,
                        feats=dummy_feats, multiplicity=1, use_kernels=False,
                    )

                if self._intermediate_features is not None:
                    features = self._intermediate_features.clone()
                    self._intermediate_features = None
                    self._raw_feature_dim = features.shape[-1]
                    self._raw_feature_ndim = features.dim()
                    if features.dim() == 4:
                        self._feature_type = "4D"
                    elif features.dim() == 3:
                        self._feature_type = "3D"
                    elif features.dim() == 2:
                        self._feature_type = "2D"
                    print(f"[INFO] 原始特征维度: {self._raw_feature_dim}, 类型: {self._feature_type}")
                else:
                    self._lazy_init_attention = True
                    print("[INFO] Hook 未捕获特征，将延迟初始化")
        except Exception as e:
            print(f"[WARN] 虚拟前向传播失败: {e}")
            self._lazy_init_attention = True

        # ===== 创建 PairDecomposition / AttentionPooling =====
        if self.use_pair_decomposition:
            z_affinity_dim = 128
            self.pair_decomposition = PairDecompositionModule(
                input_dim=z_affinity_dim,
                output_dim=self.attention_output_dim,
                hidden_dim=32,
                dropout=self.dropout,
                use_iptm=self.use_iptm,
                pair_branch_mode=self.pair_branch_mode,
                pair_branch_pp_residual_weight=self.pair_branch_pp_residual_weight,
                use_interface_pl_pooling=self.use_interface_pl_pooling,
            )
            mlp_input_dim = self.attention_output_dim
            self.attention_pooling = None
            self._attention_initialized = True
        else:
            self.pair_decomposition = None
            if self._lazy_init_attention:
                self.attention_pooling = None
                mlp_input_dim = self.attention_output_dim
                self._attention_initialized = False
            else:
                self._attention_initialized = True
                mlp_input_dim = self._create_attention_pooling()

        # ===== ★ s_inputs 融合模块 =====
        if self.use_single_rep_fusion:
            self.single_rep_proj = SingleRepProjection(
                input_dim=self.single_rep_dim,
                proj_dim=self.attention_output_dim,
                dropout=self.dropout,
            )
            # 融合门控
            self.fusion_gate = nn.Sequential(
                nn.Linear(self.attention_output_dim * 2, self.attention_output_dim),
                nn.LayerNorm(self.attention_output_dim),
                nn.Sigmoid(),
            )
            mlp_input_dim = self.attention_output_dim  # 门控后维度不变
            print(f"[INFO] ★ s_inputs 融合模块已创建: dim={self.single_rep_dim} → {self.attention_output_dim}")
        else:
            self.single_rep_proj = None
            self.fusion_gate = None

        if self.use_pp_quality_features:
            self.pp_feature_proj = nn.Sequential(
                nn.Linear(self.pp_feature_input_dim, self.pp_feature_proj_dim),
                nn.LayerNorm(self.pp_feature_proj_dim),
                nn.GELU(),
                nn.Dropout(self.dropout),
            )
            mlp_input_dim = mlp_input_dim + self.pp_feature_proj_dim
        else:
            self.pp_feature_proj = None

        # ===== ★ 消融项 (1): 2D 辅助分支（零初始化残差注入）=====
        # 设计: 2D 输出经零初始化 Linear 投影回主干特征维度后相加，
        # 不改变 mlp_input_dim → ordinal head 与 warmstart checkpoint 严格形状兼容
        # （concat 方案会把 head 输入 56→120，导致 load_state_dict 尺寸冲突）。
        if self.use_2d_aux:
            self.two_dim_aux = TwoDimAux(
                fp_dim=self.fp_2d_dim,
                aux_dim=self.fp_aux_dim,
                n_targets=len(self.primary_target_vocab),
                target_cond_dim=self.target_condition_dim,
                dropout=self.dropout,
                gate_init=self.two_dim_gate_init,
            )
            self.two_dim_residual_proj = nn.Linear(self.fp_aux_dim, mlp_input_dim, bias=False)
            if self.two_dim_residual_init_std and self.two_dim_residual_init_std > 0:
                nn.init.normal_(self.two_dim_residual_proj.weight, mean=0.0, std=self.two_dim_residual_init_std)
                print(f"[INFO] ★ 2D 残差投影非零初始化: std={self.two_dim_residual_init_std}")
            else:
                nn.init.zeros_(self.two_dim_residual_proj.weight)
            print(f"[INFO] ★ 2D 辅助分支已创建(残差注入): fp={self.fp_2d_dim} → aux={self.fp_aux_dim} → +{mlp_input_dim}, targets={len(self.primary_target_vocab)}")
            if self.two_dim_pretrained_ckpt:
                self._load_2d_pretrained(self.two_dim_pretrained_ckpt)
        else:
            self.two_dim_aux = None
            self.two_dim_residual_proj = None

        # ===== ★ 热力学 ΔG 辅助分支（零/小随机初始化残差注入，与 2D 分支同构）=====
        # 输入 [dg_std, has_thermo, pocket_std, has_pocket]（4 维），经 ThermoAux 升维到 thermo_aux_dim，
        # 再投影回主干特征维度相加，保持 mlp_input_dim 不变（warmstart 兼容）。
        if self.use_thermo_aux:
            self.thermo_aux = ThermoAux(
                aux_dim=self.thermo_aux_dim,
                dropout=self.dropout,
                gate_init=self.thermo_gate_init,
            )
            self.thermo_residual_proj = nn.Linear(self.thermo_aux_dim, mlp_input_dim, bias=False)
            if self.thermo_residual_init_std and self.thermo_residual_init_std > 0:
                nn.init.normal_(self.thermo_residual_proj.weight, mean=0.0, std=self.thermo_residual_init_std)
                print(f"[INFO] ★ 热力学残差投影非零初始化: std={self.thermo_residual_init_std}")
            else:
                nn.init.zeros_(self.thermo_residual_proj.weight)
            print(f"[INFO] ★ 热力学+口袋能量辅助分支已创建(残差注入): dg+pocket(4) → aux={self.thermo_aux_dim} → +{mlp_input_dim}")
        else:
            self.thermo_aux = None
            self.thermo_residual_proj = None

        print(f"[INFO] MLP 输入特征维度: {mlp_input_dim}")

        def _freeze_module(module, name):
            if module is None:
                return 0
            count = 0
            for pp in module.parameters():
                pp.requires_grad = False
                count += pp.numel()
            if count > 0:
                print(f"[INFO] 冻结 affinity 主干模块 {name}: {count:,} 参数")
            return count

        # ===== 输出头 =====
        if self.use_ordinal_regression:
            self.ordinal_head = OrdinalRegressionHead(
                input_dim=mlp_input_dim,
                num_classes=self.num_classes,
                bottleneck_dim=self.bottleneck_dim,
                dropout=self.dropout,
                min_threshold_gap=self.min_threshold_gap,
                temperature=1.0,
                learnable_latent_affine=(not self.freeze_latent_affine),
                learnable_temperature=(not self.freeze_ordinal_temperature),
                target_cond_dim=(self.target_condition_dim if self.use_target_conditional_thresholds else 0),
                n_targets=(len(self.primary_target_vocab) if self.use_target_conditional_thresholds else 0),
            )
            if self.use_target_conditional_thresholds:
                print(f"[INFO]   ★ 靶点条件化阈值: 启用, vocab={len(self.primary_target_vocab)}, dim={self.target_condition_dim}")
            if self.latent_mixup_prob > 0:
                print(f"[INFO]   ★ latent mixup: prob={self.latent_mixup_prob}, alpha={self.latent_mixup_alpha}, mid_only={self.latent_mixup_mid_only}, lowmid={self.latent_mixup_lowmid_boundary}, midhigh={self.latent_mixup_midhigh_boundary}, weight={self.latent_mixup_loss_weight}")
            if self.use_aux_3class_head:
                hidden_dim_3 = max(16, self.bottleneck_dim)
                self.merged3_head = nn.Sequential(
                    nn.Linear(mlp_input_dim, hidden_dim_3),
                    nn.LayerNorm(hidden_dim_3),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(hidden_dim_3, 3),
                )
            else:
                self.merged3_head = None
            if self.use_target_low_nonlow_branch and self.target_low_nonlow_targets:
                hidden_dim_bin = max(16, self.bottleneck_dim)
                self.target_low_nonlow_head = nn.Sequential(
                    nn.Linear(mlp_input_dim, hidden_dim_bin),
                    nn.LayerNorm(hidden_dim_bin),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(hidden_dim_bin, 2),
                )
            else:
                self.target_low_nonlow_head = None
            if self.use_target_high_nonhigh_branch and self.target_high_nonhigh_targets:
                hidden_dim_bin = max(16, self.bottleneck_dim)
                self.target_high_nonhigh_head = nn.Sequential(
                    nn.Linear(mlp_input_dim, hidden_dim_bin),
                    nn.LayerNorm(hidden_dim_bin),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(hidden_dim_bin, 2),
                )
            else:
                self.target_high_nonhigh_head = None
            if self.use_target_mid_low_branch and self.target_mid_low_targets:
                hidden_dim_bin = max(16, self.bottleneck_dim)
                self.target_mid_low_head = nn.Sequential(
                    nn.Linear(mlp_input_dim, hidden_dim_bin),
                    nn.LayerNorm(hidden_dim_bin),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(hidden_dim_bin, 2),
                )
            else:
                self.target_mid_low_head = None
            # Disable PP auxiliary regression head; keep PP features only.
            self.pp_quality_head = None
            self.affinity_mlp = None
        else:
            self.ordinal_head = None
            self.merged3_head = None
            self.target_low_nonlow_head = None
            self.target_high_nonhigh_head = None
            self.target_mid_low_head = None
            self.pp_quality_head = None
            self.affinity_mlp = LightweightAffinityMLP(
                input_dim=mlp_input_dim,
                bottleneck_dim=self.bottleneck_dim,
                dropout=self.dropout,
            )

        if self.use_target_conditioning_head:
            self.target_embedding = nn.Embedding(len(self.primary_target_vocab) + 1, self.target_condition_dim)
            self.target_condition_proj = nn.Sequential(
                nn.Linear(mlp_input_dim + self.target_condition_dim, mlp_input_dim),
                nn.LayerNorm(mlp_input_dim),
                nn.GELU(),
                nn.Dropout(self.dropout),
            )
            self.target_condition_scale = nn.Parameter(torch.tensor(0.0))
        else:
            self.target_embedding = None
            self.target_condition_proj = None
            self.target_condition_scale = None

        # 辅助投影
        default_fallback_dim = 256
        self._fallback_proj = nn.Linear(default_fallback_dim, self.attention_output_dim)
        self._dim_adapter = nn.Linear(default_fallback_dim, self.attention_output_dim)

        if self.freeze_affinity_backbone:
            frozen_aff = 0
            if self.partial_unfreeze_adapters:
                print("[INFO] freeze_affinity_backbone=true + partial_unfreeze_adapters=true: 保留适配层可训练 (pair/attention/single_rep/fusion/adapter) + 分类头")
            else:
                frozen_aff += _freeze_module(self.pair_decomposition, "pair_decomposition")
                frozen_aff += _freeze_module(self.attention_pooling, "attention_pooling")
                frozen_aff += _freeze_module(self.single_rep_proj, "single_rep_proj")
                frozen_aff += _freeze_module(self.fusion_gate, "fusion_gate")
                frozen_aff += _freeze_module(self._fallback_proj, "fallback_proj")
                frozen_aff += _freeze_module(self._dim_adapter, "dim_adapter")
                if self.use_ordinal_regression and self.ordinal_head is not None:
                    if self.use_aux_3class_head and self.merged3_head is not None:
                        print(f"[INFO] freeze_affinity_backbone=true: 保留 ordinal_head + merged3_head 训练，仅训练分类头")
                    else:
                        print(f"[INFO] freeze_affinity_backbone=true: 保留 ordinal_head 训练，仅训练6类分类头")
            print(f"[INFO] affinity 主干累计冻结参数: {frozen_aff:,}")

        # ===== 参数统计 =====
        trainable_params = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        total_trainable = sum(p.numel() for _, p in trainable_params)
        print(f"[INFO] 总可训练参数: {total_trainable:,}")
        for i, (name, p) in enumerate(trainable_params):
            print(f"  {i+1}. {name}: shape={p.shape}, numel={p.numel():,}")
        print()

    def _get_primary_target_names(self, batch: Dict[str, torch.Tensor], batch_size: int) -> List[str]:
        names = batch.get("primary_target", None)
        if names is None:
            return ["" for _ in range(batch_size)]
        if isinstance(names, str):
            return [names] + ["" for _ in range(max(batch_size - 1, 0))]
        if isinstance(names, (list, tuple)):
            out = [str(x).strip() for x in names]
            if len(out) < batch_size:
                out.extend([""] * (batch_size - len(out)))
            return out[:batch_size]
        return ["" for _ in range(batch_size)]

    def _get_primary_target_indices(self, batch: Dict[str, torch.Tensor], batch_size: int, device) -> torch.Tensor:
        names = self._get_primary_target_names(batch, batch_size)
        idx = [self._primary_target_to_index.get(name, 0) for name in names]
        return torch.tensor(idx, dtype=torch.long, device=device)

    def _get_target_boost_vector(self, batch: Dict[str, torch.Tensor], batch_size: int, device) -> torch.Tensor:
        if not self.target_boost_targets or self.target_boost_weight <= 1.0:
            return torch.ones(batch_size, dtype=torch.float32, device=device)
        boost_targets = set(self.target_boost_targets)
        names = self._get_primary_target_names(batch, batch_size)
        vals = [self.target_boost_weight if name in boost_targets else 1.0 for name in names]
        return torch.tensor(vals, dtype=torch.float32, device=device)

    def _get_target_middle_boost_vector(
        self,
        batch: Dict[str, torch.Tensor],
        target_class_3: torch.Tensor,
        batch_size: int,
        device,
    ) -> torch.Tensor:
        if not self.target_middle_boost_targets or self.target_middle_boost_weight <= 1.0:
            return torch.ones(batch_size, dtype=torch.float32, device=device)
        boost_targets = set(self.target_middle_boost_targets)
        names = self._get_primary_target_names(batch, batch_size)
        boost = torch.ones(batch_size, dtype=torch.float32, device=device)
        middle_mask = (target_class_3 == 1)
        for idx, name in enumerate(names):
            if name in boost_targets and bool(middle_mask[idx].item()):
                boost[idx] = self.target_middle_boost_weight
        return boost

    def _to_three_class(self, target_class: torch.Tensor) -> torch.Tensor:
        """Return Low/Medium/High labels for both 6-class and direct 3-class modes."""
        if self.num_classes == 3:
            return torch.clamp(target_class, 0, 2)
        return torch.clamp(target_class // 2, max=2)

    def _get_target_membership_mask(self, batch: Dict[str, torch.Tensor], target_names: List[str], batch_size: int, device) -> torch.Tensor:
        targets = {str(x).strip() for x in target_names if str(x).strip()}
        if not targets:
            return torch.zeros(batch_size, dtype=torch.bool, device=device)
        names = self._get_primary_target_names(batch, batch_size)
        vals = [name in targets for name in names]
        return torch.tensor(vals, dtype=torch.bool, device=device)

    def _compute_targetwise_ranking_loss(self, latent: torch.Tensor, target_class_3: torch.Tensor, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.use_targetwise_ranking or latent is None or not self.ranking_targets:
            ref = latent if latent is not None else target_class_3.float()
            return ref.new_tensor(0.0)
        if latent.dim() == 0:
            latent = latent.unsqueeze(0)
        names = self._get_primary_target_names(batch, latent.shape[0])
        total = latent.new_tensor(0.0)
        any_term = False
        for target_name in self.ranking_targets:
            idx = [i for i, name in enumerate(names) if name == target_name]
            if len(idx) < 2:
                continue
            idx_t = torch.tensor(idx, device=latent.device, dtype=torch.long)
            target_latent = latent.index_select(0, idx_t).view(-1)
            target_cls = target_class_3.index_select(0, idx_t).view(-1)
            diff = target_cls.unsqueeze(1) - target_cls.unsqueeze(0)
            pos_mask = diff > 0
            if not bool(pos_mask.any().item()):
                continue
            rank_gap = target_latent.unsqueeze(1) - target_latent.unsqueeze(0)
            pair_loss = F.softplus(self.ranking_margin - rank_gap)
            pair_weight = torch.ones_like(pair_loss)
            if target_name == "GSPT1":
                low_pair_mask = (target_cls.unsqueeze(1) == 0) | (target_cls.unsqueeze(0) == 0)
                pos_mask = pos_mask & low_pair_mask
                pair_weight = torch.ones_like(pair_loss)
                target_weight = self.gspt1_ranking_weight
            elif target_name == "IKZF1":
                pair_weight = torch.where((target_cls.unsqueeze(1) == 2) | (target_cls.unsqueeze(0) == 2), 2.0, 1.0)
                target_weight = self.ikzf1_ranking_weight
            else:
                target_weight = self.ranking_loss_weight
            if target_weight <= 0.0 or not bool(pos_mask.any().item()):
                continue
            total = total + target_weight * (pair_loss[pos_mask] * pair_weight[pos_mask]).mean()
            any_term = True
        return total if any_term else latent.new_tensor(0.0)

    # -----------------------------------------------------------------
    # Lightning forward
    # -----------------------------------------------------------------
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.forward_with_precomputed(batch)

    # -----------------------------------------------------------------
    # SWA 兼容：排除不可 pickle 的对象（hook handles、文件句柄）
    # -----------------------------------------------------------------
    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_train_stream_fh", None)
        state.pop("_hook_handles", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._train_stream_fh = None
        self._hook_handles = []

    # -----------------------------------------------------------------
    # 权重精简：保存时去除冻结的 Boltz-2 参数，只保留新增模块（~MB 级）
    # 加载时从当前已初始化的 Boltz-2 权重中补回，保证 strict 加载正常
    # -----------------------------------------------------------------
    def on_save_checkpoint(self, checkpoint: dict) -> None:
        keys_to_remove = [k for k in checkpoint["state_dict"] if k.startswith("model.")]
        for k in keys_to_remove:
            del checkpoint["state_dict"][k]

        # ★ 同步清理 SWA 回调中保存的平均模型（会把 Boltz-2 全量权重也复制一份，导致 ckpt ~2GB）
        swa_removed = 0
        for cb_key, cb_state in list(checkpoint.get("callbacks", {}).items()):
            if "StochasticWeightAveraging" in cb_key and isinstance(cb_state, dict):
                avg = cb_state.get("average_model_state")
                if isinstance(avg, dict):
                    drop = [kk for kk in avg if kk.startswith("model.")]
                    for kk in drop:
                        del avg[kk]
                    swa_removed += len(drop)

        saved = sum(v.numel() for v in checkpoint["state_dict"].values()
                    if isinstance(v, __import__("torch").Tensor))
        print(f"[CHECKPOINT] 已移除 {len(keys_to_remove)} 个 Boltz-2 参数键 "
              f"+ {swa_removed} 个 SWA 平均副本键，"
              f"仅保留新增模块参数（共 {saved:,} 个元素，约 {saved*4/1024/1024:.1f} MB）")

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        # __init__ 已从原始 ckpt 加载 Boltz-2，将其当前权重合并回 checkpoint
        # 使 Lightning 的 strict 加载不报 missing key 错误
        boltz_state = {k: v for k, v in self.state_dict().items()
                       if k.startswith("model.")}
        checkpoint["state_dict"].update(boltz_state)

        # ★ 同步补回 SWA 平均模型中的 Boltz-2 键（保存时被剔除，避免加载恢复 SWA 状态时 strict 失败）
        for cb_key, cb_state in checkpoint.get("callbacks", {}).items():
            if "StochasticWeightAveraging" in cb_key and isinstance(cb_state, dict):
                avg = cb_state.get("average_model_state")
                if isinstance(avg, dict):
                    for kk, vv in boltz_state.items():
                        if kk not in avg:
                            avg[kk] = vv.detach().clone()

    # -----------------------------------------------------------------
    def _create_attention_pooling(self, feature_dim=None, feature_type=None) -> int:
        if feature_dim is not None:
            self._raw_feature_dim = feature_dim
        if feature_type is not None:
            self._feature_type = feature_type

        device = next(self.parameters()).device if len(list(self.parameters())) > 0 else 'cpu'

        if self._feature_type == "4D":
            self.attention_pooling = AttentionPooling4D(
                self._raw_feature_dim, self.attention_output_dim, self.dropout
            ).to(device)
        elif self._feature_type == "3D":
            self.attention_pooling = AttentionPooling(
                self._raw_feature_dim, self.attention_output_dim,
                self.attention_num_heads, self.dropout,
                self.use_self_attention, use_multiscale=True,
            ).to(device)
        elif self._feature_type == "2D":
            self.attention_pooling = nn.Sequential(
                nn.Linear(self._raw_feature_dim, self.attention_output_dim),
                nn.LayerNorm(self.attention_output_dim),
                nn.GELU(),
                nn.Dropout(self.dropout),
            ).to(device)
        else:
            self.attention_pooling = AttentionPooling(
                self._raw_feature_dim, self.attention_output_dim,
                self.attention_num_heads, self.dropout,
                self.use_self_attention,
            ).to(device)

        if self.freeze_affinity_backbone and (not self.partial_unfreeze_adapters) and self.attention_pooling is not None:
            for pp in self.attention_pooling.parameters():
                pp.requires_grad = False
        self._attention_initialized = True
        return self.attention_output_dim

    # -----------------------------------------------------------------
    def _get_loss_weights(self) -> tuple:
        """★ 方案1: 两阶段训练 - 根据 epoch 返回 (regression_weight, ranking_weight)"""
        ep = self.current_epoch if hasattr(self, "current_epoch") else 0
        if ep < self.stage1_epochs:
            return self.stage1_regression_weight, self.stage1_ranking_weight
        return self.stage2_regression_weight, self.stage2_ranking_weight

    # -----------------------------------------------------------------
    def _ensure_mol_type(self, feats, s_inputs, device):
        if "mol_type" in feats and feats["mol_type"] is not None:
            mol = feats["mol_type"].to(device)
            if mol.dim() == 0:
                mol = mol.repeat(s_inputs.shape[1])
            if mol.dim() == 1 and mol.shape[0] == s_inputs.shape[1]:
                mol = mol.unsqueeze(0).expand(s_inputs.shape[0], -1).contiguous()
            if mol.dim() == 2 and mol.shape[0] == s_inputs.shape[0] and mol.shape[1] == s_inputs.shape[1]:
                feats["mol_type"] = mol.to(torch.long)
                return
            try:
                mol = mol.view(s_inputs.shape[0], s_inputs.shape[1])
                feats["mol_type"] = mol.to(torch.long)
                return
            except Exception:
                pass
        feats["mol_type"] = torch.zeros((s_inputs.shape[0], s_inputs.shape[1]), dtype=torch.long, device=device)

    # -----------------------------------------------------------------
    # Core forward
    # -----------------------------------------------------------------
    def forward_with_precomputed(
        self,
        batch: Dict[str, torch.Tensor],
        mixup_plan: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        device = self.device
        self._intermediate_features = None

        # ---------- 输入准备 ----------
        s_inputs = batch.get("tokens", None) or batch.get("s_inputs", None)
        z_affinity = batch.get("pair_rep", None) or batch.get("z_affinity", None)
        x_pred = batch.get("atom_positions", None) or batch.get("x_pred", None)

        if s_inputs is None or z_affinity is None or x_pred is None:
            raise RuntimeError("Missing required inputs")

        s_inputs = s_inputs.to(device, dtype=torch.float32)
        z_affinity = z_affinity.to(device, dtype=torch.float32)
        x_pred = x_pred.to(device, dtype=torch.float32)

        # 维度调整
        while s_inputs.dim() > 3:
            s_inputs = s_inputs.squeeze(0)
        if s_inputs.dim() == 2:
            s_inputs = s_inputs.unsqueeze(0)

        while z_affinity.dim() > 4:
            z_affinity = z_affinity.squeeze(0)
        if z_affinity.dim() == 3:
            z_affinity = z_affinity.unsqueeze(0)

        while x_pred.dim() < 3:
            x_pred = x_pred.unsqueeze(0)
        if x_pred.dim() == 3:
            x_pred = x_pred.unsqueeze(1)

        # mol_type
        mol_type = batch.get("mol_type", None)
        if mol_type is not None:
            mol_type = mol_type.to(device)
            while mol_type.dim() > 2:
                mol_type = mol_type.squeeze(0)
            if mol_type.dim() == 1:
                mol_type = mol_type.unsqueeze(0)
            if mol_type.shape[1] != z_affinity.shape[1]:
                mol_type = torch.zeros(z_affinity.shape[0], z_affinity.shape[1], dtype=torch.long, device=device)
        else:
            mol_type = torch.zeros(z_affinity.shape[0], z_affinity.shape[1], dtype=torch.long, device=device)

        # iptm
        iptm = batch.get("iptm", None)
        if iptm is not None:
            iptm = iptm.to(device, dtype=torch.float32)
            if iptm.dim() == 0:
                iptm = iptm.unsqueeze(0)
            while iptm.dim() > 1:
                iptm = iptm.squeeze(-1)

        # ---------- 特征提取 ----------
        if self.use_pair_decomposition and self.pair_decomposition is not None:
            pl_contact_indices = batch.get("pl_contact_indices")
            pl_contact_masks = batch.get("pl_contact_masks")
            pl_contact_features = batch.get("pl_contact_features")
            if self.use_interface_pl_pooling:
                if pl_contact_indices is None or pl_contact_masks is None or pl_contact_features is None:
                    raise ValueError("Chemical PL pooling requires verified contacts and chemical features")
                pl_contact_indices = pl_contact_indices.to(device)
                pl_contact_masks = pl_contact_masks.to(device)
                pl_contact_features = pl_contact_features.to(device)
            features, attention_info = self.pair_decomposition(
                z_affinity=z_affinity, mol_type=mol_type, iptm=iptm,
                pl_contact_indices=pl_contact_indices, pl_contact_masks=pl_contact_masks,
                pl_contact_features=pl_contact_features,
            )
        else:
            # Hook 提取
            token_to_atom = batch.get("token_to_atom", None) or batch.get("token_to_rep_atom", None)
            if token_to_atom is not None:
                token_to_atom = token_to_atom.to(device, dtype=torch.float32)
                while token_to_atom.dim() > 3:
                    token_to_atom = token_to_atom.squeeze(0)
                if token_to_atom.dim() == 2:
                    token_to_atom = token_to_atom.unsqueeze(0)
            else:
                token_to_atom = torch.zeros((s_inputs.shape[0], s_inputs.shape[1], x_pred.shape[2]), device=device)

            mask = batch.get("mask", None) or batch.get("affinity_token_mask", None)
            if mask is not None:
                mask = mask.to(device)
                while mask.dim() > 2:
                    mask = mask.squeeze(0)
                if mask.dim() == 1:
                    mask = mask.unsqueeze(0)
            else:
                mask = torch.ones((s_inputs.shape[0], s_inputs.shape[1]), dtype=torch.bool, device=device)

            feats: Dict[str, torch.Tensor] = {
                "mol_type": mol_type,
                "affinity_token_mask": mask,
                "affinity_mw": batch.get("affinity_mw", torch.tensor(0.0, device=device)),
                "token_to_rep_atom": token_to_atom,
                "token_pad_mask": batch.get("feats_token_pad_mask", None),
                "atom_pad_mask": batch.get("feats_atom_pad_mask", None),
            }
            self._ensure_mol_type(feats, s_inputs, device)
            for k, v in list(feats.items()):
                if isinstance(v, torch.Tensor):
                    feats[k] = v.to(device)

            best_idx = 0
            if iptm is not None:
                iptm_s = iptm.squeeze()
                if iptm_s.dim() == 1:
                    best_idx = int(torch.argmax(iptm_s).item())
            M = x_pred.shape[1]
            best_idx = max(0, min(best_idx, M - 1))
            x_pred_best = x_pred[:, best_idx:best_idx + 1, :, :]

            with torch.no_grad():
                self.model.eval()
                if self.has_dual_affinity:
                    self.model.affinity_module1(s_inputs=s_inputs, z=z_affinity, x_pred=x_pred_best, feats=feats, multiplicity=1, use_kernels=self.use_kernels)
                    self.model.affinity_module2(s_inputs=s_inputs, z=z_affinity, x_pred=x_pred_best, feats=feats, multiplicity=1, use_kernels=self.use_kernels)
                else:
                    self.model.affinity_module(s_inputs=s_inputs, z=z_affinity, x_pred=x_pred_best, feats=feats, multiplicity=1, use_kernels=self.use_kernels)

            padding_mask = batch.get("feats_token_pad_mask", None)
            if padding_mask is not None:
                padding_mask = padding_mask.to(device)
                while padding_mask.dim() > 2:
                    padding_mask = padding_mask.squeeze(0)
                if padding_mask.dim() == 1:
                    padding_mask = padding_mask.unsqueeze(0)

            if self._intermediate_features is None:
                feat_raw = z_affinity.clone()
                if feat_raw.dim() == 4:
                    f_mean = feat_raw.mean(dim=[1, 2])
                    f_max = feat_raw.amax(dim=[1, 2])
                    feat_raw = torch.cat([f_mean, f_max], dim=-1)
                elif feat_raw.dim() == 3:
                    f_mean = feat_raw.mean(dim=1)
                    f_max = feat_raw.amax(dim=1)
                    feat_raw = torch.cat([f_mean, f_max], dim=-1)
                else:
                    feat_raw = feat_raw.reshape(feat_raw.shape[0], -1)
                if feat_raw.shape[-1] != self.attention_output_dim:
                    if self._fallback_proj.in_features != feat_raw.shape[-1]:
                        self._fallback_proj = nn.Linear(feat_raw.shape[-1], self.attention_output_dim).to(device)
                    features = self._fallback_proj(feat_raw)
                else:
                    features = feat_raw
            else:
                feat_raw = self._intermediate_features.clone()
                self._intermediate_features = None

                if not self._attention_initialized or self.attention_pooling is None:
                    self._create_attention_pooling(feat_raw.shape[-1],
                        "4D" if feat_raw.dim() == 4 else ("3D" if feat_raw.dim() == 3 else "2D"))
                    if self.attention_pooling is not None:
                        self.attention_pooling = self.attention_pooling.to(device)

                try:
                    if feat_raw.dim() == 4:
                        if isinstance(self.attention_pooling, AttentionPooling4D):
                            features, _ = self.attention_pooling(feat_raw)
                        elif isinstance(self.attention_pooling, AttentionPooling):
                            B2, N1, N2, D2 = feat_raw.shape
                            features, _ = self.attention_pooling(feat_raw.view(B2, N1*N2, D2))
                        else:
                            features = torch.cat([feat_raw.mean(dim=[1,2]), feat_raw.amax(dim=[1,2])], -1)
                    elif feat_raw.dim() == 3:
                        if isinstance(self.attention_pooling, AttentionPooling):
                            features, _ = self.attention_pooling(feat_raw, mask=padding_mask)
                        elif isinstance(self.attention_pooling, nn.Sequential):
                            features = self.attention_pooling(feat_raw.mean(dim=1))
                        else:
                            features = torch.cat([feat_raw.mean(dim=1), feat_raw.amax(dim=1)], -1)
                    elif feat_raw.dim() == 2:
                        if isinstance(self.attention_pooling, nn.Sequential):
                            features = self.attention_pooling(feat_raw)
                        else:
                            features = feat_raw
                except Exception:
                    if feat_raw.dim() >= 3:
                        features = torch.cat([feat_raw.mean(dim=list(range(1, feat_raw.dim()-1))),
                                              feat_raw.amax(dim=list(range(1, feat_raw.dim()-1)))], -1)
                    else:
                        features = feat_raw

                if features.shape[-1] != self.attention_output_dim:
                    if self._dim_adapter.in_features != features.shape[-1]:
                        self._dim_adapter = nn.Linear(features.shape[-1], self.attention_output_dim).to(device)
                    features = self._dim_adapter(features)

        # ===== ★ s_inputs 特征融合 =====
        if self.use_single_rep_fusion and self.single_rep_proj is not None:
            pad_mask = batch.get("feats_token_pad_mask", None)
            if pad_mask is not None:
                pad_mask = pad_mask.to(device)
                while pad_mask.dim() > 2:
                    pad_mask = pad_mask.squeeze(0)
                if pad_mask.dim() == 1:
                    pad_mask = pad_mask.unsqueeze(0)

            # 投影 s_inputs → [B, attention_output_dim]
            if s_inputs.shape[-1] == self.single_rep_dim:
                s_proj = self.single_rep_proj(s_inputs, mask=pad_mask)
            else:
                # 维度不匹配时跳过融合
                s_proj = None

            if s_proj is not None:
                # 门控融合
                gate_input = torch.cat([features, s_proj], dim=-1)
                gate = self.fusion_gate(gate_input)  # [B, D] ∈ (0, 1)
                features = gate * features + (1 - gate) * s_proj

        if self.use_pp_quality_features and self.pp_feature_proj is not None:
            pp_features = batch.get("pp_features", None)
            if pp_features is None:
                pp_features = torch.zeros(features.shape[0], self.pp_feature_input_dim, dtype=torch.float32, device=device)
            else:
                pp_features = pp_features.to(device=device, dtype=torch.float32)
                if pp_features.dim() == 1:
                    pp_features = pp_features.unsqueeze(0)
            pp_proj = self.pp_feature_proj(pp_features)
            features = torch.cat([features, pp_proj], dim=-1)

        # ===== ★ 消融项 (1): 2D 辅助分支 =====
        if self.use_2d_aux and self.two_dim_aux is not None:
            fp_2d = batch.get("fp_2d", None)
            if fp_2d is None:
                fp_2d = torch.zeros(
                    features.shape[0], self.fp_2d_dim, dtype=torch.float32, device=device
                )
            else:
                fp_2d = fp_2d.to(device=device, dtype=torch.float32)
                while fp_2d.dim() > 2:
                    fp_2d = fp_2d.squeeze(0)
                if fp_2d.dim() == 1:
                    fp_2d = fp_2d.unsqueeze(0)
            aux_target_idx = self._get_primary_target_indices(batch, features.shape[0], device)
            aux_out = self.two_dim_aux(fp_2d, aux_target_idx)
            features = features + self.two_dim_residual_proj(aux_out)

        # ===== ★ 热力学 ΔG 辅助分支 =====
        if self.use_thermo_aux and self.thermo_aux is not None:
            dg = batch.get("dg_binding", None)
            if dg is None:
                dg = torch.zeros(
                    features.shape[0], self.thermo_input_dim, dtype=torch.float32, device=device
                )
            else:
                dg = dg.to(device=device, dtype=torch.float32)
                while dg.dim() > 2:
                    dg = dg.squeeze(0)
                if dg.dim() == 1:
                    dg = dg.unsqueeze(0)
            thermo_out = self.thermo_aux(dg)
            features = features + self.thermo_residual_proj(thermo_out)

        if self.use_target_conditioning_head and self.target_embedding is not None and self.target_condition_proj is not None:
            target_idx = self._get_primary_target_indices(batch, features.shape[0], device)
            target_emb = self.target_embedding(target_idx)
            target_delta = self.target_condition_proj(torch.cat([features, target_emb], dim=-1))
            scale = torch.tanh(self.target_condition_scale) if self.target_condition_scale is not None else 1.0
            features = features + scale * target_delta

        # ===== 输出 =====
        if features.dim() != 2:
            raise RuntimeError(f"特征维度不正确: {features.shape}")

        if self.use_ordinal_regression and self.ordinal_head is not None:
            head_target_idx = None
            if (
                self.use_target_conditional_thresholds
                and getattr(self.ordinal_head, "target_embedding", None) is not None
            ):
                head_target_idx = self._get_primary_target_indices(batch, features.shape[0], device)
            ordinal_output = self.ordinal_head(features, target_idx=head_target_idx)
            result = {
                "affinity_pred_value": ordinal_output["latent"],
                "pred_class": ordinal_output["pred_class"],
                "class_probs": ordinal_output["probs"],
                "cumprobs": ordinal_output["cumprobs"],
                "thresholds": ordinal_output["thresholds"],
                "latent_raw": ordinal_output.get("latent_raw"),
            }
            # ===== ★ 消融项 (2): latent mixup（特征层插值，软标签辅助损失）=====
            if mixup_plan is not None and self.training:
                lam = mixup_plan["lam"].to(device=device, dtype=torch.float32)
                partner = mixup_plan["partner_idx"].to(device=device, dtype=torch.long)
                soft_targets = mixup_plan["soft_target_class"].to(
                    device=device, dtype=torch.float32
                )
                features_mixed = (
                    lam.unsqueeze(1) * features + (1.0 - lam).unsqueeze(1) * features[partner]
                )
                mixed_out = self.ordinal_head(features_mixed, target_idx=head_target_idx)
                result["mixup_probs"] = mixed_out["probs"]
                result["mixup_soft_targets"] = soft_targets
                result["mixup_mask"] = mixup_plan["mask"].to(device=device, dtype=torch.bool)
            if self.use_aux_3class_head and self.merged3_head is not None:
                merged3_logits = self.merged3_head(features)
                merged3_probs = F.softmax(merged3_logits, dim=-1)
                merged3_pred_class = torch.argmax(merged3_probs, dim=-1)
                result.update({
                    "merged3_logits": merged3_logits,
                    "merged3_probs": merged3_probs,
                    "merged3_pred_class": merged3_pred_class,
                })
                two_step_pred = merged3_pred_class.clone()
                if self.target_low_nonlow_head is not None and self.target_low_nonlow_targets:
                    low_nonlow_logits = self.target_low_nonlow_head(features)
                    low_nonlow_probs = F.softmax(low_nonlow_logits, dim=-1)
                    low_nonlow_pred_class = torch.argmax(low_nonlow_probs, dim=-1)
                    target_mask = self._get_target_membership_mask(
                        batch, self.target_low_nonlow_targets, merged3_pred_class.shape[0], features.device
                    )
                    if bool(target_mask.any().item()):
                        low_mask = target_mask & (low_nonlow_pred_class == 0)
                        nonlow_mask = target_mask & (low_nonlow_pred_class == 1)
                        two_step_pred[low_mask] = 0
                        two_step_pred[nonlow_mask] = torch.maximum(
                            two_step_pred[nonlow_mask],
                            torch.ones_like(two_step_pred[nonlow_mask]),
                        )
                    result.update({
                        "target_low_nonlow_logits": low_nonlow_logits,
                        "target_low_nonlow_probs": low_nonlow_probs,
                        "target_low_nonlow_pred_class": low_nonlow_pred_class,
                    })
                if self.target_high_nonhigh_head is not None and self.target_high_nonhigh_targets:
                    high_nonhigh_logits = self.target_high_nonhigh_head(features)
                    high_nonhigh_probs = F.softmax(high_nonhigh_logits, dim=-1)
                    high_nonhigh_pred_class = torch.argmax(high_nonhigh_probs, dim=-1)
                    target_mask = self._get_target_membership_mask(
                        batch, self.target_high_nonhigh_targets, merged3_pred_class.shape[0], features.device
                    )
                    high_conf_mask = high_nonhigh_probs[:, 1] >= self.target_high_nonhigh_force_threshold
                    if bool(target_mask.any().item()):
                        high_mask = target_mask & (high_nonhigh_pred_class == 1) & high_conf_mask
                        two_step_pred[high_mask] = 2
                    result.update({
                        "target_high_nonhigh_logits": high_nonhigh_logits,
                        "target_high_nonhigh_probs": high_nonhigh_probs,
                        "target_high_nonhigh_pred_class": high_nonhigh_pred_class,
                    })
                if getattr(self, "target_mid_low_head", None) is not None and self.target_mid_low_targets:
                    mid_low_logits = self.target_mid_low_head(features)
                    mid_low_probs = F.softmax(mid_low_logits, dim=-1)
                    mid_low_pred_class = torch.argmax(mid_low_probs, dim=-1)
                    target_mask = self._get_target_membership_mask(
                        batch, self.target_mid_low_targets, merged3_pred_class.shape[0], features.device
                    )
                    if bool(target_mask.any().item()):
                        high_nonhigh_mask = self._get_target_membership_mask(
                            batch, self.target_high_nonhigh_targets, merged3_pred_class.shape[0], features.device
                        ) if self.target_high_nonhigh_targets else torch.zeros_like(target_mask)
                        high_nonhigh_probs_local = result.get("target_high_nonhigh_probs", None)
                        if high_nonhigh_probs_local is not None:
                            high_conf_mask = high_nonhigh_probs_local[:, 1] >= self.target_high_nonhigh_force_threshold
                            forced_high_mask = high_nonhigh_mask & (result["target_high_nonhigh_pred_class"] == 1) & high_conf_mask
                        else:
                            forced_high_mask = torch.zeros_like(target_mask)
                        active_mask = target_mask & (~forced_high_mask)
                        low_mask = active_mask & (mid_low_pred_class == 0)
                        mid_mask = active_mask & (mid_low_pred_class == 1)
                        two_step_pred[low_mask] = 0
                        two_step_pred[mid_mask] = 1
                    result.update({
                        "target_mid_low_logits": mid_low_logits,
                        "target_mid_low_probs": mid_low_probs,
                        "target_mid_low_pred_class": mid_low_pred_class,
                    })
                result.update({
                    "merged3_pred_class_two_step": two_step_pred,
                })
            if self.pp_quality_head is not None:
                result["pp_quality_pred"] = self.pp_quality_head(features)
            return result
        else:
            return {"affinity_pred_value": self.affinity_mlp(features)}

    # -----------------------------------------------------------------
    # Clean-latent: EMA class centers + center margin / pull / anchor
    # -----------------------------------------------------------------
    def _update_ema_class_centers(self, latent: torch.Tensor, target_class: torch.Tensor):
        if latent is None or not self.use_ema_class_centers:
            return
        with torch.no_grad():
            latent_detached = latent.detach()
            for cls in target_class.unique(sorted=True):
                cls_idx = int(cls.item())
                mask = target_class == cls_idx
                if not bool(mask.any().item()):
                    continue
                batch_center = latent_detached[mask].mean()
                if bool(self._ema_class_initialized[cls_idx].item()):
                    self._ema_class_centers[cls_idx] = (
                        self.ema_center_momentum * self._ema_class_centers[cls_idx]
                        + (1.0 - self.ema_center_momentum) * batch_center
                    )
                else:
                    self._ema_class_centers[cls_idx] = batch_center
                    self._ema_class_initialized[cls_idx] = True

    def _compute_center_losses(self, latent: torch.Tensor, target_class: torch.Tensor):
        zero = latent.new_zeros(())
        if latent is None:
            return zero, zero

        # Snapshot EMA centers before any in-step buffer update to avoid
        # autograd version conflicts during backward.
        centers_snapshot = self._ema_class_centers.detach().clone().to(latent.device)
        initialized_snapshot = self._ema_class_initialized.detach().clone()

        center_pull = zero
        if self.use_ema_class_centers and self.center_pull_weight > 0:
            pull_terms = []
            for cls_idx in range(self.num_classes):
                if not bool(initialized_snapshot[cls_idx].item()):
                    continue
                mask = target_class == cls_idx
                if bool(mask.any().item()):
                    center_val = centers_snapshot[cls_idx].expand_as(latent[mask])
                    pull_terms.append(F.smooth_l1_loss(latent[mask], center_val, reduction="mean"))
            if pull_terms:
                center_pull = torch.stack(pull_terms).mean()

        center_margin = zero
        if self.use_ema_class_centers and self.margin_loss_weight > 0 and self.inter_class_margin > 0:
            margin_terms = []
            for cls_idx in range(self.num_classes - 1):
                if bool(initialized_snapshot[cls_idx].item()) and bool(initialized_snapshot[cls_idx + 1].item()):
                    gap = centers_snapshot[cls_idx] - centers_snapshot[cls_idx + 1]
                    margin_terms.append(F.relu(self.inter_class_margin - gap))
            if margin_terms:
                center_margin = torch.stack(margin_terms).mean()

        return center_pull, center_margin

    def _class_anchor_loss(self, latent: torch.Tensor, target_class: torch.Tensor):
        if latent is None:
            return self._class_anchor_positions.new_zeros(())
        if self.class_anchor_weight <= 0:
            return latent.new_zeros(())
        anchors = self._class_anchor_positions.to(latent.device)[target_class.long()]
        return F.smooth_l1_loss(latent, anchors, reduction="mean")

    # -----------------------------------------------------------------
    # ★ 方案1: 两阶段训练 - 根据 epoch 返回 reg/rank 权重
    # -----------------------------------------------------------------
    def _get_loss_weights(self):
        """Stage1: 优先回归/排序; Stage2: 优先分类"""
        if self.current_epoch < self.stage1_epochs:
            return self.stage1_regression_weight, self.stage1_ranking_weight
        return self.stage2_regression_weight, self.stage2_ranking_weight

    # -----------------------------------------------------------------
    # ★ 消融项 (2): latent mixup 计划（中类增强 / 边界扰动）
    # -----------------------------------------------------------------
    def _build_latent_mixup_plan(
        self, target: torch.Tensor, batch: Optional[Dict[str, torch.Tensor]] = None
    ) -> Optional[Dict[str, torch.Tensor]]:
        if not self.use_ordinal_regression or self.latent_mixup_prob <= 0:
            return None
        if target.dim() == 0:
            target = target.unsqueeze(0)
        B = target.shape[0]
        device = target.device
        target_class = log_ic50_to_class(target, self.num_classes)
        target_class_3 = self._to_three_class(target_class)
        mid_mask = target_class_3 == 1
        low_mask = target_class_3 == 0
        high_mask = target_class_3 == 2
        ikzf1_mask = torch.ones(B, dtype=torch.bool, device=device)
        if batch is not None and self.latent_mixup_midhigh_boundary:
            tidx = self._get_primary_target_indices(batch, B, device)
            ik_idx = self._primary_target_to_index.get("IKZF1", 0)
            if ik_idx > 0:
                ikzf1_mask = tidx == ik_idx
        if self.latent_mixup_midhigh_boundary:
            rnd = torch.rand(B, device=device)
            apply_mask = ((mid_mask | high_mask) & ikzf1_mask) & (rnd < self.latent_mixup_prob)
        elif self.latent_mixup_lowmid_boundary:
            rnd = torch.rand(B, device=device)
            apply_mask = (low_mask | mid_mask) & (rnd < self.latent_mixup_prob)
        elif self.latent_mixup_mid_only:
            apply_mask = mid_mask
        else:
            rnd = torch.rand(B, device=device)
            apply_mask = mid_mask | (rnd < self.latent_mixup_prob)
        if not bool(apply_mask.any().item()):
            return None
        alpha = torch.tensor(self.latent_mixup_alpha, device=device)
        lam = torch.distributions.Beta(alpha, alpha).sample((B,)).to(device)
        lam = lam.clamp(0.15, 0.85)
        partner = torch.randint(0, B, (B,), device=device)
        if self.latent_mixup_midhigh_boundary:
            mid_idx = torch.nonzero(mid_mask & apply_mask).flatten()
            high_idx = torch.nonzero(high_mask & apply_mask).flatten()
            if len(mid_idx) and len(high_idx):
                for i in mid_idx.tolist():
                    partner[i] = high_idx[torch.randint(0, len(high_idx), (1,))]
                for i in high_idx.tolist():
                    partner[i] = mid_idx[torch.randint(0, len(mid_idx), (1,))]
        elif self.latent_mixup_lowmid_boundary:
            low_idx = torch.nonzero(low_mask & apply_mask).flatten()
            mid_idx = torch.nonzero(mid_mask & apply_mask).flatten()
            if len(low_idx) and len(mid_idx):
                for i in low_idx.tolist():
                    partner[i] = mid_idx[torch.randint(0, len(mid_idx), (1,))]
                for i in mid_idx.tolist():
                    partner[i] = low_idx[torch.randint(0, len(low_idx), (1,))]
        if B > 1:
            self_idx = torch.arange(B, device=device)
            partner = (partner + (partner == self_idx).long()) % B
        onehot = F.one_hot(target_class, num_classes=self.num_classes).float()
        soft = lam.unsqueeze(1) * onehot + (1.0 - lam).unsqueeze(1) * onehot[partner]
        return {
            "lam": lam,
            "partner_idx": partner,
            "soft_target_class": soft,
            "mask": apply_mask,
        }

    # =================================================================
    # training_step
    # =================================================================
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        torch.autograd.set_detect_anomaly(False)

        if batch is None or not isinstance(batch, dict) or batch.get("_is_dummy", False):
            return None
        if "target_affinity" not in batch:
            self.log("train_affinity_loss", torch.tensor(0.0), on_step=True, on_epoch=False)
            return None

        target = batch["target_affinity"].to(self.device).float().squeeze()
        if target.dim() == 0:
            target = target.unsqueeze(0)  # 单样本 batch: squeeze 后恢复 [1]（mixup 计划需要）
        if not torch.isfinite(target).all():
            return None

        with torch.set_grad_enabled(True):
            mixup_plan = self._build_latent_mixup_plan(target, batch)
            out = self.forward_with_precomputed(batch, mixup_plan=mixup_plan)

        pred = out.get("affinity_pred_value", None)
        if pred is None:
            return None
        if not pred.requires_grad:
            pred = pred.requires_grad_(True)
        if pred.dim() == 0:
            pred = pred.unsqueeze(0)
        if target.dim() == 0:
            target = target.unsqueeze(0)
        if not torch.isfinite(pred).all():
            return None

        # ===== 计算损失 =====
        if self.use_ordinal_regression:
            class_probs = out.get("class_probs", None)
            pred_class = out.get("pred_class", None)
            merged3_pred_class = out.get("merged3_pred_class", None)
            latent = out.get("affinity_pred_value", None)
            cumprobs = out.get("cumprobs", None)

            if class_probs is None:
                return None

            target_class = log_ic50_to_class(target, self.num_classes)
            target_class_3 = self._to_three_class(target_class)
            class_weights = self.class_weights.to(self.device)

            # ★ 多任务联合损失（含阈值正则）
            if self.use_multi_task_loss and cumprobs is not None:
                # 获取当前阈值用于正则化
                current_thresholds = None
                if self.ordinal_head is not None:
                    current_thresholds = self.ordinal_head.get_ordered_thresholds()

                reg_w, rank_w = self._get_loss_weights()
                focal_gamma_pc = self.focal_gamma_per_class.to(self.device) if self.use_adaptive_focal_gamma else None
                loss_dict = multi_task_ordinal_loss(
                    class_probs=class_probs,
                    cumprobs=cumprobs,
                    latent=latent,
                    target_class=target_class,
                    target_continuous=target,
                    class_weights=class_weights,
                    ordinal_weight=1.0,
                    regression_weight=reg_w,
                    ranking_weight=rank_w,
                    use_focal=self.use_focal_loss,
                    focal_gamma=self.focal_loss_gamma,
                    focal_gamma_per_class=focal_gamma_pc,
                    distance_penalty=self.distance_penalty,
                    ranking_margin=self.ranking_margin,
                    label_smoothing=self.label_smoothing,
                    label_smoothing_tau=self.label_smoothing_tau,
                    num_classes=self.num_classes,
                    thresholds=current_thresholds,
                    threshold_reg_weight=self.threshold_reg_weight,
                    threshold_min_gap=self.threshold_min_gap,
                )
                loss = loss_dict["total"]

                # 每 200 步打印子损失 + 阈值间距
                if batch_idx % 200 == 0:
                    parts = {k: v.item() for k, v in loss_dict.items() if isinstance(v, torch.Tensor)}
                    print(f"[MULTI-TASK] Step {batch_idx}: {parts}")
                    if current_thresholds is not None:
                        gaps = current_thresholds[:-1] - current_thresholds[1:]
                        print(f"  阈值间距: {gaps.detach().cpu().numpy()}")
            else:
                # 单任务
                if self.use_focal_loss:
                    if self.use_adaptive_focal_gamma:
                        loss = ordinal_focal_loss_adaptive(
                            class_probs, target_class, class_weights=class_weights,
                            gamma_per_class=self.focal_gamma_per_class.to(self.device),
                            default_gamma=self.focal_loss_gamma,
                            distance_penalty=self.distance_penalty,
                        )
                    else:
                        loss = ordinal_focal_loss(
                            class_probs, target_class, class_weights=class_weights,
                            gamma=self.focal_loss_gamma, distance_penalty=self.distance_penalty,
                        )
                else:
                    loss = ordinal_cross_entropy_loss(
                        class_probs, target_class, class_weights=class_weights,
                        label_smoothing=self.label_smoothing,
                    )

            # ===== ★ 消融项 (2): latent mixup 软标签辅助损失 =====
            mixup_probs = out.get("mixup_probs", None)
            if mixup_probs is not None and out.get("mixup_soft_targets") is not None:
                mixup_mask = out.get("mixup_mask", None)
                if mixup_mask is None:
                    mixup_mask = torch.ones(
                        mixup_probs.shape[0], dtype=torch.bool, device=mixup_probs.device
                    )
                mix_loss = soft_target_ce_loss(
                    mixup_probs[mixup_mask],
                    out["mixup_soft_targets"][mixup_mask],
                    class_weights=class_weights,
                    gamma=1.0,
                )
                loss = loss + self.latent_mixup_loss_weight * mix_loss
                if batch_idx % 200 == 0:
                    print(f"[MIXUP] Step {batch_idx}: applied={int(mixup_mask.sum().item())}/{mixup_probs.shape[0]}, loss={mix_loss.item():.4f}")

            if self.use_aux_3class_head and self.merged3_head is not None and self.aux_3class_loss_weight > 0:
                merged3_logits = out.get("merged3_logits", None)
                merged3_pred_class = out.get("merged3_pred_class", None)
                if merged3_logits is not None:
                    merged3_weights = torch.stack([
                        class_weights[0] + class_weights[1],
                        class_weights[2] + class_weights[3],
                        class_weights[4] + class_weights[5],
                    ])
                    sample_boost = self._get_target_boost_vector(batch, merged3_logits.shape[0], self.device)
                    sample_boost = sample_boost * self._get_target_middle_boost_vector(
                        batch, target_class_3, merged3_logits.shape[0], self.device
                    )
                    merged3_loss_vec = F.cross_entropy(merged3_logits, target_class_3, reduction="none")
                    merged3_loss = (merged3_loss_vec * merged3_weights[target_class_3] * sample_boost).mean()
                    loss = loss + self.aux_3class_loss_weight * merged3_loss
                    if batch_idx % 100 == 0 and merged3_pred_class is not None:
                        merged3_acc = (merged3_pred_class == target_class_3).float().mean().item()
                        boosted = int((sample_boost > 1.0).sum().item())
                        print(f"[3CLASS-HEAD] Step {batch_idx}: loss={merged3_loss.item():.4f}, acc={merged3_acc:.2%}, boosted={boosted}")
            if (
                self.target_low_nonlow_head is not None
                and self.target_low_nonlow_targets
                and self.target_low_nonlow_loss_weight > 0.0
            ):
                low_nonlow_logits = out.get("target_low_nonlow_logits", None)
                if low_nonlow_logits is not None:
                    target_mask = self._get_target_membership_mask(
                        batch, self.target_low_nonlow_targets, low_nonlow_logits.shape[0], self.device
                    )
                    if bool(target_mask.any().item()):
                        binary_target = (target_class_3 > 0).long()
                        low_nonlow_loss = F.cross_entropy(
                            low_nonlow_logits[target_mask],
                            binary_target[target_mask],
                        )
                        loss = loss + self.target_low_nonlow_loss_weight * low_nonlow_loss
            if (
                self.target_high_nonhigh_head is not None
                and self.target_high_nonhigh_targets
                and self.target_high_nonhigh_loss_weight > 0.0
            ):
                high_nonhigh_logits = out.get("target_high_nonhigh_logits", None)
                if high_nonhigh_logits is not None:
                    target_mask = self._get_target_membership_mask(
                        batch, self.target_high_nonhigh_targets, high_nonhigh_logits.shape[0], self.device
                    )
                    if bool(target_mask.any().item()):
                        binary_target = (target_class_3 == 2).long()
                        high_nonhigh_loss = F.cross_entropy(
                            high_nonhigh_logits[target_mask],
                            binary_target[target_mask],
                        )
                        loss = loss + self.target_high_nonhigh_loss_weight * high_nonhigh_loss
            if (
                getattr(self, "target_mid_low_head", None) is not None
                and self.target_mid_low_targets
                and self.target_mid_low_loss_weight > 0.0
            ):
                mid_low_logits = out.get("target_mid_low_logits", None)
                if mid_low_logits is not None:
                    target_mask = self._get_target_membership_mask(
                        batch, self.target_mid_low_targets, mid_low_logits.shape[0], self.device
                    )
                    if bool(target_mask.any().item()):
                        non_high_mask = target_mask & (target_class_3 < 2)
                        if bool(non_high_mask.any().item()):
                            binary_target = (target_class_3 == 1).long()
                            mid_low_loss = F.cross_entropy(
                                mid_low_logits[non_high_mask],
                                binary_target[non_high_mask],
                            )
                            loss = loss + self.target_mid_low_loss_weight * mid_low_loss
            if self.use_targetwise_ranking:
                loss = loss + self._compute_targetwise_ranking_loss(pred, target_class_3, batch)
            if self.pp_quality_head is not None and self.pp_quality_aux_loss_weight > 0.0:
                pp_quality_pred = out.get("pp_quality_pred", None)
                pp_quality_target = batch.get("pp_quality_target", None)
                if pp_quality_pred is not None and pp_quality_target is not None:
                    pp_quality_target = pp_quality_target.to(self.device, dtype=torch.float32)
                    if pp_quality_target.dim() == 1:
                        pp_quality_target = pp_quality_target.unsqueeze(0)
                    pp_quality_loss = F.smooth_l1_loss(pp_quality_pred, pp_quality_target)
                    loss = loss + self.pp_quality_aux_loss_weight * pp_quality_loss
                    if batch_idx % 100 == 0:
                        print(f"[PP-QUALITY] Step {batch_idx}: aux_loss={pp_quality_loss.item():.4f}")

            # Clean-latent: EMA center separation + class anchor
            if latent is not None:
                center_pull_l, center_margin_l = self._compute_center_losses(latent, target_class)
                anchor_l = self._class_anchor_loss(latent, target_class)
                loss = loss + self.center_pull_weight * center_pull_l \
                            + self.margin_loss_weight * center_margin_l \
                            + self.class_anchor_weight * anchor_l
                self._update_ema_class_centers(latent, target_class)
                if batch_idx % 200 == 0 and (self.use_ema_class_centers or self.class_anchor_weight > 0):
                    print(f"[CENTER] Step {batch_idx}: "
                          f"pull={float(center_pull_l):.4f} "
                          f"margin={float(center_margin_l):.4f} "
                          f"anchor={float(anchor_l):.4f} "
                          f"centers={self._ema_class_centers.detach().cpu().numpy().tolist()}")

            # Latent 软正则
            if latent is not None:
                lower_pen = F.relu(-3.0 - latent).pow(2).mean()
                upper_pen = F.relu(latent - 4.5).pow(2).mean()
                loss = loss + 0.0005 * (lower_pen + upper_pen)

            # 记录分类
            if pred_class is not None:
                self._train_pred_classes.extend(pred_class.detach().cpu().numpy().tolist())
                self._train_true_classes.extend(target_class.detach().cpu().numpy().tolist())

            # 调试
            if batch_idx % 100 == 0:
                if latent is not None:
                    print(f"\n[LATENT] Step {batch_idx}: range=[{latent.min().item():.3f}, {latent.max().item():.3f}], "
                          f"mean={latent.mean().item():.3f}")
                if self.ordinal_head is not None:
                    th = self.ordinal_head.get_ordered_thresholds()
                    gaps = th[:-1] - th[1:]
                    print(f"  thresholds: {th.detach().cpu().numpy()}")
                    print(f"  gaps: {gaps.detach().cpu().numpy()}")
                    print(f"  temperature: {self.ordinal_head.temperature.item():.4f}")
                # ★ 每类平均概率（诊断类别3是否被预测）
                if class_probs is not None and batch_idx % 200 == 0:
                    mean_probs = class_probs.mean(dim=0).detach().cpu().numpy()
                    print(f"  各类平均概率: {[f'{p:.3f}' for p in mean_probs]}")

            if batch_idx % 50 == 0:
                acc = (pred_class == target_class).float().mean().item() if pred_class is not None else 0
                print(f"\n[LOSS] Step {batch_idx}: Loss={loss.item():.4f}, Acc={acc:.2%}")
        else:
            loss = F.mse_loss(pred, target)
            if batch_idx % 50 == 0:
                print(f"\n[LOSS] Step {batch_idx}: MSE={loss.item():.4f}")

        if not torch.isfinite(loss) or not loss.requires_grad:
            return None

        # ===== 记录 =====
        self._train_losses_this_epoch.append(loss.detach().cpu().item())
        self._train_loss_per_step.append(loss.detach().cpu().item())
        self._train_preds.extend(pred.detach().cpu().numpy().tolist())
        self._train_targets.extend(target.detach().cpu().numpy().tolist())

        # 异常值检测
        record_ids = batch.get("_record_id", [f"s{batch_idx}_{i}" for i in range(pred.shape[0])])
        pred_np = pred.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        if isinstance(pred_np, (int, float)):
            pred_np = np.array([pred_np])
        if isinstance(target_np, (int, float)):
            target_np = np.array([target_np])
        if isinstance(record_ids, str):
            record_ids = [record_ids]
        for i in range(len(pred_np)):
            rid = record_ids[i] if i < len(record_ids) else f"s{batch_idx}_{i}"
            p_v = float(pred_np[i]) if pred_np.ndim > 0 else float(pred_np)
            t_v = float(target_np[i]) if target_np.ndim > 0 else float(target_np)
            self._sample_errors.append({
                "record_id": rid, "pred": p_v, "target": t_v,
                "error": abs(p_v - t_v), "epoch": self.current_epoch, "step": batch_idx,
            })

        # 梯度检查（低频）
        if batch_idx % 200 == 0:
            check_module = 'ordinal_head' if self.use_ordinal_regression else 'affinity_mlp'
            grad_norms = []
            for name, p in self.named_parameters():
                if p.requires_grad and p.grad is not None and (check_module in name or 'pair_decomposition' in name or 'single_rep' in name or 'fusion_gate' in name):
                    grad_norms.append(p.grad.norm().item())
            if grad_norms:
                print(f"[GRAD] Step {batch_idx}: mean={np.mean(grad_norms):.4e}, max={np.max(grad_norms):.4e}")

        try:
            if self._train_stream_fh is not None:
                self._train_stream_fh.write(f"{loss.detach().cpu().item()}\n")
        except Exception:
            pass

        self.log("train_affinity_loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        return loss

    # =================================================================
    # Epoch hooks
    # =================================================================
    def on_train_start(self):
        """延迟打开训练流文件，避免 SWA deepcopy 时失败（TextIOWrapper 不可 pickle）"""
        if self._train_stream_fh is None:
            self._train_stream_fh = open(self._train_stream_path, "a", buffering=1)

    def on_train_epoch_start(self):
        self._train_preds = []
        self._train_targets = []
        self._train_losses_this_epoch = []
        self._train_pred_classes = []
        self._train_true_classes = []

        if self.current_epoch == 0 or self.current_epoch % 5 == 0:
            nan_params = []
            for name, p in self.named_parameters():
                if p.requires_grad and not torch.isfinite(p).all():
                    nan_params.append(name)
            if nan_params:
                print(f"[ERROR] {len(nan_params)} 个参数含 NaN/Inf，重新初始化")
                for name, p in self.named_parameters():
                    if name in nan_params:
                        with torch.no_grad():
                            if p.dim() >= 2:
                                nn.init.xavier_uniform_(p, gain=0.01)
                            else:
                                p.fill_(0.0)

    def on_train_epoch_end(self):
        if len(self._train_losses_this_epoch) == 0:
            return

        mean_train_loss = float(sum(self._train_losses_this_epoch) / len(self._train_losses_this_epoch))

        # Pearson R
        try:
            preds_np = np.array(self._train_preds)
            targets_np = np.array(self._train_targets)
            print(f"\n[DEBUG] 训练集统计 (Epoch {self.current_epoch}):")
            print(f"  - 样本数: {len(preds_np)}")
            print(f"  - 预测值范围: [{preds_np.min():.4f}, {preds_np.max():.4f}]")
            print(f"  - 预测值均值±标准差: {preds_np.mean():.4f} ± {preds_np.std():.4f}")
            print(f"  - 目标值范围: [{targets_np.min():.4f}, {targets_np.max():.4f}]")
            print(f"  - 目标值均值±标准差: {targets_np.mean():.4f} ± {targets_np.std():.4f}")

            if len(preds_np) > 1 and np.std(preds_np) > 1e-8 and np.std(targets_np) > 1e-8:
                train_r, p_value = pearsonr(preds_np, targets_np)
                if np.isnan(train_r):
                    train_r = 0.0
                print(f"  - Pearson R: {train_r:.4f} (p-value: {p_value:.4e})")
            else:
                train_r = 0.0
        except Exception as e:
            print(f"[WARN] 训练集R计算失败: {e}")
            train_r = 0.0

        current_lr = self.trainer.optimizers[0].param_groups[0]['lr']
        print(f"[INFO] Current learning rate: {current_lr:.2e}")

        self.log("train_epoch_mean_loss", mean_train_loss, prog_bar=True)
        self.log("train_r", train_r if not np.isnan(train_r) else 0.0, prog_bar=True)
        self._train_r_per_epoch.append(train_r if not np.isnan(train_r) else 0.0)

        if self.use_ordinal_regression and len(self._train_pred_classes) > 0:
            pred_cls = np.array(self._train_pred_classes)
            true_cls = np.array(self._train_true_classes)
            train_acc = (pred_cls == true_cls).mean()
            train_mae = np.abs(pred_cls - true_cls).mean()
            self._train_accuracy_per_epoch.append(train_acc)
            self._train_mae_per_epoch.append(train_mae)
            self.log("train_accuracy", train_acc, prog_bar=True)
            self.log("train_ordinal_mae", train_mae, prog_bar=True)
            print(f"[INFO] Training Epoch End - Loss: {mean_train_loss:.4f}, Acc: {train_acc:.2%}, MAE: {train_mae:.4f}")

            if self.current_epoch % 5 == 0 and HAS_SKLEARN:
                print("[INFO] 训练集各类别准确率:")
                for c in range(self.num_classes):
                    m = true_cls == c
                    if m.sum() > 0:
                        print(f"  类别 {c}: {(pred_cls[m] == c).mean():.2%} ({m.sum()} 样本)")
        else:
            print(f"[INFO] Training Epoch End - Loss: {mean_train_loss:.4f}, R: {train_r:.4f}")

        self._detect_and_report_outliers()

    # =================================================================
    # Validation
    # =================================================================
    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        if batch is None or not isinstance(batch, dict) or batch.get("_is_dummy", False):
            return None
        target = batch.get("target_affinity", None)
        if target is None:
            return None

        try:
            with torch.no_grad():
                out = self.forward_with_precomputed(batch)
        except Exception as e:
            print(f"[VAL ERROR] Batch {batch_idx}: {e}")
            return None

        pred = out.get("affinity_pred_value", None)
        if pred is None:
            return None

        pred = pred.to(self.device).float().squeeze()
        target = target.to(self.device).float().squeeze()
        if pred.dim() == 0:
            pred = pred.unsqueeze(0)
        if target.dim() == 0:
            target = target.unsqueeze(0)

        if self.use_ordinal_regression:
            class_probs = out.get("class_probs", None)
            pred_class = out.get("pred_class", None)
            cumprobs = out.get("cumprobs", None)
            if class_probs is None or pred_class is None:
                return None

            target_class = log_ic50_to_class(target, self.num_classes)
            target_class_3 = self._to_three_class(target_class)
            class_weights = self.class_weights.to(self.device)

            # ★ 验证用固定权重（避免 stage 切换导致 val loss 跳变）
            if self.use_multi_task_loss and cumprobs is not None:
                current_thresholds = None
                if self.ordinal_head is not None:
                    current_thresholds = self.ordinal_head.get_ordered_thresholds()

                reg_w, rank_w = self.stage2_regression_weight, self.stage2_ranking_weight
                focal_gamma_pc = self.focal_gamma_per_class.to(self.device) if self.use_adaptive_focal_gamma else None
                loss_dict = multi_task_ordinal_loss(
                    class_probs=class_probs, cumprobs=cumprobs,
                    latent=pred, target_class=target_class, target_continuous=target,
                    class_weights=class_weights,
                    ordinal_weight=1.0,
                    regression_weight=reg_w,
                    ranking_weight=rank_w,
                    use_focal=self.use_focal_loss,
                    focal_gamma=self.focal_loss_gamma,
                    focal_gamma_per_class=focal_gamma_pc,
                    distance_penalty=self.distance_penalty,
                    ranking_margin=self.ranking_margin,
                    label_smoothing=self.label_smoothing,
                    label_smoothing_tau=self.label_smoothing_tau,
                    num_classes=self.num_classes,
                    thresholds=current_thresholds,
                    threshold_reg_weight=self.threshold_reg_weight,
                    threshold_min_gap=self.threshold_min_gap,
                )
                loss = loss_dict["total"]
            else:
                if self.use_focal_loss:
                    if self.use_adaptive_focal_gamma:
                        loss = ordinal_focal_loss_adaptive(
                            class_probs, target_class, class_weights=class_weights,
                            gamma_per_class=self.focal_gamma_per_class.to(self.device),
                            default_gamma=self.focal_loss_gamma,
                            distance_penalty=self.distance_penalty,
                        )
                    else:
                        loss = ordinal_focal_loss(
                            class_probs, target_class, class_weights=class_weights,
                            gamma=self.focal_loss_gamma, distance_penalty=self.distance_penalty,
                        )
                else:
                    loss = ordinal_cross_entropy_loss(
                        class_probs, target_class, class_weights=class_weights,
                        label_smoothing=self.label_smoothing,
                    )

            if self.use_aux_3class_head and self.merged3_head is not None and self.aux_3class_loss_weight > 0:
                merged3_logits = out.get("merged3_logits", None)
                if merged3_logits is not None:
                    merged3_weights = torch.stack([
                        class_weights[0] + class_weights[1],
                        class_weights[2] + class_weights[3],
                        class_weights[4] + class_weights[5],
                    ])
                    sample_boost = self._get_target_boost_vector(batch, merged3_logits.shape[0], self.device)
                    sample_boost = sample_boost * self._get_target_middle_boost_vector(
                        batch, target_class_3, merged3_logits.shape[0], self.device
                    )
                    merged3_loss_vec = F.cross_entropy(merged3_logits, target_class_3, reduction="none")
                    merged3_loss = (merged3_loss_vec * merged3_weights[target_class_3] * sample_boost).mean()
                    loss = loss + self.aux_3class_loss_weight * merged3_loss
            if (
                self.target_low_nonlow_head is not None
                and self.target_low_nonlow_targets
                and self.target_low_nonlow_loss_weight > 0.0
            ):
                low_nonlow_logits = out.get("target_low_nonlow_logits", None)
                if low_nonlow_logits is not None:
                    target_mask = self._get_target_membership_mask(
                        batch, self.target_low_nonlow_targets, low_nonlow_logits.shape[0], self.device
                    )
                    if bool(target_mask.any().item()):
                        binary_target = (target_class_3 > 0).long()
                        low_nonlow_loss = F.cross_entropy(
                            low_nonlow_logits[target_mask],
                            binary_target[target_mask],
                        )
                        loss = loss + self.target_low_nonlow_loss_weight * low_nonlow_loss
            if (
                self.target_high_nonhigh_head is not None
                and self.target_high_nonhigh_targets
                and self.target_high_nonhigh_loss_weight > 0.0
            ):
                high_nonhigh_logits = out.get("target_high_nonhigh_logits", None)
                if high_nonhigh_logits is not None:
                    target_mask = self._get_target_membership_mask(
                        batch, self.target_high_nonhigh_targets, high_nonhigh_logits.shape[0], self.device
                    )
                    if bool(target_mask.any().item()):
                        binary_target = (target_class_3 == 2).long()
                        high_nonhigh_loss = F.cross_entropy(
                            high_nonhigh_logits[target_mask],
                            binary_target[target_mask],
                        )
                        loss = loss + self.target_high_nonhigh_loss_weight * high_nonhigh_loss
            if self.use_targetwise_ranking:
                loss = loss + self._compute_targetwise_ranking_loss(pred, target_class_3, batch)
            if self.pp_quality_head is not None and self.pp_quality_aux_loss_weight > 0.0:
                pp_quality_pred = out.get("pp_quality_pred", None)
                pp_quality_target = batch.get("pp_quality_target", None)
                if pp_quality_pred is not None and pp_quality_target is not None:
                    pp_quality_target = pp_quality_target.to(self.device, dtype=torch.float32)
                    if pp_quality_target.dim() == 1:
                        pp_quality_target = pp_quality_target.unsqueeze(0)
                    pp_quality_loss = F.smooth_l1_loss(pp_quality_pred, pp_quality_target)
                    loss = loss + self.pp_quality_aux_loss_weight * pp_quality_loss

            pc_cpu = pred_class.detach().cpu().numpy()
            tc_cpu = target_class.detach().cpu().numpy()
            if pc_cpu.ndim == 0:
                self._val_pred_classes_this_epoch.append(int(pc_cpu))
                self._val_true_classes_this_epoch.append(int(tc_cpu))
            else:
                self._val_pred_classes_this_epoch.extend(pc_cpu.tolist())
                self._val_true_classes_this_epoch.extend(tc_cpu.tolist())

            # ★ 收集 latent 用于训练后阈值优化
            latent_val = pred.detach().cpu()
            if latent_val.dim() == 0:
                self._val_latents_this_epoch.append(latent_val.item())
                self._val_true_classes_for_opt.append(int(tc_cpu))
            else:
                self._val_latents_this_epoch.extend(latent_val.numpy().tolist())
                self._val_true_classes_for_opt.extend(tc_cpu.tolist())
        else:
            loss = F.mse_loss(pred, target)

        self._val_losses_this_epoch.append(loss.detach().cpu().item())
        pred_cpu = pred.detach().cpu()
        target_cpu = target.detach().cpu()
        if pred_cpu.dim() == 1:
            self._val_preds_this_epoch.extend(pred_cpu.numpy().tolist())
            self._val_targets_this_epoch.extend(target_cpu.numpy().tolist())
        else:
            self._val_preds_this_epoch.append(pred_cpu.item())
            self._val_targets_this_epoch.append(target_cpu.item())

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_start(self):
        self._val_losses_this_epoch = []
        self._val_preds_this_epoch = []
        self._val_targets_this_epoch = []
        self._val_pred_classes_this_epoch = []
        self._val_true_classes_this_epoch = []
        self._val_latents_this_epoch = []
        self._val_true_classes_for_opt = []

    def _evaluate_ext_adapt_merged3_head_bacc(self) -> float:
        loader = getattr(self, "_ext_adapt_eval_loader", None)
        if loader is None or not HAS_SKLEARN:
            return 0.0

        preds = []
        trues = []
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                for batch in loader:
                    if batch is None:
                        continue
                    batch_dev = {}
                    for k, v in batch.items():
                        if torch.is_tensor(v):
                            batch_dev[k] = v.to(self.device)
                        else:
                            batch_dev[k] = v
                    out = self(batch_dev)
                    pred3 = out.get("merged3_pred_class_two_step", out.get("merged3_pred_class", None))
                    pred6 = out.get("pred_class", None)
                    target = batch_dev.get("target_affinity", None)
                    if target is None:
                        continue
                    if pred3 is None:
                        if pred6 is None:
                            continue
                        pred3 = self._to_three_class(pred6)
                    target_class = log_ic50_to_class(target, self.num_classes)
                    target_class_3 = self._to_three_class(target_class)
                    preds.extend(pred3.detach().view(-1).cpu().numpy().astype(int).tolist())
                    trues.extend(target_class_3.detach().view(-1).cpu().numpy().astype(int).tolist())
        finally:
            if was_training:
                self.train()

        if len(trues) < 2 or len(np.unique(trues)) < 2:
            return 0.0
        try:
            return float(balanced_accuracy_score(np.asarray(trues, dtype=int), np.asarray(preds, dtype=int)))
        except Exception as e:
            print(f"[WARN] ext_adapt merged3 bacc failed: {e}")
            return 0.0


    def on_validation_epoch_end(self):
        if getattr(self.trainer, "sanity_checking", False):
            print("[INFO] 跳过 sanity validation 的 best-epoch/阈值缓存更新")
            self._val_losses_this_epoch = []
            self._val_preds_this_epoch = []
            self._val_targets_this_epoch = []
            self._val_pred_classes_this_epoch = []
            self._val_true_classes_this_epoch = []
            self._val_latents_this_epoch = []
            self._val_true_classes_for_opt = []
            return

        if len(self._val_losses_this_epoch) == 0:
            mean_val = float("nan")
            r_val = 0.0
        else:
            mean_val = float(sum(self._val_losses_this_epoch) / len(self._val_losses_this_epoch))
            try:
                preds_np = np.array(self._val_preds_this_epoch)
                targets_np = np.array(self._val_targets_this_epoch)
                print(f"\n[DEBUG] 验证集统计:")
                print(f"  - 样本数: {len(preds_np)}")
                print(f"  - 预测值: min={preds_np.min():.4f}, max={preds_np.max():.4f}, mean={preds_np.mean():.4f}, std={preds_np.std():.4f}")
                print(f"  - 目标值: min={targets_np.min():.4f}, max={targets_np.max():.4f}, mean={targets_np.mean():.4f}, std={targets_np.std():.4f}")

                if len(preds_np) > 1 and np.std(preds_np) > 1e-10 and np.std(targets_np) > 1e-10:
                    r_val, _ = pearsonr(preds_np, targets_np)
                    if np.isnan(r_val) or np.isinf(r_val):
                        r_val = 0.0
                    print(f"  - 最终 Pearson R: {r_val:.4f}")
                else:
                    r_val = 0.0
            except Exception as e:
                print(f"[ERROR] Pearson R: {e}")
                r_val = 0.0

        self._val_loss_per_epoch.append(mean_val if not np.isnan(mean_val) else 0.0)
        self._val_r_per_epoch.append(r_val)
        self.log("val_epoch_mean_loss", mean_val if not np.isnan(mean_val) else 0.0, prog_bar=True)
        self.log("val/epoch_mean_loss", mean_val if not np.isnan(mean_val) else 0.0, prog_bar=True)
        self.log("val_r", r_val, prog_bar=True)

        # 有序回归指标
        val_acc = val_mae = val_kappa = val_balanced_acc = val_macro_f1 = val_spearman = 0.0
        val_head_bacc_3 = 0.0
        val_opt_acc = val_opt_bacc = val_opt_kappa = val_opt_f1 = 0.0
        val_opt_thresholds = None
        if self.use_ordinal_regression and len(self._val_pred_classes_this_epoch) > 0:
            pred_cls = np.array(self._val_pred_classes_this_epoch)
            true_cls = np.array(self._val_true_classes_this_epoch)
            val_acc = (pred_cls == true_cls).mean()
            val_mae = np.abs(pred_cls - true_cls).mean()

            if HAS_SKLEARN and len(np.unique(true_cls)) > 1:
                try:
                    val_kappa = cohen_kappa_score(true_cls, pred_cls, weights='quadratic')
                except Exception:
                    val_kappa = 0.0
                try:
                    val_balanced_acc = balanced_accuracy_score(true_cls, pred_cls)
                except Exception:
                    val_balanced_acc = 0.0
                try:
                    val_macro_f1 = f1_score(true_cls, pred_cls, average='macro', zero_division=0)
                except Exception:
                    val_macro_f1 = 0.0

            if self.num_classes == 3:
                true_cls_3 = np.clip(true_cls, 0, 2)
                pred_cls_3 = np.clip(pred_cls, 0, 2)
            else:
                true_cls_3 = np.clip(true_cls // 2, 0, 2)
                pred_cls_3 = np.clip(pred_cls // 2, 0, 2)
            if HAS_SKLEARN and len(np.unique(true_cls_3)) > 1:
                try:
                    val_head_bacc_3 = float(
                        balanced_accuracy_score(true_cls_3, pred_cls_3)
                    )
                except Exception:
                    val_head_bacc_3 = 0.0

            if HAS_SCIPY_SPEARMAN and len(pred_cls) > 2:
                try:
                    val_spearman, _ = spearmanr(true_cls, pred_cls)
                    if np.isnan(val_spearman):
                        val_spearman = 0.0
                except Exception:
                    val_spearman = 0.0

            self._val_accuracy_per_epoch.append(val_acc)
            self._val_mae_per_epoch.append(val_mae)
            self._val_kappa_per_epoch.append(val_kappa)

            self.log("val_accuracy", val_acc, prog_bar=True)
            self.log("val_ordinal_mae", val_mae, prog_bar=True)
            self.log("val_kappa", val_kappa, prog_bar=True)
            self.log("val_balanced_acc", val_balanced_acc)
            self.log("val_macro_f1", val_macro_f1)
            self.log("val_spearman", val_spearman)
            self.log("val_merged3_head_balanced_acc", val_head_bacc_3)

            if (
                (not self.disable_validation_rethreshold)
                and len(self._val_latents_this_epoch) >= 10
                and len(np.unique(true_cls)) > 1
            ):
                try:
                    val_opt_thresholds, opt_metrics = self._fast_optimize_thresholds_for_validation(
                        np.array(self._val_latents_this_epoch, dtype=float),
                        np.array(self._val_true_classes_for_opt, dtype=int),
                    )
                    if val_opt_thresholds is not None and opt_metrics is not None:
                        val_opt_acc = opt_metrics["acc"]
                        val_opt_bacc = opt_metrics["bacc"]
                        val_opt_kappa = opt_metrics["kappa"]
                        val_opt_f1 = opt_metrics["f1"]
                except Exception as e:
                    print(f"[WARN] 验证期快速重阈值失败: {e}")

            self.log("val_kappa_rethreshold", val_opt_kappa, prog_bar=True)
            self.log("val_balanced_acc_rethreshold", val_opt_bacc)
            self.log("val_accuracy_rethreshold", val_opt_acc)
            self.log("val_macro_f1_rethreshold", val_opt_f1)

            print(f"\n[INFO] Validation Epoch End - Loss: {mean_val:.4f}")
            print(f"[INFO] 核心指标: Acc={val_acc:.2%}, Balanced Acc={val_balanced_acc:.2%}, MAE={val_mae:.4f}")
            print(f"[INFO] 相关性: Kappa={val_kappa:.4f}, Spearman={val_spearman:.4f}, Macro F1={val_macro_f1:.4f}")
            print(f"[INFO] 3HEAD 指标: Balanced Acc={val_head_bacc_3:.2%}")
            if val_opt_thresholds is not None:
                print(f"[INFO] 快速重阈值: Acc={val_opt_acc:.2%}, Balanced Acc={val_opt_bacc:.2%}, "
                      f"Kappa={val_opt_kappa:.4f}, Macro F1={val_opt_f1:.4f}")
                print(f"[INFO] 快速重阈值边界: {val_opt_thresholds}")
            elif self.disable_validation_rethreshold:
                print("[INFO] 快速重阈值: 已关闭，优先观察 3HEAD / 原始几何表现")
            print(f"[INFO] 各类别验证准确率:")
            for c in range(self.num_classes):
                m = true_cls == c
                if m.sum() > 0:
                    print(f"  类别 {c}: {(pred_cls[m] == c).mean():.2%} ({m.sum()} 样本)")

            # ★ 阈值区间诊断
            if self.ordinal_head is not None:
                try:
                    intervals = self.ordinal_head.get_class_intervals()
                    gaps = self.ordinal_head.get_threshold_gaps()
                    print(f"[INFO] 阈值间距: {gaps.detach().cpu().numpy()}")
                    for c, (lo, hi) in sorted(intervals.items()):
                        pred_in_class = (pred_cls == c).sum()
                        print(f"  类别 {c}: latent ∈ ({lo:.2f}, {hi:.2f}], 预测分配={pred_in_class}")
                except Exception as e:
                    print(f"[WARN] 阈值诊断失败: {e}")
        else:
            print(f"\n[INFO] Validation Epoch End - Loss: {mean_val:.4f}, R: {r_val:.4f}")

        ext_adapt_merged3_head_bacc = 0.0
        stage2_hybrid_monitor = 0.0
        if self.freeze_affinity_backbone:
            if self._ext_adapt_eval_loader is None:
                # The legacy metric key is retained for checkpoint compatibility.
                # With the unified split, only independent validation data selects Stage2.
                stage2_hybrid_monitor = val_head_bacc_3 if self.stage2_monitor_merged3_primary else val_opt_bacc
                print(f"[INFO] Stage2 validation-only monitor = {stage2_hybrid_monitor:.4f}")
            else:
                ext_adapt_merged3_head_bacc = self._evaluate_ext_adapt_merged3_head_bacc()
                if self.stage2_monitor_merged3_primary:
                    stage2_hybrid_monitor = 0.7 * ext_adapt_merged3_head_bacc + 0.3 * val_head_bacc_3
                else:
                    stage2_hybrid_monitor = 0.6 * ext_adapt_merged3_head_bacc + 0.4 * val_opt_bacc
                self.log("ext_adapt_merged3_head_balanced_acc", ext_adapt_merged3_head_bacc, prog_bar=True)
                print(f"[INFO] legacy external-adapt hybrid monitor = {stage2_hybrid_monitor:.4f}")
            self.log("stage2_hybrid_monitor", stage2_hybrid_monitor, prog_bar=True)
        # 最佳 epoch：与 ModelCheckpoint 一致；Stage2 验证指标，Stage1 val_r。
        if self.use_ordinal_regression:
            monitor_score = stage2_hybrid_monitor if self.freeze_affinity_backbone else r_val
            if monitor_score > self._best_monitor_score:
                self._best_monitor_score = monitor_score
                self._best_val_loss = mean_val if not np.isnan(mean_val) else float('inf')
                self._best_epoch = self.current_epoch
                self._best_optimized_thresholds = None if val_opt_thresholds is None else np.array(val_opt_thresholds, copy=True)
                self._best_val_preds = self._val_preds_this_epoch.copy()
                self._best_val_targets = self._val_targets_this_epoch.copy()
                self._best_val_pred_classes = self._val_pred_classes_this_epoch.copy()
                self._best_val_true_classes = self._val_true_classes_this_epoch.copy()
                self._best_val_latents = self._val_latents_this_epoch.copy()
                self._best_val_true_classes_for_opt = self._val_true_classes_for_opt.copy()
                if len(self._train_preds) > 0:
                    self._best_train_preds = self._train_preds.copy()
                    self._best_train_targets = self._train_targets.copy()
                print(f"[INFO] ✓ 新最佳! Epoch {self._best_epoch}, "
                      f"{self._best_monitor_name}={self._best_monitor_score:.4f}, Val Loss={self._best_val_loss:.4f}")
        else:
            cur_val = mean_val if not np.isnan(mean_val) else float('inf')
            if cur_val < self._best_val_loss:
                self._best_val_loss = cur_val
                self._best_epoch = self.current_epoch
                self._best_val_preds = self._val_preds_this_epoch.copy()
                self._best_val_targets = self._val_targets_this_epoch.copy()
                if len(self._train_preds) > 0:
                    self._best_train_preds = self._train_preds.copy()
                    self._best_train_targets = self._train_targets.copy()
                print(f"[INFO] ✓ 新最佳! Epoch {self._best_epoch}, Val Loss: {self._best_val_loss:.4f}")

        self._val_losses_this_epoch = []
        self._val_preds_this_epoch = []
        self._val_targets_this_epoch = []
        self._val_pred_classes_this_epoch = []
        self._val_true_classes_this_epoch = []

    def on_test_epoch_start(self):
        self._test_preds = []
        self._test_targets = []
        self._test_losses = []
        self._test_records = []

    def _load_saved_thresholds(self) -> Optional[np.ndarray]:
        # threshold-only calibration 阶段产出的阈值优先作为正式推理阈值
        if self._optimized_thresholds is not None:
            return np.asarray(self._optimized_thresholds, dtype=float)
        if self._best_optimized_thresholds is not None:
            self._optimized_thresholds = np.asarray(self._best_optimized_thresholds, dtype=float)
            return self._optimized_thresholds
        try:
            path = os.path.join(self.output_dir, "optimized_thresholds.npy")
            if os.path.exists(path):
                th = np.load(path)
                self._optimized_thresholds = np.asarray(th, dtype=float)
                return self._optimized_thresholds
        except Exception as e:
            print(f"[WARN] load optimized_thresholds.npy failed: {e}")
        return None

    def _load_saved_merged_3class_thresholds(self) -> Optional[np.ndarray]:
        if self._merged_3class_thresholds is not None:
            return np.asarray(self._merged_3class_thresholds, dtype=float)
        try:
            path = os.path.join(self.output_dir, "merged_3class_thresholds.npy")
            if os.path.exists(path):
                th = np.load(path)
                self._merged_3class_thresholds = np.asarray(th, dtype=float)
                return self._merged_3class_thresholds
        except Exception as e:
            print(f"[WARN] load merged_3class_thresholds.npy failed: {e}")
        return None

    def _load_saved_target_specific_3class_thresholds(self) -> Dict[str, np.ndarray]:
        if self._target_specific_merged3_thresholds:
            return {
                str(k): np.asarray(v, dtype=float)
                for k, v in self._target_specific_merged3_thresholds.items()
            }
        try:
            path = os.path.join(self.output_dir, "external_target_specific_3class_thresholds.json")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self._target_specific_merged3_thresholds = {
                    str(k): np.asarray(v, dtype=float) for k, v in raw.items()
                }
                return self._target_specific_merged3_thresholds
        except Exception as e:
            print(f"[WARN] load external_target_specific_3class_thresholds.json failed: {e}")
        return {}

    def _write_test_prediction_exports(self, run_name: str, preds_np: np.ndarray, targets_np: np.ndarray, test_r: float):
        try:
            if len(self._test_records) == 0:
                return
            out_csv = os.path.join(self.output_dir, f"{run_name}_predictions.csv")
            opt_th = self._load_saved_thresholds()
            fieldnames = [
                "record_id", "split", "true_log_ic50", "true_class",
                "pred_latent", "pred_class_raw", "pred_class_opt_threshold", "pred_class_merged3_head", "primary_target", "iptm"
            ]
            with open(out_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in self._test_records:
                    writer.writerow({k: row.get(k, "") for k in fieldnames})

            raw_classes = np.array([int(r.get("pred_class_raw", 0)) for r in self._test_records], dtype=int)
            true_classes = np.array([int(r.get("true_class", 0)) for r in self._test_records], dtype=int)
            opt_classes = np.array([int(r.get("pred_class_opt_threshold", r.get("pred_class_raw", 0))) for r in self._test_records], dtype=int)
            latent_stats = {
                "min": float(preds_np.min()) if len(preds_np) else float("nan"),
                "max": float(preds_np.max()) if len(preds_np) else float("nan"),
                "mean": float(preds_np.mean()) if len(preds_np) else float("nan"),
                "std": float(preds_np.std()) if len(preds_np) else float("nan"),
            }
            print("[TEST-DIAG][{}] latent: min={:.4f}, max={:.4f}, mean={:.4f}, std={:.4f}".format(
                run_name, latent_stats["min"], latent_stats["max"], latent_stats["mean"], latent_stats["std"]
            ))
            print("[TEST-DIAG][{}] true class dist: {}".format(run_name, dict(zip(*np.unique(true_classes, return_counts=True)))))
            print("[TEST-DIAG][{}] raw pred dist: {}".format(run_name, dict(zip(*np.unique(raw_classes, return_counts=True)))))
            print("[TEST-DIAG][{}] opt pred dist: {}".format(run_name, dict(zip(*np.unique(opt_classes, return_counts=True)))))

            raw_acc = float((raw_classes == true_classes).mean()) if len(true_classes) else float("nan")
            opt_acc = float((opt_classes == true_classes).mean()) if len(true_classes) else float("nan")
            try:
                raw_bacc = float(balanced_accuracy_score(true_classes, raw_classes))
                opt_bacc = float(balanced_accuracy_score(true_classes, opt_classes))
            except Exception:
                raw_bacc = float("nan")
                opt_bacc = float("nan")
            try:
                raw_kappa = float(cohen_kappa_score(true_classes, raw_classes, weights='quadratic'))
                opt_kappa = float(cohen_kappa_score(true_classes, opt_classes, weights='quadratic'))
            except Exception:
                raw_kappa = float("nan")
                opt_kappa = float("nan")
            try:
                raw_f1 = float(f1_score(true_classes, raw_classes, average='macro', zero_division=0))
                opt_f1 = float(f1_score(true_classes, opt_classes, average='macro', zero_division=0))
            except Exception:
                raw_f1 = float("nan")
                opt_f1 = float("nan")

            print(f"[TEST-EVAL][{run_name}][RAW] Acc={raw_acc:.2%}, Balanced Acc={raw_bacc:.2%}, Kappa={raw_kappa:.4f}, Macro F1={raw_f1:.4f}")
            print(f"[TEST-EVAL][{run_name}][CAL] Acc={opt_acc:.2%}, Balanced Acc={opt_bacc:.2%}, Kappa={opt_kappa:.4f}, Macro F1={opt_f1:.4f}")
            print(f"[TEST-EVAL][{run_name}][CAL] 各类别准确率:")
            for c in range(self.num_classes):
                mask = true_classes == c
                if int(mask.sum()) > 0:
                    cls_acc = float((opt_classes[mask] == c).mean())
                    print(f"  类别 {c}: {cls_acc:.2%} ({int(mask.sum())} 样本)")

            if self.num_classes == 3:
                merge_map = np.arange(3, dtype=int)
                true_classes_3 = np.clip(true_classes, 0, 2)
                raw_classes_3 = np.clip(raw_classes, 0, 2)
                head_classes_3 = np.array([
                    int(r.get("pred_class_merged3_head", r.get("pred_class_raw", 0)))
                    for r in self._test_records
                ], dtype=int)
            else:
                merge_map = np.array([0, 0, 1, 1, 2, 2], dtype=int)
                true_classes_3 = merge_map[true_classes]
                raw_classes_3 = merge_map[np.clip(raw_classes, 0, 5)]
                head_classes_3 = np.array([
                    int(r.get("pred_class_merged3_head", merge_map[int(r.get("pred_class_raw", 0))]))
                    for r in self._test_records
                ], dtype=int)
            merged_th = self._load_saved_merged_3class_thresholds()
            target_specific_merged = self._load_saved_target_specific_3class_thresholds() if "external" in str(run_name).lower() else {}
            if merged_th is not None or target_specific_merged:
                opt_classes_3_list = []
                for i, row in enumerate(self._test_records):
                    target_name = str(row.get("primary_target", "")).strip()
                    th = target_specific_merged.get(target_name, merged_th)
                    if th is not None:
                        opt_cls = int(self._latent_to_class_np(np.asarray([preds_np[i]], dtype=float), np.asarray(th, dtype=float))[0])
                    else:
                        opt_cls = int(merge_map[np.clip(opt_classes[i], 0, 5)])
                    if (
                        self.target_low_nonlow_targets
                        and target_name in set(self.target_low_nonlow_targets)
                    ):
                        low_nonlow_pred = row.get("pred_class_low_nonlow_branch", None)
                        if low_nonlow_pred == 0:
                            opt_cls = 0
                        elif low_nonlow_pred == 1:
                            opt_cls = max(1, int(opt_cls))
                    if (
                        self.target_high_nonhigh_targets
                        and target_name in set(self.target_high_nonhigh_targets)
                    ):
                        high_nonhigh_pred = row.get("pred_class_high_nonhigh_branch", None)
                        high_nonhigh_prob = row.get("pred_prob_high_nonhigh_branch", None)
                        if high_nonhigh_pred == 1 and high_nonhigh_prob is not None and float(high_nonhigh_prob) >= self.target_high_nonhigh_force_threshold:
                            opt_cls = 2
                        elif self.target_mid_low_targets and target_name in set(self.target_mid_low_targets):
                            mid_low_pred = row.get("pred_class_mid_low_branch", None)
                            if mid_low_pred == 1:
                                opt_cls = 1
                            elif mid_low_pred == 0:
                                opt_cls = 0
                    opt_classes_3_list.append(opt_cls)
                opt_classes_3 = np.asarray(opt_classes_3_list, dtype=int)
            else:
                opt_classes_3 = merge_map[np.clip(opt_classes, 0, 5)]
            raw_acc_3 = float((raw_classes_3 == true_classes_3).mean()) if len(true_classes_3) else float("nan")
            head_acc_3 = float((head_classes_3 == true_classes_3).mean()) if len(true_classes_3) else float("nan")
            opt_acc_3 = float((opt_classes_3 == true_classes_3).mean()) if len(true_classes_3) else float("nan")
            try:
                raw_bacc_3 = float(balanced_accuracy_score(true_classes_3, raw_classes_3))
                head_bacc_3 = float(balanced_accuracy_score(true_classes_3, head_classes_3))
                opt_bacc_3 = float(balanced_accuracy_score(true_classes_3, opt_classes_3))
            except Exception:
                raw_bacc_3 = float("nan")
                head_bacc_3 = float("nan")
                opt_bacc_3 = float("nan")
            try:
                raw_kappa_3 = float(cohen_kappa_score(true_classes_3, raw_classes_3, weights='quadratic'))
                head_kappa_3 = float(cohen_kappa_score(true_classes_3, head_classes_3, weights='quadratic'))
                opt_kappa_3 = float(cohen_kappa_score(true_classes_3, opt_classes_3, weights='quadratic'))
            except Exception:
                raw_kappa_3 = float("nan")
                head_kappa_3 = float("nan")
                opt_kappa_3 = float("nan")
            try:
                raw_f1_3 = float(f1_score(true_classes_3, raw_classes_3, average='macro', zero_division=0))
                head_f1_3 = float(f1_score(true_classes_3, head_classes_3, average='macro', zero_division=0))
                opt_f1_3 = float(f1_score(true_classes_3, opt_classes_3, average='macro', zero_division=0))
            except Exception:
                raw_f1_3 = float("nan")
                head_f1_3 = float("nan")
                opt_f1_3 = float("nan")
            print(f"[TEST-EVAL][{run_name}][MERGED-3CLASS][RAW] Acc={raw_acc_3:.2%}, Balanced Acc={raw_bacc_3:.2%}, Kappa={raw_kappa_3:.4f}, Macro F1={raw_f1_3:.4f}")
            print(f"[TEST-EVAL][{run_name}][MERGED-3CLASS][HEAD] Acc={head_acc_3:.2%}, Balanced Acc={head_bacc_3:.2%}, Kappa={head_kappa_3:.4f}, Macro F1={head_f1_3:.4f}")
            print(f"[TEST-EVAL][{run_name}][MERGED-3CLASS][CAL] Acc={opt_acc_3:.2%}, Balanced Acc={opt_bacc_3:.2%}, Kappa={opt_kappa_3:.4f}, Macro F1={opt_f1_3:.4f}")

            per_target_rows = []
            target_to_indices: Dict[str, List[int]] = {}
            for idx, row in enumerate(self._test_records):
                target_name = str(row.get("primary_target", "")).strip() or "UNKNOWN"
                target_to_indices.setdefault(target_name, []).append(idx)

            for target_name, indices in sorted(target_to_indices.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                idx_np = np.asarray(indices, dtype=int)
                t_true = true_classes[idx_np]
                t_raw = raw_classes[idx_np]
                t_opt = opt_classes[idx_np]
                t_true_3 = true_classes_3[idx_np]
                t_head_3 = head_classes_3[idx_np]
                t_opt_3 = opt_classes_3[idx_np]
                t_preds = preds_np[idx_np]
                t_targets = targets_np[idx_np]
                n_target = int(len(idx_np))
                if n_target == 0:
                    continue
                t_raw_acc = float((t_raw == t_true).mean())
                t_cal_acc = float((t_opt == t_true).mean())
                t_head_3_acc = float((t_head_3 == t_true_3).mean())
                t_cal_3_acc = float((t_opt_3 == t_true_3).mean())
                try:
                    t_cal_bacc = float(balanced_accuracy_score(t_true, t_opt))
                except Exception:
                    t_cal_bacc = float("nan")
                try:
                    t_cal_3_bacc = float(balanced_accuracy_score(t_true_3, t_opt_3))
                except Exception:
                    t_cal_3_bacc = float("nan")
                try:
                    t_pearson = float(pearsonr(t_targets, t_preds)[0]) if n_target >= 2 else float("nan")
                except Exception:
                    t_pearson = float("nan")
                try:
                    t_spearman = float(spearmanr(t_targets, t_preds)[0]) if n_target >= 2 and HAS_SCIPY_SPEARMAN else float("nan")
                except Exception:
                    t_spearman = float("nan")

                per_target_rows.append({
                    "primary_target": target_name,
                    "n": n_target,
                    "raw_6class_acc": t_raw_acc,
                    "cal_6class_acc": t_cal_acc,
                    "cal_6class_bacc": t_cal_bacc,
                    "head_3class_acc": t_head_3_acc,
                    "cal_3class_acc": t_cal_3_acc,
                    "cal_3class_bacc": t_cal_3_bacc,
                    "pearson_true_vs_pred_latent": t_pearson,
                    "spearman_true_vs_pred_latent": t_spearman,
                    "true_3class_dist": {int(k): int(v) for k, v in zip(*np.unique(t_true_3, return_counts=True))},
                    "pred_head_3class_dist": {int(k): int(v) for k, v in zip(*np.unique(t_head_3, return_counts=True))},
                    "pred_cal_3class_dist": {int(k): int(v) for k, v in zip(*np.unique(t_opt_3, return_counts=True))},
                })
                print(
                    f"[TEST-TARGET][{run_name}][{target_name}] "
                    f"n={n_target}, 6CAL={t_cal_acc:.2%}, 6BAcc={t_cal_bacc:.2%}, "
                    f"3HEAD={t_head_3_acc:.2%}, 3CAL={t_cal_3_acc:.2%}, 3BAcc={t_cal_3_bacc:.2%}, "
                    f"Pearson={t_pearson:.4f}"
                )

            report_path = os.path.join(self.output_dir, f"{run_name}_diagnostics.txt")
            with open(report_path, "w") as f:
                f.write(f"run_name: {run_name}\n")
                f.write(f"samples: {len(self._test_records)}\n")
                f.write(f"test_r: {test_r:.6f}\n")
                f.write("latent_min: {:.6f}\n".format(latent_stats["min"]))
                f.write("latent_max: {:.6f}\n".format(latent_stats["max"]))
                f.write("latent_mean: {:.6f}\n".format(latent_stats["mean"]))
                f.write("latent_std: {:.6f}\n".format(latent_stats["std"]))
                f.write(f"true_class_dist: {dict(zip(*np.unique(true_classes, return_counts=True)))}\n")
                f.write(f"raw_pred_class_dist: {dict(zip(*np.unique(raw_classes, return_counts=True)))}\n")
                f.write(f"opt_pred_class_dist: {dict(zip(*np.unique(opt_classes, return_counts=True)))}\n")
                f.write(f"raw_acc: {raw_acc:.6f}\n")
                f.write(f"raw_balanced_acc: {raw_bacc:.6f}\n")
                f.write(f"raw_kappa: {raw_kappa:.6f}\n")
                f.write(f"raw_macro_f1: {raw_f1:.6f}\n")
                f.write(f"cal_acc: {opt_acc:.6f}\n")
                f.write(f"cal_balanced_acc: {opt_bacc:.6f}\n")
                f.write(f"cal_kappa: {opt_kappa:.6f}\n")
                f.write(f"cal_macro_f1: {opt_f1:.6f}\n")
                f.write("cal_per_class_accuracy:\n")
                for c in range(self.num_classes):
                    mask = true_classes == c
                    if int(mask.sum()) > 0:
                        cls_acc = float((opt_classes[mask] == c).mean())
                        f.write(f"  class {c}: {cls_acc:.6f} ({int(mask.sum())})\n")
                f.write(f"merged3_raw_acc: {raw_acc_3:.6f}\n")
                f.write(f"merged3_raw_balanced_acc: {raw_bacc_3:.6f}\n")
                f.write(f"merged3_raw_kappa: {raw_kappa_3:.6f}\n")
                f.write(f"merged3_raw_macro_f1: {raw_f1_3:.6f}\n")
                f.write(f"merged3_head_acc: {head_acc_3:.6f}\n")
                f.write(f"merged3_head_balanced_acc: {head_bacc_3:.6f}\n")
                f.write(f"merged3_head_kappa: {head_kappa_3:.6f}\n")
                f.write(f"merged3_head_macro_f1: {head_f1_3:.6f}\n")
                f.write(f"merged3_cal_acc: {opt_acc_3:.6f}\n")
                f.write(f"merged3_cal_balanced_acc: {opt_bacc_3:.6f}\n")
                f.write(f"merged3_cal_kappa: {opt_kappa_3:.6f}\n")
                f.write(f"merged3_cal_macro_f1: {opt_f1_3:.6f}\n")
                if opt_th is not None:
                    f.write(f"optimized_thresholds: {np.asarray(opt_th)}\n")
                if target_specific_merged:
                    f.write(f"target_specific_merged3_thresholds: { {k: np.asarray(v).tolist() for k, v in target_specific_merged.items()} }\n")

            per_target_json = os.path.join(self.output_dir, f"{run_name}_per_target_metrics.json")
            with open(per_target_json, "w") as f:
                json.dump(per_target_rows, f, ensure_ascii=False, indent=2)
            per_target_csv = os.path.join(self.output_dir, f"{run_name}_per_target_metrics.csv")
            with open(per_target_csv, "w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "primary_target", "n", "raw_6class_acc", "cal_6class_acc", "cal_6class_bacc",
                        "head_3class_acc", "cal_3class_acc", "cal_3class_bacc",
                        "pearson_true_vs_pred_latent", "spearman_true_vs_pred_latent",
                        "true_3class_dist", "pred_head_3class_dist", "pred_cal_3class_dist",
                    ],
                )
                writer.writeheader()
                for row in per_target_rows:
                    writer.writerow(row)
        except Exception as e:
            print(f"[WARN] save test prediction export failed: {e}")

    # =================================================================
    # Test
    # =================================================================
    def test_step(self, batch, batch_idx):
        if batch is None or not isinstance(batch, dict) or batch.get("_is_dummy", False):
            return None
        target = batch.get("target_affinity", None)
        if target is None:
            return None
        out = self.forward_with_precomputed(batch)
        pred = out.get("affinity_pred_value", None)
        if pred is None:
            return None
        pred_class = out.get("pred_class", None)
        merged3_pred_class = out.get("merged3_pred_class_two_step", out.get("merged3_pred_class", None))
        target_low_nonlow_pred_class = out.get("target_low_nonlow_pred_class", None)
        target_high_nonhigh_pred_class = out.get("target_high_nonhigh_pred_class", None)
        pred = pred.to(self.device).float().squeeze()
        target = target.to(self.device).float().squeeze()
        loss = F.mse_loss(pred, target)
        self._test_losses.append(loss.detach().cpu().item())

        pred_cpu = pred.detach().cpu()
        target_cpu = target.detach().cpu()
        if pred_cpu.dim() == 0:
            pred_vals = [float(pred_cpu.item())]
            target_vals = [float(target_cpu.item())]
        else:
            pred_vals = pred_cpu.numpy().tolist()
            target_vals = target_cpu.numpy().tolist()
        self._test_preds.extend(pred_vals)
        self._test_targets.extend(target_vals)

        if pred_class is not None:
            pc_cpu = pred_class.detach().cpu()
            raw_pred_cls = [int(pc_cpu.item())] if pc_cpu.dim() == 0 else [int(x) for x in pc_cpu.numpy().tolist()]
        else:
            raw_pred_cls = [0 for _ in pred_vals]
        if merged3_pred_class is not None:
            m3_cpu = merged3_pred_class.detach().cpu()
            head_pred_cls_3 = [int(m3_cpu.item())] if m3_cpu.dim() == 0 else [int(x) for x in m3_cpu.numpy().tolist()]
        else:
            head_pred_cls_3 = (
                raw_pred_cls if self.num_classes == 3
                else [min(2, int(c) // 2) for c in raw_pred_cls]
            )
        if target_low_nonlow_pred_class is not None:
            ln_cpu = target_low_nonlow_pred_class.detach().cpu()
            low_nonlow_pred = [int(ln_cpu.item())] if ln_cpu.dim() == 0 else [int(x) for x in ln_cpu.numpy().tolist()]
        else:
            low_nonlow_pred = [None for _ in pred_vals]
        high_nonhigh_probs = out.get("target_high_nonhigh_probs", None)
        target_mid_low_pred_class = out.get("target_mid_low_pred_class", None)
        if target_high_nonhigh_pred_class is not None:
            hn_cpu = target_high_nonhigh_pred_class.detach().cpu()
            high_nonhigh_pred = [int(hn_cpu.item())] if hn_cpu.dim() == 0 else [int(x) for x in hn_cpu.numpy().tolist()]
        else:
            high_nonhigh_pred = [None for _ in pred_vals]
        if high_nonhigh_probs is not None:
            hp_cpu = high_nonhigh_probs.detach().cpu()
            if hp_cpu.dim() == 1:
                high_nonhigh_prob = [float(hp_cpu[1].item())]
            else:
                high_nonhigh_prob = [float(x) for x in hp_cpu[:, 1].numpy().tolist()]
        else:
            high_nonhigh_prob = [None for _ in pred_vals]
        if target_mid_low_pred_class is not None:
            ml_cpu = target_mid_low_pred_class.detach().cpu()
            mid_low_pred = [int(ml_cpu.item())] if ml_cpu.dim() == 0 else [int(x) for x in ml_cpu.numpy().tolist()]
        else:
            mid_low_pred = [None for _ in pred_vals]

        true_input = target_cpu if target_cpu.dim() > 0 else target_cpu.unsqueeze(0)
        true_cls = [int(x) for x in log_ic50_to_class(true_input, self.num_classes).numpy().tolist()]
        record_ids = batch.get("_record_id", [f"test_{batch_idx}_{i}" for i in range(len(pred_vals))])
        primary_targets = batch.get("primary_target", ["" for _ in range(len(pred_vals))])
        if isinstance(record_ids, str):
            record_ids = [record_ids]
        if isinstance(primary_targets, str):
            primary_targets = [primary_targets]
        iptm = batch.get("iptm", None)
        if iptm is not None:
            iptm_cpu = iptm.detach().cpu() if isinstance(iptm, torch.Tensor) else iptm
            iptm_vals = [float(iptm_cpu.item())] if getattr(iptm_cpu, "dim", lambda: 0)() == 0 else [float(x) for x in iptm_cpu.numpy().tolist()]
        else:
            iptm_vals = [0.0 for _ in pred_vals]

        opt_th = self._load_saved_thresholds()
        if opt_th is not None:
            opt_pred_cls = self._latent_to_class_np(np.asarray(pred_vals, dtype=float), np.asarray(opt_th, dtype=float)).tolist()
        else:
            opt_pred_cls = raw_pred_cls

        for i, p_v in enumerate(pred_vals):
            rid = record_ids[i] if i < len(record_ids) else f"test_{batch_idx}_{i}"
            self._test_records.append({
                "record_id": rid,
                "split": self._test_run_name,
                "true_log_ic50": float(target_vals[i]),
                "true_class": int(true_cls[i]) if i < len(true_cls) else 0,
                "pred_latent": float(p_v),
                "pred_class_raw": int(raw_pred_cls[i]) if i < len(raw_pred_cls) else 0,
                "pred_class_opt_threshold": int(opt_pred_cls[i]) if i < len(opt_pred_cls) else int(raw_pred_cls[i]),
                "pred_class_merged3_head": int(head_pred_cls_3[i]) if i < len(head_pred_cls_3) else (
                    int(raw_pred_cls[i]) if self.num_classes == 3 else min(2, int(raw_pred_cls[i]) // 2)
                ),
                "pred_class_low_nonlow_branch": low_nonlow_pred[i] if i < len(low_nonlow_pred) else None,
                "pred_class_high_nonhigh_branch": high_nonhigh_pred[i] if i < len(high_nonhigh_pred) else None,
                "pred_prob_high_nonhigh_branch": high_nonhigh_prob[i] if i < len(high_nonhigh_prob) else None,
                "primary_target": str(primary_targets[i]).strip() if i < len(primary_targets) else "",
                "iptm": float(iptm_vals[i]) if i < len(iptm_vals) else 0.0,
            })
        self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_test_epoch_end(self):
        if len(self._test_losses) == 0:
            return
        mean_loss = float(sum(self._test_losses) / len(self._test_losses))
        try:
            preds_np = np.array(self._test_preds, dtype=float)
            targets_np = np.array(self._test_targets, dtype=float)
            test_r = pearsonr(preds_np, targets_np)[0] if len(preds_np) > 1 else float("nan")
        except Exception:
            test_r = float("nan")
        self.log("test_mean_loss", mean_loss, prog_bar=True)
        self.log("test_r", test_r, prog_bar=True)
        run_name = getattr(self, "_test_run_name", "test") or "test"
        print(f"\n[INFO] [{run_name}] Test Loss: {mean_loss:.4f}, Test R: {test_r:.4f}")

        try:
            with open(os.path.join(self.output_dir, f"{run_name}_results.txt"), "w") as f:
                f.write(f"Test Loss: {mean_loss:.6f}\nTest R: {test_r:.6f}\nSamples: {len(self._test_preds)}\n")
        except Exception:
            pass

        self._write_test_prediction_exports(run_name, preds_np, targets_np, test_r)

    # =================================================================
    # ★ 训练后阈值优化：固定 latent，搜索最优分类边界
    # =================================================================
    def _latent_to_class_np(self, latents: np.ndarray, thresholds_desc: np.ndarray) -> np.ndarray:
        cls = np.zeros(len(latents), dtype=int)
        for i, th in enumerate(thresholds_desc):
            cls[latents <= th] = i + 1
        return cls

    def _score_thresholds_np(self, latents: np.ndarray, true_classes: np.ndarray,
                             thresholds_desc: np.ndarray):
        pred = self._latent_to_class_np(latents, thresholds_desc)
        acc = float((pred == true_classes).mean())
        bacc = float(balanced_accuracy_score(true_classes, pred))
        kappa = float(cohen_kappa_score(true_classes, pred, weights='quadratic'))
        f1 = float(f1_score(true_classes, pred, average='macro', zero_division=0))

        K = self.num_classes
        unique, counts = np.unique(true_classes, return_counts=True)
        count_map = dict(zip(unique, counts))
        max_count = max(counts)
        class_boost = np.ones(K)
        for c in range(K):
            cnt = count_map.get(c, 1)
            class_boost[c] = (max_count / cnt) ** 0.5
        class_boost = class_boost / class_boost.mean()

        per_class_recall = np.zeros(K)
        for c in range(K):
            m = true_classes == c
            if m.sum() > 0:
                per_class_recall[c] = float((pred[m] == c).mean())
        weighted_rec = float((per_class_recall * class_boost).sum() / class_boost.sum())
        min_recall = float(per_class_recall.min())

        middle_classes = list(range(1, K - 1))
        middle_recall = float(per_class_recall[middle_classes].mean()) if middle_classes else min_recall

        floor_penalty = 0.0
        for c in range(K):
            floor = 0.30 if c in middle_classes else 0.25
            if per_class_recall[c] < floor:
                floor_penalty += (floor - per_class_recall[c]) ** 2

        pred_counts = np.bincount(pred, minlength=K).astype(float)
        true_counts = np.bincount(true_classes, minlength=K).astype(float)
        total = max(float(len(true_classes)), 1.0)
        pred_share = pred_counts / total
        true_share = true_counts / total

        count_penalty = 0.0
        for c in middle_classes:
            if true_counts[c] <= 0:
                continue
            min_share = max(0.04, min(true_share[c] * 0.55, true_share[c] - 1e-6))
            if pred_share[c] < min_share:
                count_penalty += ((min_share - pred_share[c]) / max(min_share, 1e-6)) ** 2

        edge_penalty = 0.0
        for c in (0, K - 1):
            if true_counts[c] <= 0:
                continue
            max_share = max(true_share[c] + 0.10, true_share[c] * 1.35)
            if pred_share[c] > max_share:
                edge_penalty += ((pred_share[c] - max_share) / max(max_share, 1e-6)) ** 2

        thresholds_desc = np.sort(np.asarray(thresholds_desc, dtype=float))[::-1]
        latent_span = max(float(latents.max() - latents.min()), 1e-6)
        gap_floor = max(0.08 * latent_span, 0.10)
        gap_penalty = 0.0
        for gap in thresholds_desc[:-1] - thresholds_desc[1:]:
            if gap < gap_floor:
                gap_penalty += ((gap_floor - gap) / latent_span) ** 2

        score = (
            0.50 * bacc
            + 0.20 * weighted_rec
            + 0.20 * middle_recall
            + 0.15 * min_recall
            - 1.80 * floor_penalty
            - 1.20 * count_penalty
            - 0.90 * edge_penalty
            - 0.60 * gap_penalty
        )
        return score, {
            "acc": acc,
            "bacc": bacc,
            "kappa": kappa,
            "f1": f1,
            "pred": pred,
            "middle_recall": middle_recall,
            "count_penalty": count_penalty,
            "edge_penalty": edge_penalty,
            "gap_penalty": gap_penalty,
        }

    def _stabilize_thresholds_np(
        self,
        thresholds_desc: np.ndarray,
        latents: Optional[np.ndarray] = None,
        gap_floor: Optional[float] = None,
    ) -> np.ndarray:
        thresholds_desc = np.sort(np.asarray(thresholds_desc, dtype=float))[::-1]
        if thresholds_desc.size <= 1:
            return thresholds_desc

        if latents is not None:
            latent_span = max(float(np.max(latents) - np.min(latents)), 1e-6)
            default_gap = max(0.05 * latent_span, 0.08)
        else:
            default_gap = 0.08
        gap_floor = max(float(default_gap if gap_floor is None else gap_floor), 1e-4)

        stabilized = thresholds_desc.copy()
        for i in range(1, len(stabilized)):
            max_allowed = stabilized[i - 1] - gap_floor
            if stabilized[i] > max_allowed:
                stabilized[i] = max_allowed
        return stabilized

    def _fast_optimize_thresholds_for_validation(self, latents: np.ndarray, true_classes: np.ndarray):
        if len(latents) < 10 or len(np.unique(true_classes)) < 2:
            return None, None

        unique_lat = np.unique(np.sort(latents))
        if unique_lat.size < 2:
            return None, None

        lat_min, lat_max = float(unique_lat[0]), float(unique_lat[-1])
        pad = max((lat_max - lat_min) * 0.05, 1e-3)
        mids = (unique_lat[:-1] + unique_lat[1:]) * 0.5
        candidates = np.concatenate(([lat_max + pad], mids, [lat_min - pad]))

        if self.ordinal_head is not None:
            thresholds = self.ordinal_head.get_ordered_thresholds().detach().cpu().numpy()
        else:
            thresholds = np.quantile(
                latents,
                np.linspace(0.85, 0.15, self.num_classes - 1),
            )
        thresholds = self._stabilize_thresholds_np(np.asarray(thresholds, dtype=float), latents=latents)
        candidate_shift_limit = max(0.08 * (lat_max - lat_min), 0.10)
        if len(latents) < 40:
            candidate_shift_limit *= 0.75

        best_score, best_metrics = self._score_thresholds_np(latents, true_classes, thresholds)
        best_thresholds = thresholds.copy()

        for _ in range(3):
            improved = False
            for i in range(self.num_classes - 1):
                upper = best_thresholds[i - 1] - 1e-6 if i > 0 else float("inf")
                lower = best_thresholds[i + 1] + 1e-6 if i < self.num_classes - 2 else float("-inf")
                valid_candidates = candidates[(candidates < upper) & (candidates > lower)]
                valid_candidates = valid_candidates[
                    np.abs(valid_candidates - thresholds[i]) <= candidate_shift_limit
                ]
                if valid_candidates.size == 0:
                    continue
                local_best_score = best_score
                local_best_threshold = best_thresholds[i]
                local_best_metrics = best_metrics
                for cand in valid_candidates:
                    trial = best_thresholds.copy()
                    trial[i] = cand
                    trial = self._stabilize_thresholds_np(trial, latents=latents)
                    score, metrics = self._score_thresholds_np(latents, true_classes, trial)
                    if score > local_best_score + 1e-12:
                        local_best_score = score
                        local_best_threshold = cand
                        local_best_metrics = metrics
                if local_best_score > best_score + 1e-12:
                    best_thresholds[i] = local_best_threshold
                    best_thresholds = self._stabilize_thresholds_np(best_thresholds, latents=latents)
                    best_score = local_best_score
                    best_metrics = local_best_metrics
                    improved = True
            if not improved:
                break

        return best_thresholds, best_metrics

    def _optimize_thresholds(self, latents: np.ndarray, true_classes: np.ndarray) -> Optional[np.ndarray]:
        """
        训练后阈值优化：
        - 以 learned thresholds 为参考做受限搜索
        - 对小样本 adapt / external 校准进一步收紧搜索半径，降低过拟合
        """
        if len(latents) < 10 or not HAS_SKLEARN:
            return None

        from scipy.optimize import differential_evolution

        K = self.num_classes
        latent_min, latent_max = float(latents.min()), float(latents.max())
        latent_span = max(latent_max - latent_min, 1e-6)
        pad = latent_span * 0.05
        n_samples = int(len(latents))

        def latent_to_class(lat, thresholds_desc):
            cls = np.zeros(len(lat), dtype=int)
            for i, th in enumerate(thresholds_desc):
                cls[lat <= th] = i + 1
            return cls

        learned_th = None
        if self.ordinal_head is not None:
            try:
                learned_th = self.ordinal_head.get_ordered_thresholds().detach().cpu().numpy()
            except Exception:
                learned_th = None
        if learned_th is None:
            learned_th = np.quantile(
                latents,
                np.linspace(0.85, 0.15, K - 1),
            )
        learned_th = self._stabilize_thresholds_np(np.asarray(learned_th, dtype=float), latents=latents)

        center = float(np.mean(learned_th))
        sample_scale = 0.75 if n_samples < 40 else 1.0
        shift_limit = max(0.14 * latent_span, 0.12) * sample_scale
        local_limit = max(0.10 * latent_span, 0.10) * sample_scale
        gap_floor = max(0.06 * latent_span, 0.08)
        scale_bounds = (0.92, 1.10) if n_samples < 40 else (0.88, 1.18)

        def params_to_thresholds(params_vec):
            shift = float(params_vec[0])
            scale = float(params_vec[1])
            local_offsets = np.asarray(params_vec[2:], dtype=float)
            th = center + shift + scale * (learned_th - center) + local_offsets
            th = np.clip(th, latent_min - pad, latent_max + pad)
            return self._stabilize_thresholds_np(th, latents=latents, gap_floor=gap_floor)

        def weighted_score(params_vec):
            """目标：balanced accuracy 为主，同时惩罚相对 learned thresholds 的过大漂移。"""
            th_sorted = params_to_thresholds(params_vec)
            score, _ = self._score_thresholds_np(latents, true_classes, th_sorted)
            drift = float(np.mean(np.abs(th_sorted - learned_th)) / max(latent_span, 1e-6))
            return -(score - 0.18 * drift)

        bounds = [(-shift_limit, shift_limit), scale_bounds] + [(-local_limit, local_limit)] * (K - 1)
        print(f"[THRESHOLD-OPT] 受限搜索中 (differential_evolution, 围绕 learned thresholds 做稳定校准)...")
        print(
            f"[THRESHOLD-OPT] 约束: 中间类最小召回, 中间类最小预测占比, 极端类过预测惩罚, 阈值最小间距, "
            f"阈值漂移惩罚"
        )
        print(
            f"[THRESHOLD-OPT] search window: shift<=±{shift_limit:.3f}, "
            f"local<=±{local_limit:.3f}, scale∈[{scale_bounds[0]:.2f}, {scale_bounds[1]:.2f}]"
        )

        result = differential_evolution(
            weighted_score, bounds,
            seed=42, maxiter=500, tol=1e-7,
            popsize=24, mutation=(0.5, 1.0), recombination=0.85,
        )
        opt_thresholds = params_to_thresholds(result.x)

        opt_pred = latent_to_class(latents, opt_thresholds)
        opt_acc = (opt_pred == true_classes).mean()
        opt_bacc = balanced_accuracy_score(true_classes, opt_pred)
        opt_kappa = cohen_kappa_score(true_classes, opt_pred, weights='quadratic')
        opt_f1 = f1_score(true_classes, opt_pred, average='macro', zero_division=0)

        print(f"\n[THRESHOLD-OPT] ===== 训练后阈值优化结果 =====")
        print(f"[THRESHOLD-OPT] 优化阈值 (递减): {opt_thresholds}")
        print(f"[THRESHOLD-OPT] Acc={opt_acc:.2%}, Balanced Acc={opt_bacc:.2%}, "
              f"Kappa={opt_kappa:.4f}, Macro F1={opt_f1:.4f}")
        print(f"[THRESHOLD-OPT] 各类别准确率:")
        for c in range(K):
            m = true_classes == c
            if m.sum() > 0:
                print(f"  类别 {c}: {(opt_pred[m] == c).mean():.2%} ({m.sum()} 样本)")

        learned_pred = latent_to_class(latents, learned_th)
        learned_bacc = balanced_accuracy_score(true_classes, learned_pred)
        mean_shift = float(np.mean(np.abs(opt_thresholds - learned_th)))
        max_shift = float(np.max(np.abs(opt_thresholds - learned_th)))
        print(f"[THRESHOLD-OPT] 对比 - 学习阈值: {learned_th}, Balanced Acc={learned_bacc:.2%}")
        print(f"[THRESHOLD-OPT] 对比 - 优化阈值提升: {opt_bacc - learned_bacc:+.2%}")
        print(f"[THRESHOLD-OPT] 对比 - 平均阈值漂移: {mean_shift:.4f}, 最大漂移: {max_shift:.4f}")

        merged_thresholds, merged_results = self._optimize_merged_3class(
            latents, true_classes, base_thresholds_6class=learned_th
        )
        self._merged_3class_thresholds = merged_thresholds
        self._merged_3class_results = merged_results

        return opt_thresholds

    def _optimize_merged_3class(
        self,
        latents: np.ndarray,
        true_classes: np.ndarray,
        middle_recall_boost: float = 0.0,
        base_thresholds_6class: Optional[np.ndarray] = None,
    ):
        """合并6类为3类 (0+1→低活性, 2+3→中活性, 4+5→高活性)，优化2个阈值。"""
        from scipy.optimize import differential_evolution

        MERGE_MAP = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2}
        MERGE_NAMES = {0: "低活性(0+1)", 1: "中活性(2+3)", 2: "高活性(4+5)"}
        K3 = 3

        merged_classes = np.array([MERGE_MAP[c] for c in true_classes])

        lat_min, lat_max = float(latents.min()), float(latents.max())
        latent_span = max(lat_max - lat_min, 1e-6)
        pad = latent_span * 0.05
        n_samples = int(len(latents))

        def latent_to_3class(lat, th_desc):
            cls = np.zeros(len(lat), dtype=int)
            for i, th in enumerate(th_desc):
                cls[lat <= th] = i + 1
            return cls

        unique, counts = np.unique(merged_classes, return_counts=True)
        count_map = dict(zip(unique, counts))
        max_count = max(counts)
        class_boost = np.ones(K3)
        for c in range(K3):
            cnt = count_map.get(c, 1)
            class_boost[c] = (max_count / cnt) ** 0.5
        class_boost = class_boost / class_boost.mean()

        if base_thresholds_6class is not None and len(base_thresholds_6class) >= 4:
            base_thresholds_6class = np.sort(np.asarray(base_thresholds_6class, dtype=float))[::-1]
            ref_thresholds = np.asarray([base_thresholds_6class[1], base_thresholds_6class[3]], dtype=float)
        else:
            ref_thresholds = np.quantile(latents, [0.65, 0.35])
        ref_thresholds = self._stabilize_thresholds_np(ref_thresholds, latents=latents)
        center = float(np.mean(ref_thresholds))
        sample_scale = 0.75 if n_samples < 40 else 1.0
        shift_limit = max(0.16 * latent_span, 0.12) * sample_scale
        local_limit = max(0.10 * latent_span, 0.10) * sample_scale
        scale_bounds = (0.92, 1.10) if n_samples < 40 else (0.88, 1.20)
        gap_floor = max(0.08 * latent_span, 0.10)

        def params_to_thresholds(params_vec):
            shift = float(params_vec[0])
            scale = float(params_vec[1])
            local_offsets = np.asarray(params_vec[2:], dtype=float)
            th = center + shift + scale * (ref_thresholds - center) + local_offsets
            th = np.clip(th, lat_min - pad, lat_max + pad)
            return self._stabilize_thresholds_np(th, latents=latents, gap_floor=gap_floor)

        def score_3class(params_vec):
            th_sorted = params_to_thresholds(params_vec)
            pred = latent_to_3class(latents, th_sorted)
            per_class_recall = np.zeros(K3)
            for c in range(K3):
                m = merged_classes == c
                if m.sum() > 0:
                    per_class_recall[c] = (pred[m] == c).mean()
            weighted_bacc = (per_class_recall * class_boost).sum() / class_boost.sum()
            min_recall = per_class_recall.min()
            middle_recall = float(per_class_recall[1]) if len(per_class_recall) > 1 else 0.0
            floor_penalty = sum(
                (0.4 - per_class_recall[c]) ** 2
                for c in range(K3) if per_class_recall[c] < 0.4
            )
            drift = float(np.mean(np.abs(th_sorted - ref_thresholds)) / max(latent_span, 1e-6))
            return -(
                weighted_bacc + 0.3 * min_recall + float(middle_recall_boost) * middle_recall
                - 2.0 * floor_penalty - 0.12 * drift
            )

        bounds = [(-shift_limit, shift_limit), scale_bounds] + [(-local_limit, local_limit)] * (K3 - 1)
        print(f"\n[MERGED-3CLASS] ===== 合并3类阈值优化 =====")
        print(f"[MERGED-3CLASS] 合并规则: 0+1→低活性, 2+3→中活性, 4+5→高活性")
        print(f"[MERGED-3CLASS] 合并后类别分布: {dict(zip(unique, counts))}")
        print(f"[MERGED-3CLASS] 类别权重boost: {[f'{b:.3f}' for b in class_boost]}")
        print(
            f"[MERGED-3CLASS] search window: shift<=±{shift_limit:.3f}, "
            f"local<=±{local_limit:.3f}, scale∈[{scale_bounds[0]:.2f}, {scale_bounds[1]:.2f}]"
        )

        result = differential_evolution(
            score_3class, bounds,
            seed=42, maxiter=400, tol=1e-7,
            popsize=20, mutation=(0.5, 1.0), recombination=0.85,
        )
        m_thresholds = params_to_thresholds(result.x)

        m_pred = latent_to_3class(latents, m_thresholds)
        m_acc = (m_pred == merged_classes).mean()
        m_bacc = balanced_accuracy_score(merged_classes, m_pred)
        m_kappa = cohen_kappa_score(merged_classes, m_pred, weights='quadratic')
        m_f1 = f1_score(merged_classes, m_pred, average='macro', zero_division=0)

        print(f"\n[MERGED-3CLASS] 优化阈值 (递减): {m_thresholds}")
        print(f"[MERGED-3CLASS] Acc={m_acc:.2%}, Balanced Acc={m_bacc:.2%}, "
              f"Kappa={m_kappa:.4f}, Macro F1={m_f1:.4f}")
        print(f"[MERGED-3CLASS] 各类别准确率:")
        for c in range(K3):
            m = merged_classes == c
            if m.sum() > 0:
                print(f"  {MERGE_NAMES[c]}: {(m_pred[m] == c).mean():.2%} ({m.sum()} 样本)")

        results = {
            "thresholds": m_thresholds, "acc": m_acc, "bacc": m_bacc,
            "kappa": m_kappa, "f1": m_f1,
            "per_class": {MERGE_NAMES[c]: {"recall": float((m_pred[merged_classes == c] == c).mean()),
                                            "count": int((merged_classes == c).sum())}
                          for c in range(K3) if (merged_classes == c).sum() > 0},
        }
        return m_thresholds, results

    def _save_threshold_optimization_report(self, opt_thresholds: np.ndarray,
                                            latents: np.ndarray, true_classes: np.ndarray):
        """保存阈值优化报告到文件"""
        try:
            report_path = os.path.join(self.output_dir, "threshold_optimization.txt")
            K = self.num_classes

            def latent_to_class(lat, thresholds_desc):
                cls = np.zeros(len(lat), dtype=int)
                for i, th in enumerate(thresholds_desc):
                    cls[lat <= th] = i + 1
                return cls

            opt_pred = latent_to_class(latents, opt_thresholds)

            with open(report_path, "w") as f:
                f.write("===== 训练后阈值优化报告 =====\n\n")

                if self.ordinal_head is not None:
                    learned = self.ordinal_head.get_ordered_thresholds().detach().cpu().numpy()
                    f.write(f"学习到的阈值: {learned}\n")
                f.write(f"优化后的阈值: {opt_thresholds}\n\n")

                f.write("各类别 latent 区间:\n")
                for c in range(K):
                    if c == 0:
                        f.write(f"  类别 {c}: latent > {opt_thresholds[0]:.4f}\n")
                    elif c == K - 1:
                        f.write(f"  类别 {c}: latent <= {opt_thresholds[-1]:.4f}\n")
                    else:
                        f.write(f"  类别 {c}: {opt_thresholds[c]:.4f} < latent <= {opt_thresholds[c-1]:.4f}\n")

                f.write(f"\n各类别准确率:\n")
                for c in range(K):
                    m = true_classes == c
                    if m.sum() > 0:
                        acc = (opt_pred[m] == c).mean()
                        f.write(f"  类别 {c}: {acc:.2%} ({m.sum()} 样本)\n")

                acc_all = (opt_pred == true_classes).mean()
                bacc = balanced_accuracy_score(true_classes, opt_pred)
                f.write(f"\n总体 Acc={acc_all:.2%}, Balanced Acc={bacc:.2%}\n")

                # ★ 追加合并3类结果
                if hasattr(self, '_merged_3class_results') and self._merged_3class_results is not None:
                    mr = self._merged_3class_results
                    f.write(f"\n\n{'='*40}\n")
                    f.write(f"合并3类结果 (0+1→低活性, 2+3→中活性, 4+5→高活性)\n")
                    f.write(f"{'='*40}\n")
                    f.write(f"阈值: {mr['thresholds']}\n")
                    f.write(f"Acc={mr['acc']:.2%}, Balanced Acc={mr['bacc']:.2%}, "
                            f"Kappa={mr['kappa']:.4f}, F1={mr['f1']:.4f}\n\n")
                    for name, info in mr['per_class'].items():
                        f.write(f"  {name}: {info['recall']:.2%} ({info['count']} 样本)\n")
                    np.save(os.path.join(self.output_dir, "merged_3class_thresholds.npy"),
                            mr['thresholds'])

            np.save(os.path.join(self.output_dir, "optimized_thresholds.npy"), np.asarray(opt_thresholds, dtype=float))
            print(f"[THRESHOLD-OPT] 报告已保存: {report_path}")
            print(f"[THRESHOLD-OPT] 校准阈值已保存: {os.path.join(self.output_dir, 'optimized_thresholds.npy')}")
        except Exception as e:
            print(f"[WARN] 保存阈值优化报告失败: {e}")

    # =================================================================
    # Outlier detection
    # =================================================================
    def _detect_and_report_outliers(self):
        epoch_errors = [e for e in self._sample_errors if e["epoch"] == self.current_epoch]
        if len(epoch_errors) < 10:
            return
        errors = np.array([e["error"] for e in epoch_errors])
        q1, q3 = np.percentile(errors, 25), np.percentile(errors, 75)
        iqr = q3 - q1
        upper = q3 + self._outlier_threshold_multiplier * iqr
        new_outliers = [e for e in epoch_errors if e["error"] > upper]
        for o in new_outliers:
            if not any(x["record_id"] == o["record_id"] and x["epoch"] == o["epoch"] for x in self._detected_outliers):
                self._detected_outliers.append({**o, "threshold": upper, "iqr": iqr, "q1": q1, "q3": q3})
        if self.current_epoch % 5 == 0 and new_outliers:
            print(f"\n[OUTLIER] Epoch {self.current_epoch}: {len(new_outliers)} outliers (threshold>{upper:.4f})")

    def _save_outlier_report(self):
        if len(self._detected_outliers) == 0:
            return
        sorted_out = sorted(self._detected_outliers, key=lambda x: x["error"], reverse=True)
        counts = {}
        for o in self._detected_outliers:
            rid = o["record_id"]
            if rid not in counts:
                counts[rid] = {"count": 0, "total_error": 0.0, "target": o["target"], "epochs": []}
            counts[rid]["count"] += 1
            counts[rid]["total_error"] += o["error"]
            counts[rid]["epochs"].append(o["epoch"])

        try:
            rp = os.path.join(self.output_dir, "outlier_report.txt")
            with open(rp, "w") as f:
                f.write(f"离群点总数: {len(self._detected_outliers)}\n唯一样本: {len(counts)}\n\n")
                persistent = sorted(counts.items(), key=lambda x: x[1]["count"], reverse=True)
                remove = []
                for rid, info in persistent:
                    if info["count"] >= 3:
                        f.write(f"{rid}: count={info['count']}, avg_err={info['total_error']/info['count']:.4f}\n")
                        remove.append(rid)
                f.write(f"\nTop 20:\n")
                for i, o in enumerate(sorted_out[:20]):
                    f.write(f"  {i+1}. {o['record_id']}: err={o['error']:.4f}\n")
            csv_path = os.path.join(self.output_dir, "outliers_to_remove.csv")
            with open(csv_path, "w") as f:
                f.write("record_id,count,avg_error,target\n")
                for rid, info in persistent:
                    if info["count"] >= 3:
                        f.write(f"{rid},{info['count']},{info['total_error']/info['count']:.4f},{info['target']:.4f}\n")
        except Exception as e:
            print(f"[WARN] 保存离群点报告失败: {e}")

    # =================================================================
    # on_train_end
    # =================================================================
    def on_train_end(self):
        try:
            if hasattr(self, "_train_stream_fh") and self._train_stream_fh:
                self._train_stream_fh.close()
        except Exception:
            pass

        # 整体训练 R
        try:
            if len(self._train_preds) > 1:
                train_r, _ = pearsonr(np.array(self._train_preds), np.array(self._train_targets))
                print(f"\n[INFO] ===== 整体训练集统计 =====")
                print(f"[INFO] Train R: {train_r:.4f}")
        except Exception:
            pass

        # 保存列表
        try:
            for fname, data in [
                ("train_loss_list.txt", self._train_loss_per_step),
                ("val_loss_list.txt", self._val_loss_per_epoch),
                ("val_r_list.txt", self._val_r_per_epoch),
            ]:
                with open(os.path.join(self.output_dir, fname), "w") as f:
                    for v in data:
                        f.write(f"{v}\n")
        except Exception:
            pass

        self._save_outlier_report()

        # ★ 训练后阈值优化（利用最佳 epoch 的 latent 数据搜索最优边界）
        if self.use_ordinal_regression and self._best_epoch < 0:
            print("[WARN] 未捕获到真实 validation epoch，跳过训练器内阈值优化/可视化缓存")
        elif (self.use_ordinal_regression
                and len(self._best_val_latents) > 0
                and len(self._best_val_true_classes_for_opt) > 0):
            if self.disable_posthoc_threshold_optimization:
                print("\n[INFO] 已关闭复杂 threshold-only calibration，后续优先比较 3HEAD / RAW 指标")
            else:
                try:
                    latents_np = np.array(self._best_val_latents)
                    true_cls_np = np.array(self._best_val_true_classes_for_opt, dtype=int)
                    print(f"\n[INFO] ===== 开始 threshold-only calibration (基于 Best Epoch {self._best_epoch} 的验证集) =====")
                    print(f"[INFO] Calibration latent 范围: [{latents_np.min():.4f}, {latents_np.max():.4f}], 样本数: {len(latents_np)}")
                    opt_th = self._optimize_thresholds(latents_np, true_cls_np)
                    if opt_th is not None:
                        self._optimized_thresholds = np.asarray(opt_th, dtype=float)
                        self._best_optimized_thresholds = np.asarray(opt_th, dtype=float)
                        self._save_threshold_optimization_report(self._optimized_thresholds, latents_np, true_cls_np)
                        print(f"[INFO] ✓ threshold-only calibration 完成，推理默认使用 optimized_thresholds.npy")
                except Exception as e:
                    print(f"[WARN] threshold-only calibration 失败: {e}")
                    import traceback
                    traceback.print_exc()

        # 可视化
        try:
            val_preds_np = np.array(self._best_val_preds) if self._best_val_preds else np.array([])
            val_targets_np = np.array(self._best_val_targets) if self._best_val_targets else np.array([])
            pred_cls = np.array(self._best_val_pred_classes) if self._best_val_pred_classes else None
            true_cls = np.array(self._best_val_true_classes) if self._best_val_true_classes else None

            # ★ 如果有优化阈值，用优化后的分类结果生成图表
            if (self._optimized_thresholds is not None
                    and len(self._best_val_latents) > 0):
                opt_latents = np.array(self._best_val_latents)
                opt_pred_cls = np.zeros(len(opt_latents), dtype=int)
                for i, th in enumerate(self._optimized_thresholds):
                    opt_pred_cls[opt_latents <= th] = i + 1
                opt_true_cls = np.array(self._best_val_true_classes_for_opt, dtype=int)
                print(f"[VIZ] 使用优化阈值生成图表 (阈值: {self._optimized_thresholds})")
                generate_best_epoch_visualizations(
                    output_dir=self.output_dir,
                    best_epoch=self._best_epoch,
                    best_val_loss=self._best_val_loss,
                    val_preds=val_preds_np,
                    val_targets=val_targets_np,
                    use_ordinal=self.use_ordinal_regression,
                    num_classes=self.num_classes,
                    pred_classes=opt_pred_cls,
                    true_classes=opt_true_cls,
                    title_suffix="Threshold Optimized",
                )
            else:
                generate_best_epoch_visualizations(
                    output_dir=self.output_dir,
                    best_epoch=self._best_epoch,
                    best_val_loss=self._best_val_loss,
                    val_preds=val_preds_np,
                    val_targets=val_targets_np,
                    use_ordinal=self.use_ordinal_regression,
                    num_classes=self.num_classes,
                    pred_classes=pred_cls,
                    true_classes=true_cls,
                )
        except Exception as e:
            print(f"[WARN] 生成可视化失败: {e}")

        try:
            generate_training_curves(
                output_dir=self.output_dir,
                train_loss_per_step=self._train_loss_per_step,
                val_loss_per_epoch=self._val_loss_per_epoch,
                val_r_per_epoch=self._val_r_per_epoch,
                use_ordinal=self.use_ordinal_regression,
                train_r_per_epoch=self._train_r_per_epoch,
                train_acc_per_epoch=self._train_accuracy_per_epoch,
                val_acc_per_epoch=self._val_accuracy_per_epoch,
                train_mae_per_epoch=self._train_mae_per_epoch,
                val_mae_per_epoch=self._val_mae_per_epoch,
                val_kappa_per_epoch=self._val_kappa_per_epoch,
            )
        except Exception as e:
            print(f"[WARN] 训练曲线生成失败: {e}")

    # =================================================================
    # ★ Optimizer: CosineAnnealingWarmRestarts
    # =================================================================
    def _load_2d_pretrained(self, path: str):
        """warmstart TwoDimAux.fp_proj from a pretrained 2D encoder checkpoint (Stage A).

        注意：save_hyperparameters 会把 two_dim_pretrained_ckpt 存进 hparams，评估脚本经
        load_from_checkpoint 重建模型时会再次走到这里；此时完整 state_dict 随后会覆盖 fp_proj，
        故此处若路径缺失只警告不抛异常，避免评估无谓崩溃。
        """
        if not path or not os.path.exists(path):
            print(f"[WARN] ★ 2D 编码器预训练 checkpoint 不存在，跳过 warmstart（完整 state_dict 会覆盖）: {path}")
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt.get("fp_proj_state_dict", ckpt)
        if not sd:
            print(f"[WARN] ★ 2D 预训练 checkpoint 无 fp_proj_state_dict，跳过: {path}")
            return
        # 兼容两种 key: 直接 "0.weight" 或带 "fp_proj." 前缀
        if all(str(k).startswith("fp_proj.") for k in sd):
            sd = {str(k)[len("fp_proj."):]: v for k, v in sd.items()}
        missing, unexpected = self.two_dim_aux.fp_proj.load_state_dict(sd, strict=True)
        print(f"[INFO] ★ 2D 编码器预训练权重已加载: {path} (missing={len(missing)}, unexpected={len(unexpected)})")
        if self.two_dim_freeze_encoder:
            for p in self.two_dim_aux.fp_proj.parameters():
                p.requires_grad = False
            n = sum(p.numel() for p in self.two_dim_aux.fp_proj.parameters())
            print(f"[INFO] ★ 2D 编码器已冻结 fp_proj ({n:,} 参数)")

    def configure_optimizers(self):
        # ★ 隔离训练模式（真正训练 ΔG 分支）：只训 thermo_aux+残差投影（分支高 lr）+ 序数头（基础 lr），
        #   主干/特征聚合/靶点条件化等其余参数全部冻结 → 信号只能通过分支学出来
        if getattr(self, "thermo_isolated_train", False):
            branch_params = []
            if getattr(self, "thermo_aux", None) is not None:
                branch_params.extend([p for p in self.thermo_aux.parameters() if p.requires_grad])
            if getattr(self, "thermo_residual_proj", None) is not None:
                branch_params.extend([p for p in self.thermo_residual_proj.parameters() if p.requires_grad])
            head_params = []
            if self.use_ordinal_regression and self.ordinal_head is not None:
                head_params.extend([p for p in self.ordinal_head.parameters() if p.requires_grad])
                if self.use_aux_3class_head and self.merged3_head is not None:
                    head_params.extend([p for p in self.merged3_head.parameters() if p.requires_grad])
            if not branch_params:
                raise ValueError("thermo_isolated_train 但无 thermo 分支参数（需 --use_thermo_aux）")
            branch_lr = float(getattr(self, "thermo_branch_lr", 1e-3) or 1e-3)
            n_b = sum(p.numel() for p in branch_params)
            n_h = sum(p.numel() for p in head_params)
            print(f"[OPTIMIZER] ★ thermo 隔离训练: 分支 {n_b:,} 参数 lr={branch_lr:.2g} | "
                  f"头 {n_h:,} 参数 lr={self.lr:.2g} | 其余全部冻结")
            optimizer = torch.optim.AdamW(
                [
                    {"params": branch_params, "lr": branch_lr},
                    {"params": head_params, "lr": self.lr},
                ],
                weight_decay=self.weight_decay,
                eps=1e-8,
                betas=(0.9, 0.999),
            )
            from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
            scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=self.cosine_T_max,
                T_mult=2,
                eta_min=self.cosine_eta_min,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        trainable_params = []

        if hasattr(self, 'pair_decomposition') and self.pair_decomposition is not None:
            trainable_params.extend([p for p in self.pair_decomposition.parameters() if p.requires_grad])
        elif hasattr(self, 'attention_pooling') and self.attention_pooling is not None:
            trainable_params.extend([p for p in self.attention_pooling.parameters() if p.requires_grad])

        if self.use_ordinal_regression and self.ordinal_head is not None:
            trainable_params.extend([p for p in self.ordinal_head.parameters() if p.requires_grad])
            if self.use_aux_3class_head and self.merged3_head is not None:
                trainable_params.extend([p for p in self.merged3_head.parameters() if p.requires_grad])
        elif self.affinity_mlp is not None:
            trainable_params.extend([p for p in self.affinity_mlp.parameters() if p.requires_grad])

        if self.single_rep_proj is not None:
            trainable_params.extend([p for p in self.single_rep_proj.parameters() if p.requires_grad])
        if self.fusion_gate is not None:
            trainable_params.extend([p for p in self.fusion_gate.parameters() if p.requires_grad])
        if getattr(self, "target_embedding", None) is not None:
            trainable_params.extend([p for p in self.target_embedding.parameters() if p.requires_grad])
        if getattr(self, "target_condition_proj", None) is not None:
            trainable_params.extend([p for p in self.target_condition_proj.parameters() if p.requires_grad])
        if getattr(self, "target_condition_scale", None) is not None and self.target_condition_scale.requires_grad:
            trainable_params.append(self.target_condition_scale)
        if getattr(self, "target_low_nonlow_head", None) is not None:
            trainable_params.extend([p for p in self.target_low_nonlow_head.parameters() if p.requires_grad])
        if getattr(self, "target_high_nonhigh_head", None) is not None:
            trainable_params.extend([p for p in self.target_high_nonhigh_head.parameters() if p.requires_grad])
        if getattr(self, "target_mid_low_head", None) is not None:
            trainable_params.extend([p for p in self.target_mid_low_head.parameters() if p.requires_grad])
        if getattr(self, "pp_feature_proj", None) is not None:
            trainable_params.extend([p for p in self.pp_feature_proj.parameters() if p.requires_grad])
        if getattr(self, "pp_quality_head", None) is not None:
            trainable_params.extend([p for p in self.pp_quality_head.parameters() if p.requires_grad])
        # ★ 消融项 (1): 2D 辅助分支必须进入优化器（否则 gate 恒为零、arm_z2d 退化为 arm_z）
        if getattr(self, "two_dim_aux", None) is not None:
            trainable_params.extend([p for p in self.two_dim_aux.parameters() if p.requires_grad])
        if getattr(self, "two_dim_residual_proj", None) is not None:
            trainable_params.extend([p for p in self.two_dim_residual_proj.parameters() if p.requires_grad])
        # ★ 热力学 ΔG 辅助分支
        if getattr(self, "thermo_aux", None) is not None:
            trainable_params.extend([p for p in self.thermo_aux.parameters() if p.requires_grad])
        if getattr(self, "thermo_residual_proj", None) is not None:
            trainable_params.extend([p for p in self.thermo_residual_proj.parameters() if p.requires_grad])

        if self._fallback_proj is not None:
            trainable_params.extend([p for p in self._fallback_proj.parameters() if p.requires_grad])
        if self._dim_adapter is not None:
            trainable_params.extend([p for p in self._dim_adapter.parameters() if p.requires_grad])

        total = sum(p.numel() for p in trainable_params)
        print(f"[OPTIMIZER] 总可训练参数: {total:,}")

        # ★ 协同训练：thermo 分支独立高 lr 参数组（thermo_branch_lr>0 且 ≠ 基础 lr 时生效，
        #   否则行为与旧版完全一致）。主干 adapters/头等其余可训练参数仍用基础 lr。
        thermo_branch_lr = float(getattr(self, "thermo_branch_lr", 0.0) or 0.0)
        thermo_group = []
        if getattr(self, "thermo_aux", None) is not None:
            thermo_group.extend([p for p in self.thermo_aux.parameters() if p.requires_grad])
        if getattr(self, "thermo_residual_proj", None) is not None:
            thermo_group.extend([p for p in self.thermo_residual_proj.parameters() if p.requires_grad])
        thermo_ids = {id(p) for p in thermo_group}
        thermo_split = bool(thermo_ids) and thermo_branch_lr > 0 and thermo_branch_lr != float(self.lr)
        if thermo_split:
            base_list = [p for p in trainable_params if id(p) not in thermo_ids]
            print(f"[OPTIMIZER] thermo 协同: 分支参数组 {sum(p.numel() for p in thermo_group):,} lr={thermo_branch_lr:.2g} "
                  f"| 其余可训练 {sum(p.numel() for p in base_list):,} lr={self.lr:.2g}")
        else:
            base_list = trainable_params
            thermo_group = []

        if self.use_interface_pl_pooling and self.pair_decomposition is not None:
            chemical_params = [p for name, p in self.pair_decomposition.named_parameters()
                               if name.startswith("local_pl_") and p.requires_grad]
            chemical_ids = {id(p) for p in chemical_params}
            base_params = [p for p in base_list if id(p) not in chemical_ids]
            chemical_lr = min(float(self.lr) * 50.0, 1e-3)
            print(f"[OPTIMIZER] chemical contact pooling: {sum(p.numel() for p in chemical_params)} parameters, lr={chemical_lr:.2g}; shared lr={self.lr:.2g}")
            optimizer_params = [
                {"params": base_params, "lr": self.lr},
                {"params": chemical_params, "lr": chemical_lr},
            ]
        else:
            optimizer_params = [{"params": base_list, "lr": self.lr}]
        if thermo_split:
            optimizer_params.append({"params": thermo_group, "lr": thermo_branch_lr})
        optimizer = torch.optim.AdamW(
            optimizer_params,
            lr=self.lr,
            weight_decay=self.weight_decay,
            eps=1e-8,
            betas=(0.9, 0.999),
        )

        # ★ CosineAnnealingWarmRestarts（替代 ReduceLROnPlateau）
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=self.cosine_T_max,
            T_mult=2,          # 每次 restart 周期翻倍
            eta_min=self.cosine_eta_min,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

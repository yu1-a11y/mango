"""
Boltz2 Affinity Finetuning Modules
===================================
拆分自 affinity_finetuner0226.py，按功能组织为独立模块。
"""

from .utils import (
    LOG_IC50_TO_CLASS,
    log_ic50_to_class,
    HAS_SKLEARN,
    HAS_SCIPY_SPEARMAN,
)
from .attention_pooling import AttentionPooling, AttentionPooling4D
from .triangle_attention import LightweightTriangleAttention
from .pair_decomposition import PairDecompositionModule
from .heads import LightweightAffinityMLP, OrdinalRegressionHead
from .losses import (
    ordinal_cross_entropy_loss,
    ordinal_focal_loss,
    cumulative_link_bce_loss,
    compute_ranking_loss,
    ordinal_aware_label_smoothing,
    threshold_gap_regularization,
    multi_task_ordinal_loss,
)

__all__ = [
    "LOG_IC50_TO_CLASS",
    "log_ic50_to_class",
    "HAS_SKLEARN",
    "HAS_SCIPY_SPEARMAN",
    "AttentionPooling",
    "AttentionPooling4D",
    "LightweightTriangleAttention",
    "PairDecompositionModule",
    "LightweightAffinityMLP",
    "OrdinalRegressionHead",
    "ordinal_cross_entropy_loss",
    "ordinal_focal_loss",
    "cumulative_link_bce_loss",
    "compute_ranking_loss",
    "ordinal_aware_label_smoothing",
    "threshold_gap_regularization",
    "multi_task_ordinal_loss",
]


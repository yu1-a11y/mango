"""
工具函数与常量定义
=================
包含 log_ic50 <-> class 的映射、类别描述等。
"""

import torch
import numpy as np

# ===== log_ic50 到类别索引的映射 =====
# 类别0: >10μM (最低活性), log_ic50 ≈ 3.5
# 类别5: <1nM (最高活性), log_ic50 ≈ -2.0
LOG_IC50_TO_CLASS = {-2.0: 5, -1.0: 4, 0.0: 3, 1.0: 2, 2.0: 1, 3.5: 0}

# 类别含义描述
CLASS_DESCRIPTIONS = {
    0: ">10μM (最低活性)",
    1: "1-10μM",
    2: "0.1-1μM",
    3: "10-100nM",
    4: "1-10nM",
    5: "<1nM (最高活性)",
}


def log_ic50_to_class(log_ic50: torch.Tensor, num_classes: int = 6) -> torch.Tensor:
    """
    将 log_ic50 值转换为类别索引

    Args:
        log_ic50: [B] log IC50 值 (范围 -2.0 到 3.5)
        num_classes: 类别数量 (默认 6)

    Returns:
        [B] 类别索引 (0 到 num_classes-1)

    映射规则（基于离散的 dc50_level）:
        log_ic50 = 3.5  -> 类别 0 (>10μM, 最低活性)
        log_ic50 = 2.0  -> 类别 1 (1-10μM)
        log_ic50 = 1.0  -> 类别 2 (0.1-1μM)
        log_ic50 = 0.0  -> 类别 3 (10-100nM)
        log_ic50 = -1.0 -> 类别 4 (1-10nM)
        log_ic50 = -2.0 -> 类别 5 (<1nM, 最高活性)

    对于连续值，使用阈值进行映射。
    """
    device = log_ic50.device
    # Direct 3-class mode uses the original Low/Medium/High boundaries:
    # >1 uM, 10 nM-1 uM, and <10 nM.
    if int(num_classes) == 3:
        thresholds = torch.tensor([1.5, -0.5], device=device)
    else:
        thresholds = torch.tensor([2.75, 1.5, 0.5, -0.5, -1.5], device=device)

    classes = torch.zeros_like(log_ic50, dtype=torch.long)
    for i, thresh in enumerate(thresholds):
        classes = torch.where(
            log_ic50 <= thresh, torch.tensor(i + 1, device=device), classes
        )

    return classes


# ===== 外部库可用性检查 =====
try:
    from sklearn.metrics import (  # noqa: F401
        confusion_matrix,
        classification_report,
        cohen_kappa_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("[WARN] sklearn not available, some metrics will be disabled")

try:
    from scipy.stats import spearmanr  # noqa: F401

    HAS_SCIPY_SPEARMAN = True
except ImportError:
    HAS_SCIPY_SPEARMAN = False
    print("[WARN] scipy.stats.spearmanr not available")


"""
损失函数集合
===========
保留原有:
  ordinal_cross_entropy_loss, ordinal_focal_loss
新增:
  cumulative_link_bce_loss   – 累积链接二元交叉熵（标准有序回归损失）
  compute_ranking_loss       – 批内排序损失
  ordinal_aware_label_smoothing – 有序距离感知标签平滑
  multi_task_ordinal_loss    – 多任务联合损失（分类 + 回归 + 排序）
"""

from typing import Optional

import torch
import torch.nn.functional as F


# =====================================================================
# 1. 原有：有序交叉熵（带标签平滑）
# =====================================================================
def ordinal_cross_entropy_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    B, K = probs.shape
    device = probs.device

    if label_smoothing > 0:
        one_hot = torch.zeros(B, K, device=device)
        one_hot.scatter_(1, targets.unsqueeze(1).long(), 1)
        smooth_labels = one_hot * (1 - label_smoothing) + label_smoothing / K
        nll = -(smooth_labels * torch.log(probs + 1e-8)).sum(dim=1)
    else:
        target_probs = probs[torch.arange(B, device=device), targets.long()]
        nll = -torch.log(target_probs + 1e-8)

    if class_weights is not None:
        nll = nll * class_weights[targets.long()]

    return nll.mean()


# =====================================================================
# 2. 原有：Focal Loss（带距离惩罚）
# =====================================================================
def ordinal_focal_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
    distance_penalty: float = 0.5,
) -> torch.Tensor:
    B, K = probs.shape
    device = probs.device

    target_probs = probs[torch.arange(B, device=device), targets.long()]
    focal_weight = (1 - target_probs).pow(gamma)
    ce = -torch.log(target_probs + 1e-8)
    focal_loss = focal_weight * ce

    pred_class = probs.argmax(dim=1)
    distance = torch.abs(pred_class.float() - targets.float())
    distance_loss = distance_penalty * distance

    total = focal_loss + distance_loss
    if class_weights is not None:
        total = total * class_weights[targets.long()]

    return total.mean()


# =====================================================================
# 2b. ★ 按类别自适应 Focal Loss（gamma 随类别变化）
# =====================================================================
def ordinal_focal_loss_adaptive(
    probs: torch.Tensor,
    targets: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    gamma_per_class: Optional[torch.Tensor] = None,
    default_gamma: float = 2.0,
    distance_penalty: float = 0.5,
) -> torch.Tensor:
    """
    每类使用不同的 gamma：极端类(0,5)较小，中间类(2,3)较大。

    Args:
        gamma_per_class: [K] 每类 gamma，如 [1.5, 2.0, 3.0, 3.0, 2.0, 1.5]
    """
    B, K = probs.shape
    device = probs.device

    target_probs = probs[torch.arange(B, device=device), targets.long()]
    tc = targets.long()

    if gamma_per_class is not None:
        gamma_per_class = gamma_per_class.to(device)
        gamma_b = gamma_per_class[tc]  # [B]
        focal_weight = (1 - target_probs).pow(gamma_b)
    else:
        focal_weight = (1 - target_probs).pow(default_gamma)

    ce = -torch.log(target_probs + 1e-8)
    focal_loss = focal_weight * ce

    pred_class = probs.argmax(dim=1)
    distance = torch.abs(pred_class.float() - targets.float())
    distance_loss = distance_penalty * distance

    total = focal_loss + distance_loss
    if class_weights is not None:
        total = total * class_weights[tc]

    return total.mean()


# =====================================================================
# 3. 新增：Cumulative Link BCE（标准有序回归损失）★
# =====================================================================
def cumulative_link_bce_loss(
    cumprobs: torch.Tensor,
    targets: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    对每个阈值 k 做二元交叉熵:  y_k = 1 if true_class ≤ k else 0

    Args:
        cumprobs: [B, K-1]  P(Y ≤ k)
        targets:  [B]       整数类别标签 (0 … K-1)
        class_weights: [K]  可选
    Returns:
        标量 loss
    """
    B, Km1 = cumprobs.shape
    device = cumprobs.device

    # 构建二元目标
    class_indices = torch.arange(Km1, device=device).unsqueeze(0)  # [1, K-1]
    binary_targets = (targets.unsqueeze(1).long() <= class_indices).float()  # [B, K-1]

    cumprobs_clamped = cumprobs.clamp(1e-7, 1 - 1e-7)
    bce = F.binary_cross_entropy(cumprobs_clamped, binary_targets, reduction="none")
    # bce: [B, K-1]

    if class_weights is not None:
        sample_w = class_weights[targets.long()]  # [B]
        bce = bce * sample_w.unsqueeze(1)

    return bce.mean()


# =====================================================================
# 4. 新增：批内排序损失（Margin Ranking Loss）★
# =====================================================================
def compute_ranking_loss(
    latent: torch.Tensor,
    targets: torch.Tensor,
    margin: float = 0.5,
) -> torch.Tensor:
    """
    同一 batch 内，保证 latent 的排序与 log_ic50 一致。
    latent 大 → log_ic50 大 → 活性低 → class 小

    Args:
        latent:  [B]
        targets: [B] log_ic50
        margin:  排序间距
    Returns:
        标量 loss
    """
    B = latent.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=latent.device, requires_grad=True)

    diff_latent = latent.unsqueeze(0) - latent.unsqueeze(1)  # [B, B]
    diff_target = targets.unsqueeze(0) - targets.unsqueeze(1)  # [B, B]

    sign = torch.sign(diff_target)  # +1 / 0 / -1

    # 当 target_i > target_j 时，期望 latent_i > latent_j
    losses = F.relu(margin - sign * diff_latent)

    mask = (diff_target.abs() > 0.1).float()
    if mask.sum() > 0:
        return (losses * mask).sum() / mask.sum()
    return torch.tensor(0.0, device=latent.device, requires_grad=True)


# =====================================================================
# 5. 新增：有序距离感知标签平滑 ★
# =====================================================================
def ordinal_aware_label_smoothing(
    targets: torch.Tensor,
    num_classes: int,
    smoothing: float = 0.1,
    tau: float = 1.0,
) -> torch.Tensor:
    """
    按有序距离衰减分配平滑概率（相邻类别获得更多）。

    soft_label[k] ∝ exp(-|k - true| / τ)

    Args:
        targets: [B] 整数
        num_classes: K
        smoothing: 平滑系数
        tau: 距离衰减温度
    Returns:
        [B, K] 软标签
    """
    B = targets.shape[0]
    device = targets.device

    class_idx = torch.arange(num_classes, device=device).float()  # [K]
    distances = torch.abs(
        class_idx.unsqueeze(0) - targets.float().unsqueeze(1)
    )  # [B, K]

    weights = torch.exp(-distances / tau)
    weights = weights / weights.sum(dim=1, keepdim=True)

    hard = torch.zeros(B, num_classes, device=device)
    hard.scatter_(1, targets.unsqueeze(1).long(), 1)

    return (1 - smoothing) * hard + smoothing * weights


# =====================================================================
# 6. 新增：阈值间距正则化 ★★
# =====================================================================
def threshold_gap_regularization(
    thresholds: torch.Tensor,
    min_gap: float = 0.5,
    target_gaps: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    惩罚阈值间距过小（防止某个类别的概率区间被压缩到消失）。

    对于 6 类问题，有 5 个阈值 θ_0 > θ_1 > … > θ_4，
    类别 k 的概率区间由 θ_{k-1} 和 θ_k 决定。
    如果 θ_{k-1} - θ_k 过小，类别 k 的概率就趋于 0。

    Args:
        thresholds: [K-1] 已排序（递减）的阈值
        min_gap:    最小允许间距
        target_gaps: [K-2] 可选，期望间距（用于弹性正则）
    Returns:
        标量 loss
    """
    if thresholds.shape[0] < 2:
        return torch.tensor(0.0, device=thresholds.device)

    gaps = thresholds[:-1] - thresholds[1:]  # [K-2], 应全为正

    # (a) 惩罚间距 < min_gap 的情况
    gap_penalty = F.relu(min_gap - gaps).pow(2).sum()

    # (b) 如果提供目标间距，添加弹性约束防止阈值偏移太大
    if target_gaps is not None:
        target_gaps = target_gaps.to(thresholds.device)
        elastic_penalty = F.mse_loss(gaps, target_gaps)
        return gap_penalty + 0.1 * elastic_penalty

    return gap_penalty


# =====================================================================
# 7. 多任务联合损失 ★（含阈值正则）
# =====================================================================
def multi_task_ordinal_loss(
    class_probs: torch.Tensor,
    cumprobs: torch.Tensor,
    latent: torch.Tensor,
    target_class: torch.Tensor,
    target_continuous: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    # 权重配置
    ordinal_weight: float = 1.0,
    regression_weight: float = 0.15,
    ranking_weight: float = 0.05,
    # 子损失参数
    use_focal: bool = True,
    focal_gamma: float = 2.0,
    focal_gamma_per_class: Optional[torch.Tensor] = None,  # ★ 方案3: 按类自适应 gamma
    distance_penalty: float = 0.3,
    ranking_margin: float = 0.5,
    label_smoothing: float = 0.1,
    label_smoothing_tau: float = 1.0,
    num_classes: int = 6,
    # ★ 阈值正则
    thresholds: Optional[torch.Tensor] = None,
    threshold_reg_weight: float = 0.01,
    threshold_min_gap: float = 0.5,
) -> dict:
    """
    多任务联合损失:
      total = α * ordinal + β * regression + γ * ranking + δ * threshold_reg

    其中 ordinal = Cumulative-Link-BCE + Focal (或 ordinal-aware CE)
    """
    device = class_probs.device
    losses = {}

    # ---- (a) Cumulative Link BCE ----
    cl_bce = cumulative_link_bce_loss(cumprobs, target_class, class_weights)
    losses["cl_bce"] = cl_bce

    # ---- (b) 有序距离感知 CE / Focal ----
    if use_focal:
        if focal_gamma_per_class is not None:
            focal = ordinal_focal_loss_adaptive(
                class_probs,
                target_class,
                class_weights=class_weights,
                gamma_per_class=focal_gamma_per_class,
                default_gamma=focal_gamma,
                distance_penalty=distance_penalty,
            )
        else:
            focal = ordinal_focal_loss(
                class_probs,
                target_class,
                class_weights=class_weights,
                gamma=focal_gamma,
                distance_penalty=distance_penalty,
            )
        losses["focal"] = focal
        ordinal_loss = 0.5 * cl_bce + 0.5 * focal
    else:
        # 使用有序距离感知标签平滑 CE
        soft_labels = ordinal_aware_label_smoothing(
            target_class, num_classes, label_smoothing, label_smoothing_tau
        )
        nll = -(soft_labels * torch.log(class_probs + 1e-8)).sum(dim=1)
        if class_weights is not None:
            nll = nll * class_weights[target_class.long()]
        ordinal_ce = nll.mean()
        losses["ordinal_ce"] = ordinal_ce
        ordinal_loss = 0.5 * cl_bce + 0.5 * ordinal_ce

    losses["ordinal"] = ordinal_loss

    # ---- (c) 回归损失（latent vs log_ic50）----
    reg_loss = F.mse_loss(latent, target_continuous)
    losses["regression"] = reg_loss

    # ---- (d) 排序损失 ----
    rank_loss = compute_ranking_loss(latent, target_continuous, margin=ranking_margin)
    losses["ranking"] = rank_loss

    # ---- (e) ★ 阈值间距正则化 ----
    thresh_reg = torch.tensor(0.0, device=device)
    if thresholds is not None:
        # 期望间距均匀为 1.0，对应 [2.5, 1.5, 0.5, -0.5, -1.5]
        expected_gaps = torch.tensor([1.0, 1.0, 1.0, 1.0], device=device)
        thresh_reg = threshold_gap_regularization(
            thresholds, min_gap=threshold_min_gap, target_gaps=expected_gaps,
        )
        losses["threshold_reg"] = thresh_reg

    # ---- 加权求和 ----
    total = (
        ordinal_weight * ordinal_loss
        + regression_weight * reg_loss
        + ranking_weight * rank_loss
        + threshold_reg_weight * thresh_reg
    )
    losses["total"] = total

    return losses



# =====================================================================
# 9. Mixup 软标签交叉熵（latent mixup 辅助损失，消融项 (2)）
# =====================================================================
def soft_target_ce_loss(
    probs: torch.Tensor,
    soft_targets: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    gamma: float = 0.0,
) -> torch.Tensor:
    """
    Mixup 软标签交叉熵。

    Args:
        probs:  [B, K] 模型输出类别概率
        soft_targets: [B, K] 混合软标签（每行和为 1）
        class_weights: [K] 每类权重（与软标签内积作为样本权重）
        gamma: 元素级 focal 调制系数（0 = 关闭）
    Returns:
        标量 loss
    """
    B, K = probs.shape
    device = probs.device
    log_probs = torch.log(probs + 1e-8)
    ce = -(soft_targets * log_probs).sum(dim=-1)  # [B]
    if gamma > 0:
        focal_w = (1.0 - probs).pow(gamma)        # [B, K]
        ce = ce * (soft_targets * focal_w).sum(dim=-1)
    if class_weights is not None:
        sample_w = (soft_targets * class_weights.to(device)).sum(dim=-1)
        ce = ce * sample_w
    return ce.mean()

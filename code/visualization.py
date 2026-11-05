"""
可视化模块
=========
从 LightningModule 中抽离的图表生成函数，
支持有序回归和连续回归两种模式。
"""

import os
from typing import List, Optional

import numpy as np

from modules.utils import HAS_SKLEARN

try:
    from scipy.stats import pearsonr
except ImportError:
    pearsonr = None

try:
    from sklearn.metrics import (
        confusion_matrix,
        classification_report,
        cohen_kappa_score,
    )
except ImportError:
    pass


# =====================================================================
# 公共入口
# =====================================================================
def generate_best_epoch_visualizations(
    output_dir: str,
    best_epoch: int,
    best_val_loss: float,
    val_preds: np.ndarray,
    val_targets: np.ndarray,
    use_ordinal: bool = False,
    num_classes: int = 6,
    pred_classes: Optional[np.ndarray] = None,
    true_classes: Optional[np.ndarray] = None,
    train_preds: Optional[np.ndarray] = None,
    train_targets: Optional[np.ndarray] = None,
    title_suffix: str = "",
):
    """生成最佳 epoch 可视化（散点图 / 混淆矩阵 / 残差 …）"""
    import matplotlib
    matplotlib.use("Agg")

    if len(val_preds) == 0:
        print("[VIZ] 没有验证数据，跳过可视化")
        return

    try:
        import matplotlib.pyplot as plt  # noqa: F811
        plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "Arial"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass

    if use_ordinal:
        _generate_ordinal_plots(
            output_dir, best_epoch, best_val_loss,
            val_preds, val_targets, num_classes,
            pred_classes, true_classes,
            title_suffix=title_suffix,
        )
    else:
        _generate_regression_plots(
            output_dir, best_epoch, best_val_loss,
            val_preds, val_targets,
        )


# =====================================================================
# 训练过程曲线
# =====================================================================
def generate_training_curves(
    output_dir: str,
    train_loss_per_step: List[float],
    val_loss_per_epoch: List[float],
    val_r_per_epoch: List[float],
    use_ordinal: bool = False,
    train_r_per_epoch: Optional[List[float]] = None,
    train_acc_per_epoch: Optional[List[float]] = None,
    val_acc_per_epoch: Optional[List[float]] = None,
    train_mae_per_epoch: Optional[List[float]] = None,
    val_mae_per_epoch: Optional[List[float]] = None,
    val_kappa_per_epoch: Optional[List[float]] = None,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train = np.array(train_loss_per_step) if train_loss_per_step else np.array([0.0])
    val = np.array(val_loss_per_epoch) if val_loss_per_epoch else np.array([0.0])
    val_r = np.array(val_r_per_epoch) if val_r_per_epoch else np.array([0.0])

    def ema(x, alpha=0.03):
        if len(x) == 0:
            return x
        y = np.zeros_like(x)
        y[0] = x[0]
        for i in range(1, len(x)):
            y[i] = alpha * x[i] + (1 - alpha) * y[i - 1]
        return y

    train_smooth = ema(train, 0.03)

    if use_ordinal:
        fig, axes = plt.subplots(3, 2, figsize=(16, 18))
        fig.suptitle("Ordinal Regression Training Progress", fontsize=14, fontweight="bold")

        axes[0, 0].plot(train, alpha=0.4, label="raw")
        axes[0, 0].plot(train_smooth, linewidth=2, label="EMA")
        axes[0, 0].set_title("Train Loss / Step")
        axes[0, 0].legend()
        axes[0, 0].grid(True, linestyle="--", alpha=0.3)

        axes[0, 1].plot(val, marker="o", linewidth=2, color="orange")
        axes[0, 1].set_title("Val Loss / Epoch")
        axes[0, 1].grid(True, linestyle="--", alpha=0.3)

        ta = np.array(train_acc_per_epoch or [0.0])
        va = np.array(val_acc_per_epoch or [0.0])
        axes[1, 0].plot(ta, marker="o", label="Train")
        axes[1, 0].plot(va, marker="s", label="Val")
        axes[1, 0].set_title("Accuracy / Epoch")
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].legend()
        axes[1, 0].grid(True, linestyle="--", alpha=0.3)

        tm = np.array(train_mae_per_epoch or [0.0])
        vm = np.array(val_mae_per_epoch or [0.0])
        axes[1, 1].plot(tm, marker="o", label="Train")
        axes[1, 1].plot(vm, marker="^", label="Val", color="red")
        axes[1, 1].set_title("Ordinal MAE / Epoch")
        axes[1, 1].legend()
        axes[1, 1].grid(True, linestyle="--", alpha=0.3)

        vk = np.array(val_kappa_per_epoch or [0.0])
        axes[2, 0].plot(vk, marker="s", color="teal")
        axes[2, 0].set_title("Val Cohen's Kappa")
        axes[2, 0].set_ylim(-1, 1)
        axes[2, 0].axhline(0, color="gray", ls="--", alpha=0.5)
        axes[2, 0].grid(True, linestyle="--", alpha=0.3)

        axes[2, 1].plot(val_r, marker="s", color="green")
        axes[2, 1].set_title("Val Pearson R / Epoch")
        axes[2, 1].grid(True, linestyle="--", alpha=0.3)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle("Regression Training Progress", fontsize=14, fontweight="bold")

        axes[0, 0].plot(train, alpha=0.4, label="raw")
        axes[0, 0].plot(train_smooth, linewidth=2, label="EMA")
        axes[0, 0].set_title("Train Loss / Step")
        axes[0, 0].legend()
        axes[0, 0].grid(True, linestyle="--", alpha=0.3)

        axes[0, 1].plot(val, marker="o", linewidth=2, color="orange")
        axes[0, 1].set_title("Val Loss / Epoch")
        axes[0, 1].grid(True, linestyle="--", alpha=0.3)

        tr_r = np.array(train_r_per_epoch or [0.0])
        axes[1, 0].plot(tr_r, marker="o", label="Train R")
        axes[1, 0].plot(val_r, marker="s", label="Val R", color="green")
        axes[1, 0].set_title("Pearson R / Epoch")
        axes[1, 0].legend()
        axes[1, 0].grid(True, linestyle="--", alpha=0.3)

        axes[1, 1].plot(val_r, marker="s", color="green")
        axes[1, 1].set_title("Val Pearson R")
        axes[1, 1].grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(output_dir, "training_plots.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] ✓ 训练曲线已保存: {path}")


# =====================================================================
# 有序回归可视化
# =====================================================================
def _generate_ordinal_plots(
    output_dir, best_epoch, best_val_loss,
    val_preds, val_targets, num_classes,
    pred_classes, true_classes,
    title_suffix: str = "",
):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    if pred_classes is None:
        pred_classes = np.clip(np.round(val_preds).astype(int), 0, num_classes - 1)
    if true_classes is None:
        true_classes = np.clip(np.round(val_targets).astype(int), 0, num_classes - 1)

    pred_classes = np.clip(pred_classes, 0, num_classes - 1)
    true_classes = np.clip(true_classes, 0, num_classes - 1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    title = f"Best Epoch {best_epoch} – Ordinal Results"
    if title_suffix:
        title += f" ({title_suffix})"
    fig.suptitle(title, fontsize=16, fontweight="bold")

    # 1 混淆矩阵
    ax1 = axes[0, 0]
    if HAS_SKLEARN:
        cm = confusion_matrix(true_classes, pred_classes, labels=list(range(num_classes)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax1,
                    xticklabels=range(num_classes), yticklabels=range(num_classes))
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("True"); ax1.set_title("Confusion Matrix")

    # 2 散点
    ax2 = axes[0, 1]
    j_p = pred_classes + np.random.uniform(-0.2, 0.2, len(pred_classes))
    j_t = true_classes + np.random.uniform(-0.2, 0.2, len(true_classes))
    correct = pred_classes == true_classes
    ax2.scatter(j_t[correct], j_p[correct], alpha=0.5, c="green", label="Correct", s=30)
    ax2.scatter(j_t[~correct], j_p[~correct], alpha=0.5, c="red", label="Wrong", s=30)
    ax2.plot([0, num_classes - 1], [0, num_classes - 1], "k--", alpha=0.5)
    ax2.set_xlabel("True"); ax2.set_ylabel("Pred"); ax2.set_title("Pred vs True")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    # 3 各类别 accuracy
    ax3 = axes[0, 2]
    accs, cnts = [], []
    for c in range(num_classes):
        m = true_classes == c
        accs.append((pred_classes[m] == c).mean() if m.sum() > 0 else 0)
        cnts.append(m.sum())
    bars = ax3.bar(range(num_classes), accs, color="steelblue", alpha=0.7)
    ax3.set_ylim(0, 1.1); ax3.set_title("Per-Class Accuracy")
    for i, (bar, cnt) in enumerate(zip(bars, cnts)):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"n={cnt}", ha="center", fontsize=9)

    # 4 小提琴
    ax4 = axes[1, 0]
    df = pd.DataFrame({"True": true_classes, "Pred": pred_classes})
    sns.violinplot(x="True", y="Pred", data=df, ax=ax4, inner="box")
    ax4.set_title("Pred distribution by True class")

    # 5 误差分布
    ax5 = axes[1, 1]
    errs = np.abs(pred_classes - true_classes)
    ue, ec = np.unique(errs, return_counts=True)
    ax5.bar(ue, ec, color="coral", alpha=0.7)
    ax5.set_title("Error Distribution"); ax5.set_xlabel("|pred-true|")

    # 6 分布对比
    ax6 = axes[1, 2]
    pd_dist = [np.sum(pred_classes == c) for c in range(num_classes)]
    td_dist = [np.sum(true_classes == c) for c in range(num_classes)]
    x = np.arange(num_classes)
    w = 0.35
    ax6.bar(x - w / 2, td_dist, w, label="True", color="steelblue", alpha=0.7)
    ax6.bar(x + w / 2, pd_dist, w, label="Pred", color="coral", alpha=0.7)
    ax6.legend(); ax6.set_title("Class Distribution")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    path = os.path.join(output_dir, f"best_epoch_{best_epoch}_ordinal_results.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] ✓ 有序回归图表: {path}")

    # 保存分类报告
    if HAS_SKLEARN:
        rp = os.path.join(output_dir, f"best_epoch_{best_epoch}_classification_report.txt")
        try:
            report = classification_report(
                true_classes, pred_classes,
                labels=list(range(num_classes)),
                target_names=[f"Class {i}" for i in range(num_classes)],
            )
            acc = (pred_classes == true_classes).mean()
            mae = np.abs(pred_classes - true_classes).mean()
            kappa = cohen_kappa_score(true_classes, pred_classes, weights="quadratic")
            with open(rp, "w") as f:
                f.write(f"Best Epoch: {best_epoch}\nVal Loss: {best_val_loss:.4f}\n\n")
                f.write(report)
                f.write(f"\n\nAcc={acc:.4f}, MAE={mae:.4f}, Kappa={kappa:.4f}\n")
            print(f"[VIZ] ✓ 分类报告: {rp}")
        except Exception as e:
            print(f"[VIZ WARN] 分类报告失败: {e}")


# =====================================================================
# 回归可视化
# =====================================================================
def _generate_regression_plots(
    output_dir, best_epoch, best_val_loss, val_preds, val_targets
):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(f"Best Epoch {best_epoch} – Regression", fontsize=16, fontweight="bold")

    ax1 = axes[0, 0]
    ax1.scatter(val_targets, val_preds, alpha=0.5, c="steelblue", s=30)
    if len(val_targets) > 1:
        z = np.polyfit(val_targets, val_preds, 1)
        p = np.poly1d(z)
        xl = np.linspace(val_targets.min(), val_targets.max(), 100)
        ax1.plot(xl, p(xl), "r-", lw=2, label=f"y={z[0]:.2f}x+{z[1]:.2f}")
        if pearsonr is not None:
            r, _ = pearsonr(val_preds, val_targets)
            ax1.set_title(f"Pred vs True (R={r:.4f})")
    mn = min(val_targets.min(), val_preds.min())
    mx = max(val_targets.max(), val_preds.max())
    ax1.plot([mn, mx], [mn, mx], "k--", alpha=0.5)
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    nb = min(6, len(np.unique(val_targets.round())))
    bins = pd.cut(val_targets, bins=nb, labels=[str(i) for i in range(nb)])
    df = pd.DataFrame({"Bin": bins, "Pred": val_preds})
    try:
        sns.violinplot(x="Bin", y="Pred", data=df, ax=ax2, inner="box")
    except Exception:
        ax2.scatter(val_targets, val_preds, alpha=0.5)
    ax2.set_title("Pred by Target Bin")

    residuals = val_preds - val_targets
    ax3 = axes[1, 0]
    ax3.hist(residuals, bins=30, alpha=0.7, color="coral", edgecolor="black")
    ax3.axvline(0, color="black", ls="--")
    ax3.axvline(residuals.mean(), color="red", label=f"mean={residuals.mean():.3f}")
    ax3.set_title(f"Residuals (std={residuals.std():.3f})")
    ax3.legend()

    ax4 = axes[1, 1]
    ax4.scatter(val_preds, residuals, alpha=0.5, c="steelblue", s=30)
    ax4.axhline(0, color="black", ls="--")
    ax4.set_title("Residuals vs Pred"); ax4.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    path = os.path.join(output_dir, f"best_epoch_{best_epoch}_regression_results.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] ✓ 回归图表: {path}")

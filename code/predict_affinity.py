#!/usr/bin/env python3
"""
单样本亲和力预测脚本
=====================
加载训练好的模型，对单个 pairformer 输出的 npz 文件进行：
  1. 6 类有序回归预测（类别 0-5）
  2. 合并 3 类活性分类（低/中/高活性）
  3. 估算 DC50 值

类别定义：
  Class 0: >10μM   (最低活性)  ┐ 合并 → 低活性
  Class 1: 1-10μM              ┘
  Class 2: 0.1-1μM             ┐ 合并 → 中活性
  Class 3: 10-100nM            ┘
  Class 4: 1-10nM              ┐ 合并 → 高活性
  Class 5: <1nM   (最高活性)   ┘

用法：
  python predict_affinity.py \
    --npz_file /path/to/embeddings_XXX.npz \
    --model_checkpoint /path/to/best-epoch=XX.ckpt \
    --boltz_checkpoint /path/to/boltz2_aff.ckpt
"""
import os
import sys
import argparse
from pathlib import Path
import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from affinity_finetuner import Boltz2AffinityFinetune

# Allow a local Boltz2 checkpoint to be supplied via environment or CLI.
DEFAULT_BOLTZ_CHECKPOINT = os.environ.get("BOLTZ2_CHECKPOINT")

# 6 类 → log_IC50 中心值（用于估算 DC50）
CLASS_TO_LOG_IC50 = {
    0: 3.5,   # >10μM
    1: 2.0,   # 1-10μM
    2: 1.0,   # 0.1-1μM
    3: 0.0,   # 10-100nM
    4: -1.0,  # 1-10nM
    5: -2.0,  # <1nM
}

CLASS_DESCRIPTIONS_6 = {
    0: ">10μM (最低活性)",
    1: "1-10μM",
    2: "0.1-1μM",
    3: "10-100nM",
    4: "1-10nM",
    5: "<1nM (最高活性)",
}

MERGED_3CLASS = {
    0: {"name": "低活性", "classes": [0, 1], "dc50_range": ">1μM"},
    1: {"name": "中活性", "classes": [2, 3], "dc50_range": "10nM - 1μM"},
    2: {"name": "高活性", "classes": [4, 5], "dc50_range": "<10nM"},
}


def load_npz_as_batch(npz_path: str, device: str = "cpu", primary_target: str = None) -> dict:
    """将单个 npz 文件加载为模型可接受的 batch 格式。"""
    data = np.load(npz_path, allow_pickle=True)

    def _load(key_alts):
        if isinstance(key_alts, str):
            key_alts = [key_alts]
        for k in key_alts:
            if k in data:
                arr = np.asarray(data[k])
                while arr.ndim > 1 and arr.shape[0] == 1:
                    arr = arr.squeeze(0)
                return arr
        return None

    s_inputs = _load(["s_inputs", "s"])
    x_pred = _load(["x_pred"])
    z_aff = _load(["z_affinity", "z"])
    token_to_rep_atom = _load(["token_to_rep_atom"])

    if s_inputs is None or x_pred is None or z_aff is None:
        available = list(data.keys())
        raise ValueError(f"npz 文件缺少必需的数组。可用 keys: {available}")

    if s_inputs.ndim == 3 and s_inputs.shape[0] == 1:
        s_inputs = s_inputs.reshape(s_inputs.shape[1], s_inputs.shape[2])

    if z_aff.ndim == 2:
        z_aff = z_aff.reshape(z_aff.shape[0], z_aff.shape[1], 1)

    if x_pred.ndim == 1 and x_pred.size % 3 == 0:
        x_pred = x_pred.reshape(-1, 3)
    elif x_pred.ndim == 3:
        if x_pred.shape[0] == 1:
            x_pred = x_pred.squeeze(0)
        elif s_inputs is not None and x_pred.shape[0] == s_inputs.shape[0]:
            x_pred = x_pred[0]
        else:
            x_pred = x_pred.reshape(-1, 3)

    if token_to_rep_atom is None:
        N_tokens = s_inputs.shape[0]
        N_atoms = x_pred.shape[0]
        token_to_rep_atom = np.zeros((N_tokens, N_atoms), dtype=np.float32)
        for i in range(min(N_tokens, N_atoms)):
            token_to_rep_atom[i, i] = 1.0

    mol_type_raw = _load(["mol_type"])
    if mol_type_raw is not None:
        mol_type = torch.from_numpy(np.asarray(mol_type_raw)).long()
    else:
        mol_type = torch.zeros(s_inputs.shape[0], dtype=torch.long)

    iptm_raw = data.get("iptm", None)
    if iptm_raw is not None:
        iptm_val = np.asarray(iptm_raw)
        while iptm_val.ndim > 0 and iptm_val.shape[0] == 1:
            iptm_val = iptm_val.squeeze(0)
        iptm = torch.tensor(float(iptm_val), dtype=torch.float32)
    else:
        iptm = torch.tensor(0.0, dtype=torch.float32)

    batch = {
        "s_inputs": torch.from_numpy(s_inputs).float().unsqueeze(0).to(device),
        "x_pred": torch.from_numpy(x_pred).float().unsqueeze(0).to(device),
        "z_affinity": torch.from_numpy(z_aff).float().unsqueeze(0).to(device),
        "mol_type": mol_type.unsqueeze(0).to(device),
        "affinity_token_mask": torch.ones(1, s_inputs.shape[0], dtype=torch.bool, device=device),
        "feats_token_pad_mask": torch.zeros(1, s_inputs.shape[0], dtype=torch.bool, device=device),
        "feats_atom_pad_mask": torch.zeros(1, x_pred.shape[0], dtype=torch.bool, device=device),
        "token_to_rep_atom": torch.from_numpy(token_to_rep_atom).float().unsqueeze(0).to(device),
        "affinity_mw": torch.tensor([float(np.asarray(data["affinity_mw"]).flat[0])], device=device) if "affinity_mw" in data else torch.tensor([0.0], device=device),
        "iptm": iptm.unsqueeze(0).to(device),
        "target_affinity": torch.tensor([0.0], device=device),
    }
    from modules.pl_contact_index import contact_index_path, contact_pairs
    if contact_index_path() is not None:
        if not primary_target:
            raise ValueError("primary_target is required with PL_CONTACT_INDEX")
        sample_id = Path(npz_path).stem.removeprefix("embeddings_")
        pair_indices, pair_masks = contact_pairs(
            sample_id, primary_target, mol_type, s_inputs.shape[0])
        batch["pl_contact_indices"] = pair_indices.unsqueeze(0).to(device)
        batch["pl_contact_masks"] = pair_masks.unsqueeze(0).to(device)
    return batch


def latent_to_6class(latent_val: float, thresholds: np.ndarray) -> int:
    """latent 值按阈值(递减)映射到 6 类。"""
    cls = 0
    for i, th in enumerate(thresholds):
        if latent_val <= th:
            cls = i + 1
    return cls


def class6_to_merged3(cls6: int) -> int:
    """6 类 → 合并 3 类: 0+1→0(低), 2+3→1(中), 4+5→2(高)。"""
    if cls6 <= 1:
        return 0
    elif cls6 <= 3:
        return 1
    else:
        return 2


def log_ic50_to_dc50(log_ic50: float) -> str:
    """将 log_IC50 转为可读的 DC50 浓度字符串。"""
    ic50_uM = 10 ** log_ic50
    if ic50_uM >= 1.0:
        return f"{ic50_uM:.1f} μM"
    elif ic50_uM >= 0.001:
        return f"{ic50_uM * 1000:.1f} nM"
    else:
        return f"{ic50_uM * 1e6:.1f} pM"


def predict(npz_file: str, model_checkpoint: str, boltz_checkpoint: str,
            output_dir: str = None, threshold_file: str = None,
            use_per_fold_thresholds: bool = False, primary_target: str = None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}")

    # ---- 加载模型 ----
    print(f"[INFO] 加载模型: {model_checkpoint}")
    try:
        model = Boltz2AffinityFinetune.load_from_checkpoint(
            model_checkpoint,
            boltz2_checkpoint=boltz_checkpoint,
            output_dir=output_dir or os.path.dirname(model_checkpoint),
        )
    except (RuntimeError, TypeError) as e:
        # 新权重保存时剔除了 Boltz2 骨干权重 (on_save_checkpoint)，
        # 若 hparams 与当前代码存在字段差异，fallback: strict=False
        print(f"[WARN] 严格加载失败 ({type(e).__name__}), 改用 strict=False: {e}")
        model = Boltz2AffinityFinetune.load_from_checkpoint(
            model_checkpoint,
            boltz2_checkpoint=boltz_checkpoint,
            output_dir=output_dir or os.path.dirname(model_checkpoint),
            strict=False,
        )
    model.eval()
    model = model.to(device)
    print(f"[INFO] 模型加载成功")

    # ---- 获取阈值 ----
    # 单模型优先级：显式 --threshold_file > 当前 ckpt 目录 optimized_thresholds.npy > 学习阈值 > 硬编码
    opt_th_path = os.path.join(os.path.dirname(model_checkpoint), "optimized_thresholds.npy")
    merged_th_path = os.path.join(os.path.dirname(model_checkpoint), "merged_3class_thresholds.npy")

    thresholds_6class = None
    thr_source = None
    if threshold_file is not None and os.path.exists(threshold_file):
        thresholds_6class = np.load(threshold_file)
        thr_source = f"显式文件 {threshold_file}"
    elif os.path.exists(opt_th_path):
        thresholds_6class = np.load(opt_th_path)
        thr_source = f"当前 ckpt 阈值 {opt_th_path}"
    elif model.ordinal_head is not None:
        thresholds_6class = model.ordinal_head.get_ordered_thresholds().detach().cpu().numpy()
        thr_source = "模型学习阈值"
    else:
        thresholds_6class = np.array([2.75, 1.5, 0.5, -0.5, -1.5])
        thr_source = "硬编码默认"
    print(f"[INFO] 6 类阈值来源: {thr_source}")
    print(f"[INFO] 6 类阈值: {thresholds_6class}")

    # 合并 3 类阈值：优先磁盘文件；否则从 6 类阈值自动推导
    # 0+1→0(低), 2+3→1(中), 4+5→2(高)：边界 = 6 类 th[1] (1↔2) 与 th[3] (3↔4)
    if os.path.exists(merged_th_path):
        thresholds_3class = np.load(merged_th_path)
        print(f"[INFO] 加载优化阈值 (合并3类): {thresholds_3class}")
    elif len(thresholds_6class) >= 4:
        thresholds_3class = np.array([thresholds_6class[1], thresholds_6class[3]])
        print(f"[INFO] 从 6 类阈值自动推导合并 3 类边界: {thresholds_3class}")
    else:
        thresholds_3class = None

    # ---- 加载数据并预测 ----
    print(f"\n[INFO] 加载 npz: {npz_file}")
    batch = load_npz_as_batch(npz_file, device=device, primary_target=primary_target)

    with torch.no_grad():
        out = model.forward_with_precomputed(batch)

    latent = out.get("affinity_pred_value", None)
    class_probs = out.get("class_probs", None)
    pred_class_raw = out.get("pred_class", None)

    if latent is None:
        print("[ERROR] 模型未返回 latent 值")
        return

    latent_val = float(latent.squeeze().cpu().numpy())

    # ---- 6 类预测 ----
    pred_6class = latent_to_6class(latent_val, thresholds_6class)

    # ---- 合并 3 类预测 ----
    if thresholds_3class is not None:
        pred_3class = 0
        for i, th in enumerate(thresholds_3class):
            if latent_val <= th:
                pred_3class = i + 1
    else:
        pred_3class = class6_to_merged3(pred_6class)

    # ---- 估算 DC50 ----
    estimated_log_ic50 = CLASS_TO_LOG_IC50.get(pred_6class, 0.0)
    if class_probs is not None:
        probs = class_probs.squeeze().cpu().numpy()
        weighted_log_ic50 = sum(probs[c] * CLASS_TO_LOG_IC50[c] for c in range(len(probs)))
        estimated_log_ic50 = weighted_log_ic50

    dc50_str = log_ic50_to_dc50(estimated_log_ic50)
    dc50_uM = 10 ** estimated_log_ic50

    # ---- 输出结果 ----
    sample_name = os.path.basename(npz_file).replace(".npz", "")
    merged_info = MERGED_3CLASS[pred_3class]

    print(f"\n{'='*60}")
    print(f"  预测结果: {sample_name}")
    print(f"{'='*60}")
    print(f"\n  Latent 值: {latent_val:.4f}")
    print(f"\n  ---- 6 类分类 ----")
    print(f"  预测类别: Class {pred_6class} ({CLASS_DESCRIPTIONS_6[pred_6class]})")
    if class_probs is not None:
        probs = class_probs.squeeze().cpu().numpy()
        print(f"  各类概率:")
        for c in range(len(probs)):
            bar = "█" * int(probs[c] * 30)
            print(f"    Class {c} ({CLASS_DESCRIPTIONS_6[c]:>16s}): {probs[c]:.2%} {bar}")

    print(f"\n  ---- 合并 3 类分类 ----")
    print(f"  预测: {merged_info['name']} (DC50 {merged_info['dc50_range']})")
    if thresholds_3class is not None:
        print(f"  (基于合并3类优化阈值: {thresholds_3class})")

    print(f"\n  ---- DC50 估算 ----")
    print(f"  估算 log(IC50): {estimated_log_ic50:.3f}")
    print(f"  估算 DC50: {dc50_str}")
    print(f"  估算 DC50 (μM): {dc50_uM:.4f}")
    print(f"\n{'='*60}")

    # ---- 保存结果到文件 ----
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        result_path = os.path.join(output_dir, f"prediction_{sample_name}.txt")
    else:
        result_path = os.path.join(os.path.dirname(npz_file), f"prediction_{sample_name}.txt")

    with open(result_path, "w") as f:
        f.write(f"样本: {sample_name}\n")
        f.write(f"文件: {npz_file}\n")
        f.write(f"模型: {model_checkpoint}\n\n")
        f.write(f"Latent 值: {latent_val:.4f}\n\n")
        f.write(f"6 类分类: Class {pred_6class} ({CLASS_DESCRIPTIONS_6[pred_6class]})\n")
        if class_probs is not None:
            probs = class_probs.squeeze().cpu().numpy()
            for c in range(len(probs)):
                f.write(f"  Class {c}: {probs[c]:.4f}\n")
        f.write(f"\n合并 3 类: {merged_info['name']} (DC50 {merged_info['dc50_range']})\n")
        f.write(f"\n估算 DC50: {dc50_str}\n")
        f.write(f"估算 log(IC50): {estimated_log_ic50:.3f}\n")
        f.write(f"估算 DC50 (μM): {dc50_uM:.4f}\n")

    print(f"  结果已保存: {result_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="单样本亲和力预测")
    parser.add_argument("--npz_file", required=True, help="pairformer 输出的 npz 文件路径")
    parser.add_argument("--model_checkpoint", required=True,
                        help="训练好的模型 checkpoint 路径")
    parser.add_argument("--boltz_checkpoint", default=DEFAULT_BOLTZ_CHECKPOINT,
                        required=DEFAULT_BOLTZ_CHECKPOINT is None,
                        help="Boltz2 基础模型 checkpoint 路径（也可通过 BOLTZ2_CHECKPOINT 设置）")
    parser.add_argument("--output_dir", type=str, default=None, help="结果输出目录 (默认: npz 同目录)")
    parser.add_argument("--threshold_file", type=str, default=None,
                        help=f"6 类阈值 .npy 文件路径。默认依次找 V2 ({DEFAULT_V2_THRESHOLD_FILE}) "
                             f"→ per-fold optimized → 模型学习阈值。")
    parser.add_argument("--use_per_fold_thresholds", action="store_true",
                        help="跳过 V2 默认，强制使用 model_checkpoint 同目录下的 optimized_thresholds.npy。")
    parser.add_argument("--primary_target", help="启用界面 PL 汇聚时用于查找接触索引")

    args = parser.parse_args()
    predict(**vars(args))

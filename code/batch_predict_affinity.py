#!/usr/bin/env python3
"""
批量亲和力预测脚本
==================
对指定目录下所有 npz 文件进行预测，提取 log(IC50) 并保存到 CSV。

用法：
  python batch_predict_affinity.py \
    --npz_dir /path/to/npz_directory \
    --model_checkpoint /path/to/best-epoch=XX.ckpt \
    --boltz_checkpoint /path/to/boltz2_aff.ckpt \
    --output_csv predictions.csv
"""
import os
import sys
import argparse
import csv
import numpy as np
import torch
from pathlib import Path

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from affinity_finetuner import Boltz2AffinityFinetune

CLASS_TO_LOG_IC50 = {
    0: 3.5, 1: 2.0, 2: 1.0, 3: 0.0, 4: -1.0, 5: -2.0,
}


def load_npz_as_batch(npz_path: str, device: str = "cpu") -> dict:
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
        raise ValueError(f"npz 缺少必需数组: {list(data.keys())}")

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
        N_tokens, N_atoms = s_inputs.shape[0], x_pred.shape[0]
        token_to_rep_atom = np.zeros((N_tokens, N_atoms), dtype=np.float32)
        for i in range(min(N_tokens, N_atoms)):
            token_to_rep_atom[i, i] = 1.0

    mol_type_raw = _load(["mol_type"])
    mol_type = torch.from_numpy(np.asarray(mol_type_raw)).long() if mol_type_raw is not None else torch.zeros(s_inputs.shape[0], dtype=torch.long)

    iptm_raw = data.get("iptm", None)
    if iptm_raw is not None:
        iptm_val = np.asarray(iptm_raw)
        while iptm_val.ndim > 0 and iptm_val.shape[0] == 1:
            iptm_val = iptm_val.squeeze(0)
        iptm = torch.tensor(float(iptm_val), dtype=torch.float32)
    else:
        iptm = torch.tensor(0.0, dtype=torch.float32)

    affinity_mw = float(np.asarray(data["affinity_mw"]).flat[0]) if "affinity_mw" in data else 0.0

    batch = {
        "s_inputs": torch.from_numpy(s_inputs).float().unsqueeze(0).to(device),
        "x_pred": torch.from_numpy(x_pred).float().unsqueeze(0).to(device),
        "z_affinity": torch.from_numpy(z_aff).float().unsqueeze(0).to(device),
        "mol_type": mol_type.unsqueeze(0).to(device),
        "affinity_token_mask": torch.ones(1, s_inputs.shape[0], dtype=torch.bool, device=device),
        "feats_token_pad_mask": torch.zeros(1, s_inputs.shape[0], dtype=torch.bool, device=device),
        "feats_atom_pad_mask": torch.zeros(1, x_pred.shape[0], dtype=torch.bool, device=device),
        "token_to_rep_atom": torch.from_numpy(token_to_rep_atom).float().unsqueeze(0).to(device),
        "affinity_mw": torch.tensor([affinity_mw], device=device),
        "iptm": iptm.unsqueeze(0).to(device),
        "target_affinity": torch.tensor([0.0], device=device),
    }
    return batch


def latent_to_6class(latent_val: float, thresholds: np.ndarray) -> int:
    cls = 0
    for i, th in enumerate(thresholds):
        if latent_val <= th:
            cls = i + 1
    return cls


def extract_sample_name(fpath: Path) -> str:
    """embeddings_754_with_constraints.npz -> 754_with_constraints"""
    fname = fpath.stem
    if fname.startswith("embeddings_"):
        return fname.replace("embeddings_", "")
    if "_embeddings_" in fname:
        return fname
    return fname


def collect_npz_files(npz_dir: str) -> list:
    """收集目录下所有 npz 文件（与 affinity_dataset 兼容）"""
    p = Path(npz_dir)
    files1 = list(p.glob("embeddings_*.npz"))
    files2 = list(p.glob("*_embeddings_*.npz"))
    return sorted(set(files1) | set(files2))


def run_batch(npz_dir: str, model_checkpoint: str, boltz_checkpoint: str,
              output_csv: str = "predictions.csv"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}")

    npz_files = collect_npz_files(npz_dir)
    if len(npz_files) == 0:
        print(f"[ERROR] 未找到 npz 文件: {npz_dir}")
        return

    print(f"[INFO] 找到 {len(npz_files)} 个 npz 文件")

    # 加载模型
    print(f"[INFO] 加载模型: {model_checkpoint}")
    model = Boltz2AffinityFinetune.load_from_checkpoint(
        model_checkpoint,
        boltz2_checkpoint=boltz_checkpoint,
        output_dir=os.path.dirname(model_checkpoint),
    )
    model.eval()
    model = model.to(device)

    # 加载阈值
    ckpt_dir = os.path.dirname(model_checkpoint)
    opt_th_path = os.path.join(ckpt_dir, "optimized_thresholds.npy")
    if os.path.exists(opt_th_path):
        thresholds_6class = np.load(opt_th_path)
    elif model.ordinal_head is not None:
        thresholds_6class = model.ordinal_head.get_ordered_thresholds().detach().cpu().numpy()
    else:
        thresholds_6class = np.array([2.75, 1.5, 0.5, -0.5, -1.5])
    print(f"[INFO] 使用阈值: {thresholds_6class}")

    results = []
    for i, fpath in enumerate(npz_files):
        sample_name = extract_sample_name(fpath)
        npz_path = str(fpath)
        try:
            batch = load_npz_as_batch(npz_path, device=device)
            with torch.no_grad():
                out = model.forward_with_precomputed(batch)

            latent = out.get("affinity_pred_value", None)
            class_probs = out.get("class_probs", None)
            if latent is None:
                results.append({"sample_name": sample_name, "log_IC50": "ERROR", "error": "no latent"})
                print(f"  [{i+1}/{len(npz_files)}] {sample_name}: ERROR (no latent)")
                continue

            latent_val = float(latent.squeeze().cpu().numpy())
            pred_6class = latent_to_6class(latent_val, thresholds_6class)

            estimated_log_ic50 = CLASS_TO_LOG_IC50.get(pred_6class, 0.0)
            if class_probs is not None:
                probs = class_probs.squeeze().cpu().numpy()
                estimated_log_ic50 = sum(probs[c] * CLASS_TO_LOG_IC50[c] for c in range(len(probs)))

            results.append({"sample_name": sample_name, "log_IC50": "%.4f" % estimated_log_ic50})
            print(f"  [{i+1}/{len(npz_files)}] {sample_name}: log(IC50) = {estimated_log_ic50:.4f}")

        except Exception as e:
            results.append({"sample_name": sample_name, "log_IC50": "ERROR", "error": str(e)})
            print(f"  [{i+1}/{len(npz_files)}] {sample_name}: ERROR - {e}")

    # 写入 CSV
    out_path = output_csv
    if not os.path.isabs(out_path):
        out_path = os.path.join(npz_dir, out_path)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_name", "log_IC50"])
        writer.writeheader()
        for r in results:
            writer.writerow({"sample_name": r["sample_name"], "log_IC50": r["log_IC50"]})

    print(f"\n[INFO] 结果已保存: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量亲和力预测")
    parser.add_argument("--npz_dir", required=True, help="npz 文件所在目录")
    parser.add_argument("--model_checkpoint", required=True, help="模型 checkpoint 路径")
    parser.add_argument("--boltz_checkpoint", required=True, help="Boltz2 基础模型 checkpoint 路径")
    parser.add_argument("--output_csv", default="predictions.csv", help="输出 CSV 文件名")
    args = parser.parse_args()
    run_batch(**vars(args))

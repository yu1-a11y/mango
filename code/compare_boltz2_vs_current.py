#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from batch_predict_affinity import load_npz_as_batch
from affinity_finetuner import Boltz2AffinityFinetune

try:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
except Exception:
    accuracy_score = None
    balanced_accuracy_score = None


CLASS_TO_LOG_IC50 = {
    0: 3.5,
    1: 2.0,
    2: 1.0,
    3: 0.0,
    4: -1.0,
    5: -2.0,
}


def log_ic50_to_class_np(values: np.ndarray) -> np.ndarray:
    thresholds = np.array([2.75, 1.5, 0.5, -0.5, -1.5], dtype=float)
    classes = np.zeros(values.shape[0], dtype=int)
    for i, th in enumerate(thresholds):
        classes = np.where(values <= th, i + 1, classes)
    return classes


def latent_to_class_np(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    classes = np.zeros(values.shape[0], dtype=int)
    for i, th in enumerate(np.asarray(thresholds, dtype=float)):
        classes = np.where(values <= th, i + 1, classes)
    return classes


def to_three_class(c6: int) -> int:
    return min(2, int(c6) // 2)


def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_results_root", required=True)
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--model_checkpoint", required=True)
    ap.add_argument("--boltz2_checkpoint", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--output_metrics_json", required=True)
    ap.add_argument("--exclude_target", default="CK1α")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    root = Path(args.train_results_root)
    ckpt_dir = Path(args.model_checkpoint).parent

    labels = pd.read_csv(args.labels_csv)
    labels["id_str"] = labels["id"].astype(str).str.replace(r"\.0$", "", regex=True)
    label_map = {row["id_str"]: row for _, row in labels.iterrows()}

    print(f"[INFO] loading model from {args.model_checkpoint}")
    model = Boltz2AffinityFinetune.load_from_checkpoint(
        args.model_checkpoint,
        boltz2_checkpoint=args.boltz2_checkpoint,
        output_dir=str(ckpt_dir),
        map_location="cpu",
    )
    model.eval()
    model = model.to(device)

    th6_path = ckpt_dir / "optimized_thresholds.npy"
    th3_path = ckpt_dir / "merged_3class_thresholds.npy"
    th3_target_path = ckpt_dir / "external_target_specific_3class_thresholds.json"

    th6 = np.load(th6_path) if th6_path.exists() else None
    th3 = np.load(th3_path) if th3_path.exists() else None
    th3_target = load_json(th3_target_path) if th3_target_path.exists() else {}

    rows: List[Dict] = []
    for d in sorted(root.glob("boltz_results_*")):
        rid = d.name.replace("boltz_results_", "")
        if rid not in label_map:
            continue
        row = label_map[rid]
        target = str(row["PrimaryTarget"]).strip()
        if args.exclude_target and target == args.exclude_target:
            continue

        pred_dir = d / "predictions" / rid
        affinity_json = pred_dir / f"affinity_{rid}.json"
        emb_npz = pred_dir / f"embeddings_{rid}.npz"
        if not affinity_json.exists() or not emb_npz.exists():
            continue

        baseline = load_json(affinity_json)
        boltz_value = float(baseline["affinity_pred_value"])
        boltz_class6 = int(log_ic50_to_class_np(np.array([boltz_value], dtype=float))[0])
        boltz_class3 = to_three_class(boltz_class6)

        batch = load_npz_as_batch(str(emb_npz), device=device)
        batch["primary_target"] = [target]
        with torch.no_grad():
            out = model.forward_with_precomputed(batch)

        latent = float(out["affinity_pred_value"].reshape(-1)[0].detach().cpu().item())
        raw6 = int(out["pred_class"].reshape(-1)[0].detach().cpu().item()) if out.get("pred_class") is not None else None
        if th6 is not None:
            cal6 = int(latent_to_class_np(np.array([latent], dtype=float), th6)[0])
        else:
            cal6 = raw6 if raw6 is not None else 0

        probs = out.get("class_probs", None)
        if probs is not None:
            probs_np = probs.detach().cpu().numpy().reshape(-1)
            model_activity = float(sum(probs_np[c] * CLASS_TO_LOG_IC50[c] for c in range(len(probs_np))))
        else:
            model_activity = float(CLASS_TO_LOG_IC50.get(cal6, 0.0))

        head3 = None
        if out.get("merged3_pred_class") is not None:
            head3 = int(out["merged3_pred_class"].reshape(-1)[0].detach().cpu().item())
        else:
            head3 = to_three_class(cal6)

        th3_use = None
        if target in th3_target:
            th3_use = np.asarray(th3_target[target], dtype=float)
        elif th3 is not None:
            th3_use = np.asarray(th3, dtype=float)

        if th3_use is not None:
            cal3 = int(latent_to_class_np(np.array([latent], dtype=float), th3_use)[0])
        else:
            cal3 = head3

        ln = out.get("target_low_nonlow_pred_class", None)
        low_nonlow = int(ln.reshape(-1)[0].detach().cpu().item()) if ln is not None else None
        if low_nonlow is not None and target in set(getattr(model, "target_low_nonlow_targets", [])):
            if low_nonlow == 0:
                cal3 = 0
            elif low_nonlow == 1:
                cal3 = max(1, int(cal3))

        true6 = int(row["dc50_level"])
        true3 = to_three_class(true6)

        rows.append({
            "id": rid,
            "PrimaryTarget": target,
            "split": row["split"],
            "true_class_6": true6,
            "true_class_3": true3,
            "boltz2_affinity_pred_value": boltz_value,
            "boltz2_pred_class_6": boltz_class6,
            "boltz2_pred_class_3": boltz_class3,
            "model_pred_latent": latent,
            "model_pred_activity_estimate": model_activity,
            "model_pred_class_6_raw": raw6,
            "model_pred_class_6_cal": cal6,
            "model_pred_class_3_head": head3,
            "model_pred_class_3_cal": cal3,
            "model_pred_class_low_nonlow_branch": low_nonlow,
        })

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        writer.writeheader()
        writer.writerows(rows)

    metrics = {"n_samples": len(rows), "excluded_target": args.exclude_target}
    if rows and accuracy_score is not None:
        true6 = np.array([r["true_class_6"] for r in rows], dtype=int)
        true3 = np.array([r["true_class_3"] for r in rows], dtype=int)
        b6 = np.array([r["boltz2_pred_class_6"] for r in rows], dtype=int)
        b3 = np.array([r["boltz2_pred_class_3"] for r in rows], dtype=int)
        m6 = np.array([r["model_pred_class_6_cal"] for r in rows], dtype=int)
        m3h = np.array([r["model_pred_class_3_head"] for r in rows], dtype=int)
        m3c = np.array([r["model_pred_class_3_cal"] for r in rows], dtype=int)
        true_cont = np.array([CLASS_TO_LOG_IC50[int(x)] for x in true6], dtype=float)
        boltz_cont = np.array([r["boltz2_affinity_pred_value"] for r in rows], dtype=float)
        model_cont = np.array([r["model_pred_activity_estimate"] for r in rows], dtype=float)

        metrics.update({
            "boltz2_6class_acc": float(accuracy_score(true6, b6)),
            "boltz2_6class_bacc": float(balanced_accuracy_score(true6, b6)),
            "boltz2_3class_acc": float(accuracy_score(true3, b3)),
            "boltz2_3class_bacc": float(balanced_accuracy_score(true3, b3)),
            "model_6class_acc": float(accuracy_score(true6, m6)),
            "model_6class_bacc": float(balanced_accuracy_score(true6, m6)),
            "model_3head_acc": float(accuracy_score(true3, m3h)),
            "model_3head_bacc": float(balanced_accuracy_score(true3, m3h)),
            "model_3cal_acc": float(accuracy_score(true3, m3c)),
            "model_3cal_bacc": float(balanced_accuracy_score(true3, m3c)),
            "boltz2_pearson_vs_true_repr": float(np.corrcoef(true_cont, boltz_cont)[0, 1]) if len(rows) > 1 else 0.0,
            "model_pearson_vs_true_repr": float(np.corrcoef(true_cont, model_cont)[0, 1]) if len(rows) > 1 else 0.0,
        })

    out_metrics = Path(args.output_metrics_json)
    out_metrics.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"[DONE] csv: {out_csv}")
    print(f"[DONE] metrics: {out_metrics}")


if __name__ == "__main__":
    main()

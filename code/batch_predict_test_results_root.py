#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

import csv
import numpy as np
import torch


from affinity_finetuner import Boltz2AffinityFinetune
from predict_affinity import (
    CLASS_DESCRIPTIONS_6,
    MERGED_3CLASS,
    class6_to_merged3,
    latent_to_6class,
    load_npz_as_batch,
    log_ic50_to_dc50,
)


CLASS_TO_LOG_IC50 = {
    0: 3.5,
    1: 2.0,
    2: 1.0,
    3: 0.0,
    4: -1.0,
    5: -2.0,
}


def discover_npz_files(root: Path) -> List[Path]:
    return sorted(root.glob("boltz_results_*/predictions/*/embeddings_*.npz"))


def maybe_read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def get_thresholds(model, model_checkpoint: str):
    opt_th_path = os.path.join(os.path.dirname(model_checkpoint), "optimized_thresholds.npy")
    merged_th_path = os.path.join(os.path.dirname(model_checkpoint), "merged_3class_thresholds.npy")
    direct_three = int(getattr(model, "num_classes", 6)) == 3

    if direct_three:
        # Direct 3-class checkpoints have no meaningful 6-class head; keep the
        # six-class columns only as a fixed diagnostic display.
        thresholds_6class = np.array([2.75, 1.5, 0.5, -0.5, -1.5])
        source_6 = "fixed_display_for_direct_3class"
        if model.ordinal_head is not None:
            thresholds_3class = model.ordinal_head.get_ordered_thresholds().detach().cpu().numpy()
            source_3 = "direct_3class_learned"
        else:
            thresholds_3class = np.array([1.5, -0.5])
            source_3 = "direct_3class_default"
        return thresholds_6class, thresholds_3class, source_6, source_3

    if os.path.exists(opt_th_path):
        thresholds_6class = np.load(opt_th_path)
        source_6 = opt_th_path
    elif model.ordinal_head is not None:
        thresholds_6class = model.ordinal_head.get_ordered_thresholds().detach().cpu().numpy()
        source_6 = "learned"
    else:
        thresholds_6class = np.array([2.75, 1.5, 0.5, -0.5, -1.5])
        source_6 = "default"

    if os.path.exists(merged_th_path):
        thresholds_3class = np.load(merged_th_path)
        source_3 = merged_th_path
    else:
        thresholds_3class = np.array([thresholds_6class[1], thresholds_6class[3]])
        source_3 = "derived_from_6class"
    return thresholds_6class, thresholds_3class, source_6, source_3


def latent_to_3class(latent_val: float, thresholds_3class: np.ndarray) -> int:
    cls = 0
    for i, th in enumerate(thresholds_3class):
        if latent_val <= th:
            cls = i + 1
    return cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_results_root", required=True)
    ap.add_argument("--model_checkpoint", required=True)
    ap.add_argument("--boltz2_checkpoint", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--primary_target", default="GSPT1")
    ap.add_argument("--use_formal_target_logic", action="store_true")
    ap.add_argument("--target_high_nonhigh_force_threshold", type=float, default=0.80)
    args = ap.parse_args()

    root = Path(args.test_results_root)
    npz_files = discover_npz_files(root)
    if not npz_files:
        raise SystemExit(f"no embeddings found under {root}")

    device = args.device if torch.cuda.is_available() else "cpu"
    model = Boltz2AffinityFinetune.load_from_checkpoint(
        args.model_checkpoint,
        boltz2_checkpoint=args.boltz2_checkpoint,
        output_dir=os.path.dirname(args.model_checkpoint),
        strict=False,
    )
    model.eval()
    model = model.to(device)

    thresholds_6class, thresholds_3class, source_6, source_3 = get_thresholds(model, args.model_checkpoint)
    direct_three = int(getattr(model, "num_classes", 6)) == 3

    target_specific_json = os.path.join(os.path.dirname(args.model_checkpoint), "external_target_specific_3class_thresholds.json")
    target_specific_3class = {}
    if os.path.exists(target_specific_json):
        with open(target_specific_json) as f:
            target_specific_3class = json.load(f)

    rows = []
    for idx, npz_path in enumerate(npz_files, start=1):
        sample_dir = npz_path.parent
        sample_id = npz_path.stem.replace("embeddings_", "")
        boltz_dir = sample_dir.parent.parent
        cif_path = sample_dir / f"{sample_id}_model_0.cif"
        affinity_json_path = sample_dir / f"affinity_{sample_id}.json"
        record_json_path = boltz_dir / "processed" / "records" / f"{sample_id}.json"

        affinity_json = maybe_read_json(affinity_json_path) or {}
        record_json = maybe_read_json(record_json_path) or {}

        batch = load_npz_as_batch(str(npz_path), device=device)
        batch["primary_target"] = [str(args.primary_target).strip()]
        with torch.no_grad():
            out = model.forward_with_precomputed(batch)

        latent_val = float(out["affinity_pred_value"].squeeze().detach().cpu().numpy())
        pred_class_6 = latent_to_6class(latent_val, thresholds_6class)
        pred_class_3_simple = latent_to_3class(latent_val, thresholds_3class)
        pred_class_3 = pred_class_3_simple
        pred_class_3_head = None
        if direct_three and "pred_class" in out:
            pred_class_3_head = int(out["pred_class"].squeeze().detach().cpu().numpy())
            pred_class_3 = pred_class_3_head
        pred_class_3_two_step = None
        target_specific_thresholds_used = None
        low_nonlow_pred = None
        high_nonhigh_pred = None
        mid_low_pred = None

        if "merged3_pred_class" in out:
            pred_class_3_head = int(out["merged3_pred_class"].squeeze().detach().cpu().numpy())
        if "merged3_pred_class_two_step" in out:
            pred_class_3_two_step = int(out["merged3_pred_class_two_step"].squeeze().detach().cpu().numpy())
        if "target_low_nonlow_pred_class" in out:
            low_nonlow_pred = int(out["target_low_nonlow_pred_class"].squeeze().detach().cpu().numpy())
        high_nonhigh_prob = None
        if "target_high_nonhigh_pred_class" in out:
            high_nonhigh_pred = int(out["target_high_nonhigh_pred_class"].squeeze().detach().cpu().numpy())
        if "target_high_nonhigh_probs" in out:
            high_nonhigh_probs = out["target_high_nonhigh_probs"].detach().cpu().numpy()
            if getattr(high_nonhigh_probs, "ndim", 0) == 1:
                high_nonhigh_prob = float(high_nonhigh_probs[1])
            else:
                high_nonhigh_prob = float(high_nonhigh_probs.squeeze()[1])
        if "target_mid_low_pred_class" in out:
            mid_low_pred = int(out["target_mid_low_pred_class"].squeeze().detach().cpu().numpy())

        if args.use_formal_target_logic:
            target_name = str(args.primary_target).strip()
            if not direct_three:
                th = target_specific_3class.get(target_name, thresholds_3class)
                if th is not None:
                    target_specific_thresholds_used = ",".join(str(float(x)) for x in np.asarray(th).tolist())
                    pred_class_3 = latent_to_3class(latent_val, np.asarray(th, dtype=float))
            if low_nonlow_pred == 0:
                pred_class_3 = 0
            elif low_nonlow_pred == 1:
                pred_class_3 = max(1, int(pred_class_3))
            if high_nonhigh_pred == 1 and high_nonhigh_prob is not None and float(high_nonhigh_prob) >= float(args.target_high_nonhigh_force_threshold):
                pred_class_3 = 2
            elif mid_low_pred is not None:
                pred_class_3 = 1 if int(mid_low_pred) == 1 else 0

        pred_log_ic50 = CLASS_TO_LOG_IC50[pred_class_6]
        pred_dc50 = log_ic50_to_dc50(pred_log_ic50)

        row = {
            "sample_id": sample_id,
            "boltz_results_dir": str(boltz_dir),
            "embedding_npz": str(npz_path),
            "cif_path": str(cif_path) if cif_path.exists() else "",
            "record_json": str(record_json_path) if record_json_path.exists() else "",
            "boltz2_affinity_pred_value": affinity_json.get("affinity_pred_value"),
            "boltz2_affinity_probability_binary": affinity_json.get("affinity_probability_binary"),
            "num_chains": (record_json.get("structure") or {}).get("num_chains"),
            "chain_lengths": ",".join(str(c.get("num_residues")) for c in record_json.get("chains", [])),
            "primary_target_used": str(args.primary_target).strip(),
            "model_pred_latent": latent_val,
            "model_pred_class_6": pred_class_6,
            "model_pred_class_6_desc": CLASS_DESCRIPTIONS_6[pred_class_6],
            "model_pred_class_3_simple": pred_class_3_simple,
            "model_pred_class_3_head": pred_class_3_head,
            "model_pred_class_3_two_step": pred_class_3_two_step,
            "model_pred_class_3_low_nonlow_branch": low_nonlow_pred,
            "model_pred_class_3_high_nonhigh_branch": high_nonhigh_pred,
            "model_pred_prob_high_nonhigh_branch": high_nonhigh_prob,
            "model_pred_class_3_mid_low_branch": mid_low_pred,
            "model_pred_class_3": pred_class_3,
            "model_pred_class_3_name": MERGED_3CLASS[pred_class_3]["name"],
            "model_pred_dc50_range": MERGED_3CLASS[pred_class_3]["dc50_range"],
            "model_pred_log_ic50_center": pred_log_ic50,
            "model_pred_dc50_estimate": pred_dc50,
            "thresholds_6class_source": source_6,
            "thresholds_3class_source": source_3,
            "target_specific_3class_thresholds_used": target_specific_thresholds_used,
            "formal_target_logic_enabled": bool(args.use_formal_target_logic),
        }
        rows.append(row)
        if idx % 25 == 0:
            print(f"[PROGRESS] {idx}/{len(npz_files)}")

    fieldnames = list(rows[0].keys()) if rows else []
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"[DONE] wrote: {args.output_csv}")
    print(f"[INFO] total samples: {len(rows)}")


if __name__ == "__main__":
    main()

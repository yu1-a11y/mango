#!/usr/bin/env python3
"""Score a saved 0924-style ordinal checkpoint on one predefined internal split."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import confusion_matrix, f1_score


def target_metrics(records, target):
    subset = [r for r in records if r["target"] == target]
    if not subset:
        raise RuntimeError(f"No records for {target}")
    true = np.asarray([r["true_class3"] for r in subset], dtype=int)
    predicted = np.asarray([r["ordinal_pred"] for r in subset], dtype=int)
    matrix = confusion_matrix(true, predicted, labels=[0, 1, 2])
    recall = [float(matrix[i, i] / matrix[i].sum()) if matrix[i].sum() else 0.0 for i in range(3)]
    bacc = float(np.mean(recall))
    macro_f1 = float(f1_score(true, predicted, labels=[0, 1, 2], average="macro", zero_division=0))
    y = np.asarray([r["true_continuous"] for r in subset], dtype=float)
    z = np.asarray([r["pred_continuous"] for r in subset], dtype=float)
    corr_defined = len(subset) > 2 and np.std(y) > 0 and np.std(z) > 0
    focus = 0 if target == "GSPT1" else 2
    return {
        "n": len(subset), "support_low_mid_high": matrix.sum(axis=1).tolist(),
        "confusion_true_rows_pred_cols": matrix.tolist(),
        "BAcc": bacc, "MacroF1": macro_f1,
        "recall_low": recall[0], "recall_high": recall[2],
        "false_positives_low": int(matrix[:, 0].sum() - matrix[0, 0]),
        "false_positives_high": int(matrix[:, 2].sum() - matrix[2, 2]),
        "focus_recall_count": int(matrix[focus, focus]),
        "focus_total_count": int(matrix[focus].sum()),
        "focus_false_positives": int(matrix[:, focus].sum() - matrix[focus, focus]),
        "Pearson": float(pearsonr(y, z).statistic) if corr_defined else None,
        "Spearman": float(spearmanr(y, z).statistic) if corr_defined else None,
        "MAE": float(np.mean(np.abs(y - z))),
        "selection_component": (bacc + macro_f1) / 2,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code_dir", required=True)
    parser.add_argument("--embeddings_dir", required=True)
    parser.add_argument("--structures_dir", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--boltz2_checkpoint", required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--thermo_feature_file", default=None,
                        help="热力学 ΔG 特征 CSV（列 rid,dg_std,has_thermo）；模型启用 use_thermo_aux 时必填")
    args = parser.parse_args()
    if args.split == "test":
        with open(args.labels, encoding="utf-8-sig", newline="") as stream:
            focus_test = [row for row in csv.DictReader(stream)
                          if row["split"] == "test" and row["PrimaryTarget"] in ("GSPT1", "IKZF1")]
        if not focus_test:
            output = Path(args.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            report = {"split": "test", "checkpoint": args.checkpoint,
                      "targets": {}, "note": "No GSPT1/IKZF1 test rows in this experiment"}
            (output / f"{args.name}_{args.split}_metrics.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
            return
    sys.path.insert(0, args.code_dir)
    from affinity_dataset import PrecomputedAffinityDataset, rich_fp_dim
    from affinity_finetuner import Boltz2AffinityFinetune
    from train_affinity import collate_variable_length

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Boltz2AffinityFinetune.load_from_checkpoint(
        args.checkpoint, boltz2_checkpoint=args.boltz2_checkpoint,
        output_dir=str(output), map_location="cpu", strict=False,
    ).to(device).eval()
    # ★ 消融(1): 若 checkpoint 启用了 2D 辅助分支，评估数据集必须提供指纹
    use_2d = bool(getattr(model, "use_2d_aux", False))
    rich_2d = use_2d and (int(getattr(model, "fp_2d_dim", 2048)) == rich_fp_dim())
    # ★ 热力学: 若 checkpoint 启用了 ΔG 辅助分支，评估数据集必须提供 ΔG 特征
    use_thermo = bool(getattr(model, "use_thermo_aux", False))
    dataset = PrecomputedAffinityDataset(
        embeddings_dir=args.embeddings_dir, target_dir=args.structures_dir,
        labels_file=args.labels, require_labels=True, verbose=False,
        use_pp_quality_features=True,
        use_2d_features=use_2d,
        rich_2d=rich_2d,
        use_thermo_features=use_thermo,
        thermo_feature_file=args.thermo_feature_file if use_thermo else None,
        primary_target_vocab=(getattr(model, "primary_target_vocab", None) if use_2d else None),
    )
    records = []
    with torch.inference_mode():
        for index in dataset.get_predefined_split_indices()[args.split]:
            sample = dataset[index]
            if sample is None:
                continue
            target = str(sample.get("primary_target", "")).strip()
            if target not in ("GSPT1", "IKZF1"):
                continue
            batch = collate_variable_length([sample])
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            result = model(batch)
            probs = result["class_probs"][0].detach().float().cpu().numpy().reshape(3, 2).sum(axis=1)
            record_id = str(sample["_record_id"])
            if not record_id.endswith(f"_{target}"):
                record_id = f"{record_id}_{target}"
            records.append({
                "record_id": record_id, "target": target,
                "true_class3": int(sample["target_class_3"].item()),
                "true_continuous": float(sample["target_affinity"].item()),
                "pred_continuous": float(result["affinity_pred_value"].reshape(-1)[0].detach().float().cpu()),
                "ordinal_pred": int(probs.argmax()),
                "ordinal_p_low": float(probs[0]), "ordinal_p_mid": float(probs[1]),
                "ordinal_p_high": float(probs[2]),
            })
    if not records:
        if args.split == "test":
            # This experiment deliberately uses the target-specific distance
            # holdout as validation. All remaining focus-target records train;
            # other targets retain their historical test role. The archived
            # driver asks for a final focus-target test; record that none
            # exists instead of mislabeling a validation result as test.
            report = {"split": "test", "checkpoint": args.checkpoint,
                      "targets": {}, "note": "No GSPT1/IKZF1 test rows in this experiment"}
            (output / f"{args.name}_{args.split}_metrics.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
            return
        raise RuntimeError(f"No target records for split {args.split}")
    with (output / f"{args.name}_{args.split}_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    targets = {target: target_metrics(records, target) for target in ("GSPT1", "IKZF1")}
    report = {
        "split": args.split, "checkpoint": args.checkpoint, "output": "ordinal grouped probabilities",
        "targets": targets,
        "equal_target_selection_score": float(np.mean([targets[t]["selection_component"] for t in targets])),
    }
    (output / f"{args.name}_{args.split}_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

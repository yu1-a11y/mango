#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree


def normalize_id(raw: str) -> str:
    s = str(raw).strip()
    if not s:
        return ""
    try:
        f = float(s)
        if abs(f - int(f)) < 1e-9:
            return str(int(f))
        return s
    except Exception:
        pass
    digits = []
    for ch in s:
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    return "".join(digits) if digits else s


def iter_embedding_files(embeddings_dir: Path) -> Iterable[Path]:
    yield from sorted(set(embeddings_dir.glob("embeddings_*.npz")) | set(embeddings_dir.glob("*_embeddings_*.npz")))


def extract_iptm(arr) -> float:
    if arr is None:
        return 0.0
    try:
        v = np.asarray(arr)
        while v.ndim > 0 and v.shape[0] == 1:
            v = v.squeeze(0)
        out = float(v)
        return out if np.isfinite(out) else 0.0
    except Exception:
        return 0.0


def load_conf(conf_path: Path) -> Dict[str, float]:
    with open(conf_path, encoding="utf-8") as f:
        d = json.load(f)
    pair = d.get("pair_chains_iptm", {})
    ab = 0.0
    try:
        if "0" in pair and "1" in pair["0"] and "1" in pair and "0" in pair["1"]:
            ab = 0.5 * (float(pair["0"]["1"]) + float(pair["1"]["0"]))
    except Exception:
        ab = 0.0
    return {
        "iptm": float(d.get("iptm", 0.0) or 0.0),
        "protein_iptm": float(d.get("protein_iptm", 0.0) or 0.0),
        "ab_pair_iptm": float(ab),
        "complex_iplddt": float(d.get("complex_iplddt", 0.0) or 0.0),
    }


def analyze_pre_affinity(npz_path: Path, threshold: float = 5.0) -> Dict[str, float]:
    d = np.load(npz_path, allow_pickle=True)
    chains = d["chains"]
    residues = d["residues"]
    coords = np.asarray(d["coords"]["coords"], dtype=float)
    if len(chains) < 2:
        return {
            "pp_contact_residue_count_crbn": 0.0,
            "pp_contact_residue_count_target": 0.0,
            "pp_contact_pair_count": 0.0,
            "pp_contact_density": 0.0,
            "pp_crbn_contact_ratio": 0.0,
            "pp_target_contact_ratio": 0.0,
        }

    ch_a, ch_b = chains[0], chains[1]
    res_a_start, res_a_num = int(ch_a["res_idx"]), int(ch_a["res_num"])
    res_b_start, res_b_num = int(ch_b["res_idx"]), int(ch_b["res_num"])
    atom_a_start, atom_a_num = int(ch_a["atom_idx"]), int(ch_a["atom_num"])
    atom_b_start, atom_b_num = int(ch_b["atom_idx"]), int(ch_b["atom_num"])
    if res_a_num <= 0 or res_b_num <= 0 or atom_a_num <= 0 or atom_b_num <= 0:
        return {
            "pp_contact_residue_count_crbn": 0.0,
            "pp_contact_residue_count_target": 0.0,
            "pp_contact_pair_count": 0.0,
            "pp_contact_density": 0.0,
            "pp_crbn_contact_ratio": 0.0,
            "pp_target_contact_ratio": 0.0,
        }

    xyz_a = coords[atom_a_start:atom_a_start + atom_a_num]
    xyz_b = coords[atom_b_start:atom_b_start + atom_b_num]
    tree_b = cKDTree(xyz_b)
    atom_pairs = tree_b.query_ball_point(xyz_a, r=threshold)

    atom_to_res_a = np.empty(atom_a_num, dtype=np.int32)
    atom_to_res_b = np.empty(atom_b_num, dtype=np.int32)
    for ridx in range(res_a_start, res_a_start + res_a_num):
        r = residues[ridx]
        a0 = int(r["atom_idx"]) - atom_a_start
        an = int(r["atom_num"])
        atom_to_res_a[a0:a0 + an] = ridx
    for ridx in range(res_b_start, res_b_start + res_b_num):
        r = residues[ridx]
        b0 = int(r["atom_idx"]) - atom_b_start
        bn = int(r["atom_num"])
        atom_to_res_b[b0:b0 + bn] = ridx

    res_a_contacts = set()
    res_b_contacts = set()
    pair_set = set()
    for ia, neigh in enumerate(atom_pairs):
        if not neigh:
            continue
        ra = int(atom_to_res_a[ia])
        for ib in neigh:
            rb = int(atom_to_res_b[ib])
            res_a_contacts.add(ra)
            res_b_contacts.add(rb)
            pair_set.add((ra, rb))

    return {
        "pp_contact_residue_count_crbn": float(len(res_a_contacts)),
        "pp_contact_residue_count_target": float(len(res_b_contacts)),
        "pp_contact_pair_count": float(len(pair_set)),
        "pp_contact_density": float(len(pair_set) / max(float(res_a_num * res_b_num), 1.0)),
        "pp_crbn_contact_ratio": float(len(res_a_contacts) / max(float(res_a_num), 1.0)),
        "pp_target_contact_ratio": float(len(res_b_contacts) / max(float(res_b_num), 1.0)),
    }


def locate_prediction_artifacts(rid_full: str, rid_norm: str, result_roots: List[Path]) -> Tuple[Optional[Path], Optional[Path], Optional[str]]:
    candidates = [rid_full]
    if rid_norm and rid_norm != rid_full:
        candidates.append(rid_norm)
    for root in result_roots:
        for rid in candidates:
            pred_dir = root / f"boltz_results_{rid}" / "predictions" / rid
            pre = pred_dir / f"pre_affinity_{rid}.npz"
            conf = pred_dir / f"confidence_{rid}_model_0.json"
            if pre.exists() and conf.exists():
                return pre, conf, str(pred_dir)
    return None, None, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings_dir", required=True)
    ap.add_argument("--target_dir", required=True)
    ap.add_argument("--results_root", action="append", required=True,
                    help="One or more boltz result_root directories used to locate predictions/<rid>/pre_affinity and confidence json.")
    ap.add_argument("--output_csv", default=None)
    args = ap.parse_args()

    embeddings_dir = Path(args.embeddings_dir)
    target_dir = Path(args.target_dir)
    result_roots = [Path(x) for x in args.results_root]
    output_csv = Path(args.output_csv) if args.output_csv else target_dir / "pp_quality_cache.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    emb_files = list(iter_embedding_files(embeddings_dir))
    for i, emb_path in enumerate(emb_files, start=1):
        stem = emb_path.stem
        rid_full = stem.replace("embeddings_", "") if stem.startswith("embeddings_") else stem
        rid_norm = normalize_id(rid_full)

        try:
            ed = np.load(emb_path, allow_pickle=True)
            embedding_iptm = extract_iptm(ed.get("iptm", None))
        except Exception:
            embedding_iptm = 0.0

        pre_path, conf_path, pred_dir = locate_prediction_artifacts(rid_full, rid_norm, result_roots)
        if pre_path is None or conf_path is None:
            stats = {
                "iptm": float(embedding_iptm),
                "protein_iptm": 0.0,
                "ab_pair_iptm": 0.0,
                "complex_iplddt": 0.0,
                "pp_contact_residue_count_crbn": 0.0,
                "pp_contact_residue_count_target": 0.0,
                "pp_contact_pair_count": 0.0,
                "pp_contact_density": 0.0,
                "pp_crbn_contact_ratio": 0.0,
                "pp_target_contact_ratio": 0.0,
            }
        else:
            conf_stats = load_conf(conf_path)
            geom_stats = analyze_pre_affinity(pre_path)
            stats = {
                "iptm": float(embedding_iptm),
                "protein_iptm": conf_stats["protein_iptm"],
                "ab_pair_iptm": conf_stats["ab_pair_iptm"],
                "complex_iplddt": conf_stats["complex_iplddt"],
                **geom_stats,
            }

        rows.append({
            "record_id": rid_full,
            "normalized_id": rid_norm,
            **stats,
            "prediction_dir": pred_dir or "",
        })
        if i % 100 == 0:
            print(f"[CACHE] processed {i}/{len(emb_files)}", flush=True)

    fieldnames = [
        "record_id",
        "normalized_id",
        "iptm",
        "protein_iptm",
        "ab_pair_iptm",
        "complex_iplddt",
        "pp_contact_residue_count_crbn",
        "pp_contact_residue_count_target",
        "pp_contact_pair_count",
        "pp_contact_density",
        "pp_crbn_contact_ratio",
        "pp_target_contact_ratio",
        "prediction_dir",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    print(f"[DONE] rows={len(rows)} output={output_csv}", flush=True)


if __name__ == "__main__":
    main()

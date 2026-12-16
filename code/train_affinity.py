#!/usr/bin/env python3
"""
训练脚本（重构 + 性能提升版）
==============================
新增功能:
  1. WeightedRandomSampler – 类别平衡采样 ★
  2. 新增 CLI 参数: 多任务损失、s_inputs 融合、CosineAnnealing 等
  3. 保持与原版 CLI 完全兼容（所有原参数均保留）
"""
import os
import sys
import argparse
import json
import csv
import warnings
import subprocess
import zipfile
import xml.etree.ElementTree as ET
import bisect
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import (
    DataLoader, random_split, ConcatDataset, Subset, WeightedRandomSampler,
)
from sklearn.model_selection import train_test_split, StratifiedKFold
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import (
    Callback, ModelCheckpoint, LearningRateMonitor,
    StochasticWeightAveraging,
)
from pytorch_lightning.loggers import TensorBoardLogger

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from affinity_dataset import PrecomputedAffinityDataset, _normalize_id, LOG_IC50_TO_CLASS, rich_fp_dim
from affinity_finetuner import Boltz2AffinityFinetune
from modules.utils import log_ic50_to_class

warnings.filterwarnings(
    "ignore",
    message="y_pred contains classes not in y_true",
    category=UserWarning,
    module=r"sklearn\.metrics\._classification",
)
warnings.filterwarnings(
    "ignore",
    message="y_pred contains classes not in y_true",
    category=UserWarning,
)


class DualMetricEarlyStopping(Callback):
    """Stop only when both validation accuracy and correlation stagnate."""

    def __init__(self, patience=25, min_delta=0.005, verbose=True, monitor=None):
        super().__init__()
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.verbose = bool(verbose)
        self.monitor = monitor
        self.monitor_best = None
        self.best = {"val_accuracy": None, "val_r": None}
        self.wait_count = 0
        self.stopped_epoch = 0

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return

        metrics = trainer.callback_metrics
        if self.monitor is not None:
            value = metrics.get(self.monitor)
            if value is None:
                return
            value = float(value.detach().cpu().item() if torch.is_tensor(value) else value)
            if not np.isfinite(value):
                return
            improved = self.monitor_best is None or value > self.monitor_best + self.min_delta
            if improved:
                self.monitor_best = value
                self.wait_count = 0
            else:
                self.wait_count += 1
            if self.verbose and getattr(trainer, "is_global_zero", True):
                print(
                    "[MONITOR-EARLY-STOP] "
                    f"epoch={trainer.current_epoch}, {self.monitor}={value:.4f}, "
                    f"improved={improved}, wait={self.wait_count}/{self.patience}"
                )
            if self.wait_count >= self.patience:
                trainer.should_stop = True
                self.stopped_epoch = trainer.current_epoch
                if self.verbose and getattr(trainer, "is_global_zero", True):
                    print(
                        f"[MONITOR-EARLY-STOP] stopping: {self.monitor} "
                        f"did not improve for {self.patience} validation epochs"
                    )
            return

        current = {}
        for name in ("val_accuracy", "val_r"):
            value = metrics.get(name)
            if value is None:
                return
            value = float(value.detach().cpu().item() if torch.is_tensor(value) else value)
            if not np.isfinite(value):
                return
            current[name] = value

        improved = {}
        for name, value in current.items():
            previous = self.best[name]
            improved[name] = previous is None or value > previous + self.min_delta
            if improved[name]:
                self.best[name] = value

        if any(improved.values()):
            self.wait_count = 0
        else:
            self.wait_count += 1

        if self.verbose and getattr(trainer, "is_global_zero", True):
            print(
                "[DUAL-EARLY-STOP] "
                f"epoch={trainer.current_epoch}, "
                f"val_accuracy={current['val_accuracy']:.4f}, "
                f"val_r={current['val_r']:.4f}, "
                f"improved_accuracy={improved['val_accuracy']}, "
                f"improved_r={improved['val_r']}, "
                f"wait={self.wait_count}/{self.patience}"
            )

        if self.wait_count >= self.patience:
            trainer.should_stop = True
            self.stopped_epoch = trainer.current_epoch
            if self.verbose and getattr(trainer, "is_global_zero", True):
                print(
                    "[DUAL-EARLY-STOP] stopping: val_accuracy and val_r "
                    f"both stagnated for {self.patience} validation epochs"
                )


# =====================================================================
# collate
# dual early stopping is defined below
# =====================================================================
def collate_variable_length(batch):
    """自定义 collate：处理变长序列，padding 对齐"""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return {"_is_dummy": True}

    if len(batch) == 1:
        batched = {}
        for key, val in batch[0].items():
            if key == "_record_id":
                batched[key] = [val]
            elif isinstance(val, torch.Tensor):
                batched[key] = val.unsqueeze(0)
            else:
                batched[key] = val
        return batched

    max_seq_len = max(b["s_inputs"].shape[0] for b in batch)
    max_atom_len = max(b["x_pred"].shape[0] for b in batch)

    batched = {}
    for key in batch[0].keys():
        if key == "_record_id":
            batched[key] = [b[key] for b in batch]
            continue

        if key == "s_inputs":
            feat_dim = batch[0][key].shape[1]
            padded = torch.zeros(len(batch), max_seq_len, feat_dim)
            for i, b in enumerate(batch):
                sl = b[key].shape[0]
                padded[i, :sl, :] = b[key]
            batched[key] = padded

        elif key == "z_affinity":
            pair_dim = batch[0][key].shape[2] if batch[0][key].dim() == 3 else 1
            padded = torch.zeros(len(batch), max_seq_len, max_seq_len, pair_dim)
            for i, b in enumerate(batch):
                sl = b[key].shape[0]
                if b[key].dim() == 3:
                    padded[i, :sl, :sl, :] = b[key]
                else:
                    padded[i, :sl, :sl, 0] = b[key]
            batched[key] = padded

        elif key == "x_pred":
            padded = torch.zeros(len(batch), max_atom_len, 3)
            for i, b in enumerate(batch):
                al = b[key].shape[0]
                padded[i, :al, :] = b[key]
            batched[key] = padded

        elif key == "token_to_rep_atom":
            padded = torch.zeros(len(batch), max_seq_len, max_atom_len)
            for i, b in enumerate(batch):
                sl, al = b[key].shape[0], b[key].shape[1]
                padded[i, :sl, :al] = b[key]
            batched[key] = padded

        elif key == "affinity_token_mask":
            padded = torch.zeros(len(batch), max_seq_len, dtype=torch.bool)
            for i, b in enumerate(batch):
                sl = b[key].shape[0]
                padded[i, :sl] = b[key]
            batched[key] = padded

        elif key == "feats_token_pad_mask":
            padded = torch.zeros(len(batch), max_seq_len, dtype=torch.bool)
            for i, b in enumerate(batch):
                sl = b[key].shape[0]
                padded[i, :sl] = b[key]
                padded[i, sl:] = True
            batched[key] = padded

        elif key == "feats_atom_pad_mask":
            padded = torch.zeros(len(batch), max_atom_len, dtype=torch.bool)
            for i, b in enumerate(batch):
                al = b[key].shape[0]
                padded[i, :al] = b[key]
                padded[i, al:] = True
            batched[key] = padded

        elif key == "mol_type":
            tensors = [b[key] for b in batch]
            if tensors[0] is None:
                batched[key] = None
            elif tensors[0].dim() == 0:
                batched[key] = torch.stack(tensors, dim=0)
            else:
                padded = torch.zeros(len(batch), max_seq_len, dtype=torch.long)
                for i, t in enumerate(tensors):
                    sl = t.shape[0]
                    padded[i, :sl] = t
                batched[key] = padded

        elif key in ["affinity_mw", "target_affinity"]:
            tensors = [b[key] for b in batch]
            if tensors[0] is None:
                batched[key] = None
            else:
                batched[key] = torch.stack(tensors, dim=0)

        elif key == "iptm":
            tensors = [b[key] for b in batch if b[key] is not None]
            batched[key] = torch.stack(tensors, dim=0) if tensors else None

        else:
            try:
                batched[key] = torch.stack([b[key] for b in batch], dim=0)
            except Exception:
                batched[key] = [b[key] for b in batch]

    return batched


# =====================================================================
# external adapt / holdout split helpers
# =====================================================================
def _read_id_file(path: str):
    p = Path(path)
    if not p.exists():
        return []
    return [line.strip() for line in p.read_text().splitlines() if line.strip()]


def _write_id_file(path: str, ids):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(ids) + ("\n" if ids else ""))


def _subset_from_record_ids(dataset, ids):
    want = set()
    for x in ids:
        sx = str(x).strip()
        if not sx:
            continue
        want.add(sx)
        want.add(_normalize_id(sx))
    indices = []
    for i, rid_full in enumerate(dataset.record_ids):
        rid_norm = _normalize_id(rid_full)
        if rid_full in want or rid_norm in want:
            indices.append(i)
    return Subset(dataset, indices)


def _parse_excluded_primary_targets(raw):
    if raw is None:
        return set()
    if isinstance(raw, (list, tuple, set)):
        vals = raw
    else:
        vals = str(raw).split(',')
    out = set()
    for v in vals:
        s = str(v).strip()
        if s:
            out.add(s)
    return out


def _load_primary_target_map(labels_file: str):
    mapping = {}
    with open(labels_file, "r", newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        if reader.fieldnames is None:
            return mapping
        lower_map = {k.lower(): k for k in reader.fieldnames or []}
        id_col = lower_map.get("id") or reader.fieldnames[0]
        target_col = (
            lower_map.get("primarytarget")
            or lower_map.get("primary_target")
            or next((c for c in reader.fieldnames if c.lower().replace("_", "") == "primarytarget"), None)
        )
        if target_col is None:
            return mapping
        for row in reader:
            rid = _normalize_id(row.get(id_col, ""))
            if not rid:
                continue
            mapping[rid] = str(row.get(target_col, "")).strip()
    return mapping


def _collect_primary_target_vocab(*label_files):
    vocab = set()
    for labels_file in label_files:
        if not labels_file or not os.path.exists(labels_file):
            continue
        target_map = _load_primary_target_map(labels_file)
        for target in target_map.values():
            if target:
                vocab.add(str(target).strip())
    return sorted(vocab)


def _build_predefined_split_subsets(dataset, num_classes: int = 6):
    if not hasattr(dataset, "get_predefined_split_indices"):
        return None
    split_indices = dataset.get_predefined_split_indices()
    train_indices = list(split_indices.get("train", []))
    val_indices = list(split_indices.get("val", []))
    test_indices = list(split_indices.get("test", []))
    assigned = len(train_indices) + len(val_indices) + len(test_indices)
    total = len(dataset)
    missing = total - assigned
    if assigned == 0:
        print("[SPLIT] CSV 中未找到可用 split 标记，回退到程序内部分层/随机划分")
        return None
    if missing != 0:
        print(f"[SPLIT][WARN] 仅有 {assigned}/{total} 个样本带有有效 split 标记，回退到程序内部分层/随机划分")
        return None
    if min(len(train_indices), len(val_indices), len(test_indices)) == 0:
        print(f"[SPLIT][WARN] CSV split 不完整: train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}，回退到程序内部分层/随机划分")
        return None

    print("\n[INFO] 优先使用 CSV 预定义 split 划分数据集")
    print(f"[INFO] 预定义划分: 训练={len(train_indices)}, 验证={len(val_indices)}, 测试={len(test_indices)}")

    all_labels = np.array(dataset.get_all_class_labels(num_classes))
    for split_name, indices in (("train", train_indices), ("val", val_indices), ("test", test_indices)):
        if not indices:
            continue
        labels = all_labels[np.asarray(indices, dtype=int)]
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        print(f"[INFO] {split_name} 类别分布: {{ {', '.join(f'{int(l)}: {int(c)}' for l, c in zip(unique_labels, label_counts))} }}")

    return (
        Subset(dataset, train_indices),
        Subset(dataset, val_indices),
        Subset(dataset, test_indices),
    )


def _filter_subset_excluding_primary_targets(subset, labels_file: str, excluded_targets, dataset_name: str):
    excluded_targets = _parse_excluded_primary_targets(excluded_targets)
    if not excluded_targets:
        return subset
    if not isinstance(subset, Subset):
        raise TypeError(f"Expected Subset for {dataset_name}, got {type(subset)}")
    target_map = _load_primary_target_map(labels_file)
    base = subset.dataset
    kept = []
    removed = []
    for idx in subset.indices:
        rid_full = base.record_ids[int(idx)]
        rid_norm = _normalize_id(rid_full)
        pt = target_map.get(rid_norm, "")
        if pt in excluded_targets:
            removed.append((rid_full, pt))
        else:
            kept.append(int(idx))
    filtered = Subset(base, kept)
    removed_counts = {}
    for _, pt in removed:
        removed_counts[pt] = removed_counts.get(pt, 0) + 1
    print(f"[FILTER] {dataset_name}: 排除 targets={sorted(excluded_targets)}, 移除 {len(removed)} / {len(subset)}，保留 {len(filtered)}")
    if removed_counts:
        print(f"[FILTER] {dataset_name}: 移除分布 {removed_counts}")
    return filtered


def _scalar_log_ic50_to_class_value(x: float) -> int:
    x = float(x)
    if x <= -1.5:
        return 5
    if x <= -0.5:
        return 4
    if x <= 0.5:
        return 3
    if x <= 1.5:
        return 2
    if x <= 2.75:
        return 1
    return 0


def _build_or_load_external_split(ext_dataset, adapt_ids_file, holdout_ids_file, adapt_ratio: float, seed: int = 42):
    def _count_subset(ds):
        cnt = defaultdict(int)
        indices = ds.indices if isinstance(ds, Subset) else range(len(ds))
        base = ds.dataset if isinstance(ds, Subset) else ds
        for idx in indices:
            rid = base.record_ids[idx]
            y = base.labels.get(_normalize_id(rid), None)
            if y is None:
                continue
            cls = LOG_IC50_TO_CLASS.get(float(y), None)
            if cls is not None:
                cnt[int(cls)] += 1
        return dict(sorted(cnt.items()))

    adapt_ids = _read_id_file(adapt_ids_file) if adapt_ids_file else []
    holdout_ids = _read_id_file(holdout_ids_file) if holdout_ids_file else []

    if adapt_ids_file and holdout_ids_file and adapt_ids and holdout_ids:
        adapt_ds = _subset_from_record_ids(ext_dataset, adapt_ids)
        holdout_ds = _subset_from_record_ids(ext_dataset, holdout_ids)
        print(f"[EXT-SPLIT] 复用固定 split: adapt={len(adapt_ids)}, holdout={len(holdout_ids)}")
        print(f"[EXT-SPLIT] adapt class dist: {_count_subset(adapt_ds)}")
        print(f"[EXT-SPLIT] holdout class dist: {_count_subset(holdout_ds)}")
        return adapt_ds, holdout_ds

    by_class = defaultdict(list)
    for rid_full in ext_dataset.record_ids:
        rid_norm = _normalize_id(rid_full)
        y = ext_dataset.labels.get(rid_norm, None)
        if y is None:
            continue
        cls = LOG_IC50_TO_CLASS.get(float(y), None)
        if cls is None:
            continue
        by_class[int(cls)].append(rid_full)

    rng = np.random.default_rng(int(seed))
    adapt_ids = []
    holdout_ids = []
    for cls in sorted(by_class):
        ids = list(by_class[cls])
        rng.shuffle(ids)
        n = len(ids)
        n_adapt = int(round(n * float(adapt_ratio)))
        if float(adapt_ratio) > 0 and n > 0 and n_adapt == 0:
            n_adapt = 1
        if n > 1 and n_adapt >= n:
            n_adapt = n - 1
        adapt_ids.extend(ids[:n_adapt])
        holdout_ids.extend(ids[n_adapt:])

    if adapt_ids_file:
        _write_id_file(adapt_ids_file, adapt_ids)
    if holdout_ids_file:
        _write_id_file(holdout_ids_file, holdout_ids)

    adapt_ds = _subset_from_record_ids(ext_dataset, adapt_ids)
    holdout_ds = _subset_from_record_ids(ext_dataset, holdout_ids)
    print(f"[EXT-SPLIT] 生成固定 split: adapt={len(adapt_ids)}, holdout={len(holdout_ids)}, adapt_ratio={adapt_ratio}")
    print(f"[EXT-SPLIT] adapt class dist: {_count_subset(adapt_ds)}")
    print(f"[EXT-SPLIT] holdout class dist: {_count_subset(holdout_ds)}")
    return adapt_ds, holdout_ds


# =====================================================================
# ★ 构建 WeightedRandomSampler（温和平衡版）
# =====================================================================
def compute_label_shift_weights(train_counts, target_priors, num_classes,
                                 floor=0.1, ceil=5.0, eps=1e-3, alpha=1.0):
    """Label-shift: w(y) = (P_target(y) / P_train(y))^alpha, mean 归一化到 1.

    Args:
        train_counts : dict {cls: count} 或 可迭代序列
        target_priors: 长度 num_classes 的计数或概率
        floor/ceil   : clip 避免极端类权重爆炸
        alpha        : 钝化指数 (1.0=原样, 0.5=sqrt 钝化, 0.0=全 1)
    Returns:
        list[float] 长度 num_classes, 均值 ≈ 1
    """
    import numpy as _np
    if isinstance(train_counts, dict):
        tc = _np.array([train_counts.get(c, 0) for c in range(num_classes)], dtype=_np.float64)
    else:
        tc = _np.asarray(list(train_counts), dtype=_np.float64)
    tp = _np.asarray(target_priors, dtype=_np.float64)
    if tp.sum() > 1.5: tp = tp / tp.sum()
    tr = tc / max(tc.sum(), 1.0)
    tr_safe = _np.maximum(tr, eps)
    w = tp / tr_safe
    w = _np.power(w, alpha)
    w = _np.clip(w, floor, ceil)
    w = w * num_classes / w.sum()
    return w.tolist()


def _resolve_dataset_sample_meta(dataset, idx: int):
    current = dataset
    cur_idx = int(idx)
    while True:
        if isinstance(current, Subset):
            cur_idx = int(current.indices[cur_idx])
            current = current.dataset
            continue
        if isinstance(current, ConcatDataset):
            ds_idx = bisect.bisect_right(current.cumulative_sizes, cur_idx)
            prev = 0 if ds_idx == 0 else current.cumulative_sizes[ds_idx - 1]
            cur_idx = cur_idx - prev
            current = current.datasets[ds_idx]
            continue
        break
    target_name = ""
    target_class3 = 0
    rid = ""
    if hasattr(current, "get_primary_target_for_index"):
        target_name = str(current.get_primary_target_for_index(cur_idx)).strip()
    if hasattr(current, "get_target_class3_for_index"):
        target_class3 = int(current.get_target_class3_for_index(cur_idx))
    if hasattr(current, "get_normalized_id_for_index"):
        rid = str(current.get_normalized_id_for_index(cur_idx))
    return target_name, target_class3, rid


STRONG_POCKET_L0_IDS = {"255", "256", "257", "292", "298", "300"}


def build_target_stratified_sampler(
    dataset,
    sampler_power: float = 0.5,
    min_weight_ratio: float = 0.3,
    gspt1_low_boost: float = 2.0,
    gspt1_high_boost: float = 1.2,
    ikzf1_high_boost: float = 1.8,
    ikzf1_mid_boost: float = 1.2,
    gspt1_low_strong_pocket_boost: float = 1.0,
):
    base_sampler = build_weighted_sampler(dataset, sampler_power=sampler_power, min_weight_ratio=min_weight_ratio)
    weights = base_sampler.weights.clone().float()
    for i in range(len(dataset)):
        target_name, target_class3, rid = _resolve_dataset_sample_meta(dataset, i)
        boost = 1.0
        if target_name == "GSPT1":
            if target_class3 == 0:
                boost *= float(gspt1_low_boost)
                if rid in STRONG_POCKET_L0_IDS:
                    boost *= float(gspt1_low_strong_pocket_boost)
            elif target_class3 == 2:
                boost *= float(gspt1_high_boost)
        elif target_name == "IKZF1":
            if target_class3 == 2:
                boost *= float(ikzf1_high_boost)
            elif target_class3 == 1:
                boost *= float(ikzf1_mid_boost)
        weights[i] = weights[i] * boost
    weights = torch.clamp(weights, min=1e-8)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def _read_simple_xlsx_label_map(xlsx_path: str, label_col_letter: str) -> dict:
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall('main:si', ns):
                parts = [t.text or "" for t in si.findall('.//main:t', ns)]
                shared.append(''.join(parts))
        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
    out = {}
    for row in sheet.findall('.//main:row', ns):
        cells = {}
        for c in row.findall('main:c', ns):
            ref = c.attrib.get('r', '')
            col = ''.join(ch for ch in ref if ch.isalpha())
            v = c.find('main:v', ns)
            val = '' if v is None or v.text is None else v.text
            if c.attrib.get('t') == 's' and val != '':
                val = shared[int(val)]
            cells[col] = val
        sample_id = str(cells.get('A', '')).strip()
        label_text = str(cells.get(label_col_letter, '')).strip()
        if sample_id and label_text and sample_id != 'sample_id':
            out[sample_id] = label_text
    return out


def _label_text_to_allowed_3class(label_text: str):
    text = str(label_text).strip()
    if not text:
        return None
    if '中低' in text:
        return {0, 1}
    if '高' in text:
        return {2}
    if '低' in text:
        return {0}
    if '中' in text:
        return {1}
    return None


def _compute_prediction_accuracy_against_excel(pred_csv: str, xlsx_path: str, label_col_letter: str) -> dict:
    label_map = _read_simple_xlsx_label_map(xlsx_path, label_col_letter)
    total = 0
    correct = 0
    rows = []
    with open(pred_csv, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sample_id = str(row.get('sample_id', '')).strip()
            pred_class = row.get('model_pred_class_3', '')
            if sample_id not in label_map or pred_class == '':
                continue
            try:
                pred_val = int(float(pred_class))
            except Exception:
                continue
            allowed = _label_text_to_allowed_3class(label_map[sample_id])
            if allowed is None:
                continue
            hit = pred_val in allowed
            total += 1
            correct += int(hit)
            rows.append({
                'sample_id': sample_id,
                'label_text': label_map[sample_id],
                'pred_class_3': pred_val,
                'correct': hit,
            })
    return {
        'n': total,
        'correct': correct,
        'accuracy': (correct / total) if total > 0 else None,
        'rows': rows,
    }


def _run_posttrain_generalization_eval(best_path: str, output_dir: str, script_dir: str, device: str, test_results_root: str, test1_results_root: str, xlsx_path: str, boltz2_checkpoint: str):
    predictor = os.path.join(script_dir, 'batch_predict_test_results_root.py')
    jobs = [
        {
            'name': 'test_results_root_plain',
            'root': test_results_root,
            'formal_target': '',
            'out_csv': os.path.join(test_results_root, 'posttrain_model_predictions_plain.csv'),
            'label_col': 'K',
        },
        {
            'name': 'test_results_root_formal_gspt1',
            'root': test_results_root,
            'formal_target': 'GSPT1',
            'out_csv': os.path.join(test_results_root, 'posttrain_model_predictions_formal_gspt1.csv'),
            'label_col': 'K',
        },
        {
            'name': 'test1_results_root_plain',
            'root': test1_results_root,
            'formal_target': '',
            'out_csv': os.path.join(test1_results_root, 'posttrain_model_predictions_plain.csv'),
            'label_col': 'L',
        },
        {
            'name': 'test1_results_root_formal_ikzf1',
            'root': test1_results_root,
            'formal_target': 'IKZF1',
            'out_csv': os.path.join(test1_results_root, 'posttrain_model_predictions_formal_ikzf1.csv'),
            'label_col': 'L',
        },
    ]
    summary = {'best_ckpt': best_path, 'jobs': []}
    for job in jobs:
        cmd = [
            sys.executable, predictor,
            '--test_results_root', job['root'],
            '--ckpt_path', best_path,
            '--checkpoint', boltz2_checkpoint,
            '--device', device,
            '--output_csv', job['out_csv'],
        ]
        if job['formal_target']:
            cmd.extend(['--formal_target', job['formal_target']])
        subprocess.run(cmd, cwd=script_dir, check=True)
        metrics = _compute_prediction_accuracy_against_excel(job['out_csv'], xlsx_path, job['label_col'])
        summary['jobs'].append({
            'name': job['name'],
            'output_csv': job['out_csv'],
            'label_col': job['label_col'],
            'metrics': metrics,
        })
    out_path = os.path.join(output_dir, 'posttrain_generalization_eval.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'[POST-EVAL] 已保存: {out_path}')


def build_weighted_sampler(
    dataset,
    num_classes: int = 6,
    sampler_power: float = 0.5,          # ★ 0.5=sqrt, 1.0=完全逆频率
    min_weight_ratio: float = 0.3,       # ★ 最大类权重不低于最小类权重的此比例
) -> WeightedRandomSampler:
    """
    为训练集构建加权采样器（温和平衡版）:

    改用 w_i = 1 / count_i^power 代替 1 / count_i:
      power=0.5 → sqrt 平衡（推荐），少数类适度过采样，大类不被过度压制
      power=1.0 → 完全逆频率（激进，会导致大类被严重压制）

    额外约束:
      min_weight_ratio 保证大类的权重不会低于小类权重的一定比例，
      防止出现类别 3（最大类）准确率崩溃到 0% 的问题。
    """
    print("\n[INFO] ===== 构建 WeightedRandomSampler (温和平衡) =====")
    print(f"  sampler_power={sampler_power}, min_weight_ratio={min_weight_ratio}")

    labels = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        if sample is None:
            labels.append(-1)
            continue
        target = sample.get("target_affinity", None)
        if target is None:
            labels.append(-1)
            continue
        target_t = target if isinstance(target, torch.Tensor) else torch.tensor(target, dtype=torch.float32)
        cls = log_ic50_to_class(target_t.unsqueeze(0), num_classes).item()
        labels.append(cls)

    labels = np.array(labels)
    valid_mask = labels >= 0
    valid_labels = labels[valid_mask]

    unique, counts = np.unique(valid_labels, return_counts=True)
    print(f"  类别分布: { {int(u): int(c) for u, c in zip(unique, counts)} }")

    # ★ 温和平衡: w_i = 1 / count_i^power
    raw_weights = {int(u): 1.0 / (c ** sampler_power) for u, c in zip(unique, counts)}

    # 归一化使平均权重 = 1
    mean_w = sum(raw_weights.values()) / len(raw_weights)
    class_weights = {k: v / mean_w for k, v in raw_weights.items()}

    # ★ 约束: 确保最大类权重 >= min_weight_ratio * 最小类权重
    max_w = max(class_weights.values())
    min_floor = max_w * min_weight_ratio
    for k in class_weights:
        if class_weights[k] < min_floor:
            class_weights[k] = min_floor

    # 再次归一化
    mean_w2 = sum(class_weights.values()) / len(class_weights)
    class_weights = {k: v / mean_w2 for k, v in class_weights.items()}

    sample_weights = np.zeros(len(dataset), dtype=np.float64)
    for i in range(len(dataset)):
        if labels[i] >= 0 and labels[i] in class_weights:
            sample_weights[i] = class_weights[labels[i]]
        else:
            sample_weights[i] = 1.0 / len(dataset)

    sampler = WeightedRandomSampler(
        weights=sample_weights.tolist(),
        num_samples=len(dataset),
        replacement=True,
    )
    print(f"  采样器大小: {len(dataset)}")
    print(f"  最终类别采样权重: { {k: f'{v:.4f}' for k, v in sorted(class_weights.items())} }")
    print(f"  ===========================================\n")
    return sampler


# =====================================================================
# ★ K-Fold 交叉验证 + 阈值集成
# =====================================================================
def _run_kfold_training(dataset, n_folds, seed, num_classes, batch_size,
                        num_workers, accumulate_grad_batches, num_epochs,
                        checkpoint, output_dir, learning_rate, weight_decay,
                        bottleneck_dim, dropout, attention_output_dim,
                        attention_num_heads, use_self_attention,
                        use_pair_decomposition, use_iptm, pair_branch_mode,
                        pair_branch_pp_residual_weight, use_ordinal_regression,
                        use_focal_loss, focal_loss_gamma, distance_penalty,
                        min_threshold_gap, auto_class_weights, class_weight_power,
                        class_weights, use_class_balanced_sampler, sampler_power,
                        sampler_min_weight_ratio, use_multi_task_loss,
                        regression_loss_weight, ranking_loss_weight, ranking_margin,
                        threshold_reg_weight, threshold_min_gap, label_smoothing,
                        label_smoothing_tau, use_single_rep_fusion, single_rep_dim,
                        cosine_T_max, cosine_eta_min, stage1_epochs,
                        stage1_regression_weight, stage1_ranking_weight,
                        use_adaptive_focal_gamma, use_pp_quality_features,
                        pp_feature_proj_dim, use_pp_quality_aux_head,
                        pp_quality_aux_loss_weight, use_swa, swa_epoch_start,
                        swa_lrs, early_stop_patience,
                        ext_test_embeddings_dir=None, ext_test_target_dir=None,
                        ext_test_labels_file=None,
                        enable_mixed_training=False, ext_train_ratio=0.5, target_class_priors=None, label_shift_only=False, label_shift_floor=0.1, label_shift_ceil=5.0, label_shift_alpha=1.0,
                        # ★ PartB 新增
                        inter_class_margin=0.0, margin_loss_weight=0.0,
                        intra_class_var_weight=0.0,
                        use_ema_class_centers=False, ema_center_momentum=0.90,
                        center_pull_weight=0.0, class_anchor_weight=0.0,
                        freeze_latent_affine=False, freeze_ordinal_temperature=False,
                        use_target_conditioning_head=False,
                        target_condition_dim=8,
                        target_boost_targets=None,
                        target_boost_weight=1.0,
                        target_middle_boost_targets=None,
                        target_middle_boost_weight=1.0,
                        target_specific_3class_targets=None,
                        target_specific_3class_min_samples=6,
                        target_specific_middle_recall_targets=None,
                        target_specific_middle_recall_weight=0.0,
                        use_target_low_nonlow_branch=False,
                        target_low_nonlow_targets=None,
                        target_low_nonlow_loss_weight=0.0,
                        use_target_high_nonhigh_branch=False,
                        target_high_nonhigh_targets=None,
                        target_high_nonhigh_loss_weight=0.0,
                        target_high_nonhigh_force_threshold=0.80,
                        use_target_mid_low_branch=False,
                        target_mid_low_targets=None,
                        target_mid_low_loss_weight=0.0):
    """K-Fold 交叉验证：训练 K 个模型，每个 fold 做阈值优化，最终取中位数阈值。

    ★ 方案1 新增：支持 enable_mixed_training —— 把外测集按 ext_train_ratio 固定 seed
    拆 50/50，一半混进每个 fold 的训练集做域适应，另一半留作 held-out 做无泄漏评估。
    """
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
    from scipy.optimize import differential_evolution

    print(f"\n{'='*60}")
    print(f"  ★ K-Fold 交叉验证模式 (n_folds={n_folds})")
    print(f"{'='*60}\n")
    parsed_target_boost_targets = sorted(_parse_excluded_primary_targets(target_boost_targets))
    parsed_target_middle_boost_targets = sorted(_parse_excluded_primary_targets(target_middle_boost_targets))
    parsed_target_specific_3class_targets = sorted(_parse_excluded_primary_targets(target_specific_3class_targets))
    parsed_target_specific_middle_recall_targets = sorted(_parse_excluded_primary_targets(target_specific_middle_recall_targets))
    parsed_target_low_nonlow_targets = sorted(_parse_excluded_primary_targets(target_low_nonlow_targets))
    parsed_target_high_nonhigh_targets = sorted(_parse_excluded_primary_targets(target_high_nonhigh_targets))
    parsed_target_mid_low_targets = sorted(_parse_excluded_primary_targets(target_mid_low_targets))
    parsed_ranking_targets = sorted(_parse_excluded_primary_targets(ranking_targets))
    primary_target_vocab = _collect_primary_target_vocab(ext_test_labels_file)

    # =================================================================
    # ★ 统一阈值优化目标（PartA-V2：acc 主导 + 真硬约束）
    # 目标 = 0.55*acc + 0.20*kappa + 0.25*weighted_bacc
    #         - BIG_PENALTY * (每类预测数 < N_MIN[c] 的差额)
    #         - BIG_PENALTY * (相邻阈值间距 < MIN_GAP 的差额)
    # 硬约束（per-class，按真实类频率比例）：
    #   fold 内（每 fold ~165 样本）：N_MIN[c] = max(3, int(0.30*count[c])), MIN_GAP=0.35
    #   stacked OOF（822 样本）   ：N_MIN[c] = max(8, int(0.25*count[c])), MIN_GAP=0.40
    # BIG_PENALTY=5.0，让"塌中间类"的代价确实压过 1–2pp acc 的诱惑。
    # V2 vs PartA(0.45/0.20/0.35,r=0.35)：保 Acc，Kappa 反升至 0.7451，
    # 同时类3 灌水从 +50% 降到 +5%，类2 recall 由 6%→20%。
    # =================================================================
    BIG_PENALTY = 5.0

    def _latent_to_class(lat, th_desc, K):
        cls = np.zeros(len(lat), dtype=int)
        for i, th in enumerate(th_desc):
            cls[lat <= th] = i + 1
        return cls

    def _build_class_boost(true_classes, K):
        unique, counts = np.unique(true_classes, return_counts=True)
        count_map = dict(zip(unique, counts))
        max_count = max(counts)
        boost = np.ones(K)
        for c in range(K):
            cnt = count_map.get(c, 1)
            boost[c] = (max_count / cnt) ** 0.5
        return boost / boost.mean()

    def _make_unified_objective(latents, true_classes, K, n_min=3, min_gap=0.3):
        """均衡 acc / kappa / weighted_bacc + 硬约束 阈值优化目标。

        Args:
            n_min   : 每个类别预测数下限（硬约束）。可为标量或长度=K 的数组。
                      低于则按差额加大常数惩罚（BIG_PENALTY=5.0）。
            min_gap : 相邻阈值最小间距（硬约束）。低于则按差额加大常数惩罚。
        """
        class_boost = _build_class_boost(true_classes, K)
        if np.ndim(n_min) == 0:
            n_min_arr = np.full(K, int(n_min), dtype=int)
        else:
            n_min_arr = np.asarray(n_min, dtype=int).reshape(-1)
            assert n_min_arr.size == K, f"n_min length must be {K}, got {n_min_arr.size}"

        def objective(thresholds_vec):
            th_sorted = np.sort(thresholds_vec)[::-1]
            pred = _latent_to_class(latents, th_sorted, K)
            acc = (pred == true_classes).mean()
            per_class_recall = np.zeros(K)
            n_pred = np.zeros(K, dtype=int)
            for c in range(K):
                m = true_classes == c
                if m.sum() > 0:
                    per_class_recall[c] = (pred[m] == c).mean()
                n_pred[c] = int((pred == c).sum())
            weighted_bacc = (per_class_recall * class_boost).sum() / class_boost.sum()
            kappa = cohen_kappa_score(true_classes, pred, weights='quadratic')

            # 硬约束 1：每类预测数 ≥ n_min[c]（per-class 比例下限）
            count_violation = sum(
                max(0, int(n_min_arr[c]) - int(n_pred[c])) for c in range(K)
            )
            # 硬约束 2：相邻阈值间距 ≥ min_gap
            gap_violation = sum(
                max(0.0, min_gap - float(th_sorted[i] - th_sorted[i + 1]))
                for i in range(K - 2)
            )

            return -(0.55 * acc + 0.20 * kappa + 0.25 * weighted_bacc) \
                   + BIG_PENALTY * (count_violation + gap_violation)
        return objective

    def _optimize_thresholds(latents, true_classes, K, seed_offset=0,
                              maxiter=1000, popsize=45,
                              n_min=3, min_gap=0.3):
        objective = _make_unified_objective(latents, true_classes, K,
                                             n_min=n_min, min_gap=min_gap)
        lat_min, lat_max = float(latents.min()), float(latents.max())
        pad = (lat_max - lat_min) * 0.05
        bounds = [(lat_min - pad, lat_max + pad)] * (K - 1)
        result = differential_evolution(
            objective, bounds, seed=42 + seed_offset,
            maxiter=maxiter, tol=1e-8, popsize=popsize,
            mutation=(0.5, 1.5), recombination=0.9,
        )
        return np.sort(result.x)[::-1]

    all_labels = np.array(dataset.get_all_class_labels(num_classes))
    all_indices = np.arange(len(dataset))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    # ★ Label-shift-only: 关掉当前 fold 内的类别平衡采样
    if label_shift_only and use_class_balanced_sampler:
        print("[LABEL-SHIFT-ONLY][KFOLD] 关闭 use_class_balanced_sampler")
        use_class_balanced_sampler = False

    parsed_class_weights = None
    if class_weights is not None:
        try:
            parsed_class_weights = [float(w.strip()) for w in class_weights.split(',')]
        except Exception:
            parsed_class_weights = None

    # ★ Label-shift: 如给了 target_class_priors 则用 P_target/P_train 覆盖
    if parsed_class_weights is None and target_class_priors is not None:
        try:
            tp_list = target_class_priors if isinstance(target_class_priors, list) \
                      else [float(x.strip()) for x in str(target_class_priors).split(',')]
            train_hist, _auto_w = dataset.print_class_distribution(num_classes, power=class_weight_power)
            parsed_class_weights = compute_label_shift_weights(
                train_hist, tp_list, num_classes,
                floor=label_shift_floor, ceil=label_shift_ceil,
                alpha=label_shift_alpha,
            )
            print(f"[LABEL-SHIFT][KFOLD] 目标先验={tp_list}")
            print(f"[LABEL-SHIFT][KFOLD] 训练计数={train_hist}")
            print(f"[LABEL-SHIFT][KFOLD] 修正权重={[f'{w:.3f}' for w in parsed_class_weights]}")
        except Exception as _e:
            print(f"[LABEL-SHIFT][KFOLD] 解析失败: {_e}; 回退 auto_class_weights")
            parsed_class_weights = None

    if parsed_class_weights is None and auto_class_weights:
        _, parsed_class_weights = dataset.print_class_distribution(num_classes, power=class_weight_power)

    # =================================================================
    # ★ 方案1: K-Fold + Mixed Training —— 外测 50/50 拆分
    # =================================================================
    ext_mix_train = None
    ext_held_out = None
    if enable_mixed_training and ext_test_embeddings_dir and ext_test_labels_file:
        print(f"\n[INFO] K-Fold + Mixed Training: 准备外测固定 seed 50/50 拆分")
        _ext_full = PrecomputedAffinityDataset(
            embeddings_dir=ext_test_embeddings_dir,
            target_dir=ext_test_target_dir or ext_test_embeddings_dir,
            labels_file=ext_test_labels_file, require_labels=True, verbose=False,
            use_pp_quality_features=use_pp_quality_features,
        )
        _n_ext = len(_ext_full)
        _n_mix = int(_n_ext * ext_train_ratio)
        _n_hold = _n_ext - _n_mix
        if _n_mix > 0 and _n_hold > 0:
            _gen = torch.Generator().manual_seed(seed + 1000)
            ext_mix_train, ext_held_out = random_split(
                _ext_full, [_n_mix, _n_hold], generator=_gen
            )
            print(f"  外测总数={_n_ext}, 混入训练={_n_mix}, held-out 评估={_n_hold}")
            try:
                _hold_idx = list(ext_held_out.indices)
                _mix_idx = list(ext_mix_train.indices)
                with open(os.path.join(output_dir, "ext_held_out_indices.txt"), "w") as _f:
                    for _i in _hold_idx: _f.write(f"{_i}\n")
                with open(os.path.join(output_dir, "ext_mix_train_indices.txt"), "w") as _f:
                    for _i in _mix_idx: _f.write(f"{_i}\n")
                print(f"  held-out / mix 索引已保存")
            except Exception as _e:
                print(f"  [WARN] 保存 split 索引失败: {_e}")
        else:
            print(f"  [WARN] 外测样本数不足 (n_ext={_n_ext})，跳过 mixed training")

    all_fold_thresholds = []
    all_fold_metrics = []
    all_fold_latents = []       # ★ 收集每个 fold 的 latent 值，用于统一阈值优化
    all_fold_true_classes = []  # ★ 收集每个 fold 的真实类别
    fold_best_paths = []        # ★ 收集每个 fold 的 best ckpt 路径，用于真集成推理

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(all_indices, all_labels)):
        fold_dir = os.path.join(output_dir, f"fold_{fold_idx}")
        os.makedirs(fold_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"  Fold {fold_idx+1}/{n_folds}")
        print(f"  训练: {len(train_idx)} 样本, 验证: {len(val_idx)} 样本")
        print(f"{'='*60}")

        train_dataset = Subset(dataset, train_idx.tolist())
        val_dataset = Subset(dataset, val_idx.tolist())

        # ★ 方案1: 每个 fold 在自己的 train subset 上 concat 外测 mix 子集做域适应
        if ext_mix_train is not None:
            _main_n = len(train_dataset)
            train_dataset = ConcatDataset([train_dataset, ext_mix_train])
            print(f"  [MIX] Fold {fold_idx+1} 训练集: 主 {_main_n} + 外测 {len(ext_mix_train)} = {len(train_dataset)}")

        train_sampler = None
        train_shuffle = True
        if use_class_balanced_sampler:
            train_sampler = build_weighted_sampler(
                train_dataset, num_classes,
                sampler_power=sampler_power,
                min_weight_ratio=sampler_min_weight_ratio,
            )
            train_shuffle = False

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=train_shuffle,
            sampler=train_sampler, num_workers=num_workers,
            collate_fn=collate_variable_length, pin_memory=False, persistent_workers=False,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, collate_fn=collate_variable_length,
            pin_memory=False, persistent_workers=False,
        )

        steps_per_epoch = len(train_loader) // accumulate_grad_batches
        if len(train_loader) % accumulate_grad_batches != 0:
            steps_per_epoch += 1
        total_steps = int(steps_per_epoch * num_epochs * 1.05)

        if freeze_affinity_backbone and not stage2_head_only_ckpt:
            raise ValueError("freeze_affinity_backbone=true 只能用于第二阶段头部微调；请提供 --stage2_head_only_ckpt")

        model = Boltz2AffinityFinetune(
            boltz2_checkpoint=checkpoint, lr=learning_rate, weight_decay=weight_decay,
            total_steps=total_steps, affinity_ensemble=True, affinity_mw_correction=False,
            use_kernels=False, output_dir=fold_dir,
            bottleneck_dim=bottleneck_dim, dropout=dropout,
            attention_output_dim=attention_output_dim, attention_num_heads=attention_num_heads,
            use_self_attention=use_self_attention, use_pair_decomposition=use_pair_decomposition,
            use_iptm=use_iptm, pair_branch_mode=pair_branch_mode,
            pair_branch_pp_residual_weight=pair_branch_pp_residual_weight, use_ordinal_regression=use_ordinal_regression,
            num_classes=num_classes, class_weights=parsed_class_weights,
            use_focal_loss=use_focal_loss, focal_loss_gamma=focal_loss_gamma,
            distance_penalty=distance_penalty, min_threshold_gap=min_threshold_gap,
            use_multi_task_loss=use_multi_task_loss,
            regression_loss_weight=regression_loss_weight,
            ranking_loss_weight=ranking_loss_weight, ranking_margin=ranking_margin,
            threshold_reg_weight=threshold_reg_weight, threshold_min_gap=threshold_min_gap,
            label_smoothing=label_smoothing, label_smoothing_tau=label_smoothing_tau,
            use_single_rep_fusion=use_single_rep_fusion, single_rep_dim=single_rep_dim,
            cosine_T_max=cosine_T_max, cosine_eta_min=cosine_eta_min,
            stage1_epochs=stage1_epochs, stage1_regression_weight=stage1_regression_weight,
            stage1_ranking_weight=stage1_ranking_weight,
            use_adaptive_focal_gamma=use_adaptive_focal_gamma,
            use_pp_quality_features=use_pp_quality_features,
            pp_feature_proj_dim=pp_feature_proj_dim,
            use_pp_quality_aux_head=use_pp_quality_aux_head,
            pp_quality_aux_loss_weight=pp_quality_aux_loss_weight,
            # ★ PartB
            inter_class_margin=inter_class_margin,
            margin_loss_weight=margin_loss_weight,
            intra_class_var_weight=intra_class_var_weight,
            use_ema_class_centers=use_ema_class_centers,
            ema_center_momentum=ema_center_momentum,
            center_pull_weight=center_pull_weight,
            class_anchor_weight=class_anchor_weight,
            freeze_latent_affine=freeze_latent_affine,
            freeze_ordinal_temperature=freeze_ordinal_temperature,
            use_aux_3class_head=use_aux_3class_head,
            aux_3class_loss_weight=aux_3class_loss_weight,
        )

        logger = TensorBoardLogger(save_dir=fold_dir, name="logs")
        ckpt_cb = ModelCheckpoint(
            monitor="val_r", dirpath=fold_dir,
            filename="best-{epoch:02d}-{val_r:.4f}",
            save_top_k=1, mode="max", save_last=False,
        )
        early_stop = DualMetricEarlyStopping(
            patience=early_stop_patience, min_delta=0.005, verbose=True,
        )
        cbs = [ckpt_cb, early_stop, LearningRateMonitor(logging_interval="step")]
        if use_swa:
            cbs.append(StochasticWeightAveraging(
                swa_lrs=swa_lrs, swa_epoch_start=swa_epoch_start,
                annealing_epochs=5, annealing_strategy="cos",
            ))

        trainer = Trainer(
            max_epochs=num_epochs, accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1, precision="32", logger=logger, callbacks=cbs,
            gradient_clip_val=0.5, gradient_clip_algorithm="norm",
            accumulate_grad_batches=accumulate_grad_batches,
            log_every_n_steps=1, enable_progress_bar=True, enable_model_summary=False,
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        trainer.fit(model, train_loader, val_loader)

        # ---- 提取该 fold 最佳模型的 latent + 阈值优化 ----
        best_path = ckpt_cb.best_model_path
        if best_path and os.path.exists(best_path):
            fold_best_paths.append(best_path)  # ★ 保留供集成推理使用
            best_model = Boltz2AffinityFinetune.load_from_checkpoint(
                best_path, boltz2_checkpoint=checkpoint, output_dir=fold_dir,
            )
        else:
            best_model = model
        best_model.eval()
        best_model = best_model.to("cuda" if torch.cuda.is_available() else "cpu")

        latents_list, classes_list = [], []
        with torch.no_grad():
            for batch in val_loader:
                if batch is None:
                    continue
                target = batch.get("target_affinity", None)
                if target is None:
                    continue
                target = target.to(best_model.device).float().squeeze()
                out = best_model.forward_with_precomputed(batch)
                lat = out.get("affinity_pred_value", None)
                if lat is None:
                    continue
                if lat.dim() == 0:
                    lat = lat.unsqueeze(0)
                if target.dim() == 0:
                    target = target.unsqueeze(0)
                tc = log_ic50_to_class(target, num_classes)
                latents_list.append(lat.cpu().numpy())
                classes_list.append(tc.cpu().numpy())

        if len(latents_list) == 0:
            print(f"  [WARN] Fold {fold_idx+1}: 无有效验证样本，跳过")
            continue

        latents = np.concatenate(latents_list)
        true_classes = np.concatenate(classes_list)

        # ★ 累积到全局列表，供 fold 后统一阈值优化
        all_fold_latents.append(latents)
        all_fold_true_classes.append(true_classes)

        # ---- 阈值优化（★ 统一目标：与 stacked / 集成推理使用同一目标函数）----
        K = num_classes
        # PartA：n_min 改为 per-class 比例（max(3, 0.30*count[c])），min_gap 抬到 0.35
        _fold_unique, _fold_counts = np.unique(true_classes, return_counts=True)
        _fold_count_map = dict(zip(_fold_unique.tolist(), _fold_counts.tolist()))
        fold_n_min = np.array([
            max(3, int(0.30 * _fold_count_map.get(c, 0))) for c in range(K)
        ], dtype=int)
        print(f"  [Fold {fold_idx+1}] n_min(per-class)={fold_n_min.tolist()}, min_gap=0.35")
        fold_thresholds = _optimize_thresholds(
            latents, true_classes, K,
            seed_offset=fold_idx, maxiter=800, popsize=40,
            n_min=fold_n_min, min_gap=0.35,          # ★ PartA: per-class n_min + 更紧间距
        )
        all_fold_thresholds.append(fold_thresholds)

        fold_pred = _latent_to_class(latents, fold_thresholds, K)
        fold_bacc = balanced_accuracy_score(true_classes, fold_pred)
        fold_kappa = cohen_kappa_score(true_classes, fold_pred, weights='quadratic')
        fold_f1 = f1_score(true_classes, fold_pred, average='macro', zero_division=0)
        all_fold_metrics.append({"bacc": fold_bacc, "kappa": fold_kappa, "f1": fold_f1})

        print(f"\n  [Fold {fold_idx+1}] 阈值: {fold_thresholds}")
        print(f"  [Fold {fold_idx+1}] Balanced Acc={fold_bacc:.2%}, Kappa={fold_kappa:.4f}, F1={fold_f1:.4f}")
        for c in range(K):
            m = true_classes == c
            if m.sum() > 0:
                print(f"    类别 {c}: {(fold_pred[m] == c).mean():.2%} ({m.sum()} 样本)")

        del model, best_model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ===== 集成阈值 =====
    if len(all_fold_thresholds) == 0 or len(all_fold_latents) == 0:
        print("[ERROR] 没有有效的 fold 结果")
        return

    K = num_classes

    # ---- 方法 A (diagnostic)：各 fold 阈值的中位数（原方法）----
    stacked_thr = np.stack(all_fold_thresholds, axis=0)  # [n_folds, K-1]
    median_thresholds = np.median(stacked_thr, axis=0)

    # ---- 方法 B (主结果)：★ 堆叠 fold 的 latent + 一次统一阈值优化 ----
    # 每个样本在其 val fold 上都被预测过一次，把它们合并就得到了全数据集的预测 latent。
    stacked_latents = np.concatenate(all_fold_latents, axis=0)
    stacked_true = np.concatenate(all_fold_true_classes, axis=0)

    print(f"\n{'='*60}")
    print(f"  ★ K-Fold Latent 堆叠统一阈值优化")
    print(f"{'='*60}")
    print(f"  堆叠样本数: {len(stacked_latents)}")
    print(f"  Latent 范围: [{stacked_latents.min():.4f}, {stacked_latents.max():.4f}]")
    unique_s, counts_s = np.unique(stacked_true, return_counts=True)
    print(f"  类别分布: { {int(u): int(c) for u, c in zip(unique_s, counts_s)} }")
    # PartA-V2：n_min 改为 per-class 比例 max(8, 0.25*count[c])
    _stk_count_map = {int(u): int(c) for u, c in zip(unique_s, counts_s)}
    stacked_n_min = np.array([
        max(8, int(0.25 * _stk_count_map.get(c, 0))) for c in range(K)
    ], dtype=int)
    print(f"  ★ 阈值优化目标 = 0.55*acc + 0.20*kappa + 0.25*weighted_bacc"
          f" - HardPenalty(BIG=5.0, n_min={stacked_n_min.tolist()}, min_gap=0.4)")

    # ★ 复用统一目标函数（与 fold 内、集成推理保持一致）
    stacked_thresholds = _optimize_thresholds(
        stacked_latents, stacked_true, K,
        seed_offset=0, maxiter=1200, popsize=50,
        n_min=stacked_n_min, min_gap=0.4,             # ★ PartA: per-class n_min
    )

    # 堆叠阈值在全体数据上的指标
    stacked_pred = _latent_to_class(stacked_latents, stacked_thresholds, K)
    stacked_acc = (stacked_pred == stacked_true).mean()
    stacked_bacc = balanced_accuracy_score(stacked_true, stacked_pred)
    stacked_kappa = cohen_kappa_score(stacked_true, stacked_pred, weights='quadratic')
    stacked_f1 = f1_score(stacked_true, stacked_pred, average='macro', zero_division=0)

    print(f"\n  ★ 堆叠统一阈值: {stacked_thresholds}")
    print(f"  ★ 堆叠指标: Acc={stacked_acc:.2%}, Balanced Acc={stacked_bacc:.2%}, "
          f"Kappa={stacked_kappa:.4f}, F1={stacked_f1:.4f}")
    print(f"  ★ 各类别准确率:")
    for c in range(K):
        m = stacked_true == c
        if m.sum() > 0:
            print(f"    类别 {c}: {(stacked_pred[m] == c).mean():.2%} ({int(m.sum())} 样本)")

    # ---- 合并 3 类报告 ----
    merge_map = np.array([0, 0, 1, 1, 2, 2])  # 0+1→低, 2+3→中, 4+5→高
    merged_true = merge_map[stacked_true]
    merged_pred = merge_map[stacked_pred]
    merged_acc = (merged_pred == merged_true).mean()
    merged_bacc = balanced_accuracy_score(merged_true, merged_pred)
    merged_kappa = cohen_kappa_score(merged_true, merged_pred, weights='quadratic')
    merged_f1 = f1_score(merged_true, merged_pred, average='macro', zero_division=0)
    print(f"\n  [MERGED-3CLASS] Acc={merged_acc:.2%}, Balanced Acc={merged_bacc:.2%}, "
          f"Kappa={merged_kappa:.4f}, Macro F1={merged_f1:.4f}")
    class_names_3 = ['低活性(0+1)', '中活性(2+3)', '高活性(4+5)']
    for c in range(3):
        m = merged_true == c
        if m.sum() > 0:
            print(f"    {class_names_3[c]}: {(merged_pred[m] == c).mean():.2%} ({int(m.sum())} 样本)")

    # ---- 两种集成方法对比（诊断）----
    print(f"\n{'='*60}")
    print(f"  ★ K-Fold 集成结果 ({n_folds} folds)")
    print(f"{'='*60}")
    print(f"  各 fold 阈值:")
    for i, th in enumerate(all_fold_thresholds):
        print(f"    Fold {i+1}: {th}")
    print(f"  [方法A] 各 fold 阈值中位数: {median_thresholds}")
    print(f"  [方法B] 堆叠 latent 统一优化阈值: {stacked_thresholds}  ← 推荐")

    mean_bacc = np.mean([m["bacc"] for m in all_fold_metrics])
    mean_kappa = np.mean([m["kappa"] for m in all_fold_metrics])
    mean_f1 = np.mean([m["f1"] for m in all_fold_metrics])
    std_bacc = np.std([m["bacc"] for m in all_fold_metrics])
    print(f"  fold 级平均 Balanced Acc: {mean_bacc:.2%} ± {std_bacc:.2%}")
    print(f"  fold 级平均 Kappa: {mean_kappa:.4f}, 平均 F1: {mean_f1:.4f}")

    # 保存集成报告
    report_path = os.path.join(output_dir, "kfold_ensemble_report.txt")
    with open(report_path, "w") as f:
        f.write(f"K-Fold 交叉验证集成报告 (n_folds={n_folds})\n")
        f.write(f"{'='*50}\n\n")
        for i, (th, met) in enumerate(zip(all_fold_thresholds, all_fold_metrics)):
            f.write(f"Fold {i+1}: thresholds={th}\n")
            f.write(f"  Balanced Acc={met['bacc']:.4f}, Kappa={met['kappa']:.4f}, F1={met['f1']:.4f}\n")
        f.write(f"\n[方法A] 各 fold 阈值中位数: {median_thresholds}\n")
        f.write(f"[方法B] 堆叠 latent 统一优化阈值: {stacked_thresholds}\n")
        f.write(f"\n-- 方法B 整体指标（主结果） --\n")
        f.write(f"Acc={stacked_acc:.4f}, Balanced Acc={stacked_bacc:.4f}, "
                f"Kappa={stacked_kappa:.4f}, F1={stacked_f1:.4f}\n")
        f.write(f"3分类合并: Acc={merged_acc:.4f}, Balanced Acc={merged_bacc:.4f}, "
                f"Kappa={merged_kappa:.4f}, F1={merged_f1:.4f}\n")
        f.write(f"\nfold 级平均 Balanced Acc: {mean_bacc:.4f} ± {std_bacc:.4f}\n")
        f.write(f"fold 级平均 Kappa: {mean_kappa:.4f}, 平均 F1: {mean_f1:.4f}\n")

    # ★ 主集成阈值采用方法 B（堆叠 latent 统一优化）
    np.save(os.path.join(output_dir, "ensemble_thresholds.npy"), stacked_thresholds)
    np.save(os.path.join(output_dir, "ensemble_thresholds_median.npy"), median_thresholds)
    # 保存堆叠 latent / 真实类别以便后续分析
    np.savez(os.path.join(output_dir, "kfold_stacked_predictions.npz"),
             latents=stacked_latents, true_classes=stacked_true,
             pred_classes=stacked_pred, thresholds=stacked_thresholds)
    # ★ 保存 fold best ckpt 路径列表，供单独的集成推理脚本使用
    with open(os.path.join(output_dir, "fold_best_paths.txt"), "w") as f:
        for p in fold_best_paths:
            f.write(p + "\n")
    print(f"\n  报告已保存: {report_path}")
    print(f"  主集成阈值（堆叠法）: {os.path.join(output_dir, 'ensemble_thresholds.npy')}")
    print(f"  中位数阈值（诊断用）: {os.path.join(output_dir, 'ensemble_thresholds_median.npy')}")
    print(f"  Fold best ckpts: {os.path.join(output_dir, 'fold_best_paths.txt')}")

    # =================================================================
    # ★★ K-Fold 真集成推理：在外测集上跑 K 个模型 latent 平均
    # =================================================================
    if ext_test_embeddings_dir and ext_test_labels_file and len(fold_best_paths) >= 2:
        # -----------------------------------------------------------------
        # (A) Held-out 子集（无泄漏，方案1 诚实指标）
        # -----------------------------------------------------------------
        if ext_held_out is not None:
            print(f"\n{'='*60}")
            print(f"  ★★ K-Fold 集成推理 — Held-out 50% (无泄漏)")
            print(f"{'='*60}")
            try:
                hold_loader = DataLoader(
                    ext_held_out, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, collate_fn=collate_variable_length,
                    pin_memory=False, persistent_workers=False,
                )
                kfold_ensemble_inference(
                    fold_best_paths=fold_best_paths,
                    checkpoint=checkpoint,
                    data_loader=hold_loader,
                    thresholds=stacked_thresholds,
                    num_classes=num_classes,
                    output_dir=output_dir,
                    report_name="kfold_ensemble_heldout_test.txt",
                    latent_to_class=_latent_to_class,
                    per_fold_thresholds=all_fold_thresholds,
                )
            except Exception as e:
                print(f"  [WARN] held-out 集成推理失败: {e}")

        # -----------------------------------------------------------------
        # (B) 全外测（若 mixed_training 开启则 50% 已见过，有泄漏，仅供参考）
        # -----------------------------------------------------------------
        print(f"\n{'='*60}")
        _leaky_tag = "（有泄漏，仅参考）" if ext_mix_train is not None else "（无混入训练）"
        print(f"  ★★ K-Fold 集成推理 — 全外测 {_leaky_tag}")
        print(f"{'='*60}")
        try:
            ext_dataset = PrecomputedAffinityDataset(
                embeddings_dir=ext_test_embeddings_dir,
                target_dir=ext_test_target_dir or ext_test_embeddings_dir,
                labels_file=ext_test_labels_file, require_labels=True, verbose=False,
                use_pp_quality_features=use_pp_quality_features,
            )
            if len(ext_dataset) == 0:
                print(f"  [WARN] 外部测试集为空，跳过集成推理")
            else:
                ext_loader = DataLoader(
                    ext_dataset, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, collate_fn=collate_variable_length,
                    pin_memory=False, persistent_workers=False,
                )
                kfold_ensemble_inference(
                    fold_best_paths=fold_best_paths,
                    checkpoint=checkpoint,
                    data_loader=ext_loader,
                    thresholds=stacked_thresholds,
                    num_classes=num_classes,
                    output_dir=output_dir,
                    report_name="kfold_ensemble_external_test.txt",
                    latent_to_class=_latent_to_class,
                    per_fold_thresholds=all_fold_thresholds,
                )
        except Exception as e:
            print(f"  [WARN] 集成推理失败: {e}")

    print(f"\n[INFO] K-Fold 全部完成！")


# =====================================================================
# ★ K-Fold 真集成推理（方案 A：Per-fold 阈值 + 软投票，规避 latent 平均的尺度压缩）
# =====================================================================
def kfold_ensemble_inference(
    fold_best_paths,
    checkpoint,
    data_loader,
    thresholds,
    num_classes,
    output_dir,
    report_name="kfold_ensemble_inference.txt",
    latent_to_class=None,
    per_fold_thresholds=None,
):
    """K-Fold 集成推理（方案 A）：每个 fold 用自己的阈值切类，再对 K 份离散预测做软投票。

    为什么不直接 latent 平均：单模型 val latent 的波动范围是原始尺度，
    而 K 份独立模型 latent 的平均会系统性压缩方差（sqrt(K) 左右），
    让原来在 OOF 上优化的阈值失配（外测看到的 latent 极值够不到最外层阈值）。
    方案 A 在每个 fold 自己的刻度域里做切类，彻底规避这个错位。

    参数:
        thresholds: 退化后备阈值（当 per_fold_thresholds 为空且 fold_X/optimized_thresholds.npy
                    不存在时才使用）。也用于诊断用的 latent-average 基线。
        per_fold_thresholds: list[np.ndarray] 长度等于 fold 数；优先级最高。
                             若为 None 则尝试从每个 ckpt 同目录下的 optimized_thresholds.npy 加载。
    """
    from sklearn.metrics import (
        balanced_accuracy_score, cohen_kappa_score, f1_score,
        confusion_matrix, classification_report,
    )

    K = num_classes
    if latent_to_class is None:
        def latent_to_class(lat, th_desc, K_):
            cls = np.zeros(len(lat), dtype=int)
            for i, th in enumerate(th_desc):
                cls[lat <= th] = i + 1
            return cls

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- 解析每个 fold 要用的阈值 ----
    def _resolve_fold_thr(fold_idx, ckpt_path):
        if per_fold_thresholds is not None and fold_idx < len(per_fold_thresholds):
            thr = per_fold_thresholds[fold_idx]
            if thr is not None:
                return np.asarray(thr), "override"
        fold_dir = os.path.dirname(ckpt_path)
        thr_path = os.path.join(fold_dir, "optimized_thresholds.npy")
        if os.path.exists(thr_path):
            try:
                return np.load(thr_path), f"fold_dir({thr_path})"
            except Exception:
                pass
        return np.asarray(thresholds), "fallback(stacked)"

    # ---- 第一遍：缓存 batch + 真实类别 ----
    cached_batches = []
    true_classes_list = []
    for batch in data_loader:
        if batch is None:
            continue
        target = batch.get("target_affinity", None)
        if target is None:
            continue
        target_t = target.float().squeeze()
        if target_t.dim() == 0:
            target_t = target_t.unsqueeze(0)
        tc = log_ic50_to_class(target_t, num_classes)
        cached_batches.append(batch)
        true_classes_list.append(tc.cpu().numpy())

    if len(cached_batches) == 0:
        print(f"  [WARN] 集成推理: 无有效样本")
        return {_is_dummy: True}

    true_classes = np.concatenate(true_classes_list)
    n_samples = len(true_classes)
    print(f"  样本数: {n_samples}, 模型数: {len(fold_best_paths)}")

    # ---- 第二遍：每个模型分别预测 latent；同时用自己的阈值切类 ----
    per_model_latents = []       # [n_models, n_samples]
    per_model_preds = []         # [n_models, n_samples]
    per_model_thresholds = []    # [n_models, K-1]
    per_model_sources = []       # 记录阈值来源（诊断）

    for m_idx, ckpt_path in enumerate(fold_best_paths):
        if not os.path.exists(ckpt_path):
            print(f"  [WARN] 模型 {m_idx+1} ckpt 不存在: {ckpt_path}")
            continue
        try:
            model = Boltz2AffinityFinetune.load_from_checkpoint(
                ckpt_path, boltz2_checkpoint=checkpoint, output_dir=output_dir,
            )
        except Exception as e:
            print(f"  [WARN] 模型 {m_idx+1} 加载失败: {e}")
            continue
        model.eval()
        model = model.to(device)

        latents_this = []
        with torch.no_grad():
            for batch in cached_batches:
                batch_dev = {}
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch_dev[k] = v.to(device)
                    else:
                        batch_dev[k] = v
                out = model.forward_with_precomputed(batch_dev)
                lat = out.get("affinity_pred_value", None)
                if lat is None:
                    continue
                if lat.dim() == 0:
                    lat = lat.unsqueeze(0)
                latents_this.append(lat.cpu().numpy())

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if len(latents_this) == 0:
            print(f"  [WARN] 模型 {m_idx+1} 无输出")
            continue
        latents_this = np.concatenate(latents_this)
        if len(latents_this) != n_samples:
            print(f"  [WARN] 模型 {m_idx+1} 样本数不匹配 ({len(latents_this)} vs {n_samples})，跳过")
            continue

        fold_thr, src = _resolve_fold_thr(m_idx, ckpt_path)
        preds_this = latent_to_class(latents_this, fold_thr, K)

        per_model_latents.append(latents_this)
        per_model_preds.append(preds_this)
        per_model_thresholds.append(fold_thr)
        per_model_sources.append(src)

        print(f"  ✓ 模型 {m_idx+1}/{len(fold_best_paths)} 预测完成 "
              f"(latent [{latents_this.min():.3f},{latents_this.max():.3f}], "
              f"阈值来源={src})")

    M = len(per_model_preds)
    if M == 0:
        print(f"  [ERROR] 无可用模型")
        return None

    per_model_preds_arr = np.stack(per_model_preds, axis=0)  # [M, N]
    per_model_latents_arr = np.stack(per_model_latents, axis=0)

    # ---- 主结果：软投票（one-hot 平均 → argmax） ----
    onehot = np.zeros((M, n_samples, K), dtype=np.float32)
    for mi in range(M):
        onehot[mi, np.arange(n_samples), per_model_preds_arr[mi]] = 1.0
    soft_probs = onehot.mean(axis=0)               # [N, K]
    soft_pred = soft_probs.argmax(axis=1)
    soft_conf = soft_probs.max(axis=1)             # 置信度（被多少比例的 fold 投中）

    # ---- 辅助 1：序数均值（类别索引平均再四舍五入，带序数结构） ----
    ord_mean_pred = np.clip(
        np.round(per_model_preds_arr.mean(axis=0)).astype(int), 0, K - 1
    )

    # ---- 辅助 2：legacy latent-average（保留作为尺度错位的对照诊断） ----
    legacy_latent = per_model_latents_arr.mean(axis=0)
    legacy_pred = latent_to_class(legacy_latent, thresholds, K)

    def _metrics(pred):
        acc = (pred == true_classes).mean()
        bacc = balanced_accuracy_score(true_classes, pred)
        kappa = cohen_kappa_score(true_classes, pred, weights='quadratic')
        f1 = f1_score(true_classes, pred, average='macro', zero_division=0)
        return acc, bacc, kappa, f1

    soft_acc, soft_bacc, soft_kappa, soft_f1 = _metrics(soft_pred)
    ord_acc,  ord_bacc,  ord_kappa,  ord_f1  = _metrics(ord_mean_pred)
    leg_acc,  leg_bacc,  leg_kappa,  leg_f1  = _metrics(legacy_pred)

    print(f"\n  ★★ 方案 A 集成结果（{M} 个模型，per-fold 阈值 + 软投票）:")
    print(f"     [Soft-Vote]  Acc={soft_acc:.2%}, Balanced Acc={soft_bacc:.2%}, "
          f"Kappa={soft_kappa:.4f}, F1={soft_f1:.4f}")
    print(f"     [OrdMean ]  Acc={ord_acc:.2%}, Balanced Acc={ord_bacc:.2%}, "
          f"Kappa={ord_kappa:.4f}, F1={ord_f1:.4f}")
    print(f"     [Legacy  ]  Acc={leg_acc:.2%}, Balanced Acc={leg_bacc:.2%}, "
          f"Kappa={leg_kappa:.4f}, F1={leg_f1:.4f}  (latent-avg, 尺度错位对照)")

    print(f"\n  各类别准确率（Soft-Vote）:")
    for c in range(K):
        m = true_classes == c
        if m.sum() > 0:
            print(f"    类别 {c}: {(soft_pred[m] == c).mean():.2%} ({int(m.sum())} 样本)")

    # ---- 3 分类合并视角 ----
    merge_map = np.array([0, 0, 1, 1, 2, 2])[:K] if K == 6 else None
    merged_block = ""
    if merge_map is not None:
        merged_true = merge_map[true_classes]
        MERGE_NAMES = {0: "低活性(0+1)", 1: "中活性(2+3)", 2: "高活性(4+5)"}
        def _mblk(pred, tag):
            mp = merge_map[pred]
            m_acc = (mp == merged_true).mean()
            m_bacc = balanced_accuracy_score(merged_true, mp)
            m_kappa = cohen_kappa_score(merged_true, mp, weights='quadratic')
            m_f1 = f1_score(merged_true, mp, average='macro', zero_division=0)
            print(f"  [MERGED-3CLASS | {tag}] Acc={m_acc:.2%}, Balanced Acc={m_bacc:.2%}, "
                  f"Kappa={m_kappa:.4f}, F1={m_f1:.4f}")
            per_class_console = []
            per_class_report = []
            for cc in range(3):
                mask = merged_true == cc
                if int(mask.sum()) == 0:
                    continue
                rec = float((mp[mask] == cc).mean())
                pred_mask = mp == cc
                prec = float((merged_true[pred_mask] == cc).mean()) if int(pred_mask.sum()) > 0 else 0.0
                per_class_console.append(
                    f"    {MERGE_NAMES[cc]}: Recall={rec:.2%} Precision={prec:.2%} "
                    f"(真实 {int(mask.sum())} / 预测 {int(pred_mask.sum())})"
                )
                per_class_report.append(
                    f"  {MERGE_NAMES[cc]}: Recall={rec:.4f} Precision={prec:.4f} "
                    f"(真实 {int(mask.sum())} / 预测 {int(pred_mask.sum())})"
                )
            for ln in per_class_console:
                print(ln)
            block = (f"\n[3 分类合并 | {tag}]\n"
                     f"  Acc={m_acc:.4f}, Balanced Acc={m_bacc:.4f}, "
                     f"Kappa={m_kappa:.4f}, F1={m_f1:.4f}\n")
            for ln in per_class_report:
                block += ln + "\n"
            return block
        merged_block += _mblk(soft_pred,     "Soft-Vote")
        merged_block += _mblk(ord_mean_pred, "OrdMean")
        merged_block += _mblk(legacy_pred,   "Legacy-LatentAvg")

    # ---- 每个 fold 单独看外测指标（诊断 per-fold 质量） ----
    per_fold_diag = []
    for mi in range(M):
        p = per_model_preds_arr[mi]
        a, b, k, f = _metrics(p)
        per_fold_diag.append((a, b, k, f))
        print(f"  · Fold {mi+1} 独立预测: Acc={a:.2%} BAcc={b:.2%} Kappa={k:.4f} "
              f"F1={f:.4f} 来源={per_model_sources[mi]}")

    # ---- 保存报告 ----
    report_path = os.path.join(output_dir, report_name)
    with open(report_path, "w") as f:
        f.write(f"K-Fold 真集成推理报告（方案 A：Per-fold 阈值 + 软投票）\n{'='*50}\n")
        f.write(f"模型数: {M}\n样本数: {n_samples}\n")
        f.write(f"Fallback 阈值（仅 Legacy 基线使用）: {np.asarray(thresholds)}\n\n")
        f.write(f"-- 主结果 (Soft-Vote) --\n")
        f.write(f"Acc={soft_acc:.4f}, Balanced Acc={soft_bacc:.4f}, "
                f"Kappa={soft_kappa:.4f}, F1={soft_f1:.4f}\n")
        for c in range(K):
            m = true_classes == c
            if m.sum() > 0:
                f.write(f"  类别 {c}: {(soft_pred[m] == c).mean():.4f} ({int(m.sum())} 样本)\n")
        f.write(f"\n-- 辅助：Ordinal-Mean --\n")
        f.write(f"Acc={ord_acc:.4f}, Balanced Acc={ord_bacc:.4f}, "
                f"Kappa={ord_kappa:.4f}, F1={ord_f1:.4f}\n")
        f.write(f"\n-- 对照基线：Legacy Latent-Average (尺度错位示例) --\n")
        f.write(f"Acc={leg_acc:.4f}, Balanced Acc={leg_bacc:.4f}, "
                f"Kappa={leg_kappa:.4f}, F1={leg_f1:.4f}\n")
        f.write(merged_block)
        f.write(f"\n-- Per-fold 单模型外测指标 --\n")
        for mi, (a, b, k, fsc) in enumerate(per_fold_diag):
            f.write(f"  Fold {mi+1}: Acc={a:.4f} BAcc={b:.4f} Kappa={k:.4f} F1={fsc:.4f}  "
                    f"thr={per_model_thresholds[mi]}  src={per_model_sources[mi]}\n")
        f.write(f"\n-- 分类报告（Soft-Vote） --\n")
        try:
            f.write(classification_report(true_classes, soft_pred, zero_division=0))
            f.write(f"\n-- 混淆矩阵（Soft-Vote） --\n")
            f.write(str(confusion_matrix(true_classes, soft_pred)))
            f.write("\n")
        except Exception:
            pass

    np.savez(
        os.path.join(output_dir, report_name.replace(".txt", "_predictions.npz")),
        true_classes=true_classes,
        soft_pred=soft_pred,
        ord_mean_pred=ord_mean_pred,
        legacy_pred=legacy_pred,
        soft_probs=soft_probs,
        soft_conf=soft_conf,
        per_model_preds=per_model_preds_arr,
        per_model_latents=per_model_latents_arr,
        per_model_thresholds=np.stack(per_model_thresholds, axis=0),
        fallback_thresholds=np.asarray(thresholds),
    )
    print(f"  报告已保存: {report_path}")
    return {"acc": soft_acc, "bacc": soft_bacc, "kappa": soft_kappa, "f1": soft_f1}


# =====================================================================
# 主训练函数
# =====================================================================
def _collect_latents_and_true_classes(model, dataloader):
    latents = []
    true_classes = []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                continue
            batch_dev = {}
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch_dev[k] = v.to(model.device)
                else:
                    batch_dev[k] = v
            out = model(batch_dev)
            pred = out.get("affinity_pred_value", None)
            target = batch_dev.get("target_affinity", None)
            if pred is None or target is None:
                continue
            pred_np = pred.detach().float().view(-1).cpu().numpy()
            tgt_np = target.detach().float().view(-1).cpu().numpy()
            latents.extend(pred_np.tolist())
            true_classes.extend([_scalar_log_ic50_to_class_value(x) for x in tgt_np])
    if len(latents) == 0:
        return None, None
    return np.asarray(latents, dtype=float), np.asarray(true_classes, dtype=int)


def _collect_latents_true_classes_and_targets(model, dataloader):
    latents = []
    true_classes = []
    primary_targets = []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                continue
            batch_dev = {}
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch_dev[k] = v.to(model.device)
                else:
                    batch_dev[k] = v
            out = model(batch_dev)
            pred = out.get("affinity_pred_value", None)
            target = batch_dev.get("target_affinity", None)
            pt = batch_dev.get("primary_target", None)
            if pred is None or target is None:
                continue
            pred_np = pred.detach().float().view(-1).cpu().numpy()
            tgt_np = target.detach().float().view(-1).cpu().numpy()
            if isinstance(pt, list):
                pt_list = [str(x).strip() for x in pt]
            elif pt is None:
                pt_list = [""] * len(pred_np)
            else:
                pt_list = [str(pt).strip()] * len(pred_np)
            latents.extend(pred_np.tolist())
            true_classes.extend([_scalar_log_ic50_to_class_value(x) for x in tgt_np])
            primary_targets.extend(pt_list[:len(pred_np)])
    if len(latents) == 0:
        return None, None, None
    return (
        np.asarray(latents, dtype=float),
        np.asarray(true_classes, dtype=int),
        np.asarray(primary_targets, dtype=object),
    )


def _calibrate_external_thresholds_from_adapt(model, adapt_loader, output_dir: str):
    latents, true_classes = _collect_latents_and_true_classes(model, adapt_loader)
    if latents is None or true_classes is None or len(latents) < 10:
        print("[EXT-CAL] adapt 样本过少，跳过 external 专用阈值学习")
        return None
    print(f"[EXT-CAL] 使用 adapt 子集学习 external 专用阈值: n={len(latents)}")
    opt_th = model._optimize_thresholds(latents, true_classes)
    if opt_th is None:
        print("[EXT-CAL] external 专用阈值学习失败")
        return None

    opt_th = np.asarray(opt_th, dtype=float)
    base_th = None
    try:
        if hasattr(model, "_load_saved_thresholds"):
            base_th = model._load_saved_thresholds()
    except Exception as e:
        print(f"[EXT-CAL] load internal baseline thresholds failed: {e}")
        base_th = None
    if base_th is None:
        try:
            if getattr(model, "ordinal_head", None) is not None:
                base_th = model.ordinal_head.get_ordered_thresholds().detach().cpu().numpy()
        except Exception as e:
            print(f"[EXT-CAL] load learned thresholds fallback failed: {e}")
            base_th = None

    final_th = opt_th
    if base_th is not None and len(base_th) == len(opt_th):
        base_th = np.asarray(base_th, dtype=float)
        n_adapt = int(len(latents))
        blend_alpha = 0.90 if n_adapt < 40 else 0.85
        max_shift = 0.18 if n_adapt < 40 else 0.25
        delta = opt_th - base_th
        corrected = base_th + np.clip((1.0 - blend_alpha) * delta, -max_shift, max_shift)
        corrected = np.sort(np.asarray(corrected, dtype=float))[::-1]
        if hasattr(model, "_stabilize_thresholds_np"):
            corrected = model._stabilize_thresholds_np(corrected, latents=latents)
        final_th = corrected
        print(f"[EXT-CAL] baseline thresholds: {base_th}")
        print(f"[EXT-CAL] adapt-only thresholds: {opt_th}")
        print(f"[EXT-CAL] blended thresholds: {final_th} (alpha={blend_alpha:.2f}, max_shift={max_shift:.2f}, n_adapt={n_adapt})")

    ext_th_path = os.path.join(output_dir, "external_optimized_thresholds.npy")
    np.save(ext_th_path, np.asarray(final_th, dtype=float))
    print(f"[EXT-CAL] external 专用阈值已保存: {ext_th_path}")
    target_specific_thresholds = {}
    target_specific_targets = getattr(model, "target_specific_3class_targets", []) or []
    min_samples = int(getattr(model, "target_specific_3class_min_samples", 6))
    if target_specific_targets:
        lat_all, cls_all, pt_all = _collect_latents_true_classes_and_targets(model, adapt_loader)
        if lat_all is not None and cls_all is not None and pt_all is not None:
            for target_name in target_specific_targets:
                mask = (pt_all == target_name)
                n_target = int(mask.sum())
                if n_target < min_samples:
                    print(f"[EXT-CAL-3CLASS][{target_name}] 样本过少: n={n_target} < {min_samples}, 跳过")
                    continue
                merged_true = np.clip(cls_all[mask] // 2, 0, 2)
                if len(np.unique(merged_true)) < 2:
                    print(f"[EXT-CAL-3CLASS][{target_name}] 合并3类唯一类别不足，跳过")
                    continue
                try:
                    middle_boost = 0.0
                    middle_targets = set(getattr(model, "target_specific_middle_recall_targets", []) or [])
                    if target_name in middle_targets:
                        middle_boost = float(getattr(model, "target_specific_middle_recall_weight", 0.0))
                    th3, metrics3 = model._optimize_merged_3class(
                        lat_all[mask],
                        cls_all[mask],
                        middle_recall_boost=middle_boost,
                    )
                    if th3 is None or metrics3 is None:
                        print(f"[EXT-CAL-3CLASS][{target_name}] 阈值学习失败")
                        continue
                    target_specific_thresholds[str(target_name)] = np.asarray(th3, dtype=float).tolist()
                    print(
                        f"[EXT-CAL-3CLASS][{target_name}] n={n_target}, "
                        f"Acc={metrics3['acc']:.2%}, BAcc={metrics3['bacc']:.2%}, th={np.asarray(th3)}"
                    )
                except Exception as e:
                    print(f"[EXT-CAL-3CLASS][{target_name}] 失败: {e}")
        if target_specific_thresholds:
            model._target_specific_merged3_thresholds = {
                k: np.asarray(v, dtype=float) for k, v in target_specific_thresholds.items()
            }
            out_json = os.path.join(output_dir, "external_target_specific_3class_thresholds.json")
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(target_specific_thresholds, f, indent=2, ensure_ascii=False)
            print(f"[EXT-CAL-3CLASS] 靶点定向3类阈值已保存: {out_json}")
    return np.asarray(final_th, dtype=float)


def train_affinity_model(
    embeddings_dir: str,
    target_dir: str,
    labels_file: str,
    checkpoint: str,
    output_dir: str,
    num_epochs: int = 10,
    learning_rate: float = 5e-4,
    batch_size: int = 1,
    train_split: float = 0.7,
    val_split: float = 0.2,
    test_split: float = 0.1,
    num_workers: int = 1,
    seed: int = 349,
    accumulate_grad_batches: int = 16,
    bottleneck_dim: int = 64,                  # ★ 回退正则: 32 → 64
    dropout: float = 0.25,                     # ★ 回退正则: 0.2 → 0.25 (轻微提升以匹配更大容量)
    early_stop_patience: int = 25,
    attention_output_dim: int = 48,
    attention_num_heads: int = 4,
    use_self_attention: bool = True,
    use_pair_decomposition: bool = True,
    use_iptm: bool = True,
    pair_branch_mode: str = "all",
    pair_branch_pp_residual_weight: float = 1.0,
    use_interface_pl_pooling: bool = False,
    ext_test_embeddings_dir: str = None,
    ext_test_target_dir: str = None,
    ext_test_labels_file: str = None,
    ext_adapt_ids_file: str = None,
    ext_holdout_ids_file: str = None,
    enable_mixed_training: bool = False,
    ext_train_ratio: float = 0.5,
    use_ordinal_regression: bool = False,
    num_classes: int = 6,
    class_weights: str = None,
    target_class_priors: str = None,              # ★ Label-shift: 目标分布 "c0,c1,c2,c3,c4,c5"
    label_shift_only: bool = False,                # ★ True 则自动关掉现有的 sampler/auto_class_weights
    label_shift_floor: float = 0.1,                # ★ 最小权重 clip
    label_shift_ceil: float = 5.0,                 # ★ 最大权重 clip
    label_shift_alpha: float = 1.0,                # ★ 钝化指数 (1.0=原样, 0.5=sqrt 钝化)
    use_focal_loss: bool = True,
    focal_loss_gamma: float = 1.5,
    distance_penalty: float = 0.5,
    auto_class_weights: bool = True,
    class_weight_power: float = 1.0,
    min_threshold_gap: float = 0.6,
    use_stratified_split: bool = True,
    use_predefined_split: bool = True,
    # ===== 新增参数 =====
    use_class_balanced_sampler: bool = True,   # ★ 是否使用类别平衡采样
    sampler_power: float = 0.5,                # ★ 采样权重指数 (0.5=sqrt)
    sampler_min_weight_ratio: float = 0.3,     # ★ 大类最低权重比例
    use_multi_task_loss: bool = True,          # ★ 多任务联合损失
    regression_loss_weight: float = 0.30,      # ★ 回归权重 (方案2: 回归优先，提高 stage2 回归权重)
    ranking_loss_weight: float = 0.10,         # ★ 排序权重 (方案2: 同步提高)
    ranking_margin: float = 0.5,               # ★ 排序 margin
    threshold_reg_weight: float = 0.01,        # ★ 阈值正则权重
    threshold_min_gap: float = 0.8,            # ★ 阈值最小间距（防止类别区间坍塌）
    label_smoothing: float = 0.1,              # ★ 标签平滑
    label_smoothing_tau: float = 1.0,          # ★ 距离衰减温度
    use_single_rep_fusion: bool = True,        # ★ s_inputs 融合
    single_rep_dim: int = 384,                 # ★ s_inputs 维度
    cosine_T_max: int = 20,                    # ★ CosineAnnealing 周期
    cosine_eta_min: float = 1e-6,              # ★ 最小学习率
    weight_decay: float = 0.015,               # ★ 回退正则: 0.03 → 0.015
    # ★ 方案1: 两阶段训练
    stage1_epochs: int = 30,                   # ★ 回退正则: 20 → 30 (更长 stage1 预热回归)
    stage1_regression_weight: float = 0.5,
    stage1_ranking_weight: float = 0.20,
    # ★ 方案3: 按类自适应 Focal gamma
    use_adaptive_focal_gamma: bool = True,
    use_pp_quality_features: bool = False,
    pp_feature_proj_dim: int = 16,
    use_pp_quality_aux_head: bool = False,
    pp_quality_aux_loss_weight: float = 0.0,
    # ★ K-Fold 交叉验证 + 阈值集成
    use_kfold: bool = False,
    n_folds: int = 5,
    # ★ 方案5: SWA 权重平均
    use_swa: bool = True,
    swa_epoch_start: float = 0.75,            # 0.75 = 75% 训练后开始
    swa_lrs: float = 1e-5,
    # ★ PartB: 类间 margin loss + 类内方差软惩罚
    inter_class_margin: float = 0.0,
    margin_loss_weight: float = 0.0,
    intra_class_var_weight: float = 0.0,
    use_ema_class_centers: bool = False,
    ema_center_momentum: float = 0.90,
    center_pull_weight: float = 0.0,
    class_anchor_weight: float = 0.0,
    freeze_latent_affine: bool = False,
    freeze_ordinal_temperature: bool = False,
    freeze_affinity_backbone: bool = False,
    partial_unfreeze_adapters: bool = False,
    stage2_head_only_ckpt: str = None,
    eval_only_ckpt: str = None,
    use_aux_3class_head: bool = False,
    aux_3class_loss_weight: float = 0.0,
    exclude_primary_targets: str = None,
    use_target_conditioning_head: bool = False,
    target_condition_dim: int = 8,
    target_boost_targets: str = None,
    target_boost_weight: float = 1.0,
    target_middle_boost_targets: str = None,
    target_middle_boost_weight: float = 1.0,
    target_specific_3class_targets: str = None,
    target_specific_3class_min_samples: int = 6,
    target_specific_middle_recall_targets: str = None,
    target_specific_middle_recall_weight: float = 0.0,
    use_target_low_nonlow_branch: bool = False,
    target_low_nonlow_targets: str = None,
    target_low_nonlow_loss_weight: float = 0.0,
    use_target_high_nonhigh_branch: bool = False,
    target_high_nonhigh_targets: str = None,
    target_high_nonhigh_loss_weight: float = 0.0,
    target_high_nonhigh_force_threshold: float = 0.80,
    use_target_mid_low_branch: bool = False,
    target_mid_low_targets: str = None,
    target_mid_low_loss_weight: float = 0.0,
    use_target_stratified_sampler: bool = False,
    gspt1_low_sampler_boost: float = 2.0,
    gspt1_low_strong_pocket_sampler_boost: float = 1.0,
    gspt1_high_sampler_boost: float = 1.2,
    ikzf1_high_sampler_boost: float = 1.8,
    ikzf1_mid_sampler_boost: float = 1.2,
    use_targetwise_ranking: bool = False,
    ranking_targets: str = None,
    gspt1_ranking_weight: float = 0.10,
    ikzf1_ranking_weight: float = 0.10,
    disable_validation_rethreshold: bool = False,
    disable_posthoc_threshold_optimization: bool = False,
    stage2_monitor_merged3_primary: bool = False,
    # ★ 消融项 (1)(2)
    use_2d_aux: bool = False,
    use_rich_2d: bool = False,
    fp_2d_dim: int = 2048,
    fp_aux_dim: int = 64,
    two_dim_gate_init: float = -10.0,
    two_dim_pretrained_ckpt: str = None,
    two_dim_freeze_encoder: bool = True,
    two_dim_residual_init_std: float = 0.0,
    # ★ 热力学 ΔG 辅助分支
    use_thermo_aux: bool = False,
    thermo_aux_dim: int = 32,
    thermo_gate_init: float = -10.0,
    thermo_residual_init_std: float = 0.0,
    thermo_isolated_train: bool = False,
    thermo_branch_lr: float = 1e-3,
    thermo_feature_file: str = None,
    use_target_conditional_thresholds: bool = False,
    latent_mixup_prob: float = 0.0,
    latent_mixup_alpha: float = 0.4,
    latent_mixup_mid_only: bool = True,
    latent_mixup_lowmid_boundary: bool = False,
    latent_mixup_midhigh_boundary: bool = False,
    latent_mixup_loss_weight: float = 0.5,
    evaluate_test: bool = True,
    require_complete_dataset: bool = False,
    posttrain_eval_test_results_root: str = None,
    posttrain_eval_test1_results_root: str = None,
    posttrain_eval_excel: str = None,
):
    seed_everything(seed)
    torch.autograd.set_detect_anomaly(False)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    # ===== 加载数据集 =====
    dataset_target_vocab = _collect_primary_target_vocab(labels_file, ext_test_labels_file)
    dataset = PrecomputedAffinityDataset(
        embeddings_dir=embeddings_dir,
        target_dir=target_dir,
        labels_file=labels_file,
        require_labels=True,
        verbose=True,
        use_pp_quality_features=use_pp_quality_features,
        use_2d_features=use_2d_aux,
        use_thermo_features=use_thermo_aux,
        thermo_feature_file=thermo_feature_file,
        primary_target_vocab=dataset_target_vocab if use_2d_aux else None,
        rich_2d=use_rich_2d,
    )
    if len(dataset) == 0:
        raise RuntimeError("No samples found in dataset.")

    # 富化学表征启用时，2D 分支输入维度跟随 dataset 实际维度（Morgan+MACCS+理化）
    if use_rich_2d:
        assert dataset.fp_size == rich_fp_dim(), f"富表征维度不一致: {dataset.fp_size} != {rich_fp_dim()}"
        fp_2d_dim = dataset.fp_size

    if require_complete_dataset:
        actual_ids = [_normalize_id(rid) for rid in dataset.record_ids]
        expected_ids = set(dataset.labels)
        if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != expected_ids:
            raise RuntimeError(f"Prepared dataset changed or contains invalid arrays: missing={sorted(expected_ids-set(actual_ids))}, extra={sorted(set(actual_ids)-expected_ids)}")
        if ext_test_embeddings_dir or enable_mixed_training or exclude_primary_targets:
            raise ValueError("Unified dataset must not use external data, mixed training or target exclusions")
        if not use_predefined_split or any(dataset.predefined_splits.get(rid) not in {'train','val','test'} for rid in actual_ids):
            raise ValueError("Unified dataset requires a complete fixed CSV split")
    print(f"[INFO] 总数据集大小: {len(dataset)}")
    if hasattr(dataset, 'labels') and len(dataset.labels) > 0:
        lv = list(dataset.labels.values())
        print(f"[INFO] 标签统计: mean={np.mean(lv):.4f}, std={np.std(lv):.4f}, "
              f"range=[{np.min(lv):.4f}, {np.max(lv):.4f}]")

    total_size = len(dataset)
    excluded_primary_targets = _parse_excluded_primary_targets(exclude_primary_targets)
    parsed_target_boost_targets = sorted(_parse_excluded_primary_targets(target_boost_targets))
    parsed_target_middle_boost_targets = sorted(_parse_excluded_primary_targets(target_middle_boost_targets))
    parsed_target_specific_3class_targets = sorted(_parse_excluded_primary_targets(target_specific_3class_targets))
    parsed_target_specific_middle_recall_targets = sorted(_parse_excluded_primary_targets(target_specific_middle_recall_targets))
    parsed_target_low_nonlow_targets = sorted(_parse_excluded_primary_targets(target_low_nonlow_targets))
    parsed_target_high_nonhigh_targets = sorted(_parse_excluded_primary_targets(target_high_nonhigh_targets))
    parsed_target_mid_low_targets = sorted(_parse_excluded_primary_targets(target_mid_low_targets))
    parsed_ranking_targets = sorted(_parse_excluded_primary_targets(ranking_targets))
    primary_target_vocab = _collect_primary_target_vocab(labels_file, ext_test_labels_file)
    if use_target_conditioning_head:
        print(f"[TARGET] PrimaryTarget 条件化 head 启用: vocab={len(primary_target_vocab)}, dim={target_condition_dim}")
    if parsed_target_boost_targets:
        print(f"[TARGET] 难靶点样本加权: {parsed_target_boost_targets}, weight={target_boost_weight:.2f}")
    if parsed_target_middle_boost_targets:
        print(f"[TARGET] 中活性定向加权: {parsed_target_middle_boost_targets}, weight={target_middle_boost_weight:.2f}")
    if parsed_target_specific_3class_targets:
        print(f"[TARGET] 靶点定向3类阈值校准: {parsed_target_specific_3class_targets}, min_samples={target_specific_3class_min_samples}")
    if parsed_target_specific_middle_recall_targets:
        print(f"[TARGET] 中活性召回偏置校准: {parsed_target_specific_middle_recall_targets}, weight={target_specific_middle_recall_weight:.2f}")
    if use_target_low_nonlow_branch and parsed_target_low_nonlow_targets:
        print(f"[TARGET] 低vs非低 两步分支: {parsed_target_low_nonlow_targets}, loss_weight={target_low_nonlow_loss_weight:.2f}")
    if use_target_high_nonhigh_branch and parsed_target_high_nonhigh_targets:
        print(f"[TARGET] 高vs非高 两步分支: {parsed_target_high_nonhigh_targets}, loss_weight={target_high_nonhigh_loss_weight:.2f}, force_threshold={target_high_nonhigh_force_threshold:.2f}")
    if use_target_mid_low_branch and parsed_target_mid_low_targets:
        print(f"[TARGET] 中vs低 两步分支: {parsed_target_mid_low_targets}, loss_weight={target_mid_low_loss_weight:.2f}")
    if use_target_stratified_sampler:
        print(f"[TARGET] 靶点分层采样: GSPT1 low={gspt1_low_sampler_boost:.2f}, GSPT1 high={gspt1_high_sampler_boost:.2f}, IKZF1 high={ikzf1_high_sampler_boost:.2f}, IKZF1 mid={ikzf1_mid_sampler_boost:.2f}")
    if use_targetwise_ranking and parsed_ranking_targets:
        print(f"[TARGET] 靶点内排序损失: {parsed_ranking_targets}, GSPT1={gspt1_ranking_weight:.2f}, IKZF1={ikzf1_ranking_weight:.2f}")
    if excluded_primary_targets:
        print(f"[FILTER] 训练/验证将排除 PrimaryTarget: {sorted(excluded_primary_targets)}")

    # ===== ★ K-Fold 交叉验证 + 阈值集成 =====
    if use_kfold and use_interface_pl_pooling:
        raise ValueError("Interface PL pooling is not implemented for K-fold training")
    if use_kfold and use_ordinal_regression:
        if excluded_primary_targets:
            print("[FILTER][KFold] K-Fold 模式下会先在全数据上排除指定 PrimaryTarget")
            dataset = _filter_subset_excluding_primary_targets(Subset(dataset, list(range(len(dataset)))), labels_file, excluded_primary_targets, "kfold_dataset")
        _run_kfold_training(
            dataset=dataset, n_folds=n_folds, seed=seed,
            num_classes=num_classes, batch_size=batch_size,
            num_workers=num_workers, accumulate_grad_batches=accumulate_grad_batches,
            num_epochs=num_epochs, checkpoint=checkpoint, output_dir=output_dir,
            learning_rate=learning_rate, weight_decay=weight_decay,
            bottleneck_dim=bottleneck_dim, dropout=dropout,
            attention_output_dim=attention_output_dim, attention_num_heads=attention_num_heads,
            use_self_attention=use_self_attention, use_pair_decomposition=use_pair_decomposition,
            use_iptm=use_iptm, pair_branch_mode=pair_branch_mode,
            pair_branch_pp_residual_weight=pair_branch_pp_residual_weight, use_ordinal_regression=use_ordinal_regression,
            use_focal_loss=use_focal_loss, focal_loss_gamma=focal_loss_gamma,
            distance_penalty=distance_penalty, min_threshold_gap=min_threshold_gap,
            auto_class_weights=auto_class_weights, class_weight_power=class_weight_power,
            class_weights=class_weights,
            use_class_balanced_sampler=use_class_balanced_sampler,
            sampler_power=sampler_power, sampler_min_weight_ratio=sampler_min_weight_ratio,
            use_multi_task_loss=use_multi_task_loss,
            regression_loss_weight=regression_loss_weight,
            ranking_loss_weight=ranking_loss_weight, ranking_margin=ranking_margin,
            threshold_reg_weight=threshold_reg_weight, threshold_min_gap=threshold_min_gap,
            label_smoothing=label_smoothing, label_smoothing_tau=label_smoothing_tau,
            use_single_rep_fusion=use_single_rep_fusion, single_rep_dim=single_rep_dim,
            cosine_T_max=cosine_T_max, cosine_eta_min=cosine_eta_min,
            stage1_epochs=stage1_epochs, stage1_regression_weight=stage1_regression_weight,
            stage1_ranking_weight=stage1_ranking_weight,
            use_adaptive_focal_gamma=use_adaptive_focal_gamma,
            use_pp_quality_features=use_pp_quality_features,
            pp_feature_proj_dim=pp_feature_proj_dim,
            use_pp_quality_aux_head=use_pp_quality_aux_head,
            pp_quality_aux_loss_weight=pp_quality_aux_loss_weight,
            use_swa=use_swa, swa_epoch_start=swa_epoch_start, swa_lrs=swa_lrs,
            early_stop_patience=early_stop_patience,
            # ★ 传入外测集，K-Fold 结束后做真集成推理
            ext_test_embeddings_dir=ext_test_embeddings_dir,
            ext_test_target_dir=ext_test_target_dir,
            ext_test_labels_file=ext_test_labels_file,
            # ★ 方案1: 传入 mixed_training 参数（原来 K-Fold 分支下被忽略）
            enable_mixed_training=enable_mixed_training,
            ext_train_ratio=ext_train_ratio,
            target_class_priors=target_class_priors,
            label_shift_only=label_shift_only,
            label_shift_floor=label_shift_floor,
            label_shift_ceil=label_shift_ceil,
            label_shift_alpha=label_shift_alpha,
            # ★ PartB
            inter_class_margin=inter_class_margin,
            margin_loss_weight=margin_loss_weight,
            intra_class_var_weight=intra_class_var_weight,
            use_ema_class_centers=use_ema_class_centers,
            ema_center_momentum=ema_center_momentum,
            center_pull_weight=center_pull_weight,
            class_anchor_weight=class_anchor_weight,
            freeze_latent_affine=freeze_latent_affine,
            freeze_ordinal_temperature=freeze_ordinal_temperature,
            use_target_conditioning_head=use_target_conditioning_head,
            target_condition_dim=target_condition_dim,
                    target_boost_targets=parsed_target_boost_targets,
                    target_boost_weight=target_boost_weight,
                    target_middle_boost_targets=parsed_target_middle_boost_targets,
                    target_middle_boost_weight=target_middle_boost_weight,
                    target_specific_3class_targets=parsed_target_specific_3class_targets,
                    target_specific_3class_min_samples=target_specific_3class_min_samples,
                    target_specific_middle_recall_targets=parsed_target_specific_middle_recall_targets,
                    target_specific_middle_recall_weight=target_specific_middle_recall_weight,
                    use_target_low_nonlow_branch=use_target_low_nonlow_branch,
                    target_low_nonlow_targets=parsed_target_low_nonlow_targets,
                    target_low_nonlow_loss_weight=target_low_nonlow_loss_weight,
                    use_target_high_nonhigh_branch=use_target_high_nonhigh_branch,
                    target_high_nonhigh_targets=parsed_target_high_nonhigh_targets,
                    target_high_nonhigh_loss_weight=target_high_nonhigh_loss_weight,
                    target_high_nonhigh_force_threshold=target_high_nonhigh_force_threshold,
                    use_target_mid_low_branch=use_target_mid_low_branch,
                    target_mid_low_targets=parsed_target_mid_low_targets,
                    target_mid_low_loss_weight=target_mid_low_loss_weight,
                )
        return

    # ===== 优先使用 CSV 预定义 split =====
    predefined_split_used = False
    if use_predefined_split:
        predefined_subsets = _build_predefined_split_subsets(dataset, num_classes=num_classes)
        if predefined_subsets is not None:
            train_dataset, val_dataset, test_dataset = predefined_subsets
            train_size = len(train_dataset)
            val_size = len(val_dataset)
            test_size = len(test_dataset)
            predefined_split_used = True

    # ===== 分层采样 =====
    if (not predefined_split_used) and use_stratified_split and use_ordinal_regression:
        print("\n[INFO] 使用分层采样划分数据集")
        all_labels = np.array(dataset.get_all_class_labels(num_classes))
        all_indices = np.arange(total_size)
        unique_labels, label_counts = np.unique(all_labels, return_counts=True)
        print(f"[INFO] 类别分布: { {int(l): int(c) for l, c in zip(unique_labels, label_counts)} }")

        try:
            train_indices, temp_indices, train_labels, temp_labels = train_test_split(
                all_indices, all_labels, train_size=train_split, random_state=seed, stratify=all_labels
            )
            val_ratio = val_split / (val_split + test_split)
            val_indices, test_indices, _, _ = train_test_split(
                temp_indices, temp_labels, train_size=val_ratio, random_state=seed, stratify=temp_labels
            )
            train_dataset = Subset(dataset, train_indices.tolist())
            val_dataset = Subset(dataset, val_indices.tolist())
            test_dataset = Subset(dataset, test_indices.tolist())
            train_size = len(train_indices)
            val_size = len(val_indices)
            test_size = len(test_indices)
            print(f"[INFO] 划分: 训练={train_size}, 验证={val_size}, 测试={test_size}")
        except ValueError as e:
            print(f"[WARN] 分层采样失败: {e}, 回退随机")
            use_stratified_split = False

    if (not predefined_split_used) and (not use_stratified_split or not use_ordinal_regression):
        train_size = int(total_size * train_split)
        val_size = int(total_size * val_split)
        test_size = total_size - train_size - val_size
        train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
        print(f"[INFO] 划分: 训练={train_size}, 验证={val_size}, 测试={test_size}")

    if excluded_primary_targets:
        train_dataset = _filter_subset_excluding_primary_targets(train_dataset, labels_file, excluded_primary_targets, "train_dataset")
        val_dataset = _filter_subset_excluding_primary_targets(val_dataset, labels_file, excluded_primary_targets, "val_dataset")
        test_dataset = _filter_subset_excluding_primary_targets(test_dataset, labels_file, excluded_primary_targets, "test_dataset")
        train_size = len(train_dataset)
        val_size = len(val_dataset)
        test_size = len(test_dataset)
        print(f"[FILTER] 过滤后: 训练={train_size}, 验证={val_size}, 测试={test_size}")

    # ===== 外部 adapt / holdout split =====
    ext_hold_out_dataset = None
    ext_adapt_dataset = None
    ext_dataset = None
    if ext_test_embeddings_dir and ext_test_labels_file:
        ext_dataset = PrecomputedAffinityDataset(
            embeddings_dir=ext_test_embeddings_dir,
            target_dir=ext_test_target_dir or ext_test_embeddings_dir,
            labels_file=ext_test_labels_file, require_labels=True, verbose=True,
            use_pp_quality_features=use_pp_quality_features,
        )
        if len(ext_dataset) > 0 and (ext_adapt_ids_file or ext_holdout_ids_file):
            ext_adapt_dataset, ext_hold_out_dataset = _build_or_load_external_split(
                ext_dataset, ext_adapt_ids_file, ext_holdout_ids_file, ext_train_ratio, seed
            )
            if excluded_primary_targets and ext_adapt_dataset is not None and len(ext_adapt_dataset) > 0:
                ext_adapt_dataset = _filter_subset_excluding_primary_targets(
                    ext_adapt_dataset, ext_test_labels_file, excluded_primary_targets, "ext_adapt_dataset"
                )
            if excluded_primary_targets and ext_hold_out_dataset is not None and len(ext_hold_out_dataset) > 0:
                ext_hold_out_dataset = _filter_subset_excluding_primary_targets(
                    ext_hold_out_dataset, ext_test_labels_file, excluded_primary_targets, "ext_holdout_dataset"
                )

    # ===== 混合训练 =====
    if enable_mixed_training and ext_test_embeddings_dir and ext_test_labels_file:
        print("\n[INFO] 启用混合训练")
        if ext_dataset is None:
            ext_dataset = PrecomputedAffinityDataset(
                embeddings_dir=ext_test_embeddings_dir,
                target_dir=ext_test_target_dir or ext_test_embeddings_dir,
                labels_file=ext_test_labels_file, require_labels=True, verbose=True,
                use_pp_quality_features=use_pp_quality_features,
            )
        if len(ext_dataset) > 0:
            if ext_adapt_dataset is not None and len(ext_adapt_dataset) > 0:
                train_dataset = ConcatDataset([train_dataset, ext_adapt_dataset])
                print(f"[INFO] 合并训练集(固定adapt): 主={train_size}, 外部={len(ext_adapt_dataset)}, 总={len(train_dataset)}")
            else:
                ext_train_size = int(len(ext_dataset) * ext_train_ratio)
                ext_hold_out_size = len(ext_dataset) - ext_train_size
                if ext_train_size > 0:
                    ext_train_ds, ext_hold_out_dataset = random_split(ext_dataset, [ext_train_size, ext_hold_out_size])
                    if excluded_primary_targets:
                        ext_train_ds = _filter_subset_excluding_primary_targets(
                            ext_train_ds, ext_test_labels_file, excluded_primary_targets, "ext_train_dataset"
                        )
                    train_dataset = ConcatDataset([train_dataset, ext_train_ds])
                    print(f"[INFO] 合并训练集: 主={train_size}, 外部={len(ext_train_ds)}, 总={len(train_dataset)}")

    # ===== DataLoader =====
    # ★ 加权采样器（仅训练集）
    train_sampler = None
    train_shuffle = True
    if use_target_stratified_sampler and use_ordinal_regression:
        train_sampler = build_target_stratified_sampler(
            train_dataset,
            sampler_power=sampler_power,
            min_weight_ratio=sampler_min_weight_ratio,
            gspt1_low_boost=gspt1_low_sampler_boost,
            gspt1_low_strong_pocket_boost=gspt1_low_strong_pocket_sampler_boost,
            gspt1_high_boost=gspt1_high_sampler_boost,
            ikzf1_high_boost=ikzf1_high_sampler_boost,
            ikzf1_mid_boost=ikzf1_mid_sampler_boost,
        )
        train_shuffle = False  # sampler 和 shuffle 互斥
        print(f"[INFO] 启用靶点分层采样器: power={sampler_power}, min_ratio={sampler_min_weight_ratio}")
    elif use_class_balanced_sampler and use_ordinal_regression:
        train_sampler = build_weighted_sampler(
            train_dataset, num_classes,
            sampler_power=sampler_power,
            min_weight_ratio=sampler_min_weight_ratio,
        )
        train_shuffle = False  # sampler 和 shuffle 互斥

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=num_workers, collate_fn=collate_variable_length,
        pin_memory=False, persistent_workers=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_variable_length,
        pin_memory=False, persistent_workers=False,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_variable_length,
        pin_memory=False, persistent_workers=False,
    )

    ext_adapt_eval_loader = None
    if ext_adapt_dataset is not None and len(ext_adapt_dataset) > 0:
        ext_adapt_eval_loader = DataLoader(
            ext_adapt_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, collate_fn=collate_variable_length,
            pin_memory=False, persistent_workers=False,
        )

    steps_per_epoch = len(train_loader) // accumulate_grad_batches
    if len(train_loader) % accumulate_grad_batches != 0:
        steps_per_epoch += 1
    total_steps = int(steps_per_epoch * num_epochs * 1.05)
    print(f"[INFO] 每轮步数: {steps_per_epoch}, 总步数: {total_steps}")

    # ★ Label-shift-only 模式: 关掉现有"过度加权"机制，只保留 P_test/P_train 修正
    if label_shift_only:
        if use_class_balanced_sampler:
            print("[LABEL-SHIFT-ONLY] 关闭 use_class_balanced_sampler")
        use_class_balanced_sampler = False
        if auto_class_weights and target_class_priors is None:
            print("[LABEL-SHIFT-ONLY][WARN] label_shift_only=True 但未传 target_class_priors, "
                  "等价于完全关闭类别加权")
        # auto_class_weights 保持原样, 因为下方会被 target_class_priors 覆盖

    # ===== 类别权重 =====
    parsed_class_weights = None
    if class_weights is not None:
        try:
            parsed_class_weights = [float(w.strip()) for w in class_weights.split(',')]
        except Exception:
            parsed_class_weights = None

    # ★ Label-shift: 如给了 target_class_priors 则用 P_target/P_train 覆盖
    if parsed_class_weights is None and target_class_priors is not None:
        try:
            tp_list = target_class_priors if isinstance(target_class_priors, list) \
                      else [float(x.strip()) for x in str(target_class_priors).split(',')]
            train_hist, _auto_w = dataset.print_class_distribution(num_classes, power=class_weight_power)
            parsed_class_weights = compute_label_shift_weights(
                train_hist, tp_list, num_classes,
                floor=label_shift_floor, ceil=label_shift_ceil,
                alpha=label_shift_alpha,
            )
            print(f"[LABEL-SHIFT][MAIN] 目标先验={tp_list}")
            print(f"[LABEL-SHIFT][MAIN] 训练计数={train_hist}")
            print(f"[LABEL-SHIFT][MAIN] 修正权重={[f'{w:.3f}' for w in parsed_class_weights]}")
        except Exception as _e:
            print(f"[LABEL-SHIFT][MAIN] 解析失败: {_e}; 回退 auto_class_weights")
            parsed_class_weights = None

    if parsed_class_weights is None and use_ordinal_regression and auto_class_weights:
        _, parsed_class_weights = dataset.print_class_distribution(num_classes, power=class_weight_power)

    # ===== 创建模型 =====
    model = Boltz2AffinityFinetune(
        boltz2_checkpoint=checkpoint,
        lr=learning_rate,
        weight_decay=weight_decay,
        total_steps=total_steps,
        affinity_ensemble=True,
        affinity_mw_correction=False,
        use_kernels=False,
        output_dir=output_dir,
        bottleneck_dim=bottleneck_dim,
        dropout=dropout,
        attention_output_dim=attention_output_dim,
        attention_num_heads=attention_num_heads,
        use_self_attention=use_self_attention,
        use_pair_decomposition=use_pair_decomposition,
        use_iptm=use_iptm,
        pair_branch_mode=pair_branch_mode,
        pair_branch_pp_residual_weight=pair_branch_pp_residual_weight,
        use_interface_pl_pooling=use_interface_pl_pooling,
        use_ordinal_regression=use_ordinal_regression,
        num_classes=num_classes,
        class_weights=parsed_class_weights,
        use_focal_loss=use_focal_loss,
        focal_loss_gamma=focal_loss_gamma,
        distance_penalty=distance_penalty,
        min_threshold_gap=min_threshold_gap,
        # ★ 新参数
        use_multi_task_loss=use_multi_task_loss,
        regression_loss_weight=regression_loss_weight,
        ranking_loss_weight=ranking_loss_weight,
        ranking_margin=ranking_margin,
        threshold_reg_weight=threshold_reg_weight,
        threshold_min_gap=threshold_min_gap,
        label_smoothing=label_smoothing,
        label_smoothing_tau=label_smoothing_tau,
        use_single_rep_fusion=use_single_rep_fusion,
        single_rep_dim=single_rep_dim,
        cosine_T_max=cosine_T_max,
        cosine_eta_min=cosine_eta_min,
        # ★ 方案1 + 方案3
        stage1_epochs=stage1_epochs,
        stage1_regression_weight=stage1_regression_weight,
        stage1_ranking_weight=stage1_ranking_weight,
        use_adaptive_focal_gamma=use_adaptive_focal_gamma,
        use_pp_quality_features=use_pp_quality_features,
        pp_feature_proj_dim=pp_feature_proj_dim,
        use_pp_quality_aux_head=use_pp_quality_aux_head,
        pp_quality_aux_loss_weight=pp_quality_aux_loss_weight,
        # ★ 消融项 (1)(2)
        use_2d_aux=use_2d_aux,
        fp_2d_dim=fp_2d_dim,
        fp_aux_dim=fp_aux_dim,
        two_dim_gate_init=two_dim_gate_init,
        two_dim_pretrained_ckpt=two_dim_pretrained_ckpt,
        two_dim_freeze_encoder=two_dim_freeze_encoder,
        two_dim_residual_init_std=two_dim_residual_init_std,
        # ★ 热力学 ΔG 辅助分支
        use_thermo_aux=use_thermo_aux,
        thermo_aux_dim=thermo_aux_dim,
        thermo_gate_init=thermo_gate_init,
        thermo_residual_init_std=thermo_residual_init_std,
        thermo_isolated_train=thermo_isolated_train,
        thermo_branch_lr=thermo_branch_lr,
        use_target_conditional_thresholds=use_target_conditional_thresholds,
        latent_mixup_prob=latent_mixup_prob,
        latent_mixup_alpha=latent_mixup_alpha,
        latent_mixup_mid_only=latent_mixup_mid_only,
        latent_mixup_lowmid_boundary=latent_mixup_lowmid_boundary,
        latent_mixup_midhigh_boundary=latent_mixup_midhigh_boundary,
        latent_mixup_loss_weight=latent_mixup_loss_weight,
        # ★ PartB
        inter_class_margin=inter_class_margin,
        margin_loss_weight=margin_loss_weight,
        intra_class_var_weight=intra_class_var_weight,
        use_ema_class_centers=use_ema_class_centers,
        ema_center_momentum=ema_center_momentum,
        center_pull_weight=center_pull_weight,
        class_anchor_weight=class_anchor_weight,
        freeze_latent_affine=freeze_latent_affine,
        freeze_ordinal_temperature=freeze_ordinal_temperature,
        freeze_affinity_backbone=freeze_affinity_backbone,
        partial_unfreeze_adapters=partial_unfreeze_adapters,
        use_aux_3class_head=use_aux_3class_head,
        aux_3class_loss_weight=aux_3class_loss_weight,
        disable_validation_rethreshold=disable_validation_rethreshold,
        disable_posthoc_threshold_optimization=disable_posthoc_threshold_optimization,
        stage2_monitor_merged3_primary=stage2_monitor_merged3_primary,
        use_target_conditioning_head=use_target_conditioning_head,
        target_condition_dim=target_condition_dim,
        primary_target_vocab=primary_target_vocab,
            target_boost_targets=parsed_target_boost_targets,
            target_boost_weight=target_boost_weight,
            target_middle_boost_targets=parsed_target_middle_boost_targets,
            target_middle_boost_weight=target_middle_boost_weight,
            target_specific_3class_targets=parsed_target_specific_3class_targets,
            target_specific_3class_min_samples=target_specific_3class_min_samples,
            target_specific_middle_recall_targets=parsed_target_specific_middle_recall_targets,
            target_specific_middle_recall_weight=target_specific_middle_recall_weight,
            use_target_low_nonlow_branch=use_target_low_nonlow_branch,
            target_low_nonlow_targets=parsed_target_low_nonlow_targets,
            target_low_nonlow_loss_weight=target_low_nonlow_loss_weight,
            use_target_high_nonhigh_branch=use_target_high_nonhigh_branch,
            target_high_nonhigh_targets=parsed_target_high_nonhigh_targets,
            target_high_nonhigh_loss_weight=target_high_nonhigh_loss_weight,
            target_high_nonhigh_force_threshold=target_high_nonhigh_force_threshold,
            use_target_mid_low_branch=use_target_mid_low_branch,
            target_mid_low_targets=parsed_target_mid_low_targets,
            target_mid_low_loss_weight=target_mid_low_loss_weight,
            use_targetwise_ranking=use_targetwise_ranking,
            ranking_targets=parsed_ranking_targets,
            gspt1_ranking_weight=gspt1_ranking_weight,
            ikzf1_ranking_weight=ikzf1_ranking_weight,
        )

    model._ext_adapt_eval_loader = ext_adapt_eval_loader
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] 可训练参数: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

    os.makedirs(output_dir, exist_ok=True)

    logger = TensorBoardLogger(save_dir=output_dir, name="logs")
    is_stage2_head_only = bool(stage2_head_only_ckpt or freeze_affinity_backbone)
    monitor_metric = "stage2_hybrid_monitor" if is_stage2_head_only else "val_r"
    monitor_filename = "best-{epoch:02d}-{stage2_hybrid_monitor:.4f}" if is_stage2_head_only else "best-{epoch:02d}-{val_r:.4f}"
    monitor_delta = 0.001 if is_stage2_head_only else 0.005
    print(f"[INFO] checkpoint 监控指标: {monitor_metric}")
    early_stop_metric = monitor_metric if is_stage2_head_only else "val_accuracy + val_r"
    print(
        f"[INFO] early-stop 监控指标: {early_stop_metric} "
        f"(patience={early_stop_patience}, min_delta={monitor_delta})"
    )
    ckpt_callback = ModelCheckpoint(
        monitor=monitor_metric, dirpath=output_dir,
        filename=monitor_filename,
        save_top_k=3, mode="max", save_last=True,
    )
    early_stop = DualMetricEarlyStopping(
        patience=early_stop_patience, min_delta=monitor_delta, verbose=True,
        monitor=monitor_metric if is_stage2_head_only else None,
    )

    callbacks_list = [ckpt_callback, early_stop, LearningRateMonitor(logging_interval="step")]
    if use_swa:
        swa_callback = StochasticWeightAveraging(
            swa_lrs=swa_lrs,
            swa_epoch_start=swa_epoch_start,
            annealing_epochs=5,
            annealing_strategy="cos",
        )
        callbacks_list.append(swa_callback)
        print(f"[INFO] ★ SWA 已启用: 从 {swa_epoch_start*100:.0f}% 训练后开始, lr={swa_lrs}")

    trainer = Trainer(
        max_epochs=num_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="32",
        logger=logger,
        callbacks=callbacks_list,
        gradient_clip_val=0.5,
        gradient_clip_algorithm="norm",
        accumulate_grad_batches=accumulate_grad_batches,
        log_every_n_steps=1,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    print(f"[INFO] 开始训练 (有效 batch={batch_size * accumulate_grad_batches})")
    if stage2_head_only_ckpt:
        print(f"[INFO] 第二阶段头部微调: 从 checkpoint 加载权重 {stage2_head_only_ckpt}")
        ckpt = torch.load(stage2_head_only_ckpt, map_location='cpu', weights_only=False)
        state_dict = ckpt.get('state_dict', ckpt)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"[INFO] stage2 权重加载完成: missing={len(missing)}, unexpected={len(unexpected)}")
        # New chemical attention parameters consume RNG during construction.
        # Reset it after loading so both arms receive the same sampler/dropout stream.
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_path = ""
    if eval_only_ckpt:
        if not os.path.exists(eval_only_ckpt):
            raise FileNotFoundError(f"eval_only_ckpt not found: {eval_only_ckpt}")
        print(f"[INFO] Eval-only 模式: 跳过训练，直接评估 checkpoint {eval_only_ckpt}")
        best_path = eval_only_ckpt
    else:
        trainer.fit(model, train_loader, val_loader)
        print("[INFO] 训练完成！")
        best_path = ckpt_callback.best_model_path

    if best_path:
        best_info = {"path": str(Path(best_path).resolve()), "monitor": monitor_metric,
                     "score": float(ckpt_callback.best_model_score) if ckpt_callback.best_model_score is not None else None,
                     "labels_file": str(Path(labels_file).resolve())}
        Path(output_dir, "best_checkpoint.json").write_text(json.dumps(best_info, ensure_ascii=False, indent=2))
    if not evaluate_test:
        print("[INFO] 本阶段仅训练和验证；固定测试集留到 Stage2 完成后评估。")
        return

    # ===== 测试 =====
    print(f"\n[INFO] 固定测试集评估...")
    if eval_only_ckpt:
        model._test_run_name = "test" if require_complete_dataset else "internal_test"
        trainer.test(model, test_loader)
    elif best_path and os.path.exists(best_path):
        model._test_run_name = "test" if require_complete_dataset else "internal_test"
        trainer.test(model, test_loader, ckpt_path=best_path)
    else:
        model._test_run_name = "test" if require_complete_dataset else "internal_test"
        trainer.test(model, test_loader)

    # ===== 外部测试集 =====
    if ext_test_embeddings_dir and ext_test_labels_file:
        print("\n[INFO] 外部测试集评估...")
        if ext_hold_out_dataset is not None and len(ext_hold_out_dataset) > 0:
            ext_final = ext_hold_out_dataset
            print(f"[INFO] 使用固定 external holdout: {len(ext_final)} 样本")
        elif enable_mixed_training and ext_hold_out_dataset is not None and len(ext_hold_out_dataset) > 0:
            ext_final = ext_hold_out_dataset
        else:
            ext_final = PrecomputedAffinityDataset(
                embeddings_dir=ext_test_embeddings_dir,
                target_dir=ext_test_target_dir or ext_test_embeddings_dir,
                labels_file=ext_test_labels_file, require_labels=True, verbose=True,
                use_pp_quality_features=use_pp_quality_features,
            )

        old_opt_th = getattr(model, "_optimized_thresholds", None)
        old_best_opt_th = getattr(model, "_best_optimized_thresholds", None)
        if ext_adapt_dataset is not None and len(ext_adapt_dataset) > 0:
            if disable_posthoc_threshold_optimization:
                print("[EXT-CAL] 已关闭 external adapt 复杂阈值校准，优先比较 3HEAD / RAW 指标")
            else:
                adapt_loader = DataLoader(
                    ext_adapt_dataset, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, collate_fn=collate_variable_length,
                )
                ext_opt_th = _calibrate_external_thresholds_from_adapt(model, adapt_loader, output_dir)
                if ext_opt_th is not None:
                    model._optimized_thresholds = ext_opt_th
                    model._best_optimized_thresholds = ext_opt_th

        if len(ext_final) > 0:
            ext_loader = DataLoader(
                ext_final, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, collate_fn=collate_variable_length,
            )
            try:
                if eval_only_ckpt:
                    model._test_run_name = "external_test"
                    results = trainer.test(model, ext_loader)
                elif best_path and os.path.exists(best_path):
                    model._test_run_name = "external_test"
                    results = trainer.test(model, ext_loader, ckpt_path=best_path)
                else:
                    model._test_run_name = "external_test"
                    results = trainer.test(model, ext_loader)
            finally:
                model._optimized_thresholds = old_opt_th
                model._best_optimized_thresholds = old_best_opt_th
            if results:
                with open(os.path.join(output_dir, "external_test_results.json"), "w") as f:
                    json.dump(results, f, indent=2)

    print("\n[INFO] 全部完成！")


# =====================================================================
# CLI
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Boltz2 亲和力微调训练脚本")

    # 原有参数
    parser.add_argument("--evaluate_test", type=lambda x: x.lower() == 'true', default=True,
                        help="Only evaluate the fixed test set after the final stage")
    parser.add_argument("--require_complete_dataset", type=lambda x: x.lower() == 'true', default=False,
                        help="Fail if the prepared unified dataset loses or duplicates any labelled record")
    parser.add_argument("--embeddings_dir", required=True)
    parser.add_argument("--target_dir", required=True)
    parser.add_argument("--labels_file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_epochs", type=int, default=30)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--accumulate_grad_batches", type=int, default=16)
    parser.add_argument("--train_split", type=float, default=0.7)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--test_split", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=349)
    parser.add_argument("--bottleneck_dim", type=int, default=64)   # ★ 回退正则: 32 → 64
    parser.add_argument("--dropout", type=float, default=0.25)       # ★ 回退正则: 0.2 → 0.25
    parser.add_argument("--early_stop_patience", type=int, default=25)
    parser.add_argument("--attention_output_dim", type=int, default=64)
    parser.add_argument("--attention_num_heads", type=int, default=4)
    parser.add_argument("--use_self_attention", type=lambda x: x.lower() == 'true', default=False)
    parser.add_argument("--use_pair_decomposition", type=lambda x: x.lower() == 'true', default=True)
    parser.add_argument("--use_iptm", type=lambda x: x.lower() == 'true', default=True)
    parser.add_argument("--pair_branch_mode", type=str, default="all", choices=["all", "pl_only", "pl_dominant_pp_residual"],
                        help="pair decomposition 分支模式")
    parser.add_argument("--pair_branch_pp_residual_weight", type=float, default=1.0,
                        help="PL 主导模式下 PP 弱残差权重")
    parser.add_argument("--use_interface_pl_pooling", type=lambda x: x.lower() == 'true', default=False,
                        help="按 CRBN/靶蛋白分开汇聚已核准 6 Å 接触的 PL z")
    parser.add_argument("--ext_test_embeddings_dir", type=str, default=None)
    parser.add_argument("--ext_test_target_dir", type=str, default=None)
    parser.add_argument("--ext_test_labels_file", type=str, default=None)
    parser.add_argument("--ext_adapt_ids_file", type=str, default=None)
    parser.add_argument("--ext_holdout_ids_file", type=str, default=None)
    parser.add_argument("--enable_mixed_training", type=lambda x: x.lower() == 'true', default=False)
    parser.add_argument("--ext_train_ratio", type=float, default=0.5)
    parser.add_argument("--use_ordinal_regression", type=lambda x: x.lower() == 'true', default=False)
    parser.add_argument("--num_classes", type=int, default=6)
    parser.add_argument("--class_weights", type=str, default=None)
    parser.add_argument("--use_focal_loss", type=lambda x: x.lower() == 'true', default=True)
    parser.add_argument("--focal_loss_gamma", type=float, default=1.5)
    parser.add_argument("--distance_penalty", type=float, default=0.5)
    parser.add_argument("--auto_class_weights", type=lambda x: x.lower() == 'true', default=True)
    parser.add_argument("--class_weight_power", type=float, default=1.0)
    parser.add_argument("--min_threshold_gap", type=float, default=0.6)
    parser.add_argument("--use_stratified_split", type=lambda x: x.lower() == 'true', default=True)
    parser.add_argument("--use_predefined_split", type=lambda x: x.lower() == 'true', default=True,
                        help="优先使用 labels CSV 中的 split 列(train/val/test)；缺失时回退到程序内部分层/随机划分")

    # ===== ★ 新增参数 =====
    parser.add_argument("--use_class_balanced_sampler", type=lambda x: x.lower() == 'true', default=True,
                        help="是否使用类别平衡采样 (WeightedRandomSampler)")
    parser.add_argument("--sampler_power", type=float, default=0.5,
                        help="采样权重指数 (0.5=sqrt温和, 1.0=完全逆频率)")
    parser.add_argument("--sampler_min_weight_ratio", type=float, default=0.3,
                        help="大类最低权重不低于最小类权重的此比例")
    parser.add_argument("--use_multi_task_loss", type=lambda x: x.lower() == 'true', default=True,
                        help="是否使用多任务联合损失 (CL-BCE + Focal + MSE + Ranking)")
    parser.add_argument("--regression_loss_weight", type=float, default=0.30,
                        help="回归损失权重 (方案2: 回归优先)")
    parser.add_argument("--ranking_loss_weight", type=float, default=0.10,
                        help="排序损失权重 (方案2: 同步提高)")
    parser.add_argument("--ranking_margin", type=float, default=0.5,
                        help="排序 margin")
    parser.add_argument("--threshold_reg_weight", type=float, default=0.01,
                        help="阈值间距正则化权重")
    parser.add_argument("--threshold_min_gap", type=float, default=0.6,
                        help="阈值最小间距 (防止类别概率区间被压缩)")
    parser.add_argument("--label_smoothing", type=float, default=0.1,
                        help="标签平滑系数")
    parser.add_argument("--label_smoothing_tau", type=float, default=1.0,
                        help="有序距离感知标签平滑的衰减温度")
    parser.add_argument("--use_single_rep_fusion", type=lambda x: x.lower() == 'true', default=True,
                        help="是否融合 s_inputs 特征")
    parser.add_argument("--single_rep_dim", type=int, default=384,
                        help="s_inputs 特征维度")
    parser.add_argument("--cosine_T_max", type=int, default=20,
                        help="CosineAnnealingWarmRestarts 周期")
    parser.add_argument("--cosine_eta_min", type=float, default=1e-6,
                        help="CosineAnnealing 最小学习率")
    parser.add_argument("--weight_decay", type=float, default=0.015,
                        help="AdamW weight_decay (★ 回退正则: 0.03 → 0.015)")
    # ★ 方案1: 两阶段训练
    parser.add_argument("--stage1_epochs", type=int, default=30,    # ★ 回退正则: 20 → 30
                        help="阶段1 epoch 数 (方案2: 加长回归优先阶段)")
    parser.add_argument("--stage1_regression_weight", type=float, default=0.5,
                        help="阶段1 回归损失权重 (方案2: 提高)")
    parser.add_argument("--stage1_ranking_weight", type=float, default=0.20,
                        help="阶段1 排序损失权重 (方案2: 略提高)")
    # ★ 方案3: 按类自适应 Focal gamma
    parser.add_argument("--use_adaptive_focal_gamma", type=lambda x: x.lower() == 'true', default=True,
                        help="按类别使用不同 gamma (0,5=1.5; 1,4=2.0; 2,3=3.0)")
    parser.add_argument("--use_pp_quality_features", type=lambda x: x.lower() == 'true', default=False,
                        help="是否启用 PP 结构质量额外输入特征")
    parser.add_argument("--pp_feature_proj_dim", type=int, default=16,
                        help="PP 结构质量特征投影维度")
    parser.add_argument("--use_pp_quality_aux_head", type=lambda x: x.lower() == 'true', default=False,
                        help="是否启用 PP/ipTM 质量辅助回归头")
    parser.add_argument("--pp_quality_aux_loss_weight", type=float, default=0.0,
                        help="PP/ipTM 质量辅助回归损失权重")
    # ★ K-Fold 交叉验证
    parser.add_argument("--use_kfold", type=lambda x: x.lower() == 'true', default=False,
                        help="启用 K-Fold 交叉验证 + 阈值集成")
    parser.add_argument("--n_folds", type=int, default=5,
                        help="K-Fold 折数")
    # ★ 方案5: SWA
    # ★ Label-shift label shift corrections
    parser.add_argument("--target_class_priors", type=str, default=None,
                        help="逗号分隔的 K 类目标先验 (计数或概率), e.g. '16,21,28,29,41,5'")
    parser.add_argument("--label_shift_only", type=lambda x: x.lower() == 'true', default=False,
                        help="True 时自动关掉 class balanced sampler, 仅用 P_test/P_train 修正")
    parser.add_argument("--label_shift_floor", type=float, default=0.1,
                        help="Label-shift 权重最小 clip")
    parser.add_argument("--label_shift_ceil", type=float, default=5.0,
                        help="Label-shift 权重最大 clip")
    parser.add_argument("--label_shift_alpha", type=float, default=1.0,
                        help="Label-shift 权重钝化指数 (1.0=原样, 0.5=sqrt 钝化)")
    parser.add_argument("--use_swa", type=lambda x: x.lower() == 'true', default=True,
                        help="是否使用 SWA 权重平均")
    parser.add_argument("--swa_epoch_start", type=float, default=0.75,
                        help="SWA 开始比例 (0.75=75%% 训练后)")
    parser.add_argument("--swa_lrs", type=float, default=1e-5,
                        help="SWA 阶段学习率")
    # ★ PartB: 类间 margin loss + 类内方差软惩罚
    parser.add_argument("--inter_class_margin", type=float, default=0.0,
                        help="相邻类 latent mean 的 hinge margin (>0 启用)。"
                             "诊断显示 V2 阶段类 1/4 latent 严重重叠相邻类，建议 0.5-0.8")
    parser.add_argument("--margin_loss_weight", type=float, default=0.0,
                        help="类间 margin loss 在总 loss 中的权重 (>0 启用)。建议 0.2-0.4")
    parser.add_argument("--intra_class_var_weight", type=float, default=0.0,
                        help="类内 latent std 软惩罚权重，鼓励同类样本聚拢。建议 0.05-0.10")
    parser.add_argument("--use_ema_class_centers", type=lambda x: x.lower() == 'true', default=False,
                        help="是否启用 EMA class centers 作为 clean-latent 几何约束")
    parser.add_argument("--ema_center_momentum", type=float, default=0.90,
                        help="EMA class center 的动量")
    parser.add_argument("--center_pull_weight", type=float, default=0.0,
                        help="样本向其类别 EMA center 收拢的损失权重")
    parser.add_argument("--class_anchor_weight", type=float, default=0.0,
                        help="class-anchor 损失权重，用固定有序锚点主导 latent 几何")
    parser.add_argument("--freeze_latent_affine", type=lambda x: x.lower() == 'true', default=False,
                        help="是否冻结 ordinal latent_scale / latent_bias")
    parser.add_argument("--freeze_ordinal_temperature", type=lambda x: x.lower() == 'true', default=False,
                        help="是否冻结 ordinal temperature")
    parser.add_argument("--freeze_affinity_backbone", type=lambda x: x.lower() == 'true', default=False,
                        help="冻结 affinity 特征主干，仅训练 6 类 ordinal head")
    parser.add_argument("--partial_unfreeze_adapters", type=lambda x: x.lower() == 'true', default=False,
                        help="stage2 时部分解冻适配层（pair/single_rep/fusion/adapter），不只训练分类头")
    parser.add_argument("--stage2_head_only_ckpt", type=str, default=None,
                        help="第二阶段头部微调时恢复的已训练 checkpoint 路径")
    parser.add_argument("--eval_only_ckpt", type=str, default=None,
                        help="只评估指定 checkpoint，跳过训练")
    parser.add_argument("--use_aux_3class_head", type=lambda x: x.lower() == 'true', default=False,
                        help="是否启用辅助3类分类头（主要用于stage2 external泛化）")
    parser.add_argument("--aux_3class_loss_weight", type=float, default=0.0,
                        help="辅助3类分类头损失权重")
    parser.add_argument("--exclude_primary_targets", type=str, default=None,
                        help="逗号分隔的 PrimaryTarget 名称，会从训练/验证及 ext_adapt 中排除，例如 CK1α")
    parser.add_argument("--use_target_conditioning_head", type=lambda x: x.lower() == 'true', default=False,
                        help="是否启用 PrimaryTarget 条件化 head")
    parser.add_argument("--target_condition_dim", type=int, default=8,
                        help="PrimaryTarget embedding 维度")
    parser.add_argument("--target_boost_targets", type=str, default=None,
                        help="逗号分隔的困难靶点样本列表，会在3类辅助损失中加权，例如 GSPT1,IKZF1")
    parser.add_argument("--target_boost_weight", type=float, default=1.0,
                        help="困难靶点样本在3类辅助损失中的额外权重")
    parser.add_argument("--target_middle_boost_targets", type=str, default=None,
                        help="逗号分隔的靶点名，仅对其中活性(3类标签=1)样本在3类辅助损失中加权")
    parser.add_argument("--target_middle_boost_weight", type=float, default=1.0,
                        help="指定靶点中活性样本在3类辅助损失中的额外权重")
    parser.add_argument("--target_specific_3class_targets", type=str, default=None,
                        help="逗号分隔的靶点名，external adapt 上将学习其专用3类阈值")
    parser.add_argument("--target_specific_3class_min_samples", type=int, default=6,
                        help="学习靶点专用3类阈值所需的最小 adapt 样本数")
    parser.add_argument("--target_specific_middle_recall_targets", type=str, default=None,
                        help="逗号分隔的靶点名，其专用3类阈值优化将额外偏置中活性召回")
    parser.add_argument("--target_specific_middle_recall_weight", type=float, default=0.0,
                        help="靶点专用3类阈值优化中的中活性召回偏置权重")
    parser.add_argument("--use_target_low_nonlow_branch", type=lambda x: x.lower() == 'true', default=False,
                        help="是否启用 GSPT1 等定向的低 vs 非低两步判别分支")
    parser.add_argument("--target_low_nonlow_targets", type=str, default=None,
                        help="逗号分隔的靶点名，将启用低 vs 非低二分类分支，例如 GSPT1")
    parser.add_argument("--target_low_nonlow_loss_weight", type=float, default=0.0,
                        help="低 vs 非低二分类分支损失权重")
    parser.add_argument("--use_target_high_nonhigh_branch", type=lambda x: x.lower() == "true", default=False,
                        help="是否启用 IKZF1 等定向的高 vs 非高两步判别分支")
    parser.add_argument("--target_high_nonhigh_targets", type=str, default=None,
                        help="逗号分隔的靶点名，将启用高 vs 非高二分类分支，例如 IKZF1")
    parser.add_argument("--target_high_nonhigh_loss_weight", type=float, default=0.0,
                        help="高 vs 非高二分类分支损失权重")
    parser.add_argument("--target_high_nonhigh_force_threshold", type=float, default=0.80,
                        help="IKZF1 高 vs 非高分支在推理时强制拉高为高活性的最小概率阈值")
    parser.add_argument("--use_target_mid_low_branch", type=lambda x: x.lower() == "true", default=False,
                        help="是否启用 IKZF1 等定向的中 vs 低二分类分支（在非高样本中细分）")
    parser.add_argument("--target_mid_low_targets", type=str, default=None,
                        help="逗号分隔的靶点名，将启用中 vs 低二分类分支，例如 IKZF1")
    parser.add_argument("--target_mid_low_loss_weight", type=float, default=0.0,
                        help="中 vs 低二分类分支损失权重")
    parser.add_argument("--use_target_stratified_sampler", type=lambda x: x.lower() == 'true', default=False,
                        help="是否启用 GSPT1/IKZF1 靶点分层采样器")
    parser.add_argument("--gspt1_low_sampler_boost", type=float, default=2.0,
                        help="GSPT1 低活性采样增强倍数")
    parser.add_argument("--gspt1_low_strong_pocket_sampler_boost", type=float, default=1.0,
                        help="GSPT1 强口袋低类子群(255,256,257,292,298,300)额外采样增强")
    parser.add_argument("--gspt1_high_sampler_boost", type=float, default=1.2,
                        help="GSPT1 高活性采样增强倍数")
    parser.add_argument("--ikzf1_high_sampler_boost", type=float, default=1.8,
                        help="IKZF1 高活性采样增强倍数")
    parser.add_argument("--ikzf1_mid_sampler_boost", type=float, default=1.2,
                        help="IKZF1 中活性采样增强倍数")
    parser.add_argument("--use_targetwise_ranking", type=lambda x: x.lower() == 'true', default=False,
                        help="是否启用 GSPT1/IKZF1 靶点内排序损失")
    parser.add_argument("--ranking_targets", type=str, default='GSPT1,IKZF1',
                        help="逗号分隔的靶点名，将启用靶点内排序损失")
    parser.add_argument("--gspt1_ranking_weight", type=float, default=0.10,
                        help="GSPT1 靶点内排序损失权重")
    parser.add_argument("--ikzf1_ranking_weight", type=float, default=0.10,
                        help="IKZF1 靶点内排序损失权重")
    parser.add_argument("--disable_validation_rethreshold", type=lambda x: x.lower() == 'true', default=False,
                        help="关闭验证期快速重阈值，优先观察 3HEAD / RAW 指标")
    parser.add_argument("--disable_posthoc_threshold_optimization", type=lambda x: x.lower() == 'true', default=False,
                        help="关闭训练后与 external adapt 的复杂阈值优化")
    parser.add_argument("--stage2_monitor_merged3_primary", type=lambda x: x.lower() == 'true', default=False,
                        help="Stage2 以 merged-3 head 指标为主监控，而不是依赖 6 类重阈值")
    parser.add_argument("--use_2d_aux", type=lambda x: x.lower() == 'true', default=False,
                        help="★消融(1): 启用 2D Morgan 指纹辅助分支")
    parser.add_argument("--use_rich_2d", type=lambda x: x.lower() == 'true', default=False,
                        help="★方向1特征增强: 启用富化学表征(Morgan+MACCS+理化描述符)")
    parser.add_argument("--fp_2d_dim", type=int, default=2048,
                        help="★消融(1): Morgan 指纹维度")
    parser.add_argument("--fp_aux_dim", type=int, default=64,
                        help="★消融(1): 2D 辅助分支输出维度")
    parser.add_argument("--use_target_conditional_thresholds", type=lambda x: x.lower() == 'true', default=False,
                        help="★消融(2): 启用靶点条件化有序回归阈值")
    parser.add_argument("--two_dim_gate_init", type=float, default=-10.0,
                        help="★消融(1): 2D 分支门控 logit 初值（-10≈零; -4≈1.8%% 开局贡献）")
    parser.add_argument("--two_dim_pretrained_ckpt", type=str, default=None,
                        help="★预训练注入: 预训练 2D 编码器 checkpoint（warmstart fp_proj）")
    parser.add_argument("--two_dim_freeze_encoder", type=lambda x: x.lower() == 'true', default=True,
                        help="★预训练注入: 冻结 warmstart 后的 fp_proj")
    parser.add_argument("--two_dim_residual_init_std", type=float, default=0.0,
                        help="★预训练注入: 残差投影初始化 std（0=零初始化; >0=小随机）")
    parser.add_argument("--use_thermo_aux", type=lambda x: x.lower() == 'true', default=False,
                        help="★热力学: 启用单点 MM-GBSA ΔG 辅助分支（残差注入）")
    parser.add_argument("--thermo_aux_dim", type=int, default=32,
                        help="★热力学: ΔG 辅助分支隐维")
    parser.add_argument("--thermo_gate_init", type=float, default=-10.0,
                        help="★热力学: ΔG 分支门控 logit 初值（-10≈零; 0≈0.5 open）")
    parser.add_argument("--thermo_residual_init_std", type=float, default=0.0,
                        help="★热力学: 残差投影初始化 std（0=零初始化; >0=open 注入）")
    parser.add_argument("--thermo_isolated_train", type=lambda x: x.lower() == 'true', default=False,
                        help="★热力学: 隔离训练（只训 ΔG 分支+序数头，其余冻结，真正学分支）")
    parser.add_argument("--thermo_branch_lr", type=float, default=1e-3,
                        help="★热力学: 隔离训练模式下分支专属 lr（头仍用基础 lr）")
    parser.add_argument("--thermo_feature_file", type=str, default=None,
                        help="★热力学: 单点 MM-GBSA 特征 CSV 路径（列 rid,dg_std,has_thermo）")
    parser.add_argument("--latent_mixup_prob", type=float, default=0.0,
                        help="★消融(2): latent mixup 概率（mid-only 时对中类恒为1）")
    parser.add_argument("--latent_mixup_alpha", type=float, default=0.4,
                        help="★消融(2): latent mixup Beta 分布参数 alpha")
    parser.add_argument("--latent_mixup_mid_only", type=lambda x: x.lower() == 'true', default=True,
                        help="★消融(2): mixup 仅应用于 3 类中活性样本")
    parser.add_argument("--latent_mixup_lowmid_boundary", type=lambda x: x.lower() == 'true', default=False,
                        help="★A+B: 低/中边界交叉 mixup（增密决策带）")
    parser.add_argument("--latent_mixup_midhigh_boundary", type=lambda x: x.lower() == 'true', default=False,
                        help="★zt9: 中/高边界交叉 mixup（IKZF1 限定）")
    parser.add_argument("--latent_mixup_loss_weight", type=float, default=0.5,
                        help="★消融(2): latent mixup 损失权重")
    parser.add_argument("--posttrain_eval_test_results_root", type=str, default=None,
                        help="训练后自动评估的 GSPT1 测试 results_root 目录")
    parser.add_argument("--posttrain_eval_test1_results_root", type=str, default=None,
                        help="训练后自动评估的 IKZF1 测试 results_root 目录")
    parser.add_argument("--posttrain_eval_excel", type=str, default=None,
                        help="训练后自动泛化评估所用 Excel 路径")

    args = parser.parse_args()
    train_affinity_model(**vars(args))

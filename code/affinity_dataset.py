from pathlib import Path
from typing import Optional, Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset
import csv
import re

# ===== 标签映射常量 =====
# dc50_level (0-5) -> log_ic50 值
LEVEL_TO_LOG_IC50 = {5: -2.0, 4: -1.0, 3: 0.0, 2: 1.0, 1: 2.0, 0: 3.5}

# log_ic50 值 -> 类别 (0-5)
LOG_IC50_TO_CLASS = {-2.0: 5, -1.0: 4, 0.0: 3, 1.0: 2, 2.0: 1, 3.5: 0}

# 类别含义
CLASS_DESCRIPTIONS = {
    0: ">10μM (最低活性)",
    1: "1-10μM",
    2: "0.1-1μM", 
    3: "10-100nM",
    4: "1-10nM",
    5: "<1nM (最高活性)",
}

def _normalize_id(raw: str) -> str:
    if raw is None:
        return ""
    s = str(raw).strip()
    try:
        f = float(s)
        if abs(f - int(f)) < 1e-9:
            return str(int(f))
        return s
    except Exception:
        pass
    m = re.match(r"(\d+)", s)
    return m.group(1) if m else s

def _is_finite_array(arr: np.ndarray) -> bool:
    try:
        return np.isfinite(arr).all()
    except Exception:
        return False


def _log_ic50_to_class3_value(x: float) -> int:
    cls6 = LOG_IC50_TO_CLASS.get(float(x), None)
    if cls6 is None:
        if x <= -0.5:
            cls6 = 4
        elif x <= 1.5:
            cls6 = 2
        else:
            cls6 = 0
    return int(min(2, max(0, int(cls6) // 2)))

class PrecomputedAffinityDataset(Dataset):
    def __init__(
        self,
        embeddings_dir: str,
        target_dir: str,
        labels_file: Optional[str] = None,
        max_len: int = 1500,
        require_labels: bool = True,
        verbose: bool = False,
        iptm_min_threshold: Optional[float] = None,
        iptm_weight_mode: str = "none",
        use_pp_quality_features: bool = False,
    ):
        self.embeddings_dir = Path(embeddings_dir)
        self.target_dir = Path(target_dir) if target_dir is not None else None
        self.max_len = int(max_len)
        self.require_labels = require_labels
        self.verbose = verbose
        self.iptm_min_threshold = float(iptm_min_threshold) if iptm_min_threshold is not None else None
        self.iptm_weight_mode = str(iptm_weight_mode or "none").strip().lower()
        self.use_pp_quality_features = bool(use_pp_quality_features)
        self.record_iptm: Dict[str, float] = {}
        self.record_pp_features: Dict[str, np.ndarray] = {}
        self.record_pp_quality_target: Dict[str, np.ndarray] = {}
        self.primary_targets: Dict[str, str] = {}
        self.predefined_splits: Dict[str, str] = {}
        self.pp_quality_cache: Dict[str, Dict[str, np.ndarray]] = {}

        if self.use_pp_quality_features:
            self.pp_quality_cache = self._load_pp_quality_cache()

        # load labels
        self.labels: Dict[str, float] = {}
        if labels_file is not None:
            labels_path = Path(labels_file)
            if not labels_path.exists():
                raise FileNotFoundError(f"labels_file {labels_path} not found")
            level_to_log_ic50 = LEVEL_TO_LOG_IC50  # 使用全局常量
            # 无效标签值列表（会被跳过）
            invalid_labels = {'nb', 'na', 'nan', 'none', '', 'null', '-', 'nd'}
            skipped_labels = []  # 记录被跳过的无效标签
            
            with open(labels_path, "r", newline="") as csvfile:
                reader = csv.DictReader(csvfile)
                if reader.fieldnames is None:
                    raise ValueError("labels file missing header")
                lower_map = {k.lower(): k for k in reader.fieldnames or []}
                id_col = lower_map.get("id") or reader.fieldnames[0]
                dc50_col = (
                    lower_map.get("dc50_level")
                    or lower_map.get("dc50")
                    or next((c for c in reader.fieldnames if "dc50" in c.lower()), None)
                )
                target_col = (
                    lower_map.get("primarytarget")
                    or lower_map.get("primary_target")
                    or next((c for c in reader.fieldnames if c.lower().replace("_", "") == "primarytarget"), None)
                )
                split_col = (
                    lower_map.get("split")
                    or lower_map.get("data_split")
                    or lower_map.get("partition")
                    or lower_map.get("set")
                    or lower_map.get("dataset")
                )
                if dc50_col is None:
                    raise ValueError("Could not find dc50 column in labels file")
                if self.verbose:
                    print(f"[LABELS] Using id_col='{id_col}', dc50_col='{dc50_col}', target_col='{target_col}', split_col='{split_col}'")
                for row in reader:
                    rid = _normalize_id(row.get(id_col, ""))
                    if target_col is not None:
                        self.primary_targets[rid] = str(row.get(target_col, "")).strip()
                    if split_col is not None:
                        split_val = str(row.get(split_col, "")).strip().lower()
                        if split_val in {"train", "val", "test"}:
                            self.predefined_splits[rid] = split_val
                    val_str = row.get(dc50_col, "")
                    try:
                        if val_str is None or str(val_str).strip() == "":
                            continue
                        
                        # 检查是否为无效标签
                        val_str_lower = str(val_str).strip().lower()
                        if val_str_lower in invalid_labels:
                            skipped_labels.append((rid, val_str))
                            if self.verbose:
                                print(f"[LABELS] Skip invalid label: {rid} -> '{val_str}'")
                            continue
                        
                        level = int(float(val_str))
                        if level in level_to_log_ic50:
                            log_ic50 = float(level_to_log_ic50[level])
                            if not np.isfinite(log_ic50):
                                continue
                            self.labels[rid] = log_ic50
                        else:
                            # 如果标签不在预定义范围内，记录并跳过
                            skipped_labels.append((rid, val_str))
                            if self.verbose:
                                print(f"[LABELS] Skip out-of-range label: {rid} -> '{val_str}' (expected 0-5)")
                    except Exception:
                        skipped_labels.append((rid, val_str))
                        if self.verbose:
                            print(f"[LABELS] failed parse {rid} '{val_str}'")
                        continue
            
            # 打印跳过的标签统计
            if len(skipped_labels) > 0 and self.verbose:
                print(f"[LABELS] Total skipped: {len(skipped_labels)} invalid labels")
        else:
            if self.require_labels:
                raise ValueError("labels_file required when require_labels=True")

         # Normalize labels for better training stability
#        if len(self.labels) > 0:
#            label_values = list(self.labels.values())
#            self.label_mean = float(np.mean(label_values))
#            self.label_std = float(np.std(label_values))
#            if self.label_std < 1e-6:
#                self.label_std = 1.0
#            # Normalize all labels
#            for key in self.labels:
#                self.labels[key] = (self.labels[key] - self.label_mean) / self.label_std
#            if self.verbose:
#                print(f"[LABELS] Normalized: mean={self.label_mean:.3f}, std={self.label_std:.3f}")
#        else:
#            self.label_mean = 0.0
#            self.label_std = 1.0


        if len(self.labels) > 0:
            label_values = list(self.labels.values())
            self.label_mean = 0.0  # 不做标准化
            self.label_std = 1.0   # 不做标准化
            if self.verbose:
                print(f"[LABELS] Using raw log IC50 values")
                print(f"[LABELS] Range: [{min(label_values):.3f}, {max(label_values):.3f}]")
                print(f"[LABELS] Mean: {np.mean(label_values):.3f}, Std: {np.std(label_values):.3f}")
        else:
            self.label_mean = 0.0
            self.label_std = 1.0


 # gather embedding files - 支持多种文件名格式
        # 格式1: embeddings_*.npz
        # 格式2: *_embeddings_*.npz  (如外部测试集)
        all_emb_files_1 = list(self.embeddings_dir.glob("embeddings_*.npz"))
        all_emb_files_2 = list(self.embeddings_dir.glob("*_embeddings_*.npz"))

        # 合并并去重
        all_emb_files_set = set(all_emb_files_1) | set(all_emb_files_2)
        all_emb_files = sorted(all_emb_files_set)

        if self.verbose:
            print(f"[DATASET INIT] Found {len(all_emb_files)} embedding files")
            if len(all_emb_files_1) > 0:
                print(f"  - embeddings_*.npz 格式: {len(all_emb_files_1)} 个")
            if len(all_emb_files_2) > 0:
                print(f"  - *_embeddings_*.npz 格式: {len(all_emb_files_2)} 个")

        
        self.record_ids: List[str] = []
        for f in all_emb_files:
            # 从文件名中提取 record ID
            # 格式1: embeddings_XXX.npz -> XXX
            # 格式2: AAA_embeddings_BBB.npz -> BBB (取 _embeddings_ 后面的部分)
            fname = f.stem  # 不含扩展名
            if fname.startswith("embeddings_"):
                # 格式1: embeddings_XXX.npz -> XXX (原有训练集格式)
                rid_full = fname.replace("embeddings_", "")
            elif "_embeddings_" in fname:
                # 格式2: XXX_embeddings_XXX.npz -> 使用完整文件名作为 ID (外部测试集格式)
                rid_full = fname  # 不截取，保持完整
            else:
                rid_full = fname

           
            
            rid_norm = _normalize_id(rid_full)

            if self.require_labels and rid_norm not in self.labels:
                if self.verbose:
                    print(f"[DATASET] Skip {rid_full}: no label for id {rid_norm}")
                continue
            try:
                data = np.load(f, allow_pickle=True)
            except Exception as e:
                if self.verbose:
                    print(f"[DATASET] Skip {rid_full}: load error {e}")
                continue
            # require arrays
            if not any(k in data for k in ("s_inputs", "s")) or not any(k in data for k in ("x_pred",)) or not any(k in data for k in ("z_affinity", "z")):
                if self.verbose:
                    print(f"[DATASET] Skip {rid_full}: missing arrays keys; available: {list(data.keys())}")
                continue
            s_inputs = np.asarray(data.get("s_inputs", data.get("s", None)))
            if s_inputs is None:
                continue
            # squeeze leading singleton dims
            while s_inputs.ndim > 1 and s_inputs.shape[0] == 1:
                s_inputs = s_inputs.squeeze(0)
            seq_len = int(s_inputs.shape[0])
            if seq_len > self.max_len:
                if self.verbose:
                    print(f"[DATASET] Skip {rid_full}: seq_len {seq_len} > {self.max_len}")
                continue
            try:
                ok = all(_is_finite_array(np.asarray(data.get(k))) for k in ("s_inputs", "x_pred", "z_affinity"))
            except Exception:
                ok = False
            if not ok:
                if self.verbose:
                    print(f"[DATASET] Skip {rid_full}: non-finite arrays")
                continue
            iptm_value = self._extract_iptm_value(data)
            if self.iptm_min_threshold is not None and iptm_value < self.iptm_min_threshold:
                if self.verbose:
                    print(f"[DATASET] Skip {rid_full}: iptm {iptm_value:.4f} < {self.iptm_min_threshold:.4f}")
                continue
            self.record_ids.append(rid_full)
            self.record_iptm[rid_full] = iptm_value
            if self.use_pp_quality_features:
                pp_stats = self._extract_pp_quality_from_structure(rid_full, iptm_value)
                self.record_pp_features[rid_full] = pp_stats["pp_features"]
                self.record_pp_quality_target[rid_full] = pp_stats["pp_quality_target"]
        if self.verbose:
            print(f"[DATASET INIT] {len(self.record_ids)} samples retained")
            if len(self.record_iptm) > 0:
                iptm_arr = np.array(list(self.record_iptm.values()), dtype=float)
                print(
                    f"[DATASET INIT] ipTM: min={iptm_arr.min():.4f}, p10={np.quantile(iptm_arr, 0.10):.4f}, "
                    f"median={np.median(iptm_arr):.4f}, p90={np.quantile(iptm_arr, 0.90):.4f}, max={iptm_arr.max():.4f}"
                )
            if self.use_pp_quality_features and len(self.record_pp_features) > 0:
                pp_arr = np.stack(list(self.record_pp_features.values()), axis=0)
                print(
                    "[DATASET INIT] PP features: "
                    f"protein_iptm={pp_arr[:,0].mean():.4f}, "
                    f"ab_pair_iptm={pp_arr[:,1].mean():.4f}, "
                    f"pp_contact_density={pp_arr[:,2].mean():.6f}, "
                    f"pp_crbn_contact_ratio={pp_arr[:,3].mean():.4f}, "
                    f"pp_target_contact_ratio={pp_arr[:,4].mean():.4f}"
                )

    @staticmethod
    def _extract_iptm_value(data) -> float:
        iptm_raw = data.get("iptm", None)
        if iptm_raw is None:
            return 0.0
        try:
            iptm_val = np.asarray(iptm_raw)
            while iptm_val.ndim > 0 and iptm_val.shape[0] == 1:
                iptm_val = iptm_val.squeeze(0)
            iptm_float = float(iptm_val)
            return iptm_float if np.isfinite(iptm_float) else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def _default_pp_stats(iptm_value: float) -> Dict[str, np.ndarray]:
        pp_features = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        pp_quality_target = np.array([float(iptm_value), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return {"pp_features": pp_features, "pp_quality_target": pp_quality_target}

    def _load_pp_quality_cache(self) -> Dict[str, Dict[str, np.ndarray]]:
        cache: Dict[str, Dict[str, np.ndarray]] = {}
        if self.target_dir is None:
            return cache
        candidates = [
            self.target_dir / "pp_quality_cache.csv",
            self.target_dir / "pp_quality_cache.tsv",
        ]
        cache_path = next((p for p in candidates if p.exists()), None)
        if cache_path is None:
            return cache
        try:
            with open(cache_path, "r", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f, delimiter="\t" if cache_path.suffix == ".tsv" else ",")
                for row in reader:
                    rid_full = str(row.get("record_id", "")).strip()
                    rid_norm = _normalize_id(row.get("normalized_id", rid_full))
                    pp_features = np.array([
                        float(row.get("protein_iptm", 0.0)),
                        float(row.get("ab_pair_iptm", 0.0)),
                        float(row.get("pp_contact_density", 0.0)),
                        float(row.get("pp_crbn_contact_ratio", 0.0)),
                        float(row.get("pp_target_contact_ratio", 0.0)),
                    ], dtype=np.float32)
                    pp_quality_target = np.array([
                        float(row.get("iptm", 0.0)),
                        float(row.get("protein_iptm", 0.0)),
                        float(row.get("ab_pair_iptm", 0.0)),
                        float(row.get("pp_contact_density", 0.0)),
                        float(row.get("pp_crbn_contact_ratio", 0.0)),
                        float(row.get("pp_target_contact_ratio", 0.0)),
                    ], dtype=np.float32)
                    payload = {
                        "pp_features": pp_features,
                        "pp_quality_target": pp_quality_target,
                    }
                    if rid_full:
                        cache[rid_full] = payload
                    if rid_norm:
                        cache[rid_norm] = payload
            if self.verbose:
                print(f"[DATASET INIT] Loaded PP cache: {cache_path} ({len(cache)} keyed entries)")
        except Exception as e:
            if self.verbose:
                print(f"[DATASET] Failed to load PP cache {cache_path}: {e}")
        return cache

    def _extract_pp_quality_from_structure(self, rid_full: str, iptm_value: float) -> Dict[str, np.ndarray]:
        rid_norm = _normalize_id(rid_full)
        if self.pp_quality_cache:
            cached = self.pp_quality_cache.get(rid_full) or self.pp_quality_cache.get(rid_norm)
            if cached is not None:
                pp_quality_target = np.asarray(cached["pp_quality_target"], dtype=np.float32).copy()
                pp_quality_target[0] = float(iptm_value)
                return {
                    "pp_features": np.asarray(cached["pp_features"], dtype=np.float32).copy(),
                    "pp_quality_target": pp_quality_target,
                }
        if self.verbose:
            print(f"[DATASET] Missing PP cache entry for {rid_full}; fallback to zeros")
        return self._default_pp_stats(iptm_value)

    def _iptm_weight_from_value(self, iptm_value: float) -> float:
        mode = self.iptm_weight_mode
        if mode in ("", "none", "off", "disabled"):
            return 1.0
        v = float(np.clip(iptm_value, 0.0, 1.0))
        if mode == "binary":
            threshold = self.iptm_min_threshold if self.iptm_min_threshold is not None else 0.5
            return 1.0 if v >= threshold else 0.0
        if mode == "linear":
            return max(0.1, v)
        if mode == "centered":
            return float(np.clip((v - 0.4) / 0.6, 0.1, 1.0))
        if mode == "quadratic":
            return float(max(0.1, v * v))
        return 1.0

    def get_iptm_value_by_dataset_index(self, idx: int) -> float:
        rid_full = self.record_ids[idx]
        return float(self.record_iptm.get(rid_full, 0.0))

    def filter_indices_by_iptm(self, indices: List[int], min_threshold: Optional[float]) -> List[int]:
        if min_threshold is None:
            return list(indices)
        thr = float(min_threshold)
        kept = [int(i) for i in indices if self.get_iptm_value_by_dataset_index(int(i)) >= thr]
        return kept

    def __len__(self):
        return len(self.record_ids)

    def get_primary_target_for_index(self, idx: int) -> str:
        rid_full = self.record_ids[idx]
        rid_norm = _normalize_id(rid_full)
        return str(self.primary_targets.get(rid_norm, "")).strip()

    def get_target_class3_for_index(self, idx: int) -> int:
        rid_full = self.record_ids[idx]
        rid_norm = _normalize_id(rid_full)
        target_value = self.labels.get(rid_norm, None)
        if target_value is None:
            return 0
        return _log_ic50_to_class3_value(float(target_value))
    
    def get_class_distribution(self, num_classes: int = 6) -> Dict[int, int]:
        """
        获取数据集的类别分布
        
        Returns:
            Dict[int, int]: {class_id: count}
        """
        distribution = {c: 0 for c in range(num_classes)}
        
        for rid_full in self.record_ids:
            rid_norm = _normalize_id(rid_full)
            if rid_norm in self.labels:
                log_ic50 = self.labels[rid_norm]
                # 将 log_ic50 映射到类别
                class_id = LOG_IC50_TO_CLASS.get(log_ic50, None)
                if class_id is not None and 0 <= class_id < num_classes:
                    distribution[class_id] += 1
        
        return distribution
    
    def compute_inverse_frequency_weights(self, num_classes: int = 6, power: float = 1.0) -> List[float]:
        """
        计算逆频率权重（支持 power 放大少数类权重）
        
        公式: weight_i = (total_samples / (num_classes * count_i)) ^ power
        然后归一化使平均值为 1.0
        
        Args:
            num_classes: 类别数量
            power: 权重放大指数（默认1.0）
                   1.0 = 标准逆频率
                   1.5 = 更强调少数类（推荐用于类别不平衡严重时）
                   2.0 = 非常强调少数类
        
        Returns:
            List[float]: 每个类别的权重
        """
        distribution = self.get_class_distribution(num_classes)
        total_samples = sum(distribution.values())
        
        if total_samples == 0:
            return [1.0] * num_classes
        
        weights = []
        for c in range(num_classes):
            count = distribution[c]
            if count > 0:
                # 逆频率权重，再取 power 次方放大少数类
                w = (total_samples / (num_classes * count)) ** power
            else:
                # 如果某个类别没有样本，给予较高权重（鼓励模型学习）
                w = (total_samples / num_classes) ** power
            weights.append(w)
        
        # 归一化使平均值为 1.0
        mean_weight = sum(weights) / len(weights)
        if mean_weight > 0:
            weights = [w / mean_weight for w in weights]
        
        return weights
    
    def print_class_distribution(self, num_classes: int = 6, power: float = 1.0):
        """打印类别分布信息"""
        distribution = self.get_class_distribution(num_classes)
        total = sum(distribution.values())
        weights = self.compute_inverse_frequency_weights(num_classes, power=power)
        
        print(f"\n[INFO] 数据集类别分布 (共 {total} 样本):")
        print("-" * 60)
        print(f"{'类别':<8} {'样本数':<10} {'占比':<10} {'逆频率权重':<12} {'含义'}")
        print("-" * 60)
        for c in range(num_classes):
            count = distribution[c]
            pct = count / total * 100 if total > 0 else 0
            desc = CLASS_DESCRIPTIONS.get(c, "")
            print(f"Class {c:<2} {count:<10} {pct:>6.1f}%    {weights[c]:>8.3f}     {desc}")
        print("-" * 60)
        
        return distribution, weights
    
    def get_predefined_split_indices(self) -> Dict[str, List[int]]:
        """Return dataset indices grouped by CSV-provided split labels when available."""
        split_to_indices: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
        for idx, rid_full in enumerate(self.record_ids):
            rid_norm = _normalize_id(rid_full)
            split_name = self.predefined_splits.get(rid_norm, "")
            if split_name in split_to_indices:
                split_to_indices[split_name].append(idx)
        return split_to_indices

    def get_all_class_labels(self, num_classes: int = 6) -> List[int]:
        """
        获取所有样本的类别标签（用于分层采样）
        
        Returns:
            List[int]: 每个样本对应的类别标签 (0 到 num_classes-1)
        """
        class_labels = []
        for rid_full in self.record_ids:
            rid_norm = _normalize_id(rid_full)
            if rid_norm in self.labels:
                log_ic50 = self.labels[rid_norm]
                # 将 log_ic50 映射到类别
                class_id = LOG_IC50_TO_CLASS.get(log_ic50, None)
                if class_id is not None and 0 <= class_id < num_classes:
                    class_labels.append(class_id)
                else:
                    # 如果找不到精确映射，尝试找最近的
                    closest_class = self._find_closest_class(log_ic50)
                    class_labels.append(closest_class)
            else:
                # 没有标签的样本，默认归为类别0
                class_labels.append(0)
        return class_labels
    
    def _find_closest_class(self, log_ic50: float) -> int:
        """
        根据 log_ic50 值找到最近的类别
        
        Args:
            log_ic50: log IC50 值
            
        Returns:
            int: 最近的类别 (0-5)
        """
        # LOG_IC50_TO_CLASS: {-2.0: 5, -1.0: 4, 0.0: 3, 1.0: 2, 2.0: 1, 3.5: 0}
        thresholds = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.5]
        classes = [5, 4, 3, 2, 1, 0]
        
        min_dist = float('inf')
        closest_class = 0
        for thresh, cls in zip(thresholds, classes):
            dist = abs(log_ic50 - thresh)
            if dist < min_dist:
                min_dist = dist
                closest_class = cls
        
        return closest_class

    def __getitem__(self, idx: int):
        rid_full = self.record_ids[idx]
        rid_norm = _normalize_id(rid_full)
#        fpath = self.embeddings_dir / f"embeddings_{rid_full}.npz"
        # 尝试多种文件路径格式
        fpath = self.embeddings_dir / f"embeddings_{rid_full}.npz"
        if not fpath.exists():
            # 格式2: rid_full 本身就是完整文件名 (外部测试集)
            fpath2 = self.embeddings_dir / f"{rid_full}.npz"
            if fpath2.exists():
                fpath = fpath2
            else:
                if self.verbose:
                    print(f"[DATASET] Skip {rid_full}: file not found")
                return None

        


        # 调试：打印 require_labels 状态（仅前几次）
        if idx < 3:
            print(f"[DATASET DEBUG] idx={idx}, rid={rid_full}, require_labels={self.require_labels}, labels_count={len(self.labels)}")
        
        try:
            data = np.load(fpath, allow_pickle=True)
        except Exception as e:
            if self.verbose:
                print(f"[DATASET] load error {fpath}: {e}")
            return None

        def _load(key_alts, default=None):
            # accept list of possible keys e.g. ["s_inputs", "s"]
            if isinstance(key_alts, str):
                key_alts = [key_alts]
            for k in key_alts:
                if k in data:
                    arr = np.asarray(data[k])
                    while arr.ndim > 1 and arr.shape[0] == 1:
                        arr = arr.squeeze(0)
                    return arr
            return default

        s_inputs = _load(["s_inputs", "s"], None)   # (S, C) or (1,S,C)
        x_pred = _load(["x_pred"], None)           # (N,3) or (1,N,3) or (S,N,3)
        z_aff = _load(["z_affinity", "z"], None)   # (S,S,Cp) or (S,S)
        token_to_rep_atom = _load(["token_to_rep_atom"], None)

        if s_inputs is None or x_pred is None or z_aff is None:
            if self.verbose:
                print(f"[DATASET] Skip {rid_full}: missing core arrays; keys: {list(data.keys())}")
            return None

        # --- normalize shapes robustly ---

        # s_inputs -> (S, C)
        if isinstance(s_inputs, np.ndarray) and s_inputs.ndim == 3:
            # (1,S,C) -> (S,C)
            if s_inputs.shape[0] == 1:
                s_inputs = s_inputs.reshape((s_inputs.shape[1], s_inputs.shape[2]))
            else:
                # fallback: collapse first dim
                s_inputs = s_inputs.reshape((-1, s_inputs.shape[-1]))

        # z_aff -> (S,S,Cp)
        if isinstance(z_aff, np.ndarray) and z_aff.ndim == 2:
            n = z_aff.shape[0]
            z_aff = z_aff.reshape((n, n, 1))

        # x_pred: many possible formats -> prefer (N,3)
        if isinstance(x_pred, np.ndarray):
            if x_pred.ndim == 1 and x_pred.size % 3 == 0:
                # flat vector, try to reshape to (-1,3)
                x_pred = x_pred.reshape((-1, 3))
            elif x_pred.ndim == 2 and x_pred.shape[1] == 3:
                # already (N,3) - good
                pass
            elif x_pred.ndim == 3:
                # ambiguous: could be (1,N,3) or (S,N,3)
                if x_pred.shape[0] == 1:
                    x_pred = x_pred.squeeze(0)  # (N,3)
                elif s_inputs is not None and x_pred.shape[0] == s_inputs.shape[0]:
                    # (S, N, 3) -> pick the first multiplicity by default (we expect multiplicity axis first)
                    x_pred = x_pred[0]
                else:
                    # fallback: merge leading dims
                    x_pred = x_pred.reshape((-1, 3))

        # token_to_rep_atom: ensure shape (S,N)
        if token_to_rep_atom is None:
            N_tokens = int(s_inputs.shape[0])
            N_atoms = int(x_pred.shape[0])
            mapping = np.zeros((N_tokens, N_atoms), dtype=np.float32)
            for i in range(min(N_tokens, N_atoms)):
                mapping[i, i] = 1.0
            token_to_rep_atom = mapping
        else:
            # squeeze any leading singletons
            while isinstance(token_to_rep_atom, np.ndarray) and token_to_rep_atom.ndim > 2 and token_to_rep_atom.shape[0] == 1:
                token_to_rep_atom = token_to_rep_atom.squeeze(0)
            if isinstance(token_to_rep_atom, np.ndarray) and token_to_rep_atom.ndim == 1:
                # (S*N,) -> try reshape
                try:
                    token_to_rep_atom = token_to_rep_atom.reshape((s_inputs.shape[0], -1))
                except Exception:
                    token_to_rep_atom = np.zeros((s_inputs.shape[0], x_pred.shape[0]), dtype=np.float32)

        # final finite check
        try:
            if not (np.isfinite(s_inputs).all() and np.isfinite(x_pred).all() and np.isfinite(z_aff).all() and np.isfinite(token_to_rep_atom).all()):
                if self.verbose:
                    print(f"[DATASET] Skip {rid_full}: non-finite after processing")
                return None
        except Exception:
            if self.verbose:
                print(f"[DATASET] Skip {rid_full}: error in finite check")
            return None

        # convert to torch (no batch dim)
        s_inputs_t = torch.from_numpy(np.asarray(s_inputs)).float()   # [S,C]
        x_pred_t = torch.from_numpy(np.asarray(x_pred)).float()       # [N,3]
        z_aff_t = torch.from_numpy(np.asarray(z_aff)).float()         # [S,S,Cp]
        token_to_rep_atom_t = torch.from_numpy(np.asarray(token_to_rep_atom)).float()  # [S,N]

        # mol_type: [S] 数组，标记每个 token 的类型（0=蛋白，3=配体）
        mol_type_raw = _load(["mol_type"], None)
        if mol_type_raw is not None:
            mol_type = torch.from_numpy(np.asarray(mol_type_raw)).long()
        else:
            # 如果没有 mol_type，默认全部为蛋白（0）
            mol_type = torch.zeros(s_inputs_t.shape[0], dtype=torch.long)

        # iptm: 标量
        iptm_raw = data.get("iptm", None)
        iptm_float = self.record_iptm.get(rid_full, self._extract_iptm_value(data))
        iptm = torch.tensor(float(iptm_float), dtype=torch.float32)
        sample_weight = torch.tensor(self._iptm_weight_from_value(float(iptm_float)), dtype=torch.float32)

        affinity_token_mask = torch.ones((s_inputs_t.shape[0],), dtype=torch.bool)
        feats_token_pad_mask = torch.zeros((s_inputs_t.shape[0],), dtype=torch.bool)
        feats_atom_pad_mask = torch.zeros((x_pred_t.shape[0],), dtype=torch.bool)

        # label
#        if rid_norm not in self.labels:
#            if self.verbose:
#                print(f"[DATASET] Skip {rid_full}: no label")
#            return None

        # === 修改部分：label - 只在需要时加载 ===
        target_affinity = None
        if self.require_labels:
            # 训练模式：必须有标签
            if rid_norm not in self.labels:
                if self.verbose:
                    print(f"[DATASET] Skip {rid_full}: no label")
                return None
            target_value = self.labels[rid_norm]
            if not np.isfinite(target_value):
                if self.verbose:
                    print(f"[DATASET] Skip {rid_full}: label not finite")
                return None
            target_affinity = torch.tensor(float(target_value), dtype=torch.float32)
        else:
            # 推理模式：不需要标签，使用占位符
            target_affinity = torch.tensor(0.0, dtype=torch.float32)
        
        # 调试：确保 target_affinity 不是 None
        if target_affinity is None:
            print(f"[DATASET ERROR] {rid_full}: target_affinity 仍为 None! require_labels={self.require_labels}, labels_count={len(self.labels)}")
        # === 修改结束 ===



#        target_value = self.labels[rid_norm]
#        if not np.isfinite(target_value):
#            if self.verbose:
#                print(f"[DATASET] Skip {rid_full}: label not finite")
#            return None
#        target_affinity = torch.tensor(float(target_value), dtype=torch.float32)

        sample = {
            "s_inputs": s_inputs_t,               # [S, C]
            "x_pred": x_pred_t,                   # [N, 3]
            "z_affinity": z_aff_t,                # [S, S, Cp]
            "mol_type": mol_type,                 # [S] - 0=蛋白, 3=配体
            "affinity_token_mask": affinity_token_mask,
            "feats_token_pad_mask": feats_token_pad_mask,
            "feats_atom_pad_mask": feats_atom_pad_mask,
            "token_to_rep_atom": token_to_rep_atom_t,
            "affinity_mw": torch.tensor(data["affinity_mw"]) if "affinity_mw" in data else torch.tensor(0.0),
            "iptm": iptm,                         # 标量
            "sample_weight": sample_weight,       # ipTM 质量权重
            "target_affinity": target_affinity,
            "target_class_3": torch.tensor(_log_ic50_to_class3_value(float(target_affinity.item())), dtype=torch.long),
            "primary_target": self.primary_targets.get(rid_norm, ""),
            "_record_id": rid_full,
        }
        if self.use_pp_quality_features:
            sample["pp_features"] = torch.from_numpy(
                self.record_pp_features.get(rid_full, np.zeros((5,), dtype=np.float32))
            ).float()
            sample["pp_quality_target"] = torch.from_numpy(
                self.record_pp_quality_target.get(rid_full, np.zeros((6,), dtype=np.float32))
            ).float()

        return sample

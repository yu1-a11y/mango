from pathlib import Path
from typing import Optional, Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset
import csv
import os
import re
import json
from modules.pl_contact_index import contact_index_path, contact_pairs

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

# ===== 富化学表征（方向1 特征增强实验 arm_z2d_pre_rich）=====
# 在 Morgan 2048 基础上追加：MACCS 结构键 + 理化描述符（训练集 z-score 标准化）。
# 设计动机：Morgan 只编码环环境/子结构存在性，缺少数值理化量（logP、极性表面积、
# 可旋转键、HBD/HBA、芳香环计数、部分电荷等），后者是分子胶降解活性的强先验。
MORGAN_FP_SIZE = 2048
MACCS_N_BITS = 166  # MACCS keys 位 1..166（位 0 为占位恒 0，丢弃）

RICH_PHYSCHEM_DESCRIPTORS = [
    "MolWt", "HeavyAtomMolWt", "MolLogP", "MolMR", "TPSA",
    "NumHDonors", "NumHAcceptors", "NumRotatableBonds", "NumHeteroatoms",
    "NumAromaticRings", "NumAliphaticRings", "NumSaturatedRings", "RingCount",
    "FractionCSP3", "NumAtomStereoCenters", "HeavyAtomCount",
    "NumAromaticCarbocycles", "NumAromaticHeterocycles", "NumHeterocycles",
    "LabuteASA", "NumValenceElectrons",
    "MaxAbsPartialCharge", "MaxPartialCharge", "MinPartialCharge",
    "FpDensityMorgan1", "FpDensityMorgan2", "FpDensityMorgan3",
    "fr_Ar_N", "fr_C_O", "fr_amide", "fr_halogen", "fr_Imine",
    "fr_N_O", "fr_Ar_COO",
]
N_PHYSCHEM = len(RICH_PHYSCHEM_DESCRIPTORS)


def rich_fp_dim() -> int:
    """富化学表征总维度 = Morgan + MACCS + 理化描述符。"""
    return MORGAN_FP_SIZE + MACCS_N_BITS + N_PHYSCHEM


def compute_maccs_vector(mol) -> np.ndarray:
    """MACCS 结构键 166 维（0/1）。"""
    from rdkit.Chem import MACCSkeys
    fp = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros((MACCS_N_BITS,), dtype=np.float32)
    for b in fp.GetOnBits():
        if 1 <= b <= MACCS_N_BITS:
            arr[b - 1] = 1.0
    return arr


def compute_physchem_vector(mol) -> np.ndarray:
    """理化描述符原始值（未标准化，NaN/异常 -> 0）。"""
    from rdkit.Chem import Descriptors
    vals = np.zeros((N_PHYSCHEM,), dtype=np.float32)
    for i, name in enumerate(RICH_PHYSCHEM_DESCRIPTORS):
        try:
            v = float(getattr(Descriptors, name)(mol))
            if not np.isfinite(v):
                v = 0.0
            vals[i] = v
        except Exception:
            vals[i] = 0.0
    return vals


def compute_morgan_from_smiles(smiles: str, fp_size: int = MORGAN_FP_SIZE) -> np.ndarray:
    """模块级 Morgan 指纹（与数据集 _morgan_from_smiles 同口径，供评估脚本复用）。"""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    if not smiles or not smiles.strip():
        return np.zeros((fp_size,), dtype=np.float32)
    try:
        generator = AllChem.GetMorganGenerator(radius=2, fpSize=fp_size, includeChirality=True)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros((fp_size,), dtype=np.float32)
        arr = np.zeros((fp_size,), dtype=np.float32)
        bits = list(generator.GetFingerprint(mol).GetOnBits())
        if bits:
            arr[bits] = 1.0
        return arr
    except Exception:
        return np.zeros((fp_size,), dtype=np.float32)


def compute_rich_2d_from_smiles(smiles: str, desc_mean: np.ndarray, desc_std: np.ndarray) -> np.ndarray:
    """模块级富表征 = Morgan + MACCS + 理化(z-score, clip ±5)，供评估脚本复用。

    desc_mean/desc_std 必须来自训练集（与 PrecomputedAffinityDataset 的统计一致）。
    """
    morgan = compute_morgan_from_smiles(smiles, MORGAN_FP_SIZE)
    tail = np.zeros((MACCS_N_BITS + N_PHYSCHEM,), dtype=np.float32)
    if smiles and smiles.strip():
        try:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                maccs = compute_maccs_vector(mol)
                desc = compute_physchem_vector(mol)
                desc = (desc - np.asarray(desc_mean, dtype=np.float32)) / np.asarray(desc_std, dtype=np.float32)
                desc = np.clip(desc, -5.0, 5.0).astype(np.float32)
                tail = np.concatenate([maccs, desc]).astype(np.float32)
        except Exception:
            pass
    return np.concatenate([morgan, tail]).astype(np.float32)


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
        use_2d_features: bool = False,
        use_thermo_features: bool = False,
        thermo_feature_file: Optional[str] = None,
        primary_target_vocab: Optional[List[str]] = None,
        rich_2d: bool = False,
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
        self.record_smiles: Dict[str, str] = {}
        # ---- 2D 辅助特征（Morgan 指纹 + 靶点索引）----
        self.use_2d_features = bool(use_2d_features)
        self.rich_2d = bool(rich_2d)
        self.morgan_fp_size = MORGAN_FP_SIZE
        self.fp_size = rich_fp_dim() if self.rich_2d else MORGAN_FP_SIZE
        self.desc_mean = np.zeros((N_PHYSCHEM,), dtype=np.float32)
        self.desc_std = np.ones((N_PHYSCHEM,), dtype=np.float32)
        self._target_to_index: Dict[str, int] = {}
        self._fp_cache: Dict[str, np.ndarray] = {}
        self._fp_generator = None
        self._external_vocab = sorted({str(x).strip() for x in (primary_target_vocab or []) if str(x).strip()})
        # ---- 热力学 ΔG 辅助特征（单点 MM-GBSA，per-target z-scored）----
        self.use_thermo_features = bool(use_thermo_features)
        self._thermo_cache: Dict[str, np.ndarray] = {}
        if self.use_thermo_features:
            self._thermo_cache = self._load_thermo_cache(thermo_feature_file)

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
                smiles_col = (
                    lower_map.get("molecule_smiles")
                    or lower_map.get("smiles")
                    or lower_map.get("canonical_smiles")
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
                    if smiles_col is not None:
                        self.record_smiles[rid] = str(row.get(smiles_col, "")).strip()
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

        # ---- 2D 特征: 靶点索引 vocab（与模型侧 1-based 约定一致，0 = 未知）----
        if self.use_2d_features:
            vocab = list(self._external_vocab)
            if not vocab:
                vocab = sorted({v for v in self.primary_targets.values() if v})
            self._target_to_index = {name: i + 1 for i, name in enumerate(vocab)}
            if self.verbose:
                print(f"[DATASET] 2D 特征启用: fp size={self.fp_size}, target vocab={len(self._target_to_index)}")

        # ---- 富化学表征: 训练集理化描述符 z-score 统计 ----
        if self.rich_2d:
            self._compute_physchem_stats()
            if self.verbose:
                print(f"[DATASET] 富化学表征启用: Morgan{MORGAN_FP_SIZE}+MACCS{MACCS_N_BITS}+理化{N_PHYSCHEM} = {self.fp_size} 维")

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

        
        # Reuse a validated embedding manifest when the embedding files and label file
        # are unchanged. The one-time index is generated only after this loader has
        # completed its full array/finite-value validation.
        index_path = self.embeddings_dir / ".affinity_embedding_index.json"
        file_signatures = {}
        for f in all_emb_files:
            try:
                st = f.stat()  # follows symlinks, so target changes invalidate the cache
                file_signatures[f.name] = {
                    "realpath": str(f.resolve()), "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                }
            except OSError:
                file_signatures[f.name] = {"missing": True}
        # Split-specific label files may differ in path/content metadata while sharing
        # the same sample IDs; only the normalized ID set controls this file index.
        label_signature = sorted(self.labels.keys()) if self.require_labels else None
        index_signature = {
            "schema": 1, "root": str(self.embeddings_dir.resolve()),
            "max_len": self.max_len, "require_labels": bool(self.require_labels),
            "labels": label_signature, "files": file_signatures,
        }
        cached_records = None
        try:
            with index_path.open("r", encoding="utf-8") as f:
                cache = json.load(f)
            if cache.get("signature") == index_signature and cache.get("validation") == "full_array_scan":
                cached_records = cache.get("records", {})
        except (OSError, ValueError, TypeError):
            pass

        self.record_ids: List[str] = []
        if cached_records is not None:
            if self.verbose:
                print(f"[DATASET INIT] Embedding index cache hit: {index_path}")
            for f in all_emb_files:
                info = cached_records.get(f.name)
                if info is None:
                    continue
                rid_full = info["record_id"]
                rid_norm = _normalize_id(rid_full)
                if self.require_labels and rid_norm not in self.labels:
                    continue
                iptm_value = float(info.get("iptm", 0.0))
                if self.iptm_min_threshold is not None and iptm_value < self.iptm_min_threshold:
                    continue
                self.record_ids.append(rid_full)
                self.record_iptm[rid_full] = iptm_value
                if self.use_pp_quality_features:
                    pp_stats = self._extract_pp_quality_from_structure(rid_full, iptm_value)
                    self.record_pp_features[rid_full] = pp_stats["pp_features"]
                    self.record_pp_quality_target[rid_full] = pp_stats["pp_quality_target"]
        else:
            if self.verbose and index_path.exists():
                print("[DATASET INIT] Embedding index stale or invalid; rescanning embeddings")
            index_records = {}
            for f in all_emb_files:
                fname = f.stem
                if fname.startswith("embeddings_"):
                    rid_full = fname.replace("embeddings_", "")
                elif "_embeddings_" in fname:
                    rid_full = fname
                else:
                    rid_full = fname
                rid_norm = _normalize_id(rid_full)
                if self.require_labels and rid_norm not in self.labels:
                    continue
                try:
                    data = np.load(f, allow_pickle=True)
                except Exception as e:
                    if self.verbose:
                        print(f"[DATASET] Skip {rid_full}: load error {e}")
                    continue
                if not any(k in data for k in ("s_inputs", "s")) or not any(k in data for k in ("x_pred",)) or not any(k in data for k in ("z_affinity", "z")):
                    if self.verbose:
                        print(f"[DATASET] Skip {rid_full}: missing required arrays; available: {list(data.keys())}")
                    continue
                s_inputs = np.asarray(data.get("s_inputs", data.get("s", None)))
                if s_inputs is None:
                    continue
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
                index_records[f.name] = {"record_id": rid_full, "iptm": float(iptm_value)}
                if self.iptm_min_threshold is not None and iptm_value < self.iptm_min_threshold:
                    continue
                self.record_ids.append(rid_full)
                self.record_iptm[rid_full] = iptm_value
                if self.use_pp_quality_features:
                    pp_stats = self._extract_pp_quality_from_structure(rid_full, iptm_value)
                    self.record_pp_features[rid_full] = pp_stats["pp_features"]
                    self.record_pp_quality_target[rid_full] = pp_stats["pp_quality_target"]
            # Cache only after completing the exact full validation pass above.
            try:
                tmp_path = index_path.with_name(index_path.name + f".tmp.{os.getpid()}")
                with tmp_path.open("w", encoding="utf-8") as f:
                    json.dump({"signature": index_signature, "validation": "full_array_scan", "records": index_records}, f)
                os.replace(tmp_path, index_path)
                if self.verbose:
                    print(f"[DATASET INIT] Wrote embedding index: {index_path}")
            except OSError as e:
                if self.verbose:
                    print(f"[DATASET INIT] Could not write embedding index: {e}")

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

    def get_normalized_id_for_index(self, idx: int) -> str:
        return _normalize_id(self.record_ids[idx])
    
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

    def _load_thermo_cache(self, thermo_feature_file: Optional[str]) -> Dict[str, np.ndarray]:
        """加载热力学 ΔG 辅助特征 CSV: 列 = rid,dg_std,has_thermo。

        返回 {rid_norm: np.array([dg_std, has_thermo], dtype=float32)}。
        dg_std 已按靶点在 TRAIN 集统计上 z-score 化（缺 ΔG 的样本不在表内 → [0, 0]）。
        """
        cache: Dict[str, np.ndarray] = {}
        if not thermo_feature_file:
            return cache
        path = Path(thermo_feature_file)
        if not path.exists():
            if self.verbose:
                print(f"[THERMO] 特征文件不存在: {path}（ΔG 全为 0）")
            return cache
        import csv
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                rid = str(int(float(row["rid"])))
                dg_std = float(row["dg_std"])
                has_thermo = float(row.get("has_thermo", 1.0))
                pocket_std = float(row.get("pocket_std", 0.0))
                has_pocket = float(row.get("has_pocket", 0.0))
                cache[_normalize_id(rid)] = np.array(
                    [dg_std, has_thermo, pocket_std, has_pocket], dtype=np.float32)
        if self.verbose:
            print(f"[THERMO] 热力学 ΔG 特征加载: {len(cache)} 条 -> {path}")
        return cache

    def _compute_fingerprint(self, smiles: str) -> np.ndarray:
        """Morgan 指纹 (radius=2, fpSize=2048, includeChirality=True)。

        与 interface_residual_probe_20261103 的冻结 2D LogReg 基线保持同一指纹配置，
        保证 2D 辅助分支与"2D-only 上限"的证据链可比。
        """
        return self._morgan_from_smiles(smiles)

    def _morgan_from_smiles(self, smiles: str) -> np.ndarray:
        if not smiles or not smiles.strip():
            return np.zeros((self.morgan_fp_size,), dtype=np.float32)
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            if self._fp_generator is None:
                self._fp_generator = AllChem.GetMorganGenerator(
                    radius=2, fpSize=self.morgan_fp_size, includeChirality=True
                )
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return np.zeros((self.morgan_fp_size,), dtype=np.float32)
            fp = self._fp_generator.GetFingerprint(mol)
            arr = np.zeros((self.morgan_fp_size,), dtype=np.float32)
            on_bits = list(fp.GetOnBits())
            if on_bits:
                arr[on_bits] = 1.0
            return arr
        except Exception:
            return np.zeros((self.morgan_fp_size,), dtype=np.float32)

    def _compute_physchem_stats(self) -> None:
        """从训练集 split 计算理化描述符 mean/std（z-score 标准化，std=0 -> 1）。"""
        from rdkit import Chem
        vals = []
        for rid in self.record_smiles:
            if self.predefined_splits.get(rid, "train") != "train":
                continue
            smi = self.record_smiles.get(rid, "")
            if not smi or not smi.strip():
                continue
            try:
                mol = Chem.MolFromSmiles(smi)
            except Exception:
                mol = None
            if mol is None:
                continue
            vals.append(compute_physchem_vector(mol))
        if not vals:
            return
        arr = np.stack(vals, axis=0).astype(np.float32)
        self.desc_mean = arr.mean(axis=0).astype(np.float32)
        self.desc_std = arr.std(axis=0).astype(np.float32)
        self.desc_std[self.desc_std < 1e-6] = 1.0

    def _compute_rich_2d(self, smiles: str) -> np.ndarray:
        """富化学表征 = [Morgan 2048 || MACCS 166 || 理化 34(z-score, clip ±5)]。"""
        morgan = self._morgan_from_smiles(smiles)
        tail = np.zeros((MACCS_N_BITS + N_PHYSCHEM,), dtype=np.float32)
        if smiles and smiles.strip():
            try:
                from rdkit import Chem
                mol = Chem.MolFromSmiles(smiles)
                if mol is not None:
                    maccs = compute_maccs_vector(mol)
                    desc = compute_physchem_vector(mol)
                    desc = (desc - self.desc_mean) / self.desc_std
                    desc = np.clip(desc, -5.0, 5.0).astype(np.float32)
                    tail = np.concatenate([maccs, desc]).astype(np.float32)
            except Exception:
                pass
        return np.concatenate([morgan, tail]).astype(np.float32)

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
        if contact_index_path() is not None:
            target_name = self.primary_targets.get(rid_norm, "")
            pair_indices, pair_masks, pair_features = contact_pairs(
                rid_norm, target_name, mol_type, s_inputs_t.shape[0])
            sample["pl_contact_indices"] = pair_indices
            sample["pl_contact_masks"] = pair_masks
            sample["pl_contact_features"] = pair_features
        if self.use_pp_quality_features:
            sample["pp_features"] = torch.from_numpy(
                self.record_pp_features.get(rid_full, np.zeros((5,), dtype=np.float32))
            ).float()
            sample["pp_quality_target"] = torch.from_numpy(
                self.record_pp_quality_target.get(rid_full, np.zeros((6,), dtype=np.float32))
            ).float()
        if self.use_2d_features:
            fp = self._fp_cache.get(rid_norm)
            if fp is None:
                if self.rich_2d:
                    fp = self._compute_rich_2d(self.record_smiles.get(rid_norm, ""))
                else:
                    fp = self._compute_fingerprint(self.record_smiles.get(rid_norm, ""))
                self._fp_cache[rid_norm] = fp
            sample["fp_2d"] = torch.from_numpy(fp).float()          # [fp_size]
            target_name = self.primary_targets.get(rid_norm, "")
            sample["target_idx"] = torch.tensor(
                self._target_to_index.get(target_name, 0), dtype=torch.long
            )  # 标量，0 = 未知靶点
        if self.use_thermo_features:
            # [dg_std, has_thermo, pocket_std, has_pocket]（缺失 → 0）
            dg = self._thermo_cache.get(rid_norm, np.zeros((4,), dtype=np.float32))
            sample["dg_binding"] = torch.from_numpy(dg).float()

        return sample

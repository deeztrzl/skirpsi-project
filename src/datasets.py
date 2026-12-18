"""PyTorch Dataset untuk:
  1) CASIA v2 (Tahap 1: Pre-training)
  2) Dataset lokal e-KTP (Tahap 2: Fine-tuning & Evaluation & Robustness)

Prinsip sesuai proposal:
  - Input gabungan RGB + ELA (6 channel) dengan normalisasi yang konsisten.
  - Augmentasi (kompresi JPEG ulang & perubahan resolusi) HANYA diterapkan pada data latih.
  - ELA SELALU dihitung ulang setelah augmentasi.
  - Dukungan penyeimbangan kelas data latih via class weighting dan/atau oversampling.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .preprocessing import apply_degradation, compute_ela, load_image_rgb

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Statistik normalisasi ImageNet untuk RGB; ELA memakai [0.5, 0.5, 0.5] / [0.5, 0.5, 0.5]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ELA_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
ELA_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)


def build_input_tensor(
    img_rgb: np.ndarray,
    image_size: int = 224,
    ela_quality: int = 95,
    ela_scale_mode: str = "auto",
    ela_scale_factor: float = 10.0,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Hitung ELA pada resolusi citra saat ini, resize RGB & ELA, lalu gabung 6 channel.

    Catatan penting: ELA dihitung SEBELUM resize akhir agar artefak blok kompresi JPEG
    tetap terjaga secara forensik.
    """
    ela_rgb = compute_ela(
        img_rgb,
        jpeg_quality=ela_quality,
        scale_mode=ela_scale_mode,
        scale_factor=ela_scale_factor,
    )

    rgb_res = cv2.resize(img_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    ela_res = cv2.resize(ela_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)

    rgb_f = (rgb_res.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    ela_f = (ela_res.astype(np.float32) / 255.0 - ELA_MEAN) / ELA_STD

    stacked = np.concatenate([rgb_f, ela_f], axis=2)  # (H, W, 6)
    tensor = torch.from_numpy(stacked.transpose(2, 0, 1)).contiguous()  # (6, H, W)
    return tensor, ela_rgb


def _apply_train_augmentation(
    img_rgb: np.ndarray,
    aug_cfg: Dict[str, Any],
) -> np.ndarray:
    """Terapkan augmentasi forensik khusus data latih (sebelum menghitung ulang ELA)."""
    out = img_rgb

    if random.random() < float(aug_cfg.get("horizontal_flip_prob", 0.0)):
        out = np.ascontiguousarray(out[:, ::-1, :])

    scale = None
    jpeg_q = None

    if random.random() < float(aug_cfg.get("resize_prob", 0.5)):
        s_min, s_max = aug_cfg.get("resize_scale_range", [0.5, 0.9])
        scale = random.uniform(float(s_min), float(s_max))

    if random.random() < float(aug_cfg.get("jpeg_recompress_prob", 0.5)):
        q_min, q_max = aug_cfg.get("jpeg_quality_range", [70, 95])
        jpeg_q = random.randint(int(q_min), int(q_max))

    if scale is not None or jpeg_q is not None:
        out = apply_degradation(out, jpeg_quality=jpeg_q, scale=scale)

    return out


class ForgeryDataset(Dataset):
    """Dataset generik RGB + ELA (6 channel) dari DataFrame dengan kolom `image_path` dan `label`."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_size: int = 224,
        ela_cfg: Optional[Dict[str, Any]] = None,
        aug_cfg: Optional[Dict[str, Any]] = None,
        is_train: bool = False,
        degradation: Optional[Dict[str, Any]] = None,
        return_meta: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.image_size = int(image_size)
        self.ela_cfg = ela_cfg or {}
        self.aug_cfg = aug_cfg or {}
        self.is_train = bool(is_train)
        self.degradation = degradation
        self.return_meta = bool(return_meta)

        self.ela_quality = int(self.ela_cfg.get("jpeg_quality", 95))
        self.ela_scale_mode = str(self.ela_cfg.get("scale_mode", "auto"))
        self.ela_scale_factor = float(self.ela_cfg.get("scale_factor", 10.0))

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = str(row["image_path"])
        label = int(row["label"])

        img_rgb = load_image_rgb(img_path)

        # Simulasi degradasi (khusus uji robustness)
        if self.degradation is not None:
            img_rgb = apply_degradation(
                img_rgb,
                jpeg_quality=self.degradation.get("jpeg_quality"),
                scale=self.degradation.get("scale"),
                max_side=self.degradation.get("max_side"),
            )

        # Augmentasi (khusus data latih; ELA selalu dihitung ulang setelahnya)
        if self.is_train and bool(self.aug_cfg.get("enabled", True)):
            img_rgb = _apply_train_augmentation(img_rgb, self.aug_cfg)

        tensor, _ = build_input_tensor(
            img_rgb,
            image_size=self.image_size,
            ela_quality=self.ela_quality,
            ela_scale_mode=self.ela_scale_mode,
            ela_scale_factor=self.ela_scale_factor,
        )
        label_t = torch.tensor(float(label), dtype=torch.float32)

        if self.return_meta:
            meta = {
                "image_path": img_path,
                "label": label,
                "source_id": str(row["source_id"]) if "source_id" in row else "",
                "variant_type": str(row["variant_type"]) if "variant_type" in row else "",
                "sample_id": str(row["sample_id"]) if "sample_id" in row else Path(img_path).stem,
            }
            return tensor, label_t, meta

        return tensor, label_t


def scan_casia_v2(casia_dir: str | Path) -> pd.DataFrame:
    """Pindai struktur folder CASIA v2 (Au = 0/Asli, Tp = 1/Manipulasi).

    Otomatis mengabaikan folder Groundtruth / mask jika ada.
    """
    root = Path(casia_dir)
    if not root.exists():
        raise FileNotFoundError(f"Folder CASIA v2 tidak ditemukan: {root}")

    rows: List[Dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parts_lower = [part.lower() for part in p.relative_to(root).parts[:-1]]
        # Abaikan mask / groundtruth
        if any("groundtruth" in part or "gt" == part or "mask" in part for part in parts_lower):
            continue

        label: Optional[int] = None
        cls_name = ""
        for part in parts_lower:
            if part in ("au", "authentic", "real", "original"):
                label = 0
                cls_name = "authentic"
                break
            if part in ("tp", "tampered", "fake", "forged", "manipulated"):
                label = 1
                cls_name = "manipulated"
                break

        if label is None:
            continue

        rows.append(
            {
                "sample_id": p.stem,
                "source_id": p.stem,
                "image_path": str(p.resolve()),
                "label": label,
                "class_name": cls_name,
                "variant_type": "casia_au" if label == 0 else "casia_tp",
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(
            f"Tidak ditemukan citra valid pada {root}. "
            "Pastikan subfolder bernama 'Au' (asli) dan 'Tp' (manipulasi)."
        )
    return df


def compute_pos_weight(labels: np.ndarray | pd.Series | List[int]) -> float:
    """Hitung pos_weight untuk BCEWithLogitsLoss: n_negative / n_positive."""
    y = np.asarray(labels, dtype=int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 1.0
    return float(n_neg / n_pos)


def make_weighted_sampler(labels: np.ndarray | pd.Series | List[int]) -> WeightedRandomSampler:
    """Bangun WeightedRandomSampler untuk oversampling kelas minoritas."""
    y = np.asarray(labels, dtype=int)
    class_counts = np.bincount(y, minlength=2).astype(np.float64)
    class_counts[class_counts == 0] = 1.0
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[y]
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(y),
        replacement=True,
    )

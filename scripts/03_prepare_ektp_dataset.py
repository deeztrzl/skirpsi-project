"""Tahap CRISP-DM: Data Preparation (Langkah 2) — Quality Check, Cropping OpenCV,
Perhitungan ELA (verifikasi/cache), Pelabelan, dan Pembagian 5-Fold per source_id.

Struktur folder input yang diharapkan (di bawah `data/ektp_raw/`):
  - original/      -> citra e-KTP asli (label=0, variant_type="original")
  - control/       -> citra asli kontrol re-save JPEG (label=0, variant_type="control")
  - manipulated/   -> citra hasil manipulasi (label=1; opsional subfolder splicing/ dan retouching/)

Pola nama berkas yang direkomendasikan agar source_id otomatis terekstrak:
  - KTP_001.jpg
  - KTP_001_ctrl_q85.jpg
  - KTP_001_splice_01_q85.jpg
  - KTP_001_retouch_02_q90.jpg
(Atau gunakan CSV manual dengan kolom image_path,label,source_id via --input_csv.)

Output:
  - data/ektp_processed/cropped/     -> hasil potongan kartu RGB (lossless PNG agar tidak menambah generasi kompresi!)
  - data/ektp_processed/ela_preview/ -> sampel peta ELA kualitas 95% (opsional untuk audit visual)
  - data/ektp_processed/manifest.csv -> daftar lengkap citra & status quality check/crop
  - data/ektp_processed/folds.csv    -> pembagian 5-fold berdasarkan source_id (tidak ada kebocoran identitas)
  - data/ektp_processed/prep_summary.json

Contoh pakai:
  python scripts/03_prepare_ektp_dataset.py --save_ela_preview
  python scripts/03_prepare_ektp_dataset.py --fallback_full_image
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets import IMAGE_EXTENSIONS
from src.preprocessing import (
    check_image_quality,
    compute_ela,
    crop_ektp_card,
    load_image_rgb,
    save_image_rgb,
)
from src.utils import ensure_dir, load_config, save_json

_SOURCE_ID_RE = re.compile(r"^(KTP_\d+)", re.IGNORECASE)


def _infer_source_id(stem: str) -> str:
    m = _SOURCE_ID_RE.match(stem)
    if m:
        return m.group(1).upper()
    # Fallback: ambil segmen sebelum penanda variasi umum
    for token in ("_ctrl", "_control", "_splice", "_retouch", "_manip", "_edit", "_q"):
        idx = stem.lower().find(token)
        if idx > 0:
            return stem[:idx]
    return stem.split("_")[0]


def _infer_variant_type(stem: str, parts_lower: List[str], label: int) -> str:
    if label == 0:
        if any("control" in p or "kontrol" in p for p in parts_lower) or "_ctrl" in stem.lower():
            return "control"
        return "original"
    s = stem.lower()
    if any("splice" in p or "splicing" in p for p in parts_lower) or "splice" in s:
        return "splicing"
    if any("retouch" in p or "retouching" in p or "nik" in p for p in parts_lower) or "retouch" in s:
        return "retouching"
    return "manipulated"


def _collect_raw_entries(ektp_raw_dir: Path, input_csv: Optional[str]) -> pd.DataFrame:
    if input_csv:
        df = pd.read_csv(input_csv)
        required = {"image_path", "label", "source_id"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Kolom wajib tidak lengkap di {input_csv}: {missing}")
        if "variant_type" not in df.columns:
            df["variant_type"] = df["label"].map({0: "original", 1: "manipulated"})
        if "sample_id" not in df.columns:
            df["sample_id"] = df["image_path"].apply(lambda p: Path(p).stem)
        return df

    rows: List[Dict] = []
    for p in sorted(ektp_raw_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parts_lower = [part.lower() for part in p.relative_to(ektp_raw_dir).parts[:-1]]
        label = None
        for part in parts_lower:
            if part in ("original", "authentic", "asli", "real", "control", "kontrol", "original_control"):
                label = 0
                break
            if part in ("manipulated", "tampered", "manipulasi", "palsu", "fake", "splicing", "retouching"):
                label = 1
                break
        if label is None:
            continue
        rows.append(
            {
                "sample_id": p.stem,
                "source_id": _infer_source_id(p.stem),
                "image_path": str(p.resolve()),
                "label": label,
                "variant_type": _infer_variant_type(p.stem, parts_lower, label),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(
            f"Tidak ditemukan citra berlabel di {ektp_raw_dir}. "
            "Gunakan subfolder original/, control/, dan manipulated/ (atau --input_csv)."
        )
    return df


def _assign_5fold_by_source(
    df_valid: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Bagi dataset menjadi 5 fold berdasarkan source_id tanpa kebocoran identitas.

    Untuk setiap putaran test fold k (kolom `fold` == k):
      - Test set : seluruh baris dengan `fold == k`
      - Val set  : 1 fold lain yang diputar secara deterministik (`val_fold = (k + 1) % n_folds`)
      - Train set: n_folds - 2 fold sisanya
    """
    unique_sources = sorted(df_valid["source_id"].astype(str).unique())
    if len(unique_sources) < n_folds:
        raise ValueError(
            f"Jumlah source_id unik ({len(unique_sources)}) lebih sedikit dari n_folds ({n_folds})."
        )

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_sources)
    source_to_fold: Dict[str, int] = {}
    for idx, src_id in enumerate(shuffled):
        source_to_fold[str(src_id)] = int(idx % n_folds)

    out = df_valid.copy()
    out["fold"] = out["source_id"].astype(str).map(source_to_fold)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Quality check, cropping OpenCV, ELA, dan 5-fold split.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--ektp_raw_dir", type=str, default=None)
    parser.add_argument("--input_csv", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--fallback_full_image", action="store_true")
    parser.add_argument("--save_ela_preview", action="store_true")
    parser.add_argument("--skip_quality_filter", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(args.ektp_raw_dir) if args.ektp_raw_dir else Path(cfg["paths"]["ektp_raw_dir"])
    out_dir = Path(args.output_dir) if args.output_dir else Path(cfg["paths"]["ektp_processed_dir"])
    cropped_dir = ensure_dir(out_dir / "cropped")
    ela_dir = ensure_dir(out_dir / "ela_preview") if args.save_ela_preview else None

    cfg_qc = dict(cfg["quality_check"])
    cfg_crop = dict(cfg["card_crop"])
    if args.fallback_full_image:
        cfg_crop["fallback_to_full_image"] = True
    cfg_ela = cfg["ela"]
    n_folds = int(cfg["cv"]["n_folds"])
    seed = int(cfg["seed"])

    entries_df = _collect_raw_entries(raw_dir, args.input_csv)
    manifest_rows: List[Dict] = []

    for _, row in tqdm(entries_df.iterrows(), total=len(entries_df), desc="Preparing e-KTP dataset"):
        raw_path = Path(str(row["image_path"]))
        sample_id = str(row["sample_id"])
        source_id = str(row["source_id"])
        label = int(row["label"])
        variant_type = str(row["variant_type"])

        qc = check_image_quality(raw_path, cfg_qc)
        record: Dict = {
            "sample_id": sample_id,
            "source_id": source_id,
            "raw_image_path": str(raw_path),
            "image_path": "",
            "ela_preview_path": "",
            "label": label,
            "class_name": "authentic" if label == 0 else "manipulated",
            "variant_type": variant_type,
            "orig_width": qc["width"],
            "orig_height": qc["height"],
            "orig_jpeg_quality_est": qc["jpeg_quality"],
            "sharpness_laplacian": qc["sharpness"],
            "mean_brightness": qc["mean_brightness"],
            "qc_status": qc["status"],
            "qc_reasons": ";".join(qc["reasons"]),
            "crop_ok": False,
            "crop_method": "",
            "crop_aspect_ratio": None,
            "included_in_cv": False,
        }

        if not qc["is_assessable"] and not args.skip_quality_filter:
            manifest_rows.append(record)
            continue

        img_rgb = load_image_rgb(raw_path)
        cropped, crop_info = crop_ektp_card(img_rgb, cfg_crop)
        record["crop_ok"] = bool(crop_info["cropped"])
        record["crop_method"] = str(crop_info["method"])
        record["crop_aspect_ratio"] = crop_info["aspect_ratio"]

        if not crop_info["cropped"] or cropped is None:
            manifest_rows.append(record)
            continue

        # Simpan hasil crop sebagai PNG lossless agar tidak menambah generasi kompresi JPEG
        cls_folder = "authentic" if label == 0 else "manipulated"
        crop_path = ensure_dir(cropped_dir / cls_folder) / f"{sample_id}.png"
        save_image_rgb(cropped, crop_path)
        record["image_path"] = str(crop_path.resolve())
        record["included_in_cv"] = True

        if ela_dir is not None:
            ela_rgb = compute_ela(
                cropped,
                jpeg_quality=int(cfg_ela["jpeg_quality"]),
                scale_mode=str(cfg_ela["scale_mode"]),
                scale_factor=float(cfg_ela["scale_factor"]),
            )
            ela_path = ensure_dir(ela_dir / cls_folder) / f"{sample_id}_ela.png"
            save_image_rgb(ela_rgb, ela_path)
            record["ela_preview_path"] = str(ela_path.resolve())

        manifest_rows.append(record)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_csv = out_dir / "manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False, encoding="utf-8")

    valid_df = manifest_df[manifest_df["included_in_cv"]].copy()
    summary = {
        "total_raw": int(len(manifest_df)),
        "total_qc_unassessable": int((manifest_df["qc_status"] != "memadai").sum()),
        "total_crop_failed": int(((manifest_df["qc_status"] == "memadai") & (~manifest_df["crop_ok"])).sum()),
        "total_included_in_cv": int(len(valid_df)),
        "included_class_counts": valid_df["class_name"].value_counts().to_dict(),
        "included_variant_counts": valid_df["variant_type"].value_counts().to_dict(),
        "unique_source_ids": int(valid_df["source_id"].nunique()) if not valid_df.empty else 0,
        "manifest_csv": str(manifest_csv),
    }

    if not valid_df.empty and valid_df["source_id"].nunique() >= n_folds:
        folds_df = _assign_5fold_by_source(valid_df, n_folds=n_folds, seed=seed)
        folds_csv = out_dir / "folds.csv"
        folds_df.to_csv(folds_csv, index=False, encoding="utf-8")
        summary["folds_csv"] = str(folds_csv)
        summary["fold_summary"] = {
            f"fold_{k}": {
                "n_samples": int((folds_df["fold"] == k).sum()),
                "n_sources": int(folds_df.loc[folds_df["fold"] == k, "source_id"].nunique()),
                "n_authentic": int(((folds_df["fold"] == k) & (folds_df["label"] == 0)).sum()),
                "n_manipulated": int(((folds_df["fold"] == k) & (folds_df["label"] == 1)).sum()),
            }
            for k in range(n_folds)
        }
        print(f"[OK] folds.csv dibuat ({n_folds} fold tanpa kebocoran source_id): {folds_csv}")
    else:
        print(
            f"[WARN] Belum cukup source_id unik untuk membagi {n_folds} fold "
            f"(ditemukan {valid_df['source_id'].nunique() if not valid_df.empty else 0})."
        )

    save_json(summary, out_dir / "prep_summary.json")
    print(
        f"[SELESAI] Raw={summary['total_raw']} | "
        f"Tidak dapat dinilai={summary['total_qc_unassessable']} | "
        f"Gagal crop={summary['total_crop_failed']} | "
        f"Masuk CV={summary['total_included_in_cv']}"
    )


if __name__ == "__main__":
    main()

"""Tahap CRISP-DM: Data Understanding.

Memeriksa dan mendokumentasikan karakteristik dataset CASIA v2 dan/atau dataset
lokal e-KTP:
  - jumlah citra per kelas
  - distribusi resolusi (lebar x tinggi) & rasio aspek
  - estimasi kualitas kompresi JPEG (dari quantization table)
  - informasi perangkat/kamera (EXIF non-identitas, sebelum dihapus)
  - kondisi pencahayaan (rata-rata & std kecerahan)
  - ketajaman / blur (variansi Laplacian)
  - status kelayakan awal ("memadai" vs "tidak dapat dinilai")

Contoh pakai:
  python scripts/01_data_understanding.py --target both
  python scripts/01_data_understanding.py --target casia
  python scripts/01_data_understanding.py --target ektp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets import IMAGE_EXTENSIONS, scan_casia_v2
from src.preprocessing import check_image_quality, extract_safe_exif_summary
from src.utils import ensure_dir, load_config, save_json


def _scan_ektp_raw(ektp_dir: Path) -> pd.DataFrame:
    """Pindai folder ektp_raw (mendukung subfolder original/asli dan manipulated/palsu)."""
    rows: List[Dict] = []
    for p in sorted(ektp_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parts_lower = [part.lower() for part in p.relative_to(ektp_dir).parts[:-1]]
        label = None
        cls_name = "unknown"
        variant_type = "unknown"
        for part in parts_lower:
            if part in ("original", "authentic", "asli", "real"):
                label = 0
                cls_name = "authentic"
                variant_type = "original"
                break
            if part in ("control", "kontrol", "original_control", "asli_kontrol"):
                label = 0
                cls_name = "authentic"
                variant_type = "control"
                break
            if part in ("manipulated", "tampered", "manipulasi", "palsu", "fake", "splicing", "retouching"):
                label = 1
                cls_name = "manipulated"
                variant_type = part if part in ("splicing", "retouching") else "manipulated"
                break
        rows.append(
            {
                "sample_id": p.stem,
                "image_path": str(p.resolve()),
                "label": label,
                "class_name": cls_name,
                "variant_type": variant_type,
            }
        )
    return pd.DataFrame(rows)


def _lighting_bucket(mean_brightness: float) -> str:
    if mean_brightness < 85:
        return "gelap"
    if mean_brightness > 175:
        return "terang"
    return "normal"


def _analyze_dataframe(
    df: pd.DataFrame,
    name: str,
    cfg_qc: Dict,
    out_dir: Path,
) -> Dict:
    ensure_dir(out_dir)
    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Inspect {name}"):
        path = Path(row["image_path"])
        qc = check_image_quality(path, cfg_qc)
        exif = extract_safe_exif_summary(path)
        w, h = qc["width"], qc["height"]
        records.append(
            {
                "sample_id": row["sample_id"],
                "filename": path.name,
                "class_name": row["class_name"],
                "label": row["label"],
                "variant_type": row["variant_type"],
                "format": qc["format"],
                "width": w,
                "height": h,
                "aspect_ratio": round(w / h, 3) if h > 0 else 0.0,
                "jpeg_quality_est": qc["jpeg_quality"],
                "sharpness_laplacian": qc["sharpness"],
                "mean_brightness": qc["mean_brightness"],
                "std_brightness": qc["std_brightness"],
                "lighting_category": _lighting_bucket(qc["mean_brightness"]),
                "status": qc["status"],
                "is_assessable": qc["is_assessable"],
                "reject_reasons": ";".join(qc["reasons"]),
                "device_make": exif["device_make"],
                "device_model": exif["device_model"],
                "software": exif["software"],
                "has_exif": exif["has_exif"],
                "file_size_kb": round(path.stat().st_size / 1024.0, 2) if path.exists() else 0.0,
            }
        )

    res_df = pd.DataFrame(records)
    csv_path = out_dir / f"{name}_inspection.csv"
    res_df.to_csv(csv_path, index=False, encoding="utf-8")

    # Ringkasan statistik
    summary: Dict = {
        "dataset": name,
        "total_images": int(len(res_df)),
        "class_counts": res_df["class_name"].value_counts(dropna=False).to_dict(),
        "variant_counts": res_df["variant_type"].value_counts(dropna=False).to_dict(),
        "format_counts": res_df["format"].value_counts(dropna=False).to_dict(),
        "status_counts": res_df["status"].value_counts(dropna=False).to_dict(),
        "lighting_counts": res_df["lighting_category"].value_counts(dropna=False).to_dict(),
        "resolution": {
            "width_min": int(res_df["width"].min()) if len(res_df) else 0,
            "width_median": float(res_df["width"].median()) if len(res_df) else 0.0,
            "width_max": int(res_df["width"].max()) if len(res_df) else 0,
            "height_min": int(res_df["height"].min()) if len(res_df) else 0,
            "height_median": float(res_df["height"].median()) if len(res_df) else 0.0,
            "height_max": int(res_df["height"].max()) if len(res_df) else 0,
        },
        "jpeg_quality_est": {
            "non_null_count": int(res_df["jpeg_quality_est"].notna().sum()),
            "min": float(res_df["jpeg_quality_est"].dropna().min()) if res_df["jpeg_quality_est"].notna().any() else None,
            "median": float(res_df["jpeg_quality_est"].dropna().median()) if res_df["jpeg_quality_est"].notna().any() else None,
            "max": float(res_df["jpeg_quality_est"].dropna().max()) if res_df["jpeg_quality_est"].notna().any() else None,
        },
        "sharpness_laplacian": {
            "min": float(res_df["sharpness_laplacian"].min()) if len(res_df) else 0.0,
            "median": float(res_df["sharpness_laplacian"].median()) if len(res_df) else 0.0,
            "max": float(res_df["sharpness_laplacian"].max()) if len(res_df) else 0.0,
        },
        "device_models_top10": res_df["device_model"].dropna().value_counts().head(10).to_dict(),
        "software_top10": res_df["software"].dropna().value_counts().head(10).to_dict(),
        "inspection_csv": str(csv_path),
    }

    save_json(summary, out_dir / f"{name}_summary.json")
    _plot_distributions(res_df, name, out_dir / f"{name}_distributions.png")
    return summary


def _plot_distributions(df: pd.DataFrame, name: str, save_path: Path) -> None:
    if df.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"Distribusi Data Understanding: {name}", fontsize=13, fontweight="bold")

    # 1. Jumlah per kelas
    counts = df["class_name"].value_counts()
    axes[0, 0].bar(counts.index.astype(str), counts.values, color=["#2b8a3e", "#c92a2a", "#868e96"][: len(counts)])
    axes[0, 0].set_title("Jumlah Citra per Kelas")
    axes[0, 0].set_ylabel("Jumlah")
    for idx, val in enumerate(counts.values):
        axes[0, 0].text(idx, val, str(val), ha="center", va="bottom")

    # 2. Estimasi kualitas JPEG
    q_vals = df["jpeg_quality_est"].dropna()
    if len(q_vals) > 0:
        axes[0, 1].hist(q_vals, bins=20, color="#1971c2", edgecolor="white")
        axes[0, 1].set_title("Distribusi Estimasi Kualitas JPEG")
        axes[0, 1].set_xlabel("Estimasi Kualitas (IJG)")
    else:
        axes[0, 1].text(0.5, 0.5, "Tidak ada data JPEG quantization table", ha="center", va="center")
        axes[0, 1].set_title("Distribusi Estimasi Kualitas JPEG")

    # 3. Kecerahan rata-rata
    axes[1, 0].hist(df["mean_brightness"].dropna(), bins=20, color="#f08c00", edgecolor="white")
    axes[1, 0].set_title("Distribusi Kecerahan (Kondisi Pencahayaan)")
    axes[1, 0].set_xlabel("Mean Grayscale (0-255)")

    # 4. Skor ketajaman (Laplacian)
    sharp = df["sharpness_laplacian"].clip(upper=df["sharpness_laplacian"].quantile(0.98) if len(df) > 5 else None)
    axes[1, 1].hist(sharp.dropna(), bins=20, color="#5f3dc4", edgecolor="white")
    axes[1, 1].set_title("Distribusi Ketajaman (Variansi Laplacian, p98 clipped)")
    axes[1, 1].set_xlabel("Variansi Laplacian")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspeksi dan dokumentasi kualitas dataset.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--target", choices=["casia", "ektp", "both"], default="both")
    parser.add_argument("--casia_dir", type=str, default=None)
    parser.add_argument("--ektp_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir) if args.out_dir else Path(cfg["paths"]["outputs_dir"]) / "data_understanding"
    cfg_qc = cfg["quality_check"]

    if args.target in ("casia", "both"):
        casia_dir = Path(args.casia_dir) if args.casia_dir else Path(cfg["paths"]["casia_dir"])
        if casia_dir.exists():
            try:
                casia_df = scan_casia_v2(casia_dir)
                summary = _analyze_dataframe(casia_df, "casia_v2", cfg_qc, out_dir)
                print(f"[CASIA v2] Total={summary['total_images']} | Kelas={summary['class_counts']} | Status={summary['status_counts']}")
            except Exception as e:
                print(f"[WARN] Inspeksi CASIA v2 dilewati: {e}")
        else:
            print(f"[INFO] Folder CASIA v2 belum ada: {casia_dir}")

    if args.target in ("ektp", "both"):
        ektp_dir = Path(args.ektp_dir) if args.ektp_dir else Path(cfg["paths"]["ektp_raw_dir"])
        if ektp_dir.exists():
            ektp_df = _scan_ektp_raw(ektp_dir)
            if not ektp_df.empty:
                summary = _analyze_dataframe(ektp_df, "ektp_raw", cfg_qc, out_dir)
                print(f"[e-KTP Raw] Total={summary['total_images']} | Kelas={summary['class_counts']} | Status={summary['status_counts']}")
            else:
                print(f"[INFO] Belum ada file citra pada: {ektp_dir}")
        else:
            print(f"[INFO] Folder e-KTP raw belum ada: {ektp_dir}")


if __name__ == "__main__":
    main()

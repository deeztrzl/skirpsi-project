"""Tahap CRISP-DM: Data Preparation (Langkah 1) — Anonimisasi & Citra Asli Kontrol.

Fungsi:
  1) Anonimisasi nama berkas e-KTP asli menjadi ID netral (mis. KTP_001.jpg)
     dan menghapus seluruh metadata EXIF/identitas dari berkas hasil salinan.
     Tabel pemetaan disimpan terpisah pada folder privat (data/private_mapping/).
  2) Membuat variasi **citra asli kontrol** dengan menyimpan ulang citra asli
     pada kualitas JPEG yang sama (default: 75, 80, 85, 90, 95) tanpa diedit,
     agar model tidak membedakan kelas asli vs manipulasi hanya dari riwayat kompresi.

Catatan privasi:
  - Berkas mentah asli tidak dihapus atau ditimpa (disalin ke folder output).
  - Folder data/private_mapping/ sudah masuk .gitignore; jangan dipublikasikan
    dan hapus permanen setelah dinyatakan lulus.

Contoh pakai:
  # 1) Anonimisasi citra asli
  python scripts/02_anonymize_and_control.py anonymize ^
      --input_dir data/ektp_raw/original_named ^
      --output_dir data/ektp_raw/original

  # 2) Buat citra asli kontrol (kompresi ulang JPEG 75%..95%)
  python scripts/02_anonymize_and_control.py make_control ^
      --original_dir data/ektp_raw/original ^
      --output_dir data/ektp_raw/control
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import pandas as pd
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets import IMAGE_EXTENSIONS
from src.preprocessing import estimate_jpeg_quality, load_image_rgb, save_image_rgb
from src.utils import ensure_dir, load_config


def cmd_anonymize(args: argparse.Namespace, cfg: dict) -> None:
    in_dir = Path(args.input_dir)
    out_dir = ensure_dir(args.output_dir)
    map_dir = ensure_dir(cfg["paths"]["private_mapping_dir"])

    if not in_dir.exists():
        raise FileNotFoundError(f"Folder input tidak ditemukan: {in_dir}")

    files = sorted([p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
    if not files:
        raise ValueError(f"Tidak ada citra ditemukan pada: {in_dir}")

    records = []
    for idx, src in enumerate(tqdm(files, desc="Anonymizing & stripping EXIF"), start=1):
        anon_id = f"{args.prefix}_{idx:03d}"
        ext = ".jpg" if args.force_jpg else src.suffix.lower()
        dst = out_dir / f"{anon_id}{ext}"

        img_rgb = load_image_rgb(src)
        orig_q = estimate_jpeg_quality(src)
        save_q = orig_q if (orig_q is not None and ext in (".jpg", ".jpeg")) else args.jpeg_quality
        save_image_rgb(img_rgb, dst, jpeg_quality=save_q)

        records.append(
            {
                "source_id": anon_id,
                "original_filename": src.name,
                "anonymized_filename": dst.name,
                "orig_jpeg_quality_est": orig_q,
                "saved_jpeg_quality": save_q if ext in (".jpg", ".jpeg") else None,
            }
        )

    map_csv = map_dir / "anonymization_mapping.csv"
    pd.DataFrame(records).to_csv(map_csv, index=False, encoding="utf-8")
    print(f"[OK] {len(records)} citra dianonimisasi & dibersihkan EXIF ke: {out_dir}")
    print(f"[PRIVAT] Tabel mapping disimpan di: {map_csv} (jangan dipublikasikan!)")


def cmd_make_control(args: argparse.Namespace, cfg: dict) -> None:
    orig_dir = Path(args.original_dir)
    out_dir = ensure_dir(args.output_dir)

    if not orig_dir.exists():
        raise FileNotFoundError(f"Folder citra asli tidak ditemukan: {orig_dir}")

    if args.qualities:
        qualities: List[int] = [int(q.strip()) for q in args.qualities.split(",") if q.strip()]
    else:
        qualities = [int(q) for q in cfg["control_images"]["jpeg_qualities"]]

    files = sorted([p for p in orig_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
    if not files:
        raise ValueError(f"Tidak ada citra ditemukan pada: {orig_dir}")

    created = 0
    for src in tqdm(files, desc="Creating JPEG control images"):
        source_id = src.stem
        img_rgb = load_image_rgb(src)
        for q in qualities:
            dst = out_dir / f"{source_id}_ctrl_q{q}.jpg"
            save_image_rgb(img_rgb, dst, jpeg_quality=q)
            created += 1

    print(f"[OK] {created} citra asli kontrol (JPEG Q={qualities}) dibuat di: {out_dir}")
    print(
        "[INFO] Untuk penamaan manipulasi di Adobe Photoshop, disarankan mengikuti pola:\n"
        "       KTP_001_splice_01_q85.jpg  atau  KTP_001_retouch_01_q90.jpg\n"
        "       agar script 03_prepare_ektp_dataset.py otomatis mengenali source_id = KTP_001."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Anonimisasi e-KTP & pembuatan citra asli kontrol.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_anon = sub.add_parser("anonymize", help="Rename anonim & hapus metadata EXIF.")
    p_anon.add_argument("--input_dir", type=str, required=True)
    p_anon.add_argument("--output_dir", type=str, required=True)
    p_anon.add_argument("--prefix", type=str, default="KTP")
    p_anon.add_argument("--jpeg_quality", type=int, default=95)
    p_anon.add_argument("--force_jpg", action="store_true")

    p_ctrl = sub.add_parser("make_control", help="Buat citra asli kontrol (re-save JPEG).")
    p_ctrl.add_argument("--original_dir", type=str, required=True)
    p_ctrl.add_argument("--output_dir", type=str, required=True)
    p_ctrl.add_argument(
        "--qualities",
        type=str,
        default=None,
        help="Daftar kualitas JPEG dipisah koma, mis. 75,80,85,90,95",
    )

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "anonymize":
        cmd_anonymize(args, cfg)
    elif args.command == "make_control":
        cmd_make_control(args, cfg)


if __name__ == "__main__":
    main()

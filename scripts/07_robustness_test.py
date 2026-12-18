"""Tahap CRISP-DM: Evaluation — Uji Robustness terhadap Kompresi Ulang & Perubahan Resolusi.

Meniru kondisi citra e-KTP yang dikirim ulang lewat aplikasi pesan / media sosial:
  - Kompresi JPEG ulang (Q90, Q80, Q70, Q60, Q50)
  - Perubahan resolusi (scale 0.75, 0.50)
  - Kombinasi resize + kompresi ulang (max_side 1600/1280/1024 + JPEG Q70..Q80)

Untuk setiap skenario:
  - Degradasi diterapkan pada citra RGB data uji tiap fold
  - ELA dihitung ulang pada kualitas 95% setelah degradasi
  - Inferensi menggunakan model terbaik & threshold validasi (FAR <= 2%) dari masing-masing fold
  - Metrik yang dilaporkan sama dengan evaluasi utama: Accuracy, Precision, Recall, F1, FAR, FRR, ROC-AUC
  - Juga mencatat jumlah citra yang melewati batas bawah kualitas ("tidak dapat dinilai")

Contoh pakai:
  python scripts/07_robustness_test.py
  python scripts/07_robustness_test.py --run_dir outputs/finetune_ektp --out_dir outputs/robustness
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets import ForgeryDataset
from src.metrics import compute_binary_metrics
from src.model import build_model
from src.preprocessing import apply_degradation, compute_sharpness_laplacian, load_image_rgb
from src.utils import ensure_dir, get_device, load_checkpoint, load_config, save_json


def _count_unassessable_after_degradation(
    df: pd.DataFrame,
    scenario: Dict,
    cfg_qc: Dict,
) -> int:
    min_w = int(cfg_qc.get("min_width", 400))
    min_h = int(cfg_qc.get("min_height", 250))
    min_q = cfg_qc.get("min_jpeg_quality", 50)
    min_sharp = float(cfg_qc.get("min_sharpness_laplacian", 40.0))

    jpeg_q = scenario.get("jpeg_quality")
    scale = scenario.get("scale")
    max_side = scenario.get("max_side")

    count = 0
    for path in df["image_path"]:
        img = load_image_rgb(path)
        deg = apply_degradation(img, jpeg_quality=jpeg_q, scale=scale, max_side=max_side)
        h, w = deg.shape[:2]
        sharp = compute_sharpness_laplacian(deg)
        bad_res = w < min_w or h < min_h
        bad_q = jpeg_q is not None and min_q is not None and int(jpeg_q) < int(min_q)
        bad_blur = sharp < min_sharp
        if bad_res or bad_q or bad_blur:
            count += 1
    return count


def _plot_robustness_summary(res_df: pd.DataFrame, save_path: Path) -> None:
    if res_df.empty:
        return
    x = np.arange(len(res_df))
    labels = res_df["scenario"].tolist()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True)
    fig.suptitle("Uji Robustness: Kompresi JPEG Ulang & Perubahan Resolusi", fontsize=13, fontweight="bold")

    axes[0].plot(x, res_df["accuracy"], marker="o", label="Accuracy", lw=2)
    axes[0].plot(x, res_df["f1_score"], marker="s", label="F1-score", lw=2)
    axes[0].plot(x, res_df["roc_auc"], marker="^", label="ROC-AUC", lw=2)
    axes[0].set_ylabel("Skor")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(loc="lower left")
    axes[0].grid(alpha=0.3)

    axes[1].plot(x, res_df["far"] * 100.0, marker="o", color="#c92a2a", label="FAR (%)", lw=2)
    axes[1].plot(x, res_df["frr"] * 100.0, marker="s", color="#1971c2", label="FRR (%)", lw=2)
    axes[1].axhline(2.0, linestyle="--", color="#e67700", label="Target FAR <= 2.0%")
    axes[1].set_ylabel("Persentase (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=28, ha="right")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


@torch.no_grad()
def _infer_fold_scenario(
    model: torch.nn.Module,
    test_df: pd.DataFrame,
    scenario: Dict,
    img_size: int,
    ela_cfg: Dict,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    ds = ForgeryDataset(
        test_df,
        image_size=img_size,
        ela_cfg=ela_cfg,
        aug_cfg=None,
        is_train=False,
        degradation=scenario,
        return_meta=False,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probs = []
    labels = []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        p = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
    return np.concatenate(labels).astype(int), np.concatenate(probs).astype(float)


def main() -> None:
    parser = argparse.ArgumentParser(description="Uji robustness model terhadap kompresi ulang & resize.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--folds_csv", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(prefer_cuda=True)

    run_dir = Path(args.run_dir) if args.run_dir else Path(cfg["finetune"]["save_dir"])
    folds_csv = Path(args.folds_csv) if args.folds_csv else Path(cfg["paths"]["ektp_splits_csv"])
    out_dir = ensure_dir(args.out_dir or cfg["robustness"]["save_dir"])
    scenarios: List[Dict] = cfg["robustness"]["scenarios"]

    if not folds_csv.exists():
        raise FileNotFoundError(f"folds.csv tidak ditemukan: {folds_csv}")
    folds_df = pd.read_csv(folds_csv)

    fold_dirs = sorted([p for p in run_dir.glob("fold_*") if p.is_dir() and (p / "best_model.pt").exists()])
    if not fold_dirs:
        raise FileNotFoundError(f"Tidak ditemukan best_model.pt pada {run_dir}")

    # Muat model & threshold validasi per fold sekali saja
    fold_models = []
    for fd in fold_dirs:
        ckpt = load_checkpoint(fd / "best_model.pt", device=device)
        fold_idx = int(ckpt["fold"])
        model = build_model(ckpt["model_cfg"], pretrained_override=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        tau = float(ckpt.get("val_threshold", 0.5))
        img_size = int(ckpt["model_cfg"]["image_size"])
        ela_cfg = ckpt.get("ela_cfg", cfg["ela"])
        test_df = folds_df[folds_df["fold"] == fold_idx].reset_index(drop=True)
        fold_models.append((fold_idx, model, tau, img_size, ela_cfg, test_df))

    pooled_rows: List[Dict] = []
    detail_rows: List[Dict] = []

    for sc in tqdm(scenarios, desc="Robustness scenarios"):
        sc_name = sc["name"]
        all_y_true = []
        all_y_prob = []
        all_y_pred = []
        total_unassessable = 0

        for fold_idx, model, tau, img_size, ela_cfg, test_df in fold_models:
            yt, yp = _infer_fold_scenario(
                model, test_df, sc, img_size, ela_cfg, args.batch_size, device
            )
            ypred = (yp >= tau).astype(int)
            unass = _count_unassessable_after_degradation(test_df, sc, cfg["quality_check"])
            total_unassessable += unass

            m = compute_binary_metrics(yt, yp, threshold=tau)
            detail_rows.append(
                {
                    "scenario": sc_name,
                    "fold": fold_idx,
                    "threshold": tau,
                    "jpeg_quality": sc.get("jpeg_quality"),
                    "scale": sc.get("scale"),
                    "max_side": sc.get("max_side"),
                    "unassessable_count": unass,
                    **m,
                }
            )
            all_y_true.append(yt)
            all_y_prob.append(yp)
            all_y_pred.append(ypred)

        yt_all = np.concatenate(all_y_true)
        yp_all = np.concatenate(all_y_prob)
        ypred_all = np.concatenate(all_y_pred)

        tn = int(((yt_all == 0) & (ypred_all == 0)).sum())
        fp = int(((yt_all == 0) & (ypred_all == 1)).sum())
        fn = int(((yt_all == 1) & (ypred_all == 0)).sum())
        tp = int(((yt_all == 1) & (ypred_all == 1)).sum())
        acc = float((tp + tn) / max(len(yt_all), 1))
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        far = float(fn / (tp + fn)) if (tp + fn) > 0 else float("nan")
        frr = float(fp / (tn + fp)) if (tn + fp) > 0 else float("nan")
        auc = compute_binary_metrics(yt_all, yp_all, threshold=0.5)["roc_auc"]

        pooled_rows.append(
            {
                "scenario": sc_name,
                "jpeg_quality": sc.get("jpeg_quality"),
                "scale": sc.get("scale"),
                "max_side": sc.get("max_side"),
                "n_samples": int(len(yt_all)),
                "unassessable_count": int(total_unassessable),
                "unassessable_pct": round(100.0 * total_unassessable / max(len(yt_all), 1), 2),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "far": far,
                "frr": frr,
                "roc_auc": auc,
            }
        )

    pooled_df = pd.DataFrame(pooled_rows)
    detail_df = pd.DataFrame(detail_rows)
    pooled_df.to_csv(out_dir / "robustness_pooled.csv", index=False)
    detail_df.to_csv(out_dir / "robustness_per_fold.csv", index=False)
    save_json({"scenarios": pooled_rows}, out_dir / "robustness_summary.json")
    _plot_robustness_summary(pooled_df, out_dir / "robustness_plot.png")

    print("\n=== RINGKASAN UJI ROBUSTNESS (POOLED OOF) ===")
    for _, r in pooled_df.iterrows():
        print(
            f"{r['scenario']:<18} | Acc={r['accuracy']:.4f} F1={r['f1_score']:.4f} "
            f"FAR={r['far']*100:5.2f}% FRR={r['frr']*100:5.2f}% "
            f"Unassess={r['unassessable_count']}/{r['n_samples']}"
        )
    print(f"[OK] Hasil disimpan di: {out_dir}")


if __name__ == "__main__":
    main()

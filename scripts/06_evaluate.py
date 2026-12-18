"""Tahap CRISP-DM: Evaluation — Kinerja Klasifikasi 5-Fold CV.

Mengagregasi prediksi validasi & uji dari seluruh fold (`outputs/finetune_ektp/fold_*/`):
  - Confusion Matrix (pooled OOF dan per-fold)
  - Accuracy, Precision, Recall, F1-score, ROC-AUC
  - FAR & FRR menggunakan threshold dari DATA VALIDASI agar FAR <= 2.0%
  - Perbandingan dengan threshold default 0.5
  - Analisis error per variant_type (original, control, splicing, retouching)
  - Visualisasi: confusion_matrix.png, roc_curve.png, far_frr_curve.png

Contoh pakai:
  python scripts/06_evaluate.py
  python scripts/06_evaluate.py --run_dir outputs/finetune_ektp --out_dir outputs/evaluation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.metrics import compute_binary_metrics, compute_far_frr_curve
from src.utils import ensure_dir, load_config, load_json, save_json


def _plot_confusion_matrix(tn: int, fp: int, fn: int, tp: int, save_path: Path, title: str) -> None:
    mat = np.array([[tn, fp], [fn, tp]], dtype=int)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(mat, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    labels = ["Asli (0)", "Manipulasi (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title, fontsize=11, fontweight="bold")

    thresh = mat.max() / 2.0 if mat.max() > 0 else 0.5
    notes = [["TN", "FP (FRR)"], ["FN (FAR)", "TP"]]
    for i in range(2):
        for j in range(2):
            color = "white" if mat[i, j] > thresh else "black"
            ax.text(
                j,
                i,
                f"{mat[i, j]}\n({notes[i][j]})",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
    plt.tight_layout()
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


def _plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, auc: float, save_path: Path) -> None:
    if len(np.unique(y_true)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.plot(fpr, tpr, color="#1971c2", lw=2, label=f"MobileNetV2+CBAM (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1)
    ax.set_xlabel("False Positive Rate (FRR)")
    ax.set_ylabel("True Positive Rate (Recall Manipulasi)")
    ax.set_title("Kurva ROC (Pooled 5-Fold Out-of-Fold)", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


def _plot_far_frr(y_true: np.ndarray, y_prob: np.ndarray, max_far: float, mean_tau: float, save_path: Path) -> None:
    curve = compute_far_frr_curve(y_true, y_prob, grid_steps=201)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.plot(curve["thresholds"], curve["far"] * 100.0, label="FAR (%) — Palsu lolos diterima", color="#c92a2a", lw=2)
    ax.plot(curve["thresholds"], curve["frr"] * 100.0, label="FRR (%) — Asli salah ditolak", color="#1971c2", lw=2)
    ax.axhline(max_far * 100.0, linestyle="--", color="#e67700", label=f"Target FAR <= {max_far*100:.1f}%")
    ax.axvline(mean_tau, linestyle=":", color="#2b8a3e", label=f"Mean Threshold Val ({mean_tau:.3f})")
    ax.set_xlabel("Threshold P(manipulasi)")
    ax.set_ylabel("Persentase (%)")
    ax.set_ylim(-2, 102)
    ax.set_title("Kurva FAR & FRR terhadap Threshold (Pooled OOF)", fontsize=11, fontweight="bold")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi agregat 5-fold cross-validation.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = Path(args.run_dir) if args.run_dir else Path(cfg["finetune"]["save_dir"])
    out_dir = ensure_dir(args.out_dir or cfg["evaluation"]["save_dir"])
    max_far = float(cfg["evaluation"].get("target_max_far", 0.02))

    fold_dirs = sorted([p for p in run_dir.glob("fold_*") if p.is_dir() and (p / "test_predictions.csv").exists()])
    if not fold_dirs:
        raise FileNotFoundError(
            f"Tidak ditemukan prediksi fold pada {run_dir}. Jalankan scripts/05_finetune_ektp.py terlebih dahulu."
        )

    per_fold_rows: List[Dict] = []
    all_test_preds: List[pd.DataFrame] = []

    for fd in fold_dirs:
        summary = load_json(fd / "fold_summary.json")
        test_df = pd.read_csv(fd / "test_predictions.csv")
        all_test_preds.append(test_df)

        m_tau = summary["test_metrics_at_val_threshold"]
        m_05 = summary["test_metrics_at_05"]
        per_fold_rows.append(
            {
                "fold": summary["fold"],
                "val_threshold": summary["val_threshold"],
                "val_far": summary["val_metrics_at_threshold"]["far"],
                "val_frr": summary["val_metrics_at_threshold"]["frr"],
                "val_target_satisfied": summary["val_metrics_at_threshold"].get("target_satisfied", False),
                "test_n": m_tau["n_samples"],
                "test_tn": m_tau["tn"],
                "test_fp": m_tau["fp"],
                "test_fn": m_tau["fn"],
                "test_tp": m_tau["tp"],
                "test_accuracy": m_tau["accuracy"],
                "test_precision": m_tau["precision"],
                "test_recall": m_tau["recall"],
                "test_f1": m_tau["f1_score"],
                "test_far": m_tau["far"],
                "test_frr": m_tau["frr"],
                "test_auc": m_tau["roc_auc"],
                "test_f1_at_05": m_05["f1_score"],
                "test_far_at_05": m_05["far"],
                "test_frr_at_05": m_05["frr"],
            }
        )

    per_fold_df = pd.DataFrame(per_fold_rows).sort_values("fold").reset_index(drop=True)
    per_fold_df.to_csv(out_dir / "per_fold_metrics.csv", index=False)

    oof_df = pd.concat(all_test_preds, ignore_index=True)
    oof_df.to_csv(out_dir / "oof_test_predictions.csv", index=False)

    # Pooled OOF metrics menggunakan prediksi masing-masing fold pada threshold validasinya
    y_true = oof_df["y_true"].values.astype(int)
    y_prob = oof_df["y_prob"].values.astype(float)
    y_pred_oof = oof_df["y_pred"].values.astype(int)

    tn = int(((y_true == 0) & (y_pred_oof == 0)).sum())
    fp = int(((y_true == 0) & (y_pred_oof == 1)).sum())
    fn = int(((y_true == 1) & (y_pred_oof == 0)).sum())
    tp = int(((y_true == 1) & (y_pred_oof == 1)).sum())

    pooled_acc = float((tp + tn) / max(len(y_true), 1))
    pooled_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    pooled_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    pooled_f1 = float(2 * pooled_prec * pooled_rec / (pooled_prec + pooled_rec)) if (pooled_prec + pooled_rec) > 0 else 0.0
    pooled_far = float(fn / (tp + fn)) if (tp + fn) > 0 else float("nan")
    pooled_frr = float(fp / (tn + fp)) if (tn + fp) > 0 else float("nan")

    pooled_at_05 = compute_binary_metrics(y_true, y_prob, threshold=0.5)
    mean_std = {}
    for col in ["val_threshold", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_far", "test_frr", "test_auc"]:
        vals = per_fold_df[col].dropna().astype(float)
        mean_std[col] = {
            "mean": float(vals.mean()) if len(vals) else float("nan"),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }

    # Breakdown akurasi per variant_type (mis. original, control, splicing, retouching)
    variant_rows = []
    if "variant_type" in oof_df.columns:
        for vt, grp in oof_df.groupby("variant_type"):
            acc_vt = float((grp["y_true"] == grp["y_pred"]).mean())
            variant_rows.append(
                {
                    "variant_type": str(vt),
                    "n_samples": int(len(grp)),
                    "label": int(grp["y_true"].iloc[0]),
                    "accuracy_correct": acc_vt,
                    "error_rate": float(1.0 - acc_vt),
                    "mean_prob_manip": float(grp["y_prob"].mean()),
                }
            )
    pd.DataFrame(variant_rows).to_csv(out_dir / "breakdown_by_variant.csv", index=False)

    summary = {
        "n_folds_evaluated": int(len(per_fold_df)),
        "target_max_far": max_far,
        "pooled_oof_at_val_threshold": {
            "n_samples": int(len(y_true)),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "accuracy": pooled_acc,
            "precision": pooled_prec,
            "recall": pooled_rec,
            "f1_score": pooled_f1,
            "far": pooled_far,
            "frr": pooled_frr,
            "roc_auc": pooled_at_05["roc_auc"],
        },
        "pooled_oof_at_05": pooled_at_05,
        "per_fold_mean_std": mean_std,
        "breakdown_by_variant": variant_rows,
    }
    save_json(summary, out_dir / "evaluation_summary.json")

    _plot_confusion_matrix(
        tn, fp, fn, tp,
        out_dir / "confusion_matrix.png",
        "Confusion Matrix (Pooled OOF, Threshold Validasi FAR <= 2%)",
    )
    _plot_roc_curve(y_true, y_prob, pooled_at_05["roc_auc"], out_dir / "roc_curve.png")
    _plot_far_frr(y_true, y_prob, max_far, mean_std["val_threshold"]["mean"], out_dir / "far_frr_curve.png")

    print("=== RINGKASAN EVALUASI 5-FOLD (THRESHOLD VALIDASI FAR <= 2%) ===")
    print(f"Accuracy : {mean_std['test_accuracy']['mean']:.4f} ± {mean_std['test_accuracy']['std']:.4f}")
    print(f"Precision: {mean_std['test_precision']['mean']:.4f} ± {mean_std['test_precision']['std']:.4f}")
    print(f"Recall   : {mean_std['test_recall']['mean']:.4f} ± {mean_std['test_recall']['std']:.4f}")
    print(f"F1-score : {mean_std['test_f1']['mean']:.4f} ± {mean_std['test_f1']['std']:.4f}")
    print(f"FAR      : {mean_std['test_far']['mean']*100:.2f}% ± {mean_std['test_far']['std']*100:.2f}%")
    print(f"FRR      : {mean_std['test_frr']['mean']*100:.2f}% ± {mean_std['test_frr']['std']*100:.2f}%")
    print(f"ROC-AUC  : {mean_std['test_auc']['mean']:.4f} ± {mean_std['test_auc']['std']:.4f}")
    print(f"[OK] Hasil lengkap & grafik disimpan di: {out_dir}")


if __name__ == "__main__":
    main()

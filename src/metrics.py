"""Metrik evaluasi klasifikasi biner, FAR, FRR, dan pencarian threshold validasi.

Konvensi label (sesuai proposal):
  - 0 = Asli (Authentic)
  - 1 = Manipulasi (Tampered / Forged)

Konvensi FAR & FRR (verifikasi keaslian dokumen):
  - FAR (False Acceptance Rate) = P(pred=Asli | true=Manipulasi) = FN / (TP + FN)
    (proporsi e-KTP palsu yang salah diterima sebagai asli)
  - FRR (False Rejection Rate)  = P(pred=Manipulasi | true=Asli) = FP / (TN + FP)
    (proporsi e-KTP asli yang salah ditolak sebagai manipulasi)

Ambang keputusan tau diterapkan pada P(manipulasi):
  - Jika P(manipulasi) >= tau -> prediksi Manipulasi (1)
  - Jika P(manipulasi) <  tau -> prediksi Asli (0)
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Hitung Confusion Matrix, Accuracy, Precision, Recall, F1, FAR, FRR, dan ROC-AUC."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    y_pred = (yp >= float(threshold)).astype(int)

    tn, fp, fn, tp = confusion_matrix(yt, y_pred, labels=[0, 1]).ravel()

    acc = float(accuracy_score(yt, y_pred))
    prec = float(precision_score(yt, y_pred, zero_division=0))
    rec = float(recall_score(yt, y_pred, zero_division=0))
    f1 = float(f1_score(yt, y_pred, zero_division=0))

    # FAR: e-KTP manipulasi (1) yang lolos diterima sebagai asli (0)
    far = float(fn / (tp + fn)) if (tp + fn) > 0 else float("nan")
    # FRR: e-KTP asli (0) yang ditolak sebagai manipulasi (1)
    frr = float(fp / (tn + fp)) if (tn + fp) > 0 else float("nan")

    try:
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else float("nan")
    except ValueError:
        auc = float("nan")

    return {
        "threshold": float(threshold),
        "n_samples": int(len(yt)),
        "n_authentic": int((yt == 0).sum()),
        "n_manipulated": int((yt == 1).sum()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "far": far,
        "frr": frr,
        "roc_auc": auc,
    }


def find_threshold_for_max_far(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    max_far: float = 0.02,
    grid_steps: int = 1001,
) -> Tuple[float, Dict[str, Any]]:
    """Cari threshold terbesar pada data validasi yang memenuhi FAR <= max_far.

    Memilih threshold terbesar yang memenuhi batas FAR akan meminimalkan FRR
    sambil menjaga keamanan agar e-KTP palsu lolos <= max_far (default 2,0%).
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)

    # Gabungkan grid seragam dan titik unik probabilitas agar tepat pada batas
    grid = np.linspace(0.0, 1.0, int(grid_steps))
    candidates = np.unique(np.concatenate([grid, yp]))
    candidates = np.sort(candidates)[::-1]  # dari terbesar ke terkecil

    best_feasible_tau = None
    best_feasible_metrics = None

    fallback_tau = 0.0
    fallback_metrics = None
    fallback_key = (float("inf"), float("inf"))  # (far, frr)

    for tau in candidates:
        m = compute_binary_metrics(yt, yp, threshold=float(tau))
        far = m["far"]
        frr = m["frr"]
        if np.isnan(far) or np.isnan(frr):
            continue

        if far <= max_far + 1e-12:
            if best_feasible_tau is None or (
                frr < best_feasible_metrics["frr"] - 1e-12
                or (
                    abs(frr - best_feasible_metrics["frr"]) <= 1e-12
                    and tau > best_feasible_tau
                )
            ):
                best_feasible_tau = float(tau)
                best_feasible_metrics = m

        key = (far, frr)
        if key < fallback_key:
            fallback_key = key
            fallback_tau = float(tau)
            fallback_metrics = m

    if best_feasible_tau is not None and best_feasible_metrics is not None:
        best_feasible_metrics["target_max_far"] = float(max_far)
        best_feasible_metrics["target_satisfied"] = True
        return best_feasible_tau, best_feasible_metrics

    if fallback_metrics is None:
        fallback_metrics = compute_binary_metrics(yt, yp, threshold=0.5)
        fallback_tau = 0.5
    fallback_metrics["target_max_far"] = float(max_far)
    fallback_metrics["target_satisfied"] = False
    return float(fallback_tau), fallback_metrics


def compute_far_frr_curve(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    grid_steps: int = 201,
) -> Dict[str, np.ndarray]:
    """Hitung kurva FAR dan FRR terhadap variasi threshold untuk visualisasi."""
    thresholds = np.linspace(0.0, 1.0, int(grid_steps))
    fars = []
    frrs = []
    for tau in thresholds:
        m = compute_binary_metrics(y_true, y_prob, threshold=float(tau))
        fars.append(m["far"])
        frrs.append(m["frr"])
    return {
        "thresholds": thresholds,
        "far": np.array(fars, dtype=float),
        "frr": np.array(frrs, dtype=float),
    }

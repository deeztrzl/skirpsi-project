"""Tahap CRISP-DM: Modeling — Tahap 2 Training (Fine-tuning 5-Fold CV pada e-KTP).

Memuat bobot hasil pre-training CASIA v2 lalu melakukan fine-tuning pada dataset
lokal e-KTP menggunakan validasi silang 5-fold berdasarkan source_id:
  - Test fold  : `fold == k`
  - Val fold   : `fold == (k + 1) % n_folds`
  - Train fold : seluruh fold lainnya

Fitur:
  - Tidak ada kebocoran identitas (train/val/test saling lepas berdasarkan source_id)
  - Warmup CBAM & head (`freeze_backbone_epochs`) sebelum unfreeze seluruh backbone
  - Differential learning rate (`backbone_lr_multiplier`)
  - Penyeimbangan kelas data latih (class_weight / oversample / both / none)
  - Augmentasi kompresi JPEG ulang & perubahan resolusi hanya pada data latih (+ hitung ulang ELA)
  - Pencarian threshold keputusan pada DATA VALIDASI agar FAR <= 2.0%
  - Penyimpanan prediksi validasi & uji tiap fold untuk script evaluasi & robustness

Contoh pakai:
  python scripts/05_finetune_ektp.py --pretrain_ckpt outputs/pretrain_casia/best_model.pt
  python scripts/05_finetune_ektp.py --pretrain_ckpt outputs/pretrain_casia/best_model.pt --folds 0
  python scripts/05_finetune_ektp.py --no_pretrain --input_mode rgb_ela_6ch --save_dir outputs/finetune_ablation
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets import ForgeryDataset, compute_pos_weight, make_weighted_sampler
from src.metrics import compute_binary_metrics, find_threshold_for_max_far
from src.model import build_model
from src.utils import (
    ensure_dir,
    get_device,
    load_checkpoint,
    load_config,
    save_checkpoint,
    save_json,
    set_seed,
)


def _plot_fold_history(history: List[Dict], save_path: Path, fold: int) -> None:
    if not history:
        return
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle(f"Fine-tuning e-KTP — Fold {fold}", fontsize=12, fontweight="bold")

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["epoch"], df["val_f1"], label="Val F1")
    axes[1].plot(df["epoch"], df["val_auc"], label="Val AUC")
    axes[1].plot(df["epoch"], df["val_acc"], label="Val Acc")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool,
    scaler: torch.cuda.amp.GradScaler | None,
) -> float:
    model.train()
    running_loss = 0.0
    total = 0
    for x, y in tqdm(loader, desc="Train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None and device.type == "cuda":
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        bs = x.size(0)
        running_loss += float(loss.item()) * bs
        total += bs
    return running_loss / max(total, 1)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module | None,
    device: torch.device,
) -> Tuple[float, pd.DataFrame]:
    model.eval()
    running_loss = 0.0
    total = 0
    rows: List[Dict] = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        x, y, meta = batch
        x = x.to(device, non_blocking=True)
        y_gpu = y.to(device, non_blocking=True).unsqueeze(1)
        logits = model(x)
        if criterion is not None:
            loss = criterion(logits, y_gpu)
            running_loss += float(loss.item()) * x.size(0)
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        labels = y.numpy().astype(int)
        total += x.size(0)

        for i in range(len(probs)):
            rows.append(
                {
                    "sample_id": meta["sample_id"][i],
                    "source_id": meta["source_id"][i],
                    "variant_type": meta["variant_type"][i],
                    "image_path": meta["image_path"][i],
                    "y_true": int(labels[i]),
                    "y_prob": float(probs[i]),
                }
            )

    avg_loss = running_loss / max(total, 1) if criterion is not None else 0.0
    return avg_loss, pd.DataFrame(rows)


def run_single_fold(
    fold: int,
    folds_df: pd.DataFrame,
    n_folds: int,
    cfg: Dict,
    model_cfg: Dict,
    pretrain_ckpt: str | None,
    args: argparse.Namespace,
    save_dir: Path,
    device: torch.device,
) -> Dict:
    ft_cfg = cfg["finetune"]
    eval_cfg = cfg["evaluation"]
    seed = int(args.seed if args.seed is not None else cfg["seed"]) + fold
    set_seed(seed)

    val_fold = (fold + 1) % n_folds
    test_df = folds_df[folds_df["fold"] == fold].copy().reset_index(drop=True)
    val_df = folds_df[folds_df["fold"] == val_fold].copy().reset_index(drop=True)
    train_df = folds_df[(folds_df["fold"] != fold) & (folds_df["fold"] != val_fold)].copy().reset_index(drop=True)

    # Sanity check: nol kebocoran identitas
    tr_ids = set(train_df["source_id"].astype(str))
    va_ids = set(val_df["source_id"].astype(str))
    te_ids = set(test_df["source_id"].astype(str))
    assert not (tr_ids & va_ids), "Kebocoran source_id antara train dan val!"
    assert not (tr_ids & te_ids), "Kebocoran source_id antara train dan test!"
    assert not (va_ids & te_ids), "Kebocoran source_id antara val dan test!"

    fold_dir = ensure_dir(save_dir / f"fold_{fold}")
    print(
        f"\n================ FOLD {fold} (val_fold={val_fold}) ================\n"
        f"Train={len(train_df)} (src={len(tr_ids)}) | "
        f"Val={len(val_df)} (src={len(va_ids)}) | "
        f"Test={len(test_df)} (src={len(te_ids)})"
    )

    img_size = int(model_cfg["image_size"])
    ela_cfg = cfg["ela"]
    batch_size = int(args.batch_size if args.batch_size is not None else ft_cfg["batch_size"])
    epochs = int(args.epochs if args.epochs is not None else ft_cfg["epochs"])
    lr = float(args.lr if args.lr is not None else ft_cfg["learning_rate"])
    backbone_mult = float(ft_cfg.get("backbone_lr_multiplier", 0.2))
    freeze_epochs = int(args.freeze_epochs if args.freeze_epochs is not None else ft_cfg.get("freeze_backbone_epochs", 3))
    patience = int(ft_cfg.get("early_stopping_patience", 8))
    balance_mode = str(args.balance_mode or ft_cfg.get("balance_mode", "class_weight"))
    num_workers = int(ft_cfg.get("num_workers", 2))
    use_amp = bool(ft_cfg.get("use_amp", True)) and device.type == "cuda"

    train_ds = ForgeryDataset(train_df, img_size, ela_cfg, cfg["augmentation"], is_train=True, return_meta=False)
    val_ds = ForgeryDataset(val_df, img_size, ela_cfg, None, is_train=False, return_meta=True)
    test_ds = ForgeryDataset(test_df, img_size, ela_cfg, None, is_train=False, return_meta=True)

    sampler = None
    shuffle = True
    if balance_mode in ("oversample", "both"):
        sampler = make_weighted_sampler(train_df["label"].values)
        shuffle = False

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    model = build_model(model_cfg, pretrained_override=(False if pretrain_ckpt else None)).to(device)
    if pretrain_ckpt:
        ckpt = load_checkpoint(pretrain_ckpt, device=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        print(f"[INFO] Bobot pre-training dimuat dari: {pretrain_ckpt}")

    if balance_mode in ("class_weight", "both"):
        pos_w = compute_pos_weight(train_df["label"].values)
        train_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
        print(f"[INFO] Class weighting aktif: pos_weight={pos_w:.4f}")
    else:
        train_criterion = nn.BCEWithLogitsLoss()
    val_criterion = nn.BCEWithLogitsLoss()

    def _build_optimizer(backbone_frozen: bool):
        model.set_backbone_trainable(not backbone_frozen)
        groups = [g for g in model.get_parameter_groups(lr, backbone_mult) if len(g["params"]) > 0]
        return torch.optim.AdamW(groups, weight_decay=float(ft_cfg.get("weight_decay", 1e-4)))

    optimizer = _build_optimizer(backbone_frozen=(freeze_epochs > 0))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    history: List[Dict] = []
    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    start_t = time.time()

    for epoch in range(1, epochs + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            print(f"[INFO] Unfreeze backbone pada epoch {epoch}")
            optimizer = _build_optimizer(backbone_frozen=False)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - epoch + 1, 1))

        tr_loss = train_one_epoch(model, train_loader, train_criterion, optimizer, device, use_amp, scaler)
        va_loss, va_pred_df = predict_loader(model, val_loader, val_criterion, device)
        va_metrics = compute_binary_metrics(va_pred_df["y_true"], va_pred_df["y_prob"], threshold=0.5)
        scheduler.step()

        # Seleksi checkpoint terbaik berdasarkan ROC-AUC (tahan terhadap threshold); fallback F1 jika AUC NaN
        sel_score = va_metrics["roc_auc"] if not np.isnan(va_metrics["roc_auc"]) else va_metrics["f1_score"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "val_acc": va_metrics["accuracy"],
                "val_f1": va_metrics["f1_score"],
                "val_auc": va_metrics["roc_auc"],
                "val_far_05": va_metrics["far"],
                "val_frr_05": va_metrics["frr"],
            }
        )
        print(
            f"[F{fold} E{epoch:02d}/{epochs:02d}] "
            f"tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} "
            f"acc={va_metrics['accuracy']:.4f} f1={va_metrics['f1_score']:.4f} "
            f"auc={va_metrics['roc_auc']:.4f}"
        )

        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(
                {
                    "stage": "finetune_ektp",
                    "fold": fold,
                    "val_fold": val_fold,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "model_cfg": model_cfg,
                    "ela_cfg": ela_cfg,
                    "seed": seed,
                },
                fold_dir / "best_model.pt",
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[EARLY STOP] Fold {fold} berhenti di epoch {epoch}.")
                break

    pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
    _plot_fold_history(history, fold_dir / "training_curves.png", fold)

    # Muat model terbaik -> tentukan threshold pada DATA VALIDASI (FAR <= 2.0%) -> uji pada DATA UJI
    best_ckpt = load_checkpoint(fold_dir / "best_model.pt", device=device)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)

    _, val_pred_df = predict_loader(model, val_loader, val_criterion, device)
    _, test_pred_df = predict_loader(model, test_loader, val_criterion, device)

    max_far = float(eval_cfg.get("target_max_far", 0.02))
    tau_val, val_m_at_tau = find_threshold_for_max_far(
        val_pred_df["y_true"].values,
        val_pred_df["y_prob"].values,
        max_far=max_far,
        grid_steps=int(eval_cfg.get("threshold_grid_steps", 1001)),
    )
    test_m_at_tau = compute_binary_metrics(test_pred_df["y_true"], test_pred_df["y_prob"], threshold=tau_val)
    test_m_at_05 = compute_binary_metrics(test_pred_df["y_true"], test_pred_df["y_prob"], threshold=0.5)

    # Simpan threshold ke dalam checkpoint terbaik juga agar mudah dipakai script evaluasi/robustness
    best_ckpt["val_threshold"] = float(tau_val)
    best_ckpt["val_metrics_at_threshold"] = val_m_at_tau
    save_checkpoint(best_ckpt, fold_dir / "best_model.pt")

    val_pred_df["fold"] = fold
    val_pred_df["split"] = "val"
    val_pred_df["threshold_used"] = tau_val
    val_pred_df["y_pred"] = (val_pred_df["y_prob"] >= tau_val).astype(int)
    val_pred_df.to_csv(fold_dir / "val_predictions.csv", index=False)

    test_pred_df["fold"] = fold
    test_pred_df["split"] = "test"
    test_pred_df["threshold_used"] = tau_val
    test_pred_df["y_pred"] = (test_pred_df["y_prob"] >= tau_val).astype(int)
    test_pred_df.to_csv(fold_dir / "test_predictions.csv", index=False)

    fold_summary = {
        "fold": fold,
        "val_fold": val_fold,
        "best_epoch": best_epoch,
        "elapsed_seconds": round(time.time() - start_t, 2),
        "val_threshold": float(tau_val),
        "val_metrics_at_threshold": val_m_at_tau,
        "test_metrics_at_val_threshold": test_m_at_tau,
        "test_metrics_at_05": test_m_at_05,
        "checkpoint_path": str(fold_dir / "best_model.pt"),
    }
    save_json(fold_summary, fold_dir / "fold_summary.json")
    print(
        f"[HASIL FOLD {fold}] tau_val={tau_val:.4f} (FAR_val={val_m_at_tau['far']:.4f}) | "
        f"TEST: Acc={test_m_at_tau['accuracy']:.4f} F1={test_m_at_tau['f1_score']:.4f} "
        f"FAR={test_m_at_tau['far']:.4f} FRR={test_m_at_tau['frr']:.4f}"
    )
    return fold_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Tahap 2: Fine-tuning 5-fold CV pada dataset lokal e-KTP.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--folds_csv", type=str, default=None)
    parser.add_argument("--pretrain_ckpt", type=str, default=None)
    parser.add_argument("--no_pretrain", action="store_true")
    parser.add_argument("--input_mode", type=str, default=None)
    parser.add_argument("--folds", type=str, default=None, help="Contoh: 0,1,2 (default: semua 5 fold)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--freeze_epochs", type=int, default=None)
    parser.add_argument("--balance_mode", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(prefer_cuda=True)

    folds_csv = Path(args.folds_csv) if args.folds_csv else Path(cfg["paths"]["ektp_splits_csv"])
    if not folds_csv.exists():
        raise FileNotFoundError(
            f"File folds.csv tidak ditemukan: {folds_csv}. Jalankan scripts/03_prepare_ektp_dataset.py terlebih dahulu."
        )
    folds_df = pd.read_csv(folds_csv)
    n_folds = int(folds_df["fold"].nunique())

    model_cfg = dict(cfg["model"])
    if args.input_mode:
        model_cfg["input_mode"] = args.input_mode

    pretrain_ckpt = None
    if not args.no_pretrain:
        candidate = Path(args.pretrain_ckpt) if args.pretrain_ckpt else Path(cfg["pretrain"]["save_dir"]) / "best_model.pt"
        if candidate.exists():
            pretrain_ckpt = str(candidate)
        else:
            raise FileNotFoundError(
                f"Checkpoint pre-training tidak ditemukan: {candidate}. "
                "Jalankan 04_pretrain_casia.py dulu atau gunakan --no_pretrain."
            )

    save_dir = ensure_dir(args.save_dir or cfg["finetune"]["save_dir"])
    if args.folds:
        target_folds = [int(f.strip()) for f in args.folds.split(",") if f.strip()]
    else:
        target_folds = list(range(n_folds))

    all_summaries = []
    for k in target_folds:
        s = run_single_fold(k, folds_df, n_folds, cfg, model_cfg, pretrain_ckpt, args, save_dir, device)
        all_summaries.append(s)

    save_json(
        {
            "input_mode": model_cfg["input_mode"],
            "pretrain_ckpt": pretrain_ckpt,
            "n_folds_run": len(all_summaries),
            "folds": all_summaries,
        },
        save_dir / "cv_summary.json",
    )
    print(f"\n[SELESAI] Ringkasan 5-fold disimpan di: {save_dir / 'cv_summary.json'}")


if __name__ == "__main__":
    main()

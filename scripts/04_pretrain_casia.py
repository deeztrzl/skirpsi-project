"""Tahap CRISP-DM: Modeling — Tahap 1 Training (Pre-training pada CASIA v2).

Melatih model MobileNetV2 + CBAM dengan input gabungan RGB + ELA (6 channel)
pada dataset publik CASIA v2 sebagai bobot awal sebelum fine-tuning pada e-KTP.

Fitur:
  - Stratified train/val split
  - Augmentasi forensik khusus data latih (ELA dihitung ulang setelah augmentasi)
  - Penyeimbangan kelas (class_weight / oversample / both / none)
  - Mixed precision (AMP) opsional saat CUDA tersedia
  - Early stopping berdasarkan val_f1 (atau val_loss via CLI)
  - Menyimpan best_model.pt, history.csv, summary.json, dan training_curves.png

Contoh pakai:
  python scripts/04_pretrain_casia.py
  python scripts/04_pretrain_casia.py --input_mode rgb_ela_6ch --epochs 25 --batch_size 32
  python scripts/04_pretrain_casia.py --input_mode rgb_only --save_dir outputs/pretrain_rgb_only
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
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets import (
    ForgeryDataset,
    compute_pos_weight,
    make_weighted_sampler,
    scan_casia_v2,
)
from src.metrics import compute_binary_metrics
from src.model import build_model, count_parameters
from src.utils import ensure_dir, get_device, load_config, save_checkpoint, save_json, set_seed


def _plot_history(history: List[Dict], save_path: Path, title: str) -> None:
    if not history:
        return
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(title, fontsize=12, fontweight="bold")

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["epoch"], df["val_acc"], label="Val Acc")
    axes[1].plot(df["epoch"], df["val_f1"], label="Val F1")
    axes[1].plot(df["epoch"], df["val_auc"], label="Val AUC")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(df["epoch"], df["val_far"], label="Val FAR")
    axes[2].plot(df["epoch"], df["val_frr"], label="Val FRR")
    axes[2].set_title("Val FAR & FRR (thr=0.5)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0, 1.05)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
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
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    total = 0
    all_probs = []
    all_labels = []
    for x, y in tqdm(loader, desc="Val", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).unsqueeze(1)
        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()

        bs = x.size(0)
        running_loss += float(loss.item()) * bs
        total += bs
        all_probs.append(probs)
        all_labels.append(y.squeeze(1).cpu().numpy())

    probs_arr = np.concatenate(all_probs) if all_probs else np.array([])
    labels_arr = np.concatenate(all_labels) if all_labels else np.array([])
    return running_loss / max(total, 1), labels_arr.astype(int), probs_arr.astype(float)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tahap 1: Pre-training MobileNetV2+CBAM pada CASIA v2.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--casia_dir", type=str, default=None)
    parser.add_argument("--input_mode", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--balance_mode", type=str, default=None)
    parser.add_argument("--no_imagenet_pretrained", action="store_true")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    set_seed(seed)

    device = get_device(prefer_cuda=True)
    pt_cfg = dict(cfg["pretrain"])
    model_cfg = dict(cfg["model"])
    if args.input_mode:
        model_cfg["input_mode"] = args.input_mode

    casia_dir = Path(args.casia_dir) if args.casia_dir else Path(cfg["paths"]["casia_dir"])
    save_dir = ensure_dir(args.save_dir or pt_cfg["save_dir"])
    epochs = int(args.epochs if args.epochs is not None else pt_cfg["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else pt_cfg["batch_size"])
    lr = float(args.lr if args.lr is not None else pt_cfg["learning_rate"])
    balance_mode = str(args.balance_mode or pt_cfg["balance_mode"])
    patience = int(pt_cfg["early_stopping_patience"])
    use_amp = bool(pt_cfg.get("use_amp", True)) and device.type == "cuda"
    num_workers = int(pt_cfg.get("num_workers", 4))

    print(f"[INFO] Device: {device} | Input mode: {model_cfg['input_mode']} | Save dir: {save_dir}")
    df = scan_casia_v2(casia_dir)
    print(f"[INFO] CASIA v2 total={len(df)} | Asli={(df['label']==0).sum()} | Manipulasi={(df['label']==1).sum()}")

    train_df, val_df = train_test_split(
        df,
        test_size=float(pt_cfg.get("val_split", 0.2)),
        stratify=df["label"],
        random_state=seed,
    )
    train_df.to_csv(save_dir / "casia_train_split.csv", index=False)
    val_df.to_csv(save_dir / "casia_val_split.csv", index=False)

    train_ds = ForgeryDataset(
        train_df,
        image_size=int(model_cfg["image_size"]),
        ela_cfg=cfg["ela"],
        aug_cfg=cfg["augmentation"],
        is_train=True,
    )
    val_ds = ForgeryDataset(
        val_df,
        image_size=int(model_cfg["image_size"]),
        ela_cfg=cfg["ela"],
        aug_cfg=None,
        is_train=False,
    )

    sampler = None
    shuffle = True
    if balance_mode in ("oversample", "both"):
        sampler = make_weighted_sampler(train_df["label"].values)
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(
        model_cfg,
        pretrained_override=(False if args.no_imagenet_pretrained else None),
    ).to(device)
    total_p, train_p = count_parameters(model)
    print(f"[INFO] Model params: total={total_p:,} | trainable={train_p:,}")

    if balance_mode in ("class_weight", "both"):
        pos_w = compute_pos_weight(train_df["label"].values)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
        print(f"[INFO] Class weighting aktif: pos_weight={pos_w:.4f}")
    else:
        criterion = nn.BCEWithLogitsLoss()

    val_criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(pt_cfg.get("weight_decay", 1e-4)),
    )
    if pt_cfg.get("scheduler", "cosine") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    history: List[Dict] = []
    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, use_amp, scaler)
        va_loss, y_true, y_prob = evaluate_loader(model, val_loader, val_criterion, device)
        metrics = compute_binary_metrics(y_true, y_prob, threshold=0.5)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(metrics["f1_score"])
        else:
            scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": tr_loss,
            "val_loss": va_loss,
            "val_acc": metrics["accuracy"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"],
            "val_f1": metrics["f1_score"],
            "val_far": metrics["far"],
            "val_frr": metrics["frr"],
            "val_auc": metrics["roc_auc"],
        }
        history.append(row)
        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] "
            f"tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} "
            f"acc={metrics['accuracy']:.4f} f1={metrics['f1_score']:.4f} "
            f"auc={metrics['roc_auc']:.4f} FAR={metrics['far']:.4f} FRR={metrics['frr']:.4f}"
        )

        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(
                {
                    "stage": "pretrain_casia",
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "model_cfg": model_cfg,
                    "ela_cfg": cfg["ela"],
                    "val_metrics": metrics,
                    "seed": seed,
                },
                save_dir / "best_model.pt",
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[EARLY STOP] Tidak ada peningkatan val_f1 selama {patience} epoch.")
                break

    elapsed = time.time() - start_time
    pd.DataFrame(history).to_csv(save_dir / "history.csv", index=False)
    _plot_history(history, save_dir / "training_curves.png", f"Pre-training CASIA v2 ({model_cfg['input_mode']})")

    summary = {
        "stage": "pretrain_casia",
        "input_mode": model_cfg["input_mode"],
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "elapsed_seconds": round(elapsed, 2),
        "total_params": total_p,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "checkpoint_path": str(save_dir / "best_model.pt"),
    }
    save_json(summary, save_dir / "summary.json")
    print(f"[SELESAI] Best epoch={best_epoch} | Best val_f1={best_f1:.4f} | Waktu={elapsed:.1f}s")


if __name__ == "__main__":
    main()

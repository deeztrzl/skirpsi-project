"""Tahap CRISP-DM: Modeling / Evaluation — Visualisasi Heatmap Grad-CAM.

Menghasilkan panel visual 4 kolom untuk sampel data uji:
  [Citra RGB Crop | Peta ELA (Q95) | Heatmap Grad-CAM | Overlay]

Secara otomatis mengambil contoh dari kelompok TP, TN, FP, FN (jika menggunakan hasil
evaluasi 5-fold), atau untuk satu citra spesifik via `--image`.

Opsional: jika menyediakan file CSV bbox area edit (`--bbox_csv` dengan kolom
`sample_id,x1,y1,x2,y2` dalam koordinat hasil crop), script juga menghitung metrik
pointing game (apakah puncak aktivasi Grad-CAM jatuh tepat di area manipulasi).

Contoh pakai:
  # Visualisasi sampel TP/TN/FP/FN dari fold 0
  python scripts/09_generate_gradcam.py --fold 0

  # Visualisasi satu citra
  python scripts/09_generate_gradcam.py --checkpoint outputs/finetune_ektp/fold_0/best_model.pt --image path/to/crop.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets import build_input_tensor
from src.gradcam import GradCAM, compute_pointing_game_hit, overlay_heatmap_on_rgb
from src.model import build_model
from src.preprocessing import load_image_rgb
from src.utils import ensure_dir, get_device, load_checkpoint, load_config, save_json


def _save_panel(
    img_rgb: np.ndarray,
    ela_rgb: np.ndarray,
    hm_color: np.ndarray,
    overlay: np.ndarray,
    title: str,
    save_path: Path,
    bbox_xyxy: Optional[tuple[int, int, int, int]] = None,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    fig.suptitle(title, fontsize=11, fontweight="bold")

    panels = [
        (img_rgb, "Citra RGB (Crop)"),
        (ela_rgb, "Peta ELA (Q95)"),
        (hm_color, "Heatmap Grad-CAM"),
        (overlay, "Overlay Grad-CAM"),
    ]
    for ax, (im, lbl) in zip(axes, panels):
        ax.imshow(im)
        if bbox_xyxy is not None and lbl in ("Citra RGB (Crop)", "Overlay Grad-CAM"):
            x1, y1, x2, y2 = bbox_xyxy
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False, edgecolor="#00ff88", linewidth=2, linestyle="--",
            )
            ax.add_patch(rect)
        ax.set_title(lbl, fontsize=10)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


def _group_label(y_true: int, y_pred: int) -> str:
    if y_true == 1 and y_pred == 1:
        return "TP"
    if y_true == 0 and y_pred == 0:
        return "TN"
    if y_true == 0 and y_pred == 1:
        return "FP"
    return "FN"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate visualisasi heatmap Grad-CAM.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--target_layer", type=str, default=None)
    parser.add_argument("--bbox_csv", type=str, default=None)
    parser.add_argument("--max_per_group", type=int, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cam_cfg = cfg["gradcam"]
    device = get_device(prefer_cuda=True)

    run_dir = Path(args.run_dir) if args.run_dir else Path(cfg["finetune"]["save_dir"])
    ckpt_path = Path(args.checkpoint) if args.checkpoint else run_dir / f"fold_{args.fold}" / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")

    out_dir = ensure_dir(args.out_dir or cam_cfg["save_dir"])
    target_layer_name = str(args.target_layer or cam_cfg.get("target_layer", "cbam"))
    alpha = float(cam_cfg.get("alpha", 0.45))
    colormap = str(cam_cfg.get("colormap", "jet"))
    max_per_group = int(args.max_per_group if args.max_per_group is not None else cam_cfg.get("max_samples_per_group", 5))

    ckpt = load_checkpoint(ckpt_path, device=device)
    model_cfg = ckpt["model_cfg"]
    ela_cfg = ckpt.get("ela_cfg", cfg["ela"])
    img_size = int(model_cfg["image_size"])
    tau = float(ckpt.get("val_threshold", 0.5))

    model = build_model(model_cfg, pretrained_override=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    target_layer = model.get_gradcam_target_layer(target_layer_name)

    # Mode satu gambar
    if args.image:
        img_path = Path(args.image)
        img_rgb = load_image_rgb(img_path)
        inp, ela_rgb = build_input_tensor(
            img_rgb,
            image_size=img_size,
            ela_quality=int(ela_cfg["jpeg_quality"]),
            ela_scale_mode=str(ela_cfg["scale_mode"]),
            ela_scale_factor=float(ela_cfg["scale_factor"]),
        )
        with GradCAM(model, target_layer) as cam:
            heatmap, prob = cam.generate(
                inp.unsqueeze(0).to(device),
                target_class=None,
                output_size=(img_rgb.shape[0], img_rgb.shape[1]),
            )
        pred_cls = "Manipulasi" if prob >= tau else "Asli"
        hm_color, overlay = overlay_heatmap_on_rgb(img_rgb, heatmap, alpha=alpha, colormap_name=colormap)
        save_path = out_dir / f"gradcam_{img_path.stem}.png"
        _save_panel(
            img_rgb,
            ela_rgb,
            hm_color,
            overlay,
            f"{img_path.name} | Pred: {pred_cls} (P={prob:.3f}, thr={tau:.3f})",
            save_path,
        )
        print(f"[OK] Visualisasi Grad-CAM disimpan di: {save_path}")
        return

    # Mode batch dari test_predictions.csv fold tertentu
    pred_csv = run_dir / f"fold_{args.fold}" / "test_predictions.csv"
    if not pred_csv.exists():
        raise FileNotFoundError(f"test_predictions.csv tidak ditemukan: {pred_csv}")
    df = pd.read_csv(pred_csv)
    df["group"] = [_group_label(int(t), int(p)) for t, p in zip(df["y_true"], df["y_pred"])]

    bbox_map: Dict[str, tuple[int, int, int, int]] = {}
    if args.bbox_csv and Path(args.bbox_csv).exists():
        bdf = pd.read_csv(args.bbox_csv)
        for _, r in bdf.iterrows():
            bbox_map[str(r["sample_id"])] = (int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"]))

    records: List[Dict] = []
    hits = []
    with GradCAM(model, target_layer) as cam:
        for grp_name in ("TP", "TN", "FP", "FN"):
            sub = df[df["group"] == grp_name].head(max_per_group)
            if sub.empty:
                continue
            grp_dir = ensure_dir(out_dir / f"fold_{args.fold}" / grp_name)
            for _, row in sub.iterrows():
                img_path = Path(str(row["image_path"]))
                sample_id = str(row["sample_id"])
                img_rgb = load_image_rgb(img_path)
                inp, ela_rgb = build_input_tensor(
                    img_rgb,
                    image_size=img_size,
                    ela_quality=int(ela_cfg["jpeg_quality"]),
                    ela_scale_mode=str(ela_cfg["scale_mode"]),
                    ela_scale_factor=float(ela_cfg["scale_factor"]),
                )
                heatmap, prob = cam.generate(
                    inp.unsqueeze(0).to(device),
                    target_class=1 if int(row["y_pred"]) == 1 else 0,
                    output_size=(img_rgb.shape[0], img_rgb.shape[1]),
                )
                hm_color, overlay = overlay_heatmap_on_rgb(img_rgb, heatmap, alpha=alpha, colormap_name=colormap)

                bbox = bbox_map.get(sample_id)
                pg_hit = compute_pointing_game_hit(heatmap, bbox) if bbox is not None else None
                if pg_hit is not None and int(row["y_true"]) == 1:
                    hits.append(1 if pg_hit else 0)

                save_path = grp_dir / f"{sample_id}.png"
                true_lbl = "Manipulasi" if int(row["y_true"]) == 1 else "Asli"
                pred_lbl = "Manipulasi" if int(row["y_pred"]) == 1 else "Asli"
                title = f"[{grp_name}] {sample_id} | True: {true_lbl} | Pred: {pred_lbl} (P={prob:.3f}, thr={tau:.3f})"
                if pg_hit is not None:
                    title += f" | PG={'HIT' if pg_hit else 'MISS'}"
                _save_panel(img_rgb, ela_rgb, hm_color, overlay, title, save_path, bbox_xyxy=bbox)

                records.append(
                    {
                        "sample_id": sample_id,
                        "group": grp_name,
                        "y_true": int(row["y_true"]),
                        "y_pred": int(row["y_pred"]),
                        "y_prob": prob,
                        "pointing_game_hit": pg_hit,
                        "panel_path": str(save_path),
                    }
                )

    summary = {
        "fold": args.fold,
        "target_layer": target_layer_name,
        "n_visualized": len(records),
        "pointing_game_accuracy": float(np.mean(hits)) if hits else None,
        "pointing_game_n": len(hits),
        "samples": records,
    }
    save_json(summary, out_dir / f"fold_{args.fold}" / "gradcam_summary.json")
    print(f"[OK] {len(records)} panel Grad-CAM disimpan di: {out_dir / f'fold_{args.fold}'}")
    if hits:
        print(f"[INFO] Pointing game accuracy (manipulasi): {np.mean(hits)*100:.1f}% ({sum(hits)}/{len(hits)})")


if __name__ == "__main__":
    main()

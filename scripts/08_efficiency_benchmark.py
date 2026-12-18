"""Tahap CRISP-DM: Evaluation — Pengukuran Efisiensi Komputasi.

Mengukur (sesuai proposal):
  - Jumlah parameter (total & trainable)
  - FLOPs dan MACs (menggunakan `thop` bila tersedia, atau fallback hook PyTorch Conv2d/Linear)
  - Penggunaan memori (ukuran bobot di disk, VRAM GPU puncak, dan RAM proses)
  - Waktu inferensi per citra (ms):
      1) Preprocessing (perhitungan ELA Q95 + resize + normalisasi tensor)
      2) Model forward-only (dengan warmup & CUDA synchronize)
      3) End-to-end (preprocessing + transfer device + forward)
      4) Forward + Grad-CAM

Contoh pakai:
  python scripts/08_efficiency_benchmark.py
  python scripts/08_efficiency_benchmark.py --checkpoint outputs/finetune_ektp/fold_0/best_model.pt
  python scripts/08_efficiency_benchmark.py --input_mode rgb_ela_6ch --device cpu
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets import build_input_tensor
from src.gradcam import GradCAM
from src.model import build_model, count_parameters
from src.preprocessing import load_image_rgb
from src.utils import ensure_dir, get_device, load_checkpoint, load_config, save_json


def _estimate_flops_fallback(model: nn.Module, dummy: torch.Tensor) -> Tuple[float, str]:
    """Fallback sederhana penghitung FLOPs untuk Conv2d & Linear bila `thop` tidak terinstall."""
    total_macs = [0.0]
    handles = []

    def _conv_hook(m: nn.Conv2d, inp, out):
        b, c_out, h_out, w_out = out.shape
        kernel_ops = (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        total_macs[0] += float(b * c_out * h_out * w_out * kernel_ops)

    def _linear_hook(m: nn.Linear, inp, out):
        total_macs[0] += float(out.numel() * m.in_features)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(_conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(_linear_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        _ = model(dummy)
    if was_training:
        model.train()

    for h in handles:
        h.remove()

    # Konvensi umum: 1 MAC = 2 FLOPs (multiply + accumulate)
    return total_macs[0], "fallback_conv_linear_hooks"


def _compute_flops(model: nn.Module, dummy: torch.Tensor) -> Dict:
    try:
        from thop import profile

        macs, params = profile(model, inputs=(dummy,), verbose=False)
        return {
            "macs": float(macs),
            "gmacs": float(macs / 1e9),
            "flops": float(macs * 2.0),
            "gflops": float((macs * 2.0) / 1e9),
            "method": "thop",
            "thop_params": int(params),
        }
    except Exception:
        macs, method = _estimate_flops_fallback(model, dummy)
        return {
            "macs": float(macs),
            "gmacs": float(macs / 1e9),
            "flops": float(macs * 2.0),
            "gflops": float((macs * 2.0) / 1e9),
            "method": method,
        }


def _get_ram_mb() -> Optional[float]:
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        return float(proc.memory_info().rss / (1024.0 * 1024.0))
    except Exception:
        return None


def _stats_ms(samples: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples, dtype=float)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark efisiensi model MobileNetV2 + CBAM.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--sample_image", type=str, default=None)
    parser.add_argument("--input_mode", type=str, default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    eff_cfg = cfg["efficiency"]
    out_dir = ensure_dir(args.out_dir or eff_cfg["save_dir"])

    if args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = get_device(prefer_cuda=True)

    model_cfg = dict(cfg["model"])
    if args.input_mode:
        model_cfg["input_mode"] = args.input_mode
    ela_cfg = dict(cfg["ela"])

    ckpt_size_mb = None
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")
        ckpt = load_checkpoint(ckpt_path, device=device)
        model_cfg = ckpt.get("model_cfg", model_cfg)
        ela_cfg = ckpt.get("ela_cfg", ela_cfg)
        model = build_model(model_cfg, pretrained_override=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        ckpt_size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 3)
    else:
        model = build_model(model_cfg, pretrained_override=False).to(device)

    model.eval()
    img_size = int(model_cfg["image_size"])
    warmup = int(args.warmup if args.warmup is not None else eff_cfg.get("warmup_runs", 20))
    runs = int(args.runs if args.runs is not None else eff_cfg.get("benchmark_runs", 100))

    total_params, trainable_params = count_parameters(model)
    param_memory_mb = round(
        (sum(p.numel() * p.element_size() for p in model.parameters())
         + sum(b.numel() * b.element_size() for b in model.buffers())) / (1024.0 * 1024.0),
        3,
    )

    dummy_6ch = torch.randn(1, 6, img_size, img_size, device=device)
    flops_info = _compute_flops(model, dummy_6ch)

    # Siapkan citra uji ukuran kartu e-KTP (856x540) untuk benchmark preprocessing + ELA
    if args.sample_image and Path(args.sample_image).exists():
        sample_rgb = load_image_rgb(args.sample_image)
        sample_src = str(args.sample_image)
    else:
        rng = np.random.default_rng(42)
        sample_rgb = rng.integers(0, 256, size=(540, 856, 3), dtype=np.uint8)
        sample_src = "synthetic_856x540_rgb"

    ram_before_mb = _get_ram_mb()
    tracemalloc.start()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 1) Forward-only benchmark
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_6ch)
        _sync(device)

        fwd_times_ms = []
        for _ in range(runs):
            _sync(device)
            t0 = time.perf_counter()
            _ = model(dummy_6ch)
            _sync(device)
            fwd_times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_fwd_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else None
    )

    # 2) Preprocessing (ELA + resize + normalisasi) benchmark
    pre_times_ms = []
    for _ in range(max(5, runs // 5)):
        t0 = time.perf_counter()
        tensor_cpu, _ = build_input_tensor(
            sample_rgb,
            image_size=img_size,
            ela_quality=int(ela_cfg["jpeg_quality"]),
            ela_scale_mode=str(ela_cfg["scale_mode"]),
            ela_scale_factor=float(ela_cfg["scale_factor"]),
        )
        pre_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3) End-to-end (preprocessing + transfer + forward)
    e2e_times_ms = []
    with torch.no_grad():
        for _ in range(max(5, runs // 5)):
            _sync(device)
            t0 = time.perf_counter()
            t_cpu, _ = build_input_tensor(
                sample_rgb,
                image_size=img_size,
                ela_quality=int(ela_cfg["jpeg_quality"]),
                ela_scale_mode=str(ela_cfg["scale_mode"]),
                ela_scale_factor=float(ela_cfg["scale_factor"]),
            )
            t_dev = t_cpu.unsqueeze(0).to(device)
            _ = model(t_dev)
            _sync(device)
            e2e_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4) Forward + Grad-CAM benchmark
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    target_layer = model.get_gradcam_target_layer(cfg["gradcam"].get("target_layer", "cbam"))
    gradcam_times_ms = []
    with GradCAM(model, target_layer) as cam:
        for _ in range(5):
            _ = cam.generate(dummy_6ch)
        _sync(device)
        for _ in range(max(10, runs // 4)):
            _sync(device)
            t0 = time.perf_counter()
            _ = cam.generate(dummy_6ch)
            _sync(device)
            gradcam_times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_gradcam_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else None
    )
    _, peak_py_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ram_after_mb = _get_ram_mb()

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    report = {
        "input_mode": model_cfg["input_mode"],
        "image_size": img_size,
        "device": str(device),
        "device_name": device_name,
        "sample_source": sample_src,
        "checkpoint": args.checkpoint,
        "parameters": {
            "total": int(total_params),
            "trainable": int(trainable_params),
            "total_millions": round(total_params / 1e6, 4),
        },
        "complexity": flops_info,
        "memory": {
            "model_weights_ram_mb": param_memory_mb,
            "checkpoint_file_mb": ckpt_size_mb,
            "peak_vram_forward_mb": round(peak_vram_fwd_mb, 3) if peak_vram_fwd_mb is not None else None,
            "peak_vram_gradcam_mb": round(peak_vram_gradcam_mb, 3) if peak_vram_gradcam_mb is not None else None,
            "python_peak_tracemalloc_mb": round(peak_py_mem / (1024.0 * 1024.0), 3),
            "process_rss_before_mb": round(ram_before_mb, 2) if ram_before_mb is not None else None,
            "process_rss_after_mb": round(ram_after_mb, 2) if ram_after_mb is not None else None,
        },
        "latency": {
            "forward_only": _stats_ms(fwd_times_ms),
            "preprocessing_ela": _stats_ms(pre_times_ms),
            "end_to_end_no_gradcam": _stats_ms(e2e_times_ms),
            "forward_plus_gradcam": _stats_ms(gradcam_times_ms),
        },
    }

    save_json(report, out_dir / "efficiency_report.json")
    print("=== LAPORAN EFISIENSI KOMPUTASI ===")
    print(f"Device       : {device_name} ({device})")
    print(f"Input mode   : {model_cfg['input_mode']} ({img_size}x{img_size})")
    print(f"Parameters   : {total_params:,} ({report['parameters']['total_millions']:.3f} M)")
    print(f"FLOPs        : {flops_info['gflops']:.4f} GFLOPs (method={flops_info['method']})")
    print(f"Weights mem  : {param_memory_mb:.2f} MB | VRAM peak fwd={report['memory']['peak_vram_forward_mb']} MB")
    print(f"Fwd latency  : {report['latency']['forward_only']['mean_ms']:.2f} ± {report['latency']['forward_only']['std_ms']:.2f} ms")
    print(f"Preproc ELA  : {report['latency']['preprocessing_ela']['mean_ms']:.2f} ms")
    print(f"End-to-end   : {report['latency']['end_to_end_no_gradcam']['mean_ms']:.2f} ms")
    print(f"Fwd+Grad-CAM : {report['latency']['forward_plus_gradcam']['mean_ms']:.2f} ms")
    print(f"[OK] Disimpan di: {out_dir / 'efficiency_report.json'}")


if __name__ == "__main__":
    main()

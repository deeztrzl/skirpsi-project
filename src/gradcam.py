"""Implementasi Grad-CAM (Selvaraju et al., IJCV 2020) untuk klasifikasi biner
MobileNetV2 + CBAM.

Menghasilkan heatmap area pada citra e-KTP yang paling memengaruhi keputusan model.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM menggunakan forward hook + tensor gradient hook (bebas konflik inplace)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._forward_handle = self.target_layer.register_forward_hook(self._save_activation)

    def _save_activation(
        self,
        module: nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def remove_hooks(self) -> None:
        if self._forward_handle is not None:
            self._forward_handle.remove()
            self._forward_handle = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Hitung heatmap Grad-CAM untuk satu citra (shape tensor: 1 x C x H x W).

        Args:
            input_tensor: tensor input tunggal (1, C, H, W).
            target_class: 1 untuk kelas 'manipulasi', 0 untuk kelas 'asli'.
                          Jika None, gunakan kelas prediksi tertinggi (target=1 bila p>=0.5).
            output_size: (height, width) keluaran heatmap. Default mengikuti input_tensor.

        Returns:
            (heatmap_norm [H, W] float32 rentang 0..1, prob_manipulasi float)
        """
        if input_tensor.dim() != 4 or input_tensor.size(0) != 1:
            raise ValueError("GradCAM.generate expects input_tensor shape (1, C, H, W)")

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        inp = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(inp)
        prob_manip = float(torch.sigmoid(logits[0, 0]).detach().cpu().item())

        if target_class is None:
            target_class = 1 if prob_manip >= 0.5 else 0

        score = logits[0, 0] if target_class == 1 else -logits[0, 0]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        acts = self._activations.detach().float()    # (1, K, h, w)
        grads = self._gradients.detach().float()     # (1, K, h, w)

        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, K, 1, 1)
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        target_hw = output_size if output_size is not None else (input_tensor.size(2), input_tensor.size(3))
        cam = F.interpolate(cam, size=target_hw, mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()

        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        if was_training:
            self.model.train()

        return cam_np.astype(np.float32), prob_manip


def overlay_heatmap_on_rgb(
    img_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> Tuple[np.ndarray, np.ndarray]:
    """Gabungkan heatmap float [0..1] ke atas citra RGB uint8.

    Returns:
        (heatmap_color_rgb uint8, overlay_rgb uint8)
    """
    h, w = img_rgb.shape[:2]
    if heatmap.shape[:2] != (h, w):
        hm = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        hm = heatmap
    hm = np.clip(hm, 0.0, 1.0)

    cmap = matplotlib.colormaps[colormap_name]
    hm_color = (cmap(hm)[:, :, :3] * 255.0).astype(np.uint8)
    overlay = (
        (1.0 - alpha) * img_rgb.astype(np.float32)
        + alpha * hm_color.astype(np.float32)
    )
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return hm_color, overlay


def compute_pointing_game_hit(
    heatmap: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
) -> bool:
    """Cek apakah titik aktivasi maksimum Grad-CAM berada di dalam area edit (bbox)."""
    y_max, x_max = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    x1, y1, x2, y2 = bbox_xyxy
    return bool(x1 <= x_max <= x2 and y1 <= y_max <= y2)

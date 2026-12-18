"""Arsitektur MobileNetV2 + CBAM dengan dukungan input RGB + ELA (6 channel)
dan opsi skema input untuk ablation / konfirmasi di tahap Modeling:
  - rgb_ela_6ch (default proposal)
  - rgb_only
  - ela_only
  - dual_stream
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models

from .cbam import CBAM


def _load_mobilenet_v2_backbone(pretrained: bool = True) -> models.MobileNetV2:
    """Muat MobileNetV2 kompatibel lintas versi torchvision."""
    if pretrained:
        try:
            weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
            return models.mobilenet_v2(weights=weights)
        except Exception as e:
            print(
                f"[WARN] Gagal memuat bobot ImageNet ({e}). "
                "Melanjutkan dengan inisialisasi acak."
            )
            return models.mobilenet_v2(weights=None)
    return models.mobilenet_v2(weights=None)


def _adapt_first_conv_to_6ch(conv: nn.Conv2d, pretrained: bool) -> nn.Conv2d:
    """Ubah lapisan konvolusi pertama MobileNetV2 dari 3 channel menjadi 6 channel."""
    new_conv = nn.Conv2d(
        in_channels=6,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        if pretrained:
            # 3 channel RGB mewarisi bobot ImageNet (diskalakan 0.5),
            # 3 channel ELA mewarisi bobot yang sama (0.5) agar magnitudo awal seimbang.
            w = conv.weight.data
            new_conv.weight[:, :3, :, :] = w * 0.5
            new_conv.weight[:, 3:, :, :] = w * 0.5
        else:
            nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
        if conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv.bias.data)
    return new_conv


def _disable_last_inplace_relu(features: nn.Sequential) -> None:
    """Matikan inplace pada ReLU6 terakhir agar hook Grad-CAM selalu aman."""
    for module in features[-1].modules():
        if isinstance(module, (nn.ReLU, nn.ReLU6)):
            module.inplace = False


class MobileNetV2CBAM(nn.Module):
    """Model deteksi manipulasi digital: MobileNetV2 + CBAM + Global Pooling + Classifier."""

    def __init__(
        self,
        input_mode: str = "rgb_ela_6ch",
        num_classes: int = 1,
        cbam_reduction: int = 16,
        cbam_kernel_size: int = 7,
        dropout: float = 0.3,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        valid_modes = ("rgb_ela_6ch", "rgb_only", "ela_only", "dual_stream")
        if input_mode not in valid_modes:
            raise ValueError(f"input_mode must be one of {valid_modes}, got {input_mode}")

        self.input_mode = input_mode
        self.num_classes = num_classes
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        if input_mode == "dual_stream":
            rgb_net = _load_mobilenet_v2_backbone(pretrained=pretrained)
            ela_net = _load_mobilenet_v2_backbone(pretrained=pretrained)
            self.rgb_features = rgb_net.features
            self.ela_features = ela_net.features
            _disable_last_inplace_relu(self.rgb_features)
            _disable_last_inplace_relu(self.ela_features)

            feat_ch = rgb_net.last_channel  # 1280
            self.rgb_cbam = CBAM(
                gate_channels=feat_ch,
                reduction_ratio=cbam_reduction,
                kernel_size=cbam_kernel_size,
            )
            self.ela_cbam = CBAM(
                gate_channels=feat_ch,
                reduction_ratio=cbam_reduction,
                kernel_size=cbam_kernel_size,
            )
            self.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(feat_ch * 2, num_classes),
            )
        else:
            backbone = _load_mobilenet_v2_backbone(pretrained=pretrained)
            if input_mode == "rgb_ela_6ch":
                backbone.features[0][0] = _adapt_first_conv_to_6ch(
                    backbone.features[0][0],
                    pretrained=pretrained,
                )
            self.features = backbone.features
            _disable_last_inplace_relu(self.features)

            feat_ch = backbone.last_channel  # 1280
            self.cbam = CBAM(
                gate_channels=feat_ch,
                reduction_ratio=cbam_reduction,
                kernel_size=cbam_kernel_size,
            )
            self.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(feat_ch, num_classes),
            )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Ekstrak feature map spasial setelah CBAM."""
        if self.input_mode == "dual_stream":
            x_rgb = x[:, :3, :, :]
            x_ela = x[:, 3:6, :, :]
            f_rgb = self.rgb_cbam(self.rgb_features(x_rgb))
            f_ela = self.ela_cbam(self.ela_features(x_ela))
            return torch.cat([f_rgb, f_ela], dim=1)

        if self.input_mode == "rgb_only":
            x_in = x[:, :3, :, :]
        elif self.input_mode == "ela_only":
            x_in = x[:, 3:6, :, :] if x.size(1) >= 6 else x[:, :3, :, :]
        else:
            x_in = x

        feat = self.features(x_in)
        feat = self.cbam(feat)
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        pooled = self.pool(feat).flatten(1)
        logits = self.classifier(pooled)
        return logits

    def get_gradcam_target_layer(self, layer_name: str = "cbam") -> nn.Module:
        """Kembalikan layer target untuk perhitungan Grad-CAM."""
        if self.input_mode == "dual_stream":
            if layer_name == "last_conv":
                return self.rgb_features[-1]
            return self.rgb_cbam

        if layer_name == "last_conv":
            return self.features[-1]
        if layer_name == "cbam":
            return self.cbam
        raise ValueError(f"Unknown Grad-CAM target layer: {layer_name}")

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze atau unfreeze ekstraktor fitur MobileNetV2 (CBAM & head tetap trainable)."""
        if self.input_mode == "dual_stream":
            for p in self.rgb_features.parameters():
                p.requires_grad = trainable
            for p in self.ela_features.parameters():
                p.requires_grad = trainable
        else:
            for p in self.features.parameters():
                p.requires_grad = trainable

    def get_parameter_groups(
        self,
        base_lr: float,
        backbone_lr_multiplier: float = 0.2,
    ) -> list[dict]:
        """Pisahkan learning rate untuk backbone vs modul CBAM & classifier."""
        backbone_params = []
        head_params = []
        if self.input_mode == "dual_stream":
            backbone_params.extend(self.rgb_features.parameters())
            backbone_params.extend(self.ela_features.parameters())
            head_params.extend(self.rgb_cbam.parameters())
            head_params.extend(self.ela_cbam.parameters())
        else:
            backbone_params.extend(self.features.parameters())
            head_params.extend(self.cbam.parameters())
        head_params.extend(self.classifier.parameters())

        return [
            {"params": [p for p in backbone_params if p.requires_grad], "lr": base_lr * backbone_lr_multiplier},
            {"params": [p for p in head_params if p.requires_grad], "lr": base_lr},
        ]

    def expected_input_channels(self) -> int:
        if self.input_mode in ("rgb_ela_6ch", "dual_stream"):
            return 6
        return 3


def build_model(model_cfg: Dict, pretrained_override: bool | None = None) -> MobileNetV2CBAM:
    """Bangun instance MobileNetV2CBAM dari konfigurasi YAML."""
    pretrained = (
        model_cfg.get("imagenet_pretrained", True)
        if pretrained_override is None
        else pretrained_override
    )
    return MobileNetV2CBAM(
        input_mode=model_cfg.get("input_mode", "rgb_ela_6ch"),
        num_classes=int(model_cfg.get("num_classes", 1)),
        cbam_reduction=int(model_cfg.get("cbam_reduction", 16)),
        cbam_kernel_size=int(model_cfg.get("cbam_kernel_size", 7)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        pretrained=bool(pretrained),
    )


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Kembalikan (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

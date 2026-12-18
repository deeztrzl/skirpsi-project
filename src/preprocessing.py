"""Preprocessing citra e-KTP: pemeriksaan kualitas, anonimisasi EXIF,
pemotongan area kartu dengan OpenCV, perhitungan ELA (Pillow + NumPy),
dan simulasi kompresi ulang / perubahan resolusi.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

# Tabel kuantisasi luminance standar IJG (JPEG Annex K.1, quality = 50)
_STD_LUMINANCE_QTABLE = np.array(
    [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ],
    dtype=np.float32,
)


def _ijg_qtable(quality: int) -> np.ndarray:
    """Bangun tabel kuantisasi luminance standar IJG untuk kualitas 1..100."""
    q = max(1, min(100, int(quality)))
    if q < 50:
        scale = 5000.0 / q
    else:
        scale = 200.0 - 2.0 * q
    table = np.floor((_STD_LUMINANCE_QTABLE * scale + 50.0) / 100.0)
    return np.clip(table, 1.0, 255.0)


_IJG_TABLES = {q: _ijg_qtable(q) for q in range(1, 101)}


def estimate_jpeg_quality(image_or_path: Image.Image | str | Path) -> Optional[int]:
    """Estimasi kualitas kompresi JPEG (1-100) dari quantization table luminance.

    Mengembalikan None jika berkas bukan JPEG atau tidak memiliki quantization table.
    """
    close_after = False
    if isinstance(image_or_path, (str, Path)):
        img = Image.open(image_or_path)
        close_after = True
    else:
        img = image_or_path

    try:
        qtables = getattr(img, "quantization", None)
        if not qtables or 0 not in qtables:
            return None
        q0 = np.array(qtables[0], dtype=np.float32)
        if q0.size != 64:
            return None

        best_q = None
        best_err = float("inf")
        for q, std_table in _IJG_TABLES.items():
            # MAE terhadap tabel standar IJG (q=1..100)
            err = float(np.mean(np.abs(q0 - std_table)))
            if err < best_err:
                best_err = err
                best_q = q
        return best_q
    finally:
        if close_after:
            img.close()


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Baca citra dengan koreksi orientasi EXIF dan kembalikan array RGB uint8."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return np.array(img.convert("RGB"), dtype=np.uint8)


def save_image_rgb(
    img_rgb: np.ndarray,
    path: str | Path,
    jpeg_quality: Optional[int] = None,
) -> None:
    """Simpan array RGB uint8 tanpa metadata EXIF."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pil_img = Image.fromarray(img_rgb.astype(np.uint8), mode="RGB")
    ext = p.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        q = int(jpeg_quality) if jpeg_quality is not None else 95
        pil_img.save(str(p), format="JPEG", quality=q, subsampling=0)
    elif ext == ".png":
        pil_img.save(str(p), format="PNG")
    else:
        pil_img.save(str(p))


def compute_sharpness_laplacian(img_rgb: np.ndarray) -> float:
    """Hitung skor ketajaman menggunakan variansi Laplacian."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_brightness_stats(img_rgb: np.ndarray) -> Tuple[float, float]:
    """Hitung rata-rata dan standar deviasi kecerahan grayscale."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return float(gray.mean()), float(gray.std())


def extract_safe_exif_summary(path: str | Path) -> Dict[str, Any]:
    """Ekstrak informasi teknis non-identitas dari EXIF (perangkat/kamera/orientasi)."""
    summary: Dict[str, Any] = {
        "device_make": None,
        "device_model": None,
        "software": None,
        "has_exif": False,
    }
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return summary
            summary["has_exif"] = True
            # Tag standar: 271=Make, 272=Model, 305=Software
            make = exif.get(271)
            model = exif.get(272)
            software = exif.get(305)
            summary["device_make"] = str(make).strip() if make else None
            summary["device_model"] = str(model).strip() if model else None
            summary["software"] = str(software).strip() if software else None
    except Exception:
        pass
    return summary


def check_image_quality(
    path: str | Path,
    cfg_qc: Dict[str, Any],
) -> Dict[str, Any]:
    """Periksa apakah citra memadai untuk dinilai atau berstatus 'tidak dapat dinilai'.

    Kriteria (sesuai proposal): resolusi, estimasi kualitas kompresi JPEG,
    dan indikasi ketajaman/blur.
    """
    reasons: List[str] = []
    min_w = int(cfg_qc.get("min_width", 400))
    min_h = int(cfg_qc.get("min_height", 250))
    min_q = cfg_qc.get("min_jpeg_quality", 50)
    min_sharp = float(cfg_qc.get("min_sharpness_laplacian", 40.0))

    try:
        with Image.open(path) as raw_img:
            fmt = raw_img.format
            jpeg_q = estimate_jpeg_quality(raw_img)
            img = ImageOps.exif_transpose(raw_img).convert("RGB")
            img_rgb = np.array(img, dtype=np.uint8)
    except Exception as e:
        return {
            "is_assessable": False,
            "status": "tidak dapat dinilai",
            "reasons": [f"file_unreadable: {e}"],
            "format": None,
            "width": 0,
            "height": 0,
            "jpeg_quality": None,
            "sharpness": 0.0,
            "mean_brightness": 0.0,
            "std_brightness": 0.0,
        }

    h, w = img_rgb.shape[:2]
    sharpness = compute_sharpness_laplacian(img_rgb)
    mean_b, std_b = compute_brightness_stats(img_rgb)

    if w < min_w or h < min_h:
        reasons.append(f"low_resolution({w}x{h}<{min_w}x{min_h})")
    if jpeg_q is not None and min_q is not None and jpeg_q < int(min_q):
        reasons.append(f"low_jpeg_quality({jpeg_q}<{int(min_q)})")
    if sharpness < min_sharp:
        reasons.append(f"blurry({sharpness:.1f}<{min_sharp:.1f})")

    is_ok = len(reasons) == 0
    return {
        "is_assessable": is_ok,
        "status": "memadai" if is_ok else "tidak dapat dinilai",
        "reasons": reasons,
        "format": fmt,
        "width": w,
        "height": h,
        "jpeg_quality": jpeg_q,
        "sharpness": round(sharpness, 2),
        "mean_brightness": round(mean_b, 2),
        "std_brightness": round(std_b, 2),
    }


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Urutkan 4 titik sudut: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_warp(
    img_rgb: np.ndarray,
    pts: np.ndarray,
    target_width: int = 856,
    target_height: int = 540,
) -> Tuple[np.ndarray, float]:
    """Lakukan koreksi perspektif 4 titik ke ukuran kartu e-KTP standar."""
    rect = _order_quad_points(pts.astype(np.float32))
    (tl, tr, br, bl) = rect

    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_w = max(width_a, width_b)

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_h = max(height_a, height_b)

    if max_h < 1e-6 or max_w < 1e-6:
        return img_rgb, 0.0

    # Jika orientasi terdeteksi portrait (tinggi > lebar), putar urutan titik 90 derajat
    if max_h > max_w:
        rect = np.array([bl, tl, tr, br], dtype=np.float32)
        max_w, max_h = max_h, max_w

    aspect = max_w / max_h
    dst = np.array(
        [
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        img_rgb,
        matrix,
        (target_width, target_height),
        flags=cv2.INTER_CUBIC,
    )
    return warped, aspect


def _find_card_quad_candidates(
    gray: np.ndarray,
    img_area: float,
    min_area_ratio: float,
    max_area_ratio: float,
) -> List[Tuple[float, np.ndarray]]:
    """Cari kandidat kontur 4 sudut dari beberapa metode segmentasi."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    edges_list = []
    # Strategi 1: Canny + dilation/close
    edges1 = cv2.Canny(blurred, 50, 150)
    edges1 = cv2.morphologyEx(edges1, cv2.MORPH_CLOSE, kernel, iterations=2)
    edges_list.append(edges1)

    # Strategi 2: Canny ambang adaptif (median)
    med = float(np.median(blurred))
    lo = int(max(0, 0.66 * med))
    hi = int(min(255, 1.33 * med))
    edges2 = cv2.Canny(blurred, lo, hi)
    edges2 = cv2.morphologyEx(edges2, cv2.MORPH_CLOSE, kernel, iterations=2)
    edges_list.append(edges2)

    # Strategi 3: Otsu threshold
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges3 = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=2)
    edges_list.append(edges3)
    edges_list.append(cv2.bitwise_not(edges3))

    candidates: List[Tuple[float, np.ndarray]] = []
    for mask in edges_list:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            area_ratio = area / img_area
            if not (min_area_ratio <= area_ratio <= max_area_ratio):
                continue

            peri = cv2.arcLength(cnt, True)
            for eps in (0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    candidates.append((area_ratio, approx.reshape(4, 2)))
                    break

    # Urutkan dari area terbesar
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


def crop_ektp_card(
    img_rgb: np.ndarray,
    cfg_crop: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Potong area kartu e-KTP menggunakan deteksi kontur OpenCV dan koreksi perspektif.

    Mengembalikan:
      (cropped_rgb atau None jika gagal, info_dict)
    """
    h, w = img_rgb.shape[:2]
    img_area = float(h * w)
    target_w = int(cfg_crop.get("target_width", 856))
    target_h = int(cfg_crop.get("target_height", 540))
    min_area = float(cfg_crop.get("min_area_ratio", 0.15))
    max_area = float(cfg_crop.get("max_area_ratio", 0.99))
    aspect_min = float(cfg_crop.get("aspect_ratio_min", 1.25))
    aspect_max = float(cfg_crop.get("aspect_ratio_max", 1.95))
    fallback_full = bool(cfg_crop.get("fallback_to_full_image", False))

    # Downscale sementara jika citra sangat besar agar deteksi kontur stabil & cepat
    scale = 1.0
    max_det_side = 1200
    if max(h, w) > max_det_side:
        scale = max_det_side / float(max(h, w))
        det_img = cv2.resize(
            img_rgb,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        det_img = img_rgb

    gray = cv2.cvtColor(det_img, cv2.COLOR_RGB2GRAY)
    det_area = float(det_img.shape[0] * det_img.shape[1])
    candidates = _find_card_quad_candidates(gray, det_area, min_area, max_area)

    for area_ratio, quad in candidates:
        quad_orig = quad / scale
        warped, aspect = _four_point_warp(img_rgb, quad_orig, target_w, target_h)
        if aspect_min <= aspect <= aspect_max:
            return warped, {
                "cropped": True,
                "method": "perspective_quad",
                "area_ratio": round(area_ratio, 4),
                "aspect_ratio": round(aspect, 4),
                "quad_points": quad_orig.round(2).tolist(),
            }

    # Jika gambar sendiri sudah berasio mendekati kartu e-KTP penuh (hasil scan/crop manual)
    img_aspect = float(max(w, h)) / float(min(w, h))
    if fallback_full:
        resized = img_rgb if w >= h else cv2.rotate(img_rgb, cv2.ROTATE_90_CLOCKWISE)
        resized = cv2.resize(resized, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        return resized, {
            "cropped": True,
            "method": "fallback_full_image",
            "area_ratio": 1.0,
            "aspect_ratio": round(img_aspect, 4),
            "quad_points": None,
        }

    return None, {
        "cropped": False,
        "method": "failed",
        "area_ratio": 0.0,
        "aspect_ratio": round(img_aspect, 4),
        "quad_points": None,
    }


def resave_jpeg_memory(img_rgb: np.ndarray, quality: int = 95) -> np.ndarray:
    """Kompres ulang citra RGB ke JPEG di memori (Pillow) dan baca kembali sebagai RGB."""
    pil_img = Image.fromarray(img_rgb.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(quality), subsampling=0)
    buf.seek(0)
    with Image.open(buf) as resaved:
        return np.array(resaved.convert("RGB"), dtype=np.uint8)


def compute_ela(
    img_rgb: np.ndarray,
    jpeg_quality: int = 95,
    scale_mode: str = "auto",
    scale_factor: float = 10.0,
) -> np.ndarray:
    """Hitung peta Error Level Analysis (ELA) menggunakan Pillow & NumPy.

    Args:
        img_rgb: array RGB uint8 (H, W, 3).
        jpeg_quality: kualitas kompresi ulang JPEG (sesuai proposal: 95).
        scale_mode:
            - "auto": skala klasik 255 / max_diff agar perbedaan tampak penuh.
            - "fixed": skala tetap diff * scale_factor di-clip ke [0, 255]
              (menjaga magnitudo absolut konsisten antar citra).
        scale_factor: faktor pengali jika scale_mode == "fixed".
    """
    resaved_rgb = resave_jpeg_memory(img_rgb, quality=jpeg_quality)
    diff = np.abs(img_rgb.astype(np.float32) - resaved_rgb.astype(np.float32))

    if scale_mode == "auto":
        max_diff = float(diff.max())
        if max_diff < 1e-6:
            return np.zeros_like(img_rgb, dtype=np.uint8)
        ela = diff * (255.0 / max_diff)
    elif scale_mode == "fixed":
        ela = diff * float(scale_factor)
    else:
        raise ValueError(f"Unsupported ELA scale_mode: {scale_mode}")

    return np.clip(ela, 0, 255).astype(np.uint8)


def apply_degradation(
    img_rgb: np.ndarray,
    jpeg_quality: Optional[int] = None,
    scale: Optional[float] = None,
    max_side: Optional[int] = None,
) -> np.ndarray:
    """Simulasikan perubahan resolusi dan/atau kompresi JPEG ulang.

    Digunakan untuk:
      1) Augmentasi online data latih (sebelum menghitung ulang ELA).
      2) Uji robustness (meniru pengiriman lewat aplikasi pesan).
    """
    out = img_rgb.copy()
    h, w = out.shape[:2]

    # Perubahan resolusi berdasarkan max_side (seperti WhatsApp/aplikasi pesan)
    if max_side is not None and max(h, w) > int(max_side):
        ratio = float(max_side) / float(max(h, w))
        new_w = max(1, int(round(w * ratio)))
        new_h = max(1, int(round(h * ratio)))
        out = cv2.resize(out, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = out.shape[:2]

    # Perubahan resolusi berdasarkan faktor skala
    if scale is not None and abs(float(scale) - 1.0) > 1e-6:
        s = float(scale)
        new_w = max(1, int(round(w * s)))
        new_h = max(1, int(round(h * s)))
        out = cv2.resize(out, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Kompresi JPEG ulang
    if jpeg_quality is not None:
        out = resave_jpeg_memory(out, quality=int(jpeg_quality))

    return out

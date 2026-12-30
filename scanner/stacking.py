"""Two-frame burst stacking: sub-pixel alignment and quality-aware fusion.

Two 12 MP captures cannot truly double spatial resolution, but fusing a
well-aligned second frame reduces uncorrelated noise and slightly improves
effective detail. An optional Lanczos upscale (``stack_output_scale``) produces
a larger deliverable without inventing synthetic detail through a generative
model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from .config import Settings
from .models import QualityResult

_ECC_WORK_DIMENSION = 1000
_MIN_ECC_CORRELATION = 0.65
_MIN_QUALITY_RATIO = 0.25


@dataclass
class StackResult:
    image: np.ndarray
    used: bool
    info: dict[str, Any] = field(default_factory=dict)


def _gray_normalised(crop_bgr: np.ndarray, scale: float) -> np.ndarray:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if scale < 1.0:
        gray = cv2.resize(
            gray,
            (max(1, int(round(gray.shape[1] * scale))), max(1, int(round(gray.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return gray.astype(np.float32) / 255.0


def _registration_plausible(
    warp_small: np.ndarray, base_small_shape: tuple[int, int]
) -> tuple[bool, float, float]:
    """Check affine scale/rotation/translation before using it for fusion."""

    linear = warp_small[:, :2].astype(np.float64)
    translation = warp_small[:, 2].astype(np.float64)
    singular_values = np.linalg.svd(linear, compute_uv=False)
    scale_min = float(singular_values.min())
    scale_max = float(singular_values.max())
    rotation_deg = abs(
        float(np.degrees(np.arctan2(linear[1, 0] - linear[0, 1], linear[0, 0] + linear[1, 1])))
    )
    base_h, base_w = base_small_shape
    shift_px = float(np.linalg.norm(translation))
    limit = 0.06 * float(min(base_h, base_w))
    plausible = (
        0.97 <= scale_min <= 1.035
        and 0.97 <= scale_max <= 1.035
        and rotation_deg <= 2.5
        and shift_px <= limit
    )
    return plausible, shift_px, float(0.5 * (scale_min + scale_max))


def _align_second(
    base_crop: np.ndarray, second_crop: np.ndarray
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
    base_h, base_w = base_crop.shape[:2]
    second_h, second_w = second_crop.shape[:2]
    base_scale = min(1.0, _ECC_WORK_DIMENSION / float(max(base_h, base_w)))
    second_scale = min(1.0, _ECC_WORK_DIMENSION / float(max(second_h, second_w)))
    base_small = _gray_normalised(base_crop, base_scale)
    second_small = _gray_normalised(second_crop, second_scale)

    # Initial guess maps the second crop onto the base crop in ECC work space.
    scale_x_small = (base_scale / second_scale) * (base_w / float(second_w))
    scale_y_small = (base_scale / second_scale) * (base_h / float(second_h))
    initial = np.array(
        [[scale_x_small, 0.0, 0.0], [0.0, scale_y_small, 0.0]], dtype=np.float32
    )
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        60,
        1e-4,
    )
    try:
        correlation, warp_small = cv2.findTransformECC(
            base_small,
            second_small,
            initial.copy(),
            cv2.MOTION_AFFINE,
            criteria,
            None,
            5,
        )
    except cv2.error as exc:
        return None, None, {"reason": "registration_failed", "detail": str(exc)[:200]}

    if not np.all(np.isfinite(warp_small)):
        return None, None, {"reason": "registration_failed", "detail": "non-finite transform"}
    if float(correlation) < _MIN_ECC_CORRELATION:
        return None, None, {
            "reason": "low_registration_correlation",
            "ecc_correlation": round(float(correlation), 4),
        }
    plausible, shift_small, scale = _registration_plausible(
        warp_small, base_small.shape[:2]
    )
    if not plausible:
        return None, None, {
            "reason": "implausible_registration",
            "ecc_correlation": round(float(correlation), 4),
            "shift": round(shift_small, 3),
        }

    # Convert the ECC work-space affine transform back to full-resolution pixels.
    sx_b = base_small.shape[1] / float(base_w)
    sy_b = base_small.shape[0] / float(base_h)
    sx_s = second_small.shape[1] / float(second_w)
    sy_s = second_small.shape[0] / float(second_h)
    to_full = np.diag([1.0 / sx_b, 1.0 / sy_b, 1.0])
    from_second_full = np.diag([sx_s, sy_s, 1.0])
    warp_small_h = np.vstack([warp_small.astype(np.float64), [0.0, 0.0, 1.0]])
    warp_full = (to_full @ warp_small_h @ from_second_full)[:2, :].astype(np.float32)

    aligned = cv2.warpAffine(
        second_crop,
        warp_full,
        (base_w, base_h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    valid = cv2.warpAffine(
        np.full((second_h, second_w), 255, dtype=np.uint8),
        warp_full,
        (base_w, base_h),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid = cv2.erode((valid > 250).astype(np.uint8), np.ones((5, 5), np.uint8))
    if float(valid.mean()) < 0.85:
        return None, None, {
            "reason": "registration_out_of_bounds",
            "ecc_correlation": round(float(correlation), 4),
        }

    # Convert ECC's work-space shift into full-resolution pixels for reporting.
    shift_full = float(
        np.linalg.norm(warp_full[:, 2].astype(np.float64) / np.array([sx_b, sy_b]))
    )
    info = {
        "reason": None,
        "ecc_correlation": round(float(correlation), 4),
        "registration_shift_px": round(shift_full, 3),
        "registration_scale": round(scale, 5),
        "valid_overlap_fraction": round(float(valid.mean()), 4),
    }
    return aligned, valid, info


def _upscale_with_sharpening(crop_bgr: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 1.0001:
        return crop_bgr
    height, width = crop_bgr.shape[:2]
    target = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    resized = cv2.resize(crop_bgr, target, interpolation=cv2.INTER_LANCZOS4)
    blurred = cv2.GaussianBlur(resized, (0, 0), sigmaX=max(0.7, 0.75 * scale))
    sharpened = cv2.addWeighted(resized, 1.22, blurred, -0.22, 0.0)
    return sharpened


def stack_pair(
    base_crop: np.ndarray,
    second_crop: np.ndarray,
    base_quality: QualityResult,
    second_quality: QualityResult,
    settings: Settings,
) -> StackResult:
    """Align ``second_crop`` to ``base_crop`` and fuse them.

    The base frame should already be the preferred frame. If registration or
    quality checks fail, the base crop is returned unchanged with diagnostics.
    """

    info: dict[str, Any] = {
        "used": False,
        "frames": 1,
        "enabled": True,
        "output_scale": float(settings.stack_output_scale),
    }
    if not settings.stack_burst_pairs:
        info["enabled"] = False
        info["reason"] = "disabled"
        return StackResult(image=_upscale_with_sharpening(base_crop, settings.stack_output_scale), used=False, info=info)

    flag_penalty = 0.5 if second_quality.flags else 1.0
    ratio = float(
        np.clip(
            second_quality.composite_score / max(base_quality.composite_score, 1e-6),
            0.0,
            1.0,
        )
        * flag_penalty
    )
    if ratio < _MIN_QUALITY_RATIO:
        info["reason"] = "second_frame_not_competitive"
        info["quality_ratio"] = round(ratio, 4)
        return StackResult(image=_upscale_with_sharpening(base_crop, settings.stack_output_scale), used=False, info=info)

    aligned, valid_mask, alignment = _align_second(base_crop, second_crop)
    if aligned is None or valid_mask is None:
        info.update(alignment)
        return StackResult(image=_upscale_with_sharpening(base_crop, settings.stack_output_scale), used=False, info=info)

    second_weight = float(
        np.clip(
            float(settings.stack_second_weight) * ratio,
            0.0,
            float(settings.stack_second_weight),
        )
    )
    # Exposure/colour matching: remove global mean offset of the second frame so
    # blending cannot create a brightness ghost even after auto-exposure drift.
    valid_bool = valid_mask > 0
    aligned_float = aligned.astype(np.float32)
    base_float = base_crop.astype(np.float32)
    if np.any(valid_bool):
        for channel in range(3):
            offset = float(
                base_float[:, :, channel][valid_bool].mean()
                - aligned_float[:, :, channel][valid_bool].mean()
            )
            aligned_float[:, :, channel] += offset

    alpha = (valid_mask.astype(np.float32) * second_weight)[:, :, None]
    fused = base_float * (1.0 - alpha) + aligned_float * alpha
    fused = np.clip(fused + 0.5, 0.0, 255.0).astype(np.uint8)
    fused = _upscale_with_sharpening(fused, float(settings.stack_output_scale))

    info.update(alignment)
    info.update(
        {
            "used": True,
            "frames": 2,
            "second_weight": round(second_weight, 4),
            "quality_ratio": round(ratio, 4),
            "output_scale": float(settings.stack_output_scale),
            "output_width": int(fused.shape[1]),
            "output_height": int(fused.shape[0]),
        }
    )
    return StackResult(image=fused, used=True, info=info)


def single_frame_result(crop_bgr: np.ndarray, settings: Settings) -> StackResult:
    """Upscale a single frame when requested, without claiming it was stacked."""

    output = _upscale_with_sharpening(crop_bgr, float(settings.stack_output_scale))
    return StackResult(
        image=output,
        used=False,
        info={
            "used": False,
            "frames": 1,
            "enabled": bool(settings.stack_burst_pairs),
            "output_scale": float(settings.stack_output_scale),
            "reason": "no_duplicate_frame",
        },
    )

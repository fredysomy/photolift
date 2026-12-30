"""Automatic quality checks for detected and warped photographs."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from .config import Settings
from .models import DetectionResult, QualityResult

_ANALYSIS_MAX_DIMENSION = 1000
_GLARE_ANALYSIS_MAX_DIMENSION = 1200

BLOCKING_FLAG_ORDER = (
    "detection_failed",
    "incomplete_visibility",
    "multiple_boundaries",
    "orientation_uncertain",
    "implausible_aspect_ratio",
    "low_contrast",
    "low_confidence",
    "blurry",
    "bad_exposure",
    "glare_suspected",
    "low_resolution",
)


def _fit_max(gray: np.ndarray, max_dimension: int) -> np.ndarray:
    height, width = gray.shape[:2]
    longest = max(height, width)
    if longest <= max_dimension:
        return gray
    scale = max_dimension / float(longest)
    return cv2.resize(
        gray,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def sharpness_metric(crop_bgr: np.ndarray) -> float:
    """Variance of the Laplacian on a resolution-normalised grayscale crop."""

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    # Exclude a thin outer band so high-contrast crop-edge pixels (the photo
    # border against the board) do not mask a blurry photograph interior.
    margin_x = int(round(width * 0.035))
    margin_y = int(round(height * 0.035))
    if width - 2 * margin_x >= 32 and height - 2 * margin_y >= 32:
        gray = gray[margin_y : height - margin_y, margin_x : width - margin_x]
    normalized = _fit_max(gray, _ANALYSIS_MAX_DIMENSION)
    laplacian = cv2.Laplacian(normalized, cv2.CV_64F, ksize=3)
    return float(laplacian.var())


def _exposure_metrics(gray_small: np.ndarray) -> tuple[float, float, float, float]:
    values = gray_small.astype(np.float32)
    mean = float(values.mean())
    dark_fraction = float(np.mean(values < 15.0))
    clipped_fraction = float(np.mean(values >= 250.0))
    mean_score = float(np.clip(1.0 - abs(mean - 120.0) / 115.0, 0.0, 1.0))
    clip_score = float(np.clip(1.0 - max(0.0, clipped_fraction - 0.02) / 0.20, 0.0, 1.0))
    dark_score = float(np.clip(1.0 - max(0.0, dark_fraction - 0.03) / 0.35, 0.0, 1.0))
    score = 0.40 * mean_score + 0.30 * clip_score + 0.30 * dark_score
    return score, mean, dark_fraction, clipped_fraction


def _glare_metrics(crop_bgr: np.ndarray) -> tuple[float, float]:
    """Return (highlight_fraction, largest_interior_clipped_patch_fraction).

    Clipped, near-neutral pixels are treated as candidate specular reflections.
    A component touching the crop border is ignored when looking for a compact
    interior blob, because white print borders naturally touch the edge.
    """

    height, width = crop_bgr.shape[:2]
    longest = max(height, width)
    if longest > _GLARE_ANALYSIS_MAX_DIMENSION:
        scale = _GLARE_ANALYSIS_MAX_DIMENSION / float(longest)
        analysis = cv2.resize(
            crop_bgr,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        analysis = crop_bgr
    gray = cv2.cvtColor(analysis, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(analysis, cv2.COLOR_BGR2HSV)
    # Resizing can blur saturated highlights slightly; use a small tolerance.
    highlight = ((gray >= 247) & (hsv[:, :, 1] <= 60)).astype(np.uint8)
    total = float(height * width)
    highlight_fraction = float(highlight.sum()) / total if total > 0 else 0.0
    if not highlight.any():
        return highlight_fraction, 0.0

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(highlight, connectivity=8)
    ah, aw = gray.shape[:2]
    largest_interior = 0.0
    for index in range(1, count):
        x, y, component_width, component_height, area = stats[index]
        touches_border = (
            x <= 2 or y <= 2 or (x + component_width) >= aw - 2 or (y + component_height) >= ah - 2
        )
        if not touches_border:
            largest_interior = max(largest_interior, float(area) / total)
    return highlight_fraction, largest_interior


def assess_quality(
    crop_bgr: np.ndarray,
    detection: DetectionResult,
    settings: Settings,
    extra_flags: Iterable[str] = (),
) -> QualityResult:
    """Evaluate sharpness, exposure, glare, resolution, and detection flags."""

    if crop_bgr is None or crop_bgr.size == 0:
        flags = list(dict.fromkeys(["detection_failed", *detection.flags, *extra_flags]))
        return QualityResult(passed=False, flags=flags, composite_score=0.0)

    height, width = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray_small = _fit_max(gray, _ANALYSIS_MAX_DIMENSION)

    sharpness = sharpness_metric(crop_bgr)
    exposure_score, mean, dark_fraction, clipped_fraction = _exposure_metrics(gray_small)
    highlight_fraction, interior_patch_fraction = _glare_metrics(crop_bgr)

    flags: list[str] = [*detection.flags, *extra_flags]
    if sharpness < float(settings.blur_threshold):
        flags.append("blurry")
    if (
        mean < 40.0
        or mean > 215.0
        or dark_fraction > 0.30
        or clipped_fraction > 0.20
    ):
        flags.append("bad_exposure")
    glare_limit = float(settings.glare_max_fraction)
    patch_limit = max(0.02, glare_limit * 0.5)
    if highlight_fraction > glare_limit or interior_patch_fraction >= patch_limit:
        flags.append("glare_suspected")
    if min(height, width) < int(settings.min_crop_side_px):
        flags.append("low_resolution")

    ordered_flags = [flag for flag in BLOCKING_FLAG_ORDER if flag in flags]
    ordered_flags.extend(flag for flag in flags if flag not in ordered_flags)
    ordered_flags = list(dict.fromkeys(ordered_flags))

    threshold = max(float(settings.blur_threshold), 1.0)
    sharpness_component = float(
        np.clip(np.log1p(sharpness) / np.log1p(4.0 * threshold), 0.0, 1.25)
    )
    composite_score = float(
        0.65 * sharpness_component
        + 0.25 * exposure_score
        + 0.10 * min(max(float(detection.confidence), 0.0), 1.0)
    )

    metrics: dict[str, float] = {
        "mean_luma": mean,
        "dark_fraction": dark_fraction,
        "clipped_fraction": clipped_fraction,
        "highlight_fraction": highlight_fraction,
        "interior_highlight_patch_fraction": interior_patch_fraction,
        "crop_width": float(width),
        "crop_height": float(height),
        "sharpness": sharpness,
    }
    return QualityResult(
        passed=len(ordered_flags) == 0,
        flags=ordered_flags,
        sharpness=sharpness,
        exposure_score=exposure_score,
        glare_fraction=highlight_fraction,
        composite_score=composite_score,
        metrics=metrics,
    )


def failed_detection_quality(detection: DetectionResult) -> QualityResult:
    """Quality placeholder used when no crop can be produced."""

    flags = list(dict.fromkeys(detection.flags or ["detection_failed"]))
    return QualityResult(passed=False, flags=flags, composite_score=0.0)

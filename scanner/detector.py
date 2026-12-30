"""Photograph boundary detection from an overhead camera frame.

The detector generates candidate quadrilaterals from several complementary
masks (optional empty-board reference, border-estimated background, Canny
edges, adaptive thresholding, and global Otsu thresholding), validates each
candidate against physical-plausibility rules, clusters agreeing proposals,
and returns the best supported quad with a calibrated confidence score.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np

from .config import Settings
from .models import Candidate, DetectionResult
from .perspective import GeometryError, corner_side_lengths, order_corners

_METHOD_BACKGROUND_REFERENCE = "background_reference"
_METHOD_BORDER_COLOUR = "border_colour"
_METHOD_CANNY = "canny"
_METHOD_ADAPTIVE_INVERSE = "adaptive_threshold_inverse"
_METHOD_ADAPTIVE_DIRECT = "adaptive_threshold_direct"
_METHOD_OTSU_LIGHT = "otsu_light"
_METHOD_OTSU_DARK = "otsu_dark"

_MIN_INTERIOR_ANGLE = 50.0
_MAX_INTERIOR_ANGLE = 130.0
_MAX_OPPOSITE_SIDE_RATIO = 2.2
_MIN_SOLIDITY = 0.94


@dataclass(frozen=True)
class _WorkContext:
    image: np.ndarray
    lab: np.ndarray
    gray: np.ndarray
    bg_distance: np.ndarray
    gradient: np.ndarray
    height: int
    width: int
    min_dim: int
    threshold_scale: float
    min_contrast: float
    background_reference_used: bool
    background_reference_compatible: bool


def _odd(value: float, minimum: int = 3) -> int:
    number = max(minimum, int(round(value)))
    return number if number % 2 == 1 else number + 1


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _resize_for_detection(image_bgr: np.ndarray, max_dimension: int) -> tuple[np.ndarray, float, float]:
    height, width = image_bgr.shape[:2]
    longest = max(height, width)
    if longest <= max_dimension:
        return image_bgr, 1.0, 1.0
    scale = max_dimension / float(longest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, width / float(new_width), height / float(new_height)


def _clean_mask(
    mask: np.ndarray, close_kernel: int, open_kernel: int, fill_external: bool = True
) -> np.ndarray:
    """Morphologically clean a boolean mask and fill external contours."""

    cleaned = (mask.astype(np.uint8) * 255)
    if close_kernel >= 3:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, _ellipse(close_kernel))
    if open_kernel >= 3:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, _ellipse(open_kernel))
    if fill_external:
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cleaned = np.zeros_like(cleaned)
        if contours:
            cv2.drawContours(cleaned, contours, -1, 255, thickness=cv2.FILLED)
    return cleaned


def _estimate_border_background(lab: np.ndarray) -> np.ndarray:
    """Fit a smooth (quadratic) Lab background surface from frame borders.

    This handles LED falloff and mild vignetting better than a single median
    colour while remaining robust to a photograph touching part of the border.
    """

    height, width = lab.shape[:2]
    band_y = max(3, int(round(height * 0.03)))
    band_x = max(3, int(round(width * 0.03)))
    border_mask = np.zeros((height, width), dtype=bool)
    border_mask[:band_y, :] = True
    border_mask[-band_y:, :] = True
    border_mask[:, :band_x] = True
    border_mask[:, -band_x:] = True

    x_1d = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    y_1d = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    x_grid, y_grid = np.meshgrid(x_1d, y_1d)
    xy_grid = x_grid * y_grid
    x2_grid = x_grid * x_grid
    y2_grid = y_grid * y_grid

    xs = x_grid[border_mask].astype(np.float64)
    ys = y_grid[border_mask].astype(np.float64)
    features = np.column_stack(
        [np.ones_like(xs), xs, ys, xs * ys, xs * xs, ys * ys]
    )
    values = lab[border_mask].astype(np.float64)

    # Deterministic subsampling keeps the least-squares solve fast on large frames.
    stride = max(1, values.shape[0] // 12000)
    features = features[::stride]
    values = values[::stride]

    prediction = np.empty_like(lab, dtype=np.float32)
    for channel in range(3):
        target = values[:, channel]
        keep = np.ones(target.shape[0], dtype=bool)
        coefficients = np.zeros(6, dtype=np.float64)
        for _ in range(4):
            if int(keep.sum()) < 16:
                break
            coefficients = np.linalg.lstsq(features[keep], target[keep], rcond=None)[0]
            residual = np.abs(target - features @ coefficients)
            cutoff = max(float(np.percentile(residual[keep], 82.0)), 1.0)
            new_keep = residual <= cutoff
            if int(new_keep.sum()) < 16:
                break
            keep = new_keep
        prediction[:, :, channel] = (
            coefficients[0]
            + coefficients[1] * x_grid
            + coefficients[2] * y_grid
            + coefficients[3] * xy_grid
            + coefficients[4] * x2_grid
            + coefficients[5] * y2_grid
        ).astype(np.float32)
    return np.clip(prediction, 0.0, 255.0)


def _otsu_threshold(distribution: np.ndarray) -> float:
    value = np.clip(distribution, 0.0, 255.0).astype(np.uint8)
    threshold, _ = cv2.threshold(value, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(threshold)


def _distance_foreground_mask(
    distance: np.ndarray, threshold_scale: float, close_kernel: int, open_kernel: int
) -> np.ndarray:
    blurred = cv2.GaussianBlur(np.clip(distance, 0, 255).astype(np.uint8), (5, 5), 0)
    threshold = max(5.0, _otsu_threshold(blurred) * threshold_scale)
    mask = blurred.astype(np.float32) > threshold
    return _clean_mask(mask, close_kernel, open_kernel)


def _build_masks(
    work: np.ndarray,
    lab: np.ndarray,
    gray: np.ndarray,
    bg_distance: np.ndarray,
    settings: Settings,
    background_reference_work: Optional[np.ndarray],
) -> dict[str, np.ndarray]:
    height, width = gray.shape
    min_dim = min(height, width)
    close_kernel = _odd(min_dim * 0.012, 5)
    open_kernel = _odd(min_dim * 0.004, 3)
    threshold_scale = 1.25 - 0.5 * float(settings.detection_sensitivity)
    sensitivity = float(settings.detection_sensitivity)

    masks: dict[str, np.ndarray] = {}

    # 1. Optional empty-board reference subtraction in Lab space.
    if background_reference_work is not None:
        reference = cv2.resize(
            background_reference_work, (width, height), interpolation=cv2.INTER_AREA
        )
        reference_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)
        reference_distance = np.linalg.norm(lab - reference_lab, axis=2)
        masks[_METHOD_BACKGROUND_REFERENCE] = _distance_foreground_mask(
            reference_distance, threshold_scale, close_kernel, open_kernel
        )

    # 2. Colour segmentation against the smooth border-estimated background.
    masks[_METHOD_BORDER_COLOUR] = _distance_foreground_mask(
        bg_distance, threshold_scale, close_kernel, open_kernel
    )

    # 3. Canny edges, closed and slightly dilated so the boundary forms a loop.
    blurred_gray = cv2.GaussianBlur(gray, (5, 5), 0)
    median = float(np.median(blurred_gray))
    lower = max(5.0, median * 0.48 * threshold_scale)
    upper = min(255.0, max(lower + 10.0, median * 1.45 * threshold_scale))
    edges = cv2.Canny(blurred_gray, lower, upper, L2gradient=True)
    edge_kernel = _odd(min_dim * 0.012, 7)
    edge_mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, _ellipse(edge_kernel))
    edge_mask = cv2.dilate(edge_mask, _ellipse(3))
    masks[_METHOD_CANNY] = _clean_mask(edge_mask > 0, 3, 3)

    # 4. Adaptive thresholding, both polarities.
    block_size = _odd(min_dim * 0.06, 31)
    if block_size >= min_dim:
        block_size = _odd(min_dim * 0.04, 11)
    if block_size >= 3 and block_size < min_dim:
        constant = max(2, int(round(8.0 - 5.0 * sensitivity)))
        adaptive_inverse = cv2.adaptiveThreshold(
            blurred_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            constant,
        )
        adaptive_direct = cv2.adaptiveThreshold(
            blurred_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            constant,
        )
        adaptive_kernel = _odd(min_dim * 0.012, 7)
        masks[_METHOD_ADAPTIVE_INVERSE] = _clean_mask(
            adaptive_inverse > 0, adaptive_kernel, 3
        )
        masks[_METHOD_ADAPTIVE_DIRECT] = _clean_mask(
            adaptive_direct > 0, adaptive_kernel, 3
        )

    # 5. Global Otsu thresholding, both polarities.
    otsu_threshold, light = cv2.threshold(
        blurred_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if 1.0 < otsu_threshold < 254.0:
        masks[_METHOD_OTSU_LIGHT] = _clean_mask(light > 0, close_kernel, open_kernel)
        masks[_METHOD_OTSU_DARK] = _clean_mask(
            light == 0, close_kernel, open_kernel
        )

    return masks


def _interior_angles(ordered: np.ndarray) -> list[float]:
    angles: list[float] = []
    for index in range(4):
        previous = ordered[(index - 1) % 4]
        current = ordered[index]
        following = ordered[(index + 1) % 4]
        vector_a = previous - current
        vector_b = following - current
        denominator = float(np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
        if denominator <= 1e-6:
            return [0.0, 0.0, 0.0, 0.0]
        cosine = float(np.dot(vector_a, vector_b) / denominator)
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
    return angles


def _polygon_iou(first: np.ndarray, second: np.ndarray) -> float:
    try:
        intersection_area, _ = cv2.intersectConvexConvex(
            first.astype(np.float32), second.astype(np.float32)
        )
    except cv2.error:
        return 0.0
    area_a = abs(float(cv2.contourArea(first.astype(np.float32))))
    area_b = abs(float(cv2.contourArea(second.astype(np.float32))))
    union = area_a + area_b - float(intersection_area)
    return float(intersection_area / union) if union > 1e-6 else 0.0


def _evaluate_quad(
    raw_quad: np.ndarray,
    method: str,
    context: _WorkContext,
    settings: Settings,
) -> tuple[Optional[Candidate], Optional[str]]:
    """Validate one proposed quad. Returns (candidate, rejection_reason)."""

    height, width = context.height, context.width
    frame_area = float(height * width)
    try:
        ordered = order_corners(raw_quad)
    except GeometryError:
        return None, "bad_geometry"

    top, right, bottom, left = corner_side_lengths(ordered)
    shortest_side = min(top, right, bottom, left)
    if shortest_side < max(4.0, context.min_dim * 0.025):
        return None, "bad_geometry"

    area = abs(float(cv2.contourArea(ordered)))
    area_fraction = area / frame_area
    if area_fraction < float(settings.minimum_photo_area):
        return None, "too_small"
    if area_fraction > float(settings.maximum_photo_area):
        return None, "too_large"

    angles = _interior_angles(ordered)
    if min(angles) < _MIN_INTERIOR_ANGLE or max(angles) > _MAX_INTERIOR_ANGLE:
        return None, "bad_geometry"
    angle_deviation = max(abs(angle - 90.0) for angle in angles)
    angle_score = float(np.clip(1.0 - angle_deviation / 40.0, 0.0, 1.0))

    top_bottom_ratio = max(top, bottom) / max(min(top, bottom), 1e-6)
    left_right_ratio = max(left, right) / max(min(left, right), 1e-6)
    if (
        top_bottom_ratio > _MAX_OPPOSITE_SIDE_RATIO
        or left_right_ratio > _MAX_OPPOSITE_SIDE_RATIO
    ):
        return None, "bad_geometry"
    balance_score = float(
        np.clip(
            1.0
            - 0.5
            * (
                (top_bottom_ratio - 1.0) / (_MAX_OPPOSITE_SIDE_RATIO - 1.0)
                + (left_right_ratio - 1.0) / (_MAX_OPPOSITE_SIDE_RATIO - 1.0)
            ),
            0.0,
            1.0,
        )
    )
    shape_score = 0.65 * angle_score + 0.35 * balance_score

    # Appearance: the inside must look clearly different from the surrounding
    # ring, and the ring itself must be reasonably board-like. This rejects
    # contours that merely trace details inside the photograph.
    int_corners = np.round(ordered).astype(np.int32)
    polygon_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(polygon_mask, int_corners, 255)
    actual_area = float(np.count_nonzero(polygon_mask))
    if actual_area < frame_area * float(settings.minimum_photo_area) * 0.8:
        return None, "too_small"

    inner_radius = _odd(context.min_dim * 0.035, 7)
    inner_kernel = _ellipse(inner_radius)
    inner_mask = cv2.erode(polygon_mask, inner_kernel)
    ring_inner_radius = max(2, int(round(context.min_dim * 0.012)))
    ring_outer_radius = max(ring_inner_radius + 3, int(round(context.min_dim * 0.035)))
    dilated_inner = cv2.dilate(polygon_mask, _ellipse(2 * ring_inner_radius + 1))
    dilated_outer = cv2.dilate(polygon_mask, _ellipse(2 * ring_outer_radius + 1))
    ring_mask = (dilated_outer > 0) & (dilated_inner == 0)
    inner_pixels = inner_mask > 0
    if int(np.count_nonzero(inner_pixels)) < 64 or int(np.count_nonzero(ring_mask)) < 64:
        return None, "bad_geometry"

    inside_median = float(np.median(context.bg_distance[inner_pixels]))
    ring_median = float(np.median(context.bg_distance[ring_mask]))
    contrast = inside_median - ring_median
    if inside_median < 10.0 or contrast < context.min_contrast:
        return None, "low_contrast"
    appearance_score = float(np.clip(contrast / 35.0, 0.0, 1.0))

    # Framing: corners too close to the frame edge indicate a cut-off photo
    # (or a mask that leaked into the image border).
    margin_x = max(2.0, width * float(settings.frame_margin_fraction))
    margin_y = max(2.0, height * float(settings.frame_margin_fraction))
    if (
        float(ordered[:, 0].min()) < margin_x
        or float(ordered[:, 0].max()) > (width - 1) - margin_x
        or float(ordered[:, 1].min()) < margin_y
        or float(ordered[:, 1].max()) > (height - 1) - margin_y
    ):
        return None, "incomplete_visibility"

    measured_width = (top + bottom) / 2.0
    measured_height = (left + right) / 2.0
    aspect_ratio = max(measured_width, measured_height) / max(
        min(measured_width, measured_height), 1e-6
    )
    aspect_errors = [
        abs(aspect_ratio - float(expected)) / float(expected)
        for expected in settings.expected_aspect_ratios
    ]
    aspect_error = min(aspect_errors)
    if aspect_error > float(settings.aspect_ratio_tolerance):
        return None, "implausible_aspect_ratio"
    aspect_score = float(
        np.clip(
            1.0 - 0.65 * (aspect_error / float(settings.aspect_ratio_tolerance)),
            0.2,
            1.0,
        )
    )

    # Edge support along the proposed perimeter.
    thickness = max(2, int(round(context.min_dim * 0.005)))
    line_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.polylines(line_mask, [int_corners], True, 255, thickness=thickness)
    edge_score = float(np.mean(context.gradient[line_mask > 0])) if np.any(line_mask) else 0.0
    edge_score = float(np.clip(edge_score, 0.0, 1.0))

    area_score = float(np.clip(np.sqrt(area_fraction / 0.30), 0.3, 1.0))
    raw_score = float(
        0.40 * appearance_score
        + 0.22 * shape_score
        + 0.20 * aspect_score
        + 0.08 * area_score
        + 0.10 * edge_score
    )
    metrics = {
        "appearance": appearance_score,
        "shape": shape_score,
        "aspect": aspect_score,
        "area": area_score,
        "edge": edge_score,
        "inside_median": inside_median,
        "ring_median": ring_median,
        "contrast": contrast,
        "angle_deviation_max": angle_deviation,
        "top_bottom_ratio": top_bottom_ratio,
        "left_right_ratio": left_right_ratio,
        "solidity": 1.0,
    }
    candidate = Candidate(
        corners=ordered.astype(np.float32),
        method=method,
        raw_score=raw_score,
        confidence=raw_score,
        area_fraction=area_fraction,
        aspect_ratio=aspect_ratio,
        aspect_error=aspect_error,
        metrics=metrics,
    )
    return candidate, None


def _extract_candidates(
    masks: dict[str, np.ndarray],
    context: _WorkContext,
    settings: Settings,
) -> tuple[list[Candidate], Counter[str]]:
    frame_area = float(context.height * context.width)
    min_contour_area = frame_area * float(settings.minimum_photo_area) * 0.5
    max_contour_area = frame_area * 0.985
    candidates: list[Candidate] = []
    rejections: Counter[str] = Counter()

    for method, mask in masks.items():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            contour_area = abs(float(cv2.contourArea(contour)))
            if contour_area < min_contour_area or contour_area > max_contour_area:
                continue
            if len(contour) < 4:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            if perimeter <= 0.0:
                continue
            quad: Optional[np.ndarray] = None
            for epsilon in (0.008, 0.012, 0.016, 0.02, 0.025, 0.03, 0.04, 0.055, 0.075):
                approximation = cv2.approxPolyDP(contour, epsilon * perimeter, True)
                if len(approximation) == 4:
                    quad = approximation.reshape(4, 2).astype(np.float32)
                    break
            if quad is None:
                rejections["not_quadrilateral"] += 1
                continue
            candidate, reason = _evaluate_quad(quad, method, context, settings)
            if candidate is not None:
                candidates.append(candidate)
            elif reason is not None:
                rejections[reason] += 1
    return candidates, rejections


def _cluster_candidates(
    candidates: list[Candidate], settings: Settings, reference_bonus_available: bool
) -> list[tuple[Candidate, set[str], float]]:
    """Greedily group overlapping quads and score cross-method agreement."""

    clusters: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: item.raw_score, reverse=True):
        matched: Optional[dict[str, Any]] = None
        for cluster in clusters:
            if _polygon_iou(candidate.corners, cluster["best"].corners) >= 0.82:
                matched = cluster
                break
        if matched is None:
            clusters.append({"best": candidate, "methods": {candidate.method}})
        else:
            matched["methods"].add(candidate.method)
            # Keep the best proposal; appearance scores from two methods can
            # differ slightly, and the higher one is the better-localised edge.
            if candidate.raw_score > matched["best"].raw_score:
                matched["best"] = candidate

    scored: list[tuple[Candidate, set[str], float]] = []
    for cluster in clusters:
        best: Candidate = cluster["best"]
        methods: set[str] = cluster["methods"]
        agreement = min(1.0, (len(methods) - 1) / 2.0)
        bonus = 0.05 * agreement
        if reference_bonus_available and _METHOD_BACKGROUND_REFERENCE in methods:
            bonus += 0.02
        confidence = float(min(0.99, best.raw_score + bonus))
        proposal = Candidate(
            corners=best.corners,
            method=best.method,
            raw_score=best.raw_score,
            confidence=confidence,
            area_fraction=best.area_fraction,
            aspect_ratio=best.aspect_ratio,
            aspect_error=best.aspect_error,
            metrics=best.metrics,
        )
        scored.append((proposal, methods, confidence))
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored


def detect_photograph(
    image_bgr: np.ndarray,
    settings: Settings,
    background_bgr: Optional[np.ndarray] = None,
) -> DetectionResult:
    """Detect the most plausible photograph in a single overhead image."""

    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        raise ValueError("Cannot detect a photograph in an empty image")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Detection expects a three-channel BGR image")

    original_height, original_width = image_bgr.shape[:2]
    work, scale_x, scale_y = _resize_for_detection(
        image_bgr, int(settings.detection_max_dimension)
    )
    height, width = work.shape[:2]
    min_dim = min(height, width)
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    background_model = _estimate_border_background(lab)
    bg_distance = np.linalg.norm(lab - background_model, axis=2).astype(np.float32)

    reference_compatible = False
    background_reference_work: Optional[np.ndarray] = None
    reference_supplied = background_bgr is not None and getattr(background_bgr, "size", 0) > 0
    if reference_supplied and background_bgr is not None and background_bgr.ndim == 2:
        reference_supplied = False
    if reference_supplied and background_bgr is not None:
        ref_h, ref_w = background_bgr.shape[:2]
        ref_aspect = ref_w / max(float(ref_h), 1.0)
        img_aspect = original_width / max(float(original_height), 1.0)
        reference_compatible = abs(ref_aspect / img_aspect - 1.0) <= 0.02
        background_reference_work = cv2.resize(
            background_bgr, (width, height), interpolation=cv2.INTER_AREA
        )

    # Gradient map used only as an edge-alignment score.
    gray_float = gray.astype(np.float32)
    grad_x = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    percentile = float(np.percentile(magnitude, 95.0))
    gradient = np.clip(magnitude / (percentile if percentile > 1e-3 else 1.0), 0.0, 1.0)

    context = _WorkContext(
        image=work,
        lab=lab,
        gray=gray,
        bg_distance=bg_distance,
        gradient=gradient,
        height=height,
        width=width,
        min_dim=min_dim,
        threshold_scale=1.25 - 0.5 * float(settings.detection_sensitivity),
        min_contrast=10.0 * (1.3 - 0.6 * float(settings.detection_sensitivity)),
        background_reference_used=background_reference_work is not None,
        background_reference_compatible=reference_compatible,
    )

    masks = _build_masks(
        work, lab, gray, bg_distance, settings, background_reference_work
    )
    candidates, rejections = _extract_candidates(masks, context, settings)
    clusters = _cluster_candidates(
        candidates,
        settings,
        reference_bonus_available=bool(
            background_reference_work is not None and reference_compatible
        ),
    )

    diagnostics: dict[str, Any] = {
        "work_shape": [height, width],
        "scale": [round(scale_x, 6), round(scale_y, 6)],
        "methods_run": sorted(masks.keys()),
        "candidate_count": len(candidates),
        "cluster_count": len(clusters),
        "rejections": dict(sorted(rejections.items())),
        "background_reference_used": bool(background_reference_work is not None),
        "background_reference_compatible": bool(reference_compatible),
    }

    if not clusters:
        flags = ["detection_failed"]
        for reason in ("incomplete_visibility", "implausible_aspect_ratio", "low_contrast"):
            if rejections.get(reason, 0) > 0:
                flags.append(reason)
        return DetectionResult(
            success=False,
            flags=flags,
            diagnostics=diagnostics,
        )

    best, best_methods, confidence = clusters[0]

    def _to_original(candidate: Candidate) -> Candidate:
        return Candidate(
            corners=candidate.corners
            * np.array([scale_x, scale_y], dtype=np.float32),
            method=candidate.method,
            raw_score=candidate.raw_score,
            confidence=candidate.confidence,
            area_fraction=candidate.area_fraction,
            aspect_ratio=candidate.aspect_ratio,
            aspect_error=candidate.aspect_error,
            metrics=candidate.metrics,
        )

    flags: list[str] = []
    if confidence < float(settings.minimum_confidence):
        flags.append("low_confidence")

    competing = []
    for proposal, methods, proposal_confidence in clusters[1:]:
        disjoint = _polygon_iou(best.corners, proposal.corners) < 0.15
        strong_raw = proposal.raw_score >= max(0.60, best.raw_score * 0.82)
        supported = len(methods) >= 2 or proposal.raw_score >= 0.78
        if disjoint and strong_raw and supported:
            competing.append(
                {
                    "score": round(proposal_confidence, 4),
                    "raw_score": round(proposal.raw_score, 4),
                    "method": proposal.method,
                    "methods": sorted(methods),
                }
            )
    if competing:
        flags.append("multiple_boundaries")
    diagnostics["competing_clusters"] = competing

    alternatives = [
        _to_original(proposal) for proposal, _methods, _confidence in clusters[1:4]
    ]
    best_original = _to_original(best)
    # cluster confidence was computed after scoring; carry it to the output object
    best_original.confidence = confidence

    diagnostics["best_metrics"] = {
        key: round(float(value), 4) for key, value in best.metrics.items()
    }
    diagnostics["supporting_methods"] = sorted(best_methods)

    return DetectionResult(
        success=True,
        corners=best_original.corners,
        confidence=round(float(confidence), 4),
        method=best_original.method,
        flags=flags,
        aspect_ratio=best_original.aspect_ratio,
        aspect_error=best_original.aspect_error,
        area_fraction=best_original.area_fraction,
        alternatives=alternatives,
        diagnostics=diagnostics,
    )


def _fit_for_overlay(image_bgr: np.ndarray, max_dimension: int) -> tuple[np.ndarray, float]:
    height, width = image_bgr.shape[:2]
    longest = max(height, width)
    if longest <= max_dimension:
        return image_bgr.copy(), 1.0
    scale = max_dimension / float(longest)
    resized = cv2.resize(
        image_bgr,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def draw_detection_overlay(
    image_bgr: np.ndarray,
    detection: DetectionResult | dict[str, Any],
    max_dimension: int = 1600,
) -> np.ndarray:
    """Draw the best boundary and alternatives onto a copy of the image."""

    if isinstance(detection, DetectionResult):
        state = detection.to_state()
    else:
        state = detection
    overlay, scale = _fit_for_overlay(image_bgr, max_dimension)
    height, width = overlay.shape[:2]
    thickness = max(2, int(round(min(height, width) * 0.003)))

    def _scaled(corners: Any) -> Optional[np.ndarray]:
        if corners is None:
            return None
        array = np.asarray(corners, dtype=np.float32) * scale
        return np.round(array).astype(np.int32)

    for alternative in state.get("alternatives", []) or []:
        points = _scaled(alternative.get("corners"))
        if points is None:
            continue
        cv2.polylines(
            overlay,
            [points],
            True,
            (0, 165, 255),
            thickness=max(2, thickness - 1),
            lineType=cv2.LINE_AA,
        )

    best = _scaled(state.get("corners"))
    if best is not None:
        cv2.polylines(
            overlay, [best], True, (40, 220, 40), thickness=thickness, lineType=cv2.LINE_AA
        )
        labels = ("TL", "TR", "BR", "BL")
        colors = ((0, 0, 255), (0, 180, 0), (255, 80, 0), (0, 140, 255))
        radius = max(5, thickness * 2)
        for index, (x, y) in enumerate(best):
            cv2.circle(overlay, (int(x), int(y)), radius, colors[index % 4], -1, cv2.LINE_AA)
            cv2.circle(overlay, (int(x), int(y)), radius, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                overlay,
                labels[index],
                (int(x) + radius + 3, int(y) - radius),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.45, min(height, width) / 1800.0),
                (255, 255, 255),
                max(1, thickness - 1),
                cv2.LINE_AA,
            )
        caption = (
            f"{state.get('method') or 'boundary'} | "
            f"confidence {float(state.get('confidence') or 0.0):.2f}"
        )
        if state.get("flags"):
            caption += " | " + ", ".join(str(flag) for flag in state["flags"])
    else:
        caption = "No valid photograph boundary detected"
    cv2.rectangle(overlay, (0, 0), (width, max(34, int(height * 0.045))), (20, 20, 20), -1)
    cv2.putText(
        overlay,
        caption,
        (10, max(24, int(height * 0.031))),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.5, min(height, width) / 1500.0),
        (255, 255, 255),
        max(1, thickness - 1),
        cv2.LINE_AA,
    )
    return overlay

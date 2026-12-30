"""Corner ordering and aspect-preserving perspective correction."""

from __future__ import annotations

import cv2
import numpy as np


class GeometryError(ValueError):
    """Raised when four points cannot form a valid photograph quadrilateral."""


def as_corner_array(points: object) -> np.ndarray:
    """Convert any four point pairs into a float32 (4, 2) array."""

    arr = np.asarray(points, dtype=np.float64)
    if arr.shape != (4, 2):
        raise GeometryError(f"Expected four (x, y) corners, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise GeometryError("Corner coordinates must be finite")
    return arr.astype(np.float32)


def _clockwise_convex(points: np.ndarray) -> bool:
    """Return True for a strictly convex clockwise quadrilateral (y points down)."""

    crosses: list[float] = []
    for i in range(4):
        a = points[i]
        b = points[(i + 1) % 4]
        c = points[(i + 2) % 4]
        ab = b - a
        bc = c - b
        crosses.append(float(ab[0] * bc[1] - ab[1] * bc[0]))
    return all(value < 0.0 for value in crosses) or all(value > 0.0 for value in crosses)


def is_convex_quad(points: object) -> bool:
    """Check that four points are finite, non-degenerate, and convex."""

    try:
        arr = as_corner_array(points)
    except GeometryError:
        return False
    area = abs(float(cv2.contourArea(arr)))
    return area > 1.0 and _clockwise_convex(arr.astype(np.float64))


def order_corners(points: object) -> np.ndarray:
    """Order four corners clockwise as top-left, top-right, bottom-right, bottom-left.

    The corners are first sorted by their polar angle around the centroid, which
    is stable for perspective-distorted quadrilaterals. The sequence is then
    rotated so it starts at the corner closest to the image's top-left, using
    the minimum ``x + y``. In image coordinates (y pointing down) the resulting
    sequence is clockwise, which matches the destination order used by the
    perspective transform.
    """

    arr = as_corner_array(points).astype(np.float64)
    # Sorting by raw atan2 angle gives the correct cyclic order; any branch-cut
    # wrap is removed by rolling the sequence to the top-left corner.
    center = arr.mean(axis=0)
    raw_angles = np.arctan2(arr[:, 1] - center[1], arr[:, 0] - center[0])
    order = np.argsort(raw_angles, kind="stable")
    sorted_points = arr[order]
    # Start at the corner with the smallest x + y; ties prefer leftmost, then
    # topmost, so an upright rectangle starts at its top-left corner.
    sums = sorted_points[:, 0] + sorted_points[:, 1]
    start = int(np.lexsort((sorted_points[:, 1], sorted_points[:, 0], sums))[0])
    ordered = np.roll(sorted_points, -start, axis=0)
    ordered = ordered.astype(np.float32)

    if not _clockwise_convex(ordered.astype(np.float64)):
        raise GeometryError("Corners do not form a non-degenerate convex quadrilateral")
    area = abs(float(cv2.contourArea(ordered)))
    if area <= 1.0:
        raise GeometryError("Corners enclose no area")
    return ordered


def corner_side_lengths(ordered: np.ndarray) -> tuple[float, float, float, float]:
    """Return top, right, bottom, left side lengths for ordered corners."""

    tl, tr, br, bl = ordered
    return (
        float(np.linalg.norm(tr - tl)),
        float(np.linalg.norm(br - tr)),
        float(np.linalg.norm(bl - br)),
        float(np.linalg.norm(tl - bl)),
    )


def crop_dimensions(ordered: np.ndarray) -> tuple[int, int]:
    """Estimate the un-warped photograph size from average opposite sides."""

    top, right, bottom, left = corner_side_lengths(ordered)
    width = int(round((top + bottom) / 2.0))
    height = int(round((left + right) / 2.0))
    if width < 1 or height < 1:
        raise GeometryError("Estimated crop dimensions are empty")
    return width, height


def warp_photograph(image_bgr: np.ndarray, corners: object) -> tuple[np.ndarray, np.ndarray]:
    """Perspective-correct the region and preserve its measured aspect ratio.

    Returns ``(cropped_bgr, ordered_corners)``. The output dimensions come from
    the average lengths of opposite sides of the quad; the crop is never forced
    into a preset size.
    """

    if image_bgr is None or image_bgr.size == 0:
        raise GeometryError("Cannot warp an empty image")
    ordered = order_corners(corners)
    width, height = crop_dimensions(ordered)
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered.astype(np.float32), destination)
    if not np.all(np.isfinite(matrix)):
        raise GeometryError("Perspective transform is not finite")
    cropped = cv2.warpPerspective(
        image_bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cropped, ordered


def rotate_crop(cropped: np.ndarray, degrees_clockwise: int) -> np.ndarray:
    """Rotate a crop by a multiple of 90 degrees clockwise."""

    quarter_turns = (int(degrees_clockwise) // 90) % 4
    if quarter_turns == 0:
        return cropped
    return np.ascontiguousarray(np.rot90(cropped, k=-quarter_turns))


def apply_rotation(cropped: np.ndarray, degrees_clockwise: int) -> np.ndarray:
    """Alias with a descriptive public name."""

    return rotate_crop(cropped, degrees_clockwise)

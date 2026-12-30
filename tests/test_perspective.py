from __future__ import annotations

import cv2
import numpy as np
import pytest

from scanner.perspective import (
    GeometryError,
    apply_rotation,
    corner_side_lengths,
    crop_dimensions,
    is_convex_quad,
    order_corners,
    warp_photograph,
)


def _clockwise_convex(points: np.ndarray) -> bool:
    crosses = []
    for index in range(4):
        a = points[index]
        b = points[(index + 1) % 4]
        c = points[(index + 2) % 4]
        ab = b - a
        bc = c - b
        crosses.append(float(ab[0] * bc[1] - ab[1] * bc[0]))
    return all(value > 0 for value in crosses)


def test_order_corners_returns_tl_tr_br_bl() -> None:
    unordered = np.array(
        [[350, 240], [50, 40], [60, 250], [360, 50]], dtype=np.float32
    )
    ordered = order_corners(unordered)
    expected = np.array(
        [[50, 40], [360, 50], [350, 240], [60, 250]], dtype=np.float32
    )
    np.testing.assert_allclose(ordered, expected)
    assert _clockwise_convex(ordered)


@pytest.mark.parametrize("angle_degrees", [-18.0, -7.5, 0.0, 6.0, 14.0, 24.0])
def test_order_corners_handles_small_rotations(angle_degrees: float) -> None:
    canonical = np.array(
        [[0, 0], [300, 0], [300, 200], [0, 200]], dtype=np.float64
    )
    center = canonical.mean(axis=0)
    theta = np.radians(angle_degrees)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    rotated = (canonical - center) @ rotation.T + center
    shuffled = rotated[[2, 0, 3, 1]]
    ordered = order_corners(shuffled)
    np.testing.assert_allclose(ordered, rotated, atol=1e-3)
    assert _clockwise_convex(ordered.astype(np.float64))


def test_order_corners_handles_ninety_degree_rotation_cyclically() -> None:
    canonical = np.array(
        [[0, 0], [300, 0], [300, 200], [0, 200]], dtype=np.float64
    )
    center = canonical.mean(axis=0)
    rotated = np.column_stack([-(canonical[:, 1] - center[1]), canonical[:, 0] - center[0]]) + center
    ordered = order_corners(rotated[[1, 3, 0, 2]])
    # Same set of points, clockwise adjacency preserved, starting corner chosen by x+y.
    remaining = list(map(tuple, np.round(ordered, 3)))
    for point in np.round(rotated, 3):
        assert tuple(point) in remaining
    assert _clockwise_convex(ordered.astype(np.float64))
    sums = ordered[:, 0] + ordered[:, 1]
    assert int(np.argmin(sums)) == 0


def test_order_corners_rejects_degenerate_and_concave_shapes() -> None:
    collinear = [[0, 0], [10, 0], [20, 0], [10, 10]]
    with pytest.raises(GeometryError):
        order_corners(collinear)
    with pytest.raises(GeometryError):
        order_corners([[0, 0], [10, 0], [10, 10]])
    concave = [[0, 0], [100, 0], [30, 30], [0, 100]]
    assert not is_convex_quad(concave)
    bow_tie = [[0, 0], [100, 100], [100, 0], [0, 100]]
    assert not is_convex_quad(bow_tie)


def test_crop_dimensions_use_average_opposite_sides() -> None:
    ordered = order_corners([[40, 30], [340, 30], [350, 230], [30, 230]])
    top, right, bottom, left = corner_side_lengths(ordered)
    width, height = crop_dimensions(ordered)
    assert width == round((top + bottom) / 2.0)
    assert height == round((left + right) / 2.0)
    assert (width, height) == (310, 200)


def test_warp_photograph_recovers_source_from_perspective_canvas() -> None:
    height, width = 200, 320
    texture = np.zeros((height, width, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    texture[:, :, 0] = np.clip(30 + xx / width * 180, 0, 255).astype(np.uint8)
    texture[:, :, 1] = np.clip(40 + yy / height * 170, 0, 255).astype(np.uint8)
    texture[:, :, 2] = 90
    cv2.circle(texture, (160, 100), 55, (220, 90, 40), -1, lineType=cv2.LINE_AA)

    quad = np.array(
        [[122, 88], [438, 68], [462, 322], [98, 342]], dtype=np.float32
    )
    source_corners = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    canvas = np.full((440, 560, 3), 32, dtype=np.uint8)
    placement = cv2.getPerspectiveTransform(source_corners, quad)
    placed = cv2.warpPerspective(texture, placement, (560, 440))
    mask = cv2.warpPerspective(
        np.full((height, width), 255, dtype=np.uint8), placement, (560, 440)
    )
    canvas[mask > 0] = placed[mask > 0]

    shuffled_quad = quad[[2, 3, 1, 0]]
    cropped, ordered = warp_photograph(canvas, shuffled_quad)
    expected_ordered = order_corners(quad)
    np.testing.assert_allclose(ordered, expected_ordered, atol=1e-3)

    expected_w, expected_h = crop_dimensions(expected_ordered)
    assert cropped.shape[:2] == (expected_h, expected_w)
    measured_aspect = expected_w / expected_h
    top, right, bottom, left = corner_side_lengths(expected_ordered)
    assert measured_aspect == pytest.approx(
        ((top + bottom) / 2.0) / ((left + right) / 2.0), rel=0.005
    )

    destination = np.array(
        [[0, 0], [expected_w - 1, 0], [expected_w - 1, expected_h - 1], [0, expected_h - 1]],
        dtype=np.float32,
    )
    expected = cv2.warpPerspective(
        texture,
        cv2.getPerspectiveTransform(source_corners, destination),
        (expected_w, expected_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    mean_abs_error = float(np.mean(np.abs(cropped.astype(np.float32) - expected.astype(np.float32))))
    assert mean_abs_error < 12.0


def test_axis_aligned_box_is_preserved_without_stretching() -> None:
    canvas = np.zeros((260, 400, 3), dtype=np.uint8)
    canvas[40:240, 60:360] = (40, 110, 190)
    canvas[120:160, 170:250] = (210, 90, 30)
    cropped, ordered = warp_photograph(
        canvas, [[360, 240], [60, 40], [360, 40], [60, 240]]
    )
    assert cropped.shape[:2] == (200, 300)
    np.testing.assert_allclose(
        ordered, [[60, 40], [360, 40], [360, 240], [60, 240]], atol=1e-3
    )
    # Boundary coordinates are inclusive, so the right/bottom stroke is clipped by one pixel.
    assert tuple(int(value) for value in cropped[100, 150]) == (210, 90, 30)
    assert tuple(int(value) for value in cropped[0, 0]) == (40, 110, 190)


def test_apply_rotation_is_clockwise_and_reversible() -> None:
    crop = np.zeros((100, 200, 3), dtype=np.uint8)
    crop[:10, :20] = (255, 0, 0)
    rotated = apply_rotation(crop, 90)
    assert rotated.shape == (200, 100, 3)
    restored = apply_rotation(rotated, 270)
    np.testing.assert_array_equal(restored, crop)
    assert apply_rotation(crop, 360).shape == crop.shape

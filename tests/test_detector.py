from __future__ import annotations

import cv2
import numpy as np
import pytest

from scanner.config import Settings
from scanner.detector import detect_photograph, draw_detection_overlay
from scanner.perspective import order_corners
from scanner.synthetic import (
    _board_base,
    _capture,
    _paste_photo,
    _quad_for_photo,
    make_board,
    make_photo_texture,
)


def _clean_scene(seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    texture = make_photo_texture(1000, 667, seed=seed + 100, style=seed % 4)
    quad = _quad_for_photo(1000, 667, (800, 600), 840, -2.0, rng, jitter=2.5)
    scene = _paste_photo(_board_base(1600, 1200), texture, quad)
    image = _capture(scene, seed=seed + 200)
    return image, quad


def _polygon_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection, _ = cv2.intersectConvexConvex(
        first.astype(np.float32), second.astype(np.float32)
    )
    area_a = float(cv2.contourArea(first.astype(np.float32)))
    area_b = float(cv2.contourArea(second.astype(np.float32)))
    return float(intersection) / (area_a + area_b - float(intersection))


def test_clean_photo_is_detected_accurately_without_reference() -> None:
    image, true_quad = _clean_scene()
    result = detect_photograph(image, Settings())
    assert result.success, result.flags
    assert result.flags == []
    assert result.confidence >= 0.85
    assert result.corners is not None
    ordered_truth = order_corners(true_quad)
    mean_corner_error = float(
        np.mean(np.linalg.norm(result.corners - ordered_truth, axis=1))
    )
    assert mean_corner_error < 8.0
    assert _polygon_iou(result.corners, ordered_truth) > 0.97
    assert result.aspect_ratio == pytest.approx(1.5, abs=0.06)
    assert 0.2 < float(result.area_fraction) < 0.3


def test_blank_board_fails_instead_of_inventing_a_crop() -> None:
    background = make_board(1600, 1200, seed=7)
    image = make_board(1600, 1200, seed=44)
    result = detect_photograph(image, Settings(), background_bgr=background)
    assert result.success is False
    assert result.corners is None
    assert "detection_failed" in result.flags
    assert result.confidence == 0.0


def test_cut_off_photo_is_rejected_as_incomplete() -> None:
    rng = np.random.default_rng(104)
    texture = make_photo_texture(1000, 667, seed=44, style=3)
    # Centre shifted so the right edge extends ~120 px beyond the frame.
    quad = _quad_for_photo(1000, 667, (1235, 600), 980, -1.0, rng, jitter=3.0)
    scene = _paste_photo(_board_base(1600, 1200), texture, quad)
    image = _capture(scene, seed=304)
    result = detect_photograph(image, Settings())
    assert result.success is False
    assert "detection_failed" in result.flags
    assert "incomplete_visibility" in result.flags


def test_two_plausible_photos_raise_multiple_boundaries_flag() -> None:
    rng = np.random.default_rng(1)
    board = _board_base(1600, 1200)
    first_quad = _quad_for_photo(1000, 667, (430, 600), 600, -2.0, rng, jitter=2.0)
    second_quad = _quad_for_photo(1000, 667, (1170, 600), 600, 2.0, rng, jitter=2.0)
    scene = _paste_photo(board.copy(), make_photo_texture(1000, 667, seed=1, style=0), first_quad)
    scene = _paste_photo(scene, make_photo_texture(1000, 667, seed=2, style=5), second_quad)
    image = _capture(scene, seed=5)
    result = detect_photograph(image, Settings())
    assert result.success is True
    assert "multiple_boundaries" in result.flags
    assert result.diagnostics["cluster_count"] >= 2
    assert result.diagnostics["competing_clusters"]


def test_detection_overlay_returns_copy_with_drawn_boundary() -> None:
    image, _quad = _clean_scene()
    detection = detect_photograph(image, Settings())
    overlay = draw_detection_overlay(image, detection, max_dimension=800)
    assert overlay.shape[0] <= 600 and overlay.shape[1] <= 800
    # The overlay must not mutate the source array.
    original_again, _ = _clean_scene()
    assert np.array_equal(image, original_again)
    assert not np.array_equal(cv2.resize(overlay, (image.shape[1], image.shape[0])), image)

from __future__ import annotations

import cv2
import numpy as np

from scanner.config import Settings
from scanner.models import QualityResult
from scanner.stacking import single_frame_result, stack_pair
from scanner.synthetic import make_photo_texture


def _quality(score: float = 0.9, flags: list[str] | None = None) -> QualityResult:
    return QualityResult(
        passed=not flags,
        flags=list(flags or []),
        sharpness=100.0,
        exposure_score=0.9,
        composite_score=score,
    )


def _noisy_pair() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clean = make_photo_texture(760, 520, seed=12, style=1)
    rng = np.random.default_rng(5)
    first = np.clip(
        clean.astype(np.float32) + rng.normal(0.0, 7.0, clean.shape), 0, 255
    ).astype(np.uint8)
    shifted = cv2.warpAffine(
        clean,
        np.array([[1.0, 0.0, 0.45], [0.0, 1.0, -0.30]], dtype=np.float32),
        (clean.shape[1], clean.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    second = np.clip(
        shifted.astype(np.float32) + rng.normal(0.0, 7.0, clean.shape), 0, 255
    ).astype(np.uint8)
    return clean, first, second


def test_stack_pair_aligns_subpixel_shift_and_reduces_noise() -> None:
    clean, first, second = _noisy_pair()
    result = stack_pair(first, second, _quality(), _quality(), Settings())
    assert result.used is True
    assert result.image.shape == clean.shape
    assert result.info["frames"] == 2
    assert result.info["ecc_correlation"] > 0.95
    assert 0.35 < result.info["second_weight"] <= 0.5
    assert result.info["registration_shift_px"] > 0.1

    margin = 10
    region = (slice(margin, -margin), slice(margin, -margin))
    clean_region = clean[region].astype(np.float32)
    base_error = float(np.mean((first[region].astype(np.float32) - clean_region) ** 2))
    stacked_error = float(np.mean((result.image[region].astype(np.float32) - clean_region) ** 2))
    assert stacked_error < base_error * 0.75


def test_stack_pair_can_be_disabled() -> None:
    clean, first, second = _noisy_pair()
    result = stack_pair(
        first,
        second,
        _quality(),
        _quality(),
        Settings(stack_burst_pairs=False),
    )
    assert result.used is False
    assert result.info["reason"] == "disabled"
    np.testing.assert_array_equal(result.image, first)


def test_flagged_second_frame_is_downweighted() -> None:
    clean, first, second = _noisy_pair()
    result = stack_pair(
        first,
        second,
        _quality(),
        _quality(flags=["glare_suspected"]),
        Settings(stack_second_weight=0.5),
    )
    assert result.used is True
    assert result.info["second_weight"] <= 0.25


def test_stack_pair_upscale_option_produces_exact_double_dimensions() -> None:
    clean, first, second = _noisy_pair()
    settings = Settings(stack_second_weight=0.5, stack_output_scale=2.0)
    result = stack_pair(first, second, _quality(), _quality(), settings)
    assert result.used is True
    assert result.image.shape[:2] == (clean.shape[0] * 2, clean.shape[1] * 2)
    assert result.info["output_scale"] == 2.0
    assert result.info["output_width"] == clean.shape[1] * 2
    single = single_frame_result(clean, settings)
    assert single.used is False
    assert single.image.shape[:2] == (clean.shape[0] * 2, clean.shape[1] * 2)

from __future__ import annotations

from pathlib import Path

import numpy as np

from scanner.config import Settings
from scanner.image_io import load_image
from scanner.models import DetectionResult
from scanner.processor import analyse_image
from scanner.quality import assess_quality


def _analyse(sample_data: Path, name: str):
    # Synthetic prints have no faces/text that Vision can orient; isolate the
    # crop-quality checks from orientation detection here.
    settings = Settings(auto_orient=False)
    background = load_image(sample_data / "background.jpg").bgr
    return settings, analyse_image(sample_data / "input" / name, settings, background)


def test_clean_sample_passes_all_quality_checks(sample_data: Path) -> None:
    _settings, analysis = _analyse(sample_data, "sample_001_0.jpg")
    assert analysis.detection.success is True
    assert analysis.quality.passed is True
    assert analysis.quality.flags == []
    assert analysis.crop is not None
    assert analysis.quality.sharpness > 45.0
    assert analysis.quality.glare_fraction < 0.05


def test_blurred_sample_is_flagged(sample_data: Path) -> None:
    _settings, analysis = _analyse(sample_data, "sample_006_0.jpg")
    assert analysis.detection.success is True
    assert analysis.quality.passed is False
    assert "blurry" in analysis.quality.flags
    assert analysis.quality.sharpness < 45.0


def test_glare_sample_is_flagged_without_losing_detection(sample_data: Path) -> None:
    _settings, analysis = _analyse(sample_data, "sample_007_0.jpg")
    assert analysis.detection.success is True
    assert analysis.quality.passed is False
    assert "glare_suspected" in analysis.quality.flags
    assert analysis.quality.glare_fraction > 0.05


def test_blank_sample_fails_detection_quality(sample_data: Path) -> None:
    _settings, analysis = _analyse(sample_data, "sample_005_0.jpg")
    assert analysis.detection.success is False
    assert analysis.quality.passed is False
    assert "detection_failed" in analysis.quality.flags
    assert analysis.crop is None


def test_detector_flags_propagate_and_small_crops_are_low_resolution() -> None:
    rng = np.random.default_rng(3)
    crop = rng.integers(30, 220, size=(120, 200, 3), dtype=np.uint8)
    settings = Settings(min_crop_side_px=400)
    detection = DetectionResult(
        success=True,
        confidence=0.9,
        flags=["multiple_boundaries"],
    )
    quality = assess_quality(crop, detection, settings)
    assert quality.passed is False
    assert "multiple_boundaries" in quality.flags
    assert "low_resolution" in quality.flags


def test_dark_and_bright_crops_are_flagged_as_bad_exposure() -> None:
    settings = Settings(blur_threshold=0.0, min_crop_side_px=1)
    detection = DetectionResult(success=True, confidence=0.9, flags=[])
    dark = np.full((220, 320, 3), 12, dtype=np.uint8)
    dark_quality = assess_quality(dark, detection, settings)
    assert "bad_exposure" in dark_quality.flags
    bright = np.full((220, 320, 3), 250, dtype=np.uint8)
    bright_quality = assess_quality(bright, detection, settings)
    assert "bad_exposure" in bright_quality.flags

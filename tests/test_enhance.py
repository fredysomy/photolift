from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from scanner.config import Settings
from scanner.enhance import (
    sharpen_existing_queue,
    sharpen_info,
    sharpen_photograph,
)
from scanner.image_io import load_image
from scanner.quality import sharpness_metric
from scanner.state import load_state, save_state
from scanner.synthetic import make_photo_texture


def test_sharpen_photograph_increases_sharpness_with_small_pixel_change() -> None:
    image = make_photo_texture(900, 600, seed=11, style=0)
    settings = Settings(
        output_sharpen_amount=0.25,
        output_sharpen_radius=1.0,
        output_sharpen_threshold=1.5,
    )
    sharpened = sharpen_photograph(image, settings)
    assert sharpened.shape == image.shape
    assert sharpened.dtype == np.uint8
    assert sharpness_metric(sharpened) > sharpness_metric(image) * 1.15
    mean_abs_change = float(
        np.mean(np.abs(image.astype(np.float32) - sharpened.astype(np.float32)))
    )
    assert 0.2 < mean_abs_change < 2.5
    # Luminance-only work should not introduce a large colour shift.
    mean_colour_change = np.abs(
        image.reshape(-1, 3).mean(axis=0) - sharpened.reshape(-1, 3).mean(axis=0)
    )
    assert np.all(mean_colour_change < 1.5)


def test_zero_sharpen_amount_is_a_noop() -> None:
    image = make_photo_texture(320, 240, seed=3, style=2)
    settings = Settings(output_sharpen_amount=0.0)
    result = sharpen_photograph(image, settings)
    np.testing.assert_array_equal(result, image)


def _write_pattern(path: Path, seed: int, width: int = 420, height: int = 300) -> None:
    rng = np.random.default_rng(seed)
    image = rng.integers(20, 235, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(image).save(path, format="JPEG", quality=92)


def _queue_state(root: Path) -> dict:
    output_dir = root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_pattern(output_dir / "auto.jpg", 1)
    _write_pattern(output_dir / "manual.jpg", 2)
    _write_pattern(output_dir / "review.jpg", 3)
    base = {
        "reasons": [],
        "quality": {"passed": True, "flags": []},
        "stack_info": {},
        "orientation": {},
        "sharpen_info": {"applied": False, "amount": 0.0, "radius": 0.0, "threshold": 0.0},
    }
    return {
        "version": 1,
        "paths": {
            "base_dir": str(root),
            "output_dir": "output",
            "review_dir": "review",
            "rejected_dir": "rejected",
            "debug_dir": "debug",
            "report": "output/processing_report.csv",
        },
        "settings": Settings().to_dict(),
        "items": [
            {**base, "id": "auto.jpg", "filename": "auto.jpg", "status": "exported", "output": "output/auto.jpg"},
            {**base, "id": "manual.jpg", "filename": "manual.jpg", "status": "manually_accepted", "output": "output/manual.jpg"},
            {**base, "id": "review.jpg", "filename": "review.jpg", "status": "needs_review", "output": "output/review.jpg"},
        ],
    }


def test_sharpen_existing_queue_marks_applies_and_skips_review(tmp_path: Path) -> None:
    state = _queue_state(tmp_path)
    queue_path = tmp_path / "review" / "queue.json"
    save_state(queue_path, state)
    review_before = (tmp_path / "output" / "review.jpg").read_bytes()

    summary = sharpen_existing_queue(queue_path)
    assert sorted(summary["sharpened"]) == ["auto.jpg", "manual.jpg"]
    assert summary["missing_output"] == []
    loaded = load_state(queue_path)
    assert loaded is not None
    by_id = {item["id"]: item for item in loaded["items"]}
    for item_id in ("auto.jpg", "manual.jpg"):
        info = by_id[item_id]["sharpen_info"]
        assert info["applied"] is True
        assert info["amount"] == 0.35
        assert info["radius"] == 2.0
        assert info["threshold"] == 1.5
        assert load_image(tmp_path / "output" / item_id).bgr.shape == (300, 420, 3)
    assert by_id["review.jpg"]["sharpen_info"]["applied"] is False
    assert (tmp_path / "output" / "review.jpg").read_bytes() == review_before
    assert (tmp_path / "output" / "processing_report.csv").is_file()

    # A second run must not double-sharpen outputs carrying the same marker.
    summary_second = sharpen_existing_queue(queue_path)
    assert summary_second["sharpened"] == []
    assert sorted(summary_second["already_sharpened"]) == ["auto.jpg", "manual.jpg"]

    # Dry-run never writes.
    before_bytes = (tmp_path / "output" / "auto.jpg").read_bytes()
    summary_dry = sharpen_existing_queue(queue_path, dry_run=True, force=True)
    assert sorted(summary_dry["sharpened"]) == ["auto.jpg", "manual.jpg"]
    assert (tmp_path / "output" / "auto.jpg").read_bytes() == before_bytes


def test_sharpen_info_marks_disabled_amount() -> None:
    settings = Settings(output_sharpen_amount=0.0)
    assert sharpen_info(settings, applied=False) == {
        "applied": False,
        "amount": 0.0,
        "radius": 2.0,
        "threshold": 1.5,
    }
    assert sharpen_info(settings, applied=True)["applied"] is True

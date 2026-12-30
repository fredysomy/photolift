from __future__ import annotations

import json
from pathlib import Path

import pytest

from scanner.config import ConfigError, Settings, load_settings, resolve_reference_path


def test_shipped_settings_file_loads(project_root: Path) -> None:
    settings = load_settings(project_root / "config" / "settings.json")
    assert settings.jpeg_quality == 98
    assert settings.stack_burst_pairs is True
    assert settings.stack_output_scale == 1.0
    assert settings.auto_orient is True
    assert settings.output_sharpen_amount == 0.35
    assert settings.output_sharpen_radius == 2.0
    assert settings.output_sharpen_threshold == 1.5
    assert 1.5 in settings.expected_aspect_ratios
    assert settings.background_reference is None


def test_defaults_are_valid() -> None:
    settings = Settings().validated()
    assert settings.minimum_photo_area < settings.maximum_photo_area
    assert settings.to_dict()["jpeg_quality"] == 98


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"minimum_photo_area": 0.9, "maximum_photo_area": 0.2}, "minimum_photo_area"),
        ({"jpeg_quality": 101}, "jpeg_quality"),
        ({"detection_sensitivity": 1.5}, "detection_sensitivity"),
        ({"stack_output_scale": 3.0}, "stack_output_scale"),
        ({"expected_aspect_ratios": []}, "expected_aspect_ratios"),
        ({"auto_orient": "yes"}, "auto_orient"),
        ({"stack_burst_pairs": 1}, "stack_burst_pairs"),
        ({"output_sharpen_amount": 3.0}, "output_sharpen_amount"),
        ({"output_sharpen_radius": 0.1}, "output_sharpen_radius"),
        ({"output_sharpen_threshold": -1.0}, "output_sharpen_threshold"),
    ],
)
def test_invalid_settings_are_rejected(overrides: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings(**overrides).validated()


def test_unknown_setting_is_rejected() -> None:
    with pytest.raises(ConfigError, match="Unknown setting"):
        Settings.from_dict({"jpeg_quality": 98, "typo_option": 5})


def test_missing_or_invalid_reference_is_reported_not_crashed(tmp_path: Path) -> None:
    settings = Settings(background_reference="config/missing.jpg")
    resolved, warning = resolve_reference_path(settings, tmp_path)
    assert resolved is None
    assert warning is not None and "not found" in warning
    assert resolve_reference_path(Settings(), tmp_path) == (None, None)


def test_load_settings_rejects_non_object_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ConfigError, match="JSON object"):
        load_settings(path)

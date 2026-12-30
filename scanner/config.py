"""Configuration loading and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Optional

DEFAULT_ASPECT_RATIOS: tuple[float, ...] = (1.0, 1.25, 1.3333, 1.4, 1.5, 1.6667, 1.7778)


class ConfigError(ValueError):
    """Raised when a settings file contains invalid values."""


@dataclass(frozen=True)
class Settings:
    """All tunable parameters for scanning, validation, and export."""

    background_reference: Optional[str] = None
    detection_sensitivity: float = 0.5
    minimum_photo_area: float = 0.08
    maximum_photo_area: float = 0.90
    expected_aspect_ratios: list[float] = field(
        default_factory=lambda: list(DEFAULT_ASPECT_RATIOS)
    )
    aspect_ratio_tolerance: float = 0.10
    duplicate_similarity_threshold: float = 0.90
    jpeg_quality: int = 98
    blur_threshold: float = 45.0
    minimum_confidence: float = 0.72
    glare_max_fraction: float = 0.05
    detection_max_dimension: int = 1200
    frame_margin_fraction: float = 0.01
    min_crop_side_px: int = 400
    stack_burst_pairs: bool = True
    stack_second_weight: float = 0.5
    stack_output_scale: float = 1.0
    auto_orient: bool = True
    output_sharpen_amount: float = 0.35
    output_sharpen_radius: float = 2.0
    output_sharpen_threshold: float = 1.5

    def validated(self) -> "Settings":
        unit_interval = {
            "detection_sensitivity": self.detection_sensitivity,
            "minimum_photo_area": self.minimum_photo_area,
            "maximum_photo_area": self.maximum_photo_area,
            "duplicate_similarity_threshold": self.duplicate_similarity_threshold,
            "minimum_confidence": self.minimum_confidence,
        }
        for name, value in unit_interval.items():
            if not 0.0 <= float(value) <= 1.0:
                raise ConfigError(f"{name} must be between 0 and 1 (got {value!r})")
        if self.minimum_photo_area >= self.maximum_photo_area:
            raise ConfigError("minimum_photo_area must be smaller than maximum_photo_area")
        if self.minimum_photo_area <= 0.0:
            raise ConfigError("minimum_photo_area must be greater than 0")
        if self.aspect_ratio_tolerance <= 0.0 or self.aspect_ratio_tolerance > 1.0:
            raise ConfigError("aspect_ratio_tolerance must be between 0 and 1")
        if not self.expected_aspect_ratios or any(float(r) < 1.0 for r in self.expected_aspect_ratios):
            raise ConfigError("expected_aspect_ratios must be a non-empty list of numbers >= 1")
        if not 1 <= int(self.jpeg_quality) <= 100:
            raise ConfigError("jpeg_quality must be an integer between 1 and 100")
        if float(self.blur_threshold) < 0.0:
            raise ConfigError("blur_threshold must be non-negative")
        if not 0.0 <= float(self.glare_max_fraction) <= 1.0:
            raise ConfigError("glare_max_fraction must be between 0 and 1")
        if int(self.detection_max_dimension) < 320:
            raise ConfigError("detection_max_dimension must be at least 320")
        if not 0.0 <= float(self.frame_margin_fraction) < 0.25:
            raise ConfigError("frame_margin_fraction must be between 0 and 0.25")
        if int(self.min_crop_side_px) < 1:
            raise ConfigError("min_crop_side_px must be positive")
        if not isinstance(self.stack_burst_pairs, bool):
            raise ConfigError("stack_burst_pairs must be true or false")
        if not 0.0 <= float(self.stack_second_weight) <= 1.0:
            raise ConfigError("stack_second_weight must be between 0 and 1")
        if not 1.0 <= float(self.stack_output_scale) <= 2.0:
            raise ConfigError("stack_output_scale must be between 1.0 and 2.0")
        if not isinstance(self.auto_orient, bool):
            raise ConfigError("auto_orient must be true or false")
        if not 0.0 <= float(self.output_sharpen_amount) <= 2.0:
            raise ConfigError("output_sharpen_amount must be between 0 and 2.0")
        if not 0.2 <= float(self.output_sharpen_radius) <= 10.0:
            raise ConfigError("output_sharpen_radius must be between 0.2 and 10.0")
        if not 0.0 <= float(self.output_sharpen_threshold) <= 30.0:
            raise ConfigError("output_sharpen_threshold must be between 0 and 30")
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_overrides(self, **changes: Any) -> "Settings":
        return replace(self, **changes).validated()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigError(f"Unknown setting(s): {', '.join(unknown)}")
        for boolean_key in ("stack_burst_pairs", "auto_orient"):
            if boolean_key in data and not isinstance(data[boolean_key], bool):
                raise ConfigError(f"{boolean_key} must be true or false")
        try:
            settings = cls(
                background_reference=data.get("background_reference"),
                detection_sensitivity=float(data.get("detection_sensitivity", 0.5)),
                minimum_photo_area=float(data.get("minimum_photo_area", 0.08)),
                maximum_photo_area=float(data.get("maximum_photo_area", 0.90)),
                expected_aspect_ratios=[
                    float(r)
                    for r in data.get("expected_aspect_ratios", list(DEFAULT_ASPECT_RATIOS))
                ],
                aspect_ratio_tolerance=float(data.get("aspect_ratio_tolerance", 0.10)),
                duplicate_similarity_threshold=float(
                    data.get("duplicate_similarity_threshold", 0.90)
                ),
                jpeg_quality=int(data.get("jpeg_quality", 98)),
                blur_threshold=float(data.get("blur_threshold", 45.0)),
                minimum_confidence=float(data.get("minimum_confidence", 0.72)),
                glare_max_fraction=float(data.get("glare_max_fraction", 0.05)),
                detection_max_dimension=int(data.get("detection_max_dimension", 1200)),
                frame_margin_fraction=float(data.get("frame_margin_fraction", 0.01)),
                min_crop_side_px=int(data.get("min_crop_side_px", 400)),
                stack_burst_pairs=bool(data.get("stack_burst_pairs", True)),
                stack_second_weight=float(data.get("stack_second_weight", 0.5)),
                stack_output_scale=float(data.get("stack_output_scale", 1.0)),
                auto_orient=bool(data.get("auto_orient", True)),
                output_sharpen_amount=float(data.get("output_sharpen_amount", 0.35)),
                output_sharpen_radius=float(data.get("output_sharpen_radius", 2.0)),
                output_sharpen_threshold=float(data.get("output_sharpen_threshold", 1.5)),
            )
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ConfigError):
                raise
            raise ConfigError(f"Invalid settings value: {exc}") from exc
        return settings.validated()


def load_settings(path: Path | str) -> Settings:
    """Load and validate settings from a JSON file."""

    settings_path = Path(path)
    if not settings_path.exists():
        raise ConfigError(f"Settings file not found: {settings_path}")
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Could not read settings file {settings_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("Settings file must contain a JSON object")
    return Settings.from_dict(data)


def resolve_reference_path(
    settings: Settings, base_dir: Path | str
) -> tuple[Optional[Path], Optional[str]]:
    """Resolve the optional background reference path and report a warning."""

    value = settings.background_reference
    if not value:
        return None, None
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = Path(base_dir) / candidate
    if not candidate.is_file():
        return None, f"Background reference not found: {candidate}; continuing without it"
    return candidate, None

"""Data structures shared by the processing pipeline and review app."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

# Statuses used in review/queue.json and the processing report.
EXPORTED = "exported"
NEEDS_REVIEW = "needs_review"
DUPLICATE_REJECTED = "duplicate_rejected"
MANUALLY_ACCEPTED = "manually_accepted"
MANUALLY_REJECTED = "manually_rejected"
ERROR = "error"

MANUAL_STATUSES = {MANUALLY_ACCEPTED, MANUALLY_REJECTED}

STATUS_LABELS = {
    EXPORTED: "Auto exported",
    NEEDS_REVIEW: "Needs review",
    DUPLICATE_REJECTED: "Duplicate rejected",
    MANUALLY_ACCEPTED: "Manually accepted",
    MANUALLY_REJECTED: "Manually rejected",
    ERROR: "Error",
}


def corners_to_list(corners: Optional[np.ndarray]) -> Optional[list[list[float]]]:
    if corners is None:
        return None
    return [[round(float(x), 2), round(float(y), 2)] for x, y in np.asarray(corners)]


@dataclass
class Candidate:
    """A quadrilateral proposed by one detection method."""

    corners: np.ndarray
    method: str
    raw_score: float
    confidence: float
    area_fraction: float
    aspect_ratio: float
    aspect_error: float
    metrics: dict[str, float] = field(default_factory=dict)

    def to_state(self) -> dict[str, Any]:
        return {
            "corners": corners_to_list(self.corners),
            "method": self.method,
            "score": round(float(self.confidence), 4),
            "raw_score": round(float(self.raw_score), 4),
            "area_fraction": round(float(self.area_fraction), 4),
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "aspect_error": round(float(self.aspect_error), 4),
        }


@dataclass
class DetectionResult:
    """Result of locating a photograph boundary in one image."""

    success: bool
    corners: Optional[np.ndarray] = None
    confidence: float = 0.0
    method: Optional[str] = None
    flags: list[str] = field(default_factory=list)
    aspect_ratio: Optional[float] = None
    aspect_error: Optional[float] = None
    area_fraction: Optional[float] = None
    alternatives: list[Candidate] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_state(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "corners": corners_to_list(self.corners),
            "confidence": round(float(self.confidence), 4),
            "method": self.method,
            "flags": list(self.flags),
            "aspect_ratio": (
                round(float(self.aspect_ratio), 4) if self.aspect_ratio is not None else None
            ),
            "aspect_error": (
                round(float(self.aspect_error), 4) if self.aspect_error is not None else None
            ),
            "area_fraction": (
                round(float(self.area_fraction), 4) if self.area_fraction is not None else None
            ),
            "alternatives": [c.to_state() for c in self.alternatives[:3]],
            "diagnostics": self.diagnostics,
        }


@dataclass
class QualityResult:
    """Quality assessment for a cropped photograph."""

    passed: bool
    flags: list[str]
    sharpness: float = 0.0
    exposure_score: float = 0.0
    glare_fraction: float = 0.0
    composite_score: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)

    def to_state(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "flags": list(self.flags),
            "sharpness": round(float(self.sharpness), 3),
            "exposure_score": round(float(self.exposure_score), 4),
            "glare_fraction": round(float(self.glare_fraction), 4),
            "composite_score": round(float(self.composite_score), 4),
            "metrics": {k: round(float(v), 4) for k, v in self.metrics.items()},
        }

"""PhotoLift batch processor and command-line entry point.

Run with::

    python -m scanner.processor --input input --output output
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import sys
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from .config import ConfigError, Settings, load_settings, resolve_reference_path
from .deduplication import (
    HashRecord,
    analyze_duplicates,
    burst_base_for_path,
    duplicate_similarity,
    perceptual_hashes,
)
from .detector import detect_photograph, draw_detection_overlay
from .enhance import sharpen_info, sharpen_photograph
from .image_io import (
    SUPPORTED_EXTENSIONS,
    LoadedImage,
    capture_time_for_loaded,
    load_image,
    safe_copy,
    save_jpeg_with_exif,
)
from .models import (
    DUPLICATE_REJECTED,
    ERROR,
    EXPORTED,
    MANUAL_STATUSES,
    MANUALLY_ACCEPTED,
    NEEDS_REVIEW,
    DetectionResult,
    QualityResult,
    corners_to_list,
)
from .orientation import OrientationResult, detect_orientation
from .perspective import apply_rotation, warp_photograph
from .quality import assess_quality, failed_detection_quality
from .stacking import StackResult, single_frame_result, stack_pair
from .state import (
    debug_filename,
    flatten_id,
    load_state,
    preview_filename,
    rel_path,
    resolve_path,
    save_state,
    utc_now_iso,
    write_processing_report,
)

LOGGER_NAME = "photo_scanner"


@dataclass
class ImageAnalysis:
    """In-memory result for one image (used by the batch and the review app)."""

    path: Path
    loaded: LoadedImage
    detection: DetectionResult
    quality: QualityResult
    crop: Optional[np.ndarray]
    orientation: OrientationResult


@dataclass
class BatchSummary:
    total: int
    exported: int
    needs_review: int
    duplicates: int
    errors: int
    stacked: int
    report_path: Path
    queue_path: Path
    output_dir: Path
    rejected_dir: Path
    review_dir: Path
    debug_dir: Path


@dataclass
class _InputMeta:
    id: str
    path: Path
    capture_time: datetime
    size_bytes: int
    mtime_ns: int


# ---------------------------------------------------------------------------
# Per-image analysis and reusable helpers
# ---------------------------------------------------------------------------


def load_background_reference(
    settings: Settings, base_dir: Path | str
) -> tuple[Optional[np.ndarray], Optional[str]]:
    """Load the optional background reference once, returning (bgr, warning)."""

    reference_path, warning = resolve_reference_path(settings, base_dir)
    if reference_path is None:
        return None, warning
    try:
        loaded = load_image(reference_path)
    except Exception as exc:
        return None, f"Could not load background reference {reference_path}: {exc}"
    return loaded.bgr, None


def analyse_image(
    path: Path | str,
    settings: Settings,
    background_bgr: Optional[np.ndarray] = None,
) -> ImageAnalysis:
    """Load, detect, warp, and quality-check one image."""

    loaded = load_image(path)
    detection = detect_photograph(loaded.bgr, settings, background_bgr)
    crop: Optional[np.ndarray] = None
    orientation = OrientationResult(
        available=False,
        checked=False,
        confirmed=False,
        uncertain=False,
        rotation_cw=0,
        source="no_crop",
        evidence="No crop was available for orientation detection",
    )
    if detection.success and detection.corners is not None:
        try:
            crop, ordered = warp_photograph(loaded.bgr, detection.corners)
            detection.corners = ordered
            try:
                orientation = detect_orientation(crop, settings)
            except Exception as exc:
                orientation = OrientationResult(
                    available=True,
                    checked=True,
                    confirmed=False,
                    uncertain=True,
                    rotation_cw=0,
                    source="error",
                    evidence=f"Orientation detection failed: {type(exc).__name__}: {exc}",
                )
            extra_flags = ["orientation_uncertain"] if orientation.uncertain else []
            quality = assess_quality(crop, detection, settings, extra_flags=extra_flags)
        except Exception as exc:
            detection = DetectionResult(
                success=False,
                flags=["detection_failed"],
                diagnostics={
                    **detection.diagnostics,
                    "warp_error": f"{type(exc).__name__}: {exc}",
                },
            )
            crop = None
            quality = failed_detection_quality(detection)
            orientation = OrientationResult(
                available=False,
                checked=False,
                confirmed=False,
                uncertain=False,
                rotation_cw=0,
                source="no_crop",
                evidence="No crop was available for orientation detection",
            )
    else:
        quality = failed_detection_quality(detection)
    return ImageAnalysis(
        path=Path(path),
        loaded=loaded,
        detection=detection,
        quality=quality,
        crop=crop,
        orientation=orientation,
    )


def discover_images(input_dir: Path | str, recursive: bool = True) -> dict[str, Path]:
    """Return ``{relative_id: absolute_path}`` for supported images."""

    root = Path(input_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {root}")
    iterator = root.rglob("*") if recursive else root.iterdir()
    files: dict[str, Path] = {}
    for path in iterator:
        if not path.is_file():
            continue
        if path.name.startswith("."):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        relative = path.relative_to(root).as_posix()
        files[relative] = path.resolve()
    return dict(sorted(files.items(), key=lambda item: item[0].lower()))


def build_output_names(ids: list[str]) -> dict[str, str]:
    """Preserve JPEG names; convert PNG to .jpg; resolve collisions."""

    used: set[str] = set()
    mapping: dict[str, str] = {}
    for item_id in sorted(ids):
        name = Path(item_id).name
        if Path(name).suffix.lower() == ".png":
            candidate = f"{Path(name).stem}.jpg"
        else:
            candidate = name
        stem = Path(candidate).stem
        suffix = Path(candidate).suffix
        counter = 2
        while candidate.lower() in used:
            candidate = f"{stem}_{counter}{suffix}"
            counter += 1
        used.add(candidate.lower())
        mapping[item_id] = candidate
    return mapping


def configure_logging(log_file: Path | str) -> logging.Logger:
    """Configure a file + console logger for batch runs."""

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def write_debug_overlay(
    path: Path, image_bgr: np.ndarray, detection: DetectionResult
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay = draw_detection_overlay(image_bgr, detection, max_dimension=1600)
    success, encoded = cv2.imencode(
        ".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )
    if not success:
        raise RuntimeError("Could not encode debug overlay")
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(encoded.tobytes())
    os.replace(temporary, path)


def _unlink_if_exists(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _quality_from_state(state: dict[str, Any]) -> QualityResult:
    return QualityResult(
        passed=bool(state.get("passed")),
        flags=list(state.get("flags") or []),
        sharpness=float(state.get("sharpness", 0.0)),
        exposure_score=float(state.get("exposure_score", 0.0)),
        glare_fraction=float(state.get("glare_fraction", 0.0)),
        composite_score=float(state.get("composite_score", 0.0)),
    )


def _empty_quality_state(flags: list[str]) -> dict[str, Any]:
    return QualityResult(passed=False, flags=flags, composite_score=0.0).to_state()


def _remove_managed_output(path: Path, logger: logging.Logger, reason: str) -> None:
    if path.is_file():
        try:
            path.unlink()
            logger.info("Removed stale output %s (%s)", path.name, reason)
        except OSError as exc:
            logger.warning("Could not remove stale output %s: %s", path, exc)


# ---------------------------------------------------------------------------
# Draft item construction
# ---------------------------------------------------------------------------


def _base_item(
    meta: _InputMeta,
    output_path: Path,
    base_dir: Path,
    preview_path: Optional[Path] = None,
    debug_path: Optional[Path] = None,
) -> dict[str, Any]:
    return {
        "id": meta.id,
        "filename": meta.path.name,
        "source": rel_path(meta.path, base_dir),
        "output": rel_path(output_path, base_dir),
        "preview": rel_path(preview_path, base_dir) if preview_path is not None else None,
        "debug": rel_path(debug_path, base_dir) if debug_path is not None else None,
        "duplicate_copy": None,
        "status": NEEDS_REVIEW,
        "reasons": [],
        "detection": {
            "success": False,
            "corners": None,
            "confidence": 0.0,
            "method": None,
            "flags": ["detection_failed"],
            "aspect_ratio": None,
            "aspect_error": None,
            "area_fraction": None,
            "alternatives": [],
            "diagnostics": {},
        },
        "quality": _empty_quality_state(["detection_failed"]),
        "duplicate_of": None,
        "duplicate_similarity": None,
        "used_for_stack": False,
        "burst_base": burst_base_for_path(meta.path),
        "rotation": 0,
        "orientation": {
            "available": False,
            "checked": False,
            "confirmed": False,
            "uncertain": False,
            "rotation_cw": 0,
            "source": "not_checked",
            "confidence": 0.0,
            "evidence": "",
            "details": {},
        },
        "manual": False,
        "manual_override_flags": [],
        "crop_width": None,
        "crop_height": None,
        "stack_info": {"used": False, "frames": 1, "reason": "not_evaluated"},
        "sharpen_info": {
            "applied": False,
            "amount": 0.0,
            "radius": 0.0,
            "threshold": 0.0,
        },
        "capture_time": meta.capture_time.isoformat(timespec="milliseconds"),
        "source_size": int(meta.size_bytes),
        "source_mtime_ns": int(meta.mtime_ns),
        "message": "",
        "updated_at": utc_now_iso(),
    }


def _analyse_member(
    meta: _InputMeta,
    output_path: Path,
    preview_path: Path,
    debug_path: Path,
    base_dir: Path,
    settings: Settings,
    background_bgr: Optional[np.ndarray],
    logger: logging.Logger,
) -> dict[str, Any]:
    """Produce the draft state item for a non-manual image, releasing pixels."""

    item = _base_item(meta, output_path, base_dir, None, None)
    try:
        analysis = analyse_image(meta.path, settings, background_bgr)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        logger.exception("Failed to analyse %s", meta.id)
        item.update(
            {
                "status": ERROR,
                "reasons": ["unreadable_image"],
                "message": message,
                "updated_at": utc_now_iso(),
            }
        )
        return item

    try:
        write_debug_overlay(debug_path, analysis.loaded.bgr, analysis.detection)
        item["debug"] = rel_path(debug_path, base_dir)
    except Exception as exc:
        logger.warning("Could not write debug overlay for %s: %s", meta.id, exc)

    detection_state = analysis.detection.to_state()
    quality_state = analysis.quality.to_state()
    item["detection"] = detection_state
    item["quality"] = quality_state
    item["orientation"] = analysis.orientation.to_state()
    item["sharpen_info"] = sharpen_info(settings, applied=False)
    suggested_rotation = analysis.orientation.suggested_rotation
    item["rotation"] = suggested_rotation
    item["reasons"] = list(quality_state.get("flags") or [])
    if analysis.crop is not None:
        crop_width, crop_height = int(analysis.crop.shape[1]), int(analysis.crop.shape[0])
        if suggested_rotation in (90, 270):
            crop_width, crop_height = crop_height, crop_width
        item["crop_width"] = crop_width
        item["crop_height"] = crop_height
    item["status"] = EXPORTED if analysis.quality.passed else NEEDS_REVIEW
    item["stack_info"] = {
        "used": False,
        "frames": 1,
        "enabled": bool(settings.stack_burst_pairs),
        "output_scale": float(settings.stack_output_scale),
        "reason": "pending_selection",
    }
    item["updated_at"] = utc_now_iso()
    logger.info(
        "  %s | %s | confidence=%.2f | flags=%s",
        meta.id,
        "detected" if analysis.detection.success else "NO BOUNDARY",
        float(analysis.detection.confidence),
        ", ".join(quality_state.get("flags") or []) or "none",
    )
    if analysis.crop is not None:
        if analysis.orientation.uncertain:
            logger.info("    orientation: UNCERTAIN (%s)", analysis.orientation.evidence)
        elif analysis.orientation.rotation_cw:
            logger.info(
                "    orientation: rotate %d° clockwise (%s)",
                analysis.orientation.rotation_cw,
                analysis.orientation.source,
            )
        elif analysis.orientation.available:
            logger.info(
                "    orientation: upright / no rotation (%s)",
                analysis.orientation.source,
            )
        else:
            logger.warning("    %s", analysis.orientation.evidence)
    return item


# ---------------------------------------------------------------------------
# Manual-state preservation across batch re-runs
# ---------------------------------------------------------------------------


def _can_preserve_manual(
    previous: Optional[dict[str, Any]],
    previous_base: Path,
    meta: _InputMeta,
) -> bool:
    if not previous or not previous.get("manual"):
        return False
    if previous.get("status") not in MANUAL_STATUSES:
        return False
    if int(previous.get("source_size", -1)) != int(meta.size_bytes):
        return False
    if int(previous.get("source_mtime_ns", -1)) != int(meta.mtime_ns):
        return False
    if previous.get("status") == MANUALLY_ACCEPTED:
        stored_output = previous.get("output")
        if not stored_output:
            return False
        return resolve_path(stored_output, previous_base).is_file()
    return True


def _carry_asset(
    previous: dict[str, Any],
    field: str,
    previous_base: Path,
    target_path: Path,
    base_dir: Path,
) -> Optional[str]:
    stored = previous.get(field)
    if not stored:
        return None
    source = resolve_path(stored, previous_base)
    if not source.is_file():
        return None
    try:
        if source.resolve() != target_path.resolve():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            safe_copy(source, target_path)
        return rel_path(target_path, base_dir)
    except Exception:
        return None


def _build_preserved_member(
    previous: dict[str, Any],
    previous_base: Path,
    meta: _InputMeta,
    current_output: Path,
    preview_path: Path,
    debug_path: Path,
    base_dir: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    item = copy.deepcopy(previous)
    status = previous.get("status")
    if status == MANUALLY_ACCEPTED:
        previous_output = resolve_path(previous["output"], previous_base)
        if previous_output.resolve() != current_output.resolve():
            safe_copy(previous_output, current_output)
    else:
        _remove_managed_output(current_output, logger, "manual rejection preserved")

    item["id"] = meta.id
    item["filename"] = meta.path.name
    item["source"] = rel_path(meta.path, base_dir)
    item["output"] = rel_path(current_output, base_dir)
    item["source_size"] = int(meta.size_bytes)
    item["source_mtime_ns"] = int(meta.mtime_ns)
    item["capture_time"] = meta.capture_time.isoformat(timespec="milliseconds")
    item["manual"] = True
    item["duplicate_of"] = None
    item["duplicate_similarity"] = None
    item["used_for_stack"] = False
    item["duplicate_copy"] = None
    item["reasons"] = [] if status == MANUALLY_ACCEPTED else ["manually_rejected"]
    item["preview"] = _carry_asset(previous, "preview", previous_base, preview_path, base_dir)
    item["debug"] = _carry_asset(previous, "debug", previous_base, debug_path, base_dir)
    item["updated_at"] = utc_now_iso()
    return item


# ---------------------------------------------------------------------------
# Group resolution
# ---------------------------------------------------------------------------


def _selection_key(member: dict[str, Any]) -> tuple[int, int, int, float, str]:
    item = member["item"]
    preserved = 1 if member["preserved"] else 0
    status = item.get("status")
    detection_ok = bool((item.get("detection") or {}).get("success"))
    if preserved:
        clean = 1 if status == MANUALLY_ACCEPTED else 0
    else:
        clean = (
            1
            if detection_ok
            and bool((item.get("quality") or {}).get("passed"))
            and not (item.get("reasons") or [])
            else 0
        )
    composite = float((item.get("quality") or {}).get("composite_score", 0.0))
    return (preserved, clean, 1 if detection_ok else 0, composite, str(item.get("id", "")))


def _choose_stack_partner(
    winner: dict[str, Any], members: list[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    candidates = []
    for member in members:
        if member is winner or member["preserved"]:
            continue
        detection = member["item"].get("detection") or {}
        quality = member["item"].get("quality") or {}
        # Only clean duplicate frames contribute pixels to the stack; a blurry,
        # glared, or doubtful frame would dilute the preferred capture.
        if (
            detection.get("success")
            and detection.get("corners") is not None
            and quality.get("passed")
            and not (quality.get("flags") or [])
        ):
            composite = float(quality.get("composite_score", 0.0))
            if composite > 0.0:
                candidates.append((composite, member["meta"].id, member))
    if not candidates:
        return None
    candidates.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    return candidates[0][2]


def _finalize_auto_winner(
    member: dict[str, Any],
    members: list[dict[str, Any]],
    output_path: Path,
    preview_path: Path,
    base_dir: Path,
    settings: Settings,
    background_bgr: Optional[np.ndarray],
    logger: logging.Logger,
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Write or queue the selected frame; returns (item, stack_partner_member)."""

    item = copy.deepcopy(member["item"])
    meta: _InputMeta = member["meta"]
    detection_state = item.get("detection") or {}
    quality_state = item.get("quality") or {}
    quality_flags = list(quality_state.get("flags") or [])
    stack_partner: Optional[dict[str, Any]] = None
    clean = (
        bool(detection_state.get("success"))
        and detection_state.get("corners") is not None
        and bool(quality_state.get("passed"))
        and not quality_flags
    )
    orientation_state = item.get("orientation") or {}
    auto_rotation = 0
    if bool(orientation_state.get("confirmed")):
        try:
            auto_rotation = int(orientation_state.get("rotation_cw") or 0) % 360
        except (TypeError, ValueError):
            auto_rotation = 0
    if auto_rotation not in (0, 90, 180, 270):
        auto_rotation = 0
    item["manual"] = False
    item["rotation"] = auto_rotation
    item["manual_override_flags"] = []

    if not detection_state.get("success") or detection_state.get("corners") is None:
        item["status"] = NEEDS_REVIEW
        item["reasons"] = quality_flags or ["detection_failed"]
        item["preview"] = None
        item["sharpen_info"] = sharpen_info(settings, applied=False)
        item["stack_info"] = {
            "used": False,
            "frames": 1,
            "enabled": bool(settings.stack_burst_pairs),
            "output_scale": float(settings.stack_output_scale),
            "reason": "detection_failed",
        }
        _unlink_if_exists(preview_path)
        _remove_managed_output(output_path, logger, "detection failed")
        item["updated_at"] = utc_now_iso()
        return item, None

    try:
        loaded = load_image(meta.path)
        corners = np.asarray(detection_state["corners"], dtype=np.float32)
        native_crop, ordered = warp_photograph(loaded.bgr, corners)
        detection_state["corners"] = corners_to_list(ordered)
    except Exception as exc:
        logger.exception("Could not warp winner %s", meta.id)
        item["status"] = ERROR
        item["reasons"] = ["crop_failed"]
        item["message"] = f"{type(exc).__name__}: {exc}"
        item["preview"] = None
        _unlink_if_exists(preview_path)
        _remove_managed_output(output_path, logger, "crop failed")
        item["updated_at"] = utc_now_iso()
        return item, None

    item["crop_width"] = int(native_crop.shape[1])
    item["crop_height"] = int(native_crop.shape[0])
    item["output"] = rel_path(output_path, base_dir)

    if not clean:
        preview_crop = apply_rotation(native_crop, auto_rotation)
        item["rotation"] = auto_rotation
        item["crop_width"] = int(preview_crop.shape[1])
        item["crop_height"] = int(preview_crop.shape[0])
        metadata_ok, warning = save_jpeg_with_exif(
            preview_path, preview_crop, loaded.exif, quality=90
        )
        if warning:
            logger.warning("%s: %s", meta.id, warning)
            item["message"] = warning
        item["status"] = NEEDS_REVIEW
        item["reasons"] = quality_flags or ["review_required"]
        item["preview"] = rel_path(preview_path, base_dir)
        item["sharpen_info"] = sharpen_info(settings, applied=False)
        item["stack_info"] = {
            "used": False,
            "frames": 1,
            "enabled": bool(settings.stack_burst_pairs),
            "output_scale": float(settings.stack_output_scale),
            "reason": "not_auto_exported",
        }
        _remove_managed_output(output_path, logger, "sent to manual review")
        item["updated_at"] = utc_now_iso()
        logger.info("  -> winner %s sent to manual review (%s)", meta.id, ", ".join(quality_flags))
        return item, None

    # Clean auto-export. Try stacking with the best duplicate frame when enabled.
    result: StackResult
    if settings.stack_burst_pairs and len(members) > 1:
        stack_partner = _choose_stack_partner(member, members)
    if stack_partner is not None:
        partner_detection = stack_partner["item"].get("detection") or {}
        partner_meta: _InputMeta = stack_partner["meta"]
        try:
            partner_loaded = load_image(partner_meta.path)
            partner_corners = np.asarray(partner_detection["corners"], dtype=np.float32)
            partner_crop, _ = warp_photograph(partner_loaded.bgr, partner_corners)
            winner_quality = _quality_from_state(quality_state)
            partner_quality = _quality_from_state(stack_partner["item"].get("quality") or {})
            result = stack_pair(
                native_crop, partner_crop, winner_quality, partner_quality, settings
            )
            # If independent corner detection on the second frame shifted its
            # crop slightly, retry using the winner's corners. With identical
            # frame dimensions this is a robust starting point for ECC.
            if (
                not result.used
                and result.info.get("reason")
                in {
                    "registration_failed",
                    "low_registration_correlation",
                    "implausible_registration",
                    "registration_out_of_bounds",
                }
                and partner_loaded.width == loaded.width
                and partner_loaded.height == loaded.height
            ):
                try:
                    retry_crop, _ = warp_photograph(partner_loaded.bgr, ordered)
                    retry = stack_pair(
                        native_crop, retry_crop, winner_quality, partner_quality, settings
                    )
                    retry.info["partner_crop"] = "winner_corners"
                    if retry.used:
                        result = retry
                except Exception as retry_exc:
                    logger.warning(
                        "Rectified-crop stacking retry failed for %s: %s", meta.id, retry_exc
                    )
            result.info["base"] = meta.id
            if result.used:
                result.info["second"] = partner_meta.id
                stack_partner["used_for_stack"] = True
                stack_partner["stack_with"] = meta.id
                logger.info(
                    "  -> stacked %s + %s (ECC %.4f, second weight %.2f, output scale %.2fx)",
                    meta.id,
                    partner_meta.id,
                    float(result.info.get("ecc_correlation", 0.0)),
                    float(result.info.get("second_weight", 0.0)),
                    float(result.info.get("output_scale", 1.0)),
                )
            else:
                logger.info(
                    "  -> stacking skipped for %s (%s); using preferred frame",
                    meta.id,
                    result.info.get("reason", "unknown"),
                )
                stack_partner = None
        except Exception as exc:
            logger.warning("Stacking failed for %s: %s; using preferred frame", meta.id, exc)
            result = single_frame_result(native_crop, settings)
            result.info["reason"] = f"stacking_error: {type(exc).__name__}"
            stack_partner = None
    else:
        result = single_frame_result(native_crop, settings)
        if settings.stack_burst_pairs and len(members) > 1:
            result.info["reason"] = "no_eligible_duplicate_frame"
        elif not settings.stack_burst_pairs:
            result.info["reason"] = "stacking_disabled"
        result.info["base"] = meta.id

    output_crop = apply_rotation(result.image, auto_rotation)
    output_crop = sharpen_photograph(output_crop, settings)
    result.info["orientation_rotation_cw"] = auto_rotation
    result.info["orientation_source"] = str(orientation_state.get("source") or "none")
    metadata_ok, warning = save_jpeg_with_exif(
        output_path, output_crop, loaded.exif, settings.jpeg_quality
    )
    if warning:
        logger.warning("%s: %s", meta.id, warning)
        item["message"] = warning
    item["stack_info"] = result.info
    item["sharpen_info"] = sharpen_info(
        settings, applied=bool(float(settings.output_sharpen_amount) > 0.0)
    )
    item["rotation"] = auto_rotation
    item["crop_width"] = int(output_crop.shape[1])
    item["crop_height"] = int(output_crop.shape[0])
    item["status"] = EXPORTED
    item["reasons"] = []
    item["preview"] = None
    _unlink_if_exists(preview_path)
    item["updated_at"] = utc_now_iso()
    logger.info(
        "  -> winner %s exported (%dx%d%s%s)",
        meta.id,
        item["crop_width"],
        item["crop_height"],
        ", stacked" if result.used else ", single frame",
        f", auto-rotated {auto_rotation}° clockwise" if auto_rotation else "",
    )
    return item, stack_partner if result.used else None


def _finalize_duplicate_loser(
    member: dict[str, Any],
    winner_id: str,
    similarity: float,
    output_path: Path,
    rejected_duplicates_dir: Path,
    preview_path: Path,
    base_dir: Path,
    settings: Settings,
    logger: logging.Logger,
) -> dict[str, Any]:
    item = copy.deepcopy(member["item"])
    meta: _InputMeta = member["meta"]
    copy_destination = rejected_duplicates_dir / flatten_id(meta.id)
    try:
        safe_copy(meta.path, copy_destination)
        item["duplicate_copy"] = rel_path(copy_destination, base_dir)
    except Exception as exc:
        logger.warning("Could not preserve rejected duplicate %s: %s", meta.id, exc)
        item["duplicate_copy"] = None
    item["status"] = DUPLICATE_REJECTED
    item["reasons"] = [f"near_duplicate_of:{winner_id}"]
    item["duplicate_of"] = winner_id
    item["duplicate_similarity"] = round(float(similarity), 4)
    item["preview"] = None
    _unlink_if_exists(preview_path)
    _remove_managed_output(output_path, logger, "near-duplicate")
    item["manual"] = False
    item["rotation"] = 0
    item["manual_override_flags"] = []
    item["stack_info"] = {
        "used": False,
        "frames": 1,
        "enabled": bool(settings.stack_burst_pairs),
        "output_scale": float(settings.stack_output_scale),
        "reason": "duplicate_rejected",
    }
    item["sharpen_info"] = sharpen_info(settings, applied=False)
    if not item.get("used_for_stack"):
        item["used_for_stack"] = False
    item["updated_at"] = utc_now_iso()
    logger.info(
        "  -> duplicate %s rejected in favour of %s (similarity %.3f%s)",
        meta.id,
        winner_id,
        similarity,
        ", used for stacking" if item.get("used_for_stack") else "",
    )
    return item


def _error_item(
    meta: _InputMeta,
    error: str,
    output_path: Path,
    base_dir: Path,
) -> dict[str, Any]:
    item = _base_item(meta, output_path, base_dir)
    item.update(
        {
            "status": ERROR,
            "reasons": ["unreadable_image"],
            "message": error,
            "quality": _empty_quality_state(["detection_failed"]),
            "updated_at": utc_now_iso(),
        }
    )
    item["detection"] = {
        **item["detection"],
        "diagnostics": {"error": error},
    }
    return item


# ---------------------------------------------------------------------------
# Batch orchestration
# ---------------------------------------------------------------------------


def process_batch(
    input_dir: Path | str,
    output_dir: Path | str,
    rejected_dir: Path | str = "rejected",
    review_dir: Path | str = "review",
    debug_dir: Path | str = "debug",
    settings: Optional[Settings] = None,
    recursive: bool = True,
    base_dir: Optional[Path | str] = None,
    logger: Optional[logging.Logger] = None,
) -> BatchSummary:
    """Process every supported image in ``input_dir`` without modifying it."""

    settings = (settings or Settings()).validated()
    logger = logger or logging.getLogger(LOGGER_NAME)
    base = Path(base_dir).resolve() if base_dir is not None else Path.cwd().resolve()
    input_path = Path(input_dir).resolve()
    output_path_dir = Path(output_dir).resolve()
    rejected_path_dir = Path(rejected_dir).resolve()
    review_path_dir = Path(review_dir).resolve()
    debug_path_dir = Path(debug_dir).resolve()

    for directory in (
        output_path_dir,
        rejected_path_dir,
        review_path_dir,
        debug_path_dir,
        review_path_dir / "previews",
        rejected_path_dir / "duplicates",
        rejected_path_dir / "manual",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    queue_path = review_path_dir / "queue.json"
    report_path = output_path_dir / "processing_report.csv"
    preview_dir = review_path_dir / "previews"
    rejected_duplicates_dir = rejected_path_dir / "duplicates"

    files = discover_images(input_path, recursive=recursive)
    total = len(files)
    logger.info("=" * 72)
    logger.info("PhotoLift batch | %d image(s) | input=%s", total, input_path)
    logger.info("Output=%s | Review=%s | Rejected=%s", output_path_dir, review_path_dir, rejected_path_dir)
    logger.info("=" * 72)

    if total == 0:
        state = {
            "version": 1,
            "run_id": uuid.uuid4().hex,
            "updated_at": utc_now_iso(),
            "paths": {
                "base_dir": str(base),
                "input_dir": rel_path(input_path, base),
                "output_dir": rel_path(output_path_dir, base),
                "rejected_dir": rel_path(rejected_path_dir, base),
                "review_dir": rel_path(review_path_dir, base),
                "debug_dir": rel_path(debug_path_dir, base),
                "queue": rel_path(queue_path, base),
                "report": rel_path(report_path, base),
            },
            "settings": settings.to_dict(),
            "items": [],
        }
        save_state(queue_path, state)
        write_processing_report(report_path, [])
        logger.warning("No JPG/JPEG/PNG images found in %s", input_path)
        return BatchSummary(
            total=0,
            exported=0,
            needs_review=0,
            duplicates=0,
            errors=0,
            stacked=0,
            report_path=report_path,
            queue_path=queue_path,
            output_dir=output_path_dir,
            rejected_dir=rejected_path_dir,
            review_dir=review_path_dir,
            debug_dir=debug_path_dir,
        )

    output_names = build_output_names(list(files.keys()))
    background_bgr, background_warning = load_background_reference(settings, base)
    if background_warning:
        logger.warning(background_warning)
    elif background_bgr is not None:
        logger.info("Using background reference: %s", settings.background_reference)

    previous_state = load_state(queue_path)
    previous_items: dict[str, dict[str, Any]] = {}
    previous_base = base
    if previous_state:
        previous_base = Path(previous_state.get("paths", {}).get("base_dir", str(base))).resolve()
        previous_items = {
            str(item.get("id")): item
            for item in previous_state.get("items", [])
            if isinstance(item, dict) and item.get("id")
        }
        logger.info("Loaded previous queue with %d item(s)", len(previous_items))

    # --- Phase 1: hashes, capture times, and unreadable-file detection ----------
    metas: dict[str, _InputMeta] = {}
    errors: dict[str, str] = {}
    hash_records: list[HashRecord] = []
    for item_id, path in files.items():
        try:
            loaded = load_image(path)
            phash, dhash = perceptual_hashes(loaded.bgr)
            capture_time = capture_time_for_loaded(loaded)
            meta = _InputMeta(
                id=item_id,
                path=path,
                capture_time=capture_time,
                size_bytes=int(loaded.size_bytes),
                mtime_ns=int(loaded.mtime_ns),
            )
            metas[item_id] = meta
            hash_records.append(
                HashRecord(
                    id=item_id,
                    capture_time=capture_time,
                    phash=phash,
                    dhash=dhash,
                    burst_base=burst_base_for_path(path),
                )
            )
            logger.info(
                "Hashed %s | capture=%s | pHash=%016x | dHash=%016x",
                item_id,
                capture_time.isoformat(timespec="milliseconds"),
                phash,
                dhash,
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            errors[item_id] = message
            try:
                stat = path.stat()
                size_bytes, mtime_ns = int(stat.st_size), int(stat.st_mtime_ns)
                fallback_time = datetime.fromtimestamp(stat.st_mtime)
            except OSError:
                size_bytes, mtime_ns = 0, 0
                fallback_time = datetime.now()
            metas[item_id] = _InputMeta(
                id=item_id,
                path=path,
                capture_time=fallback_time,
                size_bytes=size_bytes,
                mtime_ns=mtime_ns,
            )
            logger.error("Cannot read %s: %s", item_id, message)

    hash_by_id = {record.id: record for record in hash_records}
    duplicate_analysis = analyze_duplicates(
        hash_records, float(settings.duplicate_similarity_threshold)
    )
    for first_id, second_id, similarity, matched in duplicate_analysis.burst_pairs:
        if not matched:
            logger.warning(
                "Burst pair %s / %s similarity %.3f is below threshold %.3f; "
                "kept as separate photographs",
                first_id,
                second_id,
                similarity,
                float(settings.duplicate_similarity_threshold),
            )

    groups: list[list[str]] = duplicate_analysis.groups
    for error_id in errors:
        groups.append([error_id])

    built_items: dict[str, dict[str, Any]] = {}
    stack_count = 0
    group_total = len(groups)

    # --- Phase 2: analyse each duplicate group and resolve winners/losers ------
    for group_index, group_ids in enumerate(groups, start=1):
        valid_ids = [item_id for item_id in group_ids if item_id not in errors]
        logger.info(
            "Group %d/%d: %s",
            group_index,
            group_total,
            ", ".join(group_ids),
        )

        members: list[dict[str, Any]] = []
        for item_id in valid_ids:
            meta = metas[item_id]
            output_path = output_path_dir / output_names[item_id]
            preview_path = preview_dir / preview_filename(item_id)
            debug_path = debug_path_dir / debug_filename(item_id)
            previous = previous_items.get(item_id)
            if _can_preserve_manual(previous, previous_base, meta):
                assert previous is not None
                item = _build_preserved_member(
                    previous,
                    previous_base,
                    meta,
                    output_path,
                    preview_path,
                    debug_path,
                    base,
                    logger,
                )
                logger.info(
                    "  %s | manual %s preserved from previous review",
                    item_id,
                    "acceptance" if item["status"] == MANUALLY_ACCEPTED else "rejection",
                )
                members.append(
                    {"meta": meta, "preserved": True, "item": item, "used_for_stack": False}
                )
            else:
                item = _analyse_member(
                    meta,
                    output_path,
                    preview_path,
                    debug_path,
                    base,
                    settings,
                    background_bgr,
                    logger,
                )
                if item.get("status") == ERROR:
                    built_items[item_id] = item
                    continue
                members.append(
                    {"meta": meta, "preserved": False, "item": item, "used_for_stack": False}
                )

        if not members:
            continue

        if len(members) == 1:
            winner = members[0]
            if winner["preserved"]:
                built_items[winner["meta"].id] = winner["item"]
                continue
            item, stack_partner = _finalize_auto_winner(
                winner,
                members,
                output_path_dir / output_names[winner["meta"].id],
                preview_dir / preview_filename(winner["meta"].id),
                base,
                settings,
                background_bgr,
                logger,
            )
            if item.get("status") == EXPORTED and (item.get("stack_info") or {}).get("used"):
                stack_count += 1
            built_items[winner["meta"].id] = item
            continue

        winner = max(members, key=_selection_key)
        winner_id = winner["meta"].id
        logger.info("  Selected preferred frame: %s", winner_id)
        for member in members:
            member["used_for_stack"] = False
            member.setdefault("stack_with", None)

        if winner["preserved"]:
            winner_item = copy.deepcopy(winner["item"])
            result_used = False
            partner: Optional[dict[str, Any]] = None
            built_items[winner_id] = winner_item
            logger.info("  Preserved manual decision decides group in favour of %s", winner_id)
        else:
            winner_item, partner = _finalize_auto_winner(
                winner,
                members,
                output_path_dir / output_names[winner_id],
                preview_dir / preview_filename(winner_id),
                base,
                settings,
                background_bgr,
                logger,
            )
            result_used = bool((winner_item.get("stack_info") or {}).get("used"))
            if winner_item.get("status") == EXPORTED and result_used:
                stack_count += 1
            built_items[winner_id] = winner_item

        partner_id = partner["meta"].id if partner is not None else None
        for member in members:
            if member is winner:
                continue
            member_id = member["meta"].id
            if member["preserved"]:
                # Extremely rare: two manually edited records collide in one
                # group. Preserve the user's second manual decision instead of
                # silently overwriting it.
                logger.warning(
                    "Preserved manual item %s overlaps duplicate group of %s; "
                    "keeping both manual records",
                    member_id,
                    winner_id,
                )
                built_items[member_id] = copy.deepcopy(member["item"])
                continue
            if member_id not in hash_by_id or winner_id not in hash_by_id:
                similarity = 0.0
            else:
                similarity = duplicate_similarity(
                    hash_by_id[winner_id], hash_by_id[member_id]
                )
            if member_id == partner_id:
                member["item"]["used_for_stack"] = True
                member["item"]["stack_with"] = winner_id
            item = _finalize_duplicate_loser(
                member,
                winner_id,
                similarity,
                output_path_dir / output_names[member_id],
                rejected_duplicates_dir,
                preview_dir / preview_filename(member_id),
                base,
                settings,
                logger,
            )
            if member_id == partner_id:
                item["used_for_stack"] = True
                item["stack_with"] = winner_id
            built_items[member_id] = item

    # Error items that were not placed in a valid group.
    for item_id, message in errors.items():
        if item_id in built_items:
            continue
        meta = metas[item_id]
        output_path = output_path_dir / output_names[item_id]
        previous = previous_items.get(item_id)
        item = _error_item(meta, message, output_path, base)
        if not (previous and previous.get("manual")):
            _remove_managed_output(output_path, logger, "unreadable image")
        built_items[item_id] = item

    # --- Phase 3: order, persist queue, and write the CSV report ---------------
    def _order_key(item: dict[str, Any]) -> tuple[int, str, str]:
        is_error = 1 if item.get("status") == ERROR else 0
        return (
            is_error,
            str(item.get("capture_time") or ""),
            str(item.get("id") or ""),
        )

    ordered_items = sorted(built_items.values(), key=_order_key)
    counts = Counter(item.get("status") for item in ordered_items)
    state = {
        "version": 1,
        "run_id": uuid.uuid4().hex,
        "updated_at": utc_now_iso(),
        "paths": {
            "base_dir": str(base),
            "input_dir": rel_path(input_path, base),
            "output_dir": rel_path(output_path_dir, base),
            "rejected_dir": rel_path(rejected_path_dir, base),
            "review_dir": rel_path(review_path_dir, base),
            "debug_dir": rel_path(debug_path_dir, base),
            "queue": rel_path(queue_path, base),
            "report": rel_path(report_path, base),
        },
        "settings": settings.to_dict(),
        "items": ordered_items,
    }
    save_state(queue_path, state)
    write_processing_report(report_path, ordered_items)

    summary = BatchSummary(
        total=len(ordered_items),
        exported=int(counts.get(EXPORTED, 0)),
        needs_review=int(counts.get(NEEDS_REVIEW, 0)),
        duplicates=int(counts.get(DUPLICATE_REJECTED, 0)),
        errors=int(counts.get(ERROR, 0)),
        stacked=stack_count,
        report_path=report_path,
        queue_path=queue_path,
        output_dir=output_path_dir,
        rejected_dir=rejected_path_dir,
        review_dir=review_path_dir,
        debug_dir=debug_path_dir,
    )
    logger.info("-" * 72)
    logger.info(
        "Done | total=%d | exported=%d | manual review=%d | duplicates=%d | errors=%d | stacked=%d",
        summary.total,
        summary.exported,
        summary.needs_review,
        summary.duplicates,
        summary.errors,
        summary.stacked,
    )
    logger.info("Report: %s", summary.report_path)
    logger.info("Review queue: %s", summary.queue_path)
    logger.info("Next: streamlit run app.py")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scanner.processor",
        description=(
            "Detect, perspective-correct, quality-check, and export physical "
            "photographs from overhead camera captures."
        ),
    )
    parser.add_argument("--input", required=True, help="Directory of JPG/JPEG/PNG captures")
    parser.add_argument("--output", required=True, help="Directory for accepted crops")
    parser.add_argument(
        "--config",
        default="config/settings.json",
        help="Path to settings JSON (default: config/settings.json)",
    )
    parser.add_argument("--background", default=None, help="Optional empty-board reference image")
    parser.add_argument(
        "--no-auto-orient",
        action="store_true",
        help="Disable automatic upright-orientation detection for this run",
    )
    parser.add_argument("--rejected", default="rejected", help="Folder for preserved rejections")
    parser.add_argument("--review", default="review", help="Folder for queue, previews, and logs")
    parser.add_argument("--debug", default="debug", help="Folder for detection overlay images")
    parser.add_argument(
        "--no-recursive", action="store_true", help="Only process images directly in --input"
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    input_dir = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()

    if not input_dir.is_dir():
        parser.error(f"--input directory does not exist: {input_dir}")
    try:
        output_dir.relative_to(input_dir)
    except ValueError:
        pass
    else:
        parser.error("--output must not be inside --input (outputs would be re-scanned)")

    config_path = Path(args.config).expanduser()
    try:
        if config_path.is_file():
            settings = load_settings(config_path)
        elif args.config == "config/settings.json":
            print(
                f"Warning: {config_path} not found; using built-in defaults.",
                file=sys.stderr,
            )
            settings = Settings().validated()
        else:
            parser.error(f"Config file not found: {config_path}")
        if args.background:
            settings = settings.with_overrides(background_reference=args.background)
        if args.no_auto_orient:
            settings = settings.with_overrides(auto_orient=False)
    except ConfigError as exc:
        parser.error(str(exc))

    review_dir = Path(args.review).expanduser().resolve()
    debug_dir = Path(args.debug).expanduser().resolve()
    rejected_dir = Path(args.rejected).expanduser().resolve()
    for directory, flag in (
        (review_dir, "--review"),
        (debug_dir, "--debug"),
        (rejected_dir, "--rejected"),
    ):
        try:
            directory.relative_to(input_dir)
        except ValueError:
            continue
        parser.error(f"{flag} must not be inside --input (generated files would be re-scanned)")

    logger = configure_logging(review_dir / "logs" / "processing.log")
    try:
        process_batch(
            input_dir=input_dir,
            output_dir=output_dir,
            rejected_dir=rejected_dir,
            review_dir=review_dir,
            debug_dir=debug_dir,
            settings=settings,
            recursive=not args.no_recursive,
            logger=logger,
        )
    except Exception:
        logger.exception("Batch failed")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via CLI tests
    raise SystemExit(main())

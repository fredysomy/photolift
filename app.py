"""Local Streamlit interface for reviewing and correcting photograph crops.

Run from the project root after a batch:

    streamlit run app.py
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from scanner.config import ConfigError, Settings
from scanner.detector import draw_detection_overlay
from scanner.enhance import sharpen_info, sharpen_photograph
from scanner.image_io import (
    LoadedImage,
    load_image,
    load_image_bytes,
    safe_copy,
    save_jpeg_with_exif,
)
from scanner.models import (
    DUPLICATE_REJECTED,
    ERROR,
    EXPORTED,
    MANUALLY_ACCEPTED,
    MANUALLY_REJECTED,
    NEEDS_REVIEW,
    STATUS_LABELS,
    corners_to_list,
)
from scanner.perspective import (
    GeometryError,
    apply_rotation,
    crop_dimensions,
    is_convex_quad,
    order_corners,
    warp_photograph,
)
from scanner.processor import (
    analyse_image,
    load_background_reference,
    write_debug_overlay,
)
from scanner.state import (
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

APP_DIR = Path(__file__).resolve().parent
QUEUE_PATH = Path(
    os.environ.get("PHOTO_SCANNER_QUEUE", str(APP_DIR / "review" / "queue.json"))
).expanduser().resolve()
COMPONENT_DIR = APP_DIR / "review" / "components" / "corner_editor"
ROTATION_OPTIONS = (0, 90, 180, 270)
ROTATION_LABELS = {
    0: "0° (as detected)",
    90: "90° clockwise",
    180: "180°",
    270: "270° clockwise",
}
PREVIEW_WIDTH_PX = 380

FILTERS: dict[str, str] = {
    "needs": "Needs review",
    "photos": "All photographs",
    "all": "All images",
    "exported": "Exported",
    "duplicates": "Duplicates",
    "rejected": "Rejected / errors",
}

if COMPONENT_DIR.is_dir():
    _corner_editor = components.declare_component(
        "photo_corner_editor", path=str(COMPONENT_DIR)
    )
else:  # pragma: no cover - defensive fallback
    _corner_editor = None

st.set_page_config(
    page_title="PhotoLift Review",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached image helpers
# ---------------------------------------------------------------------------


@st.cache_resource(max_entries=3, show_spinner=False)
def _load_source_cached(path_str: str, mtime_ns: int) -> LoadedImage:
    return load_image(path_str)


def _source_loaded(path: Path) -> LoadedImage:
    stat = path.stat()
    return _load_source_cached(str(path), int(stat.st_mtime_ns))


def _fit_rgb(rgb: np.ndarray, max_dimension: int) -> np.ndarray:
    height, width = rgb.shape[:2]
    longest = max(height, width)
    if longest <= max_dimension:
        return rgb
    scale = max_dimension / float(longest)
    return cv2.resize(
        rgb,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


@st.cache_data(max_entries=12, show_spinner=False)
def _overlay_preview(path_str: str, mtime_ns: int, detection_json: str) -> np.ndarray:
    loaded = _load_source_cached(path_str, mtime_ns)
    detection = json.loads(detection_json)
    overlay_bgr = draw_detection_overlay(loaded.bgr, detection, max_dimension=1400)
    return cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)


@st.cache_data(max_entries=24, show_spinner=False)
def _crop_preview(
    path_str: str, mtime_ns: int, corners_json: str, rotation: int
) -> np.ndarray:
    loaded = _load_source_cached(path_str, mtime_ns)
    corners = np.asarray(json.loads(corners_json), dtype=np.float32)
    crop, _ = warp_photograph(loaded.bgr, corners)
    crop = apply_rotation(crop, int(rotation))
    return _fit_rgb(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), 1500)


@st.cache_data(max_entries=8, show_spinner=False)
def _raw_preview_data_url(path_str: str, mtime_ns: int) -> str:
    loaded = _load_source_cached(path_str, mtime_ns)
    rgb = _fit_rgb(cv2.cvtColor(loaded.bgr, cv2.COLOR_BGR2RGB), 1400)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=88, subsampling=1)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


# ---------------------------------------------------------------------------
# State and path helpers
# ---------------------------------------------------------------------------


def _state_settings(state: dict[str, Any]) -> Settings:
    try:
        return Settings.from_dict(state.get("settings") or {})
    except ConfigError:
        return Settings().validated()


def _paths(state: dict[str, Any]) -> dict[str, Path]:
    raw = state.get("paths") or {}
    base = Path(raw.get("base_dir") or APP_DIR).expanduser().resolve()
    return {
        "base": base,
        "input": resolve_path(raw.get("input_dir", "input"), base),
        "output": resolve_path(raw.get("output_dir", "output"), base),
        "rejected": resolve_path(raw.get("rejected_dir", "rejected"), base),
        "review": resolve_path(raw.get("review_dir", "review"), base),
        "debug": resolve_path(raw.get("debug_dir", "debug"), base),
        "report": resolve_path(
            raw.get("report", "output/processing_report.csv"), base
        ),
    }


def _persist(state: dict[str, Any], queue_path: Path) -> None:
    save_state(queue_path, state)
    paths = _paths(state)
    write_processing_report(paths["report"], state.get("items") or [])


def _set_notice(kind: str, message: str) -> None:
    st.session_state["review_notice"] = (kind, message)


def _show_notice() -> None:
    notice = st.session_state.pop("review_notice", None)
    if not notice:
        return
    kind, message = notice
    getattr(st, kind, st.info)(message)


def _unlink_if_exists(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


_PENDING_SELECTION_KEY = "_pending_selected_id"


def _queue_selection(item_id: Optional[str]) -> None:
    """Widget callback: select ``item_id`` on the next script run."""

    if item_id:
        st.session_state[_PENDING_SELECTION_KEY] = item_id


def _next_option_id(option_ids: list[str], current_id: str) -> Optional[str]:
    try:
        index = option_ids.index(current_id)
    except ValueError:
        return None
    if index + 1 < len(option_ids):
        return option_ids[index + 1]
    return None


def _advance_to_next(option_ids: list[str], current_id: str) -> None:
    """After Accept/Reject/Restore, move to the next image in this view."""

    next_id = _next_option_id(option_ids, current_id)
    if next_id:
        st.session_state[_PENDING_SELECTION_KEY] = next_id


def _item_corners(item: dict[str, Any]) -> Optional[list[list[float]]]:
    detection = item.get("detection") or {}
    corners = detection.get("corners")
    if detection.get("success") and isinstance(corners, list) and len(corners) == 4:
        return corners
    return None


def _corners_revision(item: dict[str, Any]) -> str:
    payload = json.dumps(
        _item_corners(item), separators=(",", ":"), sort_keys=True
    )
    digest = hashlib.sha1(f"{item.get('id')}|{payload}".encode("utf-8")).hexdigest()
    return digest[:16]


def _normalise_manual_corners(
    corners: Any, width: int, height: int
) -> np.ndarray:
    try:
        array = np.asarray(corners, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Corners must be four numeric (x, y) pairs.") from exc
    if array.shape != (4, 2) or not np.all(np.isfinite(array)):
        raise ValueError("Corners must be four numeric (x, y) pairs.")
    tolerance = 0.51
    if (
        float(array[:, 0].min()) < -tolerance
        or float(array[:, 1].min()) < -tolerance
        or float(array[:, 0].max()) > (width - 1) + tolerance
        or float(array[:, 1].max()) > (height - 1) + tolerance
    ):
        raise ValueError("All four corners must stay inside the original image.")
    array[:, 0] = np.clip(array[:, 0], 0.0, float(width - 1))
    array[:, 1] = np.clip(array[:, 1], 0.0, float(height - 1))
    if not is_convex_quad(array):
        raise ValueError(
            "Corners must form a convex quadrilateral without crossing edges."
        )
    try:
        return order_corners(array.astype(np.float32))
    except GeometryError as exc:
        raise ValueError(str(exc)) from exc


def _apply_corners_to_item(
    item: dict[str, Any],
    ordered: np.ndarray,
    loaded: LoadedImage,
    settings: Settings,
) -> None:
    detection = item.setdefault("detection", {})
    detection["success"] = True
    detection["corners"] = corners_to_list(ordered)
    detection["alternatives"] = []
    widths, heights = crop_dimensions(ordered)
    aspect = max(widths, heights) / max(min(widths, heights), 1e-6)
    errors = [
        abs(aspect - float(expected)) / float(expected)
        for expected in settings.expected_aspect_ratios
    ]
    detection["aspect_ratio"] = round(float(aspect), 4)
    detection["aspect_error"] = round(float(min(errors)), 4) if errors else None
    detection["area_fraction"] = round(
        abs(float(cv2.contourArea(ordered.astype(np.float32))))
        / float(loaded.width * loaded.height),
        4,
    )
    item["preview"] = None
    item["updated_at"] = utc_now_iso()


def _apply_analysis_to_item(
    item: dict[str, Any],
    analysis: Any,
    preview_path: Path,
    debug_path: Path,
    base_dir: Path,
    settings: Settings,
    reason: str,
) -> None:
    item["detection"] = analysis.detection.to_state()
    item["quality"] = analysis.quality.to_state()
    item["orientation"] = analysis.orientation.to_state()
    item["sharpen_info"] = sharpen_info(settings, applied=False)
    item["reasons"] = (
        list(analysis.quality.flags) if not analysis.quality.passed else []
    )
    item["status"] = NEEDS_REVIEW
    item["rotation"] = analysis.orientation.suggested_rotation
    item["manual"] = False
    item["manual_override_flags"] = []
    item["duplicate_of"] = None
    item["duplicate_similarity"] = None
    item["duplicate_copy"] = None
    item["used_for_stack"] = False
    item["stack_info"] = {
        "used": False,
        "frames": 1,
        "enabled": bool(settings.stack_burst_pairs),
        "output_scale": float(settings.stack_output_scale),
        "reason": reason,
    }
    item["preview"] = None
    item["crop_width"] = None
    item["crop_height"] = None
    item["message"] = ""

    _unlink_if_exists(preview_path)
    _unlink_if_exists(debug_path)
    messages: list[str] = []
    if analysis.detection.success and analysis.crop is not None:
        preview_crop = apply_rotation(analysis.crop, int(item["rotation"]) % 360)
        item["crop_width"] = int(preview_crop.shape[1])
        item["crop_height"] = int(preview_crop.shape[0])
        try:
            _ok, warning = save_jpeg_with_exif(
                preview_path, preview_crop, analysis.loaded.exif, quality=90
            )
            item["preview"] = rel_path(preview_path, base_dir)
            if warning:
                messages.append(warning)
        except Exception as exc:
            messages.append(f"Preview image could not be saved: {exc}")
    try:
        write_debug_overlay(debug_path, analysis.loaded.bgr, analysis.detection)
        item["debug"] = rel_path(debug_path, base_dir)
    except Exception as exc:
        item["debug"] = None
        messages.append(f"Debug overlay could not be saved: {exc}")
    item["message"] = "; ".join(messages)
    item["updated_at"] = utc_now_iso()


# ---------------------------------------------------------------------------
# Review actions
# ---------------------------------------------------------------------------


def _accept_crop(
    state: dict[str, Any],
    item: dict[str, Any],
    settings: Settings,
    rotation: int,
) -> Optional[str]:
    paths = _paths(state)
    source = resolve_path(item["source"], paths["base"])
    output = resolve_path(item["output"], paths["base"])
    loaded = load_image(source)
    corners = _item_corners(item)
    if corners is None:
        raise ValueError("There is no detected boundary to accept. Retry detection first.")
    ordered = _normalise_manual_corners(corners, loaded.width, loaded.height)
    crop, ordered = warp_photograph(loaded.bgr, ordered)
    crop = apply_rotation(crop, int(rotation) % 360)
    crop = sharpen_photograph(crop, settings)
    _metadata_ok, warning = save_jpeg_with_exif(
        output, crop, loaded.exif, settings.jpeg_quality
    )

    old_status = item.get("status")
    override_flags = list(item.get("manual_override_flags") or [])
    if old_status == NEEDS_REVIEW:
        override_flags = list(item.get("reasons") or [])
    elif old_status not in (MANUALLY_ACCEPTED, MANUALLY_REJECTED):
        override_flags = []

    manual_copy_value = item.get("manual_rejection_copy")
    if manual_copy_value:
        _unlink_if_exists(resolve_path(manual_copy_value, paths["base"]))
    manual_copy_value = None

    item["detection"]["corners"] = corners_to_list(ordered)
    item["status"] = MANUALLY_ACCEPTED
    item["manual"] = True
    item["manual_override_flags"] = override_flags
    item["reasons"] = []
    item["rotation"] = int(rotation) % 360
    item["crop_width"] = int(crop.shape[1])
    item["crop_height"] = int(crop.shape[0])
    item["stack_info"] = {
        "used": False,
        "frames": 1,
        "enabled": bool(settings.stack_burst_pairs),
        "output_scale": 1.0,
        "reason": "manual_accept_native_crop",
    }
    item["sharpen_info"] = sharpen_info(
        settings, applied=bool(float(settings.output_sharpen_amount) > 0.0)
    )
    item["used_for_stack"] = False
    item["duplicate_of"] = None
    item["duplicate_similarity"] = None
    item["duplicate_copy"] = None
    item["manual_rejection_copy"] = manual_copy_value
    item["preview"] = None
    source_stat = source.stat()
    item["source_size"] = int(source_stat.st_size)
    item["source_mtime_ns"] = int(source_stat.st_mtime_ns)
    preview_path = paths["review"] / "previews" / preview_filename(str(item["id"]))
    _unlink_if_exists(preview_path)
    item["message"] = warning or ""
    item["updated_at"] = utc_now_iso()
    _persist(state, QUEUE_PATH)
    return warning


def _accept_full_frame(
    state: dict[str, Any],
    item: dict[str, Any],
    settings: Settings,
) -> Optional[str]:
    """Save the complete original frame without cropping when detection failed."""

    paths = _paths(state)
    source = resolve_path(item["source"], paths["base"])
    output = resolve_path(item["output"], paths["base"])
    loaded = load_image(source)
    image = sharpen_photograph(loaded.bgr, settings)
    _metadata_ok, warning = save_jpeg_with_exif(
        output, image, loaded.exif, settings.jpeg_quality
    )

    old_status = item.get("status")
    override_flags = list(item.get("manual_override_flags") or [])
    if old_status == NEEDS_REVIEW:
        override_flags = list(item.get("reasons") or [])
    elif old_status not in (MANUALLY_ACCEPTED, MANUALLY_REJECTED):
        override_flags = []

    manual_copy_value = item.get("manual_rejection_copy")
    if manual_copy_value:
        _unlink_if_exists(resolve_path(manual_copy_value, paths["base"]))

    item["status"] = MANUALLY_ACCEPTED
    item["manual"] = True
    item["manual_override_flags"] = override_flags
    item["reasons"] = []
    item["rotation"] = 0
    item["crop_width"] = int(image.shape[1])
    item["crop_height"] = int(image.shape[0])
    item["stack_info"] = {
        "used": False,
        "frames": 1,
        "enabled": bool(settings.stack_burst_pairs),
        "output_scale": 1.0,
        "reason": "manual_accept_full_frame",
    }
    item["sharpen_info"] = sharpen_info(
        settings, applied=bool(float(settings.output_sharpen_amount) > 0.0)
    )
    item["used_for_stack"] = False
    item["duplicate_of"] = None
    item["duplicate_similarity"] = None
    item["duplicate_copy"] = None
    item["manual_rejection_copy"] = None
    item["preview"] = None
    source_stat = source.stat()
    item["source_size"] = int(source_stat.st_size)
    item["source_mtime_ns"] = int(source_stat.st_mtime_ns)
    preview_path = paths["review"] / "previews" / preview_filename(str(item["id"]))
    _unlink_if_exists(preview_path)
    item["message"] = warning or ""
    item["updated_at"] = utc_now_iso()
    _persist(state, QUEUE_PATH)
    return warning


def _start_manual_crop(
    state: dict[str, Any],
    item: dict[str, Any],
    loaded: LoadedImage,
    settings: Settings,
) -> None:
    """Seed an inset manual quadrilateral for editing when detection failed."""

    width, height = loaded.width, loaded.height
    margin = 0.05
    inset = np.array(
        [
            [width * margin, height * margin],
            [width * (1.0 - margin), height * margin],
            [width * (1.0 - margin), height * (1.0 - margin)],
            [width * margin, height * (1.0 - margin)],
        ],
        dtype=np.float32,
    )
    ordered = order_corners(inset)
    _apply_corners_to_item(item, ordered, loaded, settings)
    detection = item.setdefault("detection", {})
    detection["success"] = True
    detection["method"] = "manual_inset"
    detection["flags"] = []
    detection["confidence"] = 0.0
    diagnostics = detection.setdefault("diagnostics", {})
    diagnostics["manual_inset"] = True
    item["updated_at"] = utc_now_iso()
    _persist(state, QUEUE_PATH)


def _reject_item(state: dict[str, Any], item: dict[str, Any]) -> Path:
    paths = _paths(state)
    source = resolve_path(item["source"], paths["base"])
    output = resolve_path(item["output"], paths["base"])
    manual_copy = paths["rejected"] / "manual" / flatten_id(item["id"])
    safe_copy(source, manual_copy)
    if output.is_file():
        output.unlink()

    old_status = item.get("status")
    override_flags = list(item.get("manual_override_flags") or [])
    if old_status == NEEDS_REVIEW:
        override_flags = list(item.get("reasons") or [])
    elif old_status not in (MANUALLY_ACCEPTED, MANUALLY_REJECTED):
        override_flags = []

    item["status"] = MANUALLY_REJECTED
    item["manual"] = True
    item["manual_override_flags"] = override_flags
    item["reasons"] = ["manually_rejected"]
    item["manual_rejection_copy"] = rel_path(manual_copy, paths["base"])
    item["rotation"] = 0
    item["duplicate_of"] = None
    item["duplicate_similarity"] = None
    item["duplicate_copy"] = None
    item["used_for_stack"] = False
    item["stack_info"] = {
        "used": False,
        "frames": 1,
        "reason": "manually_rejected",
    }
    previous_sharpen = item.get("sharpen_info") or {}
    item["sharpen_info"] = {**previous_sharpen, "applied": False}
    item["preview"] = None
    source_stat = source.stat()
    item["source_size"] = int(source_stat.st_size)
    item["source_mtime_ns"] = int(source_stat.st_mtime_ns)
    preview_path = paths["review"] / "previews" / preview_filename(str(item["id"]))
    _unlink_if_exists(preview_path)
    item["updated_at"] = utc_now_iso()
    _persist(state, QUEUE_PATH)
    return manual_copy


def _run_retry(
    state: dict[str, Any],
    item: dict[str, Any],
    background_bgr: Optional[np.ndarray],
    override_settings: Settings,
) -> Any:
    paths = _paths(state)
    source = resolve_path(item["source"], paths["base"])
    output = resolve_path(item["output"], paths["base"])
    analysis = analyse_image(source, override_settings, background_bgr)
    preview_path = paths["review"] / "previews" / preview_filename(str(item["id"]))
    debug_path = paths["debug"] / debug_filename(str(item["id"]))
    _unlink_if_exists(output)
    _apply_analysis_to_item(
        item,
        analysis,
        preview_path,
        debug_path,
        paths["base"],
        override_settings,
        reason="retried_in_review",
    )
    _persist(state, QUEUE_PATH)
    return analysis


def _restore_duplicate(
    state: dict[str, Any],
    item: dict[str, Any],
    settings: Settings,
    background_bgr: Optional[np.ndarray],
) -> Any:
    paths = _paths(state)
    source = resolve_path(item["source"], paths["base"])
    output = resolve_path(item["output"], paths["base"])
    analysis = analyse_image(source, settings, background_bgr)
    duplicate_copy = item.get("duplicate_copy")
    if duplicate_copy:
        _unlink_if_exists(resolve_path(duplicate_copy, paths["base"]))
    _unlink_if_exists(output)
    preview_path = paths["review"] / "previews" / preview_filename(str(item["id"]))
    debug_path = paths["debug"] / debug_filename(str(item["id"]))
    _apply_analysis_to_item(
        item,
        analysis,
        preview_path,
        debug_path,
        paths["base"],
        settings,
        reason="restored_from_duplicate",
    )
    _persist(state, QUEUE_PATH)
    return analysis


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def _matches_filter(item: dict[str, Any], filter_key: str) -> bool:
    status = item.get("status")
    if filter_key == "needs":
        return status == NEEDS_REVIEW
    if filter_key == "photos":
        # Every real photograph in the queue, including auto-exported and
        # manually reviewed items; duplicate losers have their own view.
        return status != DUPLICATE_REJECTED
    if filter_key == "exported":
        return status in {EXPORTED, MANUALLY_ACCEPTED}
    if filter_key == "duplicates":
        return status == DUPLICATE_REJECTED
    if filter_key == "rejected":
        return status in {MANUALLY_REJECTED, ERROR}
    return True


def _count_status(state: dict[str, Any], filter_key: str) -> int:
    return sum(
        1 for item in state.get("items", []) if _matches_filter(item, filter_key)
    )


def _count_files(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for entry in path.rglob("*") if entry.is_file())


def _sidebar_cleanup(state: dict[str, Any]) -> None:
    paths = _paths(state)
    duplicate_files = _count_files(paths["rejected"] / "duplicates")
    manual_files = _count_files(paths["rejected"] / "manual")
    st.sidebar.divider()
    st.sidebar.subheader("Preserved rejection copies")
    st.sidebar.caption(
        f"{duplicate_files} duplicate cop{'y' if duplicate_files == 1 else 'ies'} · "
        f"{manual_files} manually rejected cop{'y' if manual_files == 1 else 'ies'}"
    )
    confirmed = st.sidebar.checkbox(
        "I understand these are copies; delete them",
        key="confirm_delete_rejections",
    )
    if st.sidebar.button(
        "Delete rejection copies",
        key="delete_rejections_button",
        disabled=not confirmed,
        width="stretch",
    ):
        if duplicate_files + manual_files == 0:
            _set_notice("info", "There are no rejection copies to delete.")
            st.rerun()
        input_dir = paths["input"].resolve()
        targets = [
            (paths["rejected"] / "duplicates").resolve(),
            (paths["rejected"] / "manual").resolve(),
        ]
        unsafe = False
        for target in targets:
            try:
                target.relative_to(input_dir)
                unsafe = True  # cleanup target is inside the input folder
            except ValueError:
                pass
            try:
                input_dir.relative_to(target)
                unsafe = True  # input folder is inside the cleanup target
            except ValueError:
                pass
        if unsafe:
            _set_notice(
                "error",
                "Cleanup cancelled: the rejection folder overlaps the input folder. "
                "Original images are never deleted.",
            )
            st.rerun()
        removed = 0
        try:
            for target in targets:
                if target.is_dir():
                    removed += _count_files(target)
                    shutil.rmtree(target)
                target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _set_notice("error", f"Could not delete all rejection copies: {exc}")
            st.rerun()
        for item in state.get("items", []):
            item["duplicate_copy"] = None
            if item.get("manual_rejection_copy"):
                item["manual_rejection_copy"] = None
        _persist(state, QUEUE_PATH)
        _set_notice(
            "success",
            f"Deleted {removed} preserved rejection copy(ies). Input originals are untouched.",
        )
        st.rerun()


# ---------------------------------------------------------------------------
# Item rendering
# ---------------------------------------------------------------------------


def _status_chip(status: str) -> str:
    colors = {
        EXPORTED: ("#dcfce7", "#166534"),
        MANUALLY_ACCEPTED: ("#dbeafe", "#1d4ed8"),
        NEEDS_REVIEW: ("#fef3c7", "#92400e"),
        DUPLICATE_REJECTED: ("#f3f4f6", "#374151"),
        MANUALLY_REJECTED: ("#fee2e2", "#991b1b"),
        ERROR: ("#fee2e2", "#991b1b"),
    }
    background, foreground = colors.get(status, ("#f3f4f6", "#374151"))
    label = STATUS_LABELS.get(status, status)
    return (
        f"<span style='background:{background};color:{foreground};padding:4px 10px;"
        f"border-radius:999px;font-size:0.82rem;font-weight:600'>{label}</span>"
    )


def _format_flag_list(flags: list[str]) -> str:
    return ", ".join(flag.replace("_", " ") for flag in flags)


def _render_item(
    state: dict[str, Any],
    item: dict[str, Any],
    settings: Settings,
    option_ids: list[str],
) -> None:
    paths = _paths(state)
    item_id = str(item["id"])
    status = str(item.get("status", ""))
    detection = item.get("detection") or {}
    quality = item.get("quality") or {}
    stack_info = item.get("stack_info") or {}
    is_duplicate = status == DUPLICATE_REJECTED
    is_error = status == ERROR
    corners = _item_corners(item)

    source = resolve_path(item["source"], paths["base"])
    try:
        loaded = _source_loaded(source)
        stat = source.stat()
        mtime_ns = int(stat.st_mtime_ns)
    except Exception as exc:
        st.error(f"The original image could not be loaded: {source}\n\n{exc}")
        return

    st.markdown(f"### {item_id}")
    st.markdown(_status_chip(status), unsafe_allow_html=True)
    st.write("")

    metrics = st.columns(5)
    metrics[0].metric("Confidence", f"{float(detection.get('confidence') or 0.0):.2f}")
    metrics[1].metric(
        "Aspect ratio",
        f"{float(detection['aspect_ratio']):.2f}"
        if detection.get("aspect_ratio") is not None
        else "—",
    )
    metrics[2].metric("Sharpness", f"{float(quality.get('sharpness') or 0.0):.0f}")
    metrics[3].metric(
        "Glare fraction",
        f"{float(quality.get('glare_fraction') or 0.0) * 100:.2f}%",
    )
    metrics[4].metric(
        "Output",
        "2-frame stack" if stack_info.get("used") else "Single frame",
    )

    method = detection.get("method") or "—"
    support = (detection.get("diagnostics") or {}).get("supporting_methods") or []
    st.caption(
        f"Detection method: {method}"
        + (f" · agreeing methods: {', '.join(support)}" if support else "")
        + f" · original {loaded.width}×{loaded.height}px"
    )

    orientation = item.get("orientation") or {}
    if orientation.get("uncertain"):
        st.caption(
            "Auto-orientation is uncertain; the crop is left unrotated for manual review. "
            "Choose a rotation below after inspecting it."
        )
    elif orientation.get("confirmed") and orientation.get("source") not in {None, "not_checked", "disabled"}:
        st.caption(
            f"Auto-orientation: {int(orientation.get('rotation_cw') or 0)}° clockwise "
            f"({str(orientation.get('source') or '').replace('_', ' ')}). "
            f"{orientation.get('evidence') or ''}".strip()
        )

    reasons = list(item.get("reasons") or [])
    if status == NEEDS_REVIEW and reasons:
        st.warning("**Review required:** " + _format_flag_list(reasons))
    elif status == NEEDS_REVIEW and not reasons:
        st.info("Detection passes the automatic checks. Press **Accept crop** to export it.")
    if item.get("manual_override_flags"):
        st.info(
            "Manually accepted despite: "
            + _format_flag_list(list(item.get("manual_override_flags") or []))
        )
    if stack_info.get("used"):
        st.success(
            f"Stacked {stack_info.get('frames', 2)} frames using "
            f"{stack_info.get('second') or 'the duplicate capture'} "
            f"(ECC correlation {float(stack_info.get('ecc_correlation') or 0.0):.4f}, "
            f"second-frame weight {float(stack_info.get('second_weight') or 0.0):.2f}, "
            f"output scale {float(stack_info.get('output_scale') or 1.0):.2f}×)."
        )
    elif stack_info.get("reason") and status in {EXPORTED, NEEDS_REVIEW} and stack_info.get("reason") not in {
        "not_evaluated",
        "pending_selection",
        "not_auto_exported",
        "manual_accept_native_crop",
    }:
        st.caption(f"Single-frame result: {str(stack_info.get('reason')).replace('_', ' ')}.")
    if item.get("message"):
        st.error(str(item["message"]))
    if is_duplicate:
        message = (
            f"Near-duplicate of **{item.get('duplicate_of')}** "
            f"(similarity {float(item.get('duplicate_similarity') or 0.0):.3f}). "
            "It was not discarded; the original is preserved in the rejected/duplicates folder."
        )
        if item.get("used_for_stack"):
            message += " Pixels from this frame were used to build the stacked output."
        st.info(message)
    if status == MANUALLY_REJECTED:
        copy_value = item.get("manual_rejection_copy")
        suffix = (
            f" Preserved copy: `{resolve_path(copy_value, paths['base'])}`."
            if copy_value
            else ""
        )
        st.info("Manually rejected. The original input is untouched." + suffix)

    if is_error:
        st.error("This file could not be analysed. Check that it is a valid image.")
        with st.expander("Technical details"):
            st.json({"message": item.get("message"), "detection": detection})
        return

    st.write("")
    left, right = st.columns([1.08, 1.0], gap="large")

    detection_json = json.dumps(detection, sort_keys=True, separators=(",", ":"))
    if not is_duplicate:
        with left:
            st.markdown("##### Original + detected boundary")
            try:
                overlay_rgb = _overlay_preview(str(source), mtime_ns, detection_json)
                st.image(overlay_rgb, width=PREVIEW_WIDTH_PX)
                candidates = int((detection.get("diagnostics") or {}).get("candidate_count") or 0)
                alternatives = len(detection.get("alternatives") or [])
                st.caption(
                    f"{candidates} plausible candidate(s) · {alternatives} alternative boundary(ies)"
                    + (
                        f" · debug overlay: `{item.get('debug')}`"
                        if item.get("debug")
                        else ""
                    )
                )
            except Exception as exc:
                st.error(f"Could not render overlay: {exc}")
    else:
        with left:
            st.markdown("##### Original frame")
            st.image(_raw_preview_data_url(str(source), mtime_ns), width=PREVIEW_WIDTH_PX)
            if item.get("debug"):
                st.caption(f"Debug overlay: `{item.get('debug')}`")

    rotation = int(item.get("rotation") or 0) % 360
    with right:
        st.markdown("##### Crop preview")
        if corners is None:
            if is_duplicate:
                st.info(
                    "No boundary was detected in this duplicate frame. "
                    "**Restore as an independent photograph** below to retry detection."
                )
            else:
                st.info(
                    "No boundary was detected. You can accept the full original frame "
                    "without cropping (button below), retry detection with different "
                    "parameters, or start a manual inset box and drag its corners."
                )
                if st.button(
                    "Start manual inset box",
                    key=f"manual_start_{item_id}",
                    width="stretch",
                    help=(
                        "Places four corners at a 5% inset of the full frame so you can "
                        "drag them onto the photograph and accept a manual crop."
                    ),
                ):
                    _start_manual_crop(state, item, loaded, settings)
                    st.session_state.pop(f"rotation_{item_id}", None)
                    _set_notice(
                        "success",
                        "Manual inset box created. Drag the four corners or type pixel "
                        "coordinates, choose a rotation, then press Accept crop.",
                    )
                    st.rerun()
        else:
            if not is_duplicate:
                if rotation not in ROTATION_OPTIONS:
                    rotation = 0
                rotation = st.selectbox(
                    "Rotation after perspective correction",
                    options=list(ROTATION_OPTIONS),
                    index=list(ROTATION_OPTIONS).index(rotation),
                    format_func=lambda value: ROTATION_LABELS[int(value)],
                    key=f"rotation_{item_id}",
                )
            corners_json = json.dumps(corners, separators=(",", ":"))
            try:
                native_w, native_h = crop_dimensions(
                    np.asarray(corners, dtype=np.float32)
                )
                final_w, final_h = (
                    (native_h, native_w)
                    if int(rotation) in (90, 270)
                    else (native_w, native_h)
                )
                preview_rgb = _crop_preview(
                    str(source), mtime_ns, corners_json, int(rotation)
                )
                st.image(preview_rgb, width=PREVIEW_WIDTH_PX)
                st.caption(
                    f"Native crop {native_w}×{native_h}px · rotation {int(rotation)}° · "
                    f"delivered crop {final_w}×{final_h}px"
                )
                if stack_info.get("used") and not is_duplicate:
                    st.caption(
                        "Manual acceptance saves this native perspective-corrected crop "
                        "and does not re-apply burst stacking."
                    )
                if not is_duplicate and float(settings.output_sharpen_amount) > 0.0:
                    st.caption(
                        f"Output sharpening is applied on save: amount "
                        f"{float(settings.output_sharpen_amount):.2f}, radius "
                        f"{float(settings.output_sharpen_radius):.1f}px, noise floor "
                        f"{float(settings.output_sharpen_threshold):.1f}. "
                        "This preview is not sharpened."
                    )
            except Exception as exc:
                st.error(f"Could not build crop preview: {exc}")

    if is_duplicate:
        st.write("")
        if st.button(
            "Restore as an independent photograph",
            key=f"restore_{item_id}",
            help=(
                "Only use this if the two frames are actually different photographs. "
                "Detection is re-run and the item returns to the review queue."
            ),
        ):
            try:
                background_bgr, warning = load_background_reference(settings, paths["base"])
                analysis = _restore_duplicate(
                    state, item, settings, background_bgr
                )
            except Exception as exc:
                st.error(f"Could not restore {item_id}: {exc}")
            else:
                st.session_state.pop(f"rotation_{item_id}", None)
                detail = f" Confidence {analysis.detection.confidence:.2f}." if analysis.detection.success else ""
                if warning:
                    detail += f" {warning}"
                _set_notice("success", f"Restored {item_id} as an independent item.{detail}")
                _advance_to_next(option_ids, item_id)
                st.rerun()
        return

    # ---- Manual corner adjustment ------------------------------------------------
    st.write("")
    change_corners = False
    numeric_values: Optional[list[list[float]]] = None
    current_rev = _corners_revision(item)
    reset_nonce = int(st.session_state.get("corner_widget_nonce", 0))

    with st.expander(
        "Adjust corners manually",
        expanded=(status == NEEDS_REVIEW),
    ):
        st.caption(
            "Drag a coloured corner handle, or type exact pixel coordinates. "
            "Corner order is TL → TR → BR → BL in the original image."
        )
        if corners is not None and _corner_editor is not None:
            component_value = _corner_editor(
                image=_raw_preview_data_url(str(source), mtime_ns),
                orig_width=int(loaded.width),
                orig_height=int(loaded.height),
                corners=corners,
                revision=current_rev,
                disabled=False,
                key=f"corner_editor_{item_id}",
                default=None,
            )
            if (
                isinstance(component_value, dict)
                and str(component_value.get("revision")) == current_rev
                and isinstance(component_value.get("corners"), list)
            ):
                incoming = component_value["corners"]
                if incoming != corners:
                    try:
                        ordered = _normalise_manual_corners(
                            incoming, loaded.width, loaded.height
                        )
                    except ValueError as exc:
                        _set_notice("warning", f"Corner change ignored: {exc}")
                        st.rerun()
                    else:
                        _apply_corners_to_item(item, ordered, loaded, settings)
                        _persist(state, QUEUE_PATH)
                        _set_notice(
                            "success",
                            "Corners updated. The new crop is shown above.",
                        )
                        st.rerun()
        elif corners is None:
            st.caption(
                "The draggable editor appears once a boundary exists. "
                "Retry detection first, then drag the handles."
            )

        if corners is not None:
            numeric_columns = st.columns(4)
            numeric_values = []
            labels = ("TL", "TR", "BR", "BL")
            for index, label in enumerate(labels):
                with numeric_columns[index]:
                    x_value = st.number_input(
                        f"{label} X",
                        min_value=0.0,
                        max_value=float(loaded.width - 1),
                        value=float(corners[index][0]),
                        step=1.0,
                        format="%.2f",
                        key=(
                            f"num_{item_id}_{current_rev}_{reset_nonce}_{index}_x"
                        ),
                    )
                    y_value = st.number_input(
                        f"{label} Y",
                        min_value=0.0,
                        max_value=float(loaded.height - 1),
                        value=float(corners[index][1]),
                        step=1.0,
                        format="%.2f",
                        key=(
                            f"num_{item_id}_{current_rev}_{reset_nonce}_{index}_y"
                        ),
                    )
                numeric_values.append([float(x_value), float(y_value)])
            if numeric_values is not None:
                change_corners = any(
                    abs(numeric_values[index][axis] - float(corners[index][axis])) > 0.006
                    for index in range(4)
                    for axis in range(2)
                )

    if change_corners and numeric_values is not None:
        try:
            ordered = _normalise_manual_corners(
                numeric_values, loaded.width, loaded.height
            )
        except ValueError as exc:
            st.session_state["corner_widget_nonce"] = reset_nonce + 1
            _set_notice("warning", f"Corner change ignored: {exc}")
            st.rerun()
        else:
            _apply_corners_to_item(item, ordered, loaded, settings)
            _persist(state, QUEUE_PATH)
            _set_notice("success", "Corners updated from pixel values.")
            st.rerun()

    # ---- Actions -----------------------------------------------------------------
    st.write("")
    action_columns = st.columns([1, 1, 2.0])
    accept_clicked = False
    accept_full_clicked = False
    reject_clicked = False
    with action_columns[0]:
        if corners is None:
            accept_full_clicked = st.button(
                "Accept full frame",
                type="primary",
                width="stretch",
                help=(
                    "Save the entire original image without cropping. Output sharpening "
                    "and JPEG quality 98 still apply; no perspective correction is done."
                ),
                key=f"accept_full_{item_id}",
            )
        else:
            accept_clicked = st.button(
                "Accept crop",
                type="primary",
                width="stretch",
                help=(
                    "Warp with the current four corners, apply the selected rotation, "
                    "and save a quality-98 JPEG with EXIF."
                ),
                key=f"accept_{item_id}",
            )
    with action_columns[1]:
        reject_clicked = st.button(
            "Reject image",
            width="stretch",
            key=f"reject_{item_id}",
        )
    with action_columns[2]:
        st.caption(
            f"Saves to `{item.get('output')}` · JPEG quality {settings.jpeg_quality}"
        )

    if reject_clicked:
        try:
            copy_path = _reject_item(state, item)
        except Exception as exc:
            st.error(f"Could not reject {item_id}: {exc}")
        else:
            st.session_state.pop(f"rotation_{item_id}", None)
            _set_notice(
                "success",
                f"Rejected {item_id}; copy preserved at {copy_path}. "
                "No input file was modified.",
            )
            _advance_to_next(option_ids, item_id)
            st.rerun()

    if accept_full_clicked:
        try:
            warning = _accept_full_frame(state, item, settings)
        except Exception as exc:
            st.error(f"Could not accept full frame for {item_id}: {exc}")
        else:
            message = (
                f"Accepted {item_id} as the full original frame and wrote "
                f"{item.get('output')}."
            )
            if warning:
                message += f" {warning}"
            _set_notice("success", message)
            _advance_to_next(option_ids, item_id)
            st.rerun()

    if accept_clicked and corners is not None:
        try:
            warning = _accept_crop(state, item, settings, int(rotation))
        except Exception as exc:
            st.error(f"Could not accept {item_id}: {exc}")
        else:
            message = f"Accepted {item_id} and wrote {item.get('output')}."
            if warning:
                message += f" {warning}"
            _set_notice("success", message)
            _advance_to_next(option_ids, item_id)
            st.rerun()

    # ---- Retry detection ---------------------------------------------------------
    if status != ERROR:
        with st.expander("Retry detection with different parameters", expanded=False):
            st.caption(
                "Changes apply only to this image. They do not modify config/settings.json."
            )
            slider_columns = st.columns(4)
            with slider_columns[0]:
                sensitivity = st.slider(
                    "Detection sensitivity",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(settings.detection_sensitivity),
                    step=0.05,
                    key=f"retry_sensitivity_{item_id}",
                    help="Higher values accept lower-contrast boundaries and more noise.",
                )
            with slider_columns[1]:
                area_max = max(0.50, float(settings.minimum_photo_area) + 0.01)
                min_area = st.slider(
                    "Minimum photo area",
                    min_value=0.02,
                    max_value=float(min(0.80, area_max)),
                    value=float(min(settings.minimum_photo_area, min(0.80, area_max))),
                    step=0.01,
                    key=f"retry_min_area_{item_id}",
                    help="Fraction of the full frame the photograph must cover.",
                )
            with slider_columns[2]:
                tolerance_max = float(max(0.25, settings.aspect_ratio_tolerance))
                tolerance_max = min(1.0, tolerance_max)
                aspect_tolerance = st.slider(
                    "Aspect-ratio tolerance",
                    min_value=0.02,
                    max_value=tolerance_max,
                    value=float(min(settings.aspect_ratio_tolerance, tolerance_max)),
                    step=0.01,
                    key=f"retry_aspect_tol_{item_id}",
                    help="Relative tolerance against the expected print ratios.",
                )
            with slider_columns[3]:
                minimum_confidence = st.slider(
                    "Minimum confidence",
                    min_value=0.30,
                    max_value=0.95,
                    value=float(min(max(settings.minimum_confidence, 0.30), 0.95)),
                    step=0.01,
                    key=f"retry_min_conf_{item_id}",
                    help="Below this value the item stays in manual review.",
                )
            uploaded_background = st.file_uploader(
                "Background reference override (optional)",
                type=["jpg", "jpeg", "png"],
                key=f"retry_background_{item_id}",
                help=(
                    "If omitted, the background reference configured in "
                    "config/settings.json is used when available."
                ),
            )
            if st.button(
                "Retry detection",
                key=f"retry_button_{item_id}",
                width="stretch",
            ):
                try:
                    override = settings.with_overrides(
                        detection_sensitivity=float(sensitivity),
                        minimum_photo_area=float(min_area),
                        aspect_ratio_tolerance=float(aspect_tolerance),
                        minimum_confidence=float(minimum_confidence),
                    )
                except ConfigError as exc:
                    st.error(f"Invalid retry parameters: {exc}")
                    return
                background_bgr: Optional[np.ndarray] = None
                background_warning: Optional[str] = None
                if uploaded_background is not None:
                    try:
                        background_bgr = load_image_bytes(
                            uploaded_background.getvalue(), uploaded_background.name
                        ).bgr
                    except Exception as exc:
                        st.error(f"Could not read the uploaded background reference: {exc}")
                        return
                else:
                    background_bgr, background_warning = load_background_reference(
                        settings, paths["base"]
                    )
                try:
                    analysis = _run_retry(state, item, background_bgr, override)
                except Exception as exc:
                    st.error(f"Detection retry failed for {item_id}: {exc}")
                else:
                    st.session_state.pop(f"rotation_{item_id}", None)
                    if analysis.detection.success:
                        if analysis.quality.passed:
                            message = (
                                f"Detection retry found a clean crop for {item_id} "
                                f"(confidence {analysis.detection.confidence:.2f}). "
                                "Inspect it and press Accept crop."
                            )
                        else:
                            message = (
                                f"Detection retry finished for {item_id} with flags: "
                                f"{_format_flag_list(list(analysis.quality.flags))}."
                            )
                    else:
                        message = (
                            f"Detection retry still found no boundary for {item_id} "
                            f"({_format_flag_list(list(analysis.detection.flags))})."
                        )
                    if background_warning:
                        message += f" {background_warning}"
                    _set_notice("success" if analysis.detection.success and analysis.quality.passed else "warning", message)
                    st.rerun()

    with st.expander("Technical diagnostics", expanded=False):
        st.json(
            {
                "detection": {
                    "flags": detection.get("flags"),
                    "confidence": detection.get("confidence"),
                    "method": detection.get("method"),
                    "aspect_ratio": detection.get("aspect_ratio"),
                    "aspect_error": detection.get("aspect_error"),
                    "area_fraction": detection.get("area_fraction"),
                    "diagnostics": detection.get("diagnostics"),
                },
                "quality": quality,
                "orientation": orientation,
                "stack": stack_info,
                "sharpening": item.get("sharpen_info") or {},
                "state": {
                    "status": status,
                    "reasons": reasons,
                    "manual": item.get("manual"),
                    "duplicate_of": item.get("duplicate_of"),
                    "duplicate_similarity": item.get("duplicate_similarity"),
                    "capture_time": item.get("capture_time"),
                },
            }
        )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def main() -> None:
    st.markdown(
        """
        <style>
          .block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1500px; }
          div[data-testid="stMetricValue"] { font-size: 1.35rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    state = load_state(QUEUE_PATH)
    if state is None:
        st.title("PhotoLift Review")
        st.error(f"No review queue was found at `{QUEUE_PATH}`.")
        st.markdown(
            "Run a batch first from the project root:\n\n"
            "```bash\n.venv/bin/python -m scanner.processor --input input --output output\n```\n\n"
            "Then reload this page. To point the app at a queue elsewhere, set "
            "`PHOTO_SCANNER_QUEUE=/path/to/queue.json` before starting Streamlit."
        )
        st.stop()

    paths = _paths(state)
    settings = _state_settings(state)
    items: list[dict[str, Any]] = [item for item in state.get("items", []) if isinstance(item, dict)]

    st.sidebar.title("PhotoLift")
    st.sidebar.caption("Manual review queue")
    needs_count = _count_status(state, "needs")
    default_filter = "needs" if needs_count > 0 else "photos"
    filter_key = st.sidebar.radio(
        "Show",
        options=list(FILTERS.keys()),
        index=list(FILTERS.keys()).index(default_filter),
        format_func=lambda key: f"{FILTERS[key]} ({_count_status(state, key)})",
        key="queue_filter",
    )
    filtered = [item for item in items if _matches_filter(item, filter_key)]
    st.sidebar.caption(f"Queue: `{QUEUE_PATH}`")

    _sidebar_cleanup(state)

    st.sidebar.divider()
    report_path = paths["report"]
    if report_path.is_file():
        st.sidebar.download_button(
            "Download processing report (CSV)",
            data=report_path.read_bytes(),
            file_name=report_path.name,
            mime="text/csv",
            key="download_report",
            width="stretch",
        )
    else:
        st.sidebar.caption("Processing report not generated yet.")
    with st.sidebar.expander("Workspace", expanded=False):
        st.write(f"Base: `{paths['base']}`")
        st.write(f"Input: `{paths['input']}`")
        st.write(f"Output: `{paths['output']}`")
        st.write(f"Rejected copies: `{paths['rejected']}`")
        st.write(f"Review: `{paths['review']}`")
        st.write(f"Debug: `{paths['debug']}`")
        st.write(
            f"Stacking: {'on' if settings.stack_burst_pairs else 'off'} · "
            f"output scale {settings.stack_output_scale:g}×"
        )
        st.write(f"Auto-orient: {'on' if settings.auto_orient else 'off'}")

    st.title("PhotoLift Review")

    if not items:
        st.info("The queue is empty. Run the batch processor with some images first.")
        st.stop()

    if not filtered:
        st.success("Nothing to show in this view.")
        if filter_key == "needs":
            st.caption(
                "No images are waiting in the review queue. Switch the sidebar filter to "
                "**All photographs** to inspect every crop, including auto-exported ones."
            )
        st.stop()

    option_ids = [str(item["id"]) for item in filtered]
    pending_selection = st.session_state.pop(_PENDING_SELECTION_KEY, None)
    if pending_selection in option_ids:
        st.session_state["selected_id"] = pending_selection
    elif st.session_state.get("selected_id") not in option_ids:
        st.session_state["selected_id"] = option_ids[0]
    selected_id = st.sidebar.selectbox(
        "Image",
        options=option_ids,
        format_func=lambda item_id: f"{STATUS_LABELS.get(next((str(i.get('status')) for i in items if str(i.get('id')) == item_id), ''), '')}  ·  {item_id}",
        key="selected_id",
    )
    selected_index = option_ids.index(str(selected_id))
    previous_target = option_ids[selected_index - 1] if selected_index > 0 else None
    next_target = (
        option_ids[selected_index + 1] if selected_index + 1 < len(option_ids) else None
    )
    nav_previous, nav_next = st.sidebar.columns(2)
    nav_previous.button(
        "← Previous",
        key="nav_previous",
        width="stretch",
        disabled=previous_target is None,
        on_click=_queue_selection,
        args=(previous_target,),
    )
    nav_next.button(
        "Next →",
        key="nav_next",
        width="stretch",
        disabled=next_target is None,
        on_click=_queue_selection,
        args=(next_target,),
    )
    st.sidebar.caption(
        f"Showing {selected_index + 1} of {len(option_ids)} in this view. "
        "Accept/Reject advance to the next image."
    )

    _show_notice()

    item = next((entry for entry in items if str(entry.get("id")) == str(selected_id)), None)
    if item is None:
        st.error("The selected queue item could not be loaded. Reload the page.")
        st.stop()

    _render_item(state, item, settings, option_ids)


if __name__ == "__main__":
    main()

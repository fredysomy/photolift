"""Review-queue persistence, path helpers, and CSV processing reports."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from .models import STATUS_LABELS

REPORT_COLUMNS = [
    "id",
    "filename",
    "status",
    "status_label",
    "reasons",
    "confidence",
    "detection_method",
    "aspect_ratio",
    "area_fraction",
    "sharpness",
    "composite_score",
    "glare_fraction",
    "crop_width",
    "crop_height",
    "rotation_cw",
    "orientation_suggestion_cw",
    "orientation_source",
    "orientation_confirmed",
    "orientation_confidence",
    "sharpen_applied",
    "sharpen_amount",
    "sharpen_radius",
    "sharpen_threshold",
    "stacked",
    "stack_frames",
    "stack_correlation",
    "stack_output_scale",
    "duplicate_of",
    "duplicate_similarity",
    "used_for_stack",
    "manual",
    "output_path",
    "source_path",
    "capture_time",
    "message",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def flatten_id(item_id: str) -> str:
    """Turn a relative queue id into a filesystem-safe, collision-free stem."""

    flattened = item_id.replace("\\", "/").replace("/", "__")
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in flattened)


def preview_filename(item_id: str) -> str:
    """Stable preview JPEG name for a queue item."""

    return f"{flatten_id(item_id)}.preview.jpg"


def debug_filename(item_id: str) -> str:
    """Stable debug-overlay JPEG name for a queue item."""

    return f"{flatten_id(item_id)}.debug.jpg"


def rel_path(path: Path | str, base_dir: Path | str) -> str:
    """Store a path relative to the workspace when possible."""

    target = Path(path).resolve()
    base = Path(base_dir).resolve()
    try:
        return target.relative_to(base).as_posix()
    except ValueError:
        return str(target)


def resolve_path(stored: Path | str, base_dir: Path | str) -> Path:
    candidate = Path(stored).expanduser()
    if candidate.is_absolute():
        return candidate
    return Path(base_dir) / candidate


def load_state(queue_path: Path | str) -> Optional[dict[str, Any]]:
    path = Path(queue_path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return None
    return data


def save_state(queue_path: Path | str, state: dict[str, Any]) -> None:
    """Atomically write queue JSON so the review app never reads partial state."""

    path = Path(queue_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(state)
    payload["updated_at"] = utc_now_iso()
    payload["summary"] = summarize_items(payload.get("items", []))
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def state_summary(items: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(item.get("status", "")) for item in items)
    return dict(sorted(counts.items()))


def summarize_items(items: Iterable[dict[str, Any]]) -> dict[str, int]:
    item_list = list(items)
    summary = state_summary(item_list)
    summary["total"] = len(item_list)
    summary["stacked"] = sum(
        1 for item in item_list if bool((item.get("stack_info") or {}).get("used"))
    )
    return summary


def _format_reasons(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "; ".join(str(part) for part in value)
    return str(value)


def report_row(item: dict[str, Any]) -> dict[str, Any]:
    detection = item.get("detection") or {}
    quality = item.get("quality") or {}
    orientation = item.get("orientation") or {}
    sharpen = item.get("sharpen_info") or {}
    stack_info = item.get("stack_info") or {}
    status = str(item.get("status", ""))
    return {
        "id": item.get("id", ""),
        "filename": item.get("filename", ""),
        "status": status,
        "status_label": STATUS_LABELS.get(status, status),
        "reasons": _format_reasons(item.get("reasons")),
        "confidence": detection.get("confidence", ""),
        "detection_method": detection.get("method") or "",
        "aspect_ratio": detection.get("aspect_ratio")
        if detection.get("aspect_ratio") is not None
        else "",
        "area_fraction": detection.get("area_fraction")
        if detection.get("area_fraction") is not None
        else "",
        "sharpness": quality.get("sharpness", ""),
        "composite_score": quality.get("composite_score", ""),
        "glare_fraction": quality.get("glare_fraction", ""),
        "crop_width": item.get("crop_width") or "",
        "crop_height": item.get("crop_height") or "",
        "rotation_cw": item.get("rotation", ""),
        "orientation_suggestion_cw": orientation.get("rotation_cw", ""),
        "orientation_source": orientation.get("source", ""),
        "orientation_confirmed": bool(orientation.get("confirmed")),
        "orientation_confidence": orientation.get("confidence", ""),
        "sharpen_applied": bool(sharpen.get("applied")),
        "sharpen_amount": sharpen.get("amount", ""),
        "sharpen_radius": sharpen.get("radius", ""),
        "sharpen_threshold": sharpen.get("threshold", ""),
        "stacked": bool(stack_info.get("used")),
        "stack_frames": stack_info.get("frames", 1 if stack_info else ""),
        "stack_correlation": stack_info.get("ecc_correlation", ""),
        "stack_output_scale": stack_info.get("output_scale", ""),
        "duplicate_of": item.get("duplicate_of") or "",
        "duplicate_similarity": item.get("duplicate_similarity")
        if item.get("duplicate_similarity") is not None
        else "",
        "used_for_stack": bool(item.get("used_for_stack")),
        "manual": bool(item.get("manual")),
        "output_path": item.get("output") or "",
        "source_path": item.get("source") or "",
        "capture_time": item.get("capture_time") or "",
        "message": item.get("message") or "",
    }


def write_processing_report(
    report_path: Path | str, items: Iterable[dict[str, Any]]
) -> Path:
    """Write the CSV report atomically, one row per input image."""

    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for item in items:
            writer.writerow(report_row(item))
    os.replace(temporary, path)
    return path

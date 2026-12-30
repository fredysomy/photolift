"""Conservative output sharpening and a utility for existing outputs.

Sharpening is applied only to the luminance channel after all geometry and
stacking work, using a small unsharp mask with coring so sensor noise is not
amplified. Quality checks always run on the unsharpened crop, so sharpening
cannot hide a blurry source.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from .config import Settings


def sharpen_photograph(image_bgr: np.ndarray, settings: Settings) -> np.ndarray:
    """Apply a gentle luminance unsharp mask with noise coring."""

    amount = float(getattr(settings, "output_sharpen_amount", 0.0))
    radius = float(getattr(settings, "output_sharpen_radius", 2.0))
    threshold = float(getattr(settings, "output_sharpen_threshold", 1.5))
    if image_bgr is None or image_bgr.size == 0 or amount <= 0.0:
        return image_bgr
    if radius <= 0.0:
        radius = 0.3

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0]
    blurred = cv2.GaussianBlur(lightness, (0, 0), sigmaX=radius)
    detail = lightness - blurred
    if threshold > 0.0:
        detail = np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0.0)
    lab[:, :, 0] = np.clip(lightness + amount * detail, 0.0, 255.0)
    result = cv2.cvtColor(
        np.clip(lab + 0.5, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR
    )
    return result


def sharpen_info(settings: Settings, *, applied: bool) -> dict[str, Any]:
    return {
        "applied": bool(applied),
        "amount": round(float(settings.output_sharpen_amount), 3),
        "radius": round(float(settings.output_sharpen_radius), 3),
        "threshold": round(float(settings.output_sharpen_threshold), 3),
    }


def sharpen_existing_queue(
    queue_path: Path | str,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, list[str]]:
    """Apply the current sharpening settings once to existing final outputs."""

    from .image_io import load_image, save_jpeg_with_exif
    from .models import EXPORTED, MANUALLY_ACCEPTED
    from .state import (
        load_state,
        resolve_path,
        save_state,
        utc_now_iso,
        write_processing_report,
    )

    path = Path(queue_path)
    state = load_state(path)
    if state is None:
        raise FileNotFoundError(f"Queue not found or invalid: {path}")
    if dry_run:
        state = copy.deepcopy(state)
    paths = state.get("paths") or {}
    base = Path(paths.get("base_dir") or Path.cwd()).expanduser().resolve()
    report_path = resolve_path(paths.get("report", "output/processing_report.csv"), base)
    try:
        settings = Settings.from_dict(state.get("settings") or {})
    except Exception:
        settings = Settings().validated()
    amount = float(settings.output_sharpen_amount)
    summary: dict[str, list[str]] = {
        "sharpened": [],
        "already_sharpened": [],
        "skipped_zero_amount": [],
        "missing_output": [],
    }
    if amount <= 0.0 and not force:
        summary["skipped_zero_amount"] = [
            str(item.get("id"))
            for item in state.get("items", [])
            if item.get("status") in {EXPORTED, MANUALLY_ACCEPTED}
        ]
        return summary

    for item in state.get("items", []):
        if item.get("status") not in {EXPORTED, MANUALLY_ACCEPTED}:
            continue
        item_id = str(item.get("id"))
        output_value = item.get("output")
        if not output_value:
            summary["missing_output"].append(item_id)
            continue
        output_path = resolve_path(output_value, base)
        if not output_path.is_file():
            summary["missing_output"].append(item_id)
            continue
        marker = item.get("sharpen_info") or {}
        already = (
            bool(marker.get("applied"))
            and abs(float(marker.get("amount", -1.0)) - amount) < 1e-6
            and abs(float(marker.get("radius", -1.0)) - float(settings.output_sharpen_radius)) < 1e-6
            and abs(float(marker.get("threshold", -1.0)) - float(settings.output_sharpen_threshold)) < 1e-6
        )
        if already and not force:
            summary["already_sharpened"].append(item_id)
            continue
        loaded = load_image(output_path)
        sharpened = sharpen_photograph(loaded.bgr, settings)
        if not dry_run:
            save_jpeg_with_exif(
                output_path, sharpened, loaded.exif, quality=settings.jpeg_quality
            )
        item["sharpen_info"] = sharpen_info(settings, applied=True)
        item["updated_at"] = utc_now_iso()
        summary["sharpened"].append(item_id)

    if not dry_run:
        save_state(path, state)
        write_processing_report(report_path, state.get("items", []))
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scanner.enhance",
        description=(
            "Apply the configured output sharpening once to existing final outputs. "
            "Input originals are never modified."
        ),
    )
    parser.add_argument("--queue", default="review/queue.json", help="Path to review/queue.json")
    parser.add_argument("--dry-run", action="store_true", help="Report what would change")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-apply even if an output already carries the same sharpening marker",
    )
    args = parser.parse_args(argv)
    try:
        summary = sharpen_existing_queue(args.queue, dry_run=args.dry_run, force=args.force)
    except Exception as exc:
        print(f"Sharpening failed: {exc}", file=sys.stderr)
        return 1
    label = "Planned" if args.dry_run else "Applied"
    print(f"{label} output sharpening for queue: {args.queue}")
    for key in ("sharpened", "already_sharpened", "skipped_zero_amount", "missing_output"):
        print(f"  {key.replace('_', ' ')}: {len(summary[key])}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

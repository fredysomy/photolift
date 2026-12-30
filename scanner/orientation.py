"""Automatic upright-orientation detection for cropped photographs.

Primary backend is Apple's on-device Vision framework through a small compiled
Swift helper (macOS only, no network access):

* face ``roll`` from ``VNDetectFaceRectanglesRequest`` gives a strong 0/90/180/270
  vote for photographs containing people;
* the vector from each detected person box's centre to the associated face
  adds an independent body-direction vote and resolves some tilted-face cases;
* when people cues are missing or ambiguous, horizontal text observations from
  ``VNRecognizeTextRequest`` at four rotations are used as a fallback.

If neither cue is decisive the image is *not* guessed: it is marked
``orientation_uncertain`` and routed to manual review. On systems without
macOS/Swift, or when auto-orientation is disabled, orientation checking is
skipped without blocking exports.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import cv2

from .config import Settings

_VISION_SOURCE = Path(__file__).resolve().with_name("vision_orientation.swift")
_ROTATIONS = (0, 90, 180, 270)

_MIN_PEOPLE_WEIGHT = 0.55
_MIN_PEOPLE_SUPPORT = 0.66
_MIN_OCR_SCORE = 1.5
_MIN_OCR_CHARS = 6
_OCR_DOMINANCE = 2.0


@dataclass(frozen=True)
class OrientationResult:
    """Result of automatic upright-orientation analysis."""

    available: bool
    checked: bool
    confirmed: bool
    uncertain: bool
    rotation_cw: int
    source: str
    confidence: float = 0.0
    evidence: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def suggested_rotation(self) -> int:
        return int(self.rotation_cw) % 360 if self.confirmed else 0

    def to_state(self) -> dict[str, Any]:
        return {
            "available": bool(self.available),
            "checked": bool(self.checked),
            "confirmed": bool(self.confirmed),
            "uncertain": bool(self.uncertain),
            "rotation_cw": int(self.rotation_cw) % 360,
            "source": self.source,
            "confidence": round(float(self.confidence), 4),
            "evidence": self.evidence,
            "details": self.details,
        }


@dataclass
class PeopleAssessment:
    confirmed: bool
    rotation_cw: int
    weight: float
    support: float
    votes: dict[int, float]
    face_votes: dict[int, float]
    body_votes: dict[int, float]
    face_count: int
    human_count: int
    evidence: str


@dataclass
class OcrAssessment:
    confirmed: bool
    rotation_cw: int
    confidence: float
    scores: dict[int, float]
    chars: dict[int, int]
    evidence: str


def disabled_result() -> OrientationResult:
    return OrientationResult(
        available=True,
        checked=False,
        confirmed=True,
        uncertain=False,
        rotation_cw=0,
        source="disabled",
        confidence=0.0,
        evidence="Auto-orientation is disabled in settings",
    )


def _unavailable_result(reason: str) -> OrientationResult:
    return OrientationResult(
        available=False,
        checked=False,
        confirmed=False,
        uncertain=False,
        rotation_cw=0,
        source="unavailable",
        confidence=0.0,
        evidence=reason,
    )


def _uncertain_result(
    evidence: str,
    *,
    source: str = "inconclusive",
    confidence: float = 0.0,
    details: Optional[dict[str, Any]] = None,
) -> OrientationResult:
    return OrientationResult(
        available=True,
        checked=True,
        confirmed=False,
        uncertain=True,
        rotation_cw=0,
        source=source,
        confidence=float(confidence),
        evidence=evidence,
        details=details or {},
    )


def _round_to_quarter_cw(degrees: float) -> int:
    """Round an angle in degrees to the nearest clockwise quarter turn."""

    return int(math.floor(float(degrees) / 90.0 + 0.5) * 90) % 360


def correction_from_face_roll(roll_radians: float) -> int:
    """Map Vision's face roll to the clockwise rotation needed to upright it."""

    return _round_to_quarter_cw(math.degrees(float(roll_radians)))


def correction_from_body_vector(dx: float, dy_top_left: float) -> int:
    """Map a body-centre -> face-centre vector (image coords, y down) to rotation."""

    current_angle = math.degrees(math.atan2(dy_top_left, dx))
    return _round_to_quarter_cw(-90.0 - current_angle)


def _clamped_confidence(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(max(number, 0.0), 1.0)


def _rounded_votes(votes: dict[int, float]) -> dict[int, float]:
    return {int(key): round(float(value), 4) for key, value in sorted(votes.items())}


def evaluate_people(payload: dict[str, Any]) -> PeopleAssessment:
    """Combine face-roll votes and body/face-direction votes."""

    faces = [face for face in (payload.get("faces") or []) if isinstance(face, dict)]
    humans = [human for human in (payload.get("humans") or []) if isinstance(human, dict)]
    votes: dict[int, float] = defaultdict(float)
    face_votes: dict[int, float] = defaultdict(float)
    body_votes: dict[int, float] = defaultdict(float)

    valid_faces: list[dict[str, Any]] = []
    for face in faces:
        confidence = _clamped_confidence(face.get("conf"))
        if confidence < 0.30:
            continue
        valid_faces.append(face)
        roll = face.get("roll")
        if roll is None:
            continue
        correction = correction_from_face_roll(float(roll))
        weight = confidence
        votes[correction] += weight
        face_votes[correction] += weight

    # Body-centre -> face-centre direction: upright people have their face above
    # the body centre, sideways people have the face to one side, etc.
    for human in humans:
        human_conf = _clamped_confidence(human.get("conf"))
        if human_conf < 0.30:
            continue
        hx0 = float(human.get("x", 0.0))
        hy0_vision = float(human.get("y", 0.0))
        hw = float(human.get("w", 0.0))
        hh = float(human.get("h", 0.0))
        hx1 = hx0 + hw
        hy0_top = 1.0 - (hy0_vision + hh)
        hy1_top = 1.0 - hy0_vision
        hcx = hx0 + hw / 2.0
        hcy_top = 1.0 - (hy0_vision + hh / 2.0)
        for face in valid_faces:
            fx = float(face.get("x", 0.0)) + float(face.get("w", 0.0)) / 2.0
            fy_top = 1.0 - (float(face.get("y", 0.0)) + float(face.get("h", 0.0)) / 2.0)
            if not (hx0 - 0.03 <= fx <= hx1 + 0.03 and hy0_top - 0.08 <= fy_top <= hy1_top + 0.08):
                continue
            dx = fx - hcx
            dy = fy_top - hcy_top
            magnitude = math.hypot(dx, dy)
            if magnitude < 0.035:
                continue
            largest = max(abs(dx), abs(dy))
            clarity = abs(abs(dx) - abs(dy)) / largest if largest > 1e-9 else 0.0
            if clarity < 0.30:
                continue
            correction = correction_from_body_vector(dx, dy)
            weight = _clamped_confidence(face.get("conf")) * human_conf * clarity
            votes[correction] += weight
            body_votes[correction] += weight

    total = float(sum(votes.values()))
    face_count = len(valid_faces)
    human_count = len(humans)
    if total <= 0.0:
        return PeopleAssessment(
            confirmed=False,
            rotation_cw=0,
            weight=0.0,
            support=0.0,
            votes={},
            face_votes={},
            body_votes={},
            face_count=face_count,
            human_count=human_count,
            evidence=f"No usable face/body orientation cue ({face_count} face(s), {human_count} person box(es))",
        )

    ranked = sorted(votes.items(), key=lambda item: item[1], reverse=True)
    best_rotation, best_weight = ranked[0]
    support = best_weight / total
    confirmed = best_weight >= _MIN_PEOPLE_WEIGHT and support >= _MIN_PEOPLE_SUPPORT
    if confirmed:
        evidence = (
            f"{face_count} face(s) / {human_count} person box(es) indicate "
            f"{best_rotation}° clockwise ({support:.0%} support)"
        )
    else:
        distribution = ", ".join(
            f"{rotation}° {weight / total:.0%}" for rotation, weight in ranked[:3]
        )
        evidence = f"Face/body cues are mixed ({distribution})"
    return PeopleAssessment(
        confirmed=confirmed,
        rotation_cw=int(best_rotation) % 360 if confirmed else 0,
        weight=float(best_weight),
        support=float(support),
        votes=_rounded_votes(votes),
        face_votes=_rounded_votes(face_votes),
        body_votes=_rounded_votes(body_votes),
        face_count=face_count,
        human_count=human_count,
        evidence=evidence,
    )


def evaluate_ocr(payload: dict[str, Any]) -> OcrAssessment:
    """Score upright horizontal text observations for each rotation."""

    scores: dict[int, float] = {rotation: 0.0 for rotation in _ROTATIONS}
    chars: dict[int, int] = {rotation: 0 for rotation in _ROTATIONS}
    texts: dict[int, list[str]] = {rotation: [] for rotation in _ROTATIONS}

    for entry in payload.get("ocr") or []:
        if not isinstance(entry, dict):
            continue
        try:
            rotation = int(entry.get("rotation_cw", 0)) % 360
        except (TypeError, ValueError):
            continue
        if rotation not in scores:
            continue
        for observation in entry.get("observations") or []:
            if not isinstance(observation, dict):
                continue
            confidence = _clamped_confidence(observation.get("confidence"))
            text = str(observation.get("text") or "")
            char_count = len(text)
            if char_count < 2 or confidence < 0.35:
                continue
            try:
                box_w = float(observation.get("box_w", 0.0))
                box_h = float(observation.get("box_h", 0.0))
            except (TypeError, ValueError):
                continue
            # Only horizontal text lines are evidence of upright orientation.
            if box_h <= 0.0 or box_w < 1.25 * box_h:
                continue
            scores[rotation] += max(0.0, confidence - 0.25) * char_count
            chars[rotation] += char_count
            if len(texts[rotation]) < 3:
                texts[rotation].append(text)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_rotation, best_score = ranked[0]
    runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0
    best_chars = chars[best_rotation]
    confirmed = (
        best_score >= _MIN_OCR_SCORE
        and best_chars >= _MIN_OCR_CHARS
        and best_score >= _OCR_DOMINANCE * max(runner_up_score, 1e-9)
    )
    total = best_score + runner_up_score
    confidence = best_score / total if total > 0 else 0.0
    if confirmed:
        evidence = (
            f"Upright horizontal text indicates {best_rotation}° clockwise "
            f"(score {best_score:.1f} vs next {runner_up_score:.1f})"
        )
    elif best_score <= 0.0:
        evidence = "No horizontal text detected"
    else:
        evidence = (
            f"Text orientation is ambiguous (best {best_rotation}° score "
            f"{best_score:.1f}, next {runner_up_score:.1f})"
        )
    assessment = OcrAssessment(
        confirmed=confirmed,
        rotation_cw=int(best_rotation) % 360 if confirmed else 0,
        confidence=float(confidence),
        scores={rotation: round(value, 3) for rotation, value in scores.items()},
        chars=chars,
        evidence=evidence,
    )
    return assessment


# ---------------------------------------------------------------------------
# macOS Vision helper management
# ---------------------------------------------------------------------------


def _cache_directory() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "photolift"
    return Path.home() / ".cache" / "photolift"


@lru_cache(maxsize=1)
def _vision_binary() -> tuple[Optional[str], Optional[str]]:
    """Compile (once) and return the helper binary, or (None, reason)."""

    if sys.platform != "darwin":
        return None, "Auto-orientation needs macOS Vision; skipped on this platform"
    if not _VISION_SOURCE.is_file():
        return None, f"Vision helper source missing: {_VISION_SOURCE}"
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None, (
            "macOS Vision helper requires Xcode Command Line Tools "
            "(swiftc not found); auto-orientation skipped"
        )
    try:
        cache_dir = _cache_directory()
        cache_dir.mkdir(parents=True, exist_ok=True)
        binary = cache_dir / "vision_orientation"
        source_mtime = _VISION_SOURCE.stat().st_mtime_ns
        if binary.is_file() and binary.stat().st_mtime_ns >= source_mtime:
            return str(binary), None
        temporary = cache_dir / f".vision_orientation.{os.getpid()}.tmp"
        try:
            completed = subprocess.run(
                [swiftc, "-O", str(_VISION_SOURCE), "-o", str(temporary)],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if completed.returncode != 0 or not temporary.is_file():
                detail = (completed.stderr or completed.stdout or "").strip().splitlines()
                tail = detail[-1] if detail else f"exit {completed.returncode}"
                return None, f"Could not compile macOS Vision helper: {tail[:240]}"
            os.replace(temporary, binary)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        return str(binary), None
    except Exception as exc:
        return None, f"Could not prepare macOS Vision helper: {type(exc).__name__}: {exc}"


def _run_vision(binary: str, mode: str, path: Path, timeout: float = 60.0) -> dict[str, Any]:
    completed = subprocess.run(
        [binary, mode, str(path)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()[:240]
        raise RuntimeError(f"Vision helper failed ({completed.returncode}): {detail}")
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("Vision helper returned no output")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Vision helper returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Vision helper returned an unexpected payload")
    if payload.get("error"):
        raise RuntimeError(str(payload["error"]))
    return payload


def _people_summary(assessment: PeopleAssessment) -> dict[str, Any]:
    return {
        "confirmed": assessment.confirmed,
        "rotation_cw": assessment.rotation_cw,
        "weight": round(assessment.weight, 4),
        "support": round(assessment.support, 4),
        "votes": assessment.votes,
        "face_votes": assessment.face_votes,
        "body_votes": assessment.body_votes,
        "face_count": assessment.face_count,
        "human_count": assessment.human_count,
        "evidence": assessment.evidence,
    }


def _ocr_summary(assessment: OcrAssessment) -> dict[str, Any]:
    return {
        "confirmed": assessment.confirmed,
        "rotation_cw": assessment.rotation_cw,
        "confidence": round(assessment.confidence, 4),
        "scores": assessment.scores,
        "chars": assessment.chars,
        "evidence": assessment.evidence,
    }


def detect_orientation(
    crop_bgr: Any,
    settings: Settings,
) -> OrientationResult:
    """Detect the clockwise rotation that makes ``crop_bgr`` upright."""

    if not getattr(settings, "auto_orient", True):
        return disabled_result()
    binary, unavailable_reason = _vision_binary()
    if binary is None:
        return _unavailable_result(unavailable_reason or "Auto-orientation unavailable")
    if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
        return _uncertain_result("No crop pixels were available for orientation detection")

    ok, encoded = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        return _uncertain_result("Could not encode crop for orientation detection")
    with tempfile.TemporaryDirectory(prefix="photolift-orient-") as temporary_dir:
        temp_path = Path(temporary_dir) / "crop.jpg"
        temp_path.write_bytes(encoded.tobytes())
        try:
            people_payload = _run_vision(binary, "people", temp_path)
        except Exception as exc:
            return _uncertain_result(
                f"Orientation detection failed: {exc}", source="error"
            )
        people = evaluate_people(people_payload)
        people_summary = _people_summary(people)
        if people.confirmed:
            return OrientationResult(
                available=True,
                checked=True,
                confirmed=True,
                uncertain=False,
                rotation_cw=people.rotation_cw,
                source="faces",
                confidence=people.support,
                evidence=people.evidence,
                details={"people": people_summary},
            )
        try:
            ocr_payload = _run_vision(binary, "ocr", temp_path)
        except Exception as exc:
            return _uncertain_result(
                f"{people.evidence}; text fallback failed: {exc}",
                source="inconclusive",
                confidence=people.support,
                details={"people": people_summary},
            )
        ocr = evaluate_ocr(ocr_payload)
        details = {"people": people_summary, "ocr": _ocr_summary(ocr)}
        if ocr.confirmed:
            return OrientationResult(
                available=True,
                checked=True,
                confirmed=True,
                uncertain=False,
                rotation_cw=ocr.rotation_cw,
                source="text",
                confidence=ocr.confidence,
                evidence=ocr.evidence,
                details=details,
            )
        return _uncertain_result(
            f"{people.evidence}; {ocr.evidence}",
            source="inconclusive",
            confidence=max(people.support, ocr.confidence),
            details=details,
        )


# ---------------------------------------------------------------------------
# One-time correction of outputs from an existing queue
# ---------------------------------------------------------------------------


def reorient_existing_queue(
    queue_path: Path | str,
    *,
    dry_run: bool = False,
) -> dict[str, list[str]]:
    """Correct orientation of already-exported outputs in an existing queue.

    * Exported/manually accepted outputs that are confidently misoriented are
      rotated in place (JPEG 98, EXIF preserved).
    * Auto-exported outputs whose orientation is ambiguous are moved back to
      Needs review with an ``orientation_uncertain`` flag.
    * Manually accepted outputs are never moved back; when ambiguous they are
      left untouched and reported as ``uncertain_manual``.
    """

    # Imports are local to keep orientation.py usable as a light-weight module
    # and avoid import cycles with processor/app.
    from .image_io import load_image, save_jpeg_with_exif
    from .models import EXPORTED, MANUALLY_ACCEPTED, NEEDS_REVIEW
    from .perspective import apply_rotation
    from .state import (
        load_state,
        preview_filename,
        rel_path,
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
    preview_dir = resolve_path(paths.get("review_dir", "review"), base) / "previews"
    try:
        settings = Settings.from_dict(state.get("settings") or {})
    except Exception:
        settings = Settings().validated()
    forced_settings = settings.with_overrides(auto_orient=True)

    summary: dict[str, list[str]] = {
        "rotated": [],
        "already_upright": [],
        "moved_to_review": [],
        "uncertain_manual": [],
        "skipped_unavailable": [],
        "missing_output": [],
    }
    for item in state.get("items", []):
        status = str(item.get("status", ""))
        if status not in {EXPORTED, MANUALLY_ACCEPTED}:
            continue
        output_value = item.get("output")
        if not output_value:
            continue
        output_path = resolve_path(output_value, base)
        if not output_path.is_file():
            summary["missing_output"].append(str(item.get("id")))
            continue
        item_id = str(item.get("id"))
        try:
            loaded = load_image(output_path)
            result = detect_orientation(loaded.bgr, forced_settings)
        except Exception as exc:
            result = _uncertain_result(f"Orientation pass failed: {exc}", source="error")
            loaded = None  # type: ignore[assignment]

        if result.confirmed:
            correction = int(result.rotation_cw) % 360
            if correction != 0 and loaded is not None:
                rotated = apply_rotation(loaded.bgr, correction)
                if not dry_run:
                    save_jpeg_with_exif(
                        output_path, rotated, loaded.exif, settings.jpeg_quality
                    )
                item["crop_width"] = int(rotated.shape[1])
                item["crop_height"] = int(rotated.shape[0])
                item["rotation"] = (int(item.get("rotation") or 0) + correction) % 360
                item["orientation"] = result.to_state()
                stack_info = item.get("stack_info")
                if isinstance(stack_info, dict):
                    stack_info["auto_rotation_cw"] = correction
                item["updated_at"] = utc_now_iso()
                summary["rotated"].append(item_id)
            else:
                item["orientation"] = result.to_state()
                summary["already_upright"].append(item_id)
        elif result.uncertain:
            if status == EXPORTED:
                item["status"] = NEEDS_REVIEW
                reasons = list(item.get("reasons") or [])
                if "orientation_uncertain" not in reasons:
                    reasons.append("orientation_uncertain")
                item["reasons"] = reasons
                quality = item.setdefault("quality", {})
                q_flags = list(quality.get("flags") or [])
                if "orientation_uncertain" not in q_flags:
                    q_flags.append("orientation_uncertain")
                quality["flags"] = q_flags
                quality["passed"] = False
                item["orientation"] = result.to_state()
                item["rotation"] = 0
                item["stack_info"] = {
                    "used": False,
                    "frames": 1,
                    "reason": "orientation_uncertain",
                }
                if loaded is not None:
                    preview_path = preview_dir / preview_filename(item_id)
                    if not dry_run:
                        save_jpeg_with_exif(
                            preview_path, loaded.bgr, loaded.exif, quality=90
                        )
                        try:
                            output_path.unlink()
                        except OSError:
                            pass
                    item["preview"] = rel_path(preview_path, base)
                item["updated_at"] = utc_now_iso()
                summary["moved_to_review"].append(item_id)
            else:
                item["orientation"] = result.to_state()
                summary["uncertain_manual"].append(item_id)
        else:
            summary["skipped_unavailable"].append(item_id)

    if not dry_run:
        save_state(path, state)
        write_processing_report(report_path, state.get("items", []))
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m scanner.orientation",
        description=(
            "Auto-orient outputs that already exist in a processing queue. "
            "Input originals are never modified."
        ),
    )
    parser.add_argument(
        "--queue",
        default="review/queue.json",
        help="Path to review/queue.json (default: review/queue.json)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Report planned changes without writing files"
    )
    args = parser.parse_args(argv)
    try:
        summary = reorient_existing_queue(args.queue, dry_run=args.dry_run)
    except Exception as exc:
        print(f"Auto-orient failed: {exc}", file=sys.stderr)
        return 1
    label = "Planned" if args.dry_run else "Applied"
    print(f"{label} auto-orientation for queue: {args.queue}")
    for key in (
        "rotated",
        "already_upright",
        "moved_to_review",
        "uncertain_manual",
        "skipped_unavailable",
        "missing_output",
    ):
        print(f"  {key.replace('_', ' ')}: {len(summary[key])}")
        if key in {"rotated", "moved_to_review", "uncertain_manual", "skipped_unavailable"}:
            for item_id in summary[key]:
                print(f"    - {item_id}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via CLI tests
    raise SystemExit(main())

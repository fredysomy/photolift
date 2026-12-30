from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import scanner.orientation as orientation
from scanner.config import Settings
from scanner.orientation import (
    OrientationResult,
    correction_from_body_vector,
    correction_from_face_roll,
    detect_orientation,
    evaluate_ocr,
    evaluate_people,
)


def _face(roll_degrees: float, confidence: float = 0.82, x: float = 0.4, y: float = 0.7) -> dict:
    return {
        "conf": confidence,
        "roll": math.radians(roll_degrees),
        "x": x,
        "y": y,
        "w": 0.08,
        "h": 0.11,
    }


def _human(confidence: float = 0.8, x: float = 0.3, y: float = 0.1, w: float = 0.25, h: float = 0.7) -> dict:
    return {"conf": confidence, "x": x, "y": y, "w": w, "h": h}


def test_face_roll_maps_to_clockwise_quarter_turn() -> None:
    assert correction_from_face_roll(0.0) == 0
    assert correction_from_face_roll(math.radians(81)) == 90
    assert correction_from_face_roll(math.radians(169)) == 180
    assert correction_from_face_roll(math.radians(-92)) == 270
    assert correction_from_face_roll(math.radians(-162)) == 180
    assert correction_from_face_roll(math.radians(20)) == 0


def test_body_vector_maps_to_clockwise_quarter_turn() -> None:
    # Vector points from body centre to face centre in image coordinates (y down).
    assert correction_from_body_vector(0.0, -0.30) == 0  # face above body
    assert correction_from_body_vector(0.0, 0.30) == 180  # face below body
    assert correction_from_body_vector(0.30, 0.0) == 270  # face to the right
    assert correction_from_body_vector(-0.30, 0.0) == 90  # face to the left


def test_upright_people_votes_confirm_zero_rotation() -> None:
    payload = {
        # Human box top-left in image coords spans y=0.2..0.9; face y_top ~0.25.
        "faces": [_face(3.0, 0.85, x=0.4, y=0.70)],
        "humans": [_human(0.80)],
    }
    result = evaluate_people(payload)
    assert result.confirmed is True
    assert result.rotation_cw == 0
    assert result.votes[0] > result.votes.get(180, 0.0)
    assert result.support >= 0.95
    assert result.face_votes[0] > 0
    assert result.body_votes[0] > 0


def test_upside_down_people_votes_confirm_180_rotation() -> None:
    payload = {
        # Face is below the body centre and upside down.
        "faces": [_face(-177.0, 0.84, x=0.4, y=0.12)],
        "humans": [_human(0.82)],
    }
    result = evaluate_people(payload)
    assert result.confirmed is True
    assert result.rotation_cw == 180
    assert result.support >= 0.95


def test_sideways_cw_people_confirm_270_rotation() -> None:
    payload = {
        # Person lies sideways, head to the right: face x ~0.80, human centre x ~0.45.
        "faces": [_face(-91.0, 0.84, x=0.76, y=0.35)],
        "humans": [_human(0.82, x=0.10, y=0.35, w=0.70, h=0.20)],
    }
    result = evaluate_people(payload)
    assert result.confirmed is True
    assert result.rotation_cw == 270
    assert result.body_votes[270] > 0


def test_mixed_face_votes_do_not_guess() -> None:
    payload = {
        "faces": [_face(-83.0, 0.79), _face(-34.0, 0.77, y=0.68)],
        "humans": [],
    }
    result = evaluate_people(payload)
    assert result.confirmed is False
    assert result.rotation_cw == 0
    assert 0.4 < result.support < 0.66
    assert "mixed" in result.evidence.lower()


def test_no_people_payload_is_not_confirmed() -> None:
    result = evaluate_people({"faces": [], "humans": []})
    assert result.confirmed is False
    assert result.votes == {}
    assert "no usable" in result.evidence.lower()


def test_ocr_prefers_upright_horizontal_text() -> None:
    payload = {
        "ocr": [
            {
                "rotation_cw": 0,
                "observations": [
                    {"text": "ARCHIVE 1984", "confidence": 0.95, "chars": 12, "box_w": 0.35, "box_h": 0.04},
                    {"text": "FAMILY", "confidence": 0.90, "chars": 6, "box_w": 0.18, "box_h": 0.04},
                ],
            },
            {
                "rotation_cw": 90,
                "observations": [
                    {"text": "ARCHIVE 1984", "confidence": 0.95, "chars": 12, "box_w": 0.04, "box_h": 0.35},
                ],
            },
            {"rotation_cw": 180, "observations": []},
            {"rotation_cw": 270, "observations": []},
        ]
    }
    result = evaluate_ocr(payload)
    assert result.confirmed is True
    assert result.rotation_cw == 0
    assert result.scores[0] > 10.0
    assert result.scores[90] == 0.0


def test_ocr_tie_between_upright_and_upside_down_is_ambiguous() -> None:
    observation = {"text": "SAME TEXT", "confidence": 0.95, "chars": 9, "box_w": 0.3, "box_h": 0.04}
    payload = {
        "ocr": [
            {"rotation_cw": 0, "observations": [observation]},
            {"rotation_cw": 90, "observations": []},
            {"rotation_cw": 180, "observations": [observation]},
            {"rotation_cw": 270, "observations": []},
        ]
    }
    result = evaluate_ocr(payload)
    assert result.confirmed is False
    assert result.rotation_cw == 0
    assert "ambiguous" in result.evidence.lower()


def test_disabled_auto_orientation_does_not_block() -> None:
    crop = np.full((80, 120, 3), 120, dtype=np.uint8)
    result = detect_orientation(crop, Settings(auto_orient=False))
    assert result.source == "disabled"
    assert result.confirmed is True
    assert result.uncertain is False
    assert result.rotation_cw == 0


def test_unavailable_backend_is_non_blocking(monkeypatch) -> None:
    monkeypatch.setattr(orientation, "_vision_binary", lambda: (None, "no backend"))
    crop = np.full((80, 120, 3), 120, dtype=np.uint8)
    result = detect_orientation(crop, Settings(auto_orient=True))
    assert result.available is False
    assert result.uncertain is False
    assert result.rotation_cw == 0
    assert "no backend" in result.evidence


def test_detect_orientation_uses_people_backend(monkeypatch) -> None:
    monkeypatch.setattr(orientation, "_vision_binary", lambda: ("fake-vision", None))
    calls: list[str] = []

    def fake_run_vision(binary: str, mode: str, path: Path, timeout: float = 60.0) -> dict:
        calls.append(mode)
        assert path.is_file()
        if mode == "people":
            return {
                "file": path.name,
                "faces": [_face(92.0)],
                "humans": [],
            }
        raise AssertionError("OCR should not run when people cues confirm orientation")

    monkeypatch.setattr(orientation, "_run_vision", fake_run_vision)
    crop = np.full((100, 160, 3), 120, dtype=np.uint8)
    result = detect_orientation(crop, Settings(auto_orient=True))
    assert calls == ["people"]
    assert result.confirmed is True
    assert result.rotation_cw == 90
    assert result.source == "faces"
    assert result.uncertain is False
    assert result.details["people"]["face_count"] == 1


def test_detect_orientation_uses_text_fallback_then_uncertain(monkeypatch) -> None:
    monkeypatch.setattr(orientation, "_vision_binary", lambda: ("fake-vision", None))
    modes: list[str] = []

    def fake_ocr_confirm(binary: str, mode: str, path: Path, timeout: float = 60.0) -> dict:
        modes.append(mode)
        if mode == "people":
            return {"file": path.name, "faces": [], "humans": []}
        return {
            "file": path.name,
            "ocr": [
                {
                    "rotation_cw": 0,
                    "observations": [
                        {"text": "HAPPY BIRTHDAY", "confidence": 0.93, "chars": 14, "box_w": 0.4, "box_h": 0.04}
                    ],
                },
                {"rotation_cw": 90, "observations": []},
                {"rotation_cw": 180, "observations": []},
                {"rotation_cw": 270, "observations": []},
            ],
        }

    monkeypatch.setattr(orientation, "_run_vision", fake_ocr_confirm)
    crop = np.full((100, 160, 3), 120, dtype=np.uint8)
    result = detect_orientation(crop, Settings(auto_orient=True))
    assert modes == ["people", "ocr"]
    assert result.confirmed is True
    assert result.source == "text"
    assert result.rotation_cw == 0

    def fake_no_cues(binary: str, mode: str, path: Path, timeout: float = 60.0) -> dict:
        if mode == "people":
            return {"file": path.name, "faces": [], "humans": []}
        return {
            "file": path.name,
            "ocr": [{"rotation_cw": rotation, "observations": []} for rotation in (0, 90, 180, 270)],
        }

    monkeypatch.setattr(orientation, "_run_vision", fake_no_cues)
    uncertain = detect_orientation(crop, Settings(auto_orient=True))
    assert uncertain.confirmed is False
    assert uncertain.uncertain is True
    assert uncertain.source == "inconclusive"
    assert uncertain.rotation_cw == 0


def test_orientation_result_state_serialization() -> None:
    result = OrientationResult(
        available=True,
        checked=True,
        confirmed=True,
        uncertain=False,
        rotation_cw=270,
        source="faces",
        confidence=0.95,
        evidence="test",
    )
    state = result.to_state()
    assert state == {
        "available": True,
        "checked": True,
        "confirmed": True,
        "uncertain": False,
        "rotation_cw": 270,
        "source": "faces",
        "confidence": 0.95,
        "evidence": "test",
        "details": {},
    }
    assert result.suggested_rotation == 270


def test_reorient_existing_queue_rotates_moves_and_preserves_manual_status(
    tmp_path: Path, monkeypatch
) -> None:
    from PIL import Image

    from scanner.orientation import reorient_existing_queue
    from scanner.state import load_state, save_state

    root = tmp_path
    output_dir = root / "output"
    output_dir.mkdir()
    Image.fromarray(np.full((80, 120, 3), 120, dtype=np.uint8)).save(output_dir / "auto.jpg")
    Image.fromarray(np.full((100, 140, 3), 100, dtype=np.uint8)).save(output_dir / "uncertain.jpg")
    Image.fromarray(np.full((120, 200, 3), 140, dtype=np.uint8)).save(output_dir / "manual.jpg")
    base_item = {
        "status": "exported",
        "source": "input/x.jpg",
        "reasons": [],
        "quality": {"passed": True, "flags": []},
        "rotation": 0,
        "manual": False,
        "stack_info": {"used": True, "frames": 2},
        "orientation": {},
    }
    items = []
    for item_id, status, manual in (
        ("auto.jpg", "exported", False),
        ("uncertain.jpg", "exported", False),
        ("manual.jpg", "manually_accepted", True),
    ):
        items.append(
            {
                **base_item,
                "id": item_id,
                "filename": item_id,
                "output": f"output/{item_id}",
                "status": status,
                "manual": manual,
            }
        )
    queue_path = root / "review" / "queue.json"
    save_state(
        queue_path,
        {
            "version": 1,
            "paths": {
                "base_dir": str(root),
                "output_dir": "output",
                "review_dir": "review",
                "rejected_dir": "rejected",
                "debug_dir": "debug",
                "report": "output/processing_report.csv",
            },
            "settings": {},
            "items": items,
        },
    )

    def fake_orientation(crop, _settings):
        if crop.shape[:2] == (80, 120):
            return OrientationResult(True, True, True, False, 90, "faces", 1.0, "auto")
        if crop.shape[:2] == (100, 140):
            return OrientationResult(True, True, False, True, 0, "inconclusive", 0.5, "unsure", {})
        if crop.shape[:2] == (120, 200):
            return OrientationResult(True, True, True, False, 180, "faces", 1.0, "manual")
        raise AssertionError(f"unexpected crop shape {crop.shape}")

    monkeypatch.setattr(orientation, "detect_orientation", fake_orientation)
    summary = reorient_existing_queue(queue_path)
    assert summary["rotated"] == ["auto.jpg", "manual.jpg"]
    assert summary["moved_to_review"] == ["uncertain.jpg"]
    state = load_state(queue_path)
    assert state is not None
    by_id = {item["id"]: item for item in state["items"]}

    with Image.open(output_dir / "auto.jpg") as image:
        assert image.size == (80, 120)
    assert by_id["auto.jpg"]["rotation"] == 90
    assert by_id["auto.jpg"]["orientation"]["confirmed"] is True
    assert by_id["auto.jpg"]["stack_info"]["auto_rotation_cw"] == 90

    assert not (output_dir / "uncertain.jpg").exists()
    assert by_id["uncertain.jpg"]["status"] == "needs_review"
    assert "orientation_uncertain" in by_id["uncertain.jpg"]["reasons"]
    assert by_id["uncertain.jpg"]["quality"]["passed"] is False
    assert (root / "review" / "previews" / "uncertain.jpg.preview.jpg").is_file()

    with Image.open(output_dir / "manual.jpg") as image:
        assert image.size == (200, 120)
    assert by_id["manual.jpg"]["status"] == "manually_accepted"
    assert by_id["manual.jpg"]["rotation"] == 180
    assert (output_dir / "processing_report.csv").is_file()


def test_reorient_dry_run_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from scanner.orientation import reorient_existing_queue
    from scanner.state import save_state

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    Image.fromarray(np.full((60, 100, 3), 110, dtype=np.uint8)).save(output_dir / "sample.jpg")
    queue_path = tmp_path / "review" / "queue.json"
    save_state(
        queue_path,
        {
            "version": 1,
            "paths": {
                "base_dir": str(tmp_path),
                "output_dir": "output",
                "review_dir": "review",
                "rejected_dir": "rejected",
                "debug_dir": "debug",
                "report": "output/processing_report.csv",
            },
            "settings": {},
            "items": [
                {
                    "id": "sample.jpg",
                    "status": "exported",
                    "output": "output/sample.jpg",
                    "rotation": 0,
                    "reasons": [],
                    "quality": {"passed": True, "flags": []},
                    "stack_info": {},
                }
            ],
        },
    )
    before_bytes = (output_dir / "sample.jpg").read_bytes()

    def fake_orientation(crop, _settings):
        return OrientationResult(True, True, True, False, 90, "faces", 1.0, "auto")

    monkeypatch.setattr(orientation, "detect_orientation", fake_orientation)
    summary = reorient_existing_queue(queue_path, dry_run=True)
    assert summary["rotated"] == ["sample.jpg"]
    assert (output_dir / "sample.jpg").read_bytes() == before_bytes
    assert not (output_dir / "processing_report.csv").exists()

from __future__ import annotations

import csv
import hashlib
import logging
import shutil
from pathlib import Path

import pytest
from PIL import Image
from PIL.ExifTags import IFD

from scanner.config import Settings, load_settings
from scanner.image_io import safe_copy
from scanner.models import (
    DUPLICATE_REJECTED,
    ERROR,
    EXPORTED,
    MANUALLY_ACCEPTED,
    NEEDS_REVIEW,
)
from scanner.processor import build_output_names, discover_images, process_batch
from scanner.state import load_state, resolve_path, save_state, utc_now_iso


def _quiet_logger() -> logging.Logger:
    logger = logging.getLogger("photo_scanner.tests")
    logger.handlers = [logging.NullHandler()]
    logger.propagate = False
    return logger


def _fingerprint_dir(directory: Path) -> dict[str, tuple[str, int]]:
    result = {}
    for path in sorted(directory.iterdir()):
        if path.is_file():
            result[path.name] = (
                hashlib.sha256(path.read_bytes()).hexdigest(),
                path.stat().st_mtime_ns,
            )
    return result


def _run_sample_batch(
    sample_data: Path,
    root: Path,
    input_dir: Path | None = None,
    settings: Settings | None = None,
):
    settings = settings or load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.json")
    # The synthetic demo prints have no real faces; deterministic sample-batch
    # tests disable Vision orientation so the documented sample counts stay stable.
    settings = settings.with_overrides(
        background_reference=str(sample_data / "background.jpg"),
        auto_orient=False,
    )
    return process_batch(
        input_dir=input_dir or (sample_data / "input"),
        output_dir=root / "output",
        rejected_dir=root / "rejected",
        review_dir=root / "review",
        debug_dir=root / "debug",
        settings=settings,
        recursive=True,
        base_dir=root,
        logger=_quiet_logger(),
    )


@pytest.fixture(scope="module")
def batch_run(tmp_path_factory: pytest.TempPathFactory, sample_data: Path):
    root = tmp_path_factory.mktemp("sample_batch")
    before = _fingerprint_dir(sample_data / "input")
    summary = _run_sample_batch(sample_data, root)
    after = _fingerprint_dir(sample_data / "input")
    state = load_state(root / "review" / "queue.json")
    return {
        "root": root,
        "summary": summary,
        "state": state,
        "before": before,
        "after": after,
    }


def test_sample_batch_counts_and_exports(batch_run) -> None:
    summary = batch_run["summary"]
    state = batch_run["state"]
    assert summary.total == 16
    assert summary.exported == 5
    assert summary.needs_review == 4
    assert summary.duplicates == 7
    assert summary.errors == 0
    assert summary.stacked == 3
    assert state is not None and len(state["items"]) == 16
    assert summary.report_path.is_file()
    assert summary.queue_path.is_file()
    root = batch_run["root"]
    output_jpgs = sorted((root / "output").glob("*.jpg"))
    assert [path.name for path in output_jpgs] == [
        "sample_001_1.jpg",
        "sample_002_1.jpg",
        "sample_003_1.jpg",
        "sample_008_0.jpg",
        "sample_008_1.jpg",
    ]
    rejected_copies = sorted((root / "rejected" / "duplicates").glob("*.jpg"))
    assert len(rejected_copies) == 7
    # Only the two review winners with a detected boundary have crop previews;
    # incomplete/blank captures have nothing to warp yet.
    assert len(list((root / "review" / "previews").glob("*.jpg"))) == 2
    assert len(list((root / "debug").glob("*.debug.jpg"))) == 16


def test_sample_batch_statuses_and_review_reasons(batch_run) -> None:
    items = {item["id"]: item for item in batch_run["state"]["items"]}
    exported = {"sample_001_1.jpg", "sample_002_1.jpg", "sample_003_1.jpg", "sample_008_0.jpg", "sample_008_1.jpg"}
    review = {"sample_004_1.jpg": "incomplete_visibility", "sample_005_1.jpg": "detection_failed", "sample_006_1.jpg": "blurry", "sample_007_1.jpg": "glare_suspected"}
    for item_id, item in items.items():
        if item_id in exported:
            assert item["status"] == EXPORTED, (item_id, item["reasons"])
            assert item["reasons"] == []
        elif item_id in review:
            assert item["status"] == NEEDS_REVIEW, item_id
            expected = review[item_id]
            if expected == "incomplete_visibility":
                assert "detection_failed" in item["reasons"]
                assert "incomplete_visibility" in item["reasons"]
            elif expected == "detection_failed":
                assert "detection_failed" in item["reasons"]
            else:
                assert expected in item["reasons"], (item_id, item["reasons"])
        else:
            assert item["status"] == DUPLICATE_REJECTED, item_id
            assert item["duplicate_of"] in exported | set(review)
    # Burst-named files that are actually different photographs stay independent.
    assert items["sample_008_0.jpg"]["duplicate_of"] is None
    assert items["sample_008_1.jpg"]["duplicate_of"] is None


def test_sample_batch_stacking_and_duplicate_preservation(batch_run) -> None:
    root = batch_run["root"]
    items = {item["id"]: item for item in batch_run["state"]["items"]}
    for index in ("001", "002", "003"):
        winner = items[f"sample_{index}_1.jpg"]
        loser = items[f"sample_{index}_0.jpg"]
        assert winner["stack_info"]["used"] is True
        assert winner["stack_info"]["frames"] == 2
        assert winner["stack_info"]["second"] == f"sample_{index}_0.jpg"
        assert winner["stack_info"]["base"] == f"sample_{index}_1.jpg"
        assert winner["stack_info"]["ecc_correlation"] > 0.98
        assert loser["status"] == DUPLICATE_REJECTED
        assert loser["duplicate_of"] == winner["id"]
        assert loser["used_for_stack"] is True
        assert loser["duplicate_copy"] is not None
        copy_path = resolve_path(loser["duplicate_copy"], root)
        assert copy_path.is_file()
        assert copy_path.read_bytes() == resolve_path(loser["source"], root).read_bytes()
        assert not (root / "output" / loser["id"]).exists()
        # Output dimensions reflect the stacked image.
        output_path = resolve_path(winner["output"], root)
        with Image.open(output_path) as output:
            assert output.size == (winner["crop_width"], winner["crop_height"])
    for index in ("004", "005", "006", "007"):
        winner = items[f"sample_{index}_1.jpg"]
        loser = items[f"sample_{index}_0.jpg"]
        assert winner["status"] == NEEDS_REVIEW
        assert winner["stack_info"]["used"] is False
        assert loser["used_for_stack"] is False
        assert loser["status"] == DUPLICATE_REJECTED
        assert loser["duplicate_of"] == winner["id"]
        assert not (root / "output" / winner["id"]).exists()
    for index in ("001", "002", "003", "004", "005", "006", "007"):
        loser = items[f"sample_{index}_0.jpg"]
        copy_path = resolve_path(loser["duplicate_copy"], root)
        assert copy_path.is_file()
        assert copy_path.stat().st_size > 1000


def test_sample_batch_report_and_exif(batch_run) -> None:
    root = batch_run["root"]
    report_path = root / "output" / "processing_report.csv"
    with open(report_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 16
    assert "stacked" in rows[0] and "manual" in rows[0] and "status_label" in rows[0]
    lookup = {row["id"]: row for row in rows}
    assert lookup["sample_001_1.jpg"]["status"] == EXPORTED
    assert lookup["sample_001_1.jpg"]["stacked"] == "True"
    assert lookup["sample_001_1.jpg"]["sharpen_applied"] == "True"
    assert lookup["sample_001_1.jpg"]["sharpen_amount"] == "0.35"
    assert lookup["sample_004_1.jpg"]["status"] == NEEDS_REVIEW
    with Image.open(root / "output" / "sample_001_1.jpg") as image:
        assert image.format == "JPEG"
        exif = image.getexif()
        assert exif.get(0x0112) == 1
        assert exif.get(0x010F) == "SyntheticCamera"
        assert exif.get_ifd(IFD.Exif).get(0x9003) == "2026:01:15 10:00:00"
        assert exif.get_ifd(IFD.Exif).get(0x9004) == "2026:01:15 10:00:00"


def test_sample_batch_never_modifies_originals(batch_run) -> None:
    assert batch_run["before"] == batch_run["after"]


def test_manual_acceptance_survives_batch_rerun(
    tmp_path: Path, sample_data: Path
) -> None:
    root = tmp_path / "manual"
    first_summary = _run_sample_batch(sample_data, root)
    assert first_summary.needs_review == 4
    queue_path = root / "review" / "queue.json"
    state = load_state(queue_path)
    assert state is not None
    item = next(entry for entry in state["items"] if entry["id"] == "sample_007_1.jpg")
    preview = resolve_path(item["preview"], root)
    output = resolve_path(item["output"], root)
    safe_copy(preview, output)
    item["status"] = MANUALLY_ACCEPTED
    item["manual"] = True
    item["reasons"] = []
    item["manual_override_flags"] = ["glare_suspected"]
    item["updated_at"] = utc_now_iso()
    state["items"] = [item if entry["id"] == item["id"] else entry for entry in state["items"]]
    save_state(queue_path, state)
    saved_bytes = output.read_bytes()

    second_summary = _run_sample_batch(sample_data, root)
    state_after = load_state(queue_path)
    assert state_after is not None
    items_after = {entry["id"]: entry for entry in state_after["items"]}
    preserved = items_after["sample_007_1.jpg"]
    assert preserved["status"] == MANUALLY_ACCEPTED
    assert preserved["manual"] is True
    assert preserved["manual_override_flags"] == ["glare_suspected"]
    assert output.read_bytes() == saved_bytes
    assert items_after["sample_007_0.jpg"]["status"] == DUPLICATE_REJECTED
    assert second_summary.exported == 5
    assert second_summary.needs_review == 3
    assert second_summary.duplicates == 7
    with open(root / "output" / "processing_report.csv", newline="", encoding="utf-8") as handle:
        rows = {row["id"]: row for row in csv.DictReader(handle)}
    assert rows["sample_007_1.jpg"]["status"] == MANUALLY_ACCEPTED
    assert rows["sample_007_1.jpg"]["manual"] == "True"


def test_corrupt_image_is_isolated_and_does_not_stop_batch(
    tmp_path: Path, sample_data: Path
) -> None:
    input_copy = tmp_path / "input"
    shutil.copytree(sample_data / "input", input_copy)
    corrupt = input_copy / "sample_999_broken.jpg"
    corrupt.write_bytes(b"this is definitely not a jpeg")
    wrong_extension = input_copy / "notes.txt"
    wrong_extension.write_text("ignore me", encoding="utf-8")
    root = tmp_path / "batch"
    summary = _run_sample_batch(sample_data, root, input_dir=input_copy)
    assert summary.total == 17
    assert summary.exported == 5
    assert summary.needs_review == 4
    assert summary.duplicates == 7
    assert summary.errors == 1
    state = load_state(root / "review" / "queue.json")
    assert state is not None
    items = {entry["id"]: entry for entry in state["items"]}
    error_item = items["sample_999_broken.jpg"]
    assert error_item["status"] == ERROR
    assert error_item["reasons"] == ["unreadable_image"]
    assert corrupt.read_bytes() == b"this is definitely not a jpeg"
    assert "notes.txt" not in items
    assert items["sample_001_1.jpg"]["status"] == EXPORTED


def test_discover_images_and_output_name_collision_rules(tmp_path: Path) -> None:
    (tmp_path / "nested").mkdir()
    for name in ("a.jpg", "b.JPEG", "c.png", "ignore.gif", ".hidden.jpg"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "nested" / "a.jpg").write_bytes(b"x")
    (tmp_path / "nested" / "c.JPG").write_bytes(b"x")
    discovered = discover_images(tmp_path, recursive=True)
    assert list(discovered) == ["a.jpg", "b.JPEG", "c.png", "nested/a.jpg", "nested/c.JPG"]
    direct = discover_images(tmp_path, recursive=False)
    assert list(direct) == ["a.jpg", "b.JPEG", "c.png"]
    names = build_output_names(list(discovered))
    assert names["a.jpg"] == "a.jpg"
    assert names["nested/a.jpg"] == "a_2.jpg"
    assert names["b.JPEG"] == "b.JPEG"
    assert names["c.png"] == "c.jpg"
    assert names["nested/c.JPG"] == "c_2.JPG"
    assert len(set(name.lower() for name in names.values())) == len(names)


def test_empty_input_directory_completes_cleanly(tmp_path: Path, sample_data: Path) -> None:
    empty_input = tmp_path / "empty"
    empty_input.mkdir()
    summary = _run_sample_batch(sample_data, tmp_path / "empty_batch", input_dir=empty_input)
    assert summary.total == 0
    assert summary.exported == 0
    assert summary.report_path.is_file()
    state = load_state(summary.queue_path)
    assert state is not None and state["items"] == []


def test_pipeline_applies_auto_orientation_to_export(
    tmp_path: Path, sample_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scanner import processor as processor_module
    from scanner.orientation import OrientationResult

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    shutil.copy(sample_data / "input" / "sample_001_0.jpg", input_dir / "photo.jpg")
    settings = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.json")
    settings = settings.with_overrides(
        background_reference=str(sample_data / "background.jpg"),
        auto_orient=True,
    )

    def fake_orientation(crop, _settings):
        return OrientationResult(
            available=True,
            checked=True,
            confirmed=True,
            uncertain=False,
            rotation_cw=90,
            source="faces",
            confidence=1.0,
            evidence="test face cue",
        )

    monkeypatch.setattr(processor_module, "detect_orientation", fake_orientation)
    root = tmp_path / "run"
    summary = process_batch(
        input_dir=input_dir,
        output_dir=root / "output",
        rejected_dir=root / "rejected",
        review_dir=root / "review",
        debug_dir=root / "debug",
        settings=settings,
        base_dir=root,
        logger=_quiet_logger(),
    )
    assert summary.exported == 1
    assert summary.needs_review == 0
    state = load_state(root / "review" / "queue.json")
    assert state is not None
    item = state["items"][0]
    assert item["status"] == EXPORTED
    assert item["rotation"] == 90
    assert item["orientation"]["confirmed"] is True
    assert item["orientation"]["rotation_cw"] == 90
    assert item["orientation"]["source"] == "faces"
    assert item["sharpen_info"]["applied"] is True
    assert item["sharpen_info"]["amount"] == 0.35
    assert item["crop_width"] < item["crop_height"]
    output_path = resolve_path(item["output"], root)
    with Image.open(output_path) as image:
        assert image.size == (item["crop_width"], item["crop_height"])
        assert item["rotation"] == 90
        assert image.getexif().get(0x0112) == 1
    with open(root / "output" / "processing_report.csv", newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["rotation_cw"] == "90"
    assert row["orientation_suggestion_cw"] == "90"
    assert row["orientation_source"] == "faces"
    assert row["orientation_confirmed"] == "True"


def test_pipeline_routes_orientation_uncertain_to_review(
    tmp_path: Path, sample_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scanner import processor as processor_module
    from scanner.orientation import OrientationResult

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    shutil.copy(sample_data / "input" / "sample_001_0.jpg", input_dir / "photo.jpg")
    settings = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.json")
    settings = settings.with_overrides(
        background_reference=str(sample_data / "background.jpg"),
        auto_orient=True,
    )

    def fake_orientation(crop, _settings):
        return OrientationResult(
            available=True,
            checked=True,
            confirmed=False,
            uncertain=True,
            rotation_cw=0,
            source="inconclusive",
            confidence=0.5,
            evidence="mixed cues",
        )

    monkeypatch.setattr(processor_module, "detect_orientation", fake_orientation)
    root = tmp_path / "run"
    summary = process_batch(
        input_dir=input_dir,
        output_dir=root / "output",
        rejected_dir=root / "rejected",
        review_dir=root / "review",
        debug_dir=root / "debug",
        settings=settings,
        base_dir=root,
        logger=_quiet_logger(),
    )
    assert summary.exported == 0
    assert summary.needs_review == 1
    state = load_state(root / "review" / "queue.json")
    assert state is not None
    item = state["items"][0]
    assert item["status"] == NEEDS_REVIEW
    assert item["reasons"] == ["orientation_uncertain"]
    assert item["quality"]["flags"] == ["orientation_uncertain"]
    assert item["quality"]["passed"] is False
    assert item["rotation"] == 0
    assert item["orientation"]["uncertain"] is True
    assert not (root / "output" / "photo.jpg").exists()
    preview_path = resolve_path(item["preview"], root)
    assert preview_path.is_file()
    assert preview_path.name.endswith(".preview.jpg")

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import IFD

from scanner.image_io import (
    capture_time_for_loaded,
    load_image,
    safe_copy,
    save_jpeg_with_exif,
)


def test_sample_jpeg_loads_with_exif_capture_time_and_orientation(sample_data: Path) -> None:
    loaded = load_image(sample_data / "input" / "sample_001_0.jpg")
    assert (loaded.width, loaded.height) == (1600, 1200)
    assert loaded.bgr.shape == (1200, 1600, 3)
    capture_time = capture_time_for_loaded(loaded)
    assert capture_time == datetime(2026, 1, 15, 10, 0, 0, 120000)


def test_save_jpeg_quality_98_preserves_exif_and_normalises_orientation(
    tmp_path: Path, sample_data: Path
) -> None:
    loaded = load_image(sample_data / "input" / "sample_001_0.jpg")
    crop = loaded.bgr[200:500, 300:750]
    output = tmp_path / "crop.jpg"
    metadata_saved, warning = save_jpeg_with_exif(output, crop, loaded.exif, quality=98)
    assert metadata_saved is True
    assert warning is None
    with Image.open(output) as saved:
        assert saved.format == "JPEG"
        assert saved.size == (450, 300)
        exif = saved.getexif()
        assert exif.get(0x0112) == 1
        assert exif.get(0x010F) == "SyntheticCamera"
        exif_ifd = exif.get_ifd(IFD.Exif)
        assert exif_ifd.get(0x9003) == "2026:01:15 10:00:00"
        assert exif_ifd.get(0xA002) == 450
        assert exif_ifd.get(0xA003) == 300
    reloaded = cv2.imread(str(output))
    assert reloaded.shape == crop.shape


def test_exif_orientation_is_applied_to_pixels_and_cleared_on_output(tmp_path: Path) -> None:
    rgb = np.zeros((80, 120, 3), dtype=np.uint8)
    rgb[:, :60] = (200, 30, 30)
    rgb[:, 60:] = (30, 30, 200)
    source = tmp_path / "rotated_source.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # display is rotated 90 degrees clockwise
    exif[0x010F] = "OrientationCam"
    exif_ifd = exif.get_ifd(IFD.Exif)
    exif_ifd[0x9003] = "2026:02:03 04:05:06"
    exif_ifd[0x9004] = "2026:02:03 04:05:06"
    Image.fromarray(rgb).save(source, format="JPEG", quality=95, exif=exif.tobytes())

    loaded = load_image(source)
    assert (loaded.width, loaded.height) == (80, 120)
    assert loaded.bgr.shape == (120, 80, 3)
    assert capture_time_for_loaded(loaded) == datetime(2026, 2, 3, 4, 5, 6)

    output = tmp_path / "oriented_output.jpg"
    metadata_saved, warning = save_jpeg_with_exif(
        output, loaded.bgr, loaded.exif, quality=98
    )
    assert metadata_saved is True
    assert warning is None
    with Image.open(output) as saved:
        assert saved.size == (80, 120)
        saved_exif = saved.getexif()
        assert saved_exif.get(0x0112) == 1
        assert saved_exif.get(0x010F) == "OrientationCam"
        assert saved_exif.get_ifd(IFD.Exif).get(0x9003) == "2026:02:03 04:05:06"


def test_save_jpeg_falls_back_cleanly_when_exif_is_invalid(tmp_path: Path) -> None:
    class BrokenExif:
        def tobytes(self) -> bytes:
            raise RuntimeError("broken exif block")

    crop = np.full((60, 90, 3), 120, dtype=np.uint8)
    output = tmp_path / "fallback.jpg"
    metadata_saved, warning = save_jpeg_with_exif(output, crop, BrokenExif(), quality=98)  # type: ignore[arg-type]
    assert output.is_file()
    assert metadata_saved is False
    assert warning is not None


def test_safe_copy_preserves_bytes_and_original(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"original-bytes")
    destination = tmp_path / "nested" / "copy.bin"
    safe_copy(source, destination)
    assert source.read_bytes() == b"original-bytes"
    assert destination.read_bytes() == b"original-bytes"

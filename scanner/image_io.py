"""Image loading, EXIF handling, atomic JPEG writing, and capture timestamps."""

from __future__ import annotations

import copy
import io
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps
from PIL.ExifTags import IFD

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

_TAG_ORIENTATION = 0x0112
_TAG_DATETIME_ORIGINAL = 0x9003
_TAG_DATETIME_DIGITIZED = 0x9004
_TAG_SUBSEC_ORIGINAL = 0x9291
_TAG_MAKE = 0x010F
_TAG_PIXEL_X = 0xA002
_TAG_PIXEL_Y = 0xA003


@dataclass
class LoadedImage:
    """An image with EXIF orientation already physically applied."""

    path: Path
    bgr: np.ndarray
    exif: Optional[Image.Exif]
    width: int
    height: int
    size_bytes: int
    mtime_ns: int


def _to_rgb_array(image: Image.Image) -> np.ndarray:
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return np.asarray(background, dtype=np.uint8)
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _open_oriented_rgb(source: Path | io.BytesIO) -> tuple[np.ndarray, Optional[Image.Exif]]:
    with Image.open(source) as opened:
        try:
            exif = opened.getexif()
        except Exception:
            exif = None
        oriented = ImageOps.exif_transpose(opened)
        try:
            rgb = _to_rgb_array(oriented)
        finally:
            if oriented is not opened:
                oriented.close()
    return rgb, exif


def load_image(path: Path | str) -> LoadedImage:
    """Load JPG/JPEG/PNG as BGR, applying EXIF orientation to the pixels."""

    image_path = Path(path)
    stat = image_path.stat()
    rgb, exif = _open_oriented_rgb(image_path)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = bgr.shape[:2]
    return LoadedImage(
        path=image_path,
        bgr=bgr,
        exif=exif,
        width=width,
        height=height,
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def load_image_bytes(data: bytes, name: str = "<memory>") -> LoadedImage:
    """Load an in-memory image (used for Streamlit uploads)."""

    rgb, exif = _open_oriented_rgb(io.BytesIO(data))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = bgr.shape[:2]
    return LoadedImage(
        path=Path(name),
        bgr=bgr,
        exif=exif,
        width=width,
        height=height,
        size_bytes=len(data),
        mtime_ns=0,
    )


def _parse_exif_datetime(value: object, subsec: object = None) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    text = value.strip().rstrip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            parsed = datetime.strptime(text, fmt)
            break
        except ValueError:
            continue
    else:
        return None
    if isinstance(subsec, str):
        digits = "".join(ch for ch in subsec if ch.isdigit())[:6]
        if digits:
            try:
                parsed = parsed.replace(microsecond=int(digits.ljust(6, "0")))
            except ValueError:
                pass
    return parsed


def extract_capture_time(path: Path | str, exif: Optional[Image.Exif] = None) -> datetime:
    """Return EXIF capture time, falling back to file modification time."""

    image_path = Path(path)
    try:
        if exif is None:
            with Image.open(image_path) as image:
                exif = image.getexif()
        if exif:
            exif_ifd = exif.get_ifd(IFD.Exif)
            raw = exif_ifd.get(_TAG_DATETIME_ORIGINAL) or exif_ifd.get(
                _TAG_DATETIME_DIGITIZED
            )
            subsec = exif_ifd.get(_TAG_SUBSEC_ORIGINAL)
            parsed = _parse_exif_datetime(raw, subsec)
            if parsed is not None:
                return parsed
    except Exception:
        pass
    return datetime.fromtimestamp(image_path.stat().st_mtime)


def capture_time_for_loaded(loaded: LoadedImage) -> datetime:
    """Extract capture time using an already-loaded image and EXIF block."""

    if loaded.exif:
        exif_ifd = loaded.exif.get_ifd(IFD.Exif)
        raw = exif_ifd.get(_TAG_DATETIME_ORIGINAL) or exif_ifd.get(
            _TAG_DATETIME_DIGITIZED
        )
        subsec = exif_ifd.get(_TAG_SUBSEC_ORIGINAL)
        parsed = _parse_exif_datetime(raw, subsec)
        if parsed is not None:
            return parsed
    if loaded.mtime_ns:
        return datetime.fromtimestamp(loaded.mtime_ns / 1_000_000_000)
    return datetime.now()


def clone_exif(exif: Optional[Image.Exif]) -> Optional[Image.Exif]:
    if not isinstance(exif, Image.Exif):
        return None
    try:
        cloned = Image.Exif()
        cloned.load(exif.tobytes())
        # Make sure nested IFDs are materialised before modification.
        cloned.get_ifd(IFD.Exif)
        cloned.get_ifd(IFD.GPSInfo)
        return cloned
    except Exception:
        try:
            return copy.deepcopy(exif)
        except Exception:
            return None


def prepare_output_exif(
    exif: Optional[Image.Exif], width: int, height: int
) -> Optional[bytes]:
    """Clone source EXIF, mark orientation normal, update pixel dimensions."""

    cloned = clone_exif(exif)
    if cloned is None:
        return None
    try:
        cloned[_TAG_ORIENTATION] = 1
        exif_ifd = cloned.get_ifd(IFD.Exif)
        exif_ifd[_TAG_PIXEL_X] = int(width)
        exif_ifd[_TAG_PIXEL_Y] = int(height)
        return cloned.tobytes()
    except Exception:
        return None


def save_jpeg_with_exif(
    path: Path | str,
    bgr: np.ndarray,
    exif: Optional[Image.Exif] = None,
    quality: int = 98,
) -> tuple[bool, Optional[str]]:
    """Atomically save a high-quality JPEG, preserving EXIF when possible.

    Returns ``(metadata_preserved, warning)``. The image is always saved even
    if its EXIF block cannot be carried over.
    """

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    exif_bytes = prepare_output_exif(exif, width, height)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")

    def _write(use_exif: Optional[bytes]) -> None:
        save_options: dict[str, object] = {
            "format": "JPEG",
            "quality": int(quality),
            "subsampling": 0,
            "optimize": True,
        }
        if use_exif is not None:
            save_options["exif"] = use_exif
        with open(tmp_path, "wb") as handle:
            image.save(handle, **save_options)

    metadata_saved = False
    warning: Optional[str] = None
    if exif is not None and exif_bytes is None:
        warning = "EXIF metadata could not be prepared; saved without it"
    try:
        _write(exif_bytes)
        metadata_saved = exif_bytes is not None
    except Exception as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        if exif_bytes is None:
            raise
        warning = f"EXIF metadata could not be embedded ({exc}); saved without it"
        _write(None)
    os.replace(tmp_path, output_path)
    return metadata_saved, warning


def safe_copy(source: Path | str, destination: Path | str) -> Path:
    """Copy a file byte-for-byte without touching the source."""

    src = Path(source)
    dst = Path(destination)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return dst

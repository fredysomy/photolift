"""Synthetic overhead-camera scenes for tests, demos, and calibration."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import IFD

_BOARD_WIDTH = 1600
_BOARD_HEIGHT = 1200
_PALETTE_COLORS: list[tuple[int, int, int]] = [
    (56, 92, 168),
    (64, 152, 82),
    (50, 64, 190),
    (180, 112, 48),
    (148, 62, 142),
    (44, 164, 176),
    (188, 70, 72),
    (72, 86, 98),
]


def _board_base(width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = x / max(width - 1, 1)
    yn = y / max(height - 1, 1)
    radial = (xn - 0.48) ** 2 + (yn - 0.46) ** 2
    base = 53.0 + 17.0 * (1.0 - 0.55 * xn - 0.25 * yn) - 30.0 * radial
    base += 1.4 * np.sin(xn * 19.0) * np.cos(yn * 13.0)
    board = np.empty((height, width, 3), dtype=np.float32)
    board[:, :, 0] = base + 3.0  # BGR: slightly cool matte grey/black board
    board[:, :, 1] = base + 1.0
    board[:, :, 2] = base - 2.0
    return board


def _light_field(width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = x / max(width - 1, 1)
    yn = y / max(height - 1, 1)
    return (0.995 + 0.05 * (1.0 - xn) + 0.025 * (1.0 - yn) - 0.025 * ((xn - 0.5) ** 2 + (yn - 0.5) ** 2)).astype(
        np.float32
    )


def _add_sensor_noise(
    image_float: np.ndarray,
    rng: np.random.Generator,
    sigma: float = 2.2,
    exposure: float = 1.0,
) -> np.ndarray:
    height, width = image_float.shape[:2]
    weighted = image_float * _light_field(width, height)[:, :, None] * float(exposure)
    noise = rng.normal(0.0, float(sigma), size=weighted.shape).astype(np.float32)
    # Correlated low-frequency chroma noise as a mild camera/JPEG proxy.
    coarse = rng.normal(0.0, sigma * 0.6, size=(height // 4, width // 4, 3)).astype(np.float32)
    coarse = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    return np.clip(weighted + noise + coarse, 0.0, 255.0).astype(np.uint8)


def make_board(width: int = _BOARD_WIDTH, height: int = _BOARD_HEIGHT, seed: int = 7) -> np.ndarray:
    """Return an empty matte-board capture (BGR, uint8)."""

    rng = np.random.default_rng(seed)
    return _add_sensor_noise(_board_base(width, height), rng, sigma=1.3, exposure=1.0)


def make_photo_texture(
    width: int = 1000,
    height: int = 667,
    seed: int = 1,
    style: int = 0,
    blur_sigma: float = 0.0,
    low_detail: bool = False,
) -> np.ndarray:
    """Create a colourful synthetic print with detail suitable for sharpness tests."""

    rng = np.random.default_rng(seed)
    canvas = np.zeros((height, width, 3), dtype=np.float32)
    sky_top = np.array(_PALETTE_COLORS[style % len(_PALETTE_COLORS)], dtype=np.float32)
    sky_bottom = np.array(_PALETTE_COLORS[(style + 3) % len(_PALETTE_COLORS)], dtype=np.float32)
    ground_color = np.array(_PALETTE_COLORS[(style + 5) % len(_PALETTE_COLORS)], dtype=np.float32)
    accent = np.array(_PALETTE_COLORS[(style + 2) % len(_PALETTE_COLORS)], dtype=np.float32)
    contrast = np.array(_PALETTE_COLORS[(style + 6) % len(_PALETTE_COLORS)], dtype=np.float32)
    if style % 2 == 1:
        sky_top, sky_bottom = sky_bottom, sky_top

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    t = np.clip(yy / (height * 0.62), 0.0, 1.0)
    for channel in range(3):
        canvas[:, :, channel] = sky_top[channel] * (1.0 - t) + sky_bottom[channel] * t
    horizon = int(height * 0.60)
    canvas[horizon:, :, :] = ground_color

    # Layered mountain silhouettes.
    if not low_detail or style % 3 == 0:
        for layer in range(3):
            points = []
            steps = 7
            for index in range(steps + 1):
                px = int(-20 + (width + 40) * index / steps)
                base_y = horizon - int(height * (0.08 + 0.07 * layer))
                wave = int(height * 0.10 * np.sin(index * 1.7 + layer * 2.1 + style))
                points.append([px, base_y - wave])
            polygon = np.array(points + [[width + 20, horizon + 6], [-20, horizon + 6]], dtype=np.int32)
            layer_color = np.clip(contrast * (0.85 - 0.12 * layer) + accent * (0.15 + 0.12 * layer), 20, 235)
            cv2.fillPoly(canvas, [polygon], layer_color.tolist())
    else:
        for index in range(3):
            center = (int(width * (0.25 + 0.25 * index)), int(height * (0.42 + 0.04 * index)))
            radius = int(min(width, height) * (0.16 - 0.025 * index))
            color = np.clip(accent * (0.7 + 0.12 * index), 20, 230).tolist()
            cv2.circle(canvas, center, radius, color, -1, lineType=cv2.LINE_AA)

    # Sun / moon disc with a high-contrast ring.
    sun_center = (int(width * (0.76 if style % 2 == 0 else 0.23)), int(height * 0.19))
    sun_radius = max(18, int(min(width, height) * 0.085))
    cv2.circle(canvas, sun_center, sun_radius, (214, 206, 178), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, sun_center, sun_radius + 5, (238, 190, 72), max(2, width // 280), lineType=cv2.LINE_AA)

    # Water band with horizontal highlights.
    water_top = horizon + int(height * 0.08)
    canvas[water_top:, :, :] = np.clip(ground_color * 0.72 + accent * 0.24, 20, 232)
    for index in range(7):
        y = water_top + int((height - water_top) * (index + 1) / 9)
        x0 = int(width * (0.05 + 0.04 * (index % 3)))
        x1 = int(width * (0.72 - 0.05 * (index % 2)))
        color = (205, 216, 220) if index % 2 else (38, 52, 64)
        cv2.line(canvas, (x0, y), (x1, y + 2), color, max(2, width // 350), lineType=cv2.LINE_AA)

    if not low_detail:
        # Geometric blocks, checkerboard and fine ruling give the crop real detail.
        block_w = int(width * 0.17)
        block_h = int(height * 0.22)
        block_x = int(width * 0.06)
        block_y = int(height * 0.12)
        tile = max(10, block_w // 7)
        for row in range(block_h // tile):
            for col in range(block_w // tile):
                color = (232, 228, 218) if (row + col) % 2 == 0 else (34, 44, 58)
                cv2.rectangle(
                    canvas,
                    (block_x + col * tile, block_y + row * tile),
                    (block_x + (col + 1) * tile, block_y + (row + 1) * tile),
                    color,
                    -1,
                )
        cv2.rectangle(canvas, (block_x, block_y), (block_x + block_w, block_y + block_h), (22, 28, 40), 3)

        # Fine vertical ruling and small high-contrast markers.
        for index in range(18):
            x = int(width * (0.03 + 0.053 * index))
            cv2.line(canvas, (x, horizon + 4), (x, horizon + int(height * 0.08)), (224, 228, 232), 2)
        for index in range(10):
            cx = int(width * (0.08 + 0.09 * index))
            cy = int(height * (0.74 + 0.04 * (index % 3)))
            radius = max(5, width // 90)
            cv2.circle(canvas, (cx, cy), radius, (236, 210, 72), -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), radius, (20, 28, 36), 2, lineType=cv2.LINE_AA)

        text_canvas = np.clip(canvas, 0, 255).astype(np.uint8)
        cv2.putText(
            text_canvas,
            f"ARCHIVE {style + 1:02d}",
            (int(width * 0.055), int(height * 0.93)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.7, width / 1150.0),
            (238, 236, 224),
            max(2, width // 380),
            cv2.LINE_AA,
        )
        canvas = text_canvas.astype(np.float32)

    # Slightly off-white print border. Deliberately below highlight-clipping range.
    border = max(5, int(min(width, height) * 0.018))
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), (228, 224, 214), border)

    # Mild print grain.
    canvas += rng.normal(0.0, 1.4, size=canvas.shape).astype(np.float32)
    canvas = np.clip(canvas, 0.0, 255.0)
    if blur_sigma > 0.0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=float(blur_sigma))
    return canvas.astype(np.uint8)


def _quad_for_photo(
    texture_width: int,
    texture_height: int,
    center: tuple[float, float],
    target_width: float,
    angle_degrees: float,
    rng: np.random.Generator,
    jitter: float = 3.0,
) -> np.ndarray:
    target_height = target_width * texture_height / float(texture_width)
    corners = np.array(
        [
            [-target_width / 2.0, -target_height / 2.0],
            [target_width / 2.0, -target_height / 2.0],
            [target_width / 2.0, target_height / 2.0],
            [-target_width / 2.0, target_height / 2.0],
        ],
        dtype=np.float64,
    )
    angle = np.radians(angle_degrees)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float64
    )
    corners = corners @ rotation.T
    # Uneven perspective jitter: overhead shots are close to rectangular but not exact.
    jitter_offsets = rng.uniform(-jitter, jitter, size=(4, 2))
    jitter_offsets[:, 1] *= 0.65
    corners += jitter_offsets
    corners[:, 0] += center[0]
    corners[:, 1] += center[1]
    return corners.astype(np.float32)


def _paste_photo(scene_float: np.ndarray, texture_bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    texture_height, texture_width = texture_bgr.shape[:2]
    source = np.array(
        [[0, 0], [texture_width - 1, 0], [texture_width - 1, texture_height - 1], [0, texture_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, quad.astype(np.float32))
    scene_height, scene_width = scene_float.shape[:2]
    warped = cv2.warpPerspective(
        texture_bgr, matrix, (scene_width, scene_height), flags=cv2.INTER_LINEAR
    ).astype(np.float32)
    alpha_source = np.full((texture_height, texture_width), 255, dtype=np.uint8)
    alpha = cv2.warpPerspective(
        alpha_source, matrix, (scene_width, scene_height), flags=cv2.INTER_LINEAR
    ).astype(np.float32) / 255.0
    alpha = alpha[:, :, None]
    return scene_float * (1.0 - alpha) + warped * alpha


def _add_glare(scene_float: np.ndarray, center: tuple[float, float], axes: tuple[int, int]) -> None:
    height, width = scene_float.shape[:2]
    mask = np.zeros((height, width), dtype=np.float32)
    cv2.ellipse(mask, (int(center[0]), int(center[1])), axes, 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=7.0)
    mask = np.clip(mask * 1.35, 0.0, 1.0)[:, :, None]
    highlight = np.array([252.0, 253.0, 254.0], dtype=np.float32)
    scene_float[:] = scene_float * (1.0 - mask) + highlight * mask


def _save_jpeg(
    path: Path,
    bgr: np.ndarray,
    when: datetime,
    subsec: str,
    quality: int = 93,
) -> None:
    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    exif = Image.Exif()
    exif[0x0112] = 1
    exif[0x010F] = "SyntheticCamera"
    exif[0x0110] = "Overhead Test Rig"
    exif[0x0132] = when.strftime("%Y:%m:%d %H:%M:%S")
    exif_ifd = exif.get_ifd(IFD.Exif)
    stamp = when.strftime("%Y:%m:%d %H:%M:%S")
    exif_ifd[0x9003] = stamp
    exif_ifd[0x9004] = stamp
    exif_ifd[0x9291] = subsec
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(
        path,
        format="JPEG",
        quality=quality,
        subsampling=1,
        optimize=True,
        exif=exif.tobytes(),
    )
    timestamp = when.timestamp() + int(subsec) / 1_000_000.0
    os.utime(path, (timestamp, timestamp))


def _scene(
    photo_textures: list[np.ndarray],
    placements: list[tuple[tuple[float, float], float, float]],
    seed: int,
    glare: Optional[tuple[tuple[float, float], tuple[int, int]]] = None,
    global_blur: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    board = _board_base(_BOARD_WIDTH, _BOARD_HEIGHT)
    scene = board.copy()
    for texture, (center, target_width, angle) in zip(photo_textures, placements):
        quad = _quad_for_photo(
            texture.shape[1], texture.shape[0], center, target_width, angle, rng
        )
        scene = _paste_photo(scene, texture, quad)
    if glare is not None:
        _add_glare(scene, glare[0], glare[1])
    if global_blur > 0.0:
        scene = cv2.GaussianBlur(scene, (0, 0), sigmaX=float(global_blur))
    return scene


def _capture(
    scene_float: np.ndarray,
    seed: int,
    noise_sigma: float = 2.1,
    exposure: float = 1.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _add_sensor_noise(scene_float, rng, sigma=noise_sigma, exposure=exposure)


def generate_sample_dataset(
    output_dir: Path | str,
    clean: bool = True,
) -> dict[str, Any]:
    """Generate paired ``_0``/``_1`` captures and a manifest.

    The dataset intentionally covers clean exports, stacking, a partial photo,
    a blank board, blur, glare, and a burst-named pair that is actually two
    different photographs.
    """

    root = Path(output_dir)
    input_dir = root / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        for existing in input_dir.iterdir():
            if existing.is_file() and existing.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                existing.unlink()

    base_time = datetime(2026, 1, 15, 10, 0, 0)
    manifest: dict[str, Any] = {
        "description": "Synthetic overhead PhotoLift samples with _0/_1 burst pairs",
        "background_reference": "background.jpg",
        "groups": [],
    }
    counter = 0

    def _pair(
        group: str,
        scene0: np.ndarray,
        scene1: np.ndarray,
        expected: str,
        note: str,
        exposure1: float = 1.0,
        blur1: float = 0.0,
        noise0: float = 2.1,
        noise1: float = 2.5,
    ) -> None:
        nonlocal counter
        when = base_time + timedelta(seconds=10 * counter)
        counter += 1
        capture1 = scene1
        if blur1 > 0.0:
            capture1 = cv2.GaussianBlur(capture1, (0, 0), sigmaX=float(blur1))
        image0 = _capture(scene0, seed=1000 + counter, noise_sigma=noise0, exposure=1.0)
        image1 = _capture(capture1, seed=2000 + counter, noise_sigma=noise1, exposure=exposure1)
        name0 = f"sample_{group}_0.jpg"
        name1 = f"sample_{group}_1.jpg"
        _save_jpeg(input_dir / name0, image0, when, "120000")
        _save_jpeg(input_dir / name1, image1, when, "360000")
        manifest["groups"].append(
            {
                "group": group,
                "files": [name0, name1],
                "expected": expected,
                "note": note,
            }
        )

    # 001: clean landscape 3:2 pair.
    texture = make_photo_texture(1000, 667, seed=11, style=0)
    scene = _scene([texture], [((805, 610), 840, -2.2)], seed=101)
    _pair("001", scene, scene, "clean", "Landscape 3:2, both frames clean and stackable")

    # 002: clean portrait pair with a steeper tilt.
    texture = make_photo_texture(667, 1000, seed=22, style=1)
    scene = _scene([texture], [((820, 600), 480, 3.8)], seed=102)
    _pair("002", scene, scene, "clean", "Portrait 3:2 with tilt")

    # 003: clean square print.
    texture = make_photo_texture(780, 780, seed=33, style=2)
    scene = _scene([texture], [((810, 595), 590, 4.7)], seed=103)
    _pair("003", scene, scene, "clean", "Square print with slight perspective")

    # 004: photograph extends past the right edge of the frame.
    texture = make_photo_texture(1000, 667, seed=44, style=3)
    scene = _scene([texture], [((1235, 600), 980, -1.0)], seed=104)
    _pair("004", scene, scene, "review", "Incomplete: right side is cut off by the frame")

    # 005: empty matte board, no photograph.
    scene = _board_base(_BOARD_WIDTH, _BOARD_HEIGHT)
    _pair("005", scene, scene, "review", "Empty board; no photograph placed")

    # 006: heavily softened low-detail print, crisp outer boundary.
    soft_texture = make_photo_texture(
        1000, 667, seed=55, style=4, blur_sigma=8.5, low_detail=True
    )
    scene = _scene([soft_texture], [((800, 610), 840, 1.5)], seed=106, global_blur=0.5)
    _pair(
        "006",
        scene,
        scene,
        "review",
        "Blurry: excessive defocus on print interior",
        noise0=0.4,
        noise1=0.5,
    )

    # 007: strong diffused-LED specular reflection across the print.
    texture = make_photo_texture(1000, 667, seed=66, style=5)
    center = (830.0, 600.0)
    scene = _scene(
        [texture],
        [(center, 840, -3.0)],
        seed=107,
        glare=(center, (178, 86)),
    )
    _pair("007", scene, scene, "review", "Glare: large clipped reflection on print interior")

    # 008: same burst base/time but two visibly different photographs.
    texture0 = make_photo_texture(1000, 667, seed=77, style=6)
    texture1 = make_photo_texture(667, 1000, seed=88, style=7)
    scene0 = _scene([texture0], [((690, 600), 720, -5.0)], seed=108)
    scene1 = _scene([texture1], [((900, 600), 450, 6.0)], seed=109)
    _pair(
        "008",
        scene0,
        scene1,
        "distinct",
        "Close in time with matching _0/_1 base, but different photos; must not deduplicate",
        blur1=0.15,
    )

    background = _capture(_board_base(_BOARD_WIDTH, _BOARD_HEIGHT), seed=777, noise_sigma=1.2)
    background_path = root / "background.jpg"
    _save_jpeg(background_path, background, base_time - timedelta(hours=1), "0", quality=92)

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


__all__ = ["generate_sample_dataset", "make_board", "make_photo_texture"]

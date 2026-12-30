"""Perceptual hashing and burst-aware duplicate grouping."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

_BURST_STEM = re.compile(r"^(?P<base>.+)_(?P<slot>[01])$", re.IGNORECASE)


@dataclass(frozen=True)
class HashRecord:
    """Capture order metadata and perceptual hashes for one input image."""

    id: str
    capture_time: datetime
    phash: int
    dhash: int
    burst_base: Optional[str] = None


@dataclass
class DuplicateAnalysis:
    """Groups of near-identical captures plus burst-pair diagnostics."""

    groups: list[list[str]]
    burst_pairs: list[tuple[str, str, float, bool]]


def burst_base_for_path(path: Path | str) -> Optional[str]:
    """Return the shared base name for Open Camera ``_0``/``_1`` burst files."""

    stem = Path(path).stem
    match = _BURST_STEM.match(stem)
    return match.group("base") if match else None


def perceptual_hashes(image_bgr: np.ndarray) -> tuple[int, int]:
    """Compute a 64-bit DCT perceptual hash and a 64-bit difference hash."""

    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Cannot hash an empty image")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low = dct[:8, :8].flatten()
    median = float(np.median(low[1:]))  # exclude DC from the median
    phash_bits = low > median
    phash = 0
    for index, bit in enumerate(phash_bits):
        if bit:
            phash |= 1 << index

    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    differences = resized[:, 1:] > resized[:, :-1]
    dhash = 0
    for index, bit in enumerate(differences.flatten()):
        if bit:
            dhash |= 1 << index
    return int(phash), int(dhash)


def hamming_similarity(first: int, second: int) -> float:
    return 1.0 - float((int(first) ^ int(second)).bit_count()) / 64.0


def duplicate_similarity(first: HashRecord, second: HashRecord) -> float:
    """Combined pHash (60%) and dHash (40%) similarity in [0, 1]."""

    return 0.6 * hamming_similarity(first.phash, second.phash) + 0.4 * hamming_similarity(
        first.dhash, second.dhash
    )


def _burst_slot(record_id: str) -> int:
    stem = Path(record_id).stem
    match = _BURST_STEM.match(stem)
    if match:
        return int(match.group("slot"))
    return 0


def analyze_duplicates(
    records: Sequence[HashRecord], threshold: float
) -> DuplicateAnalysis:
    """Group near-identical captures without grouping merely by time.

    Two kinds of candidate pairs are compared:

    * consecutive captures in capture-time order (this catches repeated frames
      of the same photo held across intervals), and
    * explicit Open Camera burst pairs with the same base name and ``_0``/``_1``
      suffix, even if another file sorts between them.

    An edge is added only when perceptual similarity meets ``threshold``.
    Connected components of those edges become duplicate groups. Files captured
    close together but visually different never share an edge and stay separate.
    """

    ordered = sorted(records, key=lambda record: (record.capture_time, record.id))
    if not ordered:
        return DuplicateAnalysis(groups=[], burst_pairs=[])
    position = {record.id: index for index, record in enumerate(ordered)}
    parent = list(range(len(ordered)))

    def _find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def _union(first: int, second: int) -> None:
        root_a = _find(first)
        root_b = _find(second)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    # Consecutive captures in capture-time order.
    for index in range(1, len(ordered)):
        if duplicate_similarity(ordered[index - 1], ordered[index]) >= threshold:
            _union(index - 1, index)

    # Explicit _0/_1 burst pairs.
    burst_groups: dict[str, list[HashRecord]] = {}
    for record in ordered:
        base = record.burst_base or burst_base_for_path(record.id)
        if base is not None:
            burst_groups.setdefault(base, []).append(record)
    burst_pairs: list[tuple[str, str, float, bool]] = []
    for base in sorted(burst_groups):
        members = sorted(burst_groups[base], key=lambda record: (_burst_slot(record.id), record.id))
        if len(members) < 2:
            continue
        for first_index in range(len(members)):
            for second_index in range(first_index + 1, len(members)):
                first = members[first_index]
                second = members[second_index]
                similarity = duplicate_similarity(first, second)
                matched = similarity >= threshold
                burst_pairs.append((first.id, second.id, similarity, matched))
                if matched:
                    _union(position[first.id], position[second.id])

    components: dict[int, list[HashRecord]] = {}
    for record in ordered:
        components.setdefault(_find(position[record.id]), []).append(record)
    groups = [
        [record.id for record in sorted(members, key=lambda item: (item.capture_time, item.id))]
        for members in sorted(
            components.values(),
            key=lambda members: min(item.capture_time for item in members),
        )
    ]
    return DuplicateAnalysis(groups=groups, burst_pairs=burst_pairs)


def find_duplicate_groups(records: Iterable[HashRecord], threshold: float) -> list[list[str]]:
    """Convenience wrapper returning only the duplicate groups."""

    return analyze_duplicates(list(records), threshold).groups

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from scanner.deduplication import (
    HashRecord,
    analyze_duplicates,
    burst_base_for_path,
    hamming_similarity,
    perceptual_hashes,
)
from scanner.synthetic import make_photo_texture


def _record(
    record_id: str,
    when: datetime,
    phash: int,
    dhash: int,
    burst: bool = True,
) -> HashRecord:
    base = None
    if burst:
        stem = record_id.rsplit(".", 1)[0]
        if stem.endswith("_0") or stem.endswith("_1"):
            base = stem[:-2]
    return HashRecord(
        id=record_id, capture_time=when, phash=phash, dhash=dhash, burst_base=base
    )


def test_burst_base_parsing() -> None:
    assert burst_base_for_path("IMG_20261230_142653_0.jpg") == "IMG_20261230_142653"
    assert burst_base_for_path("IMG_20261230_142653_1.JPG") == "IMG_20261230_142653"
    assert burst_base_for_path("IMG_20261230_142653.jpg") is None
    assert burst_base_for_path("stack_2.jpg") is None


def test_burst_pair_grouped_and_mismatched_pair_kept_separate() -> None:
    t0 = datetime(2026, 1, 1, 10, 0, 0)
    same = 0xAAAAAAAAAAAAAAAA
    other = 0x5555555555555555
    records = [
        _record("burst_001_0.jpg", t0, same, same),
        _record("burst_001_1.jpg", t0 + timedelta(milliseconds=200), same, same),
        _record("burst_002_0.jpg", t0 + timedelta(seconds=10), other, other),
        _record("burst_002_1.jpg", t0 + timedelta(seconds=10, milliseconds=300), 0x0F0F0F0F0F0F0F0F, 0x3333333333333333),
        _record("burst_003_0.jpg", t0 + timedelta(seconds=20), 0xF0F0F0F0F0F0F0F0, 0xFFFF0000FFFF0000),
    ]
    analysis = analyze_duplicates(records, threshold=0.90)
    groups = [sorted(group) for group in analysis.groups]
    assert ["burst_001_0.jpg", "burst_001_1.jpg"] in groups
    assert ["burst_002_0.jpg"] in groups
    assert ["burst_002_1.jpg"] in groups
    assert ["burst_003_0.jpg"] in groups
    pair_lookup = {(a, b): (similarity, matched) for a, b, similarity, matched in analysis.burst_pairs}
    assert pair_lookup[("burst_001_0.jpg", "burst_001_1.jpg")][1] is True
    assert pair_lookup[("burst_001_0.jpg", "burst_001_1.jpg")][0] == 1.0
    assert pair_lookup[("burst_002_0.jpg", "burst_002_1.jpg")][1] is False


def test_same_time_or_adjacent_time_alone_never_groups_images() -> None:
    when = datetime(2026, 1, 1, 10, 0, 0)
    records = [
        _record("burst_a_0.jpg", when, 0xAAAAAAAAAAAAAAAA, 0xAAAAAAAAAAAAAAAA),
        _record("burst_a_1.jpg", when, 0x5555555555555555, 0x5555555555555555),
        _record("burst_b_0.jpg", when + timedelta(milliseconds=50), 0x3333333333333333, 0x3333333333333333),
        _record("burst_b_1.jpg", when + timedelta(seconds=10), 0xAAAAAAAAAAAAAAAA, 0xAAAAAAAAAAAAAAAA),
    ]
    analysis = analyze_duplicates(records, threshold=0.90)
    groups = {tuple(sorted(group)) for group in analysis.groups}
    # burst_b_1 contains the same hash as burst_a_0 but is not consecutive to
    # it and does not share a burst base, so they remain independent.
    assert groups == {
        ("burst_a_0.jpg",),
        ("burst_a_1.jpg",),
        ("burst_b_0.jpg",),
        ("burst_b_1.jpg",),
    }


def test_consecutive_repeat_without_burst_suffix_is_grouped() -> None:
    when = datetime(2026, 1, 1, 10, 0, 0)
    same = 0x1234567890ABCDEF
    records = [
        _record("photo_001.jpg", when, same, same, burst=False),
        _record("photo_002.jpg", when + timedelta(seconds=10), same, same, burst=False),
    ]
    groups = analyze_duplicates(records, threshold=0.92).groups
    assert [sorted(group) for group in groups] == [["photo_001.jpg", "photo_002.jpg"]]


def test_hamming_similarity_and_perceptual_hashes() -> None:
    assert hamming_similarity(0, 0) == 1.0
    assert hamming_similarity(0, (1 << 64) - 1) == 0.0
    first = make_photo_texture(480, 320, seed=9, style=0)
    brighter = np.clip(first.astype(np.float32) * 1.03 + 2.0, 0, 255).astype(np.uint8)
    different = make_photo_texture(480, 320, seed=91, style=5)
    hash_first = perceptual_hashes(first)
    hash_brighter = perceptual_hashes(brighter)
    hash_different = perceptual_hashes(different)
    assert all(0 <= value < (1 << 64) for value in (*hash_first, *hash_brighter, *hash_different))
    similar_score = 0.6 * hamming_similarity(hash_first[0], hash_brighter[0]) + 0.4 * hamming_similarity(hash_first[1], hash_brighter[1])
    different_score = 0.6 * hamming_similarity(hash_first[0], hash_different[0]) + 0.4 * hamming_similarity(hash_first[1], hash_different[1])
    assert similar_score >= 0.90
    assert different_score < 0.90

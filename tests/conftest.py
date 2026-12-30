from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def sample_data(project_root: Path) -> Path:
    root = project_root / "sample_data"
    input_dir = root / "input"
    if not input_dir.is_dir() or len(list(input_dir.glob("*.jpg"))) < 16:
        from scanner.synthetic import generate_sample_dataset

        generate_sample_dataset(root)
    return root

#!/usr/bin/env python3
"""Generate the synthetic sample dataset under ``sample_data/``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scanner.synthetic import generate_sample_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "sample_data"),
        help="Destination folder (default: project sample_data/)",
    )
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    manifest = generate_sample_dataset(output)
    print(f"Generated {sum(len(g['files']) for g in manifest['groups'])} images in {output / 'input'}")
    print(f"Background reference: {output / manifest['background_reference']}")
    print("Run the batch with:")
    print(
        f"  python -m scanner.processor --input {output / 'input'} "
        f"--output sample_output --background {output / manifest['background_reference']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

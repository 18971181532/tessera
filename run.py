#!/usr/bin/env python3
"""Run tessera from a checkout, with no installation step."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tessera.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

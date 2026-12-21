#!/usr/bin/env python3
"""Zero-install launcher for pd-bench: `python3 run.py -c configs/quickstart.yaml`."""

import sys
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pd_bench.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

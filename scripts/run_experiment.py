#!/usr/bin/env python3
"""Train + evaluate + write results.json and docs/images figures."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from poultry_rl.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

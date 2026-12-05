#!/usr/bin/env python3
"""Run from this folder:  python spillway.py <command> ..."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spillway.cli import main

main()

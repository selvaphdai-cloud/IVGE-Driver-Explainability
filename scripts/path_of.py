#!/usr/bin/env python3
"""Print a path from configs/paths.json (used by the pipeline scripts). Usage: python scripts/path_of.py state_farm_images"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ivge.paths import PATHS
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("key"); print(getattr(PATHS, ap.parse_args().key))

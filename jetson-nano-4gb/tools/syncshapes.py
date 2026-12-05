"""Copy completed resolution-specific exports between mounted directories."""
import argparse
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
args.destination.mkdir(parents=True, exist_ok=True)
for artifact in sorted(args.source.glob("*x*.diff")):
    target = args.destination / artifact.name
    if not target.exists():
        shutil.copyfile(artifact, target)

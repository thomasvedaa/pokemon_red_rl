"""Record a random episode without opening a window."""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
python = ROOT / ".venv/bin/python"
if __name__ == "__main__" and sys.prefix == sys.base_prefix and python.is_file():
    os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])

from src.replay.episode import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    folder = ROOT / "runs" / "random" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    score = run(folder, args.steps, args.seed)
    print(f"Reward {score:g} | Saved {folder}")

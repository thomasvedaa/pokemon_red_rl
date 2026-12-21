"""Check winner-only replay recording across consecutive generations."""

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import train
from src.environment.environment import ROM_PATH, STATE_PATH
from src.replay.session import session


@unittest.skipUnless(ROM_PATH.exists() and STATE_PATH.exists(), "Local game required")
class EvolutionTest(unittest.TestCase):
    def test_fast_generations(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(train, "ROOT", Path(tmp)):
            train.train(Namespace(agents=4, workers=2, generations=2, steps=12,
                                  seed=42, model=None, fast=True))
            train.train(Namespace(agents=1, workers=1, generations=1, steps=4,
                                  seed=42, model=None, fast=False))
            self.assertTrue((Path(tmp) / "runs/evolution/run1/gen-0001/ranking.json").exists())
            for generation in (1, 2):
                folder = Path(tmp) / "runs/fast_evolution/run1" / f"gen-{generation:04d}"
                rows = json.loads((folder / "ranking.json").read_text())
                self.assertEqual(len(rows), 4)
                winner = folder / rows[0]["agent"]
                self.assertEqual(list(folder.glob("*/session.json")), [winner / "session.json"])
                self.assertTrue((winner / "model.npy").exists())
                self.assertTrue((winner / "report.html").exists())
                stats = json.loads((winner / "session.json").read_text())["stats"]
                self.assertEqual(stats["total_reward"], rows[0]["reward"])
                session(winner, playback=True, headless=True)

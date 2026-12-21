"""Optional smoke test for PPO training, checkpoint loading and playback."""

import importlib.util
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from src.environment.environment import ROM_PATH, STATE_PATH


@unittest.skipUnless(importlib.util.find_spec("stable_baselines3") and ROM_PATH.exists()
                     and STATE_PATH.exists(), "PPO dependencies and local game required")
class PPOTest(unittest.TestCase):
    def test_checkpoint(self):
        import train_ppo
        from src.replay.session import session

        with tempfile.TemporaryDirectory() as tmp, patch.object(train_ppo, "ROOT", Path(tmp)):
            train_ppo.train(Namespace(envs=1, steps=8, updates=11, rollout=8, seed=42))
            root = Path(tmp) / "runs/ppo/run1"
            self.assertTrue((root / (root / "best.txt").read_text().strip()).is_dir())
            self.assertEqual(sorted(p.name for p in root.glob("update-*")),
                             ["update-000010", "update-000011"])
            folder = root / "update-000010"
            model = train_ppo.PPO.load(folder / "model.zip", device="cpu")
            self.assertEqual(model.num_timesteps, 80)
            session(folder, playback=True, headless=True)
            history = (root / "scores.csv").read_bytes()
            train_ppo.train(Namespace(resume=root, updates=12))
            self.assertTrue((root / "scores.csv").read_bytes().startswith(history))
            latest = root / "update-000012"
            resumed = train_ppo.PPO.load(latest / "model.zip", device="cpu")
            self.assertEqual(resumed.num_timesteps, 96)
            self.assertGreater(resumed._n_updates, model._n_updates)
            session(latest, playback=True, headless=True)

    def test_memory_checkpoint(self):
        import train_ppo
        from src.replay.session import session

        with tempfile.TemporaryDirectory() as tmp, patch.object(train_ppo, "ROOT", Path(tmp)):
            train_ppo.train(Namespace(memory=True, envs=1, steps=6, updates=1, rollout=8, seed=42))
            root = Path(tmp) / "runs/ppo/run1"
            train_ppo.train(Namespace(resume=root, updates=2))
            folder = root / "update-000002"
            result = json.loads((folder / "evaluation.json").read_text())
            episodes = result["episodes"]
            self.assertEqual(json.loads((root / "config.json").read_text())["wild_hp_limit"], 50)
            for key in ("pickup", "delivery"):
                self.assertEqual(result[key + "_rate"], 0)
                self.assertFalse(any(r[key] for r in episodes))
                self.assertIn(key + "_rate", (root / "scores.csv").read_text().splitlines()[0])
            self.assertIn("Parcel collected 0%", (folder / "report.html").read_text())
            self.assertEqual([r["seed"] for r in episodes], list(range(43, 48)))
            self.assertAlmostEqual(result["mean_reward"], sum(r["reward"] for r in episodes) / 5)
            replay = json.loads((folder / "session.json").read_text())
            self.assertEqual(replay["stats"]["total_reward"], max(r["reward"] for r in episodes))
            self.assertEqual(replay["seed"], result["replay_seed"])
            model = train_ppo.RecurrentPPO.load(folder / "model.zip", device="cpu")
            self.assertEqual(model.num_timesteps, 16)
            session(folder, playback=True, headless=True)

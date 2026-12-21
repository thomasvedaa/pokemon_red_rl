"""Train one CPU PPO CNN across headless emulators and record checkpoint evaluations."""

import argparse
import csv
import json
import os
import sys
from functools import partial
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
python = ROOT / ".venv/bin/python"
if __name__ == "__main__" and sys.prefix == sys.base_prefix and python.is_file():
    os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch

from src.environment.environment import PokemonRedEnv
from src.replay.episode import run
from src.replay.evaluation import COLUMNS, evaluate_seeds
from src.run_paths import create_run


class Progress(BaseCallback):
    def _on_step(self):
        if sys.stdout.isatty() and (self.n_calls % 16 == 0 or self.num_timesteps == self.total):
            fraction = self.num_timesteps / self.total
            filled = int(24 * fraction)
            print(f"\rTraining [{'#'*filled}{'-'*(24-filled)}] {fraction:6.1%} "
                  f"{self.num_timesteps}/{self.total}", end="", flush=True)
        return True


def evaluate(model, folder, steps, seed, combat=True, guard=True, shaping=True, simple=False, wild_hp_limit=None):
    state = None

    def act(obs):
        nonlocal state
        action, state = model.predict(obs, state=state, deterministic=False)
        return int(action.item())

    # Evaluation uses a fixed sampling stream without changing the training RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return run(folder, steps, seed, policy=act, memory=isinstance(model, RecurrentPPO),
                   legacy=model.action_space.n == 8, combat=combat, guard=guard, shaping=shaping, simple=simple, wild_hp_limit=wild_hp_limit)


SAVE_INTERVAL = 10


def train(args):
    columns = COLUMNS
    resume = getattr(args, "resume", None)
    completed = 0
    best = float("-inf")
    if resume:
        root = Path(resume).resolve()
        config = json.loads((root / "config.json").read_text())
        for key in ("envs", "steps", "rollout", "seed"):
            setattr(args, key, config[key])
        with (root / "scores.csv").open(newline="") as scores:
            reader = csv.DictReader(scores)
            rows = list(reader)
            # Preserve the existing CSV schema when resuming older runs.
            columns = (reader.fieldnames or [])[4:]
        if not rows:
            raise SystemExit("No saved updates to resume.")
        completed = int(rows[-1]["update"])
        best = max(float(row["evaluation_reward"]) for row in rows)
        checkpoint = root / f"update-{completed:06d}" / "model.zip"
        if not checkpoint.is_file() or args.updates <= completed:
            raise SystemExit(f"Check {checkpoint} and use --updates greater than {completed}.")
        if any(int(p.name[7:]) > completed for p in root.glob("update-*") if p.name[7:].isdigit()):
            raise SystemExit("Newer update folders exist outside scores.csv. Check the run before resuming.")

    memory = (config["algorithm"] == "RecurrentPPO" if resume
              else getattr(args, "memory", False))
    algorithm = RecurrentPPO if memory else PPO
    policy = "MultiInputLstmPolicy" if memory else "CnnPolicy"
    legacy = bool(resume and config.get("env_version", 1) == 1)
    combat = not resume or config.get("env_version", 1) >= 3
    guard = not resume or config.get("env_version", 1) >= 4
    shaping = not resume or config.get("env_version", 1) >= 5
    simple = not resume or config.get("env_version", 1) >= 6
    # At 0.1 reward per HP, 50 wild HP pay at most 5 points per map.
    wild_hp_limit = config.get("wild_hp_limit") if resume else 50
    factory = partial(PokemonRedEnv, max_steps=args.steps, memory=memory, legacy=legacy, combat=combat, guard=guard, shaping=shaping, simple=simple, wild_hp_limit=wild_hp_limit)
    factories = [factory] * args.envs
    env = (DummyVecEnv(factories) if args.envs == 1 else
           SubprocVecEnv(factories, start_method="fork"))
    try:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        size = args.envs * args.rollout
        batch = gcd(128, size)
        if resume:
            model = algorithm.load(checkpoint, env=env, device="cpu", force_reset=True)
            if model.num_timesteps != completed * size or model.n_steps != args.rollout:
                raise SystemExit("Checkpoint and run configuration disagree.")
            print(f"Resuming update {completed} at {model.num_timesteps} steps. Best: {best:g}")
            config["updates"] = args.updates
        else:
            model = algorithm(policy, env, n_steps=args.rollout,
                        policy_kwargs={"lstm_hidden_size": 128} if memory else {},
                        batch_size=batch if batch >= 16 else min(128, size),
                        n_epochs=4, ent_coef=0.03, learning_rate=0.0001,
                        seed=args.seed, device="cpu")
            root = create_run(ROOT / "runs" / "ppo")
            config = dict(vars(args), env_version=7, wild_hp_limit=wild_hp_limit, evaluation_seeds=[(args.seed+i) % 2**32 for i in range(1, 6)], save_interval=SAVE_INTERVAL, algorithm=algorithm.__name__, policy=policy,
                          batch_size=model.batch_size, epochs=model.n_epochs,
                          learning_rate=model.learning_rate, entropy=model.ent_coef)
        seeds = config.get("evaluation_seeds", [])
        config.pop("resume", None)
        config.pop("prepare", None)
        pending = root / "config.tmp"
        pending.write_text(json.dumps(config, indent=2))
        pending.replace(root / "config.json")
        print(f"{root} | {size} training steps per update", flush=True)
        progress = Progress()
        progress.total = args.updates * size
        with (root / "scores.csv").open("a" if resume else "w", newline="") as output:
            writer = csv.writer(output)
            if not resume:
                writer.writerow(["update", "training_steps", "evaluation_reward", "best_reward"] + (COLUMNS if seeds else []))
            first = 0 if not resume and getattr(args, "prepare", False) else completed + 1
            for update in range(first, args.updates + 1):
                if update:
                    model.learn(total_timesteps=size, reset_num_timesteps=False, callback=progress)
                    if update % SAVE_INTERVAL and update != args.updates:
                        continue
                folder = root / f"update-{update:06d}"
                print(f"\nUpdate {update}/{args.updates} | Recording evaluation...", flush=True)
                with TemporaryDirectory(dir=root) as tmp:
                    staged = Path(tmp) / folder.name
                    extra = []
                    if seeds:
                        record = partial(evaluate, model, steps=args.steps, simple=True, wild_hp_limit=wild_hp_limit)
                        summary = evaluate_seeds(staged, seeds, lambda path, seed: record(path, seed=seed))
                        reward = summary["mean_reward"]
                        extra = [summary[k] for k in columns]
                        print(f"Range {summary['min_reward']:g} to {summary['max_reward']:g} | "
                              f"Rival {summary['rival_win_rate']:.0%} | Route 1 {summary['route1_rate']:.0%} | "
                              f"Viridian {summary['viridian_rate']:.0%} | "
                              f"Parcel collected {summary['pickup_rate']:.0%} | "
                              f"Delivered {summary['delivery_rate']:.0%}")
                    else:
                        reward = evaluate(model, staged, args.steps, args.seed, combat=combat,
                                          guard=guard, shaping=shaping, simple=simple, wild_hp_limit=wild_hp_limit)
                    model.save(staged / "model.zip")
                    staged.rename(folder)
                if reward > best:
                    best = reward
                    (root / "best.txt").write_text(folder.name + "\n")
                writer.writerow([update, model.num_timesteps, reward, best] + extra)
                output.flush()
                print(f"{'Mean' if seeds else 'Reward'} {reward:g} | Best {best:g}", flush=True)
                if getattr(args, "prepare", False):
                    break
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", action="store_true",
                        help="Use RecurrentPPO with a visit map and action history for new runs")
    parser.add_argument("--prepare", action="store_true", help="Only record the initial policy")
    parser.add_argument("--resume", type=Path, help="Existing PPO run directory. Reuse saved settings.")
    parser.add_argument("--updates", type=int, help="PPO updates (save every 10 and at the end)")
    parser.add_argument("--envs", type=int, default=8, help="Parallel training emulators")
    parser.add_argument("--steps", type=int, default=1000, help="Episode length limit")
    parser.add_argument("--rollout", type=int, default=256, help="Steps per emulator per update")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.resume and args.prepare:
        parser.error("Resume cannot be combined with --prepare.")
    if args.resume:
        if not (args.resume / "config.json").is_file():
            parser.error("--resume requires a PPO run directory containing config.json")
        if args.updates is None:
            args.updates = json.loads((args.resume / "config.json").read_text())["updates"]
    elif args.updates is None:
        args.updates = 10
    if min(args.updates, args.envs, args.steps, args.rollout) < 1 or args.envs * args.rollout < 2:
        parser.error("Use positive counts and at least two training samples per update.")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be an unsigned 32-bit integer.")
    train(args)

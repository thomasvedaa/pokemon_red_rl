"""Colab PPO trainer. Launch as a separate Python process from the repository."""
import argparse
import csv
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from shutil import copyfile, copytree, move
from subprocess import getoutput
from tempfile import TemporaryDirectory
from time import monotonic

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch
from train_ppo import (COLUMNS, PokemonRedEnv, RecurrentPPO, SubprocVecEnv,
                       create_run, evaluate, evaluate_seeds)

DRIVE = Path("/content/drive/MyDrive/pokemon_red_rl/runs/ppo")
RULES = dict(memory=True, simple=True, wild_hp_limit=50)


def evaluate_one(model_path, path, steps, seed):
    torch.set_num_threads(1)
    policy = RecurrentPPO.load(model_path, device="cpu")
    return evaluate(policy, path, steps, seed, simple=True, wild_hp_limit=50)


def checkpoint(model, pool, root, update, config):
    # Stage large files locally. Only the winner and checkpoint go to Drive.
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        dest = work / f"update-{update:06d}"
        weights = work / "model.zip"
        model.save(weights)
        seeds = config["evaluation_seeds"]
        jobs = {s: pool.submit(evaluate_one, weights, work / str(s), config["steps"], s)
                for s in seeds}

        def collect(path, seed):
            jobs[seed].result()
            (work / str(seed)).rename(path)

        result = evaluate_seeds(dest, seeds, collect)
        move(weights, dest / "model.zip")
        (dest / "training_steps.txt").write_text(str(model.num_timesteps))
        with TemporaryDirectory(dir=root) as upload:
            pending = Path(upload) / dest.name
            copytree(dest, pending, copy_function=copyfile)
            pending.rename(root / dest.name)
        return result


def restore_index(root):
    # Recover after an interruption between checkpoint publication and CSV writing.
    best = float("-inf")
    best_folder = None
    latest = None
    with (root / "scores.tmp").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["update", "training_steps", "evaluation_reward", "best_reward", *COLUMNS])
        for folder in sorted(root.glob("update-[0-9]*")):
            data = json.loads((folder / "evaluation.json").read_text())
            reward = data["mean_reward"]
            if reward > best:
                best = reward
                best_folder = folder.name
            writer.writerow([int(folder.name.split("-")[1]), int((folder / "training_steps.txt").read_text()),
                             reward, best, *[data[k] for k in COLUMNS]])
            latest = folder
    (root / "scores.tmp").replace(root / "scores.csv")
    if best_folder:
        (root / "best.txt").write_text(best_folder + "\n")
    return latest, best


def train(args, output=DRIVE, device="cuda"):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable. Select a GPU runtime.")
        if not args.benchmark and not Path("/content/drive/MyDrive").is_dir():
            raise SystemExit("Mount Google Drive first.")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("GPU", torch.cuda.get_device_name(0))
    torch.set_num_threads(1)
    if args.resume:
        root = args.resume.resolve()
        cfg = json.loads((root / "config.json").read_text())
        if cfg.get("trainer") != "colab-v1":
            raise SystemExit("Resume only runs made with this Colab trainer.")
    else:
        cfg = dict(trainer="colab-v1", algorithm="RecurrentPPO", policy="MultiInputLstmPolicy",
                   env_version=7, wild_hp_limit=50, memory=True, seed=42, evaluation_seeds=list(range(43,48)),
                   envs=args.envs, steps=args.steps, rollout=args.rollout, batch_size=args.batch,
                   lstm_hidden_size=256, learning_rate=1e-4, epochs=4, entropy=0.03, save_interval=10,
                   updates=args.updates, device=device)
        root = None
    size = cfg["envs"] * cfg["rollout"]
    if size % cfg["batch_size"] or cfg["batch_size"] < 2:
        raise SystemExit("Batch size must divide envs * rollout and be at least 2.")
    if args.benchmark:
        if root:
            raise SystemExit("Benchmarks run on fresh weights only.")
    elif root is None:
        root = create_run(output)
        (root / "config.json").write_text(json.dumps(cfg, indent=2))
    latest, best = restore_index(root) if root else (None, float("-inf"))
    completed = int(latest.name.split("-")[1]) if latest else 0
    if root:
        print("Run", root, "| Resume with --resume", root, flush=True)
    if completed >= args.updates:
        print("Target already reached.")
        return
    if root and cfg["updates"] != args.updates:
        cfg["updates"] = args.updates
        (root / "config.tmp").write_text(json.dumps(cfg, indent=2))
        (root / "config.tmp").replace(root / "config.json")

    # Share imports from a clean server process, never fork the CUDA process.
    mp.set_forkserver_preload(["train_ppo"])
    factory = partial(PokemonRedEnv, max_steps=cfg["steps"], **RULES)
    env = SubprocVecEnv([factory] * cfg["envs"], start_method="forkserver")
    try:
        if latest:
            model = RecurrentPPO.load(latest / "model.zip", env=env, device=device, force_reset=True)
            if model.num_timesteps != completed * size:
                raise RuntimeError("Checkpoint step count mismatch.")
        else:
            model = RecurrentPPO(cfg["policy"], env, device=device, seed=cfg["seed"],
                n_steps=cfg["rollout"], batch_size=cfg["batch_size"], n_epochs=cfg["epochs"],
                learning_rate=cfg["learning_rate"], ent_coef=cfg["entropy"],
                policy_kwargs={"lstm_hidden_size": cfg["lstm_hidden_size"]})
        print(f"{model.device} | {size} steps/update | {cfg['envs']} emulators", flush=True)
        with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context("forkserver")) as pool:
            for i in range(completed + 1, args.updates + 1):
                start = monotonic()
                model.learn(total_timesteps=size, reset_num_timesteps=False)
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed = monotonic() - start
                gpu = ""
                if device == "cuda":
                    peak = torch.cuda.max_memory_allocated() / 2**30
                    util = getoutput("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader")
                    gpu = f" | GPU snapshot {util} | peak allocated {peak:.2f} GiB"
                print(f"Update {i}/{args.updates} | {model.num_timesteps} steps | "
                      f"{size/elapsed:.1f} steps/s | {elapsed:.1f}s{gpu}", flush=True)
                if args.benchmark or (i % cfg["save_interval"] and i != args.updates):
                    continue
                print("Evaluating five seeds in parallel...", flush=True)
                result = checkpoint(model, pool, root, i, cfg)
                reward = result["mean_reward"]
                if reward > best:
                    best = reward
                    (root / "best.txt").write_text(f"update-{i:06d}\n")
                with (root / "scores.csv").open("a", newline="") as output_file:
                    csv.writer(output_file).writerow([i, model.num_timesteps, reward, best,
                                                      *[result[k] for k in COLUMNS]])
                print(f"Mean {result['mean_reward']:.2f} | Best {best:.2f} | "
                      f"Rival {result['rival_win_rate']:.0%} | Route 1 {result['route1_rate']:.0%} | "
                      f"Viridian {result['viridian_rate']:.0%} | Parcel {result['pickup_rate']:.0%} | "
                      f"Delivered {result['delivery_rate']:.0%}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--rollout", type=int, default=512)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--steps", type=int, default=10000)
    args = parser.parse_args()
    if args.updates is None:
        args.updates = 2 if args.benchmark else 600
    if min(args.updates, args.envs, args.rollout, args.batch, args.steps) < 1:
        parser.error("Use positive counts.")
    train(args)

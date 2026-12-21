"""Evolve small visual policies and archive ranked headless episodes."""

import argparse
import json
import os
import sys
from shutil import get_terminal_size
from multiprocessing import Array
from time import monotonic
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parent
python = ROOT / ".venv/bin/python"
if __name__ == "__main__" and sys.prefix == sys.base_prefix and python.is_file():
    os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from src.environment.environment import PokemonRedEnv
from src.replay.episode import choose_action, run
from src.run_paths import create_run


def init_worker(counters):
    global progress
    progress = counters


FAST_RULES = dict(simple=True, wild_hp_limit=50)


def evaluate(index, folder, steps, seed, weights, fast):
    def update(step):
        progress[index] = step

    if not fast:
        return run(folder, steps, seed, weights, progress=update), None

    # Keep one byte per decision. Only the winner needs frame-by-frame rendering.
    rng = np.random.default_rng(seed)
    actions = bytearray()
    with PokemonRedEnv(max_steps=steps, **FAST_RULES) as env:
        obs, _ = env.reset(seed=seed)
        while True:
            action = choose_action(obs, weights, rng)
            actions.append(action)
            obs, _, terminated, truncated, info = env.step(action)
            if len(actions) % 16 == 0:
                update(len(actions))
            if terminated or truncated:
                return info["total_reward"], bytes(actions)


def bar(fraction, width):
    filled = int(width * fraction)
    return f"[{'#' * filled}{'-' * (width - filled)}] {fraction:5.1%}"


def track(jobs, counters, generation, args, start):
    interactive = sys.stdout.isatty()
    pending = set(jobs)
    while pending:
        done, pending = wait(pending, timeout=0.25)
        for job in done:
            job.result()  # Surface worker errors before reporting completion.
        if pending and not interactive:
            continue
        # Early termination also completes an agent's budget.
        steps = sum(counters[i] if job in pending else args.steps
                    for i, job in enumerate(jobs))
        fraction = steps / (args.agents * args.steps)
        total = (generation - 1 + fraction) / args.generations
        elapsed = monotonic() - start
        eta = int(elapsed * (1 - total) / total) if total else None
        remaining = f"{eta // 60}:{eta % 60:02d}" if eta is not None else "--:--"
        width = max(3, min(15, (get_terminal_size().columns - 52) // 2))
        line = (f"Run {bar(total, width)}  Gen {generation}/{args.generations} {bar(fraction, width)}"
                f"  ETA {remaining}")
        print(line, end="\r" if pending else "\n", flush=True)


def train(args):
    rng = np.random.default_rng(args.seed)
    population = rng.normal(0, 0.05, (args.agents, 7, 361))
    if args.model:
        parent = np.load(args.model, allow_pickle=False)
        if parent.shape == (8, 361):
            parent = parent[:-1]  # Drop the old Start output.
        if parent.shape != (7, 361):
            raise ValueError("Expected a 7 x 361 policy.")
        population *= 0.3
        population += parent
        population[0] = parent

    algorithm = "fast_evolution" if args.fast else "evolution"
    root = create_run(ROOT / "runs" / algorithm)
    (root / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(root, flush=True)
    start = monotonic()
    counters = Array("q", args.agents)
    with ProcessPoolExecutor(max_workers=min(args.agents, args.workers),
                             initializer=init_worker, initargs=(counters,)) as pool:
        for generation in range(1, args.generations + 1):
            folder = root / f"gen-{generation:04d}"
            # Common sampling noise makes the elite directly comparable across generations.
            counters[:] = [0] * args.agents
            jobs = [pool.submit(evaluate, i, folder / f"agent-{i+1:03d}", args.steps,
                                args.seed, weights, args.fast) for i, weights in enumerate(population)]
            track(jobs, counters, generation, args, start)
            scores = [job.result()[0] for job in jobs]
            ranked = sorted(range(args.agents), key=scores.__getitem__, reverse=True)
            rows = [dict(agent=f"agent-{i+1:03d}", reward=scores[i]) for i in ranked]
            if args.fast:
                winner = ranked[0]
                print(f"Recording {rows[0]['agent']}...", flush=True)
                actions = jobs[winner].result()[1]
                score = run(folder / rows[0]["agent"], args.steps, args.seed, population[winner],
                            recorded_actions=actions, **FAST_RULES)
                if score != scores[winner]:
                    raise RuntimeError("Winner replay score differs from the evaluated score.")
            pending = folder / "ranking.tmp"
            pending.write_text(json.dumps(rows, indent=2))
            pending.replace(folder / "ranking.json")
            print(f"Generation {generation}: {rows[0]['agent']} | Best {max(scores):g} | "
                  f"Mean {np.mean(scores):.2f}", flush=True)
            elite = population[ranked[0]].copy()
            parents = rng.choice(ranked[:max(1, args.agents // 4)], size=args.agents)
            population = population[parents] + rng.normal(0, 0.015, population.shape)
            population[0] = elite


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in dict(generations=3, agents=12, workers=12, steps=1000, seed=42).items():
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument("--fast", action="store_true",
                        help="Use capped wild damage and record only the generation winner.")
    parser.add_argument("--model", help="Start from a saved model.npy")
    args = parser.parse_args()
    if min(args.generations, args.agents, args.workers, args.steps) < 1 or args.seed < 0:
        parser.error("Use positive counts and a nonnegative seed.")
    train(args)

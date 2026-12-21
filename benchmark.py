"""Measure end-to-end headless Gymnasium rollout throughput on Linux."""

import argparse
import csv
import os
from datetime import datetime
from contextlib import closing
from statistics import median
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv

from src.environment.environment import PokemonRedEnv, ROOT


def measure(count, seconds, repeats):
    # A single environment needs no subprocess or transport.
    factories = [PokemonRedEnv] * count
    vector = (SyncVectorEnv(factories) if count == 1 else
              AsyncVectorEnv(factories, context="fork", shared_memory=True))
    with closing(vector) as env:
        env.reset(seed=42)
        rng = np.random.default_rng(42)
        for _ in range(32):
            env.step(rng.integers(env.single_action_space.n, size=count))
        rates = []
        for _ in range(repeats):
            batches = 0
            start = perf_counter()
            while True:
                obs, rewards, _, _, _ = env.step(rng.integers(env.single_action_space.n, size=count))
                batches += 1
                elapsed = perf_counter() - start
                if elapsed >= seconds:
                    break
            assert obs.shape == (count, 4, 72, 80) and np.isfinite(rewards).all()
            rates.append(round(count * batches / elapsed, 2))
    return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 2, 4, 8, 12, 16, 32])
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.counts) < 1 or args.seconds <= 0 or args.repeats < 1:
        parser.error("Counts, seconds and repeats must be positive.")
    path = ROOT / "runs" / "benchmarks" / datetime.now().strftime("benchmark-%Y%m%d-%H%M%S.csv")
    path.parent.mkdir(exist_ok=True)
    print(path, flush=True)
    with path.open("x") as output:
        writer = csv.writer(output)
        writer.writerow(["envs", "median_steps_s", "per_env_steps_s", "batch_ms",
                         "seconds_per_trial", *[f"trial_{i+1}" for i in range(args.repeats)]])
        for count in args.counts:
            rates = measure(count, args.seconds, args.repeats)
            rate = median(rates)
            row = [count, round(rate, 2), round(rate/count, 2),
                   round(1000*count/rate, 2), args.seconds, *rates]
            print(row, flush=True)
            writer.writerow(row)
            output.flush()


if __name__ == "__main__":
    main()

"""Run and record a headless episode without limiting emulator speed."""

import hashlib
import json
import time
from importlib.metadata import version

import numpy as np

from src.environment.environment import PokemonRedEnv, ROM_PATH
from src.replay.report import write_report


def choose_action(obs, weights, rng):
    # Pool four grayscale frames into 9 x 10 tiles each.
    pixels = obs.reshape(4, 9, 8, 10, 8).mean(axis=(2, 4)).ravel()
    logits = weights[:, :-1] @ (pixels / 127.5 - 1) + weights[:, -1]
    return int(np.argmax(logits + rng.gumbel(size=len(logits))))


def run(folder, steps, seed, weights=None, progress=None, *, policy=None, memory=False, legacy=False, combat=True, guard=True, shaping=True, simple=False,
        wild_hp_limit=None, recorded_actions=None):
    rng = np.random.default_rng(seed)
    with PokemonRedEnv(max_steps=steps, memory=memory, legacy=legacy, combat=combat, guard=guard, shaping=shaping, simple=simple, wild_hp_limit=wild_hp_limit) as env:
        obs, info = env.reset(seed=seed)
        env.action_space.seed(seed)
        folder.mkdir(parents=True)
        if weights is not None:
            np.save(folder / "model.npy", weights)
        with (folder / "initial.state").open("wb") as state:
            env.pyboy.save_state(state)

        digest = hashlib.sha256()
        changes = {}
        frame = 0
        previous = None

        def record(button):
            nonlocal frame, previous
            if button != previous:
                changes[str(frame)] = [button] if button else []
                previous = button
            digest.update(env.pyboy.screen.ndarray.tobytes())
            frame += 1

        env.on_frame = record
        start = time.perf_counter()
        for step in range(steps):
            if recorded_actions is not None:
                action = recorded_actions[step]
            elif policy is not None:
                action = policy(obs)
            elif weights is not None:
                action = choose_action(obs, weights, rng)
            else:
                action = env.action_space.sample()
            obs, _, terminated, truncated, info = env.step(action)
            if progress is not None:
                progress(info["step"])
            if terminated or truncated:
                break
        if recorded_actions is not None and info["step"] != len(recorded_actions):
            raise RuntimeError("Winner replay ended before the final recorded action.")
        elapsed = time.perf_counter() - start
        info.update(env.episode.summary())
        info["steps_per_second"] = round(info["step"] / elapsed, 2)
        info["actions"] = {a or "wait": env.episode.actions[a or "wait"] for a in env.actions}
        data = {
            "agent": "recurrent_ppo" if memory else "ppo" if policy is not None else ("random" if weights is None else "evolution"), "seed": seed, "sound_emulated": False,
            "environment": {"rom": hashlib.sha256(ROM_PATH.read_bytes()).hexdigest(),
                            "pyboy": version("pyboy")},
            "frames": frame, "changes": changes, "video_hash": digest.hexdigest(),
            "stats": info,
        }

        write_report(folder, info)
        pending = folder / "session.tmp"
        pending.write_text(json.dumps(data))
        pending.replace(folder / "session.json")
        return info["total_reward"]

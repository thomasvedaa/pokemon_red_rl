"""Compare checkpoints on matched action seeds and retain the top replay."""

import json
from statistics import mean
from tempfile import TemporaryDirectory
from pathlib import Path

from .report import write_report

COLUMNS = ["min_reward", "max_reward", "rival_win_rate", "route1_rate",
           "viridian_rate", "furthest", "north_y", "replay_seed", "pickup_rate", "delivery_rate"]


def summarize_episode(data):
    stats = data["stats"]
    visits = stats["visits"]
    maps = {m for m, x, y, n in visits}
    north = min((y for m, x, y, n in visits if m == 12), default=None)
    route = [(40, "Oak's Lab"), (0, "Pallet Town"), (12, "Route 1"),
             (1, "Viridian City"), (13, "Route 2"), (51, "Viridian Forest"),
             (2, "Pewter City")]
    rank, label = max(((i, name) for i, (area, name) in enumerate(route) if area in maps),
                      default=(-1, "Unknown"))
    return dict(seed=data["seed"], reward=stats["total_reward"], steps=stats["step"],
                rival_win=bool(stats["rewards"]["rival_win"]), route1=12 in maps,
                pickup=bool(stats["rewards"]["pickup"]),
                delivery=bool(stats["rewards"]["delivery"]),
                viridian=1 in maps, rank=rank, furthest=label, north_y=north)


def evaluate_seeds(folder, seeds, record):
    rows = []
    with TemporaryDirectory(dir=folder.parent) as tmp:
        for i, seed in enumerate(seeds, 1):
            print(f"Evaluation {i}/{len(seeds)} | Seed {seed}", flush=True)
            path = Path(tmp) / str(seed)
            record(path, seed)
            rows.append(summarize_episode(json.loads((path / "session.json").read_text())))
        winner = max(rows, key=lambda row: row["reward"])
        (Path(tmp) / str(winner["seed"])).rename(folder)

    scores = [row["reward"] for row in rows]
    summary = dict(mean_reward=round(mean(scores), 6), min_reward=min(scores),
                   max_reward=max(scores), replay_seed=winner["seed"],
                   furthest=max(rows, key=lambda row: row["rank"])["furthest"],
                   north_y=min((r["north_y"] for r in rows if r["route1"]), default=None))
    for key in ("rival_win", "route1", "viridian", "pickup", "delivery"):
        summary[key + "_rate"] = mean(int(row[key]) for row in rows)
    summary["episodes"] = rows
    (folder / "evaluation.json").write_text(json.dumps(summary, indent=2))
    data = json.loads((folder / "session.json").read_text())
    data["evaluation_mean"] = summary["mean_reward"]
    (folder / "session.json").write_text(json.dumps(data))
    write_report(folder, data["stats"], summary)
    return summary

"""Browse local recordings and launch the PyBoy replay player."""

import json
import subprocess
import sys
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

from src.run_paths import training_runs

ROOT = Path(__file__).resolve().parent


def recordings():
    paths = (path for kind in ("manual", "random")
             for path in (ROOT / "runs" / kind).glob("*/session.json"))
    for path in sorted(paths, key=lambda p: p.parent.name, reverse=True):
        if not (path.parent / "initial.state").is_file():
            continue
        try:
            data = json.loads(path.read_text())
            frames = data["frames"]
            minutes, seconds = divmod(round(frames / 59.7275), 60)
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            continue
        name = path.parent.name
        try:
            name = datetime.strptime(name, "%Y%m%d-%H%M%S-%f").strftime("%Y-%m-%d   %H:%M:%S")
        except ValueError:
            pass
        if data.get("agent") == "random":
            name += "  · Random"
        yield path.parent, (name, "—", "—", data.get("stats", {}).get("total_reward", "—"), f"{minutes}:{seconds:02}", f"{frames:,}")


def ranked_recordings(group, winners=True):
    for ranking in sorted(group.glob("gen-*/ranking.json"), reverse=True):
        rows = json.loads(ranking.read_text())
        for rank, row in enumerate(rows, 1):
            folder = ranking.parent / row["agent"]
            if not (folder / "initial.state").exists():
                continue
            data = json.loads((folder / "session.json").read_text())
            frames = data["frames"]
            minutes, seconds = divmod(round(frames / 59.7275), 60)
            yield folder, (ranking.parent.name, "Best" if rank == 1 else rank,
                           row["agent"], row["reward"], f"{minutes}:{seconds:02}", f"{frames:,}")
            if winners:
                break


def ppo_label(group):
    config = json.loads((group / "config.json").read_text())
    return "PPO LSTM" if config.get("algorithm") == "RecurrentPPO" else "PPO CNN"


def ppo_recordings(group):
    label = ppo_label(group)
    checkpoints = sorted(group.glob("update-*/session.json"), reverse=True)
    results = []
    for path in checkpoints:
        data = json.loads(path.read_text())
        frames = data["frames"]
        minutes, seconds = divmod(round(frames / 59.7275), 60)
        results.append((path.parent, data.get("evaluation_mean", data["stats"]["total_reward"]),
                        f"{minutes}:{seconds:02}", f"{frames:,}"))
    best = max((row[1] for row in results), default=None)
    for folder, reward, duration, frames in results:
        yield folder, (folder.name, "Best" if reward == best else "—", label,
                       reward, duration, frames)


def main():
    root = tk.Tk()
    root.title("Pokémon Red — Replays")
    panel = ttk.Frame(root, padding=20)
    panel.pack(fill="both", expand=True)
    ttk.Label(panel, text="Saved replays", font=("TkDefaultFont", 16, "bold")).pack(anchor="w")
    controls = ttk.Frame(panel)
    controls.pack(fill="x", pady=(12, 0))
    group = ttk.Combobox(controls, state="readonly", width=32)
    group.pack(side="left")
    winners = tk.BooleanVar(value=True)
    toggle = ttk.Checkbutton(controls, text="Best per generation", variable=winners,
                             command=lambda: refresh())
    toggle.pack(side="left", padx=16)
    group.bind("<<ComboboxSelected>>", lambda event: refresh())
    body = ttk.Frame(panel)
    table = ttk.Treeview(body, columns=("Generation / Update / Date", "Rank", "Agent", "Reward", "Duration", "Frames"),
                         show="headings", selectmode="browse", height=10)
    for column, width in zip(table["columns"], (250, 65, 100, 95, 90, 90)):
        table.heading(column, text=column)
        table.column(column, width=width, anchor="center")
    scroll = ttk.Scrollbar(body, command=table.yview)
    table.configure(yscrollcommand=scroll.set)
    body.pack(fill="both", expand=True, pady=14)
    scroll.pack(side="right", fill="y")
    table.pack(fill="both", expand=True)
    status = tk.StringVar()
    ttk.Label(panel, textvariable=status).pack(anchor="w", pady=(0, 12))

    def refresh():
        table.delete(*table.get_children())
        runs = {f"{ppo_label(p)}  ·  {p.name}": p for p in training_runs(ROOT / "runs/ppo")
                if any(p.glob("update-*/session.json"))}
        for directory, label in (("fast_evolution", "Fast evolution"), ("evolution", "Evolution")):
            for path in training_runs(ROOT / "runs" / directory):
                if any(path.glob("gen-*/ranking.json")):
                    runs[f"{label}  ·  {path.name}"] = path
        options = [*runs, "Manual and random"]
        group["values"] = options
        if group.get() not in options:
            group.current(0)
        selected = runs.get(group.get())
        is_ppo = selected and selected.parent.name == "ppo"
        toggle.configure(state="normal" if selected and selected.parent.name == "evolution" else "disabled")
        multi = is_ppo and json.loads((selected / "config.json").read_text()).get("evaluation_seeds")
        table.heading("Reward", text="Mean (5)" if multi else "Reward")
        if is_ppo:
            entries = ppo_recordings(selected)
        elif selected:
            entries = ranked_recordings(selected, winners.get())
        else:
            entries = recordings()
        for folder, row in entries:
            table.insert("", "end", iid=str(folder), values=row)
        rows = table.get_children()
        play_button.configure(state="normal" if rows else "disabled")
        if rows:
            table.selection_set(rows[0])
            table.focus(rows[0])
            table.see(rows[0])
            status.set("Hold Tab for 25× speed. Press Esc to return.")
        else:
            status.set("No completed recordings. Finish a game session and refresh.")

    def play(event=None):
        if not table.selection() or (event and event.num == 1 and not table.identify_row(event.y)):
            return
        folder = table.selection()[0]
        root.withdraw()
        try:
            result = subprocess.run(
                [sys.executable, str(ROOT / "src/replay/session.py"), "replay", folder],
                capture_output=True, text=True, errors="replace")
        finally:
            root.deiconify()
        if result.returncode:
            messagebox.showerror("Playback failed", (result.stderr or result.stdout)[-800:])
        table.focus_set()

    def show_report():
        if not table.selection():
            return
        report = Path(table.selection()[0]) / "report.html"
        if report.is_file():
            webbrowser.open(report.as_uri())
        else:
            messagebox.showinfo("Episode report", "No report for this recording. Run a new random agent episode.")

    ttk.Button(panel, text="Report", command=show_report).pack(side="left", padx=6)
    ttk.Button(panel, text="Refresh", command=refresh).pack(side="left")
    play_button = ttk.Button(panel, text="Play replay", command=play)
    play_button.pack(side="right")
    table.bind("<Double-1>", play)
    root.bind("<Return>", play)
    refresh()
    table.focus_set()
    root.mainloop()


if __name__ == "__main__":
    main()

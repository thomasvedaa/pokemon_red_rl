"""Record and replay Pokémon Red sessions one frame at a time."""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Editors may launch this file with the system interpreter.
if __name__ == "__main__" and sys.prefix == sys.base_prefix:
    python = ROOT / ".venv" / "bin" / "python"
    if python.is_file() and Path(sys.executable) != python:
        os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])

import sdl2
from pyboy import PyBoy

ROM = ROOT / "roms" / "Pokemon Red.gb"
RUNS = ROOT / "runs"
BASE = ROOT / "states" / "charmander.state"
KEYS = {
    sdl2.SDLK_UP: "up", sdl2.SDLK_DOWN: "down",
    sdl2.SDLK_LEFT: "left", sdl2.SDLK_RIGHT: "right",
    sdl2.SDLK_x: "a", sdl2.SDLK_z: "b",
    sdl2.SDLK_RETURN: "start", sdl2.SDLK_BACKSPACE: "select",
}


def keyboard(held):
    save_requested = False
    event = sdl2.SDL_Event()
    while sdl2.SDL_PollEvent(event):
        if event.type == sdl2.SDL_QUIT:
            return False
        if event.type == sdl2.SDL_WINDOWEVENT:
            if event.window.event == sdl2.SDL_WINDOWEVENT_CLOSE:
                return False
            if event.window.event == sdl2.SDL_WINDOWEVENT_FOCUS_LOST:
                held.clear()
        if event.type in (sdl2.SDL_KEYDOWN, sdl2.SDL_KEYUP):
            key = event.key.keysym.sym
            if key == sdl2.SDLK_ESCAPE:
                return False
            if key == sdl2.SDLK_F5 and event.type == sdl2.SDL_KEYDOWN and not event.key.repeat:
                save_requested = True
            if key in KEYS:
                update = held.add if event.type == sdl2.SDL_KEYDOWN else held.discard
                update(KEYS[key])
    return "save" if save_requested else True


def save_base(game):
    BASE.parent.mkdir(parents=True, exist_ok=True)
    try:
        with BASE.open("xb") as state:
            game.save_state(state)
    except FileExistsError:
        print(f"Base already exists. Keeping {BASE}", flush=True)
    else:
        print(f"Saved base: {BASE}", flush=True)


def session(folder, playback=False, headless=False, controls=keyboard, from_base=False):
    info = {"rom": hashlib.sha256(ROM.read_bytes()).hexdigest(), "pyboy": version("pyboy")}
    manifest = folder / "session.json"
    if playback:
        data = json.loads(manifest.read_text())
        if data["environment"] != info:
            raise SystemExit("ROM or PyBoy version differs from the recording.")
        changes = data["changes"]
    else:
        folder.mkdir(parents=True)
        changes = {}

    game = PyBoy(str(ROM), window="null" if headless else "SDL2", scale=4, no_input=True,
                 sound_emulated=data.get("sound_emulated", True) if playback else True)
    try:
        speed = 0 if headless else 1
        game.set_emulation_speed(speed)
        if from_base:
            with BASE.open("rb") as state:
                game.load_state(state)
        with (folder / "initial.state").open("rb" if playback else "wb") as state:
            if playback:
                game.load_state(state)
            else:
                game.save_state(state)

        frame = 0
        digest = hashlib.sha256()
        held, previous = set(), set()
        start = time.perf_counter()
        while not playback or frame < data["frames"]:
            action = True if headless and playback else controls(held)
            if not headless and controls is keyboard:
                keys = sdl2.SDL_GetKeyboardState(None)
                target = 25 if keys[sdl2.SDL_SCANCODE_TAB] else 1
                if target != speed:
                    speed = target
                    game.set_emulation_speed(speed)
            if not action:
                if playback:
                    print("Playback stopped.")
                    return
                break
            if playback:
                held = set(changes.get(str(frame), previous))
            elif held != previous:
                changes[str(frame)] = sorted(held)
            for button in KEYS.values():
                if button in previous - held:
                    game.button_release(button)
                elif button in held - previous:
                    game.button_press(button)
            previous = held.copy()
            game.tick()
            if action == "save" and not playback:
                if held:
                    print("Release all game buttons and press F5 again.", flush=True)
                else:
                    save_base(game)
            digest.update(game.screen.ndarray.tobytes())
            frame += 1

        print(f"{frame} frames, {frame / (time.perf_counter() - start):.1f} FPS")
        if playback:
            if digest.hexdigest() != data["video_hash"]:
                raise SystemExit("Replay mismatch: the video differs from the recording.")
            print("Verified all video frames.")
        else:
            manifest.write_text(json.dumps(dict(environment=info, frames=frame,
                                                changes=changes, video_hash=digest.hexdigest())))
            print(f"Saved {folder}")
    finally:
        game.stop(save=not playback and not from_base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="play", choices=["play", "base", "replay", "verify"])
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()
    if not ROM.is_file():
        parser.error(f"Missing ROM: {ROM}")
    if args.mode == "base" and not BASE.is_file():
        parser.error("No base yet. Press F5 during manual play to create one.")
    if args.mode in ("play", "base"):
        if args.folder:
            parser.error("Recording folders are created automatically.")
        session(RUNS / "manual" / datetime.now().strftime("%Y%m%d-%H%M%S-%f"), from_base=args.mode == "base")
    else:
        folder = args.folder
        if folder is None:
            latest = max(RUNS.rglob("session.json"), key=lambda p: p.stat().st_mtime, default=None)
            if latest is None:
                parser.error("No recordings found. Run play first.")
            folder = latest.parent
        session(folder, playback=True, headless=args.mode == "verify")


if __name__ == "__main__":
    main()

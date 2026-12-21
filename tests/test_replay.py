"""Run with a virtual SDL display and a temporary copy of the local ROM."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import sdl2
from src.replay import session as app


@unittest.skipUnless(app.ROM.exists(), "Local ROM required")
class ReplayTest(unittest.TestCase):
    def test_round_trip(self):
        frame = 0
        sdl2.SDL_Init(sdl2.SDL_INIT_EVENTS)
        self.addCleanup(sdl2.SDL_Quit)

        def controls(held):
            nonlocal frame
            if frame % 60 in (0, 5):
                event = sdl2.SDL_Event()
                event.type = sdl2.SDL_KEYDOWN if frame % 60 == 0 else sdl2.SDL_KEYUP
                event.key.keysym.sym = sdl2.SDLK_RETURN
                sdl2.SDL_PushEvent(event)
            if frame in (500, 1000):
                event = sdl2.SDL_Event()
                event.type = sdl2.SDL_KEYDOWN
                event.key.keysym.sym = sdl2.SDLK_F5
                sdl2.SDL_PushEvent(event)
            frame += 1
            return app.keyboard(held) if frame <= 3600 else False

        with tempfile.TemporaryDirectory() as tmp:
            rom = Path(tmp) / "test.gb"
            rom.write_bytes(app.ROM.read_bytes())
            folder = Path(tmp) / "recording"
            with patch.object(app, "ROM", rom), patch.object(app, "BASE", Path(tmp) / "base.state"):

                app.session(folder, headless=True, controls=controls)
                data = app.json.loads((folder / "session.json").read_text())
                self.assertEqual(data["changes"]["0"], ["start"])
                self.assertEqual(data["changes"]["5"], [])
                app.session(folder, playback=True, headless=True)
                frame = 3500
                resumed = Path(tmp) / "resumed"
                app.session(resumed, headless=True, controls=controls, from_base=True)
                app.session(resumed, playback=True, headless=True)

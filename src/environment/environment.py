"""Gymnasium environment for Pokémon Red."""

from collections import deque
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
try:
    import sdl2dll  # Set the bundled library path before SDL imports.
except ImportError:
    pass  # System SDL installation.
from pyboy import PyBoy

from .memory import read
from .rewards import Episode

ROOT = Path(__file__).resolve().parents[2]
ROM_PATH = ROOT / "roms" / "Pokemon Red.gb"
STATE_PATH = ROOT / "states" / "charmander.state"


class PokemonRedEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}
    actions = (None, "up", "down", "left", "right", "a", "b")

    def __init__(self, render_mode=None, max_steps=20000, frame_stack=4,
                 action_frequency=24, memory=False, legacy=False, combat=True, guard=True, shaping=True, simple=False, wild_hp_limit=None):
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render mode: {render_mode}")
        if any(type(n) is not int or n < 1 for n in (max_steps, frame_stack, action_frequency)):
            raise ValueError("Step, stack and frame counts must be positive integers.")

        if action_frequency < 2:
            raise ValueError("An action needs a press frame and a release frame.")
        self.simple = simple
        self.wild_hp_limit = wild_hp_limit
        self.shaping = shaping
        self.guard = guard
        self.combat = combat
        self.legacy = legacy
        if legacy:
            self.actions = self.actions + ("start",)
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.action_frequency = action_frequency
        self.frames = deque(maxlen=frame_stack)
        self.on_frame = None
        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_shape = (72, 80)
        self.observation_space = spaces.Box(
            0, 255, shape=(frame_stack, *self.observation_shape), dtype=np.uint8
        )

        self.memory = memory
        if memory:
            self.history = np.zeros((16, len(self.actions) + 1), dtype=np.float32)
            self.observation_space = spaces.Dict({
                "screen": self.observation_space,
                "visits": spaces.Box(0, 1, shape=(15, 15), dtype=np.float32),
                "history": spaces.Box(0, 1, shape=self.history.shape, dtype=np.float32),
            })

            if not legacy:
                self.observation_space.spaces["context"] = spaces.Box(
                    0, 1, shape=(9,), dtype=np.float32
                )

        human = render_mode == "human"
        # PyBoy prints optional plugin warnings directly to stdout.
        output = StringIO()
        try:
            with redirect_stdout(output):
                self.pyboy = PyBoy(str(ROM_PATH), window="SDL2" if human else "null",
                                   no_input=True, sound_emulated=False, scale=4)
        finally:
            for line in output.getvalue().splitlines():
                if "WARNING" not in line or not line.endswith((
                    'Cannot generate screen image. Missing dependency "Pillow".',
                    'Missing dependency "Pillow". Screenshots disabled',
                    'Missing dependencies "Pillow" and "ffmpeg". Recording disabled',
                )):
                    print(line)
        self.pyboy.set_emulation_speed(1 if human else 0)
        self._needs_reset = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        with STATE_PATH.open("rb") as state:
            self.pyboy.load_state(state)
        # Render a fresh frame before reading the screen buffer.
        self.pyboy.tick()
        self.current_step = 0
        self.total_reward = 0.0
        self.episode = Episode(read(self.pyboy.memory), legacy=self.legacy, combat=self.combat, guard=self.guard, shaping=self.shaping, simple=self.simple,
                               wild_hp_limit=self.wild_hp_limit)
        if self.memory:
            self.history.fill(0)
            self.since_move = self.since_new = self.direction = 0
        self.frames.clear()
        frame = self._get_frame()
        self.frames.extend([frame] * self.frames.maxlen)
        self._needs_reset = False
        return self._get_obs(), self._get_info()

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        previous = self.episode.state.position
        old_count = len(self.episode.visits)
        self._execute_action(self.actions[action])
        self.current_step += 1
        self.frames.append(self._get_frame())
        reward = self.episode.update(read(self.pyboy.memory), self.actions[action])
        if self.memory:
            self.history[:-1] = self.history[1:]
            self.history[-1].fill(0)
            self.history[-1, action] = 1
            current = self.episode.state.position
            self.history[-1, -1] = current != previous
            self.since_move = self.since_move + 1 if current == previous else 0
            self.since_new = self.since_new + 1 if old_count == len(self.episode.visits) else 0
            if current[0] != previous[0]:
                self.direction = 0
            elif current != previous:
                dx, dy = current[1] - previous[1], current[2] - previous[2]
                if dx == 0:
                    self.direction = 1 if dy < 0 else 2
                elif dy == 0:
                    self.direction = 3 if dx < 0 else 4
        self.total_reward += reward
        terminated = self.episode.badges == 0xFF
        truncated = self.current_step >= self.max_steps or self.episode.stalled
        self._needs_reset = terminated or truncated
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _execute_action(self, button):
        # Always process the release before the next action or reset.
        remaining = self.action_frequency
        if button is not None:
            hold = min(8, remaining - 1)
            self.pyboy.button_press(button)
            self._advance(hold, button)
            self.pyboy.button_release(button)
            remaining -= hold
        if remaining:
            self._advance(remaining, None)

    def _advance(self, count, button):
        if self.on_frame is None:
            self.pyboy.tick(count, render=button is None)
            return
        for _ in range(count):
            self.pyboy.tick()
            self.on_frame(button)

    def _get_frame(self):
        # The default monochrome palette has identical RGB channels.
        gray = self.pyboy.screen.ndarray[:, :, 0]
        height, width = self.observation_shape
        return gray.reshape(height, 2, width, 2).mean(axis=(1, 3)).astype(np.uint8)

    def _get_obs(self):
        screen = np.stack(self.frames)
        if not self.memory:
            return screen
        # Center on the player and only include tiles sampled on this map.
        area, x, y = self.episode.state.position
        counts = self.episode.visits
        visits = np.array([[counts[area, col, row] for col in range(x - 7, x + 8)]
                           for row in range(y - 7, y + 8)], dtype=np.float32)
        # Preserve the difference between unvisited, visited once and frequent visits.
        visits = np.minimum(np.log2(1 + visits) / 4, 1)
        obs = {"screen": screen, "visits": visits, "history": self.history.copy()}
        if not self.legacy:
            state = self.episode.state
            context = np.zeros(9, dtype=np.float32)
            context[:2] = np.minimum([self.since_move, self.since_new], 300) / 300
            if self.direction:
                context[1 + self.direction] = 1
            # Mode order: exploration, detected dialogue, battle.
            context[8 if state.battle else 7 if state.text_box else 6] = 1
            obs["context"] = context
        return obs

    def _get_info(self):
        return dict(step=self.current_step, total_reward=round(self.total_reward, 6),
                    **self.episode.stats())

    def render(self):
        if self.render_mode == "rgb_array":
            return self.pyboy.screen.ndarray[:, :, :3].copy()

    def close(self):
        if self.pyboy is not None:
            self.pyboy.stop(save=False)
            self.pyboy = None

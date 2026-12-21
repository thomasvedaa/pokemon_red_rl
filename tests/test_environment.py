import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from src.environment.environment import PokemonRedEnv, ROM_PATH, STATE_PATH


@unittest.skipUnless(ROM_PATH.exists() and STATE_PATH.exists(), "Local ROM and state required")
class EnvironmentTest(unittest.TestCase):
    def test_contract(self):
        env = PokemonRedEnv()
        self.addCleanup(env.close)
        check_env(env, skip_render_check=True)

    def test_episode(self):
        env = PokemonRedEnv(render_mode="rgb_array", max_steps=7)
        self.addCleanup(env.close)
        initial, info = env.reset()
        self.assertEqual(initial.shape, (4, 72, 80))
        self.assertEqual(env.render().shape, (144, 160, 3))
        self.assertEqual(info["best_level"], 5)
        with self.assertRaises(ValueError):
            env.step(7)
        for action in range(7):
            obs, reward, terminated, truncated, stats = env.step(action)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(truncated, action == 6)
            self.assertFalse(terminated)
        restored, stats = env.reset()
        np.testing.assert_array_equal(initial, restored)
        self.assertEqual(info, stats)

    def test_memory_observations(self):
        env = PokemonRedEnv(memory=True)
        self.addCleanup(env.close)
        first, _ = env.reset()
        self.assertTrue(env.observation_space.contains(first))
        self.assertEqual(first["visits"][7, 7], 0.25)
        area, x, y = env.episode.state.position
        env.episode.visits[area, x+1, y] = 3
        env.episode.visits[area+1, x-1, y] = 3
        local = env._get_obs()["visits"]
        self.assertEqual(local[7, 8], 0.5)
        self.assertEqual(local[7, 6], 0)
        for i in range(17):
            obs, *_ = env.step(i % 7)
        self.assertTrue(env.observation_space.contains(obs))
        np.testing.assert_array_equal(obs["history"][:, :7].argmax(axis=1), np.arange(1, 17) % 7)
        self.assertFalse(first["history"].any())
        reset, _ = env.reset()
        for key in first:
            np.testing.assert_array_equal(first[key], reset[key])

    def test_context(self):
        env = PokemonRedEnv(memory=True)
        self.addCleanup(env.close)
        first, _ = env.reset()
        self.assertNotIn("start", env.actions)
        self.assertEqual(first["context"].shape, (9,))
        obs, *_ = env.step(0)
        np.testing.assert_allclose(obs["context"][:2], [1/300, 1/300])
        self.assertEqual(obs["context"][6:].sum(), 1)
        obs, *_ = env.step(1)
        self.assertEqual(obs["context"][2], 1)
        self.assertEqual(obs["context"][0], 0)
        self.assertEqual(obs["context"][1], 0)

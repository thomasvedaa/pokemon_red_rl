from dataclasses import replace
import unittest

from src.environment.memory import read
from src.environment.rewards import Episode


class RewardTest(unittest.TestCase):
    def test_progress_only_once(self):
        ram = bytearray(65536)
        ram[0xD163] = 1
        ram[0xD18C] = 5
        ram[0xD16C:0xD16E] = bytes([1, 44])
        ram[0xD2F7] = 8
        initial = read(ram)
        self.assertEqual(initial.party[0]["hp"], 300)
        episode = Episode(initial)
        self.assertEqual(episode.update(initial, None), 0)
        ram[0xD35E] = 2
        ram[0xD18C] = 6
        ram[0xD2F7] |= 1
        ram[0xD356] = 1
        ram[0xD74B] = 32
        ram[0xD755] = 128
        new = read(ram)
        self.assertAlmostEqual(episode.update(new, "up"), 247.1)
        self.assertEqual(episode.update(initial, None), 0)
        self.assertEqual(episode.update(new, "up"), 0)
        self.assertEqual(episode.events, ["Brock", "Pokedex"])
        self.assertEqual(Episode(new).update(new, None), 0)

    def test_movement(self):
        a = read(bytearray(65536))
        b = replace(a, position=(0, 1, 0))
        episode = Episode(a)
        for _ in range(20):
            self.assertEqual(episode.update(a, "up"), 0)
        self.assertEqual(episode.update(a, None), -0.01)
        for state in (replace(a, battle=2), replace(a, text_box=True)):
            for _ in range(20):
                self.assertEqual(episode.update(state, "up"), 0)
        episode = Episode(a, shaping=False)
        for state in [b, a] * 3:
            self.assertGreaterEqual(episode.update(state, "up"), 0)
        self.assertEqual(episode.update(b, "up"), -0.02)
        self.assertEqual(episode.update(b, "up"), 0)

    def test_rival(self):
        start = replace(read(bytearray(65536)), position=(40, 5, 4), starter_exp=135)
        for xp, reward in [(135, -5), (205, 30)]:
            episode = Episode(start)
            self.assertEqual(episode.update(replace(start, battle=2), None), 0)
            self.assertEqual(episode.update(replace(start, battle=2), None), 0)
            end = replace(start, rival_completed=True, starter_exp=xp)
            self.assertEqual(episode.update(end, None), reward)
            self.assertEqual(episode.update(end, None), 0)

    def test_start_menu(self):
        ram = bytearray(65536)
        start = read(ram)
        episode = Episode(start)
        for _ in range(20):
            episode.update(start, "up")
        ram[0xC3AA:0xC3B4] = bytes([121] + [122]*8 + [123])
        menu = read(ram)
        self.assertEqual(episode.update(menu, "start"), -0.01)
        self.assertEqual(episode.update(start, "b"), 0)
        self.assertEqual(episode.update(start, "up"), -0.01)
        self.assertEqual(episode.update(replace(menu, position=(1, 2, 3)), "up"), -0.01)
        self.assertEqual(len(episode.visits), 1)
        ram[0xD057] = 2
        self.assertFalse(read(ram).start_menu)

    def test_circle_and_stall(self):
        start = read(bytearray(65536))
        episode = Episode(start)
        for x, y in [(1, 0), (1, 1), (0, 1), (0, 0)] * 2:
            reward = episode.update(replace(start, position=(0, x, y)), "up")
        self.assertEqual(reward, -0.02)
        episode = Episode(start)
        for _ in range(50):
            self.assertEqual(episode.update(start, "a"), 0)
        for _ in range(20):
            self.assertEqual(episode.update(replace(start, text_box=True), "a"), 0)
        self.assertEqual(episode.update(start, "a"), -0.01)
        for _ in range(248):
            episode.update(start, "a")
        self.assertFalse(episode.stalled)
        episode.update(start, "a")
        self.assertTrue(episode.stalled)

    def test_exploration(self):
        start = read(bytearray(65536))
        ep = Episode(start)
        for y, expected in [(35, 25.1), (23, 10.1), (11, 10.1), (35, 0)]:
            self.assertAlmostEqual(ep.update(replace(start, position=(12, 1, y)), "up"), expected)
        self.assertAlmostEqual(ep.update(replace(start, position=(1, 1, 2)), "up"), 50.1)

    def test_grinding(self):
        start = replace(read(bytearray(65536)), party=({"level": 5},))
        ep = Episode(start, combat=False)
        wild = replace(start, battle=1)
        for _ in range(200):
            ep.update(wild, "a")
        self.assertAlmostEqual(ep.update(replace(wild, party=({"level": 9},)), "a"), 6.97)
        self.assertEqual(ep.idle_steps, 201)
        self.assertEqual(ep.wild_battles, 1)

    def test_grass_budget(self):
        base = replace(read(bytearray(65536)), position=(12, 5, 33))
        ep = Episode(base)
        for y, cost in [(33, 0), (33, 0), (33, 1), (20, 0), (33, 1)]:
            state = replace(base, position=(12, 5, y))
            ep.update(state, "up")
            before = ep.idle_steps
            for _ in range(4):
                ep.update(replace(state, battle=1), "a")
            self.assertEqual(ep.idle_steps - before, 4 * cost)

    def test_map_points(self):
        from src.environment.rewards import tile_points
        from src.replay.report import geography
        self.assertEqual([tile_points(0, n) for n in [30, 31, 61, 101]], [.1, .05, .02, .005])
        base = read(bytearray(65536))
        ep = Episode(base)
        self.assertEqual(ep.update(replace(base, position=(37, 1, 1)), "up"), 1.01)
        self.assertAlmostEqual(ep.update(replace(base, position=(12, 1, 2)), "up"), 40.1)
        self.assertEqual(ep.update(replace(base, position=(12, 1, 1)), "up"), .1)
        ep.update(base, "down")
        self.assertIn("northern exit", geography(ep.summary()["visits"]))

    def test_parcel_route(self):
        base = read(bytearray(65536))
        ep = Episode(base)
        mart = replace(base, position=(42, 2, 3))
        self.assertAlmostEqual(ep.update(mart, "up"), 20.01)
        picked = replace(mart, story=frozenset({"Parcel collected"}))
        self.assertEqual(ep.update(picked, "a"), 30)
        home = replace(picked, position=base.position)
        self.assertEqual(ep.update(home, "down"), 30)
        self.assertEqual(ep.update(picked, "up"), 0)
        self.assertEqual(ep.update(home, "down"), -0.02)
        delivered = replace(home, story=home.story | {"Parcel delivered"})
        self.assertEqual(ep.update(delivered, "a"), 50)
        self.assertEqual(ep.update(delivered, "a"), 0)
        self.assertAlmostEqual(Episode(base, legacy=True).update(mart, "up"), 1.01)

    def test_combat(self):
        start = read(bytearray(65536))
        ep = Episode(start)
        enemy = replace(start, battle=2, enemy_species=177, enemy_hp=20, enemy_max=20, pp=(35,))
        self.assertEqual(ep.update(enemy, None), 0)
        for _ in range(30):
            self.assertEqual(ep.update(enemy, None), 0)
        self.assertEqual(ep.update(enemy, None), -0.01)
        enemy = replace(enemy, pp=(34,))
        self.assertEqual(ep.update(enemy, "a"), 0)
        hit = replace(enemy, enemy_hp=15)
        self.assertEqual(ep.update(hit, None), 1.5)
        self.assertEqual(ep.update(enemy, None), 0)
        self.assertEqual(ep.update(hit, None), 0)
        for _ in range(197):
            ep.update(hit, None)
        self.assertFalse(ep.stalled)
        ep.update(hit, None)
        self.assertTrue(ep.stalled)

    def test_dialogue_and_global_limits(self):
        start = read(bytearray(65536))
        box = replace(start, text_box=True, dialogue=b"Hello")
        ep = Episode(start)
        for i in range(1, 152):
            expected = 0 if i <= 20 else -0.01 if i <= 50 else -0.05
            self.assertEqual(ep.update(box, "a"), expected)
            self.assertEqual(ep.stalled, i == 151)
        self.assertEqual(ep.stall_reason, "dialogue")
        ep = Episode(start)
        for i in range(500):
            ep.update(box if i % 100 else start, "a")
        self.assertEqual(ep.stall_reason, "global")

    def test_new_text_only_resets_dialogue(self):
        start = read(bytearray(65536))
        ep = Episode(start)
        for line in (b"Hello", b"Next", b"Hello"):
            ep.update(replace(start, text_box=True, dialogue=line), "a")
        self.assertEqual((ep.global_idle, ep.dialogue_idle), (3, 1))
        ep.update(replace(start, position=(0, 1, 1)), "up")
        self.assertEqual((ep.global_idle, ep.dialogue_idle), (0, 0))

    def test_growl_and_wild_win(self):
        base = read(bytearray(65536))
        ep = Episode(base)
        enemy = replace(base, battle=1, enemy_species=10, enemy_hp=5, enemy_max=5,
                        moves=(45, 10), pp=(40, 35))
        ep.update(enemy, None)
        self.assertEqual(ep.update(replace(enemy, pp=(39, 35)), "a"), 0)
        self.assertEqual(ep.update(replace(enemy, pp=(38, 35)), "a"), -0.2)
        self.assertEqual(ep.battle_idle, 1)
        hit = replace(enemy, pp=(38, 34), enemy_hp=3)
        self.assertAlmostEqual(ep.update(hit, "a"), 0.6)
        self.assertEqual(ep.update(replace(hit, pp=(37, 34)), "a"), 0)
        faint = replace(hit, pp=(37, 33), enemy_hp=0)
        self.assertAlmostEqual(ep.update(faint, "a"), 1.9)
        self.assertEqual(ep.update(faint, None), 0)
        ep.update(base, None)
        ep.update(enemy, None)
        ep.update(base, None)
        self.assertEqual(ep.counts["wild_win"], 1)

    def test_revisit_window(self):
        base = read(bytearray(65536))
        ep = Episode(base)
        for cost in [0, .02, .05, .10, .10]:
            ep.update(replace(base, position=(0, 1, 0)), "right")
            self.assertAlmostEqual(ep.update(base, "left"), -cost)
            self.assertEqual(ep.update(base, "a"), 0)
        for x in range(1, 51):
            ep.update(replace(base, position=(0, x, 1)), "right")
        self.assertEqual(ep.update(base, "left"), 0)

    def test_simple_scoring(self):
        base = read(bytearray(65536))
        ep = Episode(base, simple=True)
        for i in range(749):
            self.assertEqual(ep.update(replace(base, text_box=True), "a"), -0.001)
        self.assertFalse(ep.stalled)
        self.assertAlmostEqual(ep.update(replace(base, position=(1, 2, 3)), "up"), 25.049)
        self.assertEqual(ep.global_idle, 0)
        for i in range(750):
            self.assertEqual(ep.update(base, None), -0.001)
        self.assertTrue(ep.stalled)
        self.assertEqual(ep.stall_reason, "global")

    def test_wild_damage_budget_and_progress(self):
        base = read(bytearray(65536))
        ep = Episode(base, simple=True, wild_hp_limit=50)

        def fight(area, hp, battle=1):
            start = replace(base, position=(area, 1, 1))
            ep.update(start, None)
            enemy = replace(start, battle=battle, enemy_species=1, enemy_hp=hp, enemy_max=hp)
            ep.update(enemy, "a")
            return ep.update(replace(enemy, enemy_hp=0), "a")

        self.assertAlmostEqual(fight(12, 40), 3.999)
        self.assertEqual(ep.global_idle, 2)
        self.assertAlmostEqual(fight(12, 20), 0.999)
        self.assertAlmostEqual(fight(13, 60), 4.999)
        self.assertAlmostEqual(fight(12, 20), -0.001)
        self.assertAlmostEqual(fight(12, 60, battle=2), 5.999)
        self.assertEqual(ep.global_idle, 0)
        self.assertAlmostEqual(ep.update(replace(base, party=({"level": 1},)), None), 0.999)
        ep = Episode(base, simple=True, wild_hp_limit=50)
        self.assertAlmostEqual(fight(12, 60), 4.999)
        ep = Episode(base, simple=True)
        self.assertAlmostEqual(fight(12, 60), 5.999)
        self.assertEqual(ep.global_idle, 0)

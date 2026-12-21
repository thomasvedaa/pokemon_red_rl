from collections import Counter, deque
from .constants import (SIMPLE_LIMIT, SIMPLE_WEIGHTS, WEIGHTS, LAB_MAP, LOOP_THRESHOLD, STUCK_THRESHOLD,
                        MAX_LOOP_PERIOD, STALE_THRESHOLD, STALE_LIMIT,
                        MAP_BONUSES, QUEST_BONUSES, ROUTE_1, VIRIDIAN_MART, PALLET_TOWN, BATTLE_GRACE, BATTLE_LIMIT,
                        DIALOG_GRACE, DIALOG_HEAVY, DIALOG_LIMIT, GLOBAL_LIMIT,
                        GROWL, REVISIT_WINDOW, REVISIT_COST)


def level_points(level):
    if level <= 8:
        return 2
    if level <= 12:
        return 1
    return 0.5 if level <= 16 else 0.1


def route_zone(position):
    area, _, y = position
    if area == ROUTE_1 and 0 <= y < 36:
        return ("north", "middle", "south")[y // 12]


def indoor(area):
    # The first 37 map IDs are towns and routes. Keep the forest as a destination.
    return area >= 37 and area != 51


def tile_points(area, number):
    rate = 0.1 if number <= 30 else 0.05 if number <= 60 else 0.02 if number <= 100 else 0.005
    return min(rate, 0.01) if indoor(area) else rate


class Episode:
    """Track high-water marks, excluding progress already present on reset."""

    def __init__(self, initial, legacy=False, combat=True, guard=True, shaping=True, simple=False, wild_hp_limit=None):
        self.combat = combat and not legacy
        self.weights = WEIGHTS if self.combat else dict(WEIGHTS, rival_start=5, rival_win=25)
        self.guard = guard and self.combat
        if self.guard:
            self.weights = dict(self.weights, battle_wait=-0.01, dialogue=-0.01)
        self.shaping = shaping and self.guard
        if self.shaping:
            self.weights = dict(self.weights, damage=0.3, growl=-0.2, wild_win=1, revisit=-1)
        self.simple = simple
        self.wild_hp_limit = wild_hp_limit
        self.wild_hp_paid = Counter()
        if simple:
            self.weights = SIMPLE_WEIGHTS
        self.recent = deque([initial.position], maxlen=REVISIT_WINDOW)
        self.growled = False
        self.wild_credited = False
        self.global_idle = self.dialogue_steps = self.dialogue_idle = 0
        self.seen_text = set()
        self.battle_idle = 0
        self.opponent = None
        self.low_hp = 0
        self.legacy = legacy
        self.parcel_returned = False
        self.state = initial
        self.visits = Counter({initial.position: 1})
        self.maps = {initial.position[0]}
        self.level = initial.level
        self.owned = initial.owned
        self.badges = initial.badges
        self.story = initial.story
        self.trainers = initial.trainers
        self.initial_story = initial.story
        self.initial_trainers = initial.trainers
        self.actions = Counter()
        self.counts = Counter()
        self.events = []

        self.lab_exp = None
        self.rival_done = initial.rival_completed
        self.stationary = 0
        self.path = deque([initial.position], maxlen=2 * MAX_LOOP_PERIOD)

        self.idle_steps = 0
        self.zones = {route_zone(initial.position)}
        self.tile_counts = Counter()
        self.encounters = Counter()
        self.free_encounter = False
        self.exit_seen = initial.position[0] == ROUTE_1 and initial.position[2] <= 2
        self.wild_battles = 0
        self.wild_since_area = 0
        self.max_wild_since_area = 0

    @property
    def stalled(self):
        return self.stall_reason is not None

    @property
    def stall_reason(self):
        if self.simple:
            return "global" if self.global_idle >= SIMPLE_LIMIT else None
        if self.dialogue_idle >= DIALOG_LIMIT:
            return "dialogue"
        if self.global_idle >= GLOBAL_LIMIT:
            return "global"
        if self.battle_idle >= BATTLE_LIMIT:
            return "battle"
        if self.idle_steps >= STALE_LIMIT:
            return "exploration"
        return None

    def _track_progress(self, state, gains):
        # Reopening text, changing modes or spending PP cannot reset the global timer.
        progress = any(gains[key] for key in (
            "position", "map", "story", "trainer", "badge", "species",
            "rival_win", "damage", "parcel_return", "zone", "exit"))
        self.global_idle = 0 if progress else self.global_idle + 1
        if state.battle or state.start_menu or not state.text_box:
            self.dialogue_steps = self.dialogue_idle = 0
            return
        self.dialogue_steps += 1
        self.dialogue_idle += 1
        if progress or (state.dialogue and state.dialogue not in self.seen_text):
            self.dialogue_idle = 0
            self.seen_text.add(state.dialogue)
        if self.dialogue_steps > DIALOG_GRACE:
            gains["dialogue"] = 5 if self.dialogue_steps > DIALOG_HEAVY else 1

    def _combat(self, state):
        self.repeat_growl = self.wild_win = False
        if state.battle != self.state.battle:
            self.growled = self.wild_credited = False
        if not self.combat or state.battle not in (1, 2):
            self.battle_idle = 0
            self.opponent = None
            return 0

        # The battle flag can precede opponent initialization by several frames.
        self.battle_idle += 1
        if not state.enemy_species or not 0 <= state.enemy_hp <= state.enemy_max or not state.enemy_max:
            return 0
        key = (state.enemy_species, state.enemy_max)
        if key != self.opponent or (self.low_hp == 0 and state.enemy_hp > 0):
            self.opponent = key
            self.low_hp = state.enemy_hp
            self.battle_idle = 0
            return 0

        # A healed opponent cannot pay twice for the same HP.
        damage = max(0, self.low_hp - state.enemy_hp)
        self.low_hp -= damage
        used_move = any(a > b for a, b in zip(self.state.pp, state.pp))
        if self.shaping:
            # Match the move by ID across samples, not by a fixed menu slot.
            growl = any(move == old_move == GROWL and old_pp - pp == 1
                        for move, old_move, pp, old_pp in
                        zip(state.moves, self.state.moves, state.pp, self.state.pp))
            self.repeat_growl = growl and self.growled and not damage
            self.growled = (self.growled or growl) and not damage
            if self.repeat_growl:
                used_move = False
            if state.battle == 1 and damage and state.enemy_hp == 0 and not self.wild_credited:
                self.wild_credited = self.wild_win = True
        if damage or used_move:
            self.battle_idle = 0
        return damage

    def _movement(self, state, action):
        previous = self.state
        if state.start_menu:
            return 0, 0
        if previous.start_menu and previous.position == state.position and not state.text_box:
            return 0, 0
        if (state.battle or previous.battle or state.text_box
                or (previous.text_box and not previous.start_menu)
                or state.position[0] != previous.position[0]):
            self.stationary = 0
            self.path.clear()
            return 0, 0

        if state.position == previous.position:
            self.stationary += 1
            blocked = action in (None, "left", "right", "up", "down")
            return int(self.stationary > STUCK_THRESHOLD and blocked), 0

        self.stationary = 0
        if self.shaping:
            return 0, 0
        self.path.append(state.position)
        # Ignore pauses. Require two complete repetitions and at least eight samples.
        path = list(self.path)
        for period in range(2, MAX_LOOP_PERIOD + 1):
            size = max(LOOP_THRESHOLD, 2 * period)
            if len(path) >= size and path[-size:-period] == path[-size + period:]:
                return 0, 1
        return 0, 0

    def update(self, state, action):
        self.actions[action or "wait"] += 1
        if state.battle == 1 and self.state.battle != 1:
            section = route_zone(state.position)
            self.encounters[section] += 1
            self.free_encounter = section is not None and self.encounters[section] <= 2
            self.wild_battles += 1
            self.wild_since_area += 1
            self.max_wild_since_area = max(self.max_wild_since_area, self.wild_since_area)
        damage = self._combat(state)
        if not self.simple:
            stuck, loop = self._movement(state, action)
        started = (not self.rival_done and self.lab_exp is None
                   and state.position[0] == LAB_MAP and state.battle == 2)
        if started:
            self.lab_exp = self.state.starter_exp
            self.events.append("Lab rival battle started")
        won = lost = False
        self.state = state
        pos = state.position
        story = state.story - self.story
        # The lab heals both winners and losers before setting its completion flag.
        # The rival has one Pokemon, so only a win awards starter experience.
        if state.rival_completed and not self.rival_done:
            self.rival_done = True
            if self.lab_exp is not None:
                won = state.starter_exp > self.lab_exp
                lost = not won
                self.events.append("Lab rival defeated" if won else "Lost to lab rival")
        trainers = state.trainers - self.trainers
        self.events.extend(sorted(story | trainers))
        explore = not (state.start_menu or state.battle or state.text_box)
        new_map = explore and pos[0] not in self.maps
        mart = not self.legacy and new_map and pos[0] == VIRIDIAN_MART
        if mart:
            self.events.append("Entered Viridian Poke Mart")
        returned = (not self.legacy and not self.parcel_returned and explore
                    and pos[0] == PALLET_TOWN and "Parcel collected" in state.story
                    and "Parcel delivered" not in state.story)
        if returned:
            self.parcel_returned = True
            self.events.append("Returned to Pallet Town with parcel")
        zone = route_zone(pos)
        new_zone = explore and zone is not None and zone not in self.zones
        if new_zone:
            self.zones.add(zone)
            self.events.append(f"Route 1: {zone}")
        if new_map or new_zone:
            self.wild_since_area = 0
        new_exit = explore and zone == "north" and pos[2] <= 2 and not self.exit_seen
        if new_exit:
            self.exit_seen = True
            self.events.append("Route 1: northern exit")
        if self.simple:
            capped_wild = state.battle == 1 and self.wild_hp_limit is not None
            if capped_wild:
                area = pos[0]
                damage = min(damage, self.wild_hp_limit - self.wild_hp_paid[area])
                self.wild_hp_paid[area] += damage
            gains = dict(position=int(explore and pos not in self.visits), map=int(new_map),
                         level=max(0, state.level - self.level), damage=damage,
                         rival_win=int(won), rival_loss=int(lost), step=1,
                         viridian=int(new_map and pos[0] == 1),
                         pickup=int("Parcel collected" in story),
                         delivery=int("Parcel delivered" in story),
                         badge=(state.badges & ~self.badges).bit_count())
            progress = story or trainers or any(
                n and self.weights[k] > 0 for k, n in gains.items()
                if not (capped_wild and k == "damage"))
            self.global_idle = 0 if progress else self.global_idle + 1
            self.idle_steps = self.global_idle
        else:
            points = 0
            if explore and pos not in self.visits:
                self.tile_counts[pos[0]] += 1
                points = tile_points(pos[0], self.tile_counts[pos[0]])
            # The standard indoor map point is included in the Mart's 20 points.
            bonus = 19 if mart else MAP_BONUSES.get(pos[0], 0)
            gains = dict(damage=damage, battle_wait=int(self.battle_idle > BATTLE_GRACE),
                         exit=int(new_exit), zone=int(new_zone), milestone=bonus if new_map else 0,
                         parcel_return=int(returned),
                         quest=sum(QUEST_BONUSES.get(name, 0) for name in story),
                         rival_start=int(started), rival_win=int(won), rival_loss=int(lost),
                         stuck=stuck, loop=loop, menu=int(state.start_menu),
                         position=points, map=(1 if indoor(pos[0]) else 10) if new_map else 0,
                         level=sum(level_points(n) for n in range(self.level + 1, state.level + 1)), story=len(story),
                         trainer=len(trainers), species=(state.owned & ~self.owned).bit_count(),
                         badge=(state.badges & ~self.badges).bit_count())
            if self.shaping:
                gains.update(growl=int(self.repeat_growl), wild_win=int(self.wild_win))
                if explore and pos != self.recent[-1]:
                    self.recent.append(pos)
                    visits = self.recent.count(pos)
                    gains["revisit"] = REVISIT_COST[min(visits, 5)]
            # Re-entering a section never replenishes its two free encounters.
            eligible = explore or state.start_menu or (state.battle == 1 and not self.free_encounter)
            if gains["position"] or new_map or new_zone or returned:
                self.idle_steps = 0
            elif eligible:
                self.idle_steps += 1
            if eligible:
                gains["stale"] = sum(self.idle_steps > t for t in (STALE_THRESHOLD, 100, 200))
        if explore:
            self.visits[pos] += 1
            self.maps.add(pos[0])
        self.level = max(self.level, state.level)
        self.badges |= state.badges
        self.owned |= state.owned
        self.story |= story
        self.trainers |= trainers
        if self.guard and not self.simple:
            self._track_progress(state, gains)
        self.counts.update(gains)
        return sum(self.weights[k] * n for k, n in gains.items())

    def stats(self):
        s = self.state
        return dict(global_idle=self.global_idle, dialogue_idle=self.dialogue_idle,
                    stall_reason=self.stall_reason, battle_idle=self.battle_idle, wild_battles=self.wild_battles, max_wild_since_area=self.max_wild_since_area,
                    idle_steps=self.idle_steps, stalled=self.stalled,
                    visited_positions=len(self.visits), visited_maps=len(self.maps),
                    best_level=self.level, badges=self.badges.bit_count(),
                    trainers_won=len(self.trainers - self.initial_trainers), story_events=len(self.story - self.initial_story),
                    owned=self.owned.bit_count(), seen=s.seen.bit_count(),
                    position=s.position, party=s.party, battle=s.battle)

    def summary(self):
        return dict(actions=dict(self.actions), events=self.events,
                    rewards={k: round(w*self.counts[k], 3) for k, w in self.weights.items()},
                    visits=[[*pos, count] for pos, count in self.visits.items()])

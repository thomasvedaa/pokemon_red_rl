"""English Red RAM offsets and episode scoring."""

PARTY_SIZE = 0xD163
PARTY = 0xD16B
OWNED = 0xD2F7
SEEN = 0xD30A
BADGES = 0xD356
MAP = 0xD35E
Y = 0xD361
X = 0xD362
BATTLE = 0xD057
EVENTS = 0xD747

# Bit indices from https://github.com/pret/pokered/blob/master/constants/event_constants.asm
STORY = {
    0x18: "Town map",
    0x24: "Oak's Poke Balls", 0x25: "Pokedex",
    0x38: "Parcel delivered", 0x39: "Parcel collected",
}
TRAINERS = {
    0x72: "Pewter Gym trainer", 0x77: "Brock",
    **{0x562+i: f"Viridian Forest {i+1}" for i in range(3)},
    **{0x3E2+i: f"Route 3 trainer {i+1}" for i in range(8)},
}
WEIGHTS = dict(position=1, map=1, level=1, trainer=5, species=10, story=10, badge=150,
               milestone=1, zone=10, exit=15, quest=1,
               stuck=-0.01, loop=-0.02, menu=-0.01, stale=-0.01,
               parcel_return=30, damage=0.1, battle_wait=-0.02, rival_start=0, rival_win=30, rival_loss=-5)

LAB_MAP = 40
LAB_EVENT = 0x23
TILEMAP = 0xC3A0
STUCK_THRESHOLD = 20
LOOP_THRESHOLD = 8
MAX_LOOP_PERIOD = 12
STALE_THRESHOLD = 50
STALE_LIMIT = 300

# Additional points beyond the standard map and story bonuses.
MAP_BONUSES = {**{town: 40 for town in range(1, 11)}, 51: 30, 12: 5}
QUEST_BONUSES = {"Parcel collected": 20, "Parcel delivered": 40, "Pokedex": 20}
ROUTE_1 = 12

VIRIDIAN_MART = 0x2A
PALLET_TOWN = 0

ENEMY_SPECIES = 0xCFE5
ENEMY_HP = 0xCFE6
ENEMY_MAX_HP = 0xCFF4
ACTIVE_PP = 0xD02D
BATTLE_GRACE = 30
BATTLE_LIMIT = 200

DIALOG_GRACE = 20
DIALOG_HEAVY = 50
DIALOG_LIMIT = 150
GLOBAL_LIMIT = 500

ACTIVE_MOVES = 0xD01C
GROWL = 45
REVISIT_WINDOW = 50
REVISIT_COST = (0, 0, 0, 0.02, 0.05, 0.10)

SIMPLE_LIMIT = 750
SIMPLE_WEIGHTS = dict(position=0.05, map=5, level=1, damage=0.1, rival_win=10,
                      viridian=20, pickup=20, delivery=30, badge=50,
                      step=-0.001, rival_loss=-1)

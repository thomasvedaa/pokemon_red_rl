"""Read a snapshot for scoring and reporting, independent of observations."""

from dataclasses import dataclass
from . import constants as c


@dataclass(frozen=True)
class Snapshot:
    position: tuple
    party: tuple
    battle: int
    badges: int
    owned: int
    seen: int
    story: frozenset
    trainers: frozenset

    rival_completed: bool
    starter_exp: int
    text_box: bool
    start_menu: bool = False
    enemy_species: int = 0
    enemy_hp: int = 0
    enemy_max: int = 0
    pp: tuple = ()
    dialogue: bytes = b""
    moves: tuple = ()

    @property
    def level(self):
        return max((mon["level"] for mon in self.party), default=0)


def read(ram):
    def word(address):
        return ram[address] * 256 + ram[address + 1]

    def dex(address):
        return int.from_bytes(ram[address:address+19], "little") & ((1 << 151) - 1)

    def flags(names):
        return frozenset(name for bit, name in names.items()
                         if ram[c.EVENTS + bit // 8] & (1 << (bit % 8)))

    # A bordered text box or menu on the 20-column screen tile map.
    tiles = bytes(ram[c.TILEMAP:c.TILEMAP + 360])
    text_box = b"\x79\x7a" in tiles and b"\x7d\x7a" in tiles
    # The English Start menu spans columns 10–19 on the top row.
    start_menu = not ram[c.BATTLE] and tiles[10:20] == b"\x79" + b"\x7a" * 8 + b"\x7b"
    completed = bool(ram[c.EVENTS + c.LAB_EVENT // 8] & (1 << (c.LAB_EVENT % 8)))
    exp = int.from_bytes(ram[c.PARTY + 14:c.PARTY + 17], "big")
    party = []
    for i in range(min(6, ram[c.PARTY_SIZE])):
        base = c.PARTY + i * 44
        party.append(dict(species=ram[base], level=ram[base+33],
                          hp=word(base+1), max_hp=word(base+34)))
    return Snapshot((ram[c.MAP], ram[c.X], ram[c.Y]), tuple(party),
                    ram[c.BATTLE], ram[c.BADGES], dex(c.OWNED), dex(c.SEEN),
                    flags(c.STORY), flags(c.TRAINERS), completed, exp, text_box, start_menu,
                    ram[c.ENEMY_SPECIES], word(c.ENEMY_HP), word(c.ENEMY_MAX_HP),
                    tuple(v & 63 for v in ram[c.ACTIVE_PP:c.ACTIVE_PP+4]),
                    # Only sample the two text rows inside the lower dialogue box.
                    tiles[281:299] + tiles[321:339] if tiles[240:242] == b"\x79\x7a" else b"",
                    tuple(ram[c.ACTIVE_MOVES:c.ACTIVE_MOVES+4]))

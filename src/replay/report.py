"""Standalone episode report with one coordinate grid per visited map."""

from collections import defaultdict
from html import escape
from math import log1p


def bars(values):
    peak = max(map(abs, values.values()), default=0) or 1
    return "".join(f'<div class="bar">{escape(label.title())}<progress max="{peak}" '
                   f'style="accent-color:{"#be3344" if n < 0 else ""}" value="{abs(n)}"></progress><b>{n:g}</b></div>' for label, n in values.items())


def heatmaps(visits):
    maps = defaultdict(list)
    for area, x, y, n in visits:
        maps[area].append((x, y, n))
    for area, cells in maps.items():
        peak = max(n for x, y, n in cells)
        left = min(x for x, y, n in cells)
        top = min(y for x, y, n in cells)
        width = max(x for x, y, n in cells) - left + 1
        height = max(y for x, y, n in cells) - top + 1
        yield f'<h3>Map {area} · {len(cells)} tiles · peak {peak}</h3>'
        yield f'<div class="scroll"><div class="grid" style="grid-template-columns:repeat({width+1},44px)">'
        yield '<small>Y / X</small>'
        for x in range(left, left+width):
            yield f'<small>{x}</small>'
        for row in range(height):
            yield f'<small style="grid-area:{row+2}/1">{top+row}</small>'
        for x, y, n in cells:
            light = 96 - 64 * log1p(n) / log1p(peak)
            color = 'white' if light < 54 else '#102333'
            yield (f'<span title="({x}, {y})" style="grid-area:{y-top+2}/{x-left+2};'
                   f'background:hsl(174 65% {light}%);color:{color}">{n}</span>')
        yield '</div></div>'


def geography(visits):
    maps = {m for m, x, y, n in visits}
    north = min((y for m, x, y, n in visits if m == 12), default=None)
    reached = "Oak's Lab"
    if 0 in maps:
        reached = "Pallet Town"
    detail = "Route 1 not reached"
    if north is not None:
        section = "northern exit" if north <= 2 else "north" if north < 12 else "middle" if north < 24 else "south"
        reached = f"Route 1 · {section}"
        detail = f"Furthest north on Route 1: Y={north} · {35-north} rows north of the southern edge"
    for area, label in [(1, "Viridian City"), (13, "Route 2"), (51, "Viridian Forest"), (2, "Pewter City")]:
        if area in maps:
            reached = label
    return f"<section><h2>Furthest milestone · {reached}</h2>{detail}<br><small>Tracked route: Oak's Lab to Pewter City</small></section>"


def evaluation_panel(summary):
    if not summary:
        return ""
    rows = []
    for row in summary["episodes"]:
        north = row["north_y"] if row["north_y"] is not None else "—"
        parcel = "Delivered" if row.get("delivery") else "Collected" if row.get("pickup") else "—"
        rows.append(f"<tr><td>{row['seed']}</td><td>{row['reward']:g}</td>"
                    f"<td>{row['steps']}</td><td>{'Won' if row['rival_win'] else '—'}</td>"
                    f"<td>{escape(row['furthest'])}</td><td>{north}</td><td>{parcel}</td></tr>")
    parcel_rates = ""
    if "pickup_rate" in summary:
        parcel_rates = (f"<p>Parcel collected {summary['pickup_rate']:.0%} · "
                        f"Delivered {summary['delivery_rate']:.0%}</p>")
    return f"""<section><h2>Checkpoint · five evaluations</h2>
    <strong>Mean reward {summary['mean_reward']:g}</strong>
    <p>Range {summary['min_reward']:g} to {summary['max_reward']:g} · Furthest milestone {escape(summary['furthest'])}</p>
    <p>Rival wins {summary['rival_win_rate']:.0%} · Route 1 {summary['route1_rate']:.0%} · Viridian City {summary['viridian_rate']:.0%}</p>
    {parcel_rates}
    <div class="scroll"><table style="width:100%;text-align:center"><tr><th>Seed</th><th>Reward</th>
    <th>Steps</th><th>Rival</th><th>Furthest</th><th>Route 1 min Y</th><th>Parcel</th></tr>{''.join(rows)}</table></div>
    </section><h2>Best replay · seed {summary['replay_seed']}</h2>"""


def write_report(folder, stats, evaluation=None):
    cards = ''.join(f'<div>{label}<strong>{stats[key]:g}</strong></div>' for label, key in [
        ('Reward', 'total_reward'), ('Steps', 'step'), ('Steps/s', 'steps_per_second'),
        ('Unique tiles', 'visited_positions'), ('Maps', 'visited_maps'),
        ('Peak level', 'best_level'), ('Badges', 'badges'), ('Trainer wins', 'trainers_won'),
        ('Wild battles', 'wild_battles'), ('Most before a new area', 'max_wild_since_area'),
        ('Story events', 'story_events'), ('Seen', 'seen'), ('Owned', 'owned')])
    party = ' · '.join(f"#{m['species']} Lv. {m['level']} — {m['hp']}/{m['max_hp']} HP"
                       for m in stats['party'])
    events = escape(' · '.join(stats['events']) or 'No tracked milestones reached.')
    battle = {0: 'Outside battle', 1: 'Wild battle', 2: 'Trainer battle'}.get(stats['battle'], 'Transition')
    css = """
    body{background:#eef3f7;color:#183146;font:16px system-ui;margin:4% auto;width:min(94%,960px)}
    section,.cards div{background:white;padding:20px;border-radius:12px;margin-bottom:12px}
    .cards,.pair{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(132px,1fr))}
    .pair{grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr))}
    strong{display:block;font-size:26px;color:#086860}h2{margin-top:0}
    .bar{display:grid;grid-template-columns:85px 1fr 55px;align-items:center;gap:8px;margin:9px 0}
    progress{accent-color:#097d75;width:100%}.pair section+section progress{accent-color:#4257bd}
    .scroll{overflow:auto;max-height:540px}.grid{display:grid;gap:2px;text-align:center;line-height:40px}
    span{border-radius:5px;font-size:13px}small{color:#50677d}
    """
    html = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>Episode report</title><style>{css}</style>
    <small>AGENT / {escape(folder.name)}</small><h1>Episode summary</h1>
    {evaluation_panel(evaluation)}
    {geography(stats["visits"])}
    <p>Stall limit reached: {escape(stats.get("stall_reason") or "none")}</p>
    <div class="cards">{cards}</div>
    <div class="pair"><section><h2>Reward by source</h2>{bars(stats['rewards'])}</section>
    <section><h2>Actions taken</h2>{bars(stats['actions'])}</section></div>
    <section><h2>Final party · {battle}</h2>{party}<p>{events}</p>
    <small>Species use internal IDs. Only selected early milestones and trainers are tracked.</small></section>
    <section><h2>Position heatmaps</h2>Initial position and outdoor or indoor movement samples. Battles and detected text boxes are excluded.
    Darker tiles have more samples on a logarithmic scale within each map.
    {''.join(heatmaps(stats['visits']))}</section>"""
    (folder / "report.html").write_text(html, encoding="utf-8")

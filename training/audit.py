"""Compares runs made by the simulator (SimHost mode "history") with the player's own run files. Only reads them."""
import collections
import glob
import json
import os
import statistics as st
import sys

real, sim = [], []
for path in glob.glob(os.path.expandvars(r"%APPDATA%\SlayTheSpire2\steam\*\profile1\saves\history\*.run")):
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    if run["game_mode"] == "standard" and not run["modifiers"]:
        real.append(run)
for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as f:
        sim += [json.loads(line) for line in f]
print(f"{len(real)} real runs, {len(sim)} simulated runs")
name = lambda x: str(x).split(".")[-1]
hard = lambda run: "A5-10" if run["ascension"] >= 5 else "A0-4"


def floors(runs):
    for run in runs:
        hero = {p["id"]: p["character"] for p in run["players"]}
        for act, points in enumerate(run["map_point_history"]):
            for at, point in enumerate(points):
                rooms = point.get("rooms") or [{}]
                for p in point["player_stats"]:
                    yield run, act, at, len(points), point["map_point_type"], [r.get("room_type") for r in rooms], rooms, p, hero.get(p["player_id"], "CHARACTER.REGENT")


def spread(values):
    v = sorted(values)
    return f"n{len(v):<6} min {v[0]:>6.4g}  low {v[len(v) // 10]:>6.4g}  middle {st.median(v):>6.4g}  high {v[len(v) * 9 // 10]:>6.4g}  max {v[-1]:>6.4g}" if v else "none"


def both(title, pick):
    print(f"\n### {title}")
    tables = []
    for runs in (real, sim):
        t = collections.defaultdict(list)
        for f in floors(runs):
            for key, value in pick(*f) or ():
                t[key].append(value)
        tables.append(t)
    for key in sorted(set(tables[0]) | set(tables[1]), key=str):
        print(f"  {str(key):<34} real {spread(tables[0].get(key, []))}\n  {'':<34} sim  {spread(tables[1].get(key, []))}")


size = lambda p, k: len(p.get(k) or [])
both("gold from fights", lambda run, act, at, n, kind, types, rooms, p, hero: [((hard(run), kind, f"act {act + 1}"), p["gold_gained"])] if kind in ("monster", "elite", "boss", "treasure") else None)
both("cards offered per floor", lambda run, act, at, n, kind, types, rooms, p, hero: [(kind, size(p, "card_choices"))])
both("relics offered per floor", lambda run, act, at, n, kind, types, rooms, p, hero: [(kind, size(p, "relic_choices"))])
both("share of fights offering a potion", lambda run, act, at, n, kind, types, rooms, p, hero: [(kind, float(size(p, "potion_choices") > 0))] if kind in ("monster", "elite", "boss") else None)
both("healed at a rest site, share of max", lambda run, act, at, n, kind, types, rooms, p, hero: [((hard(run), "HEAL"), p["hp_healed"] / max(1, p["max_hp"]))] if kind == "rest_site" and "HEAL" in (p.get("rest_site_choices") or []) else None)
both("choices at one rest site", lambda run, act, at, n, kind, types, rooms, p, hero: [("all", size(p, "rest_site_choices"))] if kind == "rest_site" else None)
both("health at an act's first room, share of max", lambda run, act, at, n, kind, types, rooms, p, hero: [((hard(run), f"act {act + 1}"), p["current_hp"] / max(1, p["max_hp"]))] if at == 0 else None)
both("floors in a finished act", lambda run, act, at, n, kind, types, rooms, p, hero: [((hard(run), f"act {act + 1}"), n)] if at == 0 and act + 1 < len([a for a in run["map_point_history"] if a]) else None)
both("turns per fight", lambda run, act, at, n, kind, types, rooms, p, hero: [(kind, r.get("turns_taken", 0)) for r in rooms if r.get("room_type") in ("monster", "elite", "boss")])
for field in ("cards_gained", "upgraded_cards", "cards_removed", "cards_transformed", "cards_enchanted", "gold_gained", "hp_healed", "max_hp_gained", "potion_used", "potion_discarded", "bought_relics", "bought_potions"):
    both(f"per floor: {field}", lambda run, act, at, n, kind, types, rooms, p, hero, field=field: [("all", p.get(field) or 0 if isinstance(p.get(field, 0), int) else size(p, field))])

print("\n### rooms, share of floors by map symbol")
for title, runs in (("real", real), ("sim", sim)):
    t = collections.Counter()
    seen = set()
    for run, act, at, n, kind, types, rooms, p, hero in floors(runs):
        if (id(run), act, at) not in seen:
            seen.add((id(run), act, at))
            t[(kind, "+".join(str(x) for x in types))] += 1
    total = collections.Counter()
    for (kind, _), c in t.items():
        total[kind] += c
    print(f"  {title}: " + ", ".join(f"{k[0]}>{k[1]} {c / total[k[0]]:.1%}" for k, c in sorted(t.items())))


def names(runs):
    out = collections.defaultdict(collections.Counter)
    for run, act, at, n, kind, types, rooms, p, hero in floors(runs):
        for r in rooms:
            out["rooms"][name(r.get("model_id"))] += 1
        if "REGENT" in hero:
            for c in p.get("card_choices") or []:
                out["cards offered to Regent"][name(c["card"]["id"])] += 1
            for c in p.get("relic_choices") or []:
                out["relics offered to Regent"][name(c["choice"])] += 1
            for c in p.get("potion_choices") or []:
                out["potions offered to Regent"][name(c["choice"])] += 1
        for c in p.get("rest_site_choices") or []:
            out["rest site choices"][name(c)] += 1
        for c in p.get("event_choices") or []:
            out["event choices"][c["title"]["key"]] += 1
        for c in p.get("ancient_choice") or p.get("ancient_choices") or []:
            out["ancient choices"][str(c.get("TextKey") or c.get("title", {}).get("key"))] += 1
    return out


a, b = names(real), names(sim)
print("\n### seen in real runs but never in the simulator")
for k in a:
    print(f"  {k}: " + (", ".join(f"{x} {c}x" for x, c in a[k].most_common() if x not in b[k]) or "nothing") + f"   [{len(a[k])} kinds real, {len(b[k])} sim]")
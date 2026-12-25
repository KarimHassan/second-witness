"""Both applications together: python trials/reach/count.py   (reads results and tests beside it)

results/mine.json holds my reading of the sets on which the two readers differ:
{"vibe": {number: true for a false alarm}, "onw": {...}}. Without it both extremes are printed.
"""
import json
import pathlib
import random
import sys

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "properties"))
from alarms import sets  # noqa: E402

R = here / "results"


def load(name):
    return json.load(open(R / f"{name}.json"))


def false(said):
    return any(w != "documentation" for w in said.values())


mine = load("mine") if (R / "mine.json").exists() else None
rows, alarm, differ = {}, {}, []
for app in ("vibe", "onw"):
    ea, eg = load(f"{app}-effect-astra"), load(f"{app}-effect-glm")
    for r in load(app):
        name = r["function"]
        rows[name] = [m["caught"] for i, m in enumerate(r["mistakes"]) if not ea[name][i] == eg[name][i] == "nothing"]
    a, g = load(f"{app}-alarms-astra"), load(f"{app}-alarms-glm")
    for n, name, key, _ in sets(str(R / f"{app}.json"), str(here / "tests" / app)):
        x, y = false(a[str(n)]), false(g[str(n)])
        if x != y:
            differ.append((app, n, name, key))
            alarm[name, key] = mine[app][str(n)] if mine else None
        else:
            alarm[name, key] = x


def result(names, arm, unsure):
    caught = sum(bool(m[f"{arm}/{n}"]) for name in names for m in rows[name] for n in (1, 2))
    total = sum(2 * len(rows[name]) for name in names)
    alarms = 0
    for name in names:
        for n in (1, 2):
            v = alarm.get((name, f"{arm}/{n}"), False)
            alarms += unsure if v is None else v
    return caught / total, alarms / (2 * len(names)), caught, total, alarms


names = list(rows)
print(len(names), "functions,", len(differ), "sets on which the readers differ")
for label, u_old, u_new in ([("as decided", 0, 0)] if mine else [("worst for types", 0, 1), ("best for types", 1, 0)]):
    old, new = result(names, "old", u_old), result(names, "types", u_new)
    rng, d = random.Random(0), []
    for _ in range(10000):
        some = rng.choices(names, k=len(names))
        o, t = result(some, "old", u_old), result(some, "types", u_new)
        d.append((t[0] - o[0], t[1] - o[1]))
    print(label)
    for arm, x in (("old", old), ("types", new)):
        print(f"  {arm:6} caught {x[2]} of {x[3]} ({x[0]:.1%}), false alarms {x[4]} of {2 * len(names)} ({x[1]:.1%})")
    for k, title in enumerate(("caught", "false alarms")):
        s = sorted(x[k] for x in d)
        print(f"  difference in {title}: {new[k] - old[k]:+.1%} ({s[250]:+.1%} to {s[9749]:+.1%})")

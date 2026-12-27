"""python trials/extremes/count.py   (reads results and tests beside it)

results/mine.json holds my reading of the sets on which the two readers differ, or one gave no answer.
"""
import json
import pathlib
import random
import sys

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "properties"))
from alarms import sets  # noqa: E402

R, LIBS, ARMS = here / "results", ("control", "filterpy"), ("old", "new")


def load(name):
    return json.load(open(R / f"{name}.json"))


def false(said):
    return None if said is None else any(w != "documentation" for w in said.values())


mine, rows, alarm, unsure, right = load("mine"), {}, {}, set(), []
for lib in LIBS:
    ea, eg = load(f"{lib}-effect-astra"), load(f"{lib}-effect-glm")
    for r in load(lib):
        name = r["function"]
        rows[name] = {"lib": lib, "ordinary": [
            m["caught"] for i, m in enumerate(r["mistakes"])
            if name not in ea or not ea[name][i] == eg[name][i] == "nothing"]}
    for r in load(f"{lib}-hidden"):
        rows[r["function"]]["hidden"] = [m["caught"] for m in r["mistakes"]]
    a, g = load(f"{lib}-alarms-astra"), load(f"{lib}-alarms-glm")
    for n, name, key, _ in sets(str(R / f"{lib}.json"), str(here / "tests" / lib)):
        x, y = false(a[str(n)]), false(g[str(n)])
        if x is None or y is None or x != y:
            unsure.add((name, key))
            alarm[name, key] = mine[lib][str(n)]
        else:
            alarm[name, key] = x
        if not alarm[name, key] and a[str(n)]:
            right.append((name, key))


def result(names, arm, doubt=None):
    out = []
    for kind in ("hidden", "ordinary"):
        total = sum(2 * len(rows[n][kind]) for n in names)
        caught = sum(bool(m[f"{arm}/{s}"]) for n in names for m in rows[n][kind] for s in (1, 2))
        out.append((caught, total))
    alarms = sum(doubt[arm] if doubt and (n, f"{arm}/{s}") in unsure else alarm.get((n, f"{arm}/{s}"), False)
                 for n in names for s in (1, 2))
    return [*out, (alarms, 2 * len(names))]


TITLES = ("hidden caught", "ordinary caught", "false alarms")
print(len(rows), "functions;", len(alarm), "sets with a failing test,", len(unsure), "decided by me")
for some in (*LIBS, "both"):
    names = [n for n in rows if some in (rows[n]["lib"], "both")]
    for arm in ARMS:
        print(f"{some:9}{arm}: " + "; ".join(f"{t} {c} of {n} ({c / n:.1%})" for t, (c, n) in zip(TITLES, result(names, arm))))
names, rng = list(rows), random.Random(0)
draws = []
for _ in range(10000):
    some = rng.choices(names, k=len(names))
    draws.append([c / n - d / m for (c, n), (d, m) in zip(result(some, "new"), result(some, "old"))])
now = [c / n - d / m for (c, n), (d, m) in zip(result(names, "new"), result(names, "old"))]
for i, title in enumerate(TITLES):
    s = sorted(d[i] for d in draws)
    print(f"new against old, {title}: {now[i]:+.1%} (95 % interval {s[250]:+.1%} to {s[9749]:+.1%})")
for label, doubt in (("against", {"old": 0, "new": 1}), ("for", {"old": 1, "new": 0})):
    o, n = result(names, "old", doubt)[2], result(names, "new", doubt)[2]
    print(f"false alarms with every set I decided {label} the new request: {n[0]} against {o[0]}, {n[0] / n[1] - o[0] / o[1]:+.1%}")
if "-v" in sys.argv:
    for name in sorted({n for n, _ in right}):
        print(name, [k for n, k in right if n == name])

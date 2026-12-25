"""python trials/properties/count.py PLANTED ALARMS_ASTRA ALARMS_GLM EFFECT_ASTRA EFFECT_GLM MINE.json TESTS_ROOT

MINE.json holds my reading of the sets on which the two models differ: {number: true for a false alarm}.
"""
import json
import random
import sys

from alarms import sets

planted, alarm_a, alarm_g, effect_a, effect_g, mine = (json.load(open(p)) for p in sys.argv[1:7])
rows = {r["function"]: r for r in planted}
arms = list(dict.fromkeys(k.split("/")[0] for k in planted[0]["sets"]))


def false(said):
    return None if said is None else any(w != "documentation" for w in said.values())


alarm, differ = {}, 0
for n, name, key, _ in sets(sys.argv[1], sys.argv[7]):
    a, g = false(alarm_a[str(n)]), false(alarm_g[str(n)])
    if a is None or g is None or a != g:
        differ += 1
        alarm[name, key] = mine[str(n)]
    else:
        alarm[name, key] = a
print(len(alarm), "sets with a failing test, the readers differ on", differ)


def nothing(name, i):
    return effect_a[name][i] == effect_g[name][i] == "nothing"


def result(names, arm):
    caught = total = alarms = 0
    for name in names:
        for i, m in enumerate(rows[name]["mistakes"]):
            if not nothing(name, i):
                total += 2
                caught += sum(bool(m["caught"][f"{arm}/{n}"]) for n in (1, 2))
        alarms += sum(alarm.get((name, f"{arm}/{n}"), False) for n in (1, 2))
    return caught, total, alarms, 2 * len(names)


print("left out as changing nothing:", sum(nothing(n, i) for n in effect_a for i in range(len(effect_a[n]))))
names = list(rows)
for arm in arms:
    c, t, f, s = result(names, arm)
    usable = sum(r["sets"][f"{arm}/{n}"]["pass"] > 0 for r in planted for n in (1, 2))
    print(f"{arm:6} caught {c} of {t} ({c / t:.1%}); false alarms {f} of {s} ({f / s:.1%}); "
          f"sets with a passing test {usable}")
rng = random.Random(0)
for arm in arms[1:]:
    diffs = []
    for _ in range(10000):
        some = rng.choices(names, k=len(names))
        (c, t, f, s), (c0, t0, f0, s0) = result(some, arm), result(some, arms[0])
        diffs.append((c / t - c0 / t0, f / s - f0 / s0))
    c, t, f, s = result(names, arm)
    c0, t0, f0, s0 = result(names, arms[0])
    for title, k, now in (("caught", 0, c / t - c0 / t0), ("false alarms", 1, f / s - f0 / s0)):
        d = sorted(x[k] for x in diffs)
        print(f"{arm} against {arms[0]}, {title}: {now:+.1%} (95 % interval {d[250]:+.1%} to {d[9749]:+.1%})")

"""python trials/repeats/measure.py: are repeated remarks right more often, and are they matched well?"""

import itertools
import json
import pathlib
from collections import Counter, defaultdict

from secondwitness.merge import points

HERE = pathlib.Path(__file__).parent


def load(trial):
    """{(version, function): [(run, text, point)]} and {point: label}"""
    data = json.loads((HERE.parent / trial / "verdicts.json").read_text())
    remarks, label = defaultdict(list), {}
    for part in data["checked"]:
        for p in part["second"]["points"]:
            label[p["id"]] = p["label"]
            for line in p["lines"]:
                version, run = line.split("-")[:2]
                if data["lines"][line]["list"] == "LOOKS WRONG":
                    remarks[version, p["function"]].append((run, data["lines"][line]["text"], p["id"]))
    return {k: sorted(v) for k, v in remarks.items()}, label


print("Points by how many of three runs named them (grouped by the checkers)")
for version in ("old", "new"):
    table = defaultdict(Counter)
    for trial in ("wording-15", "wording-25"):
        remarks, label = load(trial)
        for (v, _), found in remarks.items():
            if v == version:
                for p in {x[2] for x in found}:
                    table[len({x[0] for x in found if x[2] == p})][label[p]] += 1
    for n in (3, 2, 1):
        c = table[n]
        print(f"  {version} {n} of 3: real {c['real']}, false {c['false']}, open {c['open']}")

print("Pairs of remarks from different runs, matched by secondwitness.merge")
for trial in ("wording-15", "wording-25"):
    both = extra = missed = 0
    for found in load(trial)[0].values():
        where = {}
        for g, group in enumerate(points([x[:2] for x in found])):
            for pair in group:
                where.setdefault(pair, g)
        for a, b in itertools.combinations(found, 2):
            if a[0] != b[0]:
                same, matched = a[2] == b[2], where[a[:2]] == where[b[:2]]
                both += same and matched
                extra += matched and not same
                missed += same and not matched
    print(f"  {trial}: {both} right, {extra} wrongly put together, {missed} missed")

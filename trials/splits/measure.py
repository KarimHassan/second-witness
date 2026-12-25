"""python trials/splits/measure.py: how often does the report split or join points wrongly?"""

import itertools
import json
import pathlib

from secondwitness.merge import points

HERE = pathlib.Path(__file__).parent
lists = json.loads((HERE / "remarks.json").read_text())
groups = json.loads((HERE / "groups.json").read_text())

both = split = joined = shown = really = 0
for one in lists:
    text = {r["id"]: r["text"] for r in one["remarks"]}
    run = {r["id"]: r["run"] for r in one["remarks"]}
    point = {i: n for n, g in enumerate(groups[one["id"]]) for i in g}
    found = points([(run[i], text[i]) for i in text])
    where = {pair: n for n, g in enumerate(found) for pair in g}
    shown, really = shown + len(found), really + len(groups[one["id"]])
    for a, b in itertools.combinations(text, 2):
        if run[a] != run[b]:
            same = point[a] == point[b]
            matched = where[run[a], text[a]] == where[run[b], text[b]]
            both += same and matched
            if same != matched:
                split += same
                joined += matched
                print(f"\n{'split' if same else 'joined wrongly'}: {one['function']}, {one['mark']}"
                      f"\n  {text[a][:150]}\n  {text[b][:150]}")
print(f"\n{both + split} pairs make the same point: {both} shown as one, {split} split "
      f"({split / (both + split):.0%}). {joined} pairs joined wrongly.")
print(f"{shown} points shown, {really} different points in the remarks")

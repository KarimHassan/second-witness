"""Compare the method with the two references: python trials/sorting/measure.py pyet|scores"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
library = sys.argv[1]
astra, glm, sonnet = (json.load(open(HERE / f"{w}-{library}.json")) for w in ("astra", "glm", "sonnet"))
rows = json.load(open(HERE.parent / "across" / "remarks.json"))[library + "-wrong"]
agreed = [r for r in rows if astra[r["id"]] == glm[r["id"]]]
print(f"references agree on {len(agreed)} of {len(rows)} ({len(agreed) / len(rows):.0%})")
for kind in ("number", "wording"):
    ours = [sonnet[r["id"]] for r in agreed if astra[r["id"]] == kind]
    n = ours.count("wording")
    print(f"{kind}: {len(ours)}, of them called wording: {n} ({n / max(len(ours), 1):.0%})")
for r in rows:
    a, g, s = (x[r["id"]] for x in (astra, glm, sonnet))
    if len({a, g, s}) > 1:
        print(f"\n{r['id']} astra {a}, glm {g}, sonnet {s}\n   {r['function']}: {r['text']}")

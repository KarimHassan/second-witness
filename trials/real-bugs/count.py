"""Count, as the README lays down.

    count.py RESULTS [-v]

RESULTS holds chosen.json, tool/, review/, judged/, found.json and mine.json, where Claude settled what the two judges saw differently.
"""
import itertools
import json
import pathlib
import random
import sys

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from look import label  # noqa: E402

results = pathlib.Path(sys.argv[1])
rows = json.loads((results / "chosen.json").read_text())
found = json.loads((results / "found.json").read_text())
mine = json.loads((results / "mine.json").read_text())
per = []
for row in rows:
    name = label(row)
    said = [json.loads((results / "judged" / w / f"{name}.json").read_text()) if (results / "judged" / w / f"{name}.json").exists()
            else {} for w in ("astra", "glm")]
    both = bool(said[1])
    said[1] = said[1] or said[0]                # GLM was stopped after 12 of the 60: see the README
    same = {k: said[0][k]["same"] == "yes" if said[0][k]["same"] == said[1][k]["same"] else mine[f"{name} {k}"] == "yes" for k in said[0]}
    one = {"repo": row["repo"], "name": name, "both": both, "settled": all(row["read"][w]["documentation"] == "settles" for w in ("astra", "glm"))}
    for n in (1, 2):
        shown = found[name].get(str(n))
        one[f"R{n}"] = any(v for k, v in same.items() if k.startswith(f"review/{n}/"))
        one[f"T{n}"] = any(p["found"] for p in shown or [])
        one[f"D{n}"] = one[f"T{n}"] or any(v for k, v in same.items() if k.startswith((f"doc/{n}/", f"tool/{n}/")))
        one[f"ran{n}"] = shown is not None
        for arm, starts in (("R", f"review/{n}/"), ("T", f"tool/{n}/"), ("D", f"doc/{n}/")):
            rest = [k for k in same if k.startswith(starts) and not same[k]
                    and not (arm == "T" and shown[int(k.split("/")[-1])]["found"])]
            one[f"other {arm}{n}"] = len(rest)
            for word in ("wrong", "right"):
                one[f"{word} {arm}{n}"] = sum(said[0][k]["right"] == said[1][k]["right"] == word for k in rest)
    per.append(one)


def share(some, kind):
    def f(o):
        r, t, d = (lambda x: [o[x + "1"], o[x + "2"]]), 0, 0
        pairs = list(itertools.product((1, 2), (1, 2)))
        return {"one review": sum(r("R")) / 2, "tool": sum(r("T")) / 2, "two reviews": any(r("R")), "two runs of the tool": any(r("T")),
                "review and tool": sum(o[f"R{a}"] or o[f"T{b}"] for a, b in pairs) / 4,
                "tool, with its remarks": sum(r("D")) / 2,
                "review and tool, with its remarks": sum(o[f"R{a}"] or o[f"D{b}"] for a, b in pairs) / 4}[kind]
    return 100 * sum(map(f, some)) / len(some) if some else float("nan")


KINDS = ("one review", "tool", "two reviews", "two runs of the tool", "review and tool", "tool, with its remarks",
         "review and tool, with its remarks")
repos = sorted({o["repo"] for o in per})
by = {r: [o for o in per if o["repo"] == r] for r in repos}
dice = random.Random(0)
draws = [[o for r in dice.choices(repos, k=len(repos)) for o in by[r]] for _ in range(4000)]


def interval(f):
    x = sorted(map(f, draws))
    return f"{x[100]:.0f} to {x[3899]:.0f}"


print(len(per), "mistakes,", len(repos), "projects; read by both judges:", sum(o["both"] for o in per))
for k in KINDS:
    print(f"{k:36s} {share(per, k):5.1f} %   ({interval(lambda s: share(s, k))})")
for k in ("review and tool", "two reviews"):
    print(f"gain over one review, {k:15s} {share(per, k) - share(per, 'one review'):5.1f}   "
          f"({interval(lambda s: share(s, k) - share(s, 'one review'))})")
print("tool in some run, no review:", [o["name"] for o in per if (o["T1"] or o["T2"]) and not (o["R1"] or o["R2"])])
print("review in some run, tool never:", sum((o["R1"] or o["R2"]) and not (o["T1"] or o["T2"]) for o in per))
print("both", sum((o["R1"] or o["R2"]) and (o["T1"] or o["T2"]) for o in per), " neither",
      sum(not (o["R1"] or o["R2"] or o["T1"] or o["T2"]) for o in per), " tool gave nothing", sum(not o[f"ran{n}"] for o in per for n in (1, 2)), "runs")
for arm, what in (("R", "review"), ("T", "tool, tests"), ("D", "tool, remarks on the documentation")):
    print(f"{what}: other points for each function {sum(o[f'other {arm}{n}'] for o in per for n in (1, 2)) / 2 / len(per):.2f}, both judges say wrong "
          f"{sum(o[f'wrong {arm}{n}'] for o in per for n in (1, 2)) / 2 / len(per):.2f}, both say right {sum(o[f'right {arm}{n}'] for o in per for n in (1, 2)) / 2 / len(per):.2f}")
for word, some in (("documentation settles it", [o for o in per if o["settled"]]), ("the rest", [o for o in per if not o["settled"]])):
    print(f"{word} ({len(some)}):", ", ".join(f"{k} {share(some, k):.0f} %" for k in KINDS[:5]))
if "-v" in sys.argv:
    for o in per:
        print(o["name"], "".join("x" if o[k] else "." for k in ("R1", "R2")), "".join("x" if o[k] else "." for k in ("T1", "T2")),
              "".join("x" if o[k] else "." for k in ("D1", "D2")), "settled" if o["settled"] else "")
again = json.loads((results / "without-plugin/found.json").read_text())
for o in per:
    for n in (1, 2):
        o[f"T{n}"] = o[f"T{n}"] or any(p["found"] for p in again.get(o["name"], {}).get(str(n)) or [])
print("with the five functions that a pytest plugin had kept from running:")
for k in ("tool", "two runs of the tool", "review and tool"):
    print(f"{k:36s} {share(per, k):5.1f} %")
print("tool in some run, no review:", [o["name"] for o in per if (o["T1"] or o["T2"]) and not (o["R1"] or o["R2"])])

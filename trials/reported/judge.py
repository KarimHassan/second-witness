"""Astra says which remark describes which known mistake.   judge.py RESULTS"""
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "real-bugs"))
from models import judge  # noqa: E402

ASK = """A Python function has known mistakes. Reviewers who were not told of them wrote remarks. For each known mistake, say which
remarks describe it: the same cause, or the same wrong behaviour for the same inputs. A remark about something else in the same
place does not count. Judge by reading. Do not run code, open files or use any tool.
Answer with JSON only: for each known mistake its name and the list of the remarks' labels, {"name": ["1/0"]}, with an empty list if none.

"""


def one(row, results):
    out = results / "judged" / f"{row['function']}.json"
    if out.exists():
        return
    found = {f"{n}/{k}": x for n in (1, 2)
             for k, x in enumerate(json.loads((results / f"{row['function']}-{n}.json").read_text())["found"])}
    text = ASK + f"Function: {row['function']}\nKnown mistakes:\n{json.dumps(row['faults'], indent=1)}\n\nRemarks:\n{json.dumps(found, indent=1)}\n"
    said = judge("astra", text, lambda a: set(a) == set(row["faults"]) and all(set(v) <= set(found) for v in a.values()))
    if said is None:
        print("FAILED", row["function"])
        return
    out.write_text(json.dumps(said))


if __name__ == "__main__":
    results = pathlib.Path(sys.argv[1]).resolve()
    (results / "judged").mkdir(exist_ok=True)
    rows = json.loads((here / "faults.json").read_text())
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda r: one(r, results), rows))
    share = []
    for r in rows:
        said = json.loads((results / "judged" / f"{r['function']}.json").read_text())
        for name in r["faults"]:
            runs = [any(x.startswith(f"{n}/") for x in said[name]) for n in (1, 2)]
            share.append(runs)
            print(f"{r['function']:38}{name:10}", *("yes" if x else "no " for x in runs), ",".join(said[name]))
    print(f"one review {sum(map(sum, share)) / 2 / len(share):.1%}, either {sum(map(any, share))} of {len(share)}, both {sum(map(all, share))}")

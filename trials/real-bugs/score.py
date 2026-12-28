"""Judge what each look found.

    score.py run    REPOS_FOLDER CHOSEN.json RESULTS              the tool's tests on the code before and after
    score.py judge  REPOS_FOLDER CHOSEN.json RESULTS astra|glm    every remark, beside the correction
    score.py differ REPOS_FOLDER CHOSEN.json RESULTS              where the two differ on whether it is the same bug
"""
import ast
import json
import os
import pathlib
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

here = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "planted")]
from choose import home_of, material  # noqa: E402
from look import label, module_of  # noqa: E402
from models import judge  # noqa: E402
from plant import find  # noqa: E402
from secondwitness.scan import failures  # noqa: E402

ASK = (here / "remark-request.txt").read_text()
RUN = """import json, sys
from secondwitness.run import run_detailed
try:
    data, err = run_detailed(sys.argv[1], sys.argv[2], sys.argv[3], sys.executable, 600, True, True, sys.argv[4])
except RuntimeError as exc:
    data, err = None, str(exc)
print("RESULT" + json.dumps({"tests": data["tests"] if data else {}, "error": err}))
"""


def results_of(folder, row, tests, which):
    home = home_of(folder, row)
    root = home / "w" / f"{row['commit'][:10]}-{which}" / row["where"]
    module = ".".join(x for x in (row["package"], module_of(row)) if x)
    p = subprocess.run([str(home / "venv/bin/python"), "-c", RUN, str(tests), str(root), row["package"],
                        f"{module}:{row['function']}"], capture_output=True, text=True, cwd="/", stdin=subprocess.DEVNULL)
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT")]
    return json.loads(line[0][6:]) if line else {"tests": {}, "error": p.stderr[-300:]}


def points(results, row, n):
    """[(what the tool prints, names of the tests)] for each disagreement it shows, and its remarks on the documentation."""
    stem = pathlib.Path(results, "tool", label(row), str(n))
    said = stem.with_suffix(".txt").read_text() if stem.with_suffix(".txt").exists() else ""
    if not re.search(r"^\d+ agree", said, re.M):
        return None, []
    return list(failures(said).items()), re.findall(r"^# LOOKS WRONG: *(.+)", stem.with_suffix(".py").read_text(), re.M)


def run(folder, row, results):
    out = {}
    for n in (1, 2):
        shown, _ = points(results, row, n)
        tests = pathlib.Path(results, "tool", label(row), f"{n}.py")
        if shown is None:
            out[n] = None
            continue
        state = {}
        for which in ("before", "after"):
            twice = [results_of(folder, row, tests, which) for _ in range(2)]
            state[which] = [{t.split("::", 1)[-1]: ok for t, ok in r["tests"].items()} for r in twice]
            if not twice[0]["tests"]:
                state["error " + which] = twice[0]["error"]
        out[n] = [{"what": what, "tests": names,
                   "found": [t for t in names if all(r.get(t) is False for r in state["before"])
                             and all(r.get(t) is True for r in state["after"])]} for what, names in shown]
        out[f"errors {n}"] = {k: v for k, v in state.items() if k.startswith("error")}
    print(label(row), [out[n] and [len(p["found"]) for p in out[n]] for n in (1, 2)], flush=True)
    return out


def code_of(path, name):
    tree = ast.parse(path.read_text())
    want = re.sub(r"\[.*", "", name.split("::")[-1])
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == want:
            return ast.unparse(node)
    return name


def remarks(row, results):
    """[(where it comes from, text)] in an order drawn at random."""
    found = []
    for n in (1, 2):
        path = pathlib.Path(results, "review", label(row), f"{n}.json")
        for k, r in enumerate(json.loads(path.read_text())["found"] or []):
            found.append((f"review/{n}/{k}", "\n".join(f"{x}: {r.get(x, '')}" for x in ("where", "input", "now", "should", "why"))))
        shown, doc = points(results, row, n)
        for k, (what, names) in enumerate(shown or []):
            path = pathlib.Path(results, "tool", label(row), f"{n}.py")
            found.append((f"tool/{n}/{k}", f"test:\n{code_of(path, names[0])}\nfailed: {what}"))
        for k, text in enumerate(doc):
            found.append((f"doc/{n}/{k}", f"about the documentation: {text}"))
    random.Random(label(row)).shuffle(found)
    return found


def text_for(folder, row, results):
    before = home_of(folder, row) / "w" / f"{row['commit'][:10]}-before" / row["path"]
    source = before.read_text()
    if len(source) > 60000:
        lines = source.splitlines()
        node = find(ast.parse(source), row["function"])
        source = "\n".join(lines[max(0, node.lineno - 200):node.end_lineno + 200])
    found = remarks(row, results)
    return found, (ASK.replace("{{", "{").replace("}}", "}") + f"Function: {row['function']}\n\nFile before:\n```python\n{source}\n```\n\n" + material(folder, row)
                   + "\nRemarks:\n" + "\n\n".join(f"--- {n}\n{t}" for n, (_, t) in enumerate(found, 1)) + "\n")


def judged(folder, row, results, who):
    path = pathlib.Path(results, "judged", who, label(row) + ".json")
    found, text = text_for(folder, row, results)
    if path.exists() or not found:
        return
    ids = {str(n) for n in range(1, len(found) + 1)}
    good = lambda a: set(a) == ids and all(x["same"] in ("yes", "no") and x["right"] in ("right", "wrong", "open") for x in a.values())  # noqa: E731
    said = judge(who, text, good)
    print(who, label(row), len(found), "no answer" if said is None else sum(x["same"] == "yes" for x in said.values()), flush=True)
    if said:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({found[int(k) - 1][0]: v for k, v in said.items()}, indent=1))


if __name__ == "__main__":
    what, folder, chosen, results, *who = sys.argv[1:]
    folder, results = str(pathlib.Path(folder).resolve()), str(pathlib.Path(results).resolve())
    rows = json.load(open(chosen))
    with ThreadPoolExecutor(int(os.environ.get("RB_JOBS", "6"))) as pool:
        if what == "run":
            got = list(pool.map(lambda r: run(folder, r, results), rows))
            pathlib.Path(results, "found.json").write_text(json.dumps({label(r): g for r, g in zip(rows, got)}, indent=1))
        elif what == "judge":
            list(pool.map(lambda r: judged(folder, r, results, who[0]), rows))
    if what == "differ":
        for row in rows:
            a, b = (json.loads(pathlib.Path(results, "judged", w, label(row) + ".json").read_text()) for w in ("astra", "glm"))
            texts = dict(remarks(row, results))
            for k in a:
                if a[k]["same"] != b[k]["same"]:
                    print(f"=== {label(row)} {k} astra {a[k]['same']} glm {b[k]['same']}\n{texts[k]}\n")

"""Steps 3 (what the tool itself lists) and the reading of each commit; then the choice.

    choose.py REPOS_FOLDER CONFIRMED.json OUT_FOLDER

Goes from the newest commit back until 60 are accepted, at most 3 for each project.
"""
import json
import os
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from collect import git  # noqa: E402
from models import judge  # noqa: E402
from secondwitness.extract import outline  # noqa: E402

MOST, EACH = 60, 3
ASK = (here / "bug-request.txt").read_text()


def home_of(folder, row):
    return pathlib.Path(folder, row["repo"].replace("/", "__"))


def listed(folder, row):
    """Does `secondwitness check` take the function, in the code before?"""
    before = home_of(folder, row) / "w" / f"{row['commit'][:10]}-before"
    run = lambda *a: subprocess.run(a, cwd=before, capture_output=True, text=True, stdin=subprocess.DEVNULL)  # noqa: E731
    run("git", "init", "-q")
    p = run(sys.executable, "-m", "secondwitness", "check", f"{row['path']}::{row['function']}", "--list")
    run("rm", "-rf", ".git", ".secondwitness")
    return bool(re.match(r"1 function to check", p.stdout))


def material(folder, row):
    before = home_of(folder, row) / "w" / f"{row['commit'][:10]}-before"
    signature, doc, _ = outline((before / row["path"]).read_text(), row["function"])
    repo = home_of(folder, row) / "git"
    code = git(repo, "diff", f"{row['commit']}^1", row["commit"], "--", *row["code"]) or ""
    tests = git(repo, "diff", f"{row['commit']}^1", row["commit"], "--", *row["tests"]) or ""
    return (f"Commit: {row['subject']}\n\nSignature and documentation before:\n```python\n{signature}\n```\n{doc}\n\n"
            f"Change in the code:\n```diff\n{code[:40000]}\n```\n\nChange in the tests:\n```diff\n{tests[:20000]}\n```\n")


def read(job):
    folder, out, row = job
    path = pathlib.Path(out, "bugs", f"{row['commit'][:10]}.json")
    if path.exists():
        return json.loads(path.read_text())
    if not listed(folder, row):
        said = {"listed": False}
    else:
        text = ASK.format(name=row["function"]) + material(folder, row)
        good = lambda a: a["kind"] in ("bug", "other") and a["documentation"] in ("settles", "silent", "wrong") and a["shows"] in ("yes", "no") and a["what"]  # noqa: E731
        said = {"listed": True, "astra": judge("astra", text, good)}
        if said["astra"] and (said["astra"]["kind"], said["astra"]["shows"]) == ("bug", "yes"):     # else it is out already
            said["glm"] = judge("glm", text, good)
        if None in said.values():
            print("no answer", row["repo"], row["commit"][:10], flush=True)
            return said
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(said, indent=1))
    return said


def accepted(said):
    return said["listed"] and all((said.get(w) or {}).get("kind") == "bug" and said[w]["shows"] == "yes" for w in ("astra", "glm"))


if __name__ == "__main__":
    folder, confirmed, out = sys.argv[1:]
    rows = sorted((r for r in json.load(open(confirmed)) if r["state"] == "confirmed"),
                  key=lambda r: r["when"][:10], reverse=True)
    chosen, each, seen = [], {}, []
    with ThreadPoolExecutor(int(os.environ.get("RB_JOBS", "5"))) as pool:
        while rows and len(chosen) < MOST:
            some = [r for r in rows if each.get(r["repo"], 0) < EACH][:20]
            rows = [r for r in rows if r not in some and each.get(r["repo"], 0) < EACH]
            for row, said in zip(some, pool.map(read, [(folder, out, r) for r in some])):
                seen.append(row | {"read": said})
                if accepted(said) and each.get(row["repo"], 0) < EACH and len(chosen) < MOST:
                    each[row["repo"]] = each.get(row["repo"], 0) + 1
                    chosen.append(row | {"read": said})
            print(len(seen), "read,", len(chosen), "chosen, back to", some[-1]["when"][:10] if some else "-", flush=True)
    json.dump(chosen, open(pathlib.Path(out, "chosen.json"), "w"), indent=1)
    json.dump(seen, open(pathlib.Path(out, "seen.json"), "w"), indent=1)

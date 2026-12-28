"""Find commits that changed one function the tool can check, and a test.

    collect.py REPOS_FOLDER OUT.json [START] [END]

REPOS_FOLDER gets a clone of each project of repos.txt. Step 4 of the README, running the tests, is confirm.py.
"""
import ast
import json
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from secondwitness import check
from secondwitness.extract import outline

here = pathlib.Path(__file__).resolve().parent
FIX = re.compile(r"\b(fix\w*|bug\w*|correct\w*|wrong\w*|regression|incorrect\w*|crash\w*)\b", re.I)


def git(repo, *a, tries=6):
    for _ in range(tries):
        p = subprocess.run(["git", "-C", str(repo), *a], capture_output=True)
        if p.returncode == 0:
            return p.stdout.decode("utf-8", "replace")
    return None


def clone(folder, name, start):
    to = pathlib.Path(folder, name.replace("/", "__"))
    for _ in range(6):
        if (to / "ok").exists():
            return to
        subprocess.run(["rm", "-rf", str(to)])
        p = subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "--single-branch",
                            f"https://github.com/{name}", str(to / "git")], capture_output=True, text=True,
                           env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin:/opt/homebrew/bin"})
        if p.returncode == 0:
            (to / "ok").write_text("")
            return to
    return None


def is_test(path):
    base = path.split("/")[-1]
    return path.endswith(".py") and (any(p in ("test", "tests", "testing") for p in path.split("/")[:-1])
                                     or bool(re.match(r"test_|.*_tests?\.py$", base)))


def bare(node):
    copy = ast.parse(ast.unparse(node)).body[0]
    if ast.get_docstring(copy) is not None:
        copy.body = copy.body[1:] or [ast.Pass()]
    return ast.unparse(copy)


def private(name):
    return any(p.startswith("_") for p in name.split("."))


def checkable(source, defs, name):
    node = defs[name][0]
    owner = name.rpartition(".")[0]
    return (isinstance(node, ast.FunctionDef) and not private(name) and bool((ast.get_docstring(node) or "").strip())
            and not (owner and any(ast.unparse(d).endswith((".setter", "overload")) for d in node.decorator_list)))


def look(repo, commit):
    """(target or None, reason)"""
    names = git(repo, "diff", "--name-status", "--no-renames", f"{commit}^1", commit)
    if names is None:
        return None, "unreadable"
    rows = [r.split("\t") for r in names.splitlines()]
    tests = [p for s, p in rows if is_test(p) and s != "D"]
    code = [p for s, p in rows if p.endswith(".py") and not is_test(p) and check.wanted([(p, None)])
            and not re.match(r"(docs?|examples?|benchmarks?|asv_bench|tools|scripts|setup\.py|ci)\b", p)]
    if not tests or not code:
        return None, "no code and test"
    direct, private_ones, other, through = [], [], 0, []
    for path in code:
        old, new = git(repo, "show", f"{commit}^1:{path}", tries=2), git(repo, "show", f"{commit}:{path}", tries=2)
        if not old or not new:
            continue
        try:
            a, b = check.definitions(old), check.definitions(new)
        except (SyntaxError, ValueError):
            continue
        for name in a.keys() & b.keys():
            if isinstance(a[name][0], ast.ClassDef):
                continue
            if bare(a[name][0]) != bare(b[name][0]):
                if checkable(old, a, name):
                    direct.append((path, name, ast.unparse(a[name][0].args) == ast.unparse(b[name][0].args)))
                elif private(name):
                    private_ones.append(name)
                else:
                    other += 1
            elif checkable(old, a, name) and a[name][1] != b[name][1]:
                through.append((path, name, True))
    if len(direct) == 1:
        found = direct[0]
    elif not direct and private_ones and not other and len(through) == 1:
        found = through[0]
    else:
        return None, ("several functions" if len(direct) > 1 else "no single function that check would check")
    if not found[2]:
        return None, "signature changed"
    return {"path": found[0], "function": found[1], "tests": tests, "code": code,
            "direct": bool(direct)}, ""


def one(job):
    folder, name, start, end = job
    try:
        to = clone(folder, name, start)
        if not to:
            return name, None, []
        repo = to / "git"
        log = git(repo, "log", "--first-parent", f"--since={start}T00:00:00Z", f"--until={end}T23:59:59Z",
                  "--format=%H%x09%cI%x09%s") or ""
        rows = []
        for line in log.splitlines():
            commit, when, subject = line.split("\t", 2)
            target, why = look(repo, commit)
            rows.append({"repo": name, "commit": commit, "when": when, "subject": subject,
                         "says fix": bool(FIX.search(subject)), "why not": why, **(target or {})})
        print(name, len(rows), sum(not r["why not"] for r in rows), flush=True)
        return name, True, rows
    except Exception as exc:
        print(name, "FAILED", repr(exc)[:200], flush=True)
        return name, None, []


if __name__ == "__main__":
    folder, out, start, end = (sys.argv[1:] + ["2026-11-01", "2026-12-27"][len(sys.argv) - 3:])[:4]
    repos = list(dict.fromkeys((here / "repos.txt").read_text().split()))
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(one, [(folder, r, start, end) for r in repos]))
    json.dump({"start": start, "end": end, "failed": [n for n, ok, _ in got if not ok],
               "commits": [r for _, _, rows in got for r in rows]}, open(out, "w"), indent=1)

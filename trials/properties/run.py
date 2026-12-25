"""Compare two requests to the author on the same functions and the same planted mistakes.

    run.py draw  ROOT PACKAGE N OUT.txt            functions that return a number, at random
    run.py write ROOT PACKAGE NAMES.txt TESTS MODEL   tests for them (arm = the name of TESTS)
    run.py again ROOT PACKAGE NAMES.txt TESTS [TESTS ...]
    run.py plant ROOT PACKAGE NAMES.txt OUT.json TESTS [TESTS ...]

TESTS is a folder for one request; it holds FUNCTION/1.py, 2.py: two sets for each function.
"""
import ast
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "planted"))
import plant  # noqa: E402

from secondwitness import check  # noqa: E402
from secondwitness.run import run_detailed  # noqa: E402

NUMBER = re.compile(r"(Optional\[)?(float|int|(np|numpy)\.ndarray|ndarray|NDArray(\[.*\])?|FloatArray|"
                    r"npt\.NDArray(\[.*\])?)\]?( \| None)?")
SETS = (1, 2)


def split(root, name):
    """(module inside the package, function) of a full name."""
    parts = name.split(".")
    for n in range(len(parts) - 1, 0, -1):
        if pathlib.Path(root, *parts[:n]).with_suffix(".py").is_file():
            return ".".join(parts[1:n]), ".".join(parts[n:])
    raise LookupError(name)


def draw(root, package, count, out):
    top = check.repository()
    found, _ = check.changed(top, "", os.path.realpath(os.path.join(root, package)))
    names = []
    for f in found:
        path = pathlib.Path(f["package"], *f["module"].split(".")).with_suffix(".py")
        node = plant.find(ast.parse(path.read_text()), f["function"])
        if node.returns is not None and NUMBER.fullmatch(ast.unparse(node.returns).strip("'\"")):
            names.append(f["name"])
    chosen = sorted(random.Random(0).sample(sorted(names), min(int(count), len(names))))
    pathlib.Path(out).write_text("\n".join(chosen) + "\n")
    print(len(found), "documented,", len(names), "return a number,", len(chosen), "drawn")


def write(root, package, names, tests, model):
    def one(job):
        name, n = job
        folder = pathlib.Path(tests, name)
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / f"{n}.txt").exists() and re.search(r"^\d+ agree", (folder / f"{n}.txt").read_text(), re.M):
            return
        module, function = split(root, name)
        p = subprocess.run([sys.executable, "-m", "secondwitness", "witness", os.path.join(root, package),
                            module, function, "--model", model, "--gaps", "--keep", str(folder / f"{n}.py")],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL)
        (folder / f"{n}.txt").write_text(p.stdout + p.stderr)
        print(name, n, ((p.stdout + p.stderr).splitlines() or ["nothing"])[0][:60], flush=True)
    jobs = [(name, n) for name in pathlib.Path(names).read_text().split() for n in SETS]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, jobs))


def again(root, package, names, *arms):
    """Run the saved tests once more with the tool as it is now, and keep what it says."""
    def one(job):
        name, arm, n = job
        path, (module, function) = pathlib.Path(arm, name, f"{n}.py"), split(root, name)
        if path.exists():
            p = subprocess.run([sys.executable, "-m", "secondwitness", "witness", os.path.join(root, package),
                                module, function, "--tests", str(path)],
                               capture_output=True, text=True, stdin=subprocess.DEVNULL)
            path.with_suffix(".txt").write_text(p.stdout + p.stderr)
    jobs = [(name, a, n) for name in pathlib.Path(names).read_text().split() for a in arms for n in SETS]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, jobs))


def outcome(test, root, package):
    try:
        data, err = run_detailed(str(test), str(root), package, sys.executable, 120, True)
    except RuntimeError as exc:
        return {}, str(exc)
    return (data["tests"], "") if data else ({}, err[-300:])


def plant_all(root, package, names, out, *arms):
    root = os.path.abspath(root)

    def one(name):
        files = {f"{pathlib.Path(a).name}/{n}": pathlib.Path(a, name, f"{n}.py").resolve()
                 for a in arms for n in SETS}
        good, row = {}, {"function": name, "sets": {}, "mistakes": []}
        for key, path in files.items():
            real, err = outcome(path, root, package) if path.exists() else ({}, "no tests")
            good[key] = {t for t, ok in real.items() if ok}
            row["sets"][key] = {"pass": len(good[key]), "of": len(real), "error": err}
        row["pass"] = max(len(g) for g in good.values())
        file, made = plant.mistakes(root, name)
        if file and row["pass"]:                # an unchanged copy must give the same result
            with tempfile.TemporaryDirectory() as tmp:
                shutil.copytree(pathlib.Path(root, package), pathlib.Path(tmp, package),
                                ignore=shutil.ignore_patterns("__pycache__"))
                for key, path in files.items():
                    if good[key]:
                        now, _ = outcome(path, tmp, package)
                        good[key] = {t for t in good[key] if now.get(t)}
                        row["sets"][key]["pass"] = len(good[key])
        for kind, line, before, after, text in made:
            caught = {}
            with tempfile.TemporaryDirectory() as tmp:
                shutil.copytree(pathlib.Path(root, package), pathlib.Path(tmp, package),
                                ignore=shutil.ignore_patterns("__pycache__"))
                pathlib.Path(tmp, file).write_text(text)
                for key, path in files.items():
                    if good[key]:
                        now, _ = outcome(path, tmp, package)
                        caught[key] = sorted(t.split("::")[-1] for t in good[key] if not now.get(t))[:5]
                    else:
                        caught[key] = []
            row["mistakes"].append({"kind": kind, "line": line, "before": before, "after": after,
                                    "caught": caught})
        print(name, {k: f"{v['pass']}/{v['of']} " + "".join(
            "x" if m["caught"][k] else "." for m in row["mistakes"]) for k, v in row["sets"].items()}, flush=True)
        return row
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(one, pathlib.Path(names).read_text().split()))
    json.dump(rows, open(out, "w"), indent=1)
    for key in rows[0]["sets"]:
        caught = [bool(m["caught"][key]) for r in rows for m in r["mistakes"]]
        print(f"{key}: {sum(caught)} of {len(caught)} caught, "
              f"{sum(r['sets'][key]['pass'] > 0 for r in rows)} functions with a passing test, "
              f"{sum(r['sets'][key]['pass'] < r['sets'][key]['of'] for r in rows)} with a failing one")


if __name__ == "__main__":
    {"draw": draw, "write": write, "again": again, "plant": plant_all}[sys.argv[1]](*sys.argv[2:])

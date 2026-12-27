"""Compare the present request with one that also asks for extreme numbers and second calls.

    run.py draw   ROOT PACKAGE N OUT.txt
    run.py write  ROOT PACKAGE NAMES.txt TESTS MODEL       TESTS ends in old or new: that is the request
    run.py plant  ROOT PACKAGE NAMES.txt OUT.json TESTS TESTS     ordinary mistakes
    run.py hidden ROOT PACKAGE NAMES.txt OUT.json TESTS TESTS     hidden mistakes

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

here = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent / "planted"), str(here.parent / "properties")]
import plant  # noqa: E402
import run as before  # noqa: E402

from secondwitness import check  # noqa: E402

SETS = (1, 2)

WRAP = '''
def _sw_hidden(real, kind, method):
    import functools
    import numpy as np
    first = []

    def change(x):
        if isinstance(x, (tuple, list)) and type(x) in (tuple, list):
            return type(x)(change(y) for y in x)
        if isinstance(x, (float, np.floating)) or isinstance(x, np.ndarray) and x.dtype.kind == "f":
            if kind == "decimal":               # to see whether any test gets a decimal number at all
                raise RuntimeError("a decimal number")
            a = np.asarray(x)
            if kind == "small":
                a = np.where(np.abs(a) < 1e-8, 0.0, a)
            elif kind == "large":
                a = np.where(np.abs(a) > 1e6, np.sign(a) * 1e6, a)
            if isinstance(x, np.ndarray):
                return a.astype(x.dtype).view(type(x)) if (a != x).any() else x
            return type(x)(a) if a != x else x
        return x

    def same(a, b):
        if a is b:
            return True
        if method:
            return False
        try:
            return bool(np.array_equal(a, b))
        except Exception:
            return False

    @functools.wraps(real)
    def hidden(*args, **more):
        if kind != "remembered":
            return change(real(*args, **more))
        key = args[0] if args else next(iter(more.values()), None)
        for seen, result in first:
            if same(seen, key):
                return result
        result = real(*args, **more)
        first.append((key, result))
        return result
    return hidden
'''


def draw(root, package, count, out):
    os.chdir(root)
    found, _ = check.changed(check.repository(), "", os.path.realpath(package))
    names = []
    for f in found:
        node = plant.find(ast.parse(pathlib.Path(f["package"], *f["module"].split(".")).with_suffix(".py").read_text()),
                          f["function"])
        inside = list(ast.walk(node))
        if any(isinstance(n, ast.BinOp) for n in inside) and any(
                isinstance(n, ast.Return) and n.value is not None and not isinstance(n.value, ast.Constant)
                for n in inside):
            names.append(f["name"])
    chosen = sorted(random.Random(0).sample(sorted(names), min(int(count), len(names))))
    pathlib.Path(out).write_text("\n".join(chosen) + "\n")
    print(len(found), "documented,", len(names), "calculate,", len(chosen), "drawn")


def write(root, package, names, tests, model):
    new = pathlib.Path(tests).name == "new"

    def one(job):
        name, n = job
        folder = pathlib.Path(tests, name)
        folder.mkdir(parents=True, exist_ok=True)
        said = folder / f"{n}.txt"
        if said.exists() and re.search(r"^\d+ agree", said.read_text(), re.M):
            return
        module, function = before.split(root, name)
        p = subprocess.run([sys.executable, str(here / "ask.py"), "new" if new else "old", os.path.join(root, package),
                            module, function, "--model", model, "--gaps", "--keep", str(folder / f"{n}.py")],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL)
        said.write_text(p.stdout + p.stderr)
        print(name, n, ((p.stdout + p.stderr).splitlines() or ["nothing"])[0][:70], flush=True)
    jobs = [(name, n) for name in pathlib.Path(names).read_text().split() for n in SETS]
    with ThreadPoolExecutor(9) as pool:
        list(pool.map(one, jobs))


def wrapped(root, name, kind):
    """(file, new source, is it a method, number of inputs), with the function inside another one, below its other decorators."""
    parts = name.split(".")
    n = next(n for n in range(len(parts) - 1, 0, -1) if pathlib.Path(root, *parts[:n]).with_suffix(".py").is_file())
    path = pathlib.Path(root, *parts[:n]).with_suffix(".py")
    source = path.read_text()
    fn = plant.find(ast.parse(source), ".".join(parts[n:]))
    static = any(ast.unparse(d) == "staticmethod" for d in fn.decorator_list)
    method = len(parts) - n > 1 and not static
    lines = source.splitlines()
    lines.insert(fn.lineno - 1, " " * fn.col_offset + f"@_sw_hidden_{kind}")
    tree = ast.parse(source)
    at = 0                                      # after the documentation and the __future__ imports
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) or \
                isinstance(node, ast.ImportFrom) and node.module == "__future__":
            at = node.end_lineno
        else:
            break
    head = WRAP + \
        f"\n\ndef _sw_hidden_{kind}(real):\n    return _sw_hidden(real, {kind!r}, {method})\n"
    lines[at:at] = head.splitlines()
    a = fn.args
    return path.relative_to(root), "\n".join(lines) + "\n", method, len(a.posonlyargs + a.args + a.kwonlyargs) + bool(
        a.vararg) + bool(a.kwarg)


def hidden(root, package, names, out, *arms):
    root = os.path.abspath(root)

    def one(name):
        files = {f"{pathlib.Path(a).name}/{n}": pathlib.Path(a, name, f"{n}.py").resolve() for a in arms for n in SETS}
        good, row = {}, {"function": name, "sets": {}, "mistakes": [], "decimal": False}
        for kind in ("same", "decimal", "small", "large", "remembered"):
            with tempfile.TemporaryDirectory() as tmp:
                shutil.copytree(pathlib.Path(root, package), pathlib.Path(tmp, package),
                                ignore=shutil.ignore_patterns("__pycache__", "tests"))
                file, text, method, inputs = wrapped(root, name, kind)
                pathlib.Path(tmp, file).write_text(text)
                if kind == "same":
                    # an unchanged function inside another one must give what the real one gives
                    for key, path in files.items():
                        real, err = before.outcome(path, root, package) if path.exists() else ({}, "no tests")
                        now, _ = before.outcome(path, tmp, package) if real else ({}, "")
                        good[key] = {t for t, ok in real.items() if ok and now.get(t)}
                        row["sets"][key] = {"pass": len(good[key]), "of": len(real), "error": err,
                                            "real": sum(real.values())}
                    continue
                if kind == "remembered" and not method and inputs < 2:
                    continue
                caught = {}
                for key, path in files.items():
                    now = before.outcome(path, tmp, package)[0] if good[key] else {}
                    caught[key] = sorted(t.split("::")[-1] for t in good[key] if not now.get(t))[:5]
                if kind == "decimal":
                    row["decimal"] = any(caught.values())
                elif kind == "remembered" or row["decimal"]:
                    row["mistakes"].append({"kind": kind, "caught": caught})
        print(name, {k: f"{v['pass']}/{v['real']}/{v['of']} " + "".join(
            "x" if m["caught"][k] else "." for m in row["mistakes"]) for k, v in row["sets"].items()}, flush=True)
        return row
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(one, pathlib.Path(names).read_text().split()))
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    {"draw": draw, "write": write, "plant": before.plant_all, "hidden": hidden}[sys.argv[1]](*sys.argv[2:])

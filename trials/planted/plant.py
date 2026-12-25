"""Plant mistakes and see which the saved tests catch.

    python trials/planted/plant.py ROOT TESTS OUT.json

ROOT holds the package folder `freqtrade`, TESTS one folder per function as check saves them.
"""
import ast
import json
import os
import pathlib
import random
import shutil
import sys
import tempfile
import textwrap
from concurrent.futures import ThreadPoolExecutor

from secondwitness.extract import members
from secondwitness.run import run_detailed

PACKAGE, MOST = "freqtrade", 4
SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq, ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div,
        ast.Div: ast.Mult, ast.And: ast.Or, ast.Or: ast.And}


def quiet(node):
    """Error messages, log lines, text and type notes."""
    return (isinstance(node, (ast.Raise, ast.JoinedStr))
            or isinstance(node, ast.Call) and ast.unparse(node.func).startswith(("logger.", "logging.")))


def places(fn):
    """Every place a mistake can go: (node, kind), in a fixed order."""
    found, left = [], list(reversed(fn.body[1:] if ast.get_docstring(fn) else fn.body))
    while left:
        node = left.pop()
        if quiet(node):
            continue
        if isinstance(node, ast.Compare) and type(node.ops[0]) in SWAP:
            found.append((node, "compare"))
        elif isinstance(node, (ast.BinOp, ast.BoolOp, ast.AugAssign)) and type(node.op) in SWAP:
            found.append((node, "operator"))
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
            found.append((node, "constant"))
        elif isinstance(node, ast.Name) and node.id in ("min", "max"):
            found.append((node, "min and max"))
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            found.append((node, "condition"))
        skip = getattr(node, "annotation", None)
        left += [n for n in reversed(list(ast.iter_child_nodes(node))) if n is not skip]
    return found


def spoil(node, kind):
    if kind == "compare":
        node.ops[0] = SWAP[type(node.ops[0])]()
    elif kind == "operator":
        node.op = SWAP[type(node.op)]()
    elif kind == "constant":
        node.value = not node.value if isinstance(node.value, bool) else node.value + 1
    elif kind == "min and max":
        node.id = "max" if node.id == "min" else "min"
    else:
        node.test = ast.UnaryOp(ast.Not(), node.test)


def find(tree, name):
    owner, _, method = name.rpartition(".")
    if owner:
        return members([n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner][-1])[method]
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name][-1]


def mistakes(root, name):
    """(file, [(kind, line, before, after, new source)]) for a function named as check names it."""
    parts = name.split(".")
    for n in range(len(parts) - 1, 0, -1):
        path = pathlib.Path(root, *parts[:n]).with_suffix(".py")
        if path.is_file():
            break
    else:
        return None, []                        # a file in a folder that is not a package
    source, inner = path.read_text(), ".".join(parts[n:])
    count = len(places(find(ast.parse(source), inner)))
    chosen = sorted(random.Random(f"0 {name}").sample(range(count), min(MOST, count)))
    made = []
    for i in chosen:
        fn = find(ast.parse(source), inner)
        lines = source.splitlines()
        first = min([fn.lineno, *(d.lineno for d in fn.decorator_list)]) - 1
        old = ast.unparse(fn).splitlines()
        node, kind = places(fn)[i]
        line = node.lineno
        spoil(node, kind)
        new = ast.unparse(fn).splitlines()
        text = textwrap.indent("\n".join(new), " " * fn.col_offset)
        before = [a.strip() for a, b in zip(old, new) if a != b]
        after = [b.strip() for a, b in zip(old, new) if a != b]
        made.append((kind, line, before[:1], after[:1],
                     "\n".join([*lines[:first], text, *lines[fn.end_lineno:]]) + "\n"))
    return path.relative_to(root), made


def outcome(test, root):
    try:
        data, err = run_detailed(str(test), str(root), PACKAGE, sys.executable, 120, True)
    except RuntimeError as exc:
        return None, str(exc)
    return (data["tests"], "") if data else (None, err[-300:])


def one(job):
    root, name, test = job
    real, err = outcome(test, root)
    good = {t for t, ok in (real or {}).items() if ok}
    row = {"function": name, "pass": len(good), "of": len(real or {}), "error": err, "mistakes": []}
    file, made = mistakes(root, name)
    for kind, line, before, after, text in made:
        said = None
        if good:
            with tempfile.TemporaryDirectory() as tmp:
                shutil.copytree(pathlib.Path(root, PACKAGE), pathlib.Path(tmp, PACKAGE),
                                ignore=shutil.ignore_patterns("__pycache__", "node_modules", "ui"))
                pathlib.Path(tmp, file).write_text(text)
                now, _ = outcome(test, tmp)
            said = sorted(t.split("::")[-1] for t in good if not (now or {}).get(t))
        row["mistakes"].append({"kind": kind, "line": line, "before": before, "after": after,
                                "caught": bool(said), "by": (said or [])[:5]})
    return row


if __name__ == "__main__":
    root, tests, out = os.path.abspath(sys.argv[1]), pathlib.Path(sys.argv[2]).resolve(), sys.argv[3]
    jobs = [(root, d.name, max(d.glob("*.py"))) for d in sorted(tests.iterdir()) if list(d.glob("*.py"))]
    rows = []
    with ThreadPoolExecutor(6) as pool:
        for row in pool.map(one, jobs):
            rows.append(row)
            print(row["function"], f"{row['pass']}/{row['of']}",
                  "".join("x" if m["caught"] else "." for m in row["mistakes"]), row["error"][-80:].replace("\n", " "), flush=True)
    json.dump(rows, open(out, "w"), indent=1)
    can = [r for r in rows if r["pass"]]
    all_ = [m for r in can for m in r["mistakes"]]
    print(f"{len(can)} of {len(rows)} functions can be checked; "
          f"{sum(m['caught'] for m in all_)} of {len(all_)} mistakes caught in them")

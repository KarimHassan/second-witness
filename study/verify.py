"""Run each candidate bug before and after its fix.

    python study/verify.py CLONES

CLONES holds a git clone of each repository, by name. Needs numpy, scipy, pandas
and pint. It runs old code from those repositories on this machine.
"""

import ast
import math
import os
import subprocess
import sys
import types
import warnings

from bugs import BUGS


def source(clones, bug, before):
    rev = bug.fix + ("^" if before else "")
    return subprocess.run(
        ["git", "-C", os.path.join(clones, bug.repo.split("/")[1]), "show", f"{rev}:{bug.path}"],
        capture_output=True, text=True, check=True).stdout


def load(text, bug):
    """The function and its helpers, or the whole file when it stands alone."""
    if bug.prelude == "module":
        mod = types.ModuleType(bug.bid.replace("-", "_"))
        sys.modules[mod.__name__] = mod
        exec(compile(text, bug.path, "exec"), mod.__dict__)
        return mod.__dict__
    space = {}
    exec(bug.prelude, space)
    for node in ast.parse(text).body:
        if getattr(node, "name", None) in (bug.function, *bug.helpers):
            node.decorator_list = []
            exec(compile(ast.Module([node], []), bug.path, "exec"), space)
    return space


def value(text, bug):
    try:
        return eval(bug.call, load(text, bug))
    except Exception as exc:                       # an exception is an outcome too
        return f"{type(exc).__name__}: {exc}"


def close(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    a, b = (x if isinstance(x, list) else [x] for x in (a, b))
    return len(a) == len(b) and all(
        math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-12) or (x != x and y != y)
        for x, y in zip(a, b))


def main(clones):
    warnings.simplefilter("ignore")
    bad = 0
    for bug in BUGS:
        texts = [source(clones, bug, before) for before in (True, False)]
        old, new = (value(t, bug) for t in texts)
        ok = not close(old, new) and not isinstance(new, str)
        note = ""
        if bug.independent:
            own = eval(bug.independent, load(texts[1], bug))
            agrees = close(new, own)
            ok, note = ok and agrees, f"  independent {own}"
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {bug.bid:17s} {bug.documentation:8s} "
              f"before {old}  after {new}{note}")
    print(f"{len(BUGS) - bad} of {len(BUGS)} verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

"""Witness mode: check one function against tests written without seeing it.

    secondwitness witness PACKAGE_DIR module function --model NAME
    secondwitness witness PACKAGE_DIR module function --tests SAVED.py

An assistant gets the signature and docstring only. Its tests run against the
code, and each disagreement is printed with the values and the line it came
from. A disagreement is a question for a person, not a verdict: the code, the
test or the documentation may be the one that is wrong.

The tests are code written by a model, and they run on this machine.
"""

import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile

from .extract import pieces
from .gen import BACKENDS, strip_fence
from .prompts import PROMPTS
from .run import run_detailed
from .shadow import build


def bare_signature(source):
    """The def line without comments or decorators, which can describe the code."""
    fn = ast.parse(source).body[0]
    fn.body, fn.decorator_list = [], []
    return ast.unparse(fn)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="secondwitness witness", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", help="path to the package directory or file")
    ap.add_argument("module", help='module inside it, "" for a one-file package')
    ap.add_argument("function")
    ap.add_argument("--backend", choices=BACKENDS, default="claude")
    ap.add_argument("--model", help="the model that writes the tests")
    ap.add_argument("--tests", help="run this saved file again; no model is called")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--usage", default="", help="one line the author must know")
    ap.add_argument("--keep", default="witness_tests.py", help="where to save the tests")
    a = ap.parse_args(argv)
    if bool(a.model) == bool(a.tests):
        ap.error("give either --model or --tests")

    root, base = os.path.split(os.path.abspath(a.package))
    package = base.removesuffix(".py")
    module = f"{package}.{a.module}" if a.module else package
    source = os.path.join(root, module.replace(".", "/") + ".py")
    if not os.path.isfile(source) or not (os.path.isdir(a.package) or base.endswith(".py")):
        sys.exit("PACKAGE must be a package directory or a .py file, and MODULE a "
                 f"module inside it: no {source}")
    with open(source) as fh:
        _, doc, _, whole = pieces(module, a.function, fh.read())
    signature = bare_signature(whole)
    if not doc.strip():
        sys.exit(f"{a.function} has no documentation, so there is nothing "
                 "independent to test it against.")
    path = a.tests or a.keep
    if a.model:
        inside = os.path.realpath(a.package)
        if os.path.realpath(path) == inside or os.path.realpath(path).startswith(inside + os.sep):
            sys.exit("--keep would write inside the package being checked")
        if a.backend != "claude":
            print(f"note: {a.backend} keeps its own tools, so it could look the "
                  "code up. Only the claude backend turns them off.", file=sys.stderr)
        prompt = PROMPTS["doc-only"].format(
            package=package, module=module, signature=signature, doc=doc,
            usage=a.usage and a.usage + "\n")
        with tempfile.TemporaryDirectory(prefix="sw-empty-") as empty:
            try:
                out, err = BACKENDS[a.backend](prompt, a.model, a.effort, empty, 600)
            except FileNotFoundError:
                sys.exit(f"the {a.backend} command is not installed")
            except subprocess.TimeoutExpired:
                sys.exit(f"{a.backend} did not answer within 10 minutes")
        code = strip_fence(out)
        if "def test" not in code:
            sys.exit("no tests came back: " + (err or out)[-300:])
        with open(path, "w") as fh:
            fh.write(code)

    with open(path) as fh:
        if not re.search(rf"\b{re.escape(a.function)}\b", fh.read()):
            sys.exit(f"{path} never mentions {a.function}, so it cannot check it")
    # Run a fresh copy, without __pycache__: Python can load stale bytecode for a
    # file edited within the second it was compiled, and would test the old code.
    with tempfile.TemporaryDirectory(prefix="sw-copy-") as copy:
        build(os.path.abspath(a.package), copy)
        try:
            data, err = run_detailed(path, copy, package, sys.executable, 600, beside=root)
        except RuntimeError as exc:
            sys.exit(str(exc))
    if data is None:
        sys.exit("the tests did not run: " + err)
    errors = data["errors"]
    bad = [t for t, ok in data["tests"].items() if not ok and t not in errors]
    print(f"{len(data['tests']) - len(bad) - len(errors)} agree, {len(bad)} disagree "
          f"(tests saved in {path})")
    for t in bad:
        said = [x[1:].strip() for x in data["detail"][t].splitlines()
                if x.startswith("E ") and re.search(r"\d", x)]
        print(f"\n  {t.split('::', 1)[-1]}\n    " + "\n    ".join(said[:3]))
    for what, tests in (("could not run", errors), ("were skipped", data["skipped"])):
        if tests:
            print(f"\n{len(tests)} {what}, so they say nothing: "
                  + ", ".join(t.split("::", 1)[-1] for t in tests[:5]))
    return 1 if bad or errors else 0


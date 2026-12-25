"""Witness mode: check one function against tests written without seeing it.

    secondwitness witness PACKAGE_DIR module function --model NAME
    secondwitness witness PACKAGE_DIR module function --tests SAVED.py

An assistant gets the signature and docstring only, and the text of a paper or
standard if you give it one. Its tests run against the
code, and each disagreement is printed with the values and the line it came
from. A disagreement is a question for a person, not a verdict: the code, the
test or the documentation may be the one that is wrong.

The tests are code written by a model, and they run on this machine: without a network
or other programs, and writing only to a temporary folder, unless --unprotected is given.
"""

import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile

from . import unmade
from .extract import outline, types
from .gen import BACKENDS, strip_fence
from .prompts import witness_prompt
from .run import run_detailed


def within(path, package):
    path, package = os.path.realpath(path), os.path.realpath(package)
    return path == package or path.startswith(package + os.sep)


def miswritten(detail, files, package):
    """True when the test itself is wrong Python: a helper called with arguments it
    does not take, or a name that was never defined, and the package not involved.
    Any doubt counts as a disagreement."""
    if any(within(f, package) for f, _ in files):
        return False
    said = re.search(r"^E +(?:NameError: name '\w+' is not defined"
                     r"|TypeError: ([\w.<>]+)\(\) (?:got |missing |takes ))", detail, re.M)
    if not said:
        return False
    names = {n for n in (said[1] or "").split(".") if n.isidentifier()}
    return not names & defined(package)


def sources(package):
    return [package] if os.path.isfile(package) else [
        os.path.join(folder, f) for folder, _, names in os.walk(package)
        for f in names if f.endswith(".py") and os.path.isfile(os.path.join(folder, f))]


def defined(package):
    """Every function and class name in the package."""
    found = set()
    for path in sources(package):
        with open(path, encoding="utf-8", errors="replace") as fh:
            found |= set(re.findall(r"^\s*(?:async\s+)?(?:def|class)\s+(\w+)", fh.read(), re.M))
    return found


def why(text):
    """The line that says what went wrong, out of all that was printed."""
    lines = [x.strip() for x in text.splitlines() if x.strip()] or ["nothing was printed"]
    told = [x for x in lines if re.match(r"E +[\w.]+(Error|Exception|Exit)\b", x)] \
        or [x for x in lines if re.search(r"\berror: ", x)]
    return re.sub(r"^E +", "", (told or lines)[-1])


def loads(root, package, module, protect=True):
    """What stops the module from being imported where its tests will run, or ""."""
    with tempfile.TemporaryDirectory(prefix="sw-load-") as folder:
        path = os.path.join(folder, "loads.py")
        with open(path, "w") as fh:
            fh.write(f"import {module}\n\n\ndef test_loads():\n    pass\n")
        try:
            data, err = run_detailed(path, root, package, sys.executable, 600, True, protect)
        except RuntimeError as exc:
            return str(exc)
    return "" if data else why(err)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="secondwitness witness", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", help="path to the package directory or file")
    ap.add_argument("module", help='module inside it, "" for a one-file package')
    ap.add_argument("function", help="its name, or Class.method")
    ap.add_argument("--backend", choices=BACKENDS, default="claude")
    ap.add_argument("--model", help="the model that writes the tests")
    ap.add_argument("--tests", help="run this saved file again; no model is called")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--usage", default="", help="one line the author must know")
    ap.add_argument("--source", metavar="FILE",
                    help="a text file with the equation or rule from the paper or "
                         "standard, for the author to follow as well")
    ap.add_argument("--gaps", action="store_true",
                    help="also list what the documentation seems to state wrongly or "
                         "leaves open")
    ap.add_argument("--keep", default="witness_tests.py", help="where to save the tests")
    ap.add_argument("--unprotected", action="store_true",
                    help="let the tests use the network, start programs and write anywhere")
    a = ap.parse_args(argv)
    if bool(a.model) == bool(a.tests):
        ap.error("give either --model or --tests")
    if a.tests and (a.source or a.gaps):
        ap.error("--source and --gaps change what the model is asked, so they need --model")

    root, base = os.path.split(os.path.abspath(a.package))
    package = base.removesuffix(".py")
    module = f"{package}.{a.module}" if a.module else package
    source = os.path.join(root, module.replace(".", "/") + ".py")
    if not os.path.isfile(source) or not (os.path.isdir(a.package) or base.endswith(".py")):
        sys.exit("PACKAGE must be a package directory or a .py file, and MODULE a "
                 f"module inside it: no {source}")
    with open(source) as fh:
        try:
            signature, doc, _ = outline(fh.read(), a.function)
        except LookupError:
            sys.exit(f"there is no function {a.function} at the top of {source}")
    given = ""
    if a.source:
        if within(a.source, a.package):
            sys.exit("--source is inside the package being checked, so it is not independent")
        try:
            with open(a.source, encoding="utf-8") as fh:
                given = fh.read()
        except (OSError, UnicodeDecodeError) as exc:
            sys.exit(f"--source must be a text file: {exc}")
        if not given.strip():
            sys.exit(f"{a.source} is empty")
    if a.model and not doc.strip() and not given:
        sys.exit(f"{a.function} has no documentation, so there is nothing "
                 "independent to test it against. Give the equation with --source.")
    path = a.tests or a.keep
    if a.model:
        if within(path, a.package):
            sys.exit("--keep would write inside the package being checked")
        if a.source and os.path.realpath(path) == os.path.realpath(a.source):
            sys.exit("--keep would overwrite the source")
        if a.backend != "claude":
            print(f"note: {a.backend} keeps its own tools, so it could look the "
                  "code up. Only the claude backend turns them off.", file=sys.stderr)
        stopped = loads(root, package, module, not a.unprotected)
        if stopped:
            sys.exit(f"{module} cannot be imported, so no model was called: {stopped}")
        prompt = witness_prompt(
            doc, given, a.gaps, types(root, module, a.function), package=package, module=module, signature=signature,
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
            sys.exit("no tests came back: " + (out.strip() or err)[-300:])
        with open(path, "w") as fh:
            fh.write(code)

    with open(path) as fh:
        text = fh.read()
        if not re.search(rf"\b{re.escape(a.function.split('.')[-1])}\b", text):
            sys.exit(f"{path} never mentions {a.function}, so it cannot check it")
    try:
        data, err = run_detailed(path, root, package, sys.executable, 600, True, not a.unprotected,
                                 f"{module}:{a.function}")
    except RuntimeError as exc:
        sys.exit(str(exc))
    if data is None:
        sys.exit("the tests did not run: " + why(err))
    asked = os.path.abspath(a.package)
    if os.path.isdir(asked):
        asked = os.path.join(asked, "__init__.py")
    if os.path.realpath(data["loaded"]) != os.path.realpath(asked):
        sys.exit(f"the tests loaded {data['loaded']}, not {asked}")
    errors = data["errors"]
    failed = [t for t, ok in data["tests"].items() if not ok and t not in errors]
    kept = [t for t in [*failed, *errors] if t in data["blocked"]]
    wrong = [t for t in failed if t not in kept and miswritten(
        data["detail"][t], data["files"].get(t, []), os.path.abspath(a.package))]
    # a fixture can call the function too: an error that passed through it is about it
    last, inside = a.function.split(".")[-1], os.path.abspath(a.package)
    through = [t for t in errors if t not in kept and (t in data["called"] or any(
        name == last and within(f, inside) for f, name in data["files"].get(t, [])))]
    errors = [t for t in errors if t not in through]
    short = {t: x for t, x in unmade.candidates(data, text, a.function, doc + given, sources(inside)).items()
             if t not in kept and t not in wrong} if data["unmade"] else {}
    if short:
        # once more without the others, which may have left something behind
        try:
            again, _ = run_detailed(path, root, package, sys.executable, 600, True, not a.unprotected,
                                    f"{module}:{a.function}", list(short))
        except RuntimeError:
            again = None
        same = unmade.candidates(again, text, a.function, doc + given, sources(inside)) if again else {}
        short = {t: x for t, x in short.items() if same.get(t) == x}
    bad = [t for t in failed if t not in wrong and t not in kept and t not in short] + through
    print(f"{len(data['tests']) - len(failed) - len(errors) - len(through)} agree, {len(bad)} disagree "
          f"(tests saved in {path})")
    print(f"checked: {source}")
    reasons = {re.sub(r"0x[0-9a-fA-F]+", "0x", why(data["detail"][t])) for t in bad}
    if len(bad) == len(data["tests"]) and len(reasons) == 1 and all(data["raised"].get(t) for t in bad):
        # anything wider would take in real mistakes, such as a documented input that never works
        print(f"\nall of them stopped at a database or connection that is not there: {reasons.pop()}")
    for t in bad:
        detail = data["detail"][t].splitlines()
        said = [x[1:].strip() for x in detail if x.startswith("E ")]
        # the lines with values; numpy puts them further down, and when the code
        # raised an error there may be none
        said = ([x for x in said if re.search(r"\d", x)]
                or [x.strip() for x in detail if re.search(r"\b(ACTUAL|DESIRED)\b", x)]
                or [x for x in said if x])
        said = list(dict.fromkeys(said))[:3]
        if not re.search(r"==|~=|[<>]|ACTUAL", "\n".join(said)):
            # "assert False" alone says nothing: show what was false, without its middle
            where = " ".join("".join(re.findall(r"\+ +where (.+)", data["detail"][t], re.S)[:1]).split())
            said += [where if len(where) < 120 else f"{where[:60]} ... {where[-50:]}"] if where else []
        print(f"\n  {t.split('::', 1)[-1]}\n    " + "\n    ".join(said))
    for what, tests in (("could not run", [t for t in errors if t not in kept]), ("were skipped", data["skipped"])):
        if tests:
            print(f"\n{len(tests)} {what}, so they say nothing: "
                  + ", ".join(t.split("::", 1)[-1] for t in tests[:5]))
    if wrong:
        reason = data["detail"][wrong[0]].split("E ", 1)[1].splitlines()[0].strip()
        print(f"\n{len(wrong)} are written wrongly, so they say nothing: {reason}")
    for x in dict.fromkeys(short.values()):
        those = [t.split("::", 1)[-1] for t, y in short.items() if y == x]
        print(f"\n{len(those)} could not make the {x[0]} to call the function with, so they most "
              f"likely say nothing: {x[1].splitlines()[0]} ({', '.join(those[:3])})")
    if kept:
        print(f"\n{len(kept)} were stopped by the protection, so they say nothing: "
              f"{data['blocked'][kept[0]][0]}")
    if any(re.search(r"/tmp\w{8}/home/", data["detail"][t]) for t in bad):
        print("\nnote: the tests run with an empty home folder. If the function needs a file from "
              "yours, --unprotected lifts this.")
    named = False
    for mark, title in (("LOOKS WRONG", "The author thinks this is stated wrongly. Check it first:"),
                        ("NOT SETTLED", "The author said this is not settled by what it was given:")):
        points = re.findall(rf"^# {mark}: *(.+)", text, re.M)
        if points:
            named = True
            print("\n" + title)
            for point in points:
                print("  - " + point.strip())
    if a.gaps and not named:
        print("\nThe author named nothing that looks wrong or is left open.")
    return 1 if failed or errors else 0


"""Scan mode: run witness mode over many functions of a package.

    secondwitness scan PACKAGE_DIR --list
    secondwitness scan PACKAGE_DIR --draw 20 --model NAME
    secondwitness scan PACKAGE_DIR --all --model NAME

Only public functions with documentation are used. Each one is checked several
times, because one set of tests misses things that another names. Everything is
saved under --out, with report.md on top. A scan that was stopped goes on where
it was when the same command is given again.

Each run is one call to the model, and its tests run on this machine: without a network
or other programs, and writing only to a temporary folder, unless --unprotected is given.
"""

import argparse
import ast
import json
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from .gen import BACKENDS
from .merge import ALIKE_ACROSS, points
from .witness import within

WRONG = re.compile(r"^(\d+) (?:are written wrongly|were stopped by the protection|could not make the \w+ to call the function with), so they (?:most likely )?say nothing: (.+)", re.M)
COUNT = re.compile(r"^(\d+) agree, (\d+) disagree", re.M)
STOPPED = re.compile(r"^all of them stopped at a database or connection that is not there: (.+)", re.M)
LISTS = (("LOOKS WRONG", "Stated wrongly, the author thinks"),
         ("NOT SETTLED", "Not settled"))


def functions(package, match=""):
    """(module, function) for every public function with documentation."""
    if os.path.isfile(package):
        files = [("", package)]
    else:
        files = []
        for folder, inside, names in os.walk(package):
            inside[:] = sorted(d for d in inside if not d.startswith(("_", "."))
                               and d not in ("test", "tests"))
            for name in sorted(names):
                if name.endswith(".py") and not name.startswith(("_", "test_")):
                    path = os.path.join(folder, name)
                    files.append((os.path.relpath(path, package)[:-3].replace(os.sep, "."), path))
    found = []
    for module, path in files:
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        # the last definition of a name is the one Python keeps
        last = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        found += [(module, node.name) for node in last.values()
                  if not node.name.startswith("_")
                  and (ast.get_docstring(node) or "").strip()
                  and match in ast.get_docstring(node)]
    return found


def label(module, function):
    return f"{module}.{function}" if module else function


def read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except FileNotFoundError:
        return ""


def one(job):
    package, module, function, stem, a = job
    if not COUNT.search(read(stem + ".txt")):
        p = subprocess.run(
            [sys.executable, "-m", "secondwitness", "witness", package, module, function,
             "--model", a.model, "--backend", a.backend, "--effort", a.effort,
             "--usage", a.usage, "--gaps", "--keep", stem + ".py",
             *(["--unprotected"] if a.unprotected else [])],
            capture_output=True, text=True, stdin=subprocess.DEVNULL)
        with open(stem + ".txt", "w", encoding="utf-8") as fh:
            fh.write(p.stdout + p.stderr)
    said = COUNT.search(read(stem + ".txt"))
    return f"{label(module, function)}: {said[0] if said else 'no result'}"


def failures(text):
    """{what went wrong: [tests]} from what witness mode printed."""
    block = STOPPED.sub("", text)
    block = block.split("\n\n", 1)[1] if "\n\n" in block else ""
    block = re.split(r"\n\n(?=The author |\d+ (?:could not run|could not make|were skipped|were stopped|are written))", "\n\n" + block)[0]
    found = {}
    for part in re.split(r"\n\n(?=  \S)", block):
        if part.strip():
            test, _, what = part.strip("\n").partition("\n")
            found.setdefault(what.rstrip(), []).append(test.strip())
    return found


def across(rows, mark):
    """Remarks made of three or more functions: [[(function, remark)]]."""
    said = [(name, p[0][1]) for *_, name, _, _, merged in rows for p in merged[mark]]
    return [g for g in points(said, ALIKE_ACROSS) if len(g) > 2]


def report(package, chosen, runs, out, model):
    """Write report.md: the functions to look at first on top."""
    rows, failed, spoilt, stopped = [], [], [], []
    for module, function in chosen:
        name, results, wrong = label(module, function), [], {}
        remarks = {mark: [] for mark, _ in LISTS}
        for n in range(1, runs + 1):
            stem = os.path.join(out, name, f"run_{n}")
            text = read(stem + ".txt")
            said = COUNT.search(text)
            if not said:
                failed.append((name, n, (text.strip().splitlines() or ["nothing"])[-1]))
                continue
            halt = STOPPED.search(text)
            if halt:
                stopped.append((name, n, f"{said[2]} tests, {halt[1]}"))
            results.append((n, 0 if halt else int(said[2])))
            spoilt += [(name, n, f"{x[1]} tests, {x[2]}") for x in WRONG.finditer(text)]
            if int(said[2]) and not halt:
                for what, tests in failures(text).items():
                    wrong.setdefault(what, []).append((n, tests))
            for mark in remarks:
                remarks[mark] += [(n, x.strip()) for x in
                                  re.findall(rf"^# {mark}: *(.+)", read(stem + ".py"), re.M)]
        if results:
            merged = {mark: points(r) for mark, r in remarks.items()}
            rows.append((sum(bool(bad) for _, bad in results),
                         sum(len(p) == len(results) for p in merged["LOOKS WRONG"]),
                         sum(len(p) < len(results) for p in merged["LOOKS WRONG"]),
                         name, len(results), wrong, merged))
    rows.sort(key=lambda r: (-r[0], -r[1], -r[2], r[3]))
    lines = [f"# Scan of {os.path.basename(package)}", "",
             f"{len(chosen)} functions, {runs} runs each, tests by {model}.", "",
             "Every line is a question for a person, not a verdict: the code, the test or the",
             "documentation may be wrong. Read first what comes back in every run. Remarks that",
             "seem to make the same point are shown once, in the words of the first run; the",
             "saved test files hold all of them. Agreement does not show that a function is",
             "correct.", "",
             "| Function | Runs that disagree | Suspicions in every run | In some runs |",
             "|---|---|---|---|"]
    halted = {name for name, _, _ in stopped}
    lines += [f"| `{name}` | {bad} of {ran}{', not checked: see below' if name in halted else ''} "
              f"| {every} | {some} |" for bad, every, some, name, ran, _, _ in rows]
    elsewhere = {}
    for mark, title in LISTS:
        for group in across(rows, mark):
            if not elsewhere:
                lines += ["", "## Said of several functions", "",
                          "One correction or one answer may settle each of these groups."]
            lines += ["", f"{title}, of {len(group)} functions:", ""]
            for name, text in group:
                elsewhere.setdefault(name, set()).add((mark, text))
                times, ran = next((len(p), r[4]) for r in rows if r[3] == name
                                  for p in r[6][mark] if p[0][1] == text)
                lines.append(f"- `{name}`, **{times} of {ran}** {text}")
    for bad, every, some, name, ran, wrong, merged in rows:
        if not bad and not every and not some:
            continue
        lines += ["", f"## `{name}`"]
        if bad:
            lines += ["", f"Tests disagree in {bad} of {ran} runs:", "", "```text"]
            for what, found in wrong.items():
                shown = [f"run {n}: {t}" for n, tests in found for t in tests]
                lines += shown[:3]
                if len(shown) > 3:
                    lines.append(f"and {len(shown) - 3} more tests with the same message")
                lines += [what, ""]
            lines[-1] = "```"
        for mark, title in LISTS:
            own = [p for p in merged[mark] if (mark, p[0][1]) not in elsewhere.get(name, ())]
            if own:
                lines += ["", title + ":", ""]
                lines += [f"- **{len(p)} of {ran}** {p[0][1]}" for p in own]
        if name in elsewhere:
            lines += ["", f"{len(elsewhere[name])} more under \"Said of several functions\"."]
    if failed:
        lines += ["", "## Runs without a result", ""]
        lines += [f"- `{name}`, run {n}: {why}" for name, n, why in failed]
    if stopped:
        lines += ["", "## Not checked: a database or connection is not there", "",
                  "Every test stopped there, so nothing is known of these functions.", ""]
        lines += [f"- `{name}`, run {n}: {why}" for name, n, why in stopped]
    if spoilt:
        lines += ["", "## Tests that say nothing", "",
                  "Written wrongly, stopped by the protection, or not able to make an object the function takes. These say nothing about the code and are not counted above.", ""]
        lines += [f"- `{name}`, run {n}: {why}" for name, n, why in spoilt]
    path = os.path.join(out, "report.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path, rows, failed, halted


def main(argv=None):
    ap = argparse.ArgumentParser(prog="secondwitness scan", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", help="path to the package directory or file")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--list", action="store_true",
                       help="print the functions and stop; no model is called")
    which.add_argument("--draw", type=int, metavar="N", help="check N functions drawn at random")
    which.add_argument("--all", action="store_true", help="check every function")
    ap.add_argument("--model", help="the model that writes the tests")
    ap.add_argument("--backend", choices=BACKENDS, default="claude")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--usage", default="", help="one line the author must know")
    ap.add_argument("--match", default="", metavar="TEXT",
                    help="only functions whose documentation contains TEXT, e.g. '.. math'")
    ap.add_argument("--runs", type=int, default=3, help="runs per function (default 3)")
    ap.add_argument("--seed", type=int, default=0, help="for --draw (default 0)")
    ap.add_argument("--jobs", type=int, default=4, help="runs at the same time (default 4)")
    ap.add_argument("--unprotected", action="store_true",
                    help="let the tests use the network, start programs and write anywhere")
    ap.add_argument("--out", default="witness_scan", help="where to save everything")
    a = ap.parse_args(argv)
    if min(a.runs, a.jobs, 1 if a.draw is None else a.draw) < 1:
        ap.error("--draw, --runs and --jobs must be at least 1")

    package, out = os.path.abspath(a.package), os.path.abspath(a.out)
    if not (os.path.isdir(package) or os.path.isfile(package) and package.endswith(".py")):
        sys.exit("PACKAGE must be a package directory or a .py file")
    found = functions(package, a.match)
    if a.list:
        print("\n".join(label(*f) for f in found))
        print(f"\n{len(found)} functions. With --all and --runs {a.runs} that is "
              f"{len(found) * a.runs} calls to the model.")
        return 0
    if not a.model:
        ap.error("--draw and --all need --model")
    if not found:
        sys.exit("no public function with documentation was found")
    if within(out, package):
        sys.exit("--out would write inside the package being checked")
    chosen = found if a.all else sorted(random.Random(a.seed).sample(found, min(a.draw, len(found))))

    # one folder holds one scan: saved runs are used again, so they must match
    asked = {k: getattr(a, k) for k in ("model", "backend", "effort", "usage")} | {"package": package}
    os.makedirs(out, exist_ok=True)
    before = read(os.path.join(out, "scan.json"))
    if before and json.loads(before) != asked:
        sys.exit(f"{out} holds a scan with other settings. Give another --out.")
    with open(os.path.join(out, "scan.json"), "w", encoding="utf-8") as fh:
        json.dump(asked, fh, indent=1)

    jobs = []
    for n in range(1, a.runs + 1):
        for module, function in chosen:
            folder = os.path.join(out, label(module, function))
            os.makedirs(folder, exist_ok=True)
            jobs.append((package, module, function, os.path.join(folder, f"run_{n}"), a))
    left = sum(not COUNT.search(read(j[3] + ".txt")) for j in jobs)
    print(f"{len(chosen)} functions, {a.runs} runs each: {left} calls to the model, "
          f"{len(jobs) - left} already done", flush=True)
    with ThreadPoolExecutor(a.jobs) as pool:
        for i, line in enumerate(pool.map(one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {line}", flush=True)
    path, rows, failed, halted = report(package, chosen, a.runs, out, a.model)
    print(f"\n{sum(bool(r[0]) for r in rows)} functions disagree with their tests in some run, "
          f"{sum(bool(r[1]) for r in rows)} have documentation that looks wrong in every run")
    if halted:
        print(f"{len(halted)} could not be checked: they need a database or connection that is not there")
    if failed:
        print(f"{len(failed)} runs gave no result. Give the same command again to repeat them.")
    print(f"report: {path}")
    return 1 if failed or halted or any(r[0] for r in rows) else 0

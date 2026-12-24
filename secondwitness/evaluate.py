"""Run every generated test file and report by model, condition and fault.

A cell is one (model, condition, fault). For each cell:

  caught     at least one test passes on the reference and fails on the fault
  endorsed   at least one test fails on the reference and passes on the fault
  false alarm at least one test fails on the reference and on the fault

doc-only files are written once per function, so one file serves every fault in
that function; cells of the same function are therefore not independent.
"""

import argparse
import glob
import json
import os
import sys
import sysconfig
import tempfile
from concurrent.futures import ThreadPoolExecutor

from .faults import FAULTS
from .run import VERDICTS, classify

CONDITIONS = ("undocumented", "code-visible", "informed", "doc-only")


def plan(gen):
    """Yield (path, label, condition, faults) from each file's header line."""
    for path in sorted(glob.glob(os.path.join(gen, "test_*.py"))):
        with open(path) as fh:
            head = fh.readline()
        label, cond, scope = [x.strip() for x in
                              head.removeprefix("# generated:").split(" / ")]
        if cond == "doc-only":
            faults = [f for f in FAULTS
                      if f"{f.module or f.package}.{f.target}" == scope]
        else:
            faults = [f for f in FAULTS if f.fid == scope]
        if not faults:
            raise LookupError(f"{path}: no fault matches {scope!r}")
        yield path, label, cond, faults


def one(job, site, python):
    path, label, cond, faults = job
    top = os.path.join(site, faults[0].package)
    pkg = top if os.path.isdir(top) else top + ".py"
    with tempfile.TemporaryDirectory(prefix="sw-run-") as work:
        try:
            ref, rows = classify(os.path.abspath(path), pkg, faults, python, work)
        except RuntimeError as exc:
            return [{"model": label, "condition": cond, "fault": f.fid,
                     "error": str(exc)} for f in faults]
    cells = []
    for f in faults:
        mine = [r for r in rows if r["fault"] == f.fid]
        cell = {"model": label, "condition": cond, "fault": f.fid,
                "file": os.path.basename(path), "kind": f.kind, "package": f.package, "tests": len(ref)}
        errors = [r["error"] for r in mine if "error" in r]
        if errors:
            cell["error"] = errors[0]
        for v in VERDICTS:
            cell[v] = [r["test"].split("::", 1)[-1] for r in mine
                       if r.get("verdict") == v]
        cells.append(cell)
    return cells


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="secondwitness pilot", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", default="pilot/gen")
    ap.add_argument("--site-packages", default=sysconfig.get_paths()["purelib"])
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", help="write every cell to this JSON file")
    ap.add_argument("--check", metavar="JSON",
                    help="compare with saved results; exit 1 if a verdict differs")
    a = ap.parse_args(argv)
    saved = None
    if a.check:                     # read first: --out may name the same file
        with open(a.check) as fh:
            saved = json.load(fh)

    if os.sep in a.python:
        a.python = os.path.abspath(a.python)
    jobs = list(plan(a.gen))
    if not jobs:
        sys.exit(f"no saved test files in {a.gen}; run this from a clone of the repository")
    with ThreadPoolExecutor(a.jobs) as pool:
        cells = [c for cs in pool.map(
            lambda j: one(j, os.path.abspath(a.site_packages), a.python),
            jobs) for c in cs]
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(cells, fh, indent=1)

    report(cells)
    for c in cells:
        if "error" in c:
            print("not scored:", c["model"], c["condition"], c["fault"])
    table(cells)
    if a.check:
        same = verdicts(cells) == verdicts(saved)
        print(f"\nevery verdict matches {a.check}" if same
              else f"\nDIFFERENT from {a.check}")
        return 0 if same else 1
    return 0


def verdicts(cells):
    """What a rerun must reproduce: everything except the text of an error."""
    return sorted(json.dumps(
        [c["model"], c["condition"], c["fault"],
         "error" if "error" in c else [sorted(c[v]) for v in VERDICTS]])
        for c in cells)


def table(cells):
    """The pilot table, as printed in the README."""
    ok = [c for c in cells if "error" not in c]
    print("\nwhat the author saw   missed     caught, all tests agree   files that disagree")
    for cond in CONDITIONS:
        cs = [c for c in ok if c["condition"] == cond]
        missed = sum(not c["revealing"] for c in cs)
        clean = sum(bool(c["revealing"]) and not c["enforcing"]
                    and not c["broken"] for c in cs)
        wrong = {c["file"] for c in cs if c["enforcing"] or c["broken"]}
        files = {c["file"] for c in cs}
        print(f"{cond:20s} {missed:3d} of {len(cs)}   {clean:3d} of {len(cs)}"
              f"                 {len(wrong)} of {len(files)}")


def report(cells):
    """clean: caught, and no test in the file fails on the reference.
    wrong files: distinct files with a test that fails on the reference."""
    ok = [c for c in cells if "error" not in c]
    print("model  condition     compared caught endorsed clean | wrong files")
    for model in sorted({c["model"] for c in ok}) + ["all"]:
        for cond in CONDITIONS:
            cs = [c for c in ok if c["condition"] == cond
                  and model in (c["model"], "all")]
            wrong = {c["file"] for c in cs if c["enforcing"] or c["broken"]}
            clean = sum(bool(c["revealing"]) and not c["enforcing"]
                        and not c["broken"] for c in cs)
            print(f"{model:6s} {cond:13s} {len(cs):8d} "
                  f"{sum(bool(c['revealing']) for c in cs):6d} "
                  f"{sum(bool(c['enforcing']) for c in cs):8d} {clean:5d} | "
                  f"{len(wrong)} of {len({c['file'] for c in cs})}")


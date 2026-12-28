"""Classify each test by running it against the reference and the faulted build.

Four verdicts per (test, fault) pair:

  revealing  passes on the reference, fails on the fault   -> real evidence
  enforcing  fails on the reference, passes on the fault    -> the test asserts
             the faulty behaviour; it would break the code if the fault were
             ever fixed
  silent    passes on both                                 -> this test says
             nothing about this fault (it may still test something else)
  broken     fails on both                                  -> the test is wrong
             about the reference too; excluded from the counts

The reference run is what no static scanner can stand in for: a test can be
syntactically perfect, assert one specific number, and that number can be the
faulty implementation's output.
"""

import argparse
import json
import os
import shutil
import site
import subprocess
import sys
import sysconfig
import tempfile

from . import collect, guard, reach
from .faults import FAULTS
from .shadow import build

VERDICTS = ("revealing", "enforcing", "silent", "broken")


def _pytest(testfile, pathdir, package, python, timeout):
    """Run one test file and return {nodeid: passed}."""
    data, err = run_detailed(testfile, pathdir, package, python, timeout)
    return (data["tests"] if data else None), err


def _home(room):
    """An empty home folder: many applications make one of their own as they load."""
    home, real = os.path.join(room, "home"), os.path.expanduser("~")
    os.mkdir(home)
    env = {"HOME": home, "PYTHONUSERBASE": site.getuserbase()}      # packages stay where they are
    fonts = os.path.join(real, ".matplotlib")
    if "MPLCONFIGDIR" not in os.environ and os.path.isdir(fonts):
        env["MPLCONFIGDIR"] = fonts                                 # read, not built again
    return env


def run_detailed(testfile, pathdir, package, python, timeout, fresh=False, protect=True, target="",
                 only=()):
    """The same, with failure text. `fresh` ignores all bytecode compiled earlier, and
    `protect` keeps the tests from the network and from files outside a temporary folder.
    `target` is the function they check, module:name; which tests call it is then recorded.
    `only` names the tests to run, as an earlier run named them."""
    with tempfile.TemporaryDirectory() as tmp:
        report = os.path.join(tmp, "r.json")
        env = dict(os.environ)
        # The plugin is copied out on its own. Putting this package's parent on
        # the path would, once installed, put all of site-packages there too,
        # and the installed library would hide the copy under test.
        shutil.copy(collect.__file__, os.path.join(tmp, "_secondwitness_collect.py"))
        shutil.copy(guard.__file__, os.path.join(tmp, "_secondwitness_guard.py"))
        shutil.copy(reach.__file__, os.path.join(tmp, "_secondwitness_reach.py"))
        env.pop("SECONDWITNESS_ROOM", None)
        env["SECONDWITNESS_TARGET"] = target
        if protect:
            for name in ("CONFIG", "CACHE", "DATA", "STATE"):     # the usual places, in the new home
                env.pop(f"XDG_{name}_HOME", None)
            env |= {"SECONDWITNESS_ROOM": tmp, "TMPDIR": tmp, "NUMBA_CACHE_DIR": tmp} | _home(tmp)
        env["PYTHONPATH"] = os.pathsep.join(
            x for x in (pathdir, tmp, env.get("PYTHONPATH")) if x)
        env["MPLBACKEND"] = "Agg"
        # Python trusts bytecode compiled in the same second as an edit of the
        # same length, and would test the old code or run the old test.
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if fresh:
            env["PYTHONPYCACHEPREFIX"] = os.path.join(tmp, "pycache")
        env["SECONDWITNESS_OUT"] = report
        env["SECONDWITNESS_PACKAGE"] = package
        # the settings of the project under test are for its own tests
        env.pop("PYTEST_ADDOPTS", None)
        settings = os.path.join(tmp, "pytest.ini")
        with open(settings, "w") as fh:
            fh.write("[pytest]\n")
        testfile = os.path.abspath(testfile)
        cmd = [*(guard.box(tmp) if protect else []), python, "-m", "pytest",
               *([os.path.join(os.path.dirname(testfile), t) for t in only] or [testfile]), "-c", settings,
               # without the last, a conftest.py in a folder above would be read too
               "--rootdir", os.path.dirname(testfile), "--confcutdir", os.path.dirname(testfile),
               "-p", "no:cacheprovider",
               # with xdist beside it, it opens a socket as pytest starts, which the protection refuses
               "-p", "no:rerunfailures",
               "-p", "_secondwitness_guard", "-p", "_secondwitness_reach",
               "-p", "_secondwitness_collect", "--import-mode=importlib", "-q",
               "--no-header", "--tb=no"]
        try:
            # `python -m` puts the working directory first on the path, so run
            # from a directory that cannot hold another copy of the package
            proc = subprocess.run(cmd, env=env, capture_output=True,
                                  text=True, timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired:
            return None, "timeout"
        if not os.path.exists(report):
            return None, ((proc.stdout or "") + (proc.stderr or ""))[-6000:]
        with open(report) as fh:
            data = json.load(fh)
        out, loaded = data["tests"], data["loaded"]
        if data["exit"] not in (0, 1):         # interrupted or not collected
            return None, f"pytest exit {data['exit']}: {proc.stdout[-400:]}\n" + "\n".join(data["stopped"])
        if not out:
            return None, ((proc.stdout or "") + (proc.stderr or ""))[-600:]
        # a verdict means nothing if some other copy of the package was tested
        if not loaded or not os.path.realpath(loaded).startswith(
                os.path.realpath(pathdir) + os.sep):
            raise RuntimeError(f"tests loaded {package} from {loaded}, "
                               f"not from {pathdir}")
        return data, None


def classify(testfile, pkg_dir, faults, python, workdir, timeout=900):
    package = faults[0].package
    ref_dir = build(pkg_dir, os.path.join(workdir, "reference"))
    ref, err = _pytest(testfile, ref_dir, package, python, timeout)
    if ref is None:
        raise RuntimeError(f"reference run produced no results: {err}")

    rows = []
    for fault in faults:
        fdir = build(pkg_dir, os.path.join(workdir, "fault-" + fault.fid), fault)
        got, err = _pytest(testfile, fdir, package, python, timeout)
        if got is None:
            rows.append({"fault": fault.fid, "error": err})
            continue
        if set(got) != set(ref):
            rows.append({"fault": fault.fid, "error": "the two runs collected different tests"})
            continue
        for nodeid, passed_fault in got.items():
            passed_ref = ref[nodeid]
            if passed_ref and not passed_fault:
                verdict = "revealing"
            elif passed_ref and passed_fault:
                verdict = "silent"
            elif not passed_ref and passed_fault:
                verdict = "enforcing"
            else:
                verdict = "broken"
            rows.append({"fault": fault.fid, "kind": fault.kind,
                         "target": f"{fault.import_path}.{fault.target}",
                         "test": nodeid, "verdict": verdict})
    return ref, rows


def summarise(rows):
    per_fault = {}
    for r in rows:
        if "verdict" not in r:
            continue
        d = per_fault.setdefault(r["fault"], dict.fromkeys(VERDICTS, 0))
        d[r["verdict"]] += 1
    caught = sum(1 for v in per_fault.values() if v["revealing"])
    return {"faults_seen": len(per_fault), "faults_caught": caught,
            "per_fault": per_fault,
            "totals": {v: sum(d[v] for d in per_fault.values()) for v in VERDICTS}}


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="secondwitness audit", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""Audit mode: which planted mistakes does a test file catch?

Experimental. It knows only the 24 mistakes of the pilot, in 20 functions of
pvlib 0.16.2, fluids 1.3.1 and psychrolib 2.5.0. It cannot audit other code yet.
The installed library is treated as correct and is never modified.""")
    ap.add_argument("testfile", nargs="?")
    ap.add_argument("--package", choices=sorted({f.package for f in FAULTS}))
    ap.add_argument("--faults", default="",
                    help="comma-separated ids; default: all for the package")
    ap.add_argument("--list", action="store_true", help="list the mistakes and stop")
    ap.add_argument("--site-packages", default=sysconfig.get_paths()["purelib"],
                    help="where the library is installed (default: this environment)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--json", dest="jsonout", default=None)
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args(argv)

    faults = [f for f in FAULTS if a.package in (None, f.package)]
    if a.list:
        for f in faults:
            print(f"{f.fid:20s} {f.import_path}.{f.target}")
        return 0
    if not a.testfile or not a.package:
        ap.error("a test file and --package are required")
    if os.sep in a.python:           # the tests run from another directory
        a.python = os.path.abspath(a.python)
    if a.faults:
        wanted = a.faults.split(",")
        unknown = set(wanted) - {f.fid for f in faults}
        if unknown:
            ap.error(f"not a mistake in {a.package}: {', '.join(sorted(unknown))}")
        faults = [f for f in faults if f.fid in wanted]
    pkg = os.path.join(os.path.abspath(a.site_packages), a.package)
    pkg = pkg if os.path.isdir(pkg) else pkg + ".py"
    if not os.path.exists(pkg):
        sys.exit(f"{a.package} is not installed in {a.site_packages}")
    with tempfile.TemporaryDirectory(prefix="secondwitness-") as workdir:
        try:
            ref, rows = classify(a.testfile, pkg, faults, a.python, workdir, a.timeout)
        except (RuntimeError, ValueError) as exc:
            sys.exit(f"could not audit: {exc}")
    summary = summarise(rows)
    summary["tests_in_reference"] = len(ref)
    summary["reference_passing"] = sum(1 for v in ref.values() if v)

    print(f"reference: {summary['reference_passing']}/{len(ref)} tests pass")
    print(f"mistakes caught: {summary['faults_caught']}/{summary['faults_seen']}")
    for v in VERDICTS:
        print(f"  {v:10s} {summary['totals'][v]}")
    for fid, d in sorted(summary["per_fault"].items()):
        mark = "caught" if d["revealing"] else "MISSED"
        print(f"  {fid:22s} {mark:7s} "
              + " ".join(f"{k}={d[k]}" for k in VERDICTS if d[k]))
    errors = [r for r in rows if "error" in r]
    for r in errors:
        print("  error:", r["fault"], r["error"][:200])
    if a.jsonout:
        with open(a.jsonout, "w") as fh:
            json.dump({"summary": summary, "rows": rows}, fh, indent=1)
    return 2 if errors else 0

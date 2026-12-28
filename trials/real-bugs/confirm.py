"""Run each commit's own tests on the code before and after it.

    confirm.py REPOS_FOLDER COMMITS.json OUT.json [PROJECT ...]

Makes one environment for each project and two copies of the code for each commit, REPOS_FOLDER/PROJECT/w/COMMIT-before and -after.
Goes through a project's commits from the newest; `enough` of them that pass are kept, since not all will be bugs.
"""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import tomllib
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from collect import git  # noqa: E402

ENOUGH = 8
USUAL = ["pytest", "pytest-mock", "pytest-asyncio", "pytest-cov", "pytest-xdist", "pytest-timeout", "pytest-subtests", "hypothesis",
         "pandas", "matplotlib", "pytz", "requests"]


def sh(cmd, cwd=None, timeout=1500, env=None):
    try:
        p = subprocess.run([str(x) for x in cmd], cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           env=env or os.environ, stdin=subprocess.DEVNULL, errors="replace")
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return -1, "timeout"


def tree(home, commit, which):
    to = home / "w" / f"{commit[:10]}-{which}"
    if not (to / ".ready").exists():
        shutil.rmtree(to, ignore_errors=True)
        to.mkdir(parents=True)
        ref = commit if which == "after" else f"{commit}^1"
        for _ in range(6):
            p = subprocess.run(f"git -C '{home / 'git'}' archive {ref} | tar -x -C '{to}'", shell=True, capture_output=True)
            if not p.returncode and any(to.iterdir()):
                break
        (to / ".ready").write_text("")
    return to


def environment(home, first):
    """A Python with the project as it is at its newest candidate, and what its tests need."""
    venv, note = home / "venv", home / "venv.log"
    if (home / "venv.ok").exists():
        return venv / "bin/python"
    shutil.rmtree(venv, ignore_errors=True)
    code, said = sh(["uv", "venv", "-q", "-p", os.environ.get("RB_PYTHON", "3.13"), venv])
    src = tree(home, first, "after")
    env = os.environ | {"VIRTUAL_ENV": str(venv), "SETUPTOOLS_SCM_PRETEND_VERSION": "99.0", "PDM_BUILD_SCM_VERSION": "99.0",
                        "UV_DYNAMIC_VERSIONING_BYPASS": "99.0", "HATCH_VCS_PRETEND_VERSION": "99.0",
                        "POETRY_DYNAMIC_VERSIONING_BYPASS": "99.0"}
    copy = home / "build"                       # building may write into the folder
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(src, copy, symlinks=True)
    for a in (["init", "-q"], ["add", "-A"], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "x"], ["tag", "v99.0.0"]):
        sh(["git", *a], cwd=copy)
    code, out = sh(["uv", "pip", "install", "-q", str(copy)], env=env)
    said += out
    if code:
        note.write_text(said)
        return None
    try:
        meta = tomllib.loads((copy / "pyproject.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError):
        meta = {}
    extras = meta.get("project", {}).get("optional-dependencies", {})
    groups = meta.get("dependency-groups", {})
    for e in extras:
        if re.fullmatch(r"tests?|testing|dev|all|complete|full|extra|optional", e, re.I):
            said += f"\nextra {e}: " + sh(["uv", "pip", "install", "-q", f"{copy}[{e}]"], env=env)[1][-600:]
    for g in groups:
        if re.search(r"^(tests?|testing|dev)", g, re.I):
            said += f"\ngroup {g}: " + sh(["uv", "pip", "install", "-q", "--group", g], cwd=copy, env=env)[1][-600:]
    said += "\nusual: " + sh(["uv", "pip", "install", "-q", *USUAL], env=env)[1][-600:]
    said += "\nthis tool: " + sh(["uv", "pip", "install", "-q", "secondwitness==0.13.0"], env=env)[1][-600:]
    note.write_text(said)
    (home / "venv.ok").write_text("")
    return venv / "bin/python"


def package_of(root, path):
    """(folder to put on the path, package) of a source file."""
    parts = path.split("/")
    for n in range(len(parts) - 1):
        if (root / "/".join(parts[:n + 1]) / "__init__.py").exists():
            return "/".join(parts[:n]), parts[n]
    if parts[0] in ("src", "lib") and len(parts) > 2:
        return parts[0], parts[1]
    return ("/".join(parts[:-1]), parts[-1][:-3]) if len(parts) < 3 else (None, None)


def fill(root, where, package, python):
    """Files made when the project is built, such as _version.py, are not in the repository."""
    code, said = sh([python, "-c", "import sysconfig; print(sysconfig.get_paths()['platlib'])"], cwd="/")
    site = pathlib.Path(said.strip().splitlines()[-1], package)
    for f in site.rglob("*"):
        to = root / where / package / f.relative_to(site)
        if f.suffix in (".py", ".so", ".json") and not to.exists() and "__pycache__" not in f.parts and "tests" not in f.parts:
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, to)


def by_hand(root, package):
    """What two projects need besides."""
    if package == "sympy":                      # its version comes from git or from being built
        (root / "sympy/_version.py").write_text("__version__ = version = '1.15.dev0'\n__commit_id__ = commit_id = None\n")
    if package == "django":
        os.environ["DJANGO_SETTINGS_MODULE"] = "test_sqlite"


def run_tests(root, where, tests, python, report):
    while shutil.disk_usage(root).free < 20e9:      # the tests of some projects fill the disk for a while
        time.sleep(20)
    report.unlink(missing_ok=True)
    env = os.environ | {"PYTHONPATH": f"{root / where}:{root / 'tests'}" if root.parent.parent.name == "django__django" else str(root / where), "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
    sh([python, "-m", "pytest", *tests, "-q", "-p", "no:cacheprovider", "--timeout=120",
        "-o", "addopts=", "-o", "asyncio_default_fixture_loop_scope=function", "-W", "ignore", f"--junitxml={report}"], cwd=root, timeout=900, env=env)
    found = {}
    if report.exists():
        try:
            for case in ET.parse(report).getroot().iter("testcase"):
                state = "pass"
                for kind in ("failure", "error", "skipped"):
                    if case.find(kind) is not None:
                        state = kind
                found[f"{case.get('classname')}::{case.get('name')}"] = state
        except ET.ParseError:
            pass
    return found


def confirm(home, row, python):
    after, before = tree(home, row["commit"], "after"), tree(home, row["commit"], "before")
    where, package = package_of(before, row["path"])
    if where is None:
        return {"state": "no package"}
    for root in (after, before):
        fill(root, where, package, python)
        by_hand(root, package)
    tests = [t for t in row["tests"] if re.match(r"test_.*|.*_tests?\.py", t.split("/")[-1])]
    if not tests:
        return {"state": "no test file"}
    # the tests of the commit with the code before it
    mixed = home / "w" / f"{row['commit'][:10]}-mixed"
    shutil.rmtree(mixed, ignore_errors=True)
    shutil.copytree(after, mixed, symlinks=True)
    for path in row["code"]:
        if (before / path).exists():
            shutil.copy(before / path, mixed / path)
        else:
            (mixed / path).unlink(missing_ok=True)
    good = run_tests(after, where, tests, python, home / "after.xml")
    bad = run_tests(mixed, where, tests, python, home / "before.xml")
    shutil.rmtree(mixed)
    turned = sorted(t for t, s in good.items() if s == "pass" and bad.get(t) in ("failure", "error"))
    return {"state": "confirmed" if turned else "tests did not run" if not any(s == "pass" for s in good.values())
            else "no test turned", "turned": turned[:10], "passing": sum(s == "pass" for s in good.values()),
            "where": where, "package": package}


def project(job):
    folder, name, rows = job
    home = pathlib.Path(folder, name.replace("/", "__"))
    done = home / "confirmed.json"
    had = json.loads(done.read_text()) if done.exists() else {}
    rows = sorted(rows, key=lambda r: r["when"], reverse=True)
    python = environment(home, rows[0]["commit"])
    out = []
    for row in rows:
        if sum(r["state"] == "confirmed" for r in out) >= ENOUGH:
            break
        if not python:
            got = {"state": "not installed"}
        elif had.get(row["commit"], {}).get("state") in ("confirmed", "no test turned"):
            got = had[row["commit"]]
        else:
            try:
                got = confirm(home, row, python)
            except Exception as exc:
                got = {"state": "error " + repr(exc)[:200]}
        had[row["commit"]] = got
        out.append(row | got)
    done.write_text(json.dumps(had, indent=1))
    for commit, got in had.items():             # disk
        if got["state"] != "confirmed":
            for which in ("before", "after"):
                shutil.rmtree(home / "w" / f"{commit[:10]}-{which}", ignore_errors=True)
    shutil.rmtree(home / "build", ignore_errors=True)
    count = {}
    for r in out:
        count[r["state"]] = count.get(r["state"], 0) + 1
    print(name, count, flush=True)
    return out


if __name__ == "__main__":
    folder, commits, out, *only = sys.argv[1:]
    per = {}
    for r in json.load(open(commits))["commits"]:
        if not r["why not"] and r["repo"] != "Kludex/starlette" and (not only or r["repo"] in only):
            per.setdefault(r["repo"], []).append(r)
    with ThreadPoolExecutor(int(os.environ.get("RB_JOBS", "6"))) as pool:
        got = list(pool.map(project, [(os.path.abspath(folder), n, rows) for n, rows in per.items()]))
    old = [r for r in json.load(open(out)) if r["repo"] not in per] if os.path.exists(out) else []
    json.dump(old + [r for rows in got for r in rows], open(out, "w"), indent=1)

"""Check mode: run witness mode over the functions you have just changed.

    secondwitness check --list
    secondwitness check --model NAME
    secondwitness check --since main

Looks at what differs from the last commit, or from --since. A function counts as
changed when it, or something in the same file that it uses, is different. Only
public functions with documentation are checked.

The tests are written from the signature and the documentation, so they are saved
in .secondwitness and used again, without a model, until one of those changes. The
model is remembered too. Something that is not a mistake can be put away with
"secondwitness settle".

The tests are code written by a model, and they run on this machine.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from .gen import BACKENDS
from .scan import COUNT, LISTS, WRONG, failures, read
from .witness import bare_signature, within

FOLDER = ".secondwitness"
SAY = {"LOOKS WRONG": "the documentation looks wrong", "NOT SETTLED": "not settled"}


def git(top, *words):
    p = subprocess.run(["git", *words], cwd=top, capture_output=True, text=True, encoding="utf-8")
    return p.stdout if p.returncode == 0 else None


def repository():
    top = git(None, "rev-parse", "--show-toplevel")
    if not top:
        sys.exit("this folder is not in a git repository")
    return top.rstrip("\n")


def key(*parts):
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:8]


def load(path, default):
    return json.loads(read(path) or "null") or default


def save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
        fh.write("\n")


def definitions(source):
    """{name: (node, text)} for every name at the top of a module. The text is that of
    the statement and, without their documentation, of all it uses in the same module.
    Comments and layout are not in it."""
    nodes, own, uses = {}, {}, {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # the last definition of a name is the one Python keeps
            nodes[node.name], own[node.name] = node, [ast.unparse(node)]
            names, bare = [node.name], ast.parse(ast.unparse(node)).body[0]
            if ast.get_docstring(bare) is not None:
                bare.body = bare.body[1:] or [ast.Pass()]
            uses[node.name] = [ast.unparse(bare)], set()
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = []
            for one in node.names:
                name = one.asname or one.name.split(".")[0]
                text = f"{getattr(node, 'level', '')} {getattr(node, 'module', '')} {one.name}"
                uses.setdefault(name, ([], set()))[0].append(text)
        else:
            names = {n.id for n in ast.walk(node)
                     if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            names |= {(n.asname or n.name).split(".")[0] for n in ast.walk(node)
                      if isinstance(n, ast.alias)}
            names |= {n.name for n in ast.walk(node)
                      if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            for name in names:
                uses.setdefault(name, ([], set()))[0].append(ast.unparse(node))
        for name in names:
            uses[name][1].update(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
    found = {}
    for name, node in nodes.items():
        seen, left = {name}, [name]
        while left:
            for other in uses[left.pop()][1] - seen:
                if other in uses:
                    seen.add(other)
                    left.append(other)
        found[name] = node, "\n".join(own[name] + [
            text for other in sorted(seen - {name}) for text in uses[other][0]])
    return found


def files(top, since, path):
    """[(file now, file before or None)] for the Python files that differ."""
    base = git(top, "merge-base", since, "HEAD")
    if not base:
        sys.exit(f"git knows no commit {since} to compare with")
    base = base.strip()
    words = iter(git(top, "diff", "--name-status", "-M", "-z", base, "--", path).split("\0"))
    found = []
    for state in words:
        if not state:
            break
        old = new = next(words)
        if state[0] in "RC":
            new = next(words)
        if state[0] != "D":
            found.append((new, None if state[0] == "A" else old))
    found += [(new, None) for new in
              git(top, "ls-files", "-o", "--exclude-standard", "-z", "--", path).split("\0") if new]
    return base, [(new, old) for new, old in found if new.endswith(".py")
                  and not any(p.startswith(".") or p in ("test", "tests") for p in new.split("/"))
                  and not re.match(r"test_|conftest\.py$|.*_test\.py$", os.path.basename(new))]


def home(path):
    """(package, module) of a file: the outermost folder that is a package."""
    folder, parts = os.path.dirname(path), [os.path.basename(path)[:-3]]
    if not os.path.isfile(os.path.join(folder, "__init__.py")):
        return path, ""
    while os.path.isfile(os.path.join(os.path.dirname(folder), "__init__.py")):
        parts.insert(0, os.path.basename(folder))
        folder = os.path.dirname(folder)
    return folder, ".".join(parts)


def changed(top, since, path):
    """The functions to check, and [(name, why not)] for the rest."""
    base, differ = files(top, since, path)
    found, left = [], []
    for new, old in differ:
        full = os.path.join(top, new)
        try:
            now = definitions(read(full))
        except (SyntaxError, UnicodeDecodeError) as exc:
            left.append((new, f"not valid Python: {exc}"))
            continue
        try:
            before = definitions(git(top, "show", f"{base}:{old}") or "") if old else {}
        except (SyntaxError, UnicodeDecodeError):
            before = {}
        package, module = home(full)
        for name, (node, text) in now.items():
            if name in before and before[name][1] == text:
                continue
            why = (isinstance(node, ast.ClassDef) and "a class; only plain functions are checked"
                   or isinstance(node, ast.AsyncFunctionDef) and "async"
                   or name.startswith("_") and "private; seen only through what uses it"
                   or not (ast.get_docstring(node) or "").strip() and "no documentation"
                   or os.path.basename(new) == "__init__.py" and "defined in __init__.py")
            shown = ".".join(x for x in (os.path.basename(package).removesuffix(".py"), module, name) if x)
            if why:
                left.append((shown, why))
            else:
                found.append({"package": package, "module": module, "function": name,
                              "name": shown, "text": text, "signature": bare_signature(ast.unparse(node)),
                              "doc": ast.get_docstring(node, clean=False)})
    return found, left


def one(job):
    """Run witness mode for one function; return what it printed and what it found."""
    f, how = job
    os.makedirs(os.path.dirname(f["tests"]), exist_ok=True)
    p = subprocess.run([sys.executable, "-m", "secondwitness", "witness", f["package"],
                        f["module"], f["function"], *how],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    said, found = COUNT.search(p.stdout), []
    if not said:
        return f, None, ((p.stdout + p.stderr).strip().splitlines() or ["nothing"])[-1], []
    if int(said[2]):
        for what, tests in failures(p.stdout).items():
            steady = re.sub(r"0x[0-9a-fA-F]+", "0x", what)
            found.append((key(f["name"], "disagree", steady, f["text"]), "disagree", what, tests))
    for mark, _ in LISTS:
        for text in re.findall(rf"^# {mark}: *(.+)", read(f["tests"]), re.M):
            found.append((key(f["name"], mark, text.strip(), f["tests key"]), mark, text.strip(), []))
    notes = [x for x in p.stdout.splitlines()
             if re.match(r"\d+ (could not run|were skipped)", x) or WRONG.match(x)]
    return f, said, notes, found


def main(argv=None):
    ap = argparse.ArgumentParser(prog="secondwitness check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", help="only this file or folder (default: the repository)")
    ap.add_argument("--since", default="HEAD", metavar="COMMIT",
                    help="compare with this commit or branch (default: the last commit)")
    ap.add_argument("--list", action="store_true",
                    help="print the functions and the cost, and stop; no model is called")
    ap.add_argument("--model", help="the model that writes the tests; remembered")
    ap.add_argument("--backend", choices=BACKENDS, help="default claude; remembered")
    ap.add_argument("--effort", help="default medium; remembered")
    ap.add_argument("--usage", help="one line every author must know; remembered")
    ap.add_argument("--again", action="store_true", help="ask for new tests, even where some are saved")
    ap.add_argument("--most", type=int, default=10, metavar="N",
                    help="stop before the first call if more than N are needed (default 10)")
    ap.add_argument("--jobs", type=int, default=4, help="functions at the same time (default 4)")
    a = ap.parse_args(argv)
    if a.jobs < 1:
        ap.error("--jobs must be at least 1")

    top = repository()
    path = os.path.realpath(a.path) if a.path else top
    if not os.path.exists(path):
        sys.exit(f"there is no {a.path}")
    if path != top and not within(path, top):
        sys.exit(f"{a.path} is not in the repository {top}")
    box = os.path.join(top, FOLDER)
    settings = {"backend": "claude", "effort": "medium", "usage": ""}
    settings |= load(os.path.join(box, "settings.json"), {})
    settings |= {k: getattr(a, k) for k in ("model", "backend", "effort", "usage")
                 if getattr(a, k) is not None}

    found, left = changed(top, a.since, path)
    for f in found:
        if within(box, f["package"]):
            sys.exit(f"the repository is itself the package {f['package']}, so its tests "
                     "cannot be kept outside it. Use witness or scan with a folder elsewhere.")
        f["tests key"] = key(f["name"], f["signature"], f["doc"], settings["usage"])
        f["tests"] = os.path.join(box, "tests", f["name"], f["tests key"] + ".py")
        f["ask"] = a.again or not os.path.isfile(f["tests"])
    asked = sum(f["ask"] for f in found)
    print(f"{len(found)} functions to check, changed since {a.since}: {asked} calls to the "
          f"model, {len(found) - asked} with saved tests", flush=True)
    if a.list:
        for f in found:
            print(f"  {f['name']}" + ("" if f["ask"] else " (saved tests)"))
    if left:
        print("not checked:")
        for name, why in left:
            print(f"  {name}: {why}")
    if a.list or not found:
        return 0
    if asked and not settings.get("model"):
        sys.exit("give --model once; it is remembered")
    if asked > a.most:
        sys.exit(f"that is more than {a.most} calls. Give --most {asked} to go on, or a PATH "
                 "to check less.")
    if asked and settings["backend"] != "claude":
        print(f"note: {settings['backend']} keeps its own tools, so it could look the code up. "
              "Only the claude backend turns them off.")
    save(os.path.join(box, "settings.json"), settings)
    with open(os.path.join(box, ".gitignore"), "w") as fh:
        fh.write("last.json\n")

    ask = ["--gaps", "--model", settings.get("model"), "--backend", settings["backend"],
           "--effort", settings["effort"], "--usage", settings["usage"]]
    jobs = [(f, [*ask, "--keep", f["tests"]] if f["ask"] else ["--tests", f["tests"]])
            for f in found]
    settled = load(os.path.join(box, "settled.json"), {})
    last, trouble = {}, False
    with ThreadPoolExecutor(a.jobs) as pool:
        for f, said, notes, points in pool.map(one, jobs):
            if not said:
                trouble = True
                print(f"\n{f['name']}: no result. {notes}")
                if os.path.isfile(f["tests"]):
                    print("  If the tests are at fault, --again asks for new ones.")
                continue
            for i, kind, what, tests in points:
                last[i] = {"function": f["name"], "kind": kind, "what": what.strip()}
            new = [p for p in points if p[0] not in settled]
            put = len(points) - len(new)
            print(f"\n{f['name']}: {said[0]}" + (f", {put} settled before" if put else ""))
            for i, kind, what, tests in new:
                if kind == "disagree":
                    trouble = True
                    more = f" and {len(tests) - 3} more" if len(tests) > 3 else ""
                    print(f"  [{i}] the code and the tests disagree: {', '.join(tests[:3])}{more}\n{what}")
                else:
                    print(f"  [{i}] {SAY[kind]}: {what}")
            for note in notes:
                trouble = trouble or "could not run" in note
                print("  " + note)
            print(f"  tests: {os.path.relpath(f['tests'])}", flush=True)
    save(os.path.join(box, "last.json"), last)
    if any(i not in settled for i in last):
        print('\nEach one is a question: the code, the test or the documentation may be wrong. '
              'Not a mistake?\n  secondwitness settle ID --why "..."      (or the function\'s name, for all of its points)')
    return 1 if trouble else 0


def settle(argv=None):
    ap = argparse.ArgumentParser(prog="secondwitness settle", description="""\
Put away something that "secondwitness check" showed and that is not a mistake. A
disagreement comes back when the function, or something in its file that it uses,
changes. A remark on the documentation comes back when that or the signature changes.
Kept in .secondwitness/settled.json, which can be committed for others to share.""",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", metavar="ID", help="the code in brackets that check printed, or a function's "
                         "name as printed, for all that was said of it")
    ap.add_argument("--why", default="", help="the reason, for whoever reads it later")
    ap.add_argument("--undo", action="store_true", help="show these again")
    ap.add_argument("--list", action="store_true", help="print what is settled")
    a = ap.parse_args(argv)
    if bool(a.ids) == a.list:
        ap.error("give one ID or more, or --list")
    box = os.path.join(repository(), FOLDER)
    path = os.path.join(box, "settled.json")
    settled, last = load(path, {}), load(os.path.join(box, "last.json"), {})
    if a.list:
        for i, x in settled.items():
            print(f"[{i}] {x['function']}: {x['what']}" + (f"\n    why: {x['why']}" if x["why"] else ""))
        return 0
    known = settled if a.undo else last
    chosen = [i for i in known if i in a.ids or known[i]["function"] in a.ids]
    unknown = [i for i in a.ids if i not in known
               and i not in {x["function"] for x in known.values()}]
    if unknown:
        sys.exit(f"{', '.join(unknown)}: not "
                 + ("settled" if a.undo else "in the last check, so nothing was changed"))
    for i in chosen:
        if a.undo:
            del settled[i]
        else:
            settled[i] = last[i] | {"why": a.why}
    save(path, settled)
    print(f"{len(chosen)} {'will be shown again' if a.undo else 'settled'}")
    return 0

"""Check mode: run witness mode over the functions you have just changed.

    secondwitness check --list
    secondwitness check --model NAME
    secondwitness check --since main
    secondwitness check FILE.py --all
    secondwitness check FILE.py::FUNCTION

Looks at what differs from the last commit, or from --since; with --all, or for
a function given by name, whether it changed does not matter. A function counts as
changed when it, or something in the same file that it uses, is different. Only
public functions and methods with documentation are checked.

The tests are written from the signature and the documentation, so they are saved
in .secondwitness and used again, without a model, until one of those changes. The
model is remembered too. Something that is not a mistake can be put away with
"secondwitness settle".

The tests are code written by a model, and they run on this machine: without a network
or other programs, and writing only to a temporary folder, unless --unprotected is given.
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

from .extract import makeable, makes, members, outline, types
from .gen import BACKENDS
from .scan import COUNT, LISTS, STOPPED, WRONG, failures, read
from .witness import within

FOLDER = ".secondwitness"


def git(top, *words):
    p = subprocess.run(["git", *words], cwd=top, capture_output=True, text=True, encoding="utf-8")
    return p.stdout if p.returncode == 0 else None


def repository():
    top = git(None, "rev-parse", "--show-toplevel")
    if not top:
        sys.exit("this folder is not in a git repository")
    return top.rstrip("\n")


def many(n, what):
    return f"{n} {what}{'' if n == 1 else 's'}"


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

    def put(name, node):
        # the last definition of a name is the one Python keeps
        nodes[name], own[name] = node, [ast.unparse(node)]
        bare = ast.parse(ast.unparse(node)).body[0]
        if ast.get_docstring(bare) is not None:
            bare.body = bare.body[1:] or [ast.Pass()]
        uses[name] = [ast.unparse(bare)], {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            put(node.name, node)
            if isinstance(node, ast.ClassDef):
                # a method also depends on what it uses of its object, on how that is made,
                # and on the fields and bases of the class
                rest = [n for n in node.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                frame = f"{node.name}."
                uses[frame] = ([ast.unparse(x) for x in [*node.decorator_list, *node.bases, *rest]],
                               {n.id for x in [*node.decorator_list, *node.bases, *rest]
                                for n in ast.walk(x) if isinstance(n, ast.Name)})
                for name, method in members(node).items():
                    put(frame + name, method)
                    uses[frame + name][1].update(
                        [frame, frame + "__init__"],
                        (frame + n.attr for n in ast.walk(method) if isinstance(n, ast.Attribute)
                         and isinstance(n.value, ast.Name) and n.value.id in ("self", "cls")))
            continue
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
    """[(file now, file before or None)] for the Python files that differ, or for all
    of them without `since`."""
    if not since:
        every = git(top, "ls-files", "-c", "-o", "--exclude-standard", "-z", "--", path)
        return None, wanted([(x, None) for x in sorted(set(every.split("\0")))
                             if os.path.isfile(os.path.join(top, x))])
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
    return base, wanted(found)


def wanted(found):
    """The Python files that are neither tests nor hidden."""
    return [(new, old) for new, old in found if new.endswith(".py")
            and not any(p.startswith(".") or p in ("test", "tests") for p in new.split("/"))
            and not re.match(r"test_|conftest\.py$|.*_test\.py$", os.path.basename(new))]


def home(path, top):
    """(package, module) of a file: the outermost folder in the repository that is a
    package. Folders between it and the file may lack an __init__.py."""
    folder, inner, found = os.path.dirname(path), [os.path.basename(path)[:-3]], (path, "")
    while within(folder, top) and os.path.basename(folder).isidentifier():
        if os.path.isfile(os.path.join(folder, "__init__.py")):
            found = folder, ".".join(inner)
        inner.insert(0, os.path.basename(folder))
        folder = os.path.dirname(folder)
    return found


def changed(top, since, path, only=""):
    """The functions to check, and [(name, why not)] for the rest."""
    base, differ = files(top, since, path)
    found, left = [], []
    for new, old in differ:
        full = os.path.join(top, new)
        try:
            source = read(full)
            now, tree = definitions(source), ast.parse(source)
        except (SyntaxError, UnicodeDecodeError) as exc:
            left.append((f"{new} ({exc})", "not valid Python"))
            continue
        try:
            before = definitions(git(top, "show", f"{base}:{old}") or "") if old else {}
        except (SyntaxError, UnicodeDecodeError):
            before = {}
        package, module = home(full, top)
        root, base_name = os.path.split(package)
        whole = ".".join(x for x in (base_name.removesuffix(".py"), module) if x)
        for name, (node, text) in now.items():
            owner, _, method = name.rpartition(".")
            if isinstance(node, ast.ClassDef) or re.fullmatch(r"__\w+__", method):
                continue
            if only and only not in (name, owner) or name in before and before[name][1] == text:
                continue
            why = (isinstance(node, ast.AsyncFunctionDef) and "async functions"
                   or (method.startswith("_") or owner.startswith("_")) and "private, seen only through what uses them"
                   or not (ast.get_docstring(node) or "").strip() and "without documentation"
                   or os.path.basename(new) == "__init__.py" and "defined in __init__.py"
                   or owner and makes(tree, now[owner][0])[2] and not makeable(root, whole, owner)
                   and "methods of a class built on one from outside the package")
            shown = ".".join(x for x in (os.path.basename(package).removesuffix(".py"), module, name) if x)
            if why:
                left.append((shown, why))
            else:
                _, doc, depends = outline(source, name)
                depends += types(root, whole, name)
                found.append({"package": package, "module": module, "function": name,
                              "name": shown, "text": text,
                              "at": f"{os.path.relpath(full)}:{node.lineno}", "signature": depends, "doc": doc})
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
    halt = STOPPED.search(p.stdout)
    if halt:
        steady = re.sub(r"0x[0-9a-fA-F]+", "0x", re.sub(r"[^\s'\"]*/tmp\w{8}\b", "TMP", halt[1]))
        found.append((key(f["name"], "stopped", steady, f["text"]), "stopped",
                      f"all {said[2]} tests stopped at a database or connection that is not there: {halt[1]}", []))
    elif int(said[2]):
        for what, tests in failures(p.stdout).items():
            steady = re.sub(r"0x[0-9a-fA-F]+", "0x", re.sub(r"[^\s'\"]*/tmp\w{8}\b", "TMP", what))
            found.append((key(f["name"], "disagree", steady, f["text"]), "disagree", what, tests))
    for text in re.findall(r"^\d+ could not make the .+", p.stdout, re.M):
        # the class and the error, not which tests
        found.append((key(f["name"], "unmade", re.sub(r"^\d+ | \([^()]*\)$", "", text), f["text"]),
                      "unmade", text, []))
    for mark, _ in LISTS:
        for text in re.findall(rf"^# {mark}: *(.+)", read(f["tests"]), re.M):
            found.append((key(f["name"], mark, text.strip(), f["tests key"]), mark, text.strip(), []))
    notes = [x for x in p.stdout.splitlines()
             if re.match(r"\d+ (could not run|were skipped)", x) or x.startswith("note: ")
             or WRONG.match(x) and "could not make the" not in x]
    return f, said, notes, found


def main(argv=None):
    ap = argparse.ArgumentParser(prog="secondwitness check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", help="only this file or folder, or FILE.py::FUNCTION "
                                                "(default: the repository)")
    ap.add_argument("--all", action="store_true", help="also what did not change")
    ap.add_argument("--since", default="HEAD", metavar="COMMIT",
                    help="compare with this commit or branch (default: the last commit)")
    ap.add_argument("--list", action="store_true",
                    help="print the functions and the cost, and stop; no model is called")
    ap.add_argument("--model", help="the model that writes the tests; remembered")
    ap.add_argument("--backend", choices=BACKENDS, help="default claude; remembered")
    ap.add_argument("--effort", help="default medium; remembered")
    ap.add_argument("--usage", help="one line every author must know; remembered")
    ap.add_argument("--questions", action="store_true",
                    help="also show what the documentation leaves open")
    ap.add_argument("--saved", action="store_true",
                    help="only run saved tests and never call a model, as on a build server")
    ap.add_argument("--again", action="store_true", help="ask for new tests, even where some are saved")
    ap.add_argument("--most", type=int, default=10, metavar="N",
                    help="stop before the first call if more than N are needed (default 10)")
    ap.add_argument("--unprotected", action="store_true",
                    help="let the tests use the network, start programs and write anywhere")
    ap.add_argument("--jobs", type=int, default=4, help="functions at the same time (default 4)")
    a = ap.parse_args(argv)
    if a.jobs < 1:
        ap.error("--jobs must be at least 1")
    if a.saved and a.again:
        ap.error("--saved runs the tests there are, and --again asks for new ones")

    top = repository()
    path, _, only = (a.path or "").partition("::")
    path = os.path.realpath(path) if path else top
    since = "" if a.all or only else a.since
    if not os.path.exists(path):
        sys.exit(f"there is no {a.path}")
    if path != top and not within(path, top):
        sys.exit(f"{a.path} is not in the repository {top}")
    box = os.path.join(top, FOLDER)
    settings = {"backend": "claude", "effort": "medium", "usage": ""}
    settings |= load(os.path.join(box, "settings.json"), {})
    settings |= {k: getattr(a, k) for k in ("model", "backend", "effort", "usage")
                 if getattr(a, k) is not None}

    found, left = changed(top, since, path, only)
    for f in found:
        if within(box, f["package"]):
            sys.exit(f"the repository is itself the package {f['package']}, so its tests "
                     "cannot be kept outside it. Use witness or scan with a folder elsewhere.")
        f["tests key"] = key(f["name"], f["signature"], f["doc"], settings["usage"])
        f["tests"] = os.path.join(box, "tests", f["name"], f["tests key"] + ".py")
        f["ask"] = a.again or not os.path.isfile(f["tests"])
    if a.saved:
        left += [(f["name"], "no saved tests for the present signature and documentation")
                 for f in found if f["ask"]]
        found = [f for f in found if not f["ask"]]
    asked = sum(f["ask"] for f in found)
    if only and not found and not left:
        sys.exit(f"there is no {only} at the top of {os.path.relpath(path)}")
    print(f"{many(len(found), 'function')} to check"
          + (f", changed since {'the last commit' if since == 'HEAD' else since}" if since else "")
          + f": {many(asked, 'call')} to the model, {len(found) - asked} with saved tests", flush=True)
    if a.list:
        for f in found:
            print(f"  {f['name']}" + ("" if f["ask"] else " (saved tests)"))
    groups = {}
    for name, why in left:
        groups.setdefault(why, []).append(name)
    if groups:
        print("not checked:")
    for why, names in groups.items():
        short = names if a.list or len(names) < 4 else [*names[:2], f"and {len(names) - 2} more"]
        print(f"  {why}: {', '.join(short)}")
    if since and not found and not a.saved:
        print("\nTo check code that did not change: secondwitness check FILE.py --all, or "
              "FILE.py::FUNCTION.\nTo check a whole branch: --since main")
    if a.list or not found:
        return 0
    if asked and not settings.get("model"):
        sys.exit("give --model once, such as --model claude-sonnet-5-6; it is remembered")
    if asked > a.most:
        sys.exit(f"that is {many(asked, 'call')}, more than {a.most}. Give --most {asked} to go on, or a PATH "
                 "to check less.")
    if asked and settings["backend"] != "claude":
        print(f"note: {settings['backend']} keeps its own tools, so it could look the code up. "
              "Only the claude backend turns them off.")
    if not a.saved:
        save(os.path.join(box, "settings.json"), settings)
    with open(os.path.join(box, ".gitignore"), "w") as fh:
        fh.write("last.json\n")

    ask = ["--gaps", "--model", settings.get("model"), "--backend", settings["backend"],
           "--effort", settings["effort"], "--usage", settings["usage"]]
    free = ["--unprotected"] if a.unprotected else []
    jobs = [(f, [*free, *ask, "--keep", f["tests"]] if f["ask"] else [*free, "--tests", f["tests"]])
            for f in found]
    settled = load(os.path.join(box, "settled.json"), {})
    results, nothing = [], {}
    live = sys.stderr.isatty()
    with ThreadPoolExecutor(a.jobs) as pool:
        for n, result in enumerate(pool.map(one, jobs), 1):
            if live:
                print(f"\r{n} of {len(jobs)} done", end="", file=sys.stderr, flush=True)
            if result[1]:
                results.append(result)
            else:
                nothing.setdefault(result[2], []).append(result[0])
    if live:
        print("\r" + " " * 30 + "\r", end="", file=sys.stderr, flush=True)
    return show(results, nothing, settled, box, a.questions)


def show(results, nothing, settled, box, questions):
    """Print what needs a person first, and keep it for settle."""
    last, put, trouble = {}, 0, bool(nothing)
    differ, remarks, asked, mute = [], [], [], 0
    for f, said, notes, points in results:
        fresh = [p for p in points if p[0] not in settled]
        put += len(points) - len(fresh)
        bad = [p for p in fresh if p[1] in ("disagree", "unmade", "stopped")]
        if bad or notes:
            differ.append((f, said, notes, bad))
        for p in fresh:
            {"disagree": [], "unmade": [], "stopped": [], "LOOKS WRONG": remarks, "NOT SETTLED": asked}[p[1]].append((f, p))
            if p[1] != "NOT SETTLED" or questions:
                last[p[0]] = {"function": f["name"], "kind": p[1], "what": p[2].strip()}
    for f, said, _, points in results:
        # settled points do not make an empty result a good one
        if said[1] == said[2] == "0":
            trouble, mute = True, mute + 1
        elif any(p[1] == "stopped" for p in points):
            mute += 1                          # settled or not, no test has passed
    for f, said, notes, bad in differ:
        print(f"\n{f['name']}  ({f['at']})\n  tests: {said[0]}  ({os.path.relpath(f['tests'])})")
        for i, kind, what, tests in bad:
            if kind != "disagree":
                trouble = trouble or kind == "stopped"
                print(f"  [{i}] {what}")
                continue
            trouble = True
            more = f" and {len(tests) - 3} more" if len(tests) > 3 else ""
            print(f"  [{i}] {', '.join(tests[:3])}{more}\n{what}")
        if bad and said[1] == "0" and bad[0][1] == "disagree" and all(
                re.match(r"\s*(?!Assertion)[\w.]+(Error|Exception)\b", p[2]) for p in bad):
            print("  Every test stopped with an error: the code needs something the tests did not set "
                  "up, or it\n  does not work as documented.")
        for note in notes:
            trouble = trouble or "could not run" in note
            print("  " + note)
    for title, points in (("The documentation may be wrong here:", remarks),
                          ("The documentation leaves this open:", asked if questions else [])):
        if points:
            print("\n" + title)
        for f, (i, _, what, _) in points:
            print(f"  [{i}] {f['name']}: {what}")
    for reason, stopped in nothing.items():
        print(f"\nno result for {', '.join(f['name'] for f in stopped)}:\n  {reason}")
        if any(os.path.isfile(f["tests"]) for f in stopped):
            print("  If the saved tests are at fault, --again asks for new ones.")
    save(os.path.join(box, "last.json"), last)
    if results:
        bad = sum(any(p[1] == "disagree" for p in x[3]) for x in differ)
        print(f"\n{len(results) - bad - mute} of {many(len(results), 'function')} agree with their tests"
              + (f", {bad} not" if bad else "")
              + (f", and nothing is known of {mute}" if mute else "")
              + (f". Settled before: {put}" if put else "")
              + (f". Left open by the documentation: {len(asked)} (--questions)"
                 if asked and not questions else ""))
    if last:
        print("Each point is a question: the code, the test or the documentation may be wrong. If it "
              'is\nnot a mistake:  secondwitness settle ID --why "..."  (or a function\'s name)')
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

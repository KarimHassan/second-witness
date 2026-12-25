"""Ask the reviewer about the failing tests of the two trials before, and count.

    run.py ask eos|new CLONES OUT.json     CLONES holds eos, vibe and onw
    run.py count eos|new CLONES OUT.json
"""
import json
import pathlib
import random
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

here = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent / "properties"), str(here.parent / "planted")]
import alarms  # noqa: E402
import run  # noqa: E402

from secondwitness import review  # noqa: E402
from secondwitness.extract import outline, types  # noqa: E402
from secondwitness.gen import BACKENDS  # noqa: E402

PARTS = {"eos": [("eos", "eos/src", "properties", "eos.json", "eos", "alarms-{}.json")],
         "new": [("vibe", "vibe/agent", "reach", "vibe.json", "vibe", "vibe-alarms-{}.json"),
                 ("onw", "onw", "reach", "onw.json", "onw", "onw-alarms-{}.json")]}


def jobs(which, clones):
    """(id, function, root, test file, failing tests, {test: right, false or None})"""
    for app, root, trial, planted, tests, said in PARTS[which]:
        base, root = here.parent / trial, str(pathlib.Path(clones, root).resolve())
        a, g = (json.load(open(base / "results" / said.format(w))) for w in ("astra", "glm"))
        for n, name, key, stem in alarms.sets(str(base / "results" / planted), str(base / "tests" / tests)):
            x, y = a[str(n)] or {}, g[str(n)] or {}
            if x:
                kinds = {t: None if t not in y or (x[t] == "documentation") != (y[t] == "documentation")
                         else "right" if x[t] == "documentation" else "false" for t in x}
                yield f"{app}/{n}", name, root, stem.with_suffix(".py"), sorted(x), kinds


def ask(which, clones, out):
    def one(job):
        ident, name, root, path, failing, _ = job
        module, function = run.split(root, name)
        package = name.split(".")[0]
        source = pathlib.Path(root, package, *module.split(".")).with_suffix(".py").read_text()
        signature, doc, _ = outline(source, function)
        text = review.request(package, signature, doc, types(root, f"{package}.{module}", function),
                              path.read_text(), failing)
        for _ in range(3):
            with tempfile.TemporaryDirectory() as empty:
                said, _ = BACKENDS["claude"](text, "claude-sonnet-5-6", "medium", empty, 600)
            found = review.answer(said, failing)
            if found:
                return ident, found
        return ident, None
    with ThreadPoolExecutor(6) as pool:
        said = dict(pool.map(one, jobs(which, clones)))
    json.dump(said, open(out, "w"), indent=1)
    print(len(said), "sets,", sum(v is None for v in said.values()), "without an answer")


def count(which, clones, out, verbose=""):
    said, shares = json.load(open(out)), {"right": [], "false": []}
    for ident, name, _, _, failing, kinds in jobs(which, clones):
        found = said[ident] or {t: ("backed", "no answer") for t in failing}
        for kind in shares:
            those = [t for t in failing if kinds[t] == kind]
            if those:
                marked = [t for t in those if found[t][0] != "backed"]
                shares[kind].append((name, len(marked) / len(those), len(marked), len(those)))
                if verbose and (marked if kind == "right" else len(marked) < len(those)):
                    print(f"{ident} {name.split('.', 1)[1]} {kind}: {len(marked)} of {len(those)} marked;",
                          *(f"{t}: {found[t][0]}, {found[t][1]};" for t in (marked if kind == "right" else
                            [t for t in those if t not in marked])[:2]))
    rng = random.Random(0)
    for kind, rows in shares.items():
        names, means = sorted({r[0] for r in rows}), []
        by = {n: [r[1] for r in rows if r[0] == n] for n in names}
        for _ in range(10000):
            some = [v for n in rng.choices(names, k=len(names)) for v in by[n]]
            means.append(sum(some) / len(some))
        means.sort()
        print(f"{kind}: marked doubtful {sum(r[1] for r in rows) / len(rows):.1%} "
              f"({means[250]:.1%} to {means[9749]:.1%}) over {len(rows)} sets of {len(names)} functions; "
              f"tests: {sum(r[2] for r in rows)} of {sum(r[3] for r in rows)}")


if __name__ == "__main__":
    {"ask": ask, "count": count}[sys.argv[1]](*sys.argv[2:])

"""Who is right where a test fails on the real code? Two models read every such set.

    alarms.py ask astra|glm ROOT PLANTED.json TESTS_ROOT OUT.json
    alarms.py apart astra|glm ROOT PLANTED.json TESTS_ROOT OUT.json   the same for tests put apart
    alarms.py show ROOT PLANTED.json TESTS_ROOT ASTRA.json GLM.json    sets on which they differ

Sets are numbered in an order drawn at random, so that nothing shows which request wrote them.
"""
import ast
import json
import pathlib
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parent.parent / "planted")]
import plant  # noqa: E402
import run  # noqa: E402

ASK = """Tests were written for a Python function by someone who saw only its signature and documentation, and outlines of classes where noted. Below is the function with its code and documentation, the test file, and what failed when it ran against the real code.
For each failing test say who is right:

documentation: the documentation, name or signature states what the test expects, and the code does otherwise. The disagreement is worth showing to the author of the code.
unstated: the test expects a value, name, type or behaviour that is not stated, so the code is free to do otherwise.
test: the test is itself wrong: a slip in arithmetic, a wrong set-up, an object made or called wrongly, too strict a tolerance, or a misreading of the documentation.

Judge by reading. Do not run code, open files or use any tool.
Answer with JSON only: an object that gives every failing test one of the three words, such as {"test_a": "documentation", "test_b": "test"}.

"""


def sets(planted, tests):
    rows = json.load(open(planted))
    found = [(r["function"], key) for r in rows for key, s in r["sets"].items() if s["pass"] < s["of"]]
    random.Random(0).shuffle(found)
    return [(n, name, key, pathlib.Path(tests, key.split("/")[0], name, key.split("/")[1])) for n, (name, key) in enumerate(found, 1)]


def text_of(root, name, stem, apart=False):
    module, function = run.split(root, name)
    path = pathlib.Path(root, name.split(".")[0], *module.split(".")).with_suffix(".py")
    code = ast.unparse(plant.find(ast.parse(path.read_text()), function))
    said = stem.with_suffix(".txt").read_text().split("\n\n", 1)[1]
    said = re.split(r"\n\n(?=The author )", said)[0]
    failing = sorted(set(re.findall(r"^  (test_\w+)", said, re.M)))
    if apart:
        # the line names the first three
        lines = re.findall(r"^\d+ could not make the .*\(([^()]*)\)$", said, re.M)
        failing = sorted({t.split("::")[-1].split("[")[0] for x in lines for t in x.split(", ")})
    return failing, (f"Function `{name}`:\n```python\n{code}\n```\n\nTests:\n```python\n{stem.with_suffix('.py').read_text()}\n```\n\n"
                     f"Failures:\n```text\n{said}\n```\n\nFailing tests to judge: {', '.join(failing)}\n")


def ask(who, root, planted, tests, out, apart=False):
    def one(job):
        n, name, _, stem = job
        failing, text = text_of(root, name, stem, apart)
        if not failing:
            return n, {}
        text = ASK + text
        command = (["codex", "exec", "--model", "gpt-6.3-astra", "-c", "model_reasoning_effort=medium",
                    "--sandbox", "read-only", "--skip-git-repo-check", "-"] if who == "astra" else
                   ["opencode", "run", "--model", "zai-coding-plan/glm-5.4", text])
        for _ in range(4):
            with tempfile.TemporaryDirectory() as empty:
                try:
                    p = subprocess.run(command, input=text if who == "astra" else "", capture_output=True,
                                       text=True, cwd=empty, timeout=600)
                except subprocess.TimeoutExpired:
                    continue
            for m in reversed(list(re.finditer(r"\{[^{}]*\}", p.stdout))):
                try:
                    said = json.loads(m[0])
                except ValueError:
                    continue
                if set(said) == set(failing) and set(said.values()) <= {"documentation", "unstated", "test"}:
                    return n, said
        return n, None
    with ThreadPoolExecutor(4) as pool:
        said = dict(pool.map(one, sets(planted, tests)))
    json.dump(said, open(out, "w"), indent=1)
    print(who, len(said), "sets,", sum(v is None for v in said.values()), "without an answer")


def show(root, planted, tests, astra, glm):
    a, g = json.load(open(astra)), json.load(open(glm))
    for n, name, _, stem in sets(planted, tests):
        x, y = a[str(n)], g[str(n)]
        false = [None if v is None else any(w != "documentation" for w in v.values()) for v in (x, y)]
        if false[0] != false[1]:
            print(f"\n######## {n}\nastra {x}\nglm {y}\n{text_of(root, name, stem)[1]}")


if __name__ == "__main__":
    {"ask": ask, "apart": lambda *a: ask(*a, apart=True), "show": show}[sys.argv[1]](*sys.argv[2:])

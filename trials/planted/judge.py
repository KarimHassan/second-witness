"""Ask two models which planted changes break the documentation.

    python trials/planted/judge.py astra|glm ROOT PLANTED.json OUT.json

They get the code, the documentation and the change, and not whether a test noticed.
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from plant import find
import ast

ASK = """Below are Python functions with their documentation. For each there is a list of changes; each change alters one line of the code, alone.
Say for each change which of these is true:

breaks: for some ordinary input the changed code does something that contradicts what the documentation, the name and the signature state, so a reader of these alone could tell that the result is wrong.
unsaid: the result changes for some input, but nothing that is stated says which result is right.
nothing: no input a caller can give changes the result.

Judge by reading. Do not run code, open files or use any tool.
Answer with JSON only: an object that gives every change id one of the three words, such as {"1.1": "breaks", "1.2": "unsaid"}.

"""
who, root, planted, out = sys.argv[1:]
rows = [r for r in json.load(open(planted)) if r["pass"] and r["mistakes"]]


def code(name):
    parts = name.split(".")
    for n in range(len(parts) - 1, 0, -1):
        path = pathlib.Path(root, *parts[:n]).with_suffix(".py")
        if path.is_file():
            return ast.unparse(find(ast.parse(path.read_text()), ".".join(parts[n:])))


def ask(some):
    text, ids = ASK, set()
    for n, r in some:
        text += f"\n### {n}. {r['function']}\n```python\n{code(r['function'])}\n```\n"
        for k, m in enumerate(r["mistakes"], 1):
            ids.add(f"{n}.{k}")
            text += f"{n}.{k}: `{(m['before'] or ['?'])[0]}` becomes `{(m['after'] or ['?'])[0]}`\n"
    command = (["codex", "exec", "--model", "gpt-6.3-astra", "-c", "model_reasoning_effort=medium",
                "--sandbox", "read-only", "--skip-git-repo-check", "-"] if who == "astra" else
               ["opencode", "run", "--model", "zai-coding-plan/glm-5.4", text])
    for _ in range(3):
        with tempfile.TemporaryDirectory() as empty:
            try:
                p = subprocess.run(command, input=text if who == "astra" else "", capture_output=True,
                                   text=True, cwd=empty, timeout=900)
            except subprocess.TimeoutExpired:
                continue
        for m in reversed(list(re.finditer(r"\{[^{}]*\}", p.stdout))):
            try:
                said = json.loads(m[0])
            except ValueError:
                continue
            if set(said) == ids and set(said.values()) <= {"breaks", "unsaid", "nothing"}:
                return said
    sys.exit(f"{who}: no usable answer")


jobs = list(enumerate(rows, 1))
said = {}
with ThreadPoolExecutor(3) as pool:
    for part in pool.map(ask, [jobs[i:i + 8] for i in range(0, len(jobs), 8)]):
        said |= part
json.dump({r["function"]: [said[f"{n}.{k}"] for k in range(1, len(r["mistakes"]) + 1)] for n, r in jobs},
          open(out, "w"), indent=1)
print(who, {w: list(said.values()).count(w) for w in ("breaks", "unsaid", "nothing")})

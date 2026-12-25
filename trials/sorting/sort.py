"""Sort the remarks of one library with one model.

    python trials/sorting/sort.py astra|glm|sonnet pyet|scores
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).parent
ASK = """Below are remarks about the documentation of functions in one Python library, one per line: id | function | remark. Each says that something is stated wrongly.
Sort each remark into one of two kinds. Suppose the remark is right.

number: someone who follows the documentation as it stands would compute, pass in or read off a different number, or cannot tell which number is meant. A formula, a constant, a sign, a default, the meaning of a value, what happens to missing values. A unit that is wrong or missing belongs here, even if the right one is easy to guess, and so does a term or an option that the result depends on and that is not explained.
wording: no number changes, whoever reads it. A name, a citation, a spelling, a type, a missing sentence about something that does not change the result.

If a remark makes several points, one that changes a number is enough for "number". When in doubt, choose "number".
Judge by reading. Do not run code, open files or use any tool.
Answer with JSON only: an object that gives every id its kind, such as {"001": "number", "002": "wording"}.

"""
COMMANDS = {
    "astra": ["codex", "exec", "--model", "gpt-6.3-astra", "-c", "model_reasoning_effort=medium",
              "--sandbox", "read-only", "--skip-git-repo-check", "-"],
    "glm": ["opencode", "run", "--model", "zai-coding-plan/glm-5.4"],
    "sonnet": ["claude", "-p", "--model", "claude-sonnet-5-6", "--tools", "", "--setting-sources", "",
               "--strict-mcp-config", "--no-session-persistence"]}

who, library = sys.argv[1:]
rows = json.load(open(HERE.parent / "across" / "remarks.json"))[library + "-wrong"]
text = ASK + "\n".join(f"{r['id']} | {r['function']} | {r['text']}" for r in rows)
command = COMMANDS[who] + ([text] if who == "glm" else [])
with tempfile.TemporaryDirectory() as empty:
    p = subprocess.run(command, input="" if who == "glm" else text, capture_output=True,
                       text=True, cwd=empty, timeout=900)
kinds = {}
for m in re.finditer(r"\{[^{}]*\}", p.stdout):
    try:
        kinds = json.loads(m[0])
    except ValueError:
        pass
if set(kinds) != {r["id"] for r in rows} or not set(kinds.values()) <= {"number", "wording"}:
    sys.exit(f"{who} {library}: unusable answer\n{(p.stdout + p.stderr)[-600:]}")
(HERE / f"{who}-{library}.json").write_text(json.dumps(kinds, indent=0) + "\n")
print(who, library, sum(v == "wording" for v in kinds.values()), "wording of", len(kinds))

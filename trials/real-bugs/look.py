"""The two ways of looking at each function, twice each, on the code before the correction.

    look.py REPOS_FOLDER CHOSEN.json RESULTS tool|review
"""
import json
import os
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from choose import home_of  # noqa: E402
from models import last_json  # noqa: E402

MODEL = "claude-sonnet-5-6"
ASK = (here / "review-request.txt").read_text()


def label(row):
    return f"{row['repo'].split('/')[1]}-{row['commit'][:8]}"


def module_of(row):
    inside = row["path"][len(row["where"]) + 1 if row["where"] else 0:]
    parts = inside.removesuffix(".py").split("/")
    return ".".join(parts[1:])


def package_path(row, root):
    path = root / row["where"] / row["package"]
    return path if path.is_dir() else path.with_suffix(".py")


def tool(folder, row, stem, tests=None, which="before"):
    home = home_of(folder, row)
    root = home / "w" / f"{row['commit'][:10]}-{which}"
    how = ["--tests", str(tests)] if tests else ["--model", MODEL, "--gaps", "--keep", str(stem.with_suffix(".py"))]
    p = subprocess.run([str(home / "venv/bin/python"), "-m", "secondwitness", "witness", str(package_path(row, root)),
                        module_of(row), row["function"], *how], capture_output=True, text=True, cwd="/",
                       stdin=subprocess.DEVNULL)
    return p.stdout + p.stderr


def review(folder, row, stem):
    root = home_of(folder, row) / "w" / f"{row['commit'][:10]}-before"
    p = subprocess.run(["claude", "-p", "--model", MODEL, "--effort", "medium", "--restricted", "--strict-mcp-config",
                        "--tools", "Read,Grep,Glob", "--no-session-persistence", "--output-format", "stream-json", "--verbose"],
                       input=ASK.format(name=row["function"], file=row["path"]), capture_output=True, text=True, cwd=root,
                       timeout=1800)
    lines = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
    end = next((x for x in lines if x.get("type") == "result"), {})
    files = [str(c.get("input")) for x in lines if x.get("type") == "assistant"
             for c in x["message"]["content"] if c.get("type") == "tool_use"]
    found = last_json(end.get("result") or "", "[")
    if end.get("is_error") or not isinstance(found, list) or any(not isinstance(x, dict) for x in found):
        # a list inside the last object is not the answer
        m = re.search(r"```(?:json)?\s*(\[.*\])\s*```\s*$", end.get("result") or "", re.S)
        found = json.loads(m[1]) if m else None
    return json.dumps({"found": found, "text": end.get("result"), "cost": end.get("total_cost_usd"), "looked": files}, indent=1)


def one(job):
    folder, row, results, way, n = job
    stem = pathlib.Path(results, way, label(row), str(n))
    done = stem.with_suffix(".txt" if way == "tool" else ".json")
    if done.exists() and (re.search(r"^\d+ agree", done.read_text(), re.M) if way == "tool"
                          else json.loads(done.read_text())["found"] is not None):
        return
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        said = (tool if way == "tool" else review)(folder, row, stem)
    except Exception as exc:
        print("FAILED", label(row), n, repr(exc)[:200], flush=True)
        return
    done.write_text(said)
    print(way, label(row), n, (said.splitlines() or [""])[0][:90] if way == "tool" else
          len(json.loads(said)["found"] or []), flush=True)


if __name__ == "__main__":
    folder, chosen, results, way = sys.argv[1:]
    folder, results = str(pathlib.Path(folder).resolve()), str(pathlib.Path(results).resolve())
    rows = json.load(open(chosen))
    with ThreadPoolExecutor(int(os.environ.get("RB_JOBS", "6"))) as pool:
        list(pool.map(one, [(folder, r, results, way, n) for n in (1, 2) for r in rows]))

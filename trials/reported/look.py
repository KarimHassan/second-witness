"""Two reviews of each function in faults.json, in the code as it was when it was reported.

    look.py FOLDER_OF_PROJECTS RESULTS
"""
import json
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "real-bugs"))
from models import last_json  # noqa: E402

ASK = (here.parent / "real-bugs" / "review-request.txt").read_text()


def one(job):
    folder, results, row, n = job
    out = pathlib.Path(results, f"{row['function']}-{n}.json")
    if out.exists():
        return
    p = subprocess.run(["claude", "-p", "--model", "claude-sonnet-5-6", "--effort", "medium", "--restricted", "--strict-mcp-config",
                        "--tools", "Read,Grep,Glob", "--no-session-persistence", "--output-format", "stream-json", "--verbose"],
                       input=ASK.format(name=row["function"], file=row["file"]), capture_output=True, text=True,
                       cwd=pathlib.Path(folder, row["project"]), timeout=1800)
    lines = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
    end = next((x for x in lines if x.get("type") == "result"), {})
    text = end.get("result") or ""
    found = last_json(text, "[")
    if not isinstance(found, list) or any(not isinstance(x, dict) for x in found):
        m = re.search(r"(\[\s*\{.*\}\s*\])\s*(?:```)?\s*$", text, re.S)
        found = json.loads(m[1]) if m else None
    if end.get("is_error") or found is None:
        print("FAILED", row["function"], n, text[:150], p.stderr[:150], flush=True)
        return
    looked = [str(c["input"]) for x in lines if x.get("type") == "assistant"
              for c in x["message"]["content"] if c.get("type") == "tool_use"]
    out.write_text(json.dumps({"found": found, "cost": end.get("total_cost_usd"), "looked": looked}, indent=1))
    print(row["function"], n, len(found), flush=True)


if __name__ == "__main__":
    folder, results = (str(pathlib.Path(x).resolve()) for x in sys.argv[1:])
    rows = json.loads((here / "faults.json").read_text())
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, [(folder, results, r, n) for n in (1, 2) for r in rows]))

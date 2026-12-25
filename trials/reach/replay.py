"""Which failing tests of trial properties are now put apart?

    replay.py EOS_SRC     the folder that holds akkudoktoreos at 18ebeab
"""
import json
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

T = pathlib.Path(__file__).resolve().parent.parent / "properties"
sys.path.insert(0, str(T))
from alarms import sets  # noqa: E402
import run  # noqa: E402

root = str(pathlib.Path(sys.argv[1]).resolve())
astra, glm = (json.load(open(T / "results" / f"alarms-{w}.json")) for w in ("astra", "glm"))


def one(job):
    n, name, key, stem = job
    module, function = run.split(root, name)
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "secondwitness", "witness", f"{root}/akkudoktoreos", module,
                        function, "--tests", str(stem.with_suffix(".py"))], capture_output=True, text=True)
    said = p.stdout.split("\n\nThe author ")[0]
    return job, set(re.findall(r"^  (test_\w+)", said, re.M)), "could not make the" in said


counts = {}
with ThreadPoolExecutor(4) as pool:
    for (n, name, key, _), left, apart in pool.map(one, sets(str(T / "results" / "eos.json"), str(T / "tests" / "eos"))):
        a, g = astra[str(n)], glm[str(n)] or astra[str(n)]
        gone = set(a) - left
        c = counts.setdefault(key.split("/")[0], [0, 0])
        c[0] += any(v != "documentation" for v in a.values())
        c[1] += any(v != "documentation" for t, v in a.items() if t in left)
        wrong = [t for t in gone if "documentation" in (a[t], g.get(t))]
        if apart or gone:
            print(key, name.split(".", 1)[1], f"{len(gone)} of {len(a)} put apart", f"WRONGLY {wrong}" if wrong else "")
print("sets with a false alarm by Astra's reading, before and after:", counts)

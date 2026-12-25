"""python trials/planted/count.py FOLDER   counts for drawn and known; -v lists what was missed"""
import json
import pathlib
import sys

here = pathlib.Path(sys.argv[1])
for name in ("drawn", "known"):
    rows = json.load(open(here / f"{name}.json"))
    astra, glm = (json.load(open(here / f"{name}-{w}.json")) for w in ("astra", "glm"))
    found = [(r, m, a, g) for r in rows if r["pass"] and r["mistakes"]
             for m, a, g in zip(r["mistakes"], astra[r["function"]], glm[r["function"]])]
    print(f"\n{name}: {sum(bool(r['pass']) for r in rows)} of {len(rows)} functions can be checked, "
          f"{len(found)} mistakes, {sum(m['caught'] for _, m, _, _ in found)} caught")
    print(f"  the two readers agree on {sum(a == g for *_, a, g in found)}")
    for title, test in (("both say breaks", lambda a, g: a == g == "breaks"),
                        ("one says breaks", lambda a, g: (a == "breaks") != (g == "breaks")),
                        ("neither", lambda a, g: "breaks" not in (a, g))):
        some = [m for _, m, a, g in found if test(a, g)]
        n = sum(m["caught"] for m in some)
        print(f"  {title}: {n} of {len(some)} caught" + (f" ({n / len(some):.0%})" if some else ""))
    if "-v" in sys.argv:
        for r, m, a, g in found:
            if a == g == "breaks" and not m["caught"]:
                print(f"    {r['function'].removeprefix('freqtrade.')}:{m['line']} {m['before']} -> {m['after']}")

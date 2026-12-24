"""Put together what several runs said about the same point.

Two remarks are taken as one point when enough of their words match, rare words
counting more. A point holds at most one remark from each run. No model is used.
How well this works on labelled remarks is measured in trials/repeats.
"""

import itertools
import math
import re
from collections import Counter

ALIKE = 0.15
COMMON = set(
    "the a an is are be as of to in for and or i would expect expected because it its "
    "with that this but not should which since by on at from so than both where stated "
    "given says said described documented one no value values".split())


def words(text):
    return {w for w in re.findall(r"[a-z_0-9.]+", text.lower().replace("-", " "))
            if w.strip(".") and w not in COMMON}


def points(remarks):
    """[(run, text)] -> lists of the same pairs, the most often named first."""
    sets = [words(text) for _, text in remarks]
    seen = Counter(w for s in sets for w in s)

    def weight(some):
        return sum(math.log(1 + len(sets) / seen[w]) for w in sorted(some))

    alike = {(i, j): weight(sets[i] & sets[j]) / (weight(sets[i] | sets[j]) or 1)
             for i, j in itertools.combinations(range(len(sets)), 2)}
    groups = [[i] for i in range(len(sets))]
    while True:
        best = None
        for a, b in itertools.combinations(range(len(groups)), 2):
            if {remarks[i][0] for i in groups[a]} & {remarks[i][0] for i in groups[b]}:
                continue
            pairs = [alike[min(i, j), max(i, j)] for i in groups[a] for j in groups[b]]
            mean = sum(pairs) / len(pairs)
            if mean >= ALIKE and (best is None or mean > best[0]):
                best = mean, a, b
        if best is None:
            break
        groups[best[1]] += groups.pop(best[2])
    groups = [sorted(g) for g in groups]
    return [[remarks[i] for i in g] for g in sorted(groups, key=lambda g: (-len(g), g[0]))]

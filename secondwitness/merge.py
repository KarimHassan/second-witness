"""Put together what several runs said about the same point.

Two remarks are taken as one point when enough of their words match, rare words
counting more. A point holds at most one remark from each run. No model is used.
How well this works on labelled remarks is measured in trials/repeats.
"""

import heapq
import math
import re
from collections import Counter

ALIKE = 0.15
# for remarks on different functions, which share more words by nature; set by reading
# the pyet scan (trials/scan-pyet), not measured on labelled remarks
ALIKE_ACROSS = 0.25
COMMON = set(
    "the a an is are be as of to in for and or i would expect expected because it its "
    "with that this but not should which since by on at from so than both where stated "
    "given says said described documented one no value values".split())


def words(text):
    return {w for w in re.findall(r"[a-z_0-9.]+", text.lower().replace("-", " "))
            if w.strip(".") and w not in COMMON}


def points(remarks, enough=ALIKE):
    """[(run, text)] -> lists of the same pairs, the most often named first."""
    sets = [words(text) for _, text in remarks]
    seen = Counter(w for s in sets for w in s)

    def weight(some):
        return sum(math.log(1 + len(sets) / seen[w]) for w in sorted(some))

    holds = {}                    # word -> the remarks before this one that have it
    total = [{} for _ in sets]    # total[a][b]: likeness summed over pairs of a and b
    for j, s in enumerate(sets):
        for i in sorted({i for w in s for i in holds.get(w, ())}):
            total[i][j] = total[j][i] = weight(sets[i] & s) / (weight(sets[i] | s) or 1)
        for w in s:
            holds.setdefault(w, []).append(j)
    # join the two groups that are most alike on average, until none are alike enough
    groups = {i: [i] for i in range(len(sets))}
    runs = {i: {run} for i, (run, _) in enumerate(remarks)}
    queue = []

    def offer(a, b):
        mean = total[a][b] / (len(groups[a]) * len(groups[b]))
        if mean >= enough and not runs[a] & runs[b]:
            heapq.heappush(queue, (-mean, a, b, len(groups[a]), len(groups[b])))

    for a in groups:
        for b in total[a]:
            if a < b:
                offer(a, b)
    while queue:
        _, a, b, size_a, size_b = heapq.heappop(queue)
        if (len(groups.get(a, ())), len(groups.get(b, ()))) != (size_a, size_b):
            continue              # one of the two has grown or gone since
        groups[a] += groups.pop(b)
        runs[a] |= runs.pop(b)
        for c, likeness in total[b].items():
            del total[c][b]
            if c != a:
                total[a][c] = total[c][a] = total[a].get(c, 0) + likeness
        for c in total[a]:
            offer(min(a, c), max(a, c))
    groups = [sorted(g) for g in groups.values()]
    return [[remarks[i] for i in g] for g in sorted(groups, key=lambda g: (-len(g), g[0]))]

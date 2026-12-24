# Trial: a third list for wording

In [the last trial](../gaps-20/README.md) the list "looks wrong" mixed suspicions that
matter to a number with remarks about wording. The new version asks for a third list,
for slips that mislead no calculation, printed last.

This file was committed before any run. Results are added below.

## Rules, fixed in advance

- **Old** is version 0.3.0 from PyPI. **New** is the version in this commit. Same model
  (`claude-sonnet-5-6`), `--gaps`, **three runs of each on each function**, 150 in all.
  A run that fails for a technical reason is repeated once.
- **15 new functions** (`drawn.txt`), 5 each from pvlib 0.16.2, fluids 1.3.1 and ht 1.2.0,
  drawn by `draw.py` with a fixed seed, leaving out functions used before.
- **10 known cases** (`known.txt`), each with one point that matters to a number. Nine are
  confirmed. The tenth, `turbulent_Gowen_Smith`, is not; one old run named it and one
  newer run did not. These cases shaped the wording, so they are a safety check only.
- Every line under "looks wrong" and "wording", from both versions, is sorted into
  "matters to a number" or "wording only" by two AI models that are not told the version
  or the list. Where they differ, the line is counted as mattering to a number.
- Two AI models mark, in the same way, which runs on the known cases name the known point.
- **Keep the new version** only if, over all runs, a smaller share of its "looks wrong"
  lines is wording, and it names the known point in "looks wrong" in at most one run
  fewer than the old one, out of 30.
- Also reported: how often a point named in one run comes back in the other two. The
  lines that matter to a number on the 15 new functions are checked against sources.

---

# Results, 24 December 2026

150 runs, none repeated. **The second condition was not met, so the new version is not
kept.** The code went back to 0.3.0.

| | Old | New |
|---|---|---|
| "looks wrong" lines, all 25 functions | 133 | 84 |
| ... of them wording only | 35 (26%) | 1 (1%) |
| **known point named in "looks wrong", of 30 runs** | **29** | **25** |

The rule allowed 28. The two sorters agreed on 289 of 295 lines and on all 60 known runs.

What the new version lost:

- `huld`, all three runs. It saw that `G' < 20 W/m^2` has the wrong symbol or value, and
  filed it under wording, because it could tell what was meant.
- `Nu_Yamagata`, one run. The constant was not mentioned at all. That may be chance.

So "misleads no calculation" was the wrong test to give the model: it answers for a
reader who already knows. `turbulent_Gowen_Smith` was named in 2 of 3 runs by both
versions, so its absence in the last trial says nothing about either version.

## On the 15 new functions

Each distinct point was checked by one AI model, then by a second that tried to refute it.

| "looks wrong" lines | Old | New |
|---|---|---|
| real, touching a number or formula | 31 | 31 |
| real, wording only | 12 | 1 |
| false | 19 | 10 |
| open | 3 | 0 |

Here the new version lost nothing and dropped much of the noise, which is why the idea
gets [one more try](../wording-25/README.md) with a stricter definition.

**A single run is not enough.** Of the 30 distinct points the old version named, 13 came
back in all three runs, 7 in two and 10 in only one.

Two calls that the documentation allows crash, and both were rerun by hand:

- `ht.hx.NTU_from_P_basic(0.5, 1, 'counterflow')` raises `ZeroDivisionError`. The answer
  is 1. Every one of the six runs caught it.
- `pvlib.iam.convert('physical', ..., 'physical')` raises `UnboundLocalError`.
  (Added 25 December: pvlib's own tests say in a comment that this pair is not handled,
  so its authors know. The docstring does not say it.)

A third point, that `API520_A_g` ignores `Kb` for balanced valves in sub-critical flow,
rests on secondary sources only. In `Nu_plate_Martin` the tests for `variant='VDI'`
disagreed with the code; the checkers traced this to a coefficient the tests used from
memory (0.28, where the code has 0.18) and found the code supported by a secondary source.
The VDI chapter was not opened.

Nothing here has been checked by a person, and nothing has been reported to the
libraries. Everything printed is in `runs/`, the labels and sources in `verdicts.json`.

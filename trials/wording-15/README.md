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

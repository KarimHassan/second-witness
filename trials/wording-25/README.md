# Trial: the wording list, second try

[The first try](../wording-15/README.md) moved a wrong unit in a formula into the wording
list. The new version says that anything about an equation, a number, a unit, a symbol or
a range belongs in "looks wrong", even if the meaning can be guessed, and keeps the
wording list for language only.

This file was committed before any run. Results are added below. **This is the last try
at this idea:** if it fails, version 0.3.0 stays as it is.

## Rules, fixed in advance

- **Old** is version 0.3.0 from PyPI. **New** is the version in this commit. Same model
  (`claude-sonnet-5-6`), `--gaps`, three runs of each on each function, 150 in all. A
  run that fails for a technical reason is repeated once.
- **10 new functions** (`drawn.txt`) from pvlib 0.16.2, fluids 1.3.1 and ht 1.2.0, drawn by
  `draw.py` with a fixed seed, leaving out functions used before.
- **15 known cases** (`known.txt`): the ten from the first try and five confirmed in it,
  chosen because both versions named them in all three runs. The first ten shaped the
  wording, `huld` directly, so they are a safety check only.
- Two AI models, not told the version or the list, sort every line under "looks wrong"
  and "wording" into "number" or "wording only", with the same definitions as last time.
  Where they differ, the line counts as "number". They also mark which runs on the known
  cases name the known point; where they differ, it counts as not named.
- **Keep the new version** only if, over all runs, a smaller share of its "looks wrong"
  lines is wording, and it names the known point in "looks wrong" in at most two runs
  fewer than the old one, out of 45.
- Lines about numbers that either version prints on the 10 new functions are checked
  against sources, as before.

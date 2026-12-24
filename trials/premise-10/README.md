# Trial: a claim in our own prompt

The prompt tells the author that the documentation "states the equation it implements
and cites the paper it comes from". That is not true of every function, and the author
then lists the missing citation under "looks wrong". Such remarks came up in every trial
so far. The new version drops the claim when `--gaps` is given. Without `--gaps` the prompt
is still the pilot's, word for word.

This file was committed before any run. Results are added below.

## Rules, fixed in advance

- **Old** is version 0.4.0 from PyPI, **new** is this commit. `claude-sonnet-5-6`, `--gaps`,
  three runs of each on 10 functions (`functions.txt`), 60 in all. A run that fails for a
  technical reason is repeated once.
- Four functions cite no source; the old version complained about that for each of
  them before. Six are known cases with a confirmed point, listed in
  `../wording-25/known.txt`. `combine_loss_factors` counts as a known case too.
- **Keep the new version** only if it prints fewer remarks about the missing citation
  under "looks wrong" on the four functions, names the known point in at most one run
  fewer out of 21, and prints no more "looks wrong" lines in total than the old one.
- The lines are few, so they are read and counted by one AI model (Claude), which knows the
  version. All runs are saved, so the count can be repeated.

---

# Results, 25 December 2026

60 runs, none repeated. **All three conditions were met, and the new version is kept.**

| | Old | New |
|---|---|---|
| remarks about the missing citation | 5 | 0 |
| known point named, of 21 runs | 21 | 21 |
| "looks wrong" lines, all 10 functions | 68 | 62 |

The five came from `combine_loss_factors` (3), `complete_irradiance` and `wall_factor`.
`linear_interpolation_extrapolation` drew the remark in an earlier scan, but not here.

The numbers are small, and the functions were chosen because they had shown the fault, so
this says that the fault is gone and not that the tool finds more. One AI model that
knew the version did the counting. Everything printed is in `runs/`.

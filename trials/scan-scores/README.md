# Third scan of a library: scores 2.8.0

25 December 2026. The command, with version 0.5.2 of this tool:

```bash
secondwitness scan PATH/TO/scores --all --match ".. math" --model claude-sonnet-5-6 \
    --usage "Inputs are xarray.DataArray with named dimensions, except in scores.pandas, which takes pandas.Series."
```

It took the 34 functions whose documentation states an equation, three runs each. The
library was picked because it was new here, and because its contributing guide says how
AI may take part: by opening an issue, not a pull request. [report.md](report.md) is what
the command wrote, and `runs/` holds the tests.

The points below were checked by Claude, an AI model, and no person. Each was reproduced
on the development version of 24 December 2026 (676bd8e), and no earlier report of it was
found. They are reported as [scores#1189](https://github.com/nci/scores/issues/1189).

| Point | How the scan showed it |
|---|---|
| `brier_score_for_ensemble` returns two threshold dimensions when `threshold_dim` is renamed | tests failed in 3 of 3 runs |
| the energy functions crash when a coordinate is renamed through their own arguments | tests failed in 3 of 3 |
| `relative_economic_value_from_rates` does not make the checks it documents | tests failed in 3 of 3 |
| `percent_within_x` ignores `decimals=0` | tests failed in 2 of 3 |
| a liquid water field of zeros changes the latent energy | a test failed in 1 of 3 |
| `risk_matrix_score` uses "lower" and "upper" the other way round from its description | remark in 3 of 3 |
| `interval_score` prints y < q_u for y > q_u; `nse` examples swap the arguments; the energy equations have a wrong symbol and lack 1/g | remarks in 3 of 3 |
| the energy functions need `level` in hPa and do not say so | asked in 3 of 3 |

The error in `interval_score` had been
[reported and corrected](https://github.com/nci/scores/issues/849) in its sister function
`quantile_interval_score`, but not there.

Tests that failed because they passed one dimension name as a string, where the type is an
iterable of names, are not counted as faults. Other points in the report are not checked.

## What it showed about this tool

- `flip_flop_index` was refused as undocumented, because the file defines it several times
  for `typing.overload` and the tool read the first definition. It now reads the last, as
  Python does. The three missing runs were made with that change; the others were not repeated.
- "Said of several functions", set by reading the pyet scan, was tried here for the first
  time. It made six groups of 23 remarks, and none joins two different points. It misses
  many: questions on 25 functions mention missing values, and its two groups on that hold
  eight of them.

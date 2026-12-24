# First scan of a library: windpowerlib 0.2.2

24 December 2026. The command:

```bash
secondwitness scan PATH/TO/windpowerlib --all --match ".. math" --model claude-sonnet-5-6
```

It took the 12 functions whose documentation states an equation, three runs each. All 36
runs gave a result. The library was picked because it had not been used here before.
This shows that the command works on a real library. It is not a measurement.

[report.md](report.md) is what the command wrote, and `runs/` holds the tests. Four
points were then checked by Claude, an AI model, and no person:

| Point | Runs that named it | What the check found |
|---|---|---|
| `smooth_power_curve` states sigma = 0.6 * 0.2 * v | 3 of 3 | The documentation is wrong. Staffell and Pfenninger (2016), Energy 114, eq. 1, page 1228: 0.6 + 0.2 w. The code has the sum. |
| `smooth_power_curve` accepts `numpy.array` | 3 of 3 | Both inputs are documented as Series or array. An array raises `AttributeError`; the code uses `.iloc` and `.index`. |
| `linear_gradient` is chosen with 'temperature_gradient' | 3 of 3 | The documentation is wrong. `ModelChain` takes 'linear_gradient'. |
| `gauss_distribution` returns "Wind speed at hub height" | 3 of 3 | The documentation is wrong. It returns the density. |

No wrong number for an ordinary input was found. The other points in the report are not
checked. The one disagreement in `density.barometric` comes from a constant the test
assumed (101325 Pa, the code has 101330), which the documentation does not give.

The scan also showed a fault in this tool: when the code under test raised an error, the
report named the test and not the error. That is fixed, and `report.md` was written
again from the saved tests with no new model calls.

The four points were reported on 24 December 2026: [windpowerlib#151](https://github.com/wind-python/windpowerlib/issues/151).

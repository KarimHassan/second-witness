# Second scan of a library: pyet 1.5.0

25 December 2026. The command, with version 0.5.0 of this tool:

```bash
secondwitness scan PATH/TO/pyet --all --match ".. math" --model claude-sonnet-5-6 \
    --usage "Series inputs are pandas.Series with a daily DatetimeIndex."
```

It took the 21 functions whose documentation states an equation, three runs each. All 63
runs gave a result. [report.md](report.md) is what the command wrote, and `runs/` holds
the tests. The points below were checked by Claude, an AI model, and no person: one agent
looked for the source and a second tried to refute it.

## Faults that other people had already found

Between October and December 2026 other people reported these faults in pyet 1.5.0, or
proposed fixes. The model that wrote the tests was given only the signature and docstring.
Whether its training data held any of the reports is not known. All of them were named in three of three runs.

| Function | Reported | What the scan said |
|---|---|---|
| `hargreaves` | [#103](https://github.com/pyet-org/pyet/issues/103) | the documented form is about six times too large |
| `jensen_haise`, method 1 | [#98](https://github.com/pyet-org/pyet/issues/98) | the divisor 68 belongs to McGuinness-Bordne. The remedy it gave (100) is not the one adopted (T/40) |
| `hamon`, method 2 | [#100](https://github.com/pyet-org/pyet/issues/100) | 273.3 inside the exponential should be 237.3 |
| `fao_24`, wind | [#101](https://github.com/pyet-org/pyet/issues/101) | the last wind term should be squared |
| `fao_24`, albedo | [#111](https://github.com/pyet-org/pyet/pull/111), open | incoming radiation should not be multiplied by 1 - albedo |
| `kimberly_penman` | [#111](https://github.com/pyet-org/pyet/pull/111), open | wind multiplies the wrong coefficient, and the factor 6.43 is missing |
| `penman` | [#111](https://github.com/pyet-org/pyet/pull/111), open | the wind term is about 2.6 times too small |

This is not a detection rate. It is one library, the faults were not drawn at random, and
the titles of the first four reports had been read before the report was checked against
them. In `kimberly_penman` the coefficient 0.14 for 1.4 was named in all three runs too,
but worded two ways, so the report lists it as two of three and one of three.

## Faults with no earlier report

Rerun on the development version of 20 December 2026 (b6dff66) and reported as
[pyet#112](https://github.com/pyet-org/pyet/issues/112):

- `pm` and `thom_oliver` ignore `r_s=0`, and a float `lai` crashes with `lai_eff=2`.
  Tests failed on both.
- `blaney_criddle` ignores `py` with method 2. Tests failed; the cause was found in the check.
- Printed equations that differ from the code in `hamon` (method 1) and `romanenko`, and
  smaller documentation points in `linacre`, `jensen_haise` and the `kab` argument.
- NaN at exactly 0 °C in `turc`, `haude` and `hamon`, and a crash when `r_s` is a Series.
  The checking agents found these by reading the code. The scan did not.

## What it changed in this tool

In two of the 63 runs the tests called a numpy helper with an argument it does not have,
and the report counted those 21 tests as disagreements. From version 0.5.1 such tests are
listed apart. All 63 saved files were run again with no new model calls: those 21 moved,
and no other count changed. `report.md` is still the one version 0.5.0 wrote.

From version 0.5.2 remarks made of three or more functions are gathered in one place. On
this scan that puts 25 of the 113 remarks shown into five groups; none is left out.

## Points that did not hold

- `romanenko`: k = 4.5 was doubted in three of three runs. It is a published value.
- `pm`: a test expected 5.252 where the code gives 6.024. The test had an arithmetic error.
- `oudin`: tests expected negative values with `clip_zero=False`. The documented equation
  gives zero there.

Left open, because no source that could be opened settles it: the signed latitude in
`linacre`, the division by lambda in `thom_oliver`, the kind of day length in `hamon`
(method 3), and `rhmax` without `rhmin` in `pm_fao56`. Points in the report that are not
mentioned here were not checked.

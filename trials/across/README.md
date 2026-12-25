# Finding the same remark on several functions

25 December 2026. This part was written before any remark was grouped and before any
other method was tried.

`scan` gathers remarks made of three or more functions. In the
[scan of scores](../scan-scores/README.md) the groups were right but many remarks were
missed, such as the question how missing values are treated.

**Material.** The remarks as the reports of [pyet](../scan-pyet/README.md) and
[scores](../scan-scores/README.md) list them, one line per point and function
([remarks.json](remarks.json)). No new tests are written.

**Grouping.** Two different models, GPT-6.3 Astra and GLM-5.4, group each list without
seeing the report or each other. Two remarks belong together when they say or ask the same
thing about different functions. A pair counts as the same if both put it together, as
different if neither does, and is left out if they disagree.

**Measure.** Pairs of remarks on different functions that stand in one shown group, which
has three functions or more: how many are the same (right) and how many different (wrong).

**Rule.** A method is chosen on pyet: the most right pairs among those where at most 5 % of
the counted pairs are wrong. It is then run once on scores. It replaces the present one
only if there it has at least half as many right pairs again as now, and at most 5 %
wrong. No model may be used by the method itself.

The groups that the present method makes on scores had been read before this was written.

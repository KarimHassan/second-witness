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

## The choice, made on pyet before the test on scores

480 settings were tried: the whole remark or its claim alone, how much rare words count,
two likenesses, two ways to compare groups, and the threshold. By the rule the choice is
the whole remark, rare words counting by the square of the present weight, shared words
over all words, the mean of the pairs, threshold 0.10: 86 right and 4 wrong (4.4 %), and 4
disputed. The present method has 58 right and none wrong.

```bash
python trials/across/measure.py pyet
```

## Result: not kept

```bash
python trials/across/measure.py scores full 2 jaccard mean 0.1
```

| On scores | Right pairs | Wrong pairs |
|---|---|---|
| present method | 37 | 0 |
| chosen method | 57 | 12 (17 %) |

It finds more than half as many again, but the limit for wrong pairs was 5 %. So the
present method stays. The other settings were not tried on scores, since picking one there
would use up the test.

Seven of the twelve wrong pairs come from one remark on `multiplicative_bias`, joined to a
group on missing values. Two more join questions about weights, and three join remarks
about the words "absolute error".

The two models agreed less on scores than on pyet. In its list of open questions they
agreed on 149 pairs that belong together and disagreed on 105, most of all on how far the
questions about missing values are one question. No method can score better than that
line is drawn.

What remains true for a reader: a group in the report can be trusted more than its
absence. The same question may stand under other functions as well. `SKILL.md` now tells
the assistant that reads the report to look for them.

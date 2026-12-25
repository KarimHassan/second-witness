# How often does the report list one remark twice?

25 December 2026. Written before any remark was grouped.

In the scan of [pyet](../scan-pyet/README.md) the report listed one point about
`kimberly_penman` twice, because the runs worded it differently. This counts how often
that happens. It uses the saved remarks of the two library scans
([remarks.json](remarks.json): 53 lists, 312 remarks), which played no part in setting
the matching in `secondwitness/merge.py`. No new tests are written.

**Grouping.** Two agents group each list, without seeing the report or each other. Two
remarks make the same point when one correction would settle both. A third agent decides
where the two differ.

**Rule.** A pair is two remarks from different runs in one list.

- If fewer than 10 % of the pairs that make the same point are split by the report,
  nothing is changed.
- Otherwise another way of matching may be tried. It is chosen on
  [wording-15](../wording-15/README.md) only, then run once on these lists and on
  [wording-25](../wording-25/README.md). It is kept only if, on both, split and wrongly
  joined pairs together are fewer than now, and wrongly joined pairs are not more.

## Result

```bash
python trials/splits/measure.py
```

257 pairs make the same point. The report shows 248 of them as one and splits 9 (4 %), in
six lists of 53. One pair is joined wrongly. The report shows 138 points where the groups
([groups.json](groups.json)) have 133.

That is under 10 %, so by the rule nothing is changed. The case that prompted this was
real but rare. A split point still shows, only with a lower count than it deserves, so a
remark marked "2 of 3" next to a similar "1 of 3" is worth reading as one.

The two agents grouped all 53 lists the same way, so the third had nothing to decide. Both
are the same AI model, so their agreement says less than that of two people would.

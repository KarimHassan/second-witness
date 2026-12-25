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

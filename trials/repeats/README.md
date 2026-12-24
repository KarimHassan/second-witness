# Are remarks that come back more often right?

25 December 2026. No new model runs: this uses the labels of
[wording-15](../wording-15/README.md) and [wording-25](../wording-25/README.md) for the
25 functions drawn at random there, three runs each. The question was asked after those
results were known, so read the answer as a pattern to test again.

```bash
python trials/repeats/measure.py
```

| Points under "looks wrong", version 0.3.0 | Real | False | Open |
|---|---|---|---|
| named in all three runs | 19 | 3 | 0 |
| named in two | 3 | 3 | 1 |
| named in one | 7 | 7 | 1 |

"Real" includes slips of wording. The two versions that were not released show the same
order: 15 of 20, 2 of 4, 4 of 11. One-off remarks are still worth keeping, since about
half of them were right.

So `scan` now shows each point once, with the number of runs that named it, and the
repeated ones first. Remarks are matched by the words they share, without a model. The
setting was chosen on wording-15 and then tried once on wording-25:

| Pairs of remarks from different runs | Matched rightly | Put together wrongly | Missed |
|---|---|---|---|
| wording-15 (setting chosen here) | 85 | 1 | 4 |
| wording-25 | 53 | 8 | 0 |

When two points are put together wrongly, the report shows only the first. The saved test
files hold every remark. On the scan of [windpowerlib](../scan-windpowerlib/README.md) the
report went from 356 lines to about 120.

The labels come from AI models, not from a person.

# How many planted mistakes does it catch in an application?

25 December 2026. This part was written before any test of the drawn functions and before any
mistake was planted.

The [trial on freqtrade](../app-freqtrade/README.md) showed what the tool finds. It did not show
what it misses. Here mistakes are put into the same version of freqtrade (`0de5aca47`) by a script, and the tests
are counted that notice.

**Functions.**

- *Drawn*: 40 of the functions and methods that `check --all` lists for the whole application,
  drawn at random with seed 0, leaving out those already tested. Nothing is left out for being hard to test.
  Their tests are written now, once each, by Claude Sonnet 5.6 with version 0.10.0.
- *Known*: the 19 functions of `data/metrics.py`, 7 of `TimeRange` and 10 of `LocalTrade`. Their tests were saved before
  this trial. The request to the author was changed after seeing results on the first 19, though
  never for the sake of catching mistakes. They were picked because they calculate, so they are
  counted apart.

**Mistakes.** `plant.py` changes one place in the body: `<` and `<=`, `>` and `>=`, `==` and
`!=`, `+` and `-`, `*` and `/`, `and` and `or`, `min` and `max`, `True` and `False`, a number made one larger, or a
condition turned round. Not in error messages, log lines or documentation. Up to 4 places for each function, at random with seed 0.

**Caught** means that a test which passes on the real code fails on the changed code, or that
the tests no longer finish or load. Tests that already disagree with the real code do not count.

**Counted.**

1. Of the drawn functions, how many have at least one test that passes on the real code. The rest
   cannot be checked at all.
2. Of the mistakes in functions that can be checked, how many are caught.
3. A change may alter nothing, or something the documentation does not mention. No test written
   from the documentation can be blamed for that. GPT-6.3 Astra and GLM-5.4 separately read the
   documentation and each change, without knowing what was caught, and say whether the changed code
   breaks what is written. The main number is the share caught among the changes that both say do.

**What follows from it.** If fewer than 70 % are caught in 3, the next work is on the request to
the author, with other code to test it on. If fewer than half of the drawn functions can be checked at all in 1, the next work
is on that. The numbers are reported whatever they are.

## Result

```bash
python trials/planted/count.py trials/planted/results -v
```

| | Drawn at random | Known, all calculations |
|---|---|---|
| Functions that can be checked | 37 of 40 | 35 of 36 |
| Mistakes planted | 83 | 116 |
| caught, of all | 50 (60 %) | 69 (59 %) |
| **caught, where both readers say the documentation is broken** | **46 of 52 (88 %)** | **65 of 80 (81 %)** |
| caught, where only one says so | 3 of 11 | 4 of 20 |
| caught, where neither does | 1 of 20 | 0 of 16 |

Both conditions of the rule are met: more than 70 % caught, and more than half of the drawn functions can
be checked. With so few mistakes the 88 % could be anything from 77 to 95 %, and the 81 % from 71 to 88 %
(95 % intervals, which take each mistake as separate although up to four share a function).

The documentation sets the limit. Of the changes that it does not clearly rule out, 8 of 67 were caught.

**What was missed.** Eleven of the 15 misses among the known functions are in ratios such as Calmar and
Sortino, whose formula the documentation does not state. The request tells the author not to
test a formula it only remembers, which removed false alarms in the
[trial before](../app-freqtrade/README.md) and has this price: `calculate_calmar` could be changed to skip its
calculation for every list of trades, and no test noticed. The six misses among the drawn functions are conditions
turned round or joined differently, in branches that no test reached or told apart, and one number.

**What did not go as written.**

- Ten of the drawn functions first failed to load, because the optional parts of freqtrade had not
  been installed. They were installed and those ten were run again.
- One drawn function, `BasePyTorchClassifier.predict`, can be checked by the tool (6 tests pass) but not by
  `plant.py`, since its folder is not a package. It is among the 37, and no mistake was planted in it.
- After the rule was published, `plant.py` was changed once, before any mistake was planted, so that it
  passes over such a folder instead of stopping.
- GLM gave no usable answer on the known functions the first time and was asked again with the same text.

**What it does not show.** One application, one model writing the tests, one set of tests for each
function. The mistakes are small and made by a script. Mistakes that people make can be
harder or easier to see. The two readers judged by reading and saw the original code.
The number is about noticing: a person still has to settle each disagreement.

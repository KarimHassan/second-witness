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

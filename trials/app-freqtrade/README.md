# Using it on an application

25 December 2026. Version 0.6.0 of `check` was used the way a new user would, on an
application instead of a library: [freqtrade](https://github.com/freqtrade/freqtrade) at
`0de5aca47`, and the 19 documented public functions of `freqtrade/data/metrics.py`. The aim was to find
what gets in the way. No rule was written first, and the request was changed after seeing the
results, so the counts below describe this one file and are not a rate.

## What got in the way

| Met | Changed in 0.7.0 |
|---|---|
| All 19 runs failed after 19 calls to the model: the project's own pytest options were applied to our tests | the tests run without the project's options |
| The module was first loaded after the call was paid for | it is imported before any call |
| The reason was lost, and the failure printed 19 times | the error is named once |
| "0 functions" when nothing had changed, and no way to name a file or a function | `FILE.py --all`, `FILE.py::FUNCTION`, and a hint |
| A page of names under "not checked" | the names are shortened |
| 139 lines of result, disagreements among open questions | disagreements first, open questions counted: 59 lines for the same tests |
| 9 remarks were about our request, which spoke of an equation and citations these functions do not have | the request no longer claims them: 0 such remarks |

The last change had a cost at first. The author now recalled formulas for ratios the
documentation only names, and 8 functions disagreed, three of them because of such guesses. The request now
says not to test a formula that is not stated and to list it as open. On the third
set of tests 4 functions disagreed.

## What it found

Read in the code by Claude, not by the authors of freqtrade:

- `calculate_p_value` promises 1.0 when all trades have the same profit. It tests
  `returns.std() == 0`, which rounding defeats, and then returns a value near 0: strong
  evidence where the documentation promises none.
- `calculate_underwater` is documented to return a tuple of five values and returns a DataFrame.
- `combined_dataframes_with_rel_mean` is documented to return a column per pair. It returns
  `mean`, `rel_mean` and `count`.
- `create_cum_profit` sets the first row to 0, so a trade closed in the first candle is
  missing there. The code does so on purpose; the documentation does not say it.

None of this was reported: the project does not accept issues written by an AI.

The two mistakes put into pyet for 0.6.0 were tried again with the new request. Both functions
were flagged. For `daylight_hours` the tests stopped at the return type, an array where a Series
is documented, so the halved hours themselves were not shown.

## Methods, with 0.8.0

Methods were added the same day and tried on `TimeRange` (7) and ten methods of `LocalTrade` that
calculate profit, interest and stop prices. Fourteen agreed with their tests. The other three:

- `set_liquidation_price` is documented to assure that `stop_loss` does not pass the liquidation
  price. It does not change `stop_loss`; another property, `stoploss_or_liquidation`, allows for it.
- `timerange_str` leaves out the parts "that are not set". It goes by the dates and not by
  `starttype` and `stoptype`, so the tests, which set a date and gave the type `None`, disagree. A
  matter of what "not set" means.
- `stoploss_reinitialization` needs a database session. All its tests stopped with an error and say
  nothing about it. The result now says so.

These tests are in [methods](methods). The tests above are in [first](first) (0.6.0) and [last](last).

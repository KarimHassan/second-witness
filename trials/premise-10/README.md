# Trial: a claim in our own prompt

The prompt tells the author that the documentation "states the equation it implements
and cites the paper it comes from". That is not true of every function, and the author
then lists the missing citation under "looks wrong". Such remarks came up in every trial
so far. The new version drops the claim when `--gaps` is given. Without `--gaps` the prompt
is still the pilot's, word for word.

This file was committed before any run. Results are added below.

## Rules, fixed in advance

- **Old** is version 0.4.0 from PyPI, **new** is this commit. `claude-sonnet-5-6`, `--gaps`,
  three runs of each on 10 functions (`functions.txt`), 60 in all. A run that fails for a
  technical reason is repeated once.
- Four functions cite no source; the old version complained about that for each of
  them before. Six are known cases with a confirmed point, listed in
  `../wording-25/known.txt`. `combine_loss_factors` counts as a known case too.
- **Keep the new version** only if it prints fewer remarks about the missing citation
  under "looks wrong" on the four functions, names the known point in at most one run
  fewer out of 21, and prints no more "looks wrong" lines in total than the old one.
- The lines are few, so they are read and counted by one AI model (Claude), which knows the
  version. All runs are saved, so the count can be repeated.

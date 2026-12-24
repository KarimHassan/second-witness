# Trial: fewer side questions

In the [first scan](../scan-40/README.md), `--gaps` printed suspected mistakes and side
questions in one list, and the questions were the larger part. The new version prints
two lists: what **looks wrong**, then at most two points that are **not settled**, with
stricter limits on what belongs there.

This file was committed before any function was run. Results are added below.

## Rules, fixed in advance

- **Old** is version 0.2.0. **New** is the version in this commit. Same model
  (`claude-sonnet-5-6`), `--gaps`, one run of each on each function. A run that fails
  for a technical reason is repeated once.
- **20 new functions** (`drawn.txt`): 10 from pvlib 0.16.2, 5 from fluids 1.3.1, 5 from
  ht 1.2.0, drawn by `draw.py` with a fixed seed, leaving out functions used before.
  They measure the noise: lines printed per function, and how many are questions.
- **9 known cases** (`known.txt`): the functions where the old list named a mistake that
  was then confirmed. They check that nothing is lost: is the known mistake still named,
  and in the first list? These cases shaped the new wording, so they are a safety check
  and not evidence that it is better.
- An old line counts as a suspicion if it says something stated looks wrong, and as a
  question otherwise. A new line counts by the list it is in.
- **Keep the new version** only if it prints fewer questions on the 20 and names at
  least as many of the known mistakes as the old one does here.
- New "looks wrong" lines on the 20 are checked against a published source where one
  can be opened: real, false or open. The checking is done by an AI model (Claude).

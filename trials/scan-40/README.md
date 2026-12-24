# Trial: 40 functions drawn at random

**Question.** If the tool goes over a library one function at a time, how many of
its alarms are real mistakes, and how many waste the reader's time?

This file was committed before any function was run. Results are added below.

## Rules, fixed in advance

- 20 functions each from fluids 1.3.1 and ht 1.2.0, drawn by `draw.py` with a fixed
  seed from the public functions whose docstring contains an equation. The list is
  `drawn.txt`. None is replaced after the draw.
- One run each: `secondwitness witness ... --model claude-sonnet-5-6 --gaps`, tool
  version 0.2.0. A run that fails for a technical reason is repeated once.
- An **alarm** is a test that disagrees with the code, or a line under "not settled"
  that says an equation, a constant or an example looks wrong. Alarms about the same
  point count once. The other lines are **questions**: counted, not checked.
- Each alarm is checked against the source the function cites, or another published
  source if that one cannot be opened, and gets one label:
  - **real**: the source shows that the code or the docstring is wrong
  - **false**: it does not, or the test itself is wrong
  - **open**: no source could be reached that settles it
- For real ones: whether the code, the docstring or both are wrong, and whether it
  was already reported.
- Alarms are checked by an AI assistant (Claude). No person has checked them unless
  the text says so.

Mistakes found here are not used in the study in `study/`, because they were found by
the tool that the study tests.

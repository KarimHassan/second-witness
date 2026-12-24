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

---

# Results, 24 December 2026

58 runs, none repeated. **Both conditions were met, so the new version is kept.**

| On the 20 new functions | Old | New |
|---|---|---|
| lines printed | 42 | 24 |
| ... questions | 34 | 6 |
| ... suspicions | 8 | 18 |
| **On the 9 known cases** | | |
| known mistake named | 8 | 9, all in the first list |

The old lines were sorted into questions and suspicions by two AI models that were not
told which version or run a line came from. They agreed on all 70.

## The noise partly moved

The 18 lines under "looks wrong" were each checked by one AI model and then by a second
one that tried to refute the first. 12 were real and 6 false. **None of the 12 is a
wrong number returned by the code:**

- 4 are a wrong number, symbol or formula in a docstring, such as `Nu = 4.354` in
  `laminar_Q_const` where theory and the code give 48/11 = 4.364, and `G' < 20 W/m^2` in
  `huld` where G' has no unit.
- 8 are wording: a misspelled title, a wrong reference, a unit in an example's text.

The old version's 8 suspicions were 3 real, 4 false and 1 open. The open one is that
`turbulent_Gowen_Smith` may lack a roughness term. If that is right the function returns
wrong values, and **the new version did not mention it**. One run each cannot show
whether that is chance.

So a reader now has fewer lines and sees suspicions first, but still has to pass over
remarks about wording to find the ones that matter.

No person has checked these labels. The nine known cases were found by the old version
in the first place and shaped the new wording. Everything printed is in `runs/`, the
labels with their sources in `verdicts.json`.

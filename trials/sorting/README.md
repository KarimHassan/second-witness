# Telling remarks that change a number from remarks on wording

25 December 2026. This part was written before any remark was sorted.

A scan report lists a wrong exponent and a misspelt author's name in the same way, under
"Stated wrongly, the author thinks". A reader has to go through all of them to find the
ones that matter.

**Two kinds.** Suppose the remark is right.

- **number**: someone who follows the documentation as it stands would compute, pass in or
  read off a different number. A formula, a constant, a sign, a default, the unit of an
  input or result, the meaning of a value, what happens to missing values.
- **wording**: no number changes. A name, a citation, a spelling, a type, a missing
  sentence, the label on a quantity without a unit.

**Method.** After the runs, `scan` makes one more call to the same model. It gets the list
of remarks and the text above, not the code. The prompt that writes the tests stays as it
is. Remarks it does not sort are shown with the first kind.

**Material.** The remarks of the scans of pyet (68) and scores (52), as listed in
[trials/across/remarks.json](../across/remarks.json). I had read them all before writing
this, and had checked some of them against the code for the reports sent to the two projects.

**Reference.** GPT-6.3 Astra and GLM-5.4 sort each list separately, from the same
definitions. A remark counts where they agree and is left out where they do not. The
method itself is run with Claude Sonnet 5.6, which wrote the remarks.

**Rule.** The wording of the request may be changed after seeing pyet, not after seeing
scores. It is run once on scores and goes into the tool only if, among the remarks that
count there,

1. at most 5 % of the "number" remarks are called wording, since those would be read last or not at all, and
2. at least 70 % of the "wording" remarks are called wording, since otherwise the list gets no shorter.

If the two reference models agree on fewer than 75 % of the remarks in scores, the two
kinds are not clear enough to show to a reader, and it is dropped whatever the rest says.

## The request, settled on pyet before the test on scores

With the first request, whose definitions are the two above ([answers](first)), the
references agreed on 61 of 68 remarks and Sonnet called 13 of 50 "number" remarks wording.
Nearly all were wrong units and symbols that are never explained, which the definitions
left open. The request now says that both belong to "number", and that "number" is the
choice when in doubt; the full text is in [sort.py](sort.py). All three models were asked again:

| On pyet | |
|---|---|
| references agree | 64 of 68 |
| "number" remarks called wording | 0 of 56 |
| "wording" remarks called wording | 8 of 8 |

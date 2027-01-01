# Would a review have found what was reported?

1 January 2027. This part was written before any review was asked for.

In the trial on [60 real mistakes](../real-bugs/README.md) a review that reads the code found 70 %, this tool 6 %. Those
were mistakes that somebody else had noticed and corrected. The mistakes reported from the scans with this tool were new, in
scientific libraries with precise documentation. Would a review of the same functions have found them?

## Mistakes

[faults.json](faults.json): 23 mistakes in 19 functions, from 9 of the 12 reports (fluids, ht, pyet, scores, windpowerlib, scikit-rf).
Left out:

- the three reports to GSTools. They were found by an assistant reading the code, not by a test, as they say;
- mistakes in the documentation only;
- three points that the reports themselves put as a question: `Nu_Yamagata`, `threshold_assignment` of `risk_matrix_score`, and the liquid
  water of `energy_components_lat_lon`;
- other functions with the same mistake (`thom_oliver`, `hamon`, `energy_exchanges_lat_lon`).

## Review

As in the earlier trial: Claude Sonnet 5.6, medium effort, twice for each function, with the
[same request](../real-bugs/review-request.txt), in the project as it was when it was reported, without its history. It can read and
search, not run code or look anything up. It is not told that there is a mistake. The model was trained on data up to October 2026 and the
reports are from December.

**Found**: a remark names the same cause, or the same wrong behaviour for the same inputs. GPT-6.3 Astra and Claude Opus 5.6, which
wrote this, judge each on their own. Where they differ, it is counted for the review only if both agree after reading the code, and it is listed.

## What follows from it

The number is the share of mistakes that one review finds, averaged over the two.

- **60 % or more**: a review would have found most of these too. The tool stays closed.
- **40 % or less**: there may be a place for the tool in such libraries. Then, if Karim wants it, both are compared on new ones.
- Between: not settled, and no reason to go on by itself.

## Known beforehand

The tool has 100 % here by construction: only what it led to is in the list. So even a low number for the review shows
only that the tool *adds* something in such libraries, not that it finds more. And "led to" is generous: in the scans an
assistant also read the code around each disagreement, and for some points the records do not say which of the two saw it first.

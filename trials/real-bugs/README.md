# Real mistakes: does it find what a reviewer of the code misses?

28 December 2026. This part was written before any mistake was collected and before any model was asked.

Assistants that review code, on pull requests for instance, are common. They read the code. This tool does not let the
author of the tests read it. The question is whether that finds real mistakes which a review does not, or whether the tool
only costs another reading. Earlier trials used mistakes planted by a script.

This is not the [study](../../study/PLAN.md). That compares tests with tests, on its own mistakes, and nothing here goes into it.

## Mistakes

From the projects in [repos.txt](repos.txt), a list written from memory before looking at any of their commits: projects
in Python, libraries and applications, without those used in building this tool. A script takes the commits on the main branch that

1. were made from 1 November 2026 to 27 December 2026. Claude Sonnet 5.6, which writes and reviews here, was
   trained on data up to October 2026, so it cannot remember them;
2. change the code and a test;
3. change the body of exactly one function or method that `secondwitness check` would check, that is, public and
   documented before the commit, with the same signature. If they change only private ones, exactly one that `check` would check
   must use them in the same file. Such a function is the target;
4. make a test of the project pass that fails on the code before. The test files of the commit are run with both.

GPT-6.3 Astra and GLM-5.4 then read each commit and say whether it corrects a bug. Both must say so. They also say
whether the documentation before the commit settled the matter. (Added while the scripts were being tried on five projects, before any review or test was asked for: both must also
say that a caller of the target itself meets the wrong behaviour. A commit had changed a private function that the
target only touches.)

At most 3 for each project and 60 in all, the newest first. If fewer than 30 are left, the start goes back to
1 July 2026, and the older ones are also reported apart. A project that cannot be installed here is passed over and listed. It is
counted how many corrections fall outside what the tool can check.

## Three ways of looking, each on the code before the correction

All by Claude Sonnet 5.6, medium effort, each done twice for each function:

- **tool**: `secondwitness witness --gaps`, version 0.13.0, as `check` runs it.
- **review**: the model gets the repository without its history, may read and search all of it, and is asked for the bugs
  in the target ([review-request.txt](review-request.txt)). It cannot run code.
- **review and another review**: what a second look costs nothing to build.

Neither is told that there is a bug.

**Found**, for the tool: a test that it shows as a disagreement, and that passes on the corrected code. For a review:
a remark that describes the bug. Astra and GLM read the remarks beside the correction
([remark-request.txt](remark-request.txt)). Where they differ, Claude Opus 5.6 decides, and those are counted.

## Counted

1. The share of mistakes that one review finds, one run of the tool, two reviews together, and a review with the tool. With two
   runs of each, every number is the average over the possible pairs.
2. For how many mistakes the tool found it in some run and neither review did, and the reverse.
3. The price: for each function, how many other points a person must read, and how many of those Astra and GLM both call wrong. For the
   tool a point is a failing test that also fails on the corrected code.
4. Apart: what the tool finds if its remarks on the documentation count too, and 1 split by whether the documentation settled the matter.

## What follows from it

- **The tool earns its place beside a review** if review with tool finds at least 10 points more of the mistakes than one review, *and* more
  than two reviews do. Then the next work is running it on pull requests.
- If only the first holds, a second review does as well, and is simpler. Then no more features are added until something
  is found that the tool does better.
- If the first does not hold, the same, and the README says at its top that a review finds what it finds.

The numbers get 95 % intervals from resampling projects. The rule goes by the numbers themselves, and with 30 to 60
mistakes they are rough. It is reported whatever comes out.

## Known beforehand

- Bugs that were corrected are those somebody noticed. The targets are only functions the tool can check, which favours it. 1 and 3 say how
  many are outside.
- The review here is one request to one model, not a product such as CodeRabbit, which sees what a pull request changed,
  may run code, and has been tuned. The result is no verdict on such products.
- Whoever wrote this built the tool.

## Result

```bash
python trials/real-bugs/count.py trials/real-bugs/results -v
```

**The first condition does not hold. Beside a review, the tool added nothing: every mistake it found, a review found too.**

| 60 mistakes in 34 projects | Found | 95 % interval |
|---|---|---|
| One review of the code | 70.0 % | 59 to 81 |
| One run of the tool | 5.8 % | 2 to 11 |
| Two reviews | 71.7 % | 60 to 83 |
| **A review and the tool** | **70.0 %** | 59 to 81 |
| One run of the tool, with its remarks on the documentation | 7.5 % | 3 to 13 |

In either of its two runs the tool found 5 of the 60, and the reviews 43. No mistake was found by the tool alone, 38 by a review alone, and 17
by neither. So by the rule no more features are added.

**Why.** Both judges say for 40 of the 60 that the documentation is silent on what was wrong, and for 13 that it settles it.
Where it is silent the author has nothing to go by. But that is not all: of the 13, one run of the tool found 15 %, and a review 85 %.

**The price.** Beside the mistake, a review leaves 2.9 other points for each function, and the tool 0.6 and another 0.8 about the documentation. Almost none of the
review's were judged wrong (0.04 for each function, against 0.23 for the tool's tests). Most of these were read by one judge only, and nobody ran them.
The 120 reviews came to $25 at list prices.

**How much it can check.** Of 2136 commits that change code and a test and say in their first line that they fix something, 706 (33 %) change one function that the tool can check.

**What did not go as written.**

- GLM was stopped after 12 of the 60 because it was slow, once the outcome was clear. For the other 48 Astra judged alone. On the 12 they agreed on 119 of 122
  remarks. Claude Opus 5.6 settled the other three, all against the review. It also read the verdicts on 14 mistakes drawn at random and agreed with them.
- In 5 of the 60 functions the tool never ran: `pytest-rerunfailures` opens a socket as pytest starts, and the protection stopped that. This counts against the tool above. Corrected in 0.13.1.
  Without the plugin it finds 2 more, 7 of 60 in either run, and both had been found by a review: a review with the tool stays at 70.0 %.
- For another function its tests could not be loaded, and once no answer came in time.
- Commits before 10 December were collected but not needed: the 60 go back to 17 December. Five projects could not be installed, among them
  langchain and hypothesis, and the tests of some others did not run ([collected.json](results/collected.json)). At most 8 commits of a project were tried.
- The judge GLM was only asked whether a commit corrects a bug when Astra had said so, since both had to.

**What it does not show.**

- At least 14 of the 60 commits name an AI model. If a model reading code found those mistakes, another one will find them more easily. This favours the review.
- The reviewer was pointed at the function. On a whole pull request it would have more to read.
- It says nothing about tests that guard code against later changes, nor about the question of the [study](../../study/PLAN.md), which compares tests with tests. It does lower what we expect of it.

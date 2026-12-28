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

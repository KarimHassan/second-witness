# Pilot data, 24 December 2026

| Path | What it is |
|---|---|
| `gen/` | the test files the two models wrote, as they were scored |
| `gen/logs/` | each prompt and the full reply |
| `gen-*.log` | the output of the generation runs |
| `results.json`, `results.txt` | the verdict for every cell, and the summary |
| `partial-glm/` | the `glm-5.4` run that stopped at a rate limit; not scored |
| `discarded-leaky-cwd/` | a first batch, discarded because the model could have reached the list of mistakes; not scored |

One file was edited after the run: in
`partial-glm/glm__code-visible__pvsyst-sign.log` the author's home directory is
replaced by `~` and the account name by `user`. That log also shows the model opening the library's source with
its own tools.

`python -m secondwitness.gen --help` shows how new files are made.

"""Check mode. A stand-in for the claude command answers; no model is called."""

import json
import subprocess

import pytest
from test_scan import CLAUDE, calls, toy  # noqa: F401

from secondwitness import check


@pytest.fixture
def repo(toy):  # noqa: F811
    def git(*words):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *words],
                       cwd=toy, check=True, capture_output=True)
    (toy / ".gitignore").write_text("bin\ncalls\n")
    git("init", "-b", "main")
    git("add", ".")
    git("commit", "-m", "x")
    return toy


def edit(repo, old, new):
    path = repo / "toy" / "shapes.py"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def ids(repo):
    return {x["kind"]: i for i, x in json.loads((repo / ".secondwitness" / "last.json").read_text()).items()}


def test_nothing_changed_calls_nothing(repo, capsys):
    assert check.main(["--model", "any"]) == 0
    assert "0 functions" in capsys.readouterr().out and calls(repo) == 0


def test_only_the_changed_function_and_no_second_call(repo, capsys):
    edit(repo, "return w + h", "return w - h")
    assert check.main(["--list"]) == 0
    assert "1 calls" in capsys.readouterr().out and calls(repo) == 0
    assert check.main(["--model", "any"]) == 1
    out = capsys.readouterr().out
    assert "toy.shapes.area: 0 agree, 1 disagree" in out and "edge" not in out
    assert "assert -1 == 12" in out and "looks wrong: the word Area" in out
    # the code changes, the documentation does not: the saved tests are enough
    edit(repo, "return w - h", "return w * h")
    assert check.main([]) == 0
    assert "1 agree, 0 disagree" in capsys.readouterr().out and calls(repo) == 1
    # the documentation changes: new tests, with the model given before
    edit(repo, "Area: w * h.", "Area: h * w.")
    check.main([])
    assert calls(repo) == 2


def test_what_is_settled_stays_away_until_the_function_changes(repo, capsys):
    edit(repo, "return w + h", "return w - h")
    check.main(["--model", "any"])
    found = ids(repo)
    assert check.settle([*found.values(), "--why", "meant so"]) == 0
    capsys.readouterr()
    assert check.main([]) == 0
    out = capsys.readouterr().out
    assert "2 settled before" in out and "[" not in out
    edit(repo, "return w - h", "return w - h - 0")          # the same wrong value, other code
    assert check.main([]) == 1
    out = capsys.readouterr().out
    assert "1 settled before" in out and "disagree: test_product" in out
    check.settle([found["LOOKS WRONG"], "--undo"])
    capsys.readouterr()
    check.main([])
    assert "the word Area" in capsys.readouterr().out
    check.settle(["--list"])
    assert "why: meant so" in capsys.readouterr().out
    capsys.readouterr()
    check.settle(["toy.shapes.area"])
    assert capsys.readouterr().out == "2 settled\n"
    with pytest.raises(SystemExit, match="nope"):
        check.settle(["nope"])


def test_comments_do_not_count_and_helpers_do(repo, capsys):
    edit(repo, "    return w + h\n", "    # a note\n    return w + h\n")
    check.main(["--list"])
    assert "0 functions" in capsys.readouterr().out
    edit(repo, "return 2 * (w + h)", "return _twice(w + h)")
    path = repo / "toy" / "shapes.py"
    path.write_text(path.read_text() + "\nTWO = 2\n\n\ndef _twice(x):\n    return TWO * x\n")
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "commit", "-qam", "y"], cwd=repo, check=True)
    edit(repo, "TWO = 2", "TWO = 3")
    check.main(["--list"])
    out = capsys.readouterr().out
    assert "toy.shapes.edge\n" in out and "area" not in out and "_twice: private" in out
    check.main(["--list", "--since", "HEAD~1"])
    assert "1 functions" in capsys.readouterr().out


def test_new_files_and_what_is_left_out(repo, capsys):
    (repo / "solo.py").write_text('def area(w, h):\n    """Area."""\n    return w * h\n\n\n'
                                  "def bare(w):\n    return w\n\n\nclass Box:\n    pass\n")
    (repo / "test_solo.py").write_text('def helper():\n    """Doc."""\n')
    (repo / "broken.py").write_text("def (:\n")
    check.main(["--list"])
    out = capsys.readouterr().out
    assert "1 functions" in out and "  solo.area\n" in out and "helper" not in out
    assert "solo.bare: no documentation" in out and "solo.Box: a class" in out
    assert "broken.py: not valid Python" in out


def test_calls_are_never_a_surprise(repo):
    edit(repo, "return w + h", "return w - h")
    with pytest.raises(SystemExit, match="--model once"):
        check.main([])
    with pytest.raises(SystemExit, match="more than 0"):
        check.main(["--model", "any", "--most", "0"])
    assert calls(repo) == 0


def test_a_failed_call_is_an_error_and_is_asked_again(repo, capsys):
    (repo / "bin" / "claude").write_text('#!/bin/sh\necho x >> "$CALLS"\necho usage limit\n')
    edit(repo, "return w + h", "return w - h")
    assert check.main(["--model", "any"]) == 1
    assert "no result" in capsys.readouterr().out
    (repo / "bin" / "claude").write_text(CLAUDE)
    check.main([])
    assert "0 agree, 1 disagree" in capsys.readouterr().out and calls(repo) == 2


def test_outside_a_repository(toy, monkeypatch):  # noqa: F811
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(toy.parent))
    with pytest.raises(SystemExit, match="not in a git repository"):
        check.main(["--list"])

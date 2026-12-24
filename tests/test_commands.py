"""The commands, run as a user runs them. No test here calls a model."""

import json
import os
import py_compile
import subprocess
import sys

import pytest

from secondwitness import evaluate, gen, run, witness
from secondwitness.prompts import PROMPTS, witness_prompt
from secondwitness.faults import Fault
from secondwitness.shadow import build

DOCUMENTED = '''def area(w, h):  # hidden: adds
    """Area of a rectangle: w * h."""
    secret = w + h
    return secret


def bare(w, h):
    return w * h
'''
REPLY = '''```python
from toy import area

def test_agrees():
    assert area(2, 2) == 4

def test_disagrees():
    # 3 * 4 = 12
    assert area(3, 4) == 12
```'''


@pytest.fixture
def toy(tmp_path, monkeypatch):
    (tmp_path / "toy.py").write_text(DOCUMENTED)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def author(monkeypatch):
    """Stands in for the assistant and keeps what it was shown."""
    seen = []

    def reply(prompt, model, effort, cwd, timeout):
        seen.append((prompt, os.listdir(cwd)))
        return REPLY, ""
    monkeypatch.setitem(gen.BACKENDS, "claude", reply)
    return seen


def test_witness_reports_a_disagreement(toy, author, capsys):
    assert witness.main(["toy.py", "", "area", "--model", "any"]) == 1
    out = capsys.readouterr().out
    assert "1 agree, 1 disagree" in out
    assert "test_disagrees" in out and "12" in out and "7" in out
    assert f"checked: {toy / 'toy.py'}" in out


def test_an_error_in_the_code_is_named(toy, author, capsys):
    (toy / "toy.py").write_text(DOCUMENTED.replace("w + h", "w.size"))
    assert witness.main(["toy.py", "", "area", "--model", "any"]) == 1
    assert "AttributeError: 'int' object has no attribute 'size'" in capsys.readouterr().out


def test_the_values_of_a_numpy_check_are_shown(toy, monkeypatch, capsys):
    monkeypatch.setitem(gen.BACKENDS, "claude", lambda *_: (
        "from numpy.testing import assert_allclose\nfrom toy import area\n\n"
        "def test_product():\n    assert_allclose(area(3, 4), 12)\n", ""))
    witness.main(["toy.py", "", "area", "--model", "any"])
    out = capsys.readouterr().out
    assert "ACTUAL: " in out and "DESIRED: " in out and "12" in out


def test_the_author_never_sees_the_code(toy, author):
    witness.main(["toy.py", "", "area", "--model", "any"])
    prompt, directory = author[0]
    assert "Area of a rectangle" in prompt
    assert "def area(w, h):" in prompt
    assert "secret" not in prompt and "hidden" not in prompt
    assert directory == []


def test_saved_tests_run_again_without_a_model(toy, author, capsys):
    witness.main(["toy.py", "", "area", "--model", "any"])
    (toy / "toy.py").write_text(DOCUMENTED.replace("w + h", "w * h"))
    assert witness.main(["toy.py", "", "area", "--tests", "witness_tests.py"]) == 0
    assert len(author) == 1
    assert "2 agree, 0 disagree" in capsys.readouterr().out


def test_no_documentation_is_refused(toy, author):
    with pytest.raises(SystemExit, match="no documentation"):
        witness.main(["toy.py", "", "bare", "--model", "any"])
    assert author == []


def test_the_source_reaches_the_author(toy, author):
    (toy / "paper.txt").write_text("Eq. 1: A = {w} h, in m2")
    witness.main(["toy.py", "", "area", "--model", "any", "--source", "paper.txt"])
    prompt, _ = author[0]
    assert "Eq. 1: A = {w} h, in m2" in prompt and "Area of a rectangle" in prompt
    assert "secret" not in prompt and "hidden" not in prompt


def test_a_source_is_enough_without_documentation(toy, monkeypatch, capsys):
    seen = []

    def reply(prompt, *rest):
        seen.append(prompt)
        return REPLY.replace("area", "bare"), ""
    monkeypatch.setitem(gen.BACKENDS, "claude", reply)
    (toy / "paper.txt").write_text("A = w h")
    assert witness.main(["toy.py", "", "bare", "--model", "any", "--source", "paper.txt"]) == 0
    assert "A = w h" in seen[0] and "It has no documentation" in seen[0]
    assert "w * h" not in seen[0]
    assert "2 agree, 0 disagree" in capsys.readouterr().out


@pytest.mark.parametrize("source, message", [
    ("toy.py", "not independent"), ("empty.txt", "is empty"), ("missing.txt", "text file"),
    ("witness_tests.py", "overwrite")])
def test_a_source_that_cannot_be_used_is_refused(toy, author, source, message):
    (toy / "empty.txt").write_text(" ")
    (toy / "witness_tests.py").write_text("A = w h")
    with pytest.raises(SystemExit, match=message):
        witness.main(["toy.py", "", "area", "--model", "any", "--source", source])
    assert author == []


def test_open_points_are_listed_and_kept(toy, monkeypatch, capsys):
    seen = []

    def reply(prompt, *rest):
        seen.append(prompt)
        return REPLY.replace("== 12\n", "== 12\n\n# NOT SETTLED: the unit of w. Is it metres?\n"
                             "# LOOKS WRONG: the sum. I expect a product.\n"), ""
    monkeypatch.setitem(gen.BACKENDS, "claude", reply)
    witness.main(["toy.py", "", "area", "--model", "any", "--gaps"])
    assert "NOT SETTLED" in seen[0]
    assert "cites the paper" not in seen[0] and "its documentation. You are" in seen[0]
    first = capsys.readouterr().out
    assert first.index("- the sum. I expect") < first.index("- the unit of w. Is it metres?")
    witness.main(["toy.py", "", "area", "--tests", "witness_tests.py"])
    assert capsys.readouterr().out == first


def test_no_open_points_is_said(toy, author, capsys):
    witness.main(["toy.py", "", "area", "--model", "any", "--gaps"])
    assert "named nothing that looks wrong or is left open" in capsys.readouterr().out


def test_without_options_the_request_is_the_one_the_pilot_used():
    names = dict(package="p", module="p.m", signature="def f(x):", usage="")
    assert witness_prompt("x", **names) == PROMPTS["doc-only"].format(doc="x", **names)


def test_the_copy_wins_over_an_installed_library(toy, tmp_path, monkeypatch):
    """The library under test usually sits in the same site-packages as this tool."""
    installed = tmp_path / "installed"
    installed.mkdir()
    (installed / "toy.py").write_text("def area(w, h):\n    return -1\n")
    monkeypatch.setenv("PYTHONPATH", str(installed))
    (toy / "t.py").write_text("from toy import area\n\ndef test_a():\n    assert area(3, 4) == 7\n")
    data, err = run.run_detailed("t.py", str(toy), "toy", sys.executable, 60)
    assert err is None and list(data["tests"].values()) == [True]


def test_a_namesake_beside_the_file_is_noticed(toy):
    (toy / "toy").mkdir()
    (toy / "toy" / "__init__.py").write_text("def area(w, h):\n    return w * h\n")
    (toy / "t.py").write_text("from toy import area\n\ndef test_a():\n    assert area(3, 4) == 12\n")
    with pytest.raises(SystemExit, match="the tests loaded"):
        witness.main(["toy.py", "", "area", "--tests", "t.py"])


@pytest.mark.parametrize("stale", ["toy.py", "helper.py"])
def test_stale_bytecode_is_not_tested_instead(toy, stale):
    """The file, or a module beside it, edited within a second of being compiled."""
    if stale == "helper.py":
        (toy / "toy.py").write_text(
            'from helper import f\n\ndef area(w, h):\n    """w * h"""\n    return f(w, h)\n')
    good, bad = "return w * h", "return w + h"
    text = {"toy.py": 'def area(w, h):\n    """w * h"""\n    ' + good + "\n",
            "helper.py": "def f(w, h):\n    " + good + "\n"}[stale]
    source = toy / stale
    for body in (text, text.replace(good, bad)):
        source.write_text(body)
        os.utime(source, (1_000_000_000, 1_000_000_000))
        if body is text:
            py_compile.compile(str(source))
    (toy / "t.py").write_text("from toy import area\n\ndef test_a():\n    assert area(3, 4) == 12\n")
    assert witness.main(["toy.py", "", "area", "--tests", "t.py"]) == 1


def test_tests_that_did_not_run_are_not_counted(toy, capsys):
    (toy / "t.py").write_text(
        "import pytest\nfrom toy import area\n\n"
        "def test_ok():\n    assert area(3, 4) == 7\n\n"
        "def test_setup(no_such_fixture):\n    pass\n\n"
        "def test_skip():\n    pytest.skip('x')\n")
    assert witness.main(["toy.py", "", "area", "--tests", "t.py"]) == 1
    out = capsys.readouterr().out
    assert "1 agree, 0 disagree" in out
    assert "1 could not run" in out and "1 were skipped" in out


def test_a_test_that_is_itself_wrong_is_no_disagreement(toy, capsys):
    (toy / "t.py").write_text(
        "from numpy.testing import assert_allclose\nfrom toy import area\n\n"
        "def test_helper():\n    assert_allclose(area(3, 4), 12, rel=1e-3)\n\n"
        "def test_name():\n    assert area(3, 4) == approx(12)\n\n"
        "def test_call():\n    assert area(3, 4, depth=1) == 12\n\n"
        "def test_kind():\n    assert area(3, 4).size == 1\n")
    assert witness.main(["toy.py", "", "area", "--tests", "t.py"]) == 1
    out = capsys.readouterr().out
    # a call the function refuses, or a result of another kind, may be its fault
    assert "0 agree, 2 disagree" in out and "test_call" in out and "test_kind" in out
    assert "2 are written wrongly" in out and "'rel'" in out


def test_an_error_inside_the_code_is_never_put_on_the_test(toy, capsys):
    (toy / "toy.py").write_text(
        'def area(w, h):\n    """w * h."""\n    return sorted(w, wrong=h) + missing\n')
    (toy / "t.py").write_text(
        "from toy import area\n\ndef test_x():\n    assert area([3], 4) == 12\n")
    witness.main(["toy.py", "", "area", "--tests", "t.py"])
    assert "0 agree, 1 disagree" in capsys.readouterr().out


def test_tests_of_another_function_are_refused(toy):
    (toy / "t.py").write_text("from toy import bare\n\ndef test_a():\n    assert bare(3, 4) == 12\n")
    with pytest.raises(SystemExit, match="never mentions area"):
        witness.main(["toy.py", "", "area", "--tests", "t.py"])


def test_the_code_under_test_is_never_overwritten(toy, author):
    with pytest.raises(SystemExit, match="inside the package"):
        witness.main(["toy.py", "", "area", "--model", "any", "--keep", "toy.py"])
    assert (toy / "toy.py").read_text() == DOCUMENTED
    assert author == []


def test_a_copy_shares_no_files_with_the_original(tmp_path):
    (tmp_path / "pkg" / "data").mkdir(parents=True)
    (tmp_path / "pkg" / "data" / "x.txt").write_text("original")
    build(str(tmp_path / "pkg"), str(tmp_path / "out"))
    (tmp_path / "out" / "pkg" / "data" / "x.txt").write_text("changed")
    assert (tmp_path / "pkg" / "data" / "x.txt").read_text() == "original"


@pytest.fixture
def catalogue(toy, monkeypatch):
    fault = Fault("area-minus", "", "area", "w + h", "w - h", "sign", "", "toy")
    monkeypatch.setattr(run, "FAULTS", [fault])
    monkeypatch.setattr(evaluate, "FAULTS", [fault])
    return toy


def test_audit(catalogue, capsys):
    (catalogue / "t.py").write_text(
        "from toy import area\n\ndef test_a():\n    assert area(3, 4) == 7\n")
    args = ["t.py", "--package", "toy", "--site-packages", str(catalogue)]
    assert run.main(args + ["--json", "out.json"]) == 0
    assert "mistakes caught: 1/1" in capsys.readouterr().out
    assert json.loads((catalogue / "out.json").read_text())["rows"][0]["verdict"] == "revealing"
    with pytest.raises(SystemExit):
        run.main(args + ["--faults", "no-such-mistake"])


def test_audit_refuses_a_library_that_does_not_match(catalogue):
    (catalogue / "toy.py").write_text(DOCUMENTED.replace("w + h", "h + w"))
    (catalogue / "t.py").write_text(
        "from toy import area\n\ndef test_a():\n    assert area(3, 4) == 7\n")
    with pytest.raises(SystemExit, match="could not audit"):
        run.main(["t.py", "--package", "toy", "--site-packages", str(catalogue)])


def test_pilot_check_notices_a_changed_verdict(catalogue, capsys):
    (catalogue / "gen").mkdir()
    (catalogue / "gen" / "test_x.py").write_text(
        "# generated: m / informed / area-minus\n"
        "from toy import area\n\ndef test_a():\n    assert area(3, 4) == 7\n")
    args = ["--gen", "gen", "--site-packages", str(catalogue)]
    assert evaluate.main(args + ["--out", "saved.json"]) == 0
    assert evaluate.main(args + ["--check", "saved.json"]) == 0
    cells = json.loads((catalogue / "saved.json").read_text())
    cells[0]["revealing"] = []
    (catalogue / "saved.json").write_text(json.dumps(cells))
    assert evaluate.main(args + ["--check", "saved.json"]) == 1
    # writing over the baseline must not make it agree with itself
    assert evaluate.main(args + ["--check", "saved.json", "--out", "saved.json"]) == 1


def test_the_command_and_its_instruction_file():
    def sw(*args):
        return subprocess.run([sys.executable, "-m", "secondwitness", *args],
                              capture_output=True, text=True)
    assert sw("--help").returncode == 0
    assert sw("nonsense").returncode == 2
    assert "name: second-witness" in sw("instructions").stdout

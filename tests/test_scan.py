"""Scan mode. A stand-in for the claude command answers; no model is called."""

import os

import pytest

from secondwitness import merge, scan

PACKAGE = {
    "__init__.py": "",
    "shapes.py": 'def area(w, h):\n    """Area: w * h."""\n    return w + h\n\n\n'
                 'def edge(w, h):\n    """Edge: 2 * (w + h)."""\n    return 2 * (w + h)\n\n\n'
                 'def bare(w):\n    return w\n\n\ndef _hidden(w):\n    """Hidden."""\n',
    "_private.py": 'def inner():\n    """Inner."""\n',
    "tests/test_shapes.py": 'def test_x():\n    """A test."""\n',
}
CLAUDE = r'''#!/bin/sh
echo call >> "$CALLS"
if grep -q "def area"; then
cat <<'T'
from toy.shapes import area

def test_product():
    assert area(3, 4) == 12

# LOOKS WRONG: the word Area. I would expect Size.
T
else
cat <<'T'
from toy.shapes import edge

def test_edge():
    assert edge(3, 4) == 14
T
fi
'''


@pytest.fixture
def toy(tmp_path, monkeypatch):
    for name, text in PACKAGE.items():
        path = tmp_path / "toy" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "claude").write_text(CLAUDE)
    (tmp_path / "bin" / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CALLS", str(tmp_path / "calls"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def calls(toy):
    return len((toy / "calls").read_text().splitlines()) if (toy / "calls").exists() else 0


def test_the_list_names_the_cost_and_calls_nothing(toy, capsys):
    assert scan.main(["toy", "--list"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[:2] == ["shapes.area", "shapes.edge"]
    assert "2 functions" in out and "6 calls" in out
    assert calls(toy) == 0


def test_a_scan_is_reported_and_goes_on_where_it_stopped(toy, capsys):
    ask = ["toy", "--all", "--model", "any", "--runs", "2"]
    assert scan.main(ask) == 1
    assert calls(toy) == 4
    report = (toy / "witness_scan" / "report.md").read_text()
    assert report.index("`shapes.area` | 2 of 2 | 1 | 0") < report.index("`shapes.edge` | 0 of 2 | 0 | 0")
    assert "run 1: test_product\nrun 2: test_product\n    assert 7 == 12" in report
    assert report.count("**2 of 2** the word Area. I would expect Size.") == 1
    assert "## `shapes.edge`" not in report

    (toy / "witness_scan" / "shapes.edge" / "run_2.txt").unlink()
    capsys.readouterr()
    scan.main(ask)
    assert calls(toy) == 5
    assert "1 calls to the model, 3 already done" in capsys.readouterr().out


def test_a_run_without_a_result_is_named(toy, capsys):
    (toy / "bin" / "claude").write_text("#!/bin/sh\necho usage limit\n")
    assert scan.main(["toy", "--draw", "1", "--model", "any", "--runs", "1"]) == 1
    assert "1 runs gave no result" in capsys.readouterr().out
    assert "usage limit" in (toy / "witness_scan" / "report.md").read_text()


def test_other_settings_need_another_folder(toy):
    scan.main(["toy", "--draw", "1", "--model", "any", "--runs", "1"])
    with pytest.raises(SystemExit, match="other settings"):
        scan.main(["toy", "--draw", "1", "--model", "another", "--runs", "1"])


def test_match_and_one_file(toy):
    assert scan.functions("toy", "2 *") == [("shapes", "edge")]
    assert scan.functions("toy/shapes.py") == [("", "area"), ("", "edge")]


@pytest.mark.parametrize("ask", [["toy", "--all"], ["toy", "--model", "any"],
                                 ["toy", "--draw", "0", "--model", "any"],
                                 ["toy", "--all", "--model", "any", "--out", "toy/out"]])
def test_what_cannot_work_is_refused_before_any_call(toy, ask):
    with pytest.raises(SystemExit):
        scan.main(ask)
    assert calls(toy) == 0


def test_remarks_on_one_point_are_put_together():
    found = merge.points([
        (1, "the unit of A_flow is m, I would expect m^2, because it is an area"),
        (1, "the example uses Re = 100000, which is turbulent"),
        (2, "A_flow is given in m, but an area needs m^2"),
        (3, "reference [2] is dated 2004 and 2000"),
        (3, "A_flow in [m] should be [m^2] as it is an area")])
    assert [[run for run, _ in point] for point in found] == [[1, 2, 3], [1], [3]]


def test_two_remarks_of_one_run_stay_apart():
    assert len(merge.points([(1, "the unit of w"), (1, "the unit of w")])) == 2
    assert merge.points([]) == []


def test_tests_that_are_wrong_are_listed_apart(toy, capsys):
    (toy / "bin" / "claude").write_text(CLAUDE.replace("== 14", "== approx(14)"))
    scan.main(["toy", "--all", "--model", "any", "--runs", "1", "--out", "o"])
    text = (toy / "o" / "report.md").read_text()
    apart = text.split("## Tests that say nothing")[1]
    assert "`shapes.edge`, run 1: 1 tests, NameError" in apart
    assert "| `shapes.edge` | 0 of 1 |" in text


def test_a_remark_on_many_functions_is_shown_in_one_place(toy, capsys):
    (toy / "toy" / "shapes.py").write_text("".join(
        f'def {name}(w):\n    """{name}."""\n    return w\n\n\n' for name in ("a", "b", "c", "d")))
    (toy / "bin" / "claude").write_text("""#!/bin/sh
f=$(grep -o "def [abcd](" | head -1 | cut -c5)
echo "from toy.shapes import $f"
echo "def test_it():"
echo "    assert $f(1) == 1"
[ $f = d ] || echo "# LOOKS WRONG: the width w is given in degrees, I would expect metres."
echo "# LOOKS WRONG: $f$f$f has no $f$f unit."
""")
    scan.main(["toy", "--all", "--model", "any", "--runs", "1", "--out", "o"])
    text = (toy / "o" / "report.md").read_text()
    top, rest = text.split("## `shapes.", 1)
    assert "Stated wrongly, the author thinks, of 3 functions:" in top
    for name in "abc":
        assert f"- `shapes.{name}`, **1 of 1** the width w" in top
    assert "the width w" not in rest and rest.count("1 more under") == 3
    assert "ddd has no dd unit" in rest and "aaa has no aa unit" in rest


def test_overload_stubs_do_not_hide_the_documentation(toy, capsys):
    (toy / "toy" / "shapes.py").write_text(
        "from typing import overload\n\n\n@overload\ndef edge(w: int, h: int) -> int: ...\n\n\n"
        'def edge(w, h):\n    """Edge: 2 * (w + h)."""\n    return 2 * (w + h)\n')
    assert scan.functions(str(toy / "toy")) == [("shapes", "edge")]
    assert scan.main(["toy", "--all", "--model", "any", "--runs", "1", "--out", "o"]) == 0


def test_failures_with_one_message_are_put_together():
    text = ("0 agree, 3 disagree (tests saved in x)\nchecked: y\n\n  test_a\n    boom 1\n\n"
            "  test_b\n    boom 1\n\n  test_c\n    other\n\nThe author named nothing.\n")
    assert scan.failures(text) == {"    boom 1": ["test_a", "test_b"], "    other": ["test_c"]}


def test_a_missing_database_is_listed_apart(toy, capsys):
    path = toy / "toy" / "shapes.py"
    path.write_text(path.read_text().replace(
        "return w + h", "import sqlite3\n    return sqlite3.connect(':memory:').execute('select 1 from t')"))
    assert scan.main(["toy", "--all", "--model", "any", "--runs", "2", "--out", "o"]) == 1
    assert "1 could not be checked" in capsys.readouterr().out
    text = (toy / "o" / "report.md").read_text()
    apart = text.split("## Not checked: a database or connection is not there")[1]
    assert "`shapes.area`, run 2: 1 tests, sqlite3.OperationalError: no such table: t" in apart
    assert "| `shapes.area` | 0 of 2, not checked: see below |" in text

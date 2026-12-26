"""Check mode. A stand-in for the claude command answers; no model is called."""

import json
import subprocess
import sys

import pytest
from test_scan import CLAUDE, calls, toy  # noqa: F401

from secondwitness import check
from secondwitness.extract import makeable, outline, types
from secondwitness.prompts import witness_prompt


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
    assert "1 call to" in capsys.readouterr().out and calls(repo) == 0
    assert check.main(["--model", "any"]) == 1
    out = capsys.readouterr().out
    assert "tests: 0 agree, 1 disagree" in out and "(toy/shapes.py:1)" in out and "edge" not in out
    assert "assert -1 == 12" in out and "toy.shapes.area: the word Area" in out
    # the code changes, the documentation does not: the saved tests are enough
    edit(repo, "return w - h", "return w * h")
    assert check.main([]) == 0
    assert "1 of 1 function agree" in capsys.readouterr().out and calls(repo) == 1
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
    assert "Settled before: 2" in out and "[" not in out
    edit(repo, "return w - h", "return w - h - 0")          # the same wrong value, other code
    assert check.main([]) == 1
    out = capsys.readouterr().out
    assert "Settled before: 1" in out and "] test_product" in out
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
    assert "toy.shapes.edge\n" in out and "area" not in out and "private, seen only through what uses them: toy.shapes._twice" in out
    check.main(["--list", "--since", "HEAD~1"])
    assert "1 function to" in capsys.readouterr().out


def test_new_files_and_what_is_left_out(repo, capsys):
    (repo / "solo.py").write_text('def area(w, h):\n    """Area."""\n    return w * h\n\n\n'
                                  "def bare(w):\n    return w\n\n\nclass Box:\n    pass\n")
    (repo / "test_solo.py").write_text('def helper():\n    """Doc."""\n')
    (repo / "broken.py").write_text("def (:\n")
    check.main(["--list"])
    out = capsys.readouterr().out
    assert "1 function to" in out and "  solo.area\n" in out and "helper" not in out
    assert "without documentation: solo.bare" in out and "Box" not in out
    assert "not valid Python: broken.py (" in out


def test_code_that_did_not_change_can_be_asked_for(repo, capsys):
    check.main(["--list"])
    assert "FILE.py::FUNCTION" in capsys.readouterr().out
    check.main(["toy", "--all", "--list"])
    assert "3 functions to check: 3 calls" in capsys.readouterr().out
    assert check.main(["toy/shapes.py::area", "--model", "any"]) == 1
    out = capsys.readouterr().out
    assert "toy.shapes.area" in out and "edge" not in out and calls(repo) == 1
    with pytest.raises(SystemExit, match="no nothing at the top"):
        check.main(["toy/shapes.py::nothing"])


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


def test_the_settings_of_the_project_do_not_reach_the_tests(repo, capsys):
    (repo / "pyproject.toml").write_text('[tool.pytest.ini_options]\naddopts = "--no-such-option"\n')
    edit(repo, "return w + h", "return w - h")
    check.main(["--model", "any"])
    assert "0 agree, 1 disagree" in capsys.readouterr().out


def test_code_that_does_not_load_costs_nothing(repo, capsys):
    path = repo / "toy" / "shapes.py"
    path.write_text("import no_such_module\n" + path.read_text())
    assert check.main(["toy/shapes.py", "--all", "--model", "any"]) == 1
    out = capsys.readouterr().out
    assert out.count("No module named 'no_such_module'") == 1
    assert "no result for toy.shapes.area, toy.shapes.edge" in out and calls(repo) == 0


def test_open_questions_are_counted_and_shown_when_asked_for(repo, capsys):
    (repo / "bin" / "claude").write_text(CLAUDE.replace("LOOKS WRONG", "NOT SETTLED"))
    edit(repo, "return w + h", "return w * h")
    assert check.main(["--model", "any"]) == 0
    out = capsys.readouterr().out
    assert "Left open by the documentation: 1 (--questions)" in out and "Size" not in out
    check.main(["--questions"])
    assert "] toy.shapes.area: the word Area. I would expect Size." in capsys.readouterr().out


def test_a_bare_assert_false_is_explained(repo, capsys):
    (repo / "bin" / "claude").write_text(CLAUDE.replace("area(3, 4) == 12", "isinstance(area(3, 4), str)"))
    edit(repo, "return w + h", "return w * h")
    check.main(["--model", "any"])
    assert "False = isinstance(12, str)" in capsys.readouterr().out


def test_the_author_is_not_told_of_an_equation_that_may_not_exist():
    given = {"package": "p", "module": "p.m", "signature": "def f(x):", "usage": ""}
    text = witness_prompt("Doc.", gaps=True, **given)
    assert "equation it implements" not in text and "cited definitions" not in text
    assert "documented equation" not in text and "numpy only" not in text


BOX = '''
class Box:
    """A box."""

    def __init__(self, w, h):
        """Width and height."""
        self.w, self.h = w, h      # SECRET

    def area(self):
        """Area: w * h."""
        return self._times(1)

    def _times(self, n):
        return n * self.w + self.h

    @property
    def edge(self):
        """Edge: 2 * (w + h).

        More on it.
        """
        return 2 * (self.w + self.h)

    @edge.setter
    def edge(self, value):
        raise ValueError

    def bare(self):
        return 1


class Far(Other):
    def f(self):
        """Doc."""
'''


def test_an_outline_shows_what_a_caller_sees_and_no_code():
    signature, doc, depends = outline(BOX, "Box.area")
    assert doc == "Area: w * h." and signature.endswith("    def area(self):")
    assert "def __init__(self, w, h):" in signature and '"""Edge: 2 * (w + h)."""' in signature
    for hidden in ("SECRET", "self.w", "return", "_times", "More on it", "setter"):
        assert hidden not in signature
    assert "edge" not in depends                 # a change there does not call for new tests
    text = witness_prompt(doc, gaps=True, package="p", module="p.m", signature=signature, usage="")
    assert "Import the class from" in text and '    def area(self):\n        """Area: w * h."""' in text


def test_the_fields_are_shown_where_they_say_how_to_make_an_object():
    code = """@dataclass
class P:
    x: float = 0.5
    def f(self):
        'Doc.'
        return SECRET
class Q:
    y: int
    def __init__(self, **kwargs): ...
    def f(self):
        'Doc.'
class R(Elsewhere, P):
    pass
"""
    assert outline(code, "P.f")[2] == "@dataclass\nclass P:\n    x: float = 0.5\n    def f(self):"
    assert "    y: int\n    def __init__(self, **kwargs):" in outline(code, "Q.f")[2]


def test_methods_are_checked_when_they_or_what_they_use_change(repo, capsys):
    (repo / "bin" / "claude").write_text(CLAUDE.replace("toy.shapes import area", "toy.boxes import Box").replace(
        "assert area(3, 4) == 12", "assert Box(3, 4).area() == 12"))
    path = repo / "toy" / "boxes.py"
    path.write_text("Other = object\n" + BOX)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "commit", "-qm", "y"], cwd=repo, check=True)
    path.write_text(path.read_text().replace("n * self.w + self.h", "n + self.w + self.h"))
    check.main(["--list"])
    out = capsys.readouterr().out
    assert "1 function to" in out and "  toy.boxes.Box.area\n" in out
    assert check.main(["--model", "any"]) == 1
    assert "assert 8 == 12" in capsys.readouterr().out
    path.write_text(path.read_text().replace("n + self.w + self.h", "n * self.w * self.h"))
    assert check.main([]) == 0
    capsys.readouterr()
    check.main(["toy/boxes.py::Box", "--list"])
    out = capsys.readouterr().out
    assert "Box.area (saved tests)" in out and "Box.edge\n" in out and "Far" not in out
    check.main(["toy/boxes.py::Box.edge", "--list"])
    assert "1 function to" in capsys.readouterr().out
    check.main(["toy/boxes.py", "--all", "--list"])
    assert "one from outside the package: toy.boxes.Far.f" in capsys.readouterr().out


def test_tests_that_cannot_be_read_are_explained(repo, capsys):
    (repo / "bin" / "claude").write_text(CLAUDE.replace("import area", "import area, nowhere"))
    edit(repo, "return w + h", "return w * h")
    assert check.main(["--model", "any"]) == 1
    assert "cannot import name 'nowhere'" in capsys.readouterr().out


def test_a_database_that_is_not_there_is_one_point(repo, capsys):
    edit(repo, "return w + h", "import sqlite3\n    return sqlite3.connect(':memory:').execute('select 1 from t')")
    assert check.main(["--model", "any"]) == 1
    out = capsys.readouterr().out
    assert "] all 1 tests stopped at a database or connection that is not there: sqlite3.OperationalError" in out
    assert "nothing is known of 1" in out and "0 of 1 function agree" in out
    # shown until it is settled; that no test passed is still said
    check.settle(["toy.shapes.area"])
    capsys.readouterr()
    assert check.main([]) == 0
    out = capsys.readouterr().out
    assert "Operational" not in out and "nothing is known of 1" in out


def test_other_errors_stay_disagreements(repo, capsys):
    edit(repo, "return w + h", "return w.shape + h")
    check.main(["--model", "any"])
    out = capsys.readouterr().out
    assert "] test_product" in out and "has no attribute 'shape'" in out and "Every test stopped with an error" in out
    assert "not there" not in out and "nothing is known" not in out


def test_saved_tests_need_no_model_in_another_clone(repo, capsys, monkeypatch, tmp_path_factory):
    def git(*words, at=repo):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *words],
                       cwd=at, check=True, capture_output=True)
    git("checkout", "-b", "work")
    edit(repo, "return w + h", "return w * h")
    check.main(["--model", "any"])
    git("add", ".")
    git("commit", "-m", "y")
    edit(repo, "return w * h", "return w - h")
    edit(repo, "return 2 * (w + h)", "return 2 * w + 2 * h")
    git("commit", "-am", "z")
    clone = tmp_path_factory.mktemp("clone") / "c"
    git("clone", "-q", str(repo), str(clone))
    monkeypatch.chdir(clone)
    capsys.readouterr()
    assert check.main(["--since", "origin/main", "--saved"]) == 1
    out = capsys.readouterr().out
    assert "1 function to check, changed since origin/main: 0 calls" in out
    assert "assert -1 == 12" in out and calls(repo) == 1
    assert "no saved tests for the present signature and documentation: toy.shapes.edge" in out


def test_a_folder_without_init_inside_a_package(repo, capsys):
    (repo / "toy" / "models").mkdir()
    (repo / "toy" / "models" / "shapes.py").write_text(
        'from ..shapes import edge\n\n\ndef area(w, h):\n    """Area: w * h."""\n    return w - h\n')
    (repo / "bin" / "claude").write_text(CLAUDE.replace("toy.shapes import area", "toy.models.shapes import area"))
    assert check.main(["--model", "any"]) == 1
    out = capsys.readouterr().out
    assert "toy.models.shapes.area" in out and "assert -1 == 12" in out


@pytest.mark.skipif(sys.version_info < (3, 12), reason="calls are watched from 3.12")
def test_an_object_that_could_not_be_made_is_shown_and_can_be_settled(repo, capsys):
    path = repo / "toy" / "shapes.py"
    path.write_text(path.read_text() + """

class Size:
    def __init__(self, w):
        raise ValueError("no size")
""")
    edit(repo, "return w + h", "return w * h")
    (repo / "bin" / "claude").write_text(CLAUDE.replace("import area", "import area, Size").replace(
        "def test_product():", "def test_size():\n    area(Size(1), 2)\n\ndef test_product():"))
    assert check.main(["toy/shapes.py::area", "--model", "any"]) == 0
    out = capsys.readouterr().out
    assert "] 1 could not make the Size to call the function with" in out and "1 of 1 function agree" in out
    check.settle(["toy.shapes.area"])
    capsys.readouterr()
    check.main(["toy/shapes.py::area"])
    assert "Size" not in capsys.readouterr().out


def test_the_classes_a_function_takes_are_shown_without_code(tmp_path):
    (tmp_path / "p" / "sub").mkdir(parents=True)
    (tmp_path / "p" / "__init__.py").write_text("")
    (tmp_path / "p" / "sub" / "__init__.py").write_text("from .cells import Cell\n")
    (tmp_path / "p" / "sub" / "cells.py").write_text("""from enum import Enum
class Kind(Enum):
    SLOW = 1
@dataclass
class Cell:
    'A cell.'
    rate: float
    kind: "Kind | None" = None
    def grow(self): return SECRET
class Out:
    def __init__(self, n: int):
        self.n = SECRET
""")
    (tmp_path / "p" / "m.py").write_text("""from .sub import Cell
import numpy as np
from p.sub.cells import Out as Result
def f(c: Cell, x: np.ndarray, d: dict[str, Cell]) -> "Result":
    'Doc.'
def g(x: float) -> float:
    'Doc.'
""")
    text = types(str(tmp_path), "p.m", "f")
    assert "# from p.sub.cells import Cell\n@dataclass\nclass Cell:" in text and "    rate: float\n" in text
    assert "    SLOW = 1" in text and "    def __init__(self, n: int):" in text
    assert "SECRET" not in text and "grow" not in text and text.count("class Cell") == 1
    assert types(str(tmp_path), "p.m", "g") == ""
    prompt = witness_prompt("Doc.", types=text, package="p", module="p.m", signature="def f():", usage="")
    assert "do not guess others" in prompt and "rate: float" in prompt


def test_the_conftest_of_the_project_is_not_read(repo, capsys):
    (repo / "conftest.py").write_text("import no_such_module\n")
    edit(repo, "return w + h", "return w - h")
    check.main(["--model", "any"])
    assert "0 agree, 1 disagree" in capsys.readouterr().out


def test_a_class_is_followed_to_the_file_that_says_how_to_make_it(tmp_path):
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "__init__.py").write_text("")
    (tmp_path / "p" / "base.py").write_text("""class Root:
    'What all share.'
    def __init__(self, size: float, **more):
        self.size = SECRET
    def grow(self): return SECRET
class Middle(Root):
    pass
class Plain:
    pass
""")
    (tmp_path / "p" / "m.py").write_text("""from p import base
from .base import Middle, Plain
import other
class Good(Middle):
    def f(self): 'Doc.'
class Dotted(base.Root):
    def f(self): 'Doc.'
class Far(other.Thing):
    def f(self): 'Doc.'
class Mixed(Middle, other.Thing):
    def f(self): 'Doc.'
class Late(other.Thing, Middle):
    def f(self): 'Doc.'
class Bare(Plain, other.Thing):
    def f(self): 'Doc.'
""")
    made = lambda name: makeable(str(tmp_path), "p.m", name)
    # Python takes the first __init__ it meets, so what comes after it does not matter
    assert made("Good") and made("Mixed")
    assert not made("Far") and not made("Late") and not made("Bare") and not made("Dotted")
    text = types(str(tmp_path), "p.m", "Good.f")
    assert "# from p.base import Middle" in text and "class Root:" in text
    assert "def __init__(self, size: float, **more):" in text and "SECRET" not in text and "grow" not in text
    assert types(str(tmp_path), "p.m", "Far.f") == ""

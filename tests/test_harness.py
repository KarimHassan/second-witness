"""The four verdicts, checked on a tiny package whose right answers are obvious."""

import sys

import pytest

from secondwitness.faults import Fault
from secondwitness.run import classify
from secondwitness.shadow import apply_fault

SOURCE = '''def area(w, h):
    return w * h


def other(w, h):
    return w * h
'''
FAULT = Fault("area-plus", "", "area", "w * h", "w + h", "sign", "", "toy")

TESTS = '''from toy import area

def test_revealing():
    assert area(3, 4) == 12

def test_enforcing():
    assert area(3, 4) == 7

def test_silent():
    assert area(2, 2) == 4

def test_broken():
    assert area(3, 4) == 99
'''


def test_each_verdict(tmp_path):
    (tmp_path / "toy.py").write_text(SOURCE)
    (tmp_path / "test_toy.py").write_text(TESTS)
    _, rows = classify(str(tmp_path / "test_toy.py"), str(tmp_path / "toy.py"),
                       [FAULT], sys.executable, str(tmp_path / "work"))
    got = {r["test"].split("::")[-1]: r["verdict"] for r in rows}
    assert got == {f"test_{v}": v for v in
                   ("revealing", "enforcing", "silent", "broken")}


def test_only_the_target_function_changes():
    out = apply_fault(SOURCE, FAULT)
    assert out.count("w + h") == 1
    assert out.index("w + h") < out.index("def other")


def test_a_fault_that_does_not_match_is_an_error():
    bad = Fault("x", "", "area", "w ** h", "w", "sign", "", "toy")
    with pytest.raises(ValueError):
        apply_fault(SOURCE, bad)

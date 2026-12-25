"""A test that could not make an object the function takes says nothing about it."""

import sys
import textwrap

import pytest

from secondwitness import witness

CODE = '''
import functools


class Box:
    def __init__(self, w, unit):
        if unit not in ("m", "cm"):
            raise ValueError("no such unit")
        self.w = w

    @property
    def side(self):
        """The side w."""
        return self.w + 1


def area(box):
    """Area: w * w."""
    return box.w * box.w + 1


def loud(f):
    def inner(*a):
        return f(*a)
    return inner


@functools.lru_cache
def cached(w):
    """Twice w."""
    return 2 * w + 1


@loud
def hidden(w):
    """Twice w."""
    return 2 * w + 1


def fussy(w):
    """Twice w."""
    if w > 1:
        raise RuntimeError("too large")
    return w
'''


later = pytest.mark.skipif(sys.version_info < (3, 12), reason="calls are watched from 3.12")
MORE = '''
import functools


class Degrees:
    def __init__(self, c):
        self.c = c

    @property
    def f(self):
        """In Fahrenheit. Can be set."""
        return self.c * 9 / 5 + 32

    @f.setter
    def f(self, value):
        self.c = (value + 32) * 5 / 9


def scale(x, by=5):
    """Twice x. By is 3 by default."""
    return 2 * x + 1


KEPT = [scale(1)]


class Solver:
    def __new__(cls, way="direct"):
        return super().__new__(Newton if way == "newton" else cls)

    def __init__(self, way="direct"):
        pass

    def solve(self, a, b):
        """The x with a * x = b."""
        return b / a


class Positive:
    def __init__(self, x):
        if not isinstance(x, (int, float)) or x <= 0:
            raise ValueError(f"must be a positive number, not {x!r}")
        self.x = x


@functools.lru_cache
def rate(half):
    """ln 2 / half."""
    return -0.69 / half


@functools.singledispatch
def metres(x):
    """The length in metres."""
    return float(x)


@metres.register
def _(x: str):
    return x.split()[0]


def corners(n):
    """A list of n numbers."""
    yield from range(n)


def middle(values):
    """The median. The input is not changed."""
    while len(values) > 2:
        values.remove(max(values))
        values.remove(min(values))
    return sum(values) / len(values)


class Sample:
    def __init__(self, values):
        if len(values) < 3:
            raise ValueError("three values at least")
        self.values = list(values)


class Shrunk:
    def __init__(self, w):
        self.w = shrink(w)
        if self.w < 0:
            raise ValueError("negative")


def shrink(w):
    """w - 1, never below 0."""
    return w - 1


def start(n):
    """n, a whole number."""
    raise RuntimeError("no start")


class Newton(Solver):
    def solve(self, a, b):
        return 1.0


def table(n):
    """A dict with every key up to n."""
    return {i: i for i in range(n)}
'''
HIDDEN = {
    "rate": """
        def test_first(): rate(2.0)
        def test_later(): assert rate(Positive(rate(2.0)).x) < 1
        """,
    "metres": """
        def test_text(): assert metres(Positive(metres("3 m")).x) == 3
        """,
    "corners": """
        def test_list(): corners(Positive(corners(3)))
        """,
    "middle": """
        DATA = [3.0, 1.0, 2.0]
        def test_first(): assert middle(DATA) == 2
        def test_sample(): assert middle(Sample(DATA).values) == 2
        """,
    "shrink": """
        def test_inside(): assert shrink(Shrunk(0).w) == 0
        """,
    "start": """
        @pytest.fixture
        def begun(): return start(3)
        def test_begun(begun): assert begun == 3
        """,
    "scale    ": """
        import unittest
        class T(unittest.TestCase):
            def test_both(self):
                with self.subTest("default"):
                    self.assertEqual(inspect.signature(scale).parameters["by"].default, 3)
                with self.subTest("object"):
                    scale(Positive(-1))
        """,
    "Degrees.f": """
        def test_set():
            d = Degrees(0)
            d.f = 212
            assert d.c == pytest.approx(100)
        """,
    "scale": """
        def test_reloaded():
            importlib.reload(shape)
            assert shape.scale(2) == 4
        """,
    "scale ": """
        def test_default(): assert inspect.signature(scale).parameters["by"].default == 3
        """,
    "scale  ": """
        def test_kept(): assert KEPT == [2]  # by scale
        """,
    "scale   ": """
        def test_refused():
            with pytest.raises(ValueError): scale(1, factor=2)
        """,
    "Solver.solve": """
        def test_newton(): assert Solver("newton").solve(2, 6) == pytest.approx(3)
        """,
    "table": """
        SAVED = {}
        def test_first(): SAVED["t"] = table(3)
        def test_later(): SAVED["t"][3]  # table
        """,
    "table ": """
        def test_profiled():
            p = cProfile.Profile()
            p.enable()
            t = table(3)
            p.disable()
            t[3]
        """,
}


def said(folder, capsys, function, tests):
    (folder / "shape.py").write_text(CODE)
    path = folder / "tests_of_it.py"
    path.write_text("import pytest\nfrom shape import *\n" + textwrap.dedent(tests))
    code = witness.main([str(folder / "shape.py"), "", function, "--tests", str(path)])
    return code, capsys.readouterr().out


@later
def test_an_object_that_cannot_be_made_is_no_disagreement(tmp_path, capsys):
    code, out = said(tmp_path, capsys, "area", '''
        def test_a(): assert area(Box(2, "inch")) == 4
        def test_b(): assert area(Box(2)) == 4
        def test_c(): assert area(Box(2, "m")) == 4
        def test_d(): assert area(Box(2, "inch")) == 4
        ''')
    assert code == 1 and "0 agree, 1 disagree" in out
    assert "2 could not make the Box to call the function with, so they most likely say nothing: ValueError: no such unit" in out
    assert "1 could not make the Box" in out and "missing 1 required positional argument: 'unit' (test_b)" in out


@later
def test_ways_an_object_goes_in(tmp_path, capsys):
    out = said(tmp_path, capsys, "area", '''
        def make(w, unit="inch"):
            return Box(w, unit)
        def check(box, wanted):
            assert area(box) == wanted
        def test_name():
            box = make(2)
            assert area(box) == 4
        def test_helper(): check(make(2), 4)
        def test_later():
            wanted = 4
            box = Box(2, "inch")
            result = area(box)
            assert result == wanted
        ''')[1]
    assert "0 agree, 0 disagree" in out and "3 could not make the Box" in out


def test_an_object_that_does_not_go_in_is_kept(tmp_path, capsys):
    out = said(tmp_path, capsys, "area", '''
        def test_expected():
            wanted = Box(4, "inch").w
            assert area(Box(2, "m")) == wanted
        def test_alone():
            Box(2, "inch")
        def check(box, wanted):
            assert area(box) == wanted.w
        def test_helper():
            check(Box(2, "m"), Box(4, "inch"))
        def test_tuple():
            box, wanted = Box(2, "m"), Box(4, "inch")
            assert area(box) == wanted.w
        def test_method():
            wanted = Box(4, "inch")
            assert area(Box(2, "m")).__eq__(wanted)
        def test_waits():
            with pytest.raises(KeyError):
                area(Box(2, "inch"))
        def test_header():
            for unit in [area.__name__]:
                area(Box(2, unit))
        class TestKept:
            def setup_method(self):
                self.w = area(Box(2, "m"))
            def test_a(self):
                area(Box(self.w, "inch"))
        ''')[1]
    assert "0 agree, 8 disagree" in out and "could not make" not in out


def test_an_object_the_documentation_names_is_kept(tmp_path, capsys):
    (tmp_path / "shape.py").write_text(CODE.replace("Area: w * w.", "Area: w * w. >>> area(Box(2, 'inch'))"))
    path = tmp_path / "tests_of_it.py"
    path.write_text("from shape import *\ndef test_a(): assert area(Box(2, 'inch')) == 4\n")
    witness.main([str(tmp_path / "shape.py"), "", "area", "--tests", str(path)])
    assert "1 disagree" in capsys.readouterr().out


def test_odd_files_do_not_stop_it(tmp_path, capsys):
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "__init__.py").write_text("")
    (tmp_path / "p" / "shape.py").write_text(CODE.replace('ValueError("no such unit")', "Odd()") + """

class Odd(ValueError):
    def __str__(self):
        return 1 + "a"
""")
    (tmp_path / "p" / ".#shape.py").symlink_to("nobody@nowhere")
    path = tmp_path / "tests_of_it.py"
    path.write_text("\ufefffrom p.shape import *\ndef test_a(): assert area(Box(2, 'inch')) == 4\n"
                    "def test_b(): assert area(Box(2)) == 4\n", encoding="utf-8")
    witness.main([str(tmp_path / "p"), "shape", "area", "--tests", str(path)])
    out = capsys.readouterr().out
    assert "0 agree," in out and "disagree" in out

def test_what_the_function_itself_does_is_kept(tmp_path, capsys):
    out = said(tmp_path, capsys, "fussy", '''
        def test_a(): assert fussy(2) == 4
        def test_b(): fussy(2)
        ''')[1]
    assert "0 agree, 2 disagree" in out and "could not make" not in out


@later
def test_a_result_shared_by_tests_is_kept(tmp_path, capsys):
    out = said(tmp_path, capsys, "area", '''
        ONCE = area(Box(2, "m"))
        def test_a(): assert ONCE == 4
        ''')[1]
    assert "1 disagree" in out
    out = said(tmp_path, capsys, "area", '''
        @pytest.fixture(scope="module")
        def once(): return area(Box(2, "m"))
        def test_a(once): assert once == 5
        def test_b(once): assert once == 4
        ''')[1]
    assert "1 agree, 1 disagree" in out
    out = said(tmp_path, capsys, "area", '''
        KEPT = {}
        def test_a(): KEPT["x"] = area(Box(2, "m"))
        def test_b(): assert KEPT["x"] == 4
        def test_c(): assert area(Box(2, "inch")) == 4
        ''')[1]
    assert "1 agree, 1 disagree" in out and "1 could not make" in out


def test_the_class_a_method_belongs_to_is_kept(tmp_path, capsys):
    # its documentation may promise the case that the class refuses
    out = said(tmp_path, capsys, "Box.side", '''
        def test_a(): assert Box(2, "m").side == 2
        def test_b(): assert Box(2, "inch").side == 2
        ''')[1]
    assert "2 disagree" in out and "could not make" not in out


def test_other_errors_are_kept(tmp_path, capsys):
    for name in ("cached", "hidden"):
        out = said(tmp_path, capsys, name, f'''
            def test_a(): assert {name}(2) == 4
            def test_b(): assert {name}("a", b=1) == 4
            def test_c(): assert Box(2, "m").nothing == 4
            ''')[1]
        assert "0 agree, 3 disagree" in out and "could not make" not in out


def test_an_object_made_from_the_result_is_kept(tmp_path, capsys):
    out = said(tmp_path, capsys, "area", '''
        def test_a():
            box = Box(2, "m")
            Box(3, area(box))
        @pytest.fixture
        def unit(): return area(Box(2, "m"))
        def test_b(unit): Box(3, unit)
        ''')[1]
    assert "0 agree, 2 disagree" in out and "could not make" not in out


def test_the_ways_reviewers_found_to_hide_a_disagreement(tmp_path, capsys):
    (tmp_path / "shape.py").write_text(MORE)
    for function, tests in HIDDEN.items():
        path = tmp_path / "tests_of_it.py"
        path.write_text("import importlib, inspect, cProfile\nimport pytest\nimport shape\nfrom shape import *\n"
                        + textwrap.dedent(tests))
        witness.main([str(tmp_path / "shape.py"), "", function.strip(), "--tests", str(path)])
        out = capsys.readouterr().out
        assert ", 1 disagree" in out and "could not make" not in out, function + out


def test_nothing_is_loaded_before_the_test_file(tmp_path, capsys):
    (tmp_path / "shape.py").write_text(
        'import os\nUNIT = os.environ.get("SW_UNIT", "m")\n\n\ndef unit():\n    """The unit."""\n    return UNIT\n')
    path = tmp_path / "tests_of_it.py"
    path.write_text("import os\nos.environ['SW_UNIT'] = 'cm'\nfrom shape import unit\n\n\n"
                    "def test_a():\n    assert unit() == 'cm'\n")
    witness.main([str(tmp_path / "shape.py"), "", "unit", "--tests", str(path)])
    assert "1 agree, 0 disagree" in capsys.readouterr().out


def test_a_subtest_that_fails_is_a_failure(tmp_path, capsys):
    out = said(tmp_path, capsys, "fussy", '''
        import unittest
        class T(unittest.TestCase):
            def test_a(self):
                for x in (1, 0):
                    with self.subTest(x=x):
                        self.assertEqual(fussy(x), 1)
        ''')[1]
    assert "0 agree, 1 disagree" in out


@later
def test_a_fixture_that_fails_on_the_result_is_a_disagreement(tmp_path, capsys):
    (tmp_path / "shape.py").write_text(MORE)
    path = tmp_path / "tests_of_it.py"
    path.write_text("import pytest\nfrom shape import table\n\n@pytest.fixture\ndef third():\n"
                    "    return table(2)['third']\n\ndef test_third(third):\n    assert third == 3\n")
    witness.main([str(tmp_path / "shape.py"), "", "table", "--tests", str(path)])
    out = capsys.readouterr().out
    assert "0 agree, 1 disagree" in out and "KeyError: 'third'" in out

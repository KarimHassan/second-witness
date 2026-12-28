import pytest

from coverage.annotate import AnnotateReporter
from coverage.control import Coverage
from coverage.plugin import FileReporter
from coverage.results import Analysis


# annotate_file's only output is a file, so pytest's temporary directory is used.
class MemoryReporter(FileReporter):
    def __init__(self, filename, text):
        super().__init__(filename)
        self.text = text

    def source(self):
        return self.text


def annotate(tmp_path, lines, statements, executed, excluded=(), arcs=None):
    path = tmp_path / "mod.py"
    text = "".join(line + "\n" for line in lines)
    path.write_text(text, encoding="utf-8")

    possible, taken, exits = arcs if arcs else (set(), set(), {})
    analysis = Analysis(
        precision=0,
        filename=str(path),
        has_arcs=arcs is not None,
        statements=set(statements),
        excluded=set(excluded),
        executed=set(executed),
        arc_possibilities_set=set(possible),
        arcs_executed_set=set(taken),
        exit_counts=dict(exits),
        no_branch=set(),
    )
    reporter = AnnotateReporter(Coverage(data_file=None, config_file=False))
    reporter.annotate_file(MemoryReporter(str(path), text), analysis)

    # "Each .py file is copied as a .py,cover file"
    assert path.read_text(encoding="utf-8") == text
    return (tmp_path / "mod.py,cover").read_text(encoding="utf-8").splitlines()


def test_documented_example(tmp_path):
    source = [
        "def h(x):",                           # 1
        "    if 0:   #pragma: no cover",       # 2
        "        pass",                        # 3
        "    if x == 1:",                      # 4
        "        a = 1",                       # 5
        "    else:",                           # 6
        "        a = 2",                       # 7
        "",                                    # 8
        "h(2)",                                # 9
    ]
    result = annotate(
        tmp_path,
        source,
        statements={1, 4, 5, 7, 9},
        executed={1, 4, 7, 9},  # h(2): x != 1, so only line 5 is missed
        excluded={2, 3},
    )
    assert len(result) == 9  # one output line per source line
    # The blank line 8 is left out: its margin is not clearly specified.
    assert result[:7] == [
        "> def h(x):",                         # executed
        "-     if 0:   #pragma: no cover",     # excluded
        "-         pass",                      # excluded
        ">     if x == 1:",                    # executed
        "!         a = 1",                     # statement, not executed
        ">     else:",                         # as shown in the example
        ">         a = 2",                     # executed
    ]
    assert result[8] == "> h(2)"               # executed


def test_all_statements_executed(tmp_path):
    result = annotate(tmp_path, ["a = 1", "b = 2", "c = 3"], {1, 2, 3}, {1, 2, 3})
    # 3 statements - 0 missed = 3 lines marked ">"
    assert result == ["> a = 1", "> b = 2", "> c = 3"]


def test_no_statements_executed(tmp_path):
    result = annotate(tmp_path, ["a = 1", "b = 2", "c = 3"], {1, 2, 3}, set())
    # 3 statements - 0 executed = 3 lines marked "!"
    assert result == ["! a = 1", "! b = 2", "! c = 3"]


def test_excluded_lines_between_executed_and_missed(tmp_path):
    result = annotate(
        tmp_path,
        ["a = 1", "b = 2", "c = 3"],
        statements={1, 3},
        executed={1},
        excluded={2},
    )
    # line 1 executed, line 2 excluded, line 3 = {1, 3} - {1} missed
    assert result == ["> a = 1", "- b = 2", "! c = 3"]


def test_line_numbers_above_nine_keep_their_order(tmp_path):
    numbers = range(1, 13)
    result = annotate(
        tmp_path,
        [f"v{n} = {n}" for n in numbers],
        statements=set(numbers),
        executed={2, 4, 6, 8, 10, 12},
    )
    # even n is executed (">"); odd n = statements - executed is missed ("!")
    assert result == [f"{'>' if n % 2 == 0 else '!'} v{n} = {n}" for n in numbers]


@pytest.mark.parametrize(
    "executed, marker",
    [
        ({1}, ">"),    # in executed
        (set(), "!"),  # {1} - set() = {1} missed
    ],
)
def test_single_line_file(tmp_path, executed, marker):
    assert annotate(tmp_path, ["x = 0"], {1}, executed) == [f"{marker} x = 0"]


def test_partially_taken_branch_line_counts_as_executed(tmp_path):
    result = annotate(
        tmp_path,
        ["if True:", "    a = 1", "b = 2"],
        statements={1, 2, 3},
        executed={1, 2, 3},
        arcs=(
            {(-1, 1), (1, 2), (1, 3), (2, 3), (3, -1)},  # possible
            {(-1, 1), (1, 2), (2, 3), (3, -1)},          # (1, 3) not taken
            {1: 2, 2: 1, 3: 1},
        ),
    )
    # "Executed lines use '>'": all 3 lines ran
    assert result == ["> if True:", ">     a = 1", "> b = 2"]


# NOT SETTLED: the margin for non-statement lines (blank, comment, "else:") is not defined; should they follow the previous statement, the next one, or have their own marker (for example, "else:" when its body never ran)?

import builtins
import io

import pytest

from coverage.annotate import AnnotateReporter
from coverage.control import Coverage
from coverage.plugin import FileReporter
from coverage.results import Analysis

FILENAME = "/virtual_annotate_test/pkg/mod.py"


class MemoryReporter(FileReporter):
    """A FileReporter whose source lives in memory."""

    def __init__(self, filename, text, statements, excluded):
        super().__init__(filename)
        self._text = text
        self._statements = set(statements)
        self._excluded = set(excluded)

    def source(self):
        return self._text

    def lines(self):
        return set(self._statements)

    def excluded_lines(self):
        return set(self._excluded)


@pytest.fixture
def annotate(monkeypatch):
    """Run annotate_file, capturing what it writes in memory."""

    def run(text, statements, executed, excluded=(), filename=FILENAME):
        reporter = AnnotateReporter(Coverage(data_file=None, config_file=False))
        fr = MemoryReporter(filename, text, statements, excluded)
        analysis = Analysis(
            precision=0,
            filename=filename,
            has_arcs=False,
            statements=set(statements),
            excluded=set(excluded),
            executed=set(executed),
            arc_possibilities_set=set(),
            arcs_executed_set=set(),
            exit_counts={},
            no_branch=set(),
        )
        written = {}
        real_open = io.open

        def fake_open(file, mode="r", *args, **kwargs):
            if not str(file).endswith(",cover"):
                return real_open(file, mode, *args, **kwargs)
            binary = "b" in mode
            base = io.BytesIO if binary else io.StringIO

            class Capture(base):
                def close(self):
                    if not self.closed:
                        value = self.getvalue()
                        written[str(file)] = value.decode("utf-8") if binary else value
                    super().close()

            return Capture()

        with monkeypatch.context() as m:
            m.setattr(builtins, "open", fake_open)
            m.setattr(io, "open", fake_open)
            reporter.annotate_file(fr, analysis)
        return written

    return run


def only_output(written):
    assert len(written) == 1
    return next(iter(written.values())).splitlines()


def test_output_is_named_with_cover_suffix(annotate):
    written = annotate("a = 1\n", statements={1}, executed={1})
    # source name + ",cover": mod.py -> mod.py,cover
    assert list(written) == [FILENAME + ",cover"]


def test_executed_line_marked_with_greater_than(annotate):
    written = annotate("a = 1\n", statements={1}, executed={1})
    # line 1 is executed -> ">"
    assert only_output(written) == ["> a = 1"]


def test_unexecuted_line_marked_with_bang(annotate):
    written = annotate("a = 1\n", statements={1}, executed=set())
    # missing = {1} - {} = {1} -> "!"
    assert only_output(written) == ["! a = 1"]


def test_excluded_line_marked_with_dash(annotate):
    written = annotate(
        "a = 1\nb = 2\n", statements={1}, executed={1}, excluded={2}
    )
    # line 1 executed -> ">", line 2 excluded -> "-"
    assert only_output(written) == ["> a = 1", "- b = 2"]


def test_mixed_executed_and_missed_lines(annotate):
    text = "a = 1\nb = 2\nc = 3\nd = 4\n"
    written = annotate(text, statements={1, 2, 3, 4}, executed={1, 3})
    # missing = {1,2,3,4} - {1,3} = {2,4}
    assert only_output(written) == ["> a = 1", "! b = 2", "> c = 3", "! d = 4"]


def test_first_and_last_lines_missed(annotate):
    text = "a = 1\nb = 2\nc = 3\n"
    written = annotate(text, statements={1, 2, 3}, executed={2})
    # missing = {1,2,3} - {2} = {1,3}
    assert only_output(written) == ["! a = 1", "> b = 2", "! c = 3"]


def test_indentation_is_preserved_after_margin(annotate):
    text = "def f():\n    return 1\n"
    written = annotate(text, statements={1, 2}, executed={1})
    # margin is marker + one space; line 2 keeps its 4 spaces; missing = {2}
    assert only_output(written) == ["> def f():", "!     return 1"]


def test_documented_example(annotate):
    text = (
        "def h(x):\n"                        # 1
        "    if 0:   #pragma: no cover\n"    # 2
        "        pass\n"                     # 3
        "    if x == 1:\n"                   # 4
        "        a = 1\n"                    # 5
        "    else:\n"                        # 6
        "        a = 2\n"                    # 7
        "\n"                                 # 8
        "h(2)\n"                             # 9
    )
    written = annotate(
        text,
        statements={1, 4, 5, 7, 9},
        executed={1, 4, 7, 9},
        excluded={2, 3},
    )
    lines = only_output(written)
    # 9 source lines -> 9 annotated lines
    assert len(lines) == 9
    # trailing whitespace is stripped so the blank line 8 compares as ""
    # missing = {1,4,5,7,9} - {1,4,7,9} = {5}
    assert [line.rstrip() for line in lines] == [
        "> def h(x):",
        "-     if 0:   #pragma: no cover",
        "-         pass",
        ">     if x == 1:",
        "!         a = 1",
        ">     else:",
        ">         a = 2",
        "",
        "> h(2)",
    ]


def test_non_ascii_source_is_preserved(annotate):
    written = annotate('s = "héllo ✓"\n', statements={1}, executed={1})
    # line 1 executed -> ">" followed by the unchanged source
    assert only_output(written) == ['> s = "héllo ✓"']


# NOT SETTLED: non-statement lines such as comments or an `else:` whose block never ran have no stated marker rule, so which marker (or blank margin) should each get?
# NOT SETTLED: with branch coverage, an executed line with an untaken branch has no stated marker, so should it be ">" or "!"?

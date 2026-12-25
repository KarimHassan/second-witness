import pytest

from src.desk.markdown import FigureCheck, MarkdownOutput, MarkdownParagraph


def _unsupported(display, start=0):
    return FigureCheck(display=display, reference=None, role="unverified", start=start)


def _supported(display, start=0):
    return FigureCheck(display=display, reference="e1.value", role="verified", start=start)


def _paragraph(figures=(), unavailable=(), citations=()):
    return MarkdownParagraph(
        text="Report paragraph.",
        citations=tuple(citations),
        figures=tuple(figures),
        unavailable_citations=tuple(unavailable),
    )


def _output(*paragraphs, has_gaps=False):
    return MarkdownOutput(paragraphs=tuple(paragraphs), has_gaps=has_gaps)


def test_no_paragraphs_gives_zero():
    # 0 unsupported figures + 0 unavailable citations = 0
    assert _output().unverified_count == 0


def test_supported_figures_and_available_citations_are_not_counted():
    paragraph = _paragraph(
        figures=(_supported("5%"), _supported("7 ms", 10)),
        citations=("e1", "e2"),
    )
    # 0 unsupported figures + 0 unavailable citations = 0
    assert _output(paragraph).unverified_count == 0


def test_counts_each_unsupported_figure():
    paragraph = _paragraph(
        figures=(_unsupported("1%"), _unsupported("2%", 5), _unsupported("3%", 10))
    )
    # 3 unsupported figures + 0 unavailable citations = 3
    assert _output(paragraph).unverified_count == 3


def test_counts_each_unavailable_citation():
    paragraph = _paragraph(unavailable=("x1", "x2"))
    # 0 unsupported figures + 2 unavailable citations = 2
    assert _output(paragraph).unverified_count == 2


def test_adds_unsupported_figures_and_unavailable_citations():
    paragraph = _paragraph(
        figures=(_unsupported("1%"), _supported("2%", 5), _unsupported("3%", 10)),
        unavailable=("x1", "x2", "x3"),
        citations=("e1",),
    )
    # 2 unsupported figures + 3 unavailable citations = 5
    assert _output(paragraph).unverified_count == 5


def test_sums_across_paragraphs():
    first = _paragraph(figures=(_unsupported("1%"),), unavailable=("x1",))
    second = _paragraph(figures=(_supported("2%"),), citations=("e1",))
    third = _paragraph(
        figures=(_unsupported("3%"), _unsupported("4%", 8)), unavailable=("x2",)
    )
    # (1 + 1) + (0 + 0) + (2 + 1) = 5
    assert _output(first, second, third).unverified_count == 5


@pytest.mark.parametrize("has_gaps", [False, True])
def test_evidence_gap_flag_does_not_add_to_count(has_gaps):
    paragraph = _paragraph(figures=(_unsupported("9%"),), unavailable=("x1",))
    # 1 unsupported figure + 1 unavailable citation = 2
    assert _output(paragraph, has_gaps=has_gaps).unverified_count == 2


# NOT SETTLED: an unsupported backtest figure that was removed may or may not count, since it is unsupported but no longer displayed; should `unverified_count` include figures with `removed=True`?
# NOT SETTLED: the same unavailable ID can appear in several paragraphs; should it be counted once per report or once for each paragraph that lists it?

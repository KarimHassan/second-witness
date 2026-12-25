import pytest

from src.desk.markdown import FigureCheck, MarkdownOutput, MarkdownParagraph


def _figure(display):
    return FigureCheck(display=display, reference=None, role="unverified")


def _paragraph(figures=(), unavailable=(), citations=()):
    return MarkdownParagraph(
        text="Report paragraph.",
        citations=tuple(citations),
        figures=tuple(figures),
        unavailable_citations=tuple(unavailable),
    )


def _output(*paragraphs, has_gaps=False):
    return MarkdownOutput(paragraphs=tuple(paragraphs), has_gaps=has_gaps)


def test_no_paragraphs_counts_zero():
    # 0 figures + 0 unavailable citations = 0
    assert _output().unverified_count == 0


def test_paragraph_without_problems_counts_zero():
    # 0 unsupported figures + 0 unavailable citations = 0
    assert _output(_paragraph()).unverified_count == 0


def test_single_unsupported_figure():
    # 1 figure + 0 citations = 1
    assert _output(_paragraph(figures=[_figure("12%")])).unverified_count == 1


def test_single_unavailable_citation():
    # 0 figures + 1 citation = 1
    assert _output(_paragraph(unavailable=["E1"])).unverified_count == 1


def test_multiple_unsupported_figures():
    figures = [_figure("12%"), _figure("3.5x"), _figure("40 bps")]
    # 3 figures + 0 citations = 3
    assert _output(_paragraph(figures=figures)).unverified_count == 3


def test_multiple_unavailable_citations():
    # 0 figures + 3 distinct citations = 3
    assert _output(_paragraph(unavailable=["E1", "E2", "E3"])).unverified_count == 3


def test_figures_and_citations_are_added():
    paragraph = _paragraph(
        figures=[_figure("12%"), _figure("7 days")],
        unavailable=["E1", "E2", "E3"],
    )
    # 2 figures + 3 citations = 5
    assert _output(paragraph).unverified_count == 5


def test_counts_are_summed_across_paragraphs():
    first = _paragraph(figures=[_figure("12%")], unavailable=["E1"])
    second = _paragraph(figures=[_figure("8%"), _figure("9%")])
    third = _paragraph(unavailable=["E2", "E3"])
    # (1 + 1) + (2 + 0) + (0 + 2) = 6
    assert _output(first, second, third).unverified_count == 6


def test_available_citations_are_not_counted():
    paragraph = _paragraph(citations=["E1", "E2"], unavailable=["E9"])
    # 0 figures + 1 unavailable citation = 1; the 2 available citations add 0
    assert _output(paragraph).unverified_count == 1


@pytest.mark.parametrize("has_gaps", [False, True])
def test_evidence_gap_flag_is_not_a_figure_or_citation(has_gaps):
    paragraph = _paragraph(figures=[_figure("12%")], unavailable=["E1"])
    # 1 figure + 1 citation = 2, whether or not a gap is recorded
    assert _output(paragraph, has_gaps=has_gaps).unverified_count == 2


def test_paragraph_order_does_not_change_count():
    first = _paragraph(figures=[_figure("12%"), _figure("13%")])
    second = _paragraph(unavailable=["E1"])
    # 2 figures + 1 citation = 3 in either order
    assert _output(first, second).unverified_count == 3
    assert _output(second, first).unverified_count == 3


# NOT SETTLED: The role strings for supported and proposed figures are not listed, so exclusion of supported figures is untested here; which roles count as "unsupported", including proposed figures and removed backtest figures?
# NOT SETTLED: An unavailable citation ID may repeat within or across paragraphs; should the count include each occurrence or each distinct ID once?

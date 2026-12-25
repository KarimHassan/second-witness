# Coverage is limited to reports with no paragraphs. The outline does not show how to
# build a MarkdownParagraph or how it records figures and citations, so no test here
# checks that unsupported figures or unavailable citations are counted. Passing these
# tests is not evidence that unverified_count is correct for a non-empty report.

import pytest

from src.desk.markdown import MarkdownOutput


@pytest.mark.parametrize("has_gaps", [False, True])
def test_unverified_count_is_zero_without_paragraphs(has_gaps):
    report = MarkdownOutput(paragraphs=(), has_gaps=has_gaps)

    # 0 unsupported figures + 0 unavailable citations = 0
    # A recorded evidence gap is neither a figure nor a citation.
    assert report.unverified_count == 0


def test_unverified_count_returns_an_integer():
    report = MarkdownOutput(paragraphs=(), has_gaps=False)

    assert isinstance(report.unverified_count, int)


# NOT SETTLED: MarkdownParagraph's representation of unsupported figures and unavailable citations is not given; which fields or values identify each one?
# NOT SETTLED: the same unsupported figure or unavailable citation may appear more than once; should each occurrence count, or each distinct item only once?

import pytest

from src.desk.markdown import MarkdownOutput

# Coverage is limited to reports with no paragraphs: the fields of MarkdownParagraph
# are not documented here, so no figure or citation can be built without guessing.
# Passing these tests does not show that unsupported figures or unavailable
# citations are counted correctly.


@pytest.mark.parametrize("has_gaps", [False, True])
def test_unverified_count_is_zero_without_paragraphs(has_gaps):
    report = MarkdownOutput(paragraphs=(), has_gaps=has_gaps)

    # 0 unsupported figures + 0 unavailable citations = 0;
    # a recorded evidence gap is neither of these.
    assert report.unverified_count == 0


def test_unverified_count_is_an_integer():
    report = MarkdownOutput(paragraphs=(), has_gaps=False)

    # A count of 0 + 0 = 0 items, returned as int as annotated.
    assert isinstance(report.unverified_count, int)


# NOT SETTLED: MarkdownParagraph's construction and how it marks unsupported figures and unavailable citations are not given; which fields should tests populate?
# NOT SETTLED: a citation that is unavailable in several places could be counted once or per occurrence; does the count refer to distinct citations or to every appearance?

import pytest

from src.product.resources.skills import SkillSection


@pytest.mark.parametrize(
    "start, end, expected",
    [
        (0, 10, 10),  # 10 - 0 = 10
        (5, 12, 7),  # 12 - 5 = 7
        (100, 101, 1),  # 101 - 100 = 1
        (250, 1250, 1000),  # 1250 - 250 = 1000
        (1_000_000, 3_500_000, 2_500_000),  # 3500000 - 1000000 = 2500000
    ],
)
def test_chars_is_distance_between_offsets(start, end, expected):
    section = SkillSection(level=1, title="Title", start=start, end=end)
    assert section.chars == expected


def test_chars_counts_the_characters_of_the_spanned_text():
    heading = "# Top\n"  # 6 characters
    body = "abc\n"  # 4 characters
    document = "preamble\n" + heading + body + "# Next\n"
    start = 9  # len("preamble\n") = 9
    end = 19  # 9 + 6 + 4 = 19
    section = SkillSection(level=1, title="Top", start=start, end=end)
    assert section.chars == 10  # 19 - 9 = 10
    assert section.chars == len(document[start:end])


def test_chars_includes_nested_subsections():
    parent_text = "# A\nintro\n"  # 4 + 6 = 10 characters
    child_text = "## B\ndetail\n"  # 5 + 7 = 12 characters
    parent = SkillSection(level=1, title="A", start=0, end=22)  # 10 + 12 = 22
    child = SkillSection(level=2, title="B", start=10, end=22)
    assert parent.chars == 22  # 22 - 0 = 22
    assert child.chars == 12  # 22 - 10 = 12
    assert parent.chars == len(parent_text + child_text)


def test_chars_counts_characters_not_encoded_bytes():
    document = "# é\nμ😀\n"  # '#', ' ', 'é', '\n', 'μ', '😀', '\n' = 7 characters
    section = SkillSection(level=1, title="é", start=0, end=7)
    assert section.chars == 7  # 7 - 0 = 7
    assert section.chars == len(document)


@pytest.mark.parametrize("level", [1, 2, 6])
def test_chars_does_not_depend_on_heading_level(level):
    section = SkillSection(level=level, title="T", start=3, end=45)
    assert section.chars == 42  # 45 - 3 = 42


def test_chars_does_not_depend_on_title_or_summary():
    section = SkillSection(
        level=2,
        title="A much longer title than the span itself",
        start=20,
        end=28,
        summary="A summary that is also much longer than the span itself",
    )
    assert section.chars == 8  # 28 - 20 = 8

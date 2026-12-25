import pytest

from src.product.resources.skills import SkillSection


@pytest.mark.parametrize(
    "start, end, expected",
    [
        (0, 10, 10),  # 10 - 0 = 10
        (5, 12, 7),  # 12 - 5 = 7
        (100, 101, 1),  # 101 - 100 = 1
        (1234, 5678, 4444),  # 5678 - 1234 = 4444
        (1_000_000, 3_500_000, 2_500_000),  # 3500000 - 1000000 = 2500000
    ],
)
def test_chars_is_distance_between_offsets(start, end, expected):
    section = SkillSection(level=1, title="Title", start=start, end=end)

    assert section.chars == expected


@pytest.mark.parametrize("level", [1, 2, 3, 6])
def test_chars_does_not_depend_on_heading_level(level):
    section = SkillSection(level=level, title="Title", start=20, end=75)

    assert section.chars == 55  # 75 - 20 = 55


def test_chars_does_not_depend_on_title_or_summary():
    section = SkillSection(
        level=2,
        title="A considerably longer heading title than the span",
        start=3,
        end=11,
        summary="A summary that is also much longer than the span itself.",
    )

    assert section.chars == 8  # 11 - 3 = 8


def test_chars_includes_nested_subsections():
    parent_text = "# A\nintro\n"  # 4 + 6 = 10 characters
    child_text = "## B\nbody\n"  # 5 + 5 = 10 characters
    sibling_text = "# C\nend\n"  # 4 + 4 = 8 characters
    document = parent_text + child_text + sibling_text
    parent = SkillSection(level=1, title="A", start=0, end=20)  # 10 + 10 = 20
    child = SkillSection(level=2, title="B", start=10, end=20)

    assert parent.chars == 20  # 20 - 0 = 20, child included
    assert child.chars == 10  # 20 - 10 = 10
    assert parent.chars == len(document[parent.start:parent.end])


def test_chars_counts_characters_of_non_ascii_text():
    document = "# é\nñ 😀\n"  # "# é\n" = 4, "ñ 😀\n" = 4, total 8 characters
    section = SkillSection(level=1, title="é", start=0, end=len(document))

    assert section.chars == 8  # 8 - 0 = 8

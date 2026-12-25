import numpy as np
import pytest

from src.product.resources.skills import SkillSection


@pytest.mark.parametrize(
    "start, end, expected",
    [
        (0, 10, 10),                # 10 - 0 = 10
        (5, 17, 12),                # 17 - 5 = 12
        (100, 101, 1),              # 101 - 100 = 1
        (1234, 5678, 4444),         # 5678 - 1234 = 4444
        (10**9, 10**9 + 250, 250),  # (10**9 + 250) - 10**9 = 250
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
        title="A much longer heading title than the span itself",
        start=3,
        end=11,
        summary="A summary that is also much longer than the measured span.",
    )

    assert section.chars == 8  # 11 - 3 = 8


def test_chars_includes_nested_subsections():
    intro = "# Parent\nintro\n"    # 9 + 6 = 15 characters
    child = "## Child\nbody text\n"  # 9 + 10 = 19 characters
    document = intro + child

    parent_section = SkillSection(level=1, title="Parent", start=0, end=len(document))
    child_section = SkillSection(
        level=2, title="Child", start=len(intro), end=len(document)
    )

    assert parent_section.chars == 34  # 15 + 19 = 34
    assert child_section.chars == 19   # 34 - 15 = 19


def test_chars_counts_characters_of_non_ascii_text():
    prefix = "abc\n"               # 4 characters
    body = "# Étude\nnaïve café\n"  # 8 + 11 = 19 characters
    document = prefix + body

    section = SkillSection(level=1, title="Étude", start=len(prefix), end=len(document))

    assert section.chars == 19  # 23 - 4 = 19


def test_chars_accepts_numpy_integer_offsets():
    section = SkillSection(level=1, title="Title", start=np.int64(7), end=np.int64(49))

    assert section.chars == 42  # 49 - 7 = 42

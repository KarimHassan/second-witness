import pytest

from src.product.resources.skills import SkillSection


@pytest.mark.parametrize(
    "start, end, expected",
    [
        (0, 10, 10),  # 10 - 0 = 10
        (25, 100, 75),  # 100 - 25 = 75
        (7, 8, 1),  # 8 - 7 = 1
        (1_000, 251_000, 250_000),  # 251000 - 1000 = 250000
    ],
)
def test_chars_is_span_between_offsets(start, end, expected):
    section = SkillSection(level=2, title="Usage", start=start, end=end)

    assert section.chars == expected


def test_chars_includes_nested_subsections():
    # Document layout: parent spans 10..200, child 50..120 lies inside it.
    parent = SkillSection(level=1, title="Parent", start=10, end=200)
    child = SkillSection(level=2, title="Child", start=50, end=120)

    assert child.chars == 70  # 120 - 50 = 70
    # The nested child is not subtracted from the parent.
    assert parent.chars == 190  # 200 - 10 = 190


def test_chars_does_not_depend_on_level_title_or_summary():
    plain = SkillSection(level=1, title="A", start=5, end=45)
    detailed = SkillSection(
        level=6,
        title="A much longer heading title",
        start=5,
        end=45,
        summary="A summary that is longer than the section span itself, by design.",
    )

    assert plain.chars == 40  # 45 - 5 = 40
    assert detailed.chars == 40  # 45 - 5 = 40


def test_chars_matches_length_of_document_slice():
    heading = "# Title\n"  # 8 characters
    body = "body text\n"  # 10 characters
    document = "intro\n" + heading + body  # intro is 6 characters
    section = SkillSection(level=1, title="Title", start=6, end=24)

    assert len(document) == 24  # 6 + 8 + 10 = 24
    assert section.chars == 18  # 24 - 6 = 18, which is 8 + 10

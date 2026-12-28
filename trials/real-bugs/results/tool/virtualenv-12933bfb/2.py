import pytest

from virtualenv.config.convert import BoolType


def make_converter():
    return BoolType(bool, bool)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("yes", True),  # "yes" is a yes spelling -> True
        ("Yes", True),  # lower("Yes") = "yes" -> True
        ("YES", True),  # lower("YES") = "yes" -> True
        ("yEs", True),  # lower("yEs") = "yes" -> True
        ("no", False),  # "no" is a no spelling -> False
        ("No", False),  # lower("No") = "no" -> False
        ("NO", False),  # lower("NO") = "no" -> False
        ("nO", False),  # lower("nO") = "no" -> False
    ],
)
def test_yes_and_no_ignore_case(text, expected):
    assert make_converter().convert(text) is expected


def test_every_accepted_spelling_maps_to_its_documented_boolean():
    converter = make_converter()
    assert converter.BOOLEAN_STATES
    for spelling, expected in converter.BOOLEAN_STATES.items():
        # expected value is the documented mapping entry for this spelling
        assert converter.convert(spelling) is expected


def test_every_accepted_spelling_ignores_case():
    converter = make_converter()
    for spelling, expected in converter.BOOLEAN_STATES.items():
        # changing case must not change the mapped value
        assert converter.convert(spelling.upper()) is expected
        assert converter.convert(spelling.capitalize()) is expected


def test_accepted_spellings_cover_both_booleans():
    states = make_converter().BOOLEAN_STATES
    # yes spellings -> True, no spellings -> False, so both values occur
    assert set(states.values()) == {True, False}


@pytest.mark.parametrize("text", ["maybe", "banana", "yesno", "2"])
def test_unrecognized_text_raises_value_error(text):
    with pytest.raises(ValueError):
        make_converter().convert(text)


# NOT SETTLED: whether surrounding whitespace is ignored (e.g. " yes "), should such text convert or raise ValueError?
# NOT SETTLED: the "usual" spellings are not listed beyond yes and no, which others (e.g. true/false, on/off, 1/0, y/n) must be accepted?

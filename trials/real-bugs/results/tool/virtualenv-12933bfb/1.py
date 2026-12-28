import pytest

from virtualenv.config.convert import BoolType


@pytest.fixture
def converter():
    return BoolType(bool, bool)


@pytest.mark.parametrize("text", ["yes", "YES", "Yes", "yEs"])
def test_yes_is_true_ignoring_case(converter, text):
    # case is ignored, so each is "yes" -> True
    assert converter.convert(text) is True


@pytest.mark.parametrize("text", ["no", "NO", "No", "nO"])
def test_no_is_false_ignoring_case(converter, text):
    # case is ignored, so each is "no" -> False
    assert converter.convert(text) is False


def test_every_documented_state_converts_to_its_mapped_value(converter):
    for spelling, expected in converter.BOOLEAN_STATES.items():
        # expected is the boolean that BOOLEAN_STATES assigns to this spelling
        for variant in (spelling, spelling.lower(), spelling.upper(), spelling.title()):
            assert converter.convert(variant) is expected, variant


def test_states_cover_both_booleans(converter):
    # accepted yes and no spellings must include both True and False
    assert set(converter.BOOLEAN_STATES.values()) == {True, False}


@pytest.mark.parametrize("text", ["maybe", "banana", "yesno", "not a boolean", "2"])
def test_unrecognized_text_raises_value_error(converter, text):
    # none of these is a yes or no spelling -> ValueError
    with pytest.raises(ValueError):
        converter.convert(text)


# NOT SETTLED: "the usual yes and no spellings" does not list them, so which of inputs such as "y", "n", "t", "f", "1", "0", "on" or "off" must be accepted, and with what value?
# NOT SETTLED: it is not said whether surrounding whitespace is ignored, so should " yes " or "no\n" convert or raise ValueError?

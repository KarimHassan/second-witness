import types

import pytest

from pyparsing import Literal, Word, nums, one_of
from pyparsing.core import ParserElement

EXAMPLE = "This, this?, this sentence, is badly punctuated!"


def punctuation():
    return one_of(list(".,;:/-!?"))


def test_separator_is_parser_element():
    assert isinstance(punctuation(), ParserElement)  # one_of builds an expression


def test_returns_generator():
    result = Literal(",").split("a,b")
    assert isinstance(result, types.GeneratorType)  # documented "Generator method"


def test_documented_example():
    result = list(punctuation().split(EXAMPLE))
    # 5 separators (, ? , , !) give 5 + 1 = 6 pieces
    assert result == ["This", " this", "", " this sentence", " is badly punctuated", ""]


def test_documented_example_with_separators():
    result = list(punctuation().split(EXAMPLE, include_separators=True))
    # 6 pieces + 5 separators = 11 items, alternating
    assert result == [
        "This", ",", " this", "?", "", ",", " this sentence", ",",
        " is badly punctuated", "!", "",
    ]


@pytest.mark.parametrize(
    "maxsplit, expected",
    [
        (1, ["a", "b,c,d"]),  # 1 split gives 2 pieces
        (2, ["a", "b", "c,d"]),  # 2 splits give 3 pieces
        (3, ["a", "b", "c", "d"]),  # 3 splits give 4 pieces
        (10, ["a", "b", "c", "d"]),  # only 3 separators, so 3 + 1 = 4 pieces
    ],
)
def test_maxsplit(maxsplit, expected):
    assert list(Literal(",").split("a,b,c,d", maxsplit=maxsplit)) == expected


def test_maxsplit_with_separators():
    result = list(Literal(",").split("a,b,c,d", maxsplit=2, include_separators=True))
    # 2 splits: 3 pieces + 2 separators = 5 items
    assert result == ["a", ",", "b", ",", "c,d"]


def test_no_separator_found():
    # 0 separators give 0 + 1 = 1 piece
    assert list(Literal(",").split("abc def")) == ["abc def"]


def test_no_separator_found_with_include_separators():
    # 0 separators: 1 piece + 0 separators
    assert list(Literal(",").split("abc", include_separators=True)) == ["abc"]


def test_leading_separator():
    # 1 separator gives 2 pieces; nothing precedes it
    assert list(Literal(",").split(",abc")) == ["", "abc"]


def test_consecutive_separators():
    # 2 separators give 3 pieces; the middle one is empty
    assert list(Literal(",").split("a,,b")) == ["a", "", "b"]


def test_multicharacter_separator():
    # 2 occurrences of "::" give 3 pieces
    assert list(Literal("::").split("ab::cd::ef")) == ["ab", "cd", "ef"]


def test_variable_length_separator_text_included():
    result = list(Word(nums).split("ab12cd345ef", include_separators=True))
    # matches "12" and "345": 3 pieces + 2 separators = 5 items
    assert result == ["ab", "12", "cd", "345", "ef"]


def test_whitespace_around_separator_stays_in_pieces():
    # only "," matches, so the spaces on both sides belong to the pieces
    assert list(Literal(",").split("a , b")) == ["a ", " b"]


def test_multi_token_separator_includes_whole_matching_text():
    separator = Literal("<") + Literal(">")
    result = list(separator.split("a<>b", include_separators=True))
    # the matching text is "<" + ">" = "<>"
    assert result == ["a", "<>", "b"]


def test_pieces_and_separators_rebuild_input():
    result = list(punctuation().split(EXAMPLE, include_separators=True))
    # pieces and separators cover the whole input with no gaps or overlap
    assert "".join(result) == EXAMPLE


# NOT SETTLED: tabs in the input, since parsing expands them to spaces by default; should the yielded pieces keep the original tabs or contain the expanded spaces?
# NOT SETTLED: separators whose parse actions change the tokens; does include_separators yield the original matched input text or the transformed token?

import inspect

import pytest

from pyparsing import one_of
from pyparsing.core import Literal, ParserElement, Word

TEXT = "This, this?, this sentence, is badly punctuated!"


def punctuation():
    return one_of(list(".,;:/-!?"))


def test_expression_is_parser_element_and_split_returns_generator():
    sep = Literal(",")
    assert isinstance(sep, ParserElement)
    assert inspect.isgenerator(sep.split("a,b"))


def test_documented_example():
    # separators in order: , ? , , !  -> 5 splits -> 6 pieces
    expected = ["This", " this", "", " this sentence", " is badly punctuated", ""]
    assert list(punctuation().split(TEXT)) == expected


def test_documented_example_with_separators():
    # 6 pieces + 5 separators = 11 items, alternating
    expected = [
        "This", ",", " this", "?", "", ",", " this sentence", ",",
        " is badly punctuated", "!", "",
    ]
    assert list(punctuation().split(TEXT, include_separators=True)) == expected


def test_maxsplit_one():
    # 1 split -> 2 pieces; the second is the untouched remainder
    expected = ["This", " this?, this sentence, is badly punctuated!"]
    assert list(punctuation().split(TEXT, maxsplit=1)) == expected


def test_maxsplit_two():
    # splits at first "," and "?" -> 3 pieces
    expected = ["This", " this", ", this sentence, is badly punctuated!"]
    assert list(punctuation().split(TEXT, maxsplit=2)) == expected


def test_maxsplit_with_separators():
    # 1 split -> piece, separator, remainder
    expected = ["a", ",", "b,c"]
    result = Literal(",").split("a,b,c", maxsplit=1, include_separators=True)
    assert list(result) == expected


def test_maxsplit_larger_than_number_of_separators():
    # 2 separators, limit 10 -> only 2 splits -> 3 pieces
    assert list(Literal(",").split("a,b,c", maxsplit=10)) == ["a", "b", "c"]


def test_no_separator_present():
    # 0 splits -> 1 piece, the whole input
    assert list(Literal(",").split("abc def")) == ["abc def"]


def test_leading_and_trailing_separators():
    # 2 separators -> 3 pieces: before first "", middle "a", after last ""
    assert list(Literal(",").split(",a,")) == ["", "a", ""]


def test_whitespace_around_separator_stays_in_pieces():
    # text left of "," is "a " and text right of it is " b"
    assert list(Literal(",").split("a , b")) == ["a ", " b"]


def test_multicharacter_separator():
    # "--" occurs twice -> 3 pieces; the single "-" is not a separator
    assert list(Literal("--").split("a--b-c--d")) == ["a", "b-c", "d"]


def test_variable_length_separator():
    # digit runs "12" and "345" are the separators -> 3 pieces + 2 separators
    result = Word("0123456789").split("ab12cd345ef", include_separators=True)
    assert list(result) == ["ab", "12", "cd", "345", "ef"]


def test_composite_separator_includes_all_matching_text():
    # the separator matches the 2 characters "<>", so all of it is the matching text
    sep = Literal("<") + Literal(">")
    result = sep.split("a<>b", include_separators=True)
    assert list(result) == ["a", "<>", "b"]


# NOT SETTLED: tabs in the input (e.g. "a\tb,c"), since parsing can expand tabs to spaces, should the returned pieces keep the original tabs or contain the expanded spaces?

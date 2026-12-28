from fractions import Fraction
from xml.etree.ElementTree import fromstring

import pytest

from music21.musicxml.xmlToM21 import MeasureParser


def make_parser(divisions):
    mp = MeasureParser()
    mp.parseAttributesTag(
        fromstring(f'<attributes><divisions>{divisions}</divisions></attributes>')
    )
    return mp


def forward(duration, extra=''):
    return fromstring(f'<forward><duration>{duration}</duration>{extra}</forward>')


@pytest.mark.parametrize(
    'divisions, duration, expected',
    [
        (1, 1, Fraction(1)),              # 1 / 1 = 1 quarter
        (1, 4, Fraction(4)),              # 4 / 1 = 4 quarters
        (2, 1, Fraction(1, 2)),           # 1 / 2 = eighth
        (4, 6, Fraction(3, 2)),           # 6 / 4 = 1.5 quarters
        (8, 1, Fraction(1, 8)),           # 1 / 8 = thirty-second
        (10080, 40320, Fraction(4)),      # 40320 / 10080 = 4 quarters
        (10080, 5040, Fraction(1, 2)),    # 5040 / 10080 = 0.5 quarter
    ],
)
def test_forward_advances_by_duration_over_divisions(divisions, duration, expected):
    mp = make_parser(divisions)
    mp.xmlForward(forward(duration))
    assert float(mp.offsetMeasureNote) == pytest.approx(float(expected))


@pytest.mark.parametrize(
    'divisions, duration, expected',
    [
        (3, 1, Fraction(1, 3)),     # 1 / 3 = one triplet eighth
        (3, 2, Fraction(2, 3)),     # 2 / 3 = two triplet eighths
        (5, 1, Fraction(1, 5)),     # 1 / 5 = one quintuplet sixteenth
        (6, 7, Fraction(7, 6)),     # 7 / 6 quarters
    ],
)
def test_forward_handles_tuplet_durations(divisions, duration, expected):
    mp = make_parser(divisions)
    mp.xmlForward(forward(duration))
    assert float(mp.offsetMeasureNote) == pytest.approx(float(expected))


def test_forward_adds_to_existing_offset():
    mp = make_parser(2)
    mp.offsetMeasureNote = 1.5
    mp.xmlForward(forward(3))
    # 1.5 + 3 / 2 = 3.0
    assert float(mp.offsetMeasureNote) == pytest.approx(3.0)


def test_successive_forwards_accumulate():
    mp = make_parser(4)
    mp.xmlForward(forward(4))
    mp.xmlForward(forward(2))
    mp.xmlForward(forward(1))
    # 4/4 + 2/4 + 1/4 = 1.75
    assert float(mp.offsetMeasureNote) == pytest.approx(1.75)


def test_three_triplet_forwards_make_one_quarter():
    mp = make_parser(3)
    for _ in range(3):
        mp.xmlForward(forward(1))
    # 3 * (1 / 3) = 1
    assert float(mp.offsetMeasureNote) == pytest.approx(1.0)


def test_forward_with_voice_and_staff_advances_offset():
    mp = make_parser(2)
    mp.xmlForward(forward(4, '<voice>1</voice><staff>1</staff>'))
    # 4 / 2 = 2 quarters
    assert float(mp.offsetMeasureNote) == pytest.approx(2.0)


def test_forward_uses_most_recent_divisions():
    mp = make_parser(2)
    mp.xmlForward(forward(2))
    mp.parseAttributesTag(fromstring('<attributes><divisions>8</divisions></attributes>'))
    mp.xmlForward(forward(2))
    # 2/2 + 2/8 = 1.25
    assert float(mp.offsetMeasureNote) == pytest.approx(1.25)


# NOT SETTLED: the documentation mentions only the offset change; should a <forward> also insert an object (such as a hidden rest) into the measure or voice to fill the gap?

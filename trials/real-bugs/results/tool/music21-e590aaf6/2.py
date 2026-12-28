import xml.etree.ElementTree as ET

import pytest

from music21.musicxml.xmlToM21 import MeasureParser


def make_parser(divisions, start=0.0):
    # MusicXML <divisions> is the number of duration units per quarter note.
    # music21 measures offsets in quarter lengths.
    mp = MeasureParser()
    mp.parseAttributesTag(
        ET.fromstring(f'<attributes><divisions>{divisions}</divisions></attributes>')
    )
    mp.offsetMeasureNote = start
    return mp


def forward_tag(duration, extra=''):
    return ET.fromstring(f'<forward><duration>{duration}</duration>{extra}</forward>')


@pytest.mark.parametrize(
    'divisions, duration, expected',
    [
        (1, 1, 1.0),            # 1 / 1 = 1 quarter
        (1, 4, 4.0),            # 4 / 1 = 4 quarters
        (4, 4, 1.0),            # 4 / 4 = 1 quarter
        (4, 2, 0.5),            # 2 / 4 = eighth
        (4, 1, 0.25),           # 1 / 4 = sixteenth
        (4, 6, 1.5),            # 6 / 4 = dotted quarter
        (8, 16, 2.0),           # 16 / 8 = half
        (480, 1680, 3.5),       # 1680 / 480 = 3.5
        (10080, 5040, 0.5),     # 5040 / 10080 = 0.5
    ],
)
def test_forward_advances_by_duration_over_divisions(divisions, duration, expected):
    mp = make_parser(divisions)
    mp.xmlForward(forward_tag(duration))
    assert float(mp.offsetMeasureNote) == pytest.approx(expected)


@pytest.mark.parametrize(
    'divisions, duration, expected',
    [
        (3, 1, 1 / 3),      # triplet eighth: 1 / 3
        (3, 2, 2 / 3),      # 2 / 3
        (5, 1, 1 / 5),      # quintuplet unit: 1 / 5
        (6, 1, 1 / 6),      # triplet sixteenth: 1 / 6
        (7, 3, 3 / 7),      # 3 / 7
    ],
)
def test_forward_handles_tuplet_divisions(divisions, duration, expected):
    mp = make_parser(divisions)
    mp.xmlForward(forward_tag(duration))
    assert float(mp.offsetMeasureNote) == pytest.approx(expected)


def test_forward_adds_to_existing_offset():
    mp = make_parser(2, start=1.5)
    mp.xmlForward(forward_tag(3))
    # 1.5 + 3 / 2 = 3.0
    assert float(mp.offsetMeasureNote) == pytest.approx(3.0)


def test_consecutive_forwards_accumulate():
    mp = make_parser(4)
    mp.xmlForward(forward_tag(4))
    mp.xmlForward(forward_tag(2))
    mp.xmlForward(forward_tag(1))
    # (4 + 2 + 1) / 4 = 1.75
    assert float(mp.offsetMeasureNote) == pytest.approx(1.75)


def test_three_triplet_forwards_make_one_quarter():
    mp = make_parser(3)
    for _ in range(3):
        mp.xmlForward(forward_tag(1))
    # 3 * (1 / 3) = 1
    assert float(mp.offsetMeasureNote) == pytest.approx(1.0)


def test_forward_with_voice_and_staff_advances_offset():
    mp = make_parser(4, start=1.0)
    mp.xmlForward(forward_tag(8, '<voice>2</voice><staff>2</staff>'))
    # 1.0 + 8 / 4 = 3.0
    assert float(mp.offsetMeasureNote) == pytest.approx(3.0)


def test_forward_uses_most_recent_divisions():
    mp = make_parser(2)
    mp.xmlForward(forward_tag(2))
    mp.parseAttributesTag(ET.fromstring('<attributes><divisions>8</divisions></attributes>'))
    mp.xmlForward(forward_tag(2))
    # 2 / 2 + 2 / 8 = 1.25
    assert float(mp.offsetMeasureNote) == pytest.approx(1.25)


def test_backup_reverses_forward():
    mp = make_parser(4, start=2.0)
    mp.xmlForward(forward_tag(6))
    mp.xmlBackup(ET.fromstring('<backup><duration>6</duration></backup>'))
    # 2.0 + 6 / 4 - 6 / 4 = 2.0
    assert float(mp.offsetMeasureNote) == pytest.approx(2.0)


# NOT SETTLED: the documentation only mentions changing offsetMeasureNote; should <forward> also insert anything, such as a hidden spacer rest, into the measure or voice?

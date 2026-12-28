import xml.etree.ElementTree as ET

import pytest

from music21 import converter, instrument, interval, stream
from music21.musicxml.xmlToM21 import MusicXMLImporter, PartParser


def _transpose(diatonic, chromatic):
    return (f'<transpose><diatonic>{diatonic}</diatonic>'
            f'<chromatic>{chromatic}</chromatic></transpose>')


def _score(first, second=''):
    note_xml = ('<note><pitch><step>C</step><octave>4</octave></pitch>'
                '<duration>4</duration><type>whole</type></note>')
    second_attributes = f'<attributes>{second}</attributes>' if second else ''
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>Clarinet</part-name>'
        '</score-part></part-list>'
        '<part id="P1">'
        '<measure number="1"><attributes><divisions>1</divisions>'
        '<time><beats>4</beats><beat-type>4</beat-type></time>'
        f'{first}</attributes>{note_xml}</measure>'
        f'<measure number="2">{second_attributes}{note_xml}</measure>'
        '</part></score-partwise>'
    )


def _instruments(xml_text):
    score = converter.parse(xml_text, format='musicxml')
    part = score.parts[0]
    return list(part.flatten().getElementsByClass(instrument.Instrument))


def _names(instruments):
    return [i.transposition.directedName
            for i in instruments if i.transposition is not None]


def _snapshot(parser):
    """Record the parser's state without relying on particular attribute names."""
    state = {}
    for name, value in vars(parser).items():
        if isinstance(value, stream.Stream):
            state[name] = (id(value), tuple(
                (id(e), e.offset, id(getattr(e, 'transposition', None)))
                for e in value.recurse()
            ))
        elif isinstance(value, (list, tuple)):
            state[name] = (id(value), tuple(id(e) for e in value))
        else:
            state[name] = id(value)
    return state


def test_none_on_fresh_parser_does_nothing():
    parser = PartParser()
    before = _snapshot(parser)
    parser.updateTransposition(None)
    assert _snapshot(parser) == before


def test_none_on_configured_parser_does_nothing():
    mx_part = ET.fromstring('<part id="P1"/>')
    mx_score_part = ET.fromstring(
        '<score-part id="P1"><part-name>Clarinet</part-name></score-part>')
    parser = PartParser(mx_part, mx_score_part, parent=MusicXMLImporter())
    before = _snapshot(parser)
    parser.updateTransposition(None)
    assert _snapshot(parser) == before


@pytest.mark.parametrize(
    'diatonic, chromatic, expected',
    [
        # 1 diatonic step down = a second; 2 semitones down = major: M-2
        (-1, -2, 'M-2'),
        # 4 diatonic steps down = a fifth; 7 semitones down = perfect: P-5
        (-4, -7, 'P-5'),
        # 2 diatonic steps up = a third; 3 semitones up = minor: m3
        (2, 3, 'm3'),
    ],
)
def test_transposition_reaches_part_instrument_list(diatonic, chromatic, expected):
    found = _names(_instruments(_score(_transpose(diatonic, chromatic))))
    assert expected in found
    assert set(found) == {expected}


def test_change_of_transposition_is_reflected_in_instrument_list():
    instruments = _instruments(_score(_transpose(-1, -2), _transpose(2, 3)))
    found = _names(instruments)
    # measure 1: (-1 step, -2 semitones) = M-2
    assert found[0] == 'M-2'
    # measure 2: (+2 steps, +3 semitones) = m3
    assert found[-1] == 'm3'


def test_change_does_not_overwrite_earlier_transposition():
    instruments = _instruments(_score(_transpose(-1, -2), _transpose(-5, -9)))
    # M-2 from measure 1; 5 steps down = sixth, 9 semitones down = major: M-6
    assert {'M-2', 'M-6'} <= set(_names(instruments))


def test_direct_call_with_none_after_building_interval_keeps_argument_type():
    parser = PartParser()
    before = _snapshot(parser)
    result = parser.updateTransposition(None)
    # "does nothing": no return value and no state change
    assert result is None
    assert _snapshot(parser) == before
    # sanity check of the interval notation used above: M-2 is -2 semitones
    assert interval.Interval('M-2').semitones == -2


# LOOKS WRONG: "If `measureParser.transposition` is None, does nothing", but the method takes `newTransposition` and no measureParser; I would expect "If `newTransposition` is None", which is what the tests assume.

# NOT SETTLED: The effect on the instrument list is not described; on a change, should the current instrument be modified or a new one inserted, and at what offset?
# NOT SETTLED: A restated, unchanged transposition has two sensible results; should it add another instrument or be ignored?

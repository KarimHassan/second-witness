import xml.etree.ElementTree as ET

import pytest
from music21 import instrument, interval, stream

from music21.musicxml.xmlToM21 import MusicXMLImporter, PartParser


def transpose_xml(diatonic, chromatic):
    return (f'<transpose><diatonic>{diatonic}</diatonic>'
            f'<chromatic>{chromatic}</chromatic></transpose>')


def make_parser(*transposes):
    """Build a PartParser with one measure per entry ('' means no <transpose>)."""
    measures = ''
    for number, transpose in enumerate(transposes, start=1):
        divisions = '<divisions>1</divisions>' if number == 1 else ''
        measures += (
            f'<measure number="{number}">'
            f'<attributes>{divisions}{transpose}</attributes>'
            '<note><pitch><step>C</step><octave>4</octave></pitch>'
            '<duration>4</duration><type>whole</type></note>'
            '</measure>'
        )
    mx_part = ET.fromstring(f'<part id="P1">{measures}</part>')
    mx_score_part = ET.fromstring(
        '<score-part id="P1"><part-name>Clarinet</part-name>'
        '<score-instrument id="P1-I1"><instrument-name>Clarinet</instrument-name>'
        '</score-instrument></score-part>'
    )
    return PartParser(mx_part, mx_score_part, parent=MusicXMLImporter())


def part_instruments(parser):
    """All instruments held in any stream that the parser holds."""
    found = {}
    for value in vars(parser).values():
        if isinstance(value, stream.Stream):
            for inst in value.recurse().getElementsByClass(instrument.Instrument):
                found[id(inst)] = inst
    return list(found.values())


def transposition_names(parser):
    return [i.transposition.directedName
            for i in part_instruments(parser)
            if i.transposition is not None]


def snapshot(parser):
    return sorted(
        (id(i),
         i.transposition.directedName if i.transposition is not None else '')
        for i in part_instruments(parser)
    )


def test_none_on_fresh_parser_does_nothing():
    parser = make_parser('')
    attributes_before = {name: id(value) for name, value in vars(parser).items()}
    instruments_before = snapshot(parser)

    parser.updateTransposition(None)

    assert {name: id(value) for name, value in vars(parser).items()} == attributes_before
    assert snapshot(parser) == instruments_before


@pytest.mark.parametrize('transpose', [
    '',
    transpose_xml(-1, -2),  # 1 step down, 2 semitones down = M-2
])
def test_none_after_parse_leaves_instruments_unchanged(transpose):
    parser = make_parser(transpose)
    parser.parse()
    before = snapshot(parser)

    parser.updateTransposition(None)

    assert snapshot(parser) == before


@pytest.mark.parametrize('name, semitones', [
    ('M-2', -2),  # major second down: -2 semitones
    ('M-6', -9),  # major sixth down: -9 semitones
    ('P5', 7),    # perfect fifth up: +7 semitones
])
def test_new_transposition_reaches_part_instruments(name, semitones):
    parser = make_parser('')
    parser.parse()

    parser.updateTransposition(interval.Interval(name))

    matches = [i for i in part_instruments(parser)
               if i.transposition is not None
               and i.transposition.directedName == name]
    assert matches
    assert matches[0].transposition.semitones == semitones


def test_parsed_transposition_appears_on_instrument():
    # diatonic -1 (a second), chromatic -2 (major, downward) = M-2
    parser = make_parser(transpose_xml(-1, -2))
    parser.parse()

    assert 'M-2' in transposition_names(parser)


def test_mid_part_change_keeps_old_and_adds_new_transposition():
    # measure 1: diatonic -1, chromatic -2 = M-2
    # measure 2: diatonic -5, chromatic -9 = M-6
    # Measure 1 is still written in M-2, so both must be represented.
    parser = make_parser(transpose_xml(-1, -2), transpose_xml(-5, -9))
    parser.parse()

    names = transposition_names(parser)
    assert 'M-2' in names
    assert 'M-6' in names


# LOOKS WRONG: "If `measureParser.transposition` is None, does nothing", I would expect "If `newTransposition` is None", because the signature takes newTransposition and no measureParser.

# NOT SETTLED: the "effect on the Part's instrument list" is not defined: should the current instrument be changed in place or a copy added (and at what offset), depending on whether it already has a different or identical transposition?

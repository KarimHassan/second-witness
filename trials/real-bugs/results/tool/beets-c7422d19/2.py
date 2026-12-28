import os
import struct

import pytest

from beets.util.extension import remux_mpeglayer3_wav

# MPEG-1 Layer III, 128 kbit/s, 44100 Hz, stereo, no CRC, no padding
FRAME_HEADER = b"\xff\xfb\x90\x00"
# floor(144 * 128000 / 44100) = floor(417.96) = 417 bytes
FRAME_LEN = 417


def make_frames(count=20):
    # 4 header bytes + 32 zeroed side-info bytes + 417 - 4 - 32 = 381 filler bytes
    return [
        FRAME_HEADER + bytes(32) + bytes([i + 1]) * (FRAME_LEN - 4 - 32)
        for i in range(count)
    ]


def chunk(tag, payload):
    # RIFF chunks are word aligned; the pad byte is not counted in the size
    pad = b"\x00" * (len(payload) % 2)
    return tag + struct.pack("<I", len(payload)) + payload + pad


def riff_wave(*chunks):
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def mp3_fmt():
    # WAVEFORMATEX: tag, channels, rate, 128000 / 8 = 16000 bytes/s,
    # block align 1, bits 0, cbSize 12
    base = struct.pack("<HHIIHHH", 0x0055, 2, 44100, 16000, 1, 0, 12)
    # MPEGLAYER3 extension: wID, fdwFlags, nBlockSize, nFramesPerBlock, delay
    extra = struct.pack("<HIHHH", 1, 2, FRAME_LEN, 1, 1393)
    return chunk(b"fmt ", base + extra)


def mp3_wav(frames, extra_chunks=()):
    # 1152 samples per MPEG-1 Layer III frame
    fact = chunk(b"fact", struct.pack("<I", 1152 * len(frames)))
    data = chunk(b"data", b"".join(frames))
    return riff_wave(mp3_fmt(), fact, *extra_chunks, data)


def plain_wav(format_tag, bits):
    # block align = 2 channels * bits / 8; byte rate = 44100 * block align
    align = 2 * bits // 8
    fmt = struct.pack("<HHIIHH", format_tag, 2, 44100, 44100 * align, align, bits)
    # 1000 sample frames of silence
    return riff_wave(chunk(b"fmt ", fmt), chunk(b"data", bytes(1000 * align)))


def write(tmp_path, name, content):
    target = tmp_path / name
    target.write_bytes(content)
    return target


def read_result(result):
    with open(result, "rb") as handle:
        return handle.read()


def assert_frames_in_order(output, frames):
    # A remuxer may add tags or an info frame, so require every original
    # frame to be present intact and in order, not byte-for-byte file equality.
    position = 0
    for frame in frames:
        found = output.find(frame, position)
        assert found >= 0
        position = found + len(frame)


@pytest.mark.parametrize("convert", [str, os.fsencode], ids=["str", "bytes"])
def test_mp3_wav_is_extracted_to_new_mp3(tmp_path, convert):
    frames = make_frames()
    source = write(tmp_path, "song.wav", mp3_wav(frames))

    result = remux_mpeglayer3_wav(convert(source))

    assert result is not None
    assert os.fsdecode(result).lower().endswith(".mp3")
    assert os.fsdecode(result) != str(source)
    assert os.path.isfile(result)
    output = read_result(result)
    assert not output.startswith(b"RIFF")
    assert_frames_in_order(output, frames)


def test_extracted_file_holds_only_the_stream_not_the_wav_container(tmp_path):
    frames = make_frames()
    source = write(tmp_path, "song.wav", mp3_wav(frames))

    result = remux_mpeglayer3_wav(str(source))

    assert result is not None
    output = read_result(result)
    assert b"WAVEfmt " not in output
    # stream is 20 * 417 = 8340 bytes
    assert len(output) >= 8340


def test_chunk_between_fmt_and_data_is_not_part_of_stream(tmp_path):
    frames = make_frames()
    marker = b"NOT-AUDIO-MARKER"
    extra = chunk(b"JUNK", marker)
    source = write(tmp_path, "song.wav", mp3_wav(frames, extra_chunks=(extra,)))

    result = remux_mpeglayer3_wav(str(source))

    assert result is not None
    output = read_result(result)
    assert marker not in output
    assert_frames_in_order(output, frames)


def test_odd_length_data_chunk_is_extracted(tmp_path):
    # 21 * 417 = 8757 bytes, odd, so the data chunk carries a pad byte
    frames = make_frames(21)
    source = write(tmp_path, "song.wav", mp3_wav(frames))

    result = remux_mpeglayer3_wav(str(source))

    assert result is not None
    assert_frames_in_order(read_result(result), frames)


def test_source_wav_is_left_unchanged(tmp_path):
    content = mp3_wav(make_frames())
    source = write(tmp_path, "song.wav", content)

    remux_mpeglayer3_wav(str(source))

    assert source.read_bytes() == content


@pytest.mark.parametrize(
    "format_tag, bits",
    [
        (0x0001, 16),  # PCM
        (0x0003, 32),  # IEEE float
        (0x0006, 8),  # A-law
        (0x0007, 8),  # mu-law
    ],
)
def test_non_mpeglayer3_wav_returns_none(tmp_path, format_tag, bits):
    content = plain_wav(format_tag, bits)
    source = write(tmp_path, "song.wav", content)

    assert remux_mpeglayer3_wav(str(source)) is None
    assert source.read_bytes() == content
    assert not list(tmp_path.glob("*.mp3"))


def test_bare_mp3_stream_is_not_a_wav_and_returns_none(tmp_path):
    content = b"".join(make_frames())
    source = write(tmp_path, "song.mp3", content)

    assert remux_mpeglayer3_wav(str(source)) is None
    assert source.read_bytes() == content


def test_non_audio_file_with_wav_extension_returns_none(tmp_path):
    source = write(tmp_path, "song.wav", b"this is plain text, not audio\n" * 20)

    assert remux_mpeglayer3_wav(str(source)) is None
    assert not list(tmp_path.glob("*.mp3"))


# NOT SETTLED: an .mp3 with the same stem may already exist beside the WAV; should it be preserved under another name, overwritten, or cause None?
# NOT SETTLED: the location of the new file is unstated; should it be beside the source WAV or in a temporary directory?

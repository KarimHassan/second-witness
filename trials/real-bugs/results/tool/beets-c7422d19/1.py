import os
import struct
from pathlib import Path

import numpy as np
import pytest

from beets.util.extension import remux_mpeglayer3_wav

SAMPLE_RATE = 44100
BITRATE = 128000
# MPEG-1 Layer III frame length without padding:
# floor(144 * 128000 / 44100) = floor(417.96) = 417 bytes
FRAME_LEN = 144 * BITRATE // SAMPLE_RATE


def make_mp3_stream(n_frames=40, seed=0):
    """Silent MP3 frames with distinctive ancillary bytes."""
    rng = np.random.default_rng(seed)
    # MPEG-1, Layer III, no CRC, 128 kbps, 44.1 kHz, stereo
    header = b"\xff\xfb\x90\x00"
    # Stereo MPEG-1 side information is 32 bytes. All zeros means silence.
    side_info = bytes(32)
    # 417 - 4 - 32 = 381 bytes of ancillary data. Values stay below 0xFF,
    # so they cannot imitate a frame sync word.
    n_fill = FRAME_LEN - len(header) - len(side_info)
    return b"".join(
        header + side_info + rng.integers(1, 127, n_fill, dtype=np.uint8).tobytes()
        for _ in range(n_frames)
    )


def chunk(tag, payload):
    pad = b"\x00" if len(payload) % 2 else b""
    return tag + struct.pack("<I", len(payload)) + payload + pad


def riff_wave(*chunks):
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def mp3_fmt_chunk():
    # WAVEFORMATEX: tag, channels, rate, bytes/s (128000 / 8 = 16000),
    # block align, bits per sample, cbSize = 12
    base = struct.pack("<HHIIHHH", 0x0055, 2, SAMPLE_RATE, BITRATE // 8, 1, 0, 12)
    # MPEGLAYER3WAVEFORMAT: wID, fdwFlags, nBlockSize, nFramesPerBlock, delay
    extra = struct.pack("<HIHHH", 1, 2, FRAME_LEN, 1, 1393)
    return chunk(b"fmt ", base + extra)


def mp3_wav(stream, leading=()):
    # 1152 samples per MPEG-1 Layer III frame
    n_samples = len(stream) // FRAME_LEN * 1152
    return riff_wave(
        *leading,
        mp3_fmt_chunk(),
        chunk(b"fact", struct.pack("<I", n_samples)),
        chunk(b"data", stream),
    )


def plain_wav(format_tag, bits, data):
    block_align = 2 * bits // 8
    fmt = struct.pack(
        "<HHIIHH",
        format_tag,
        2,
        SAMPLE_RATE,
        SAMPLE_RATE * block_align,
        block_align,
        bits,
    )
    return riff_wave(chunk(b"fmt ", fmt), chunk(b"data", data))


def write(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    return path


def read_result(result):
    assert result is not None
    return Path(os.fsdecode(result)).read_bytes()


@pytest.mark.parametrize("convert", [str, os.fsencode, Path])
def test_mp3_wav_returns_existing_mp3_file(tmp_path, convert):
    source = write(tmp_path, "song.wav", mp3_wav(make_mp3_stream()))

    result = remux_mpeglayer3_wav(convert(source))

    assert result is not None
    output = Path(os.fsdecode(result))
    assert output.is_file()
    assert output.suffix == ".mp3"
    assert output != source


def test_extracted_file_holds_the_mp3_stream(tmp_path):
    stream = make_mp3_stream()
    source = write(tmp_path, "song.wav", mp3_wav(stream))

    output = read_result(remux_mpeglayer3_wav(source))

    # Every frame after the first must be carried over byte for byte.
    # 40 frames * 417 bytes = 16680 bytes in the source stream.
    for start in range(FRAME_LEN, 40 * FRAME_LEN, FRAME_LEN):
        assert stream[start : start + FRAME_LEN] in output


def test_extracted_file_is_not_a_wav_container(tmp_path):
    source = write(tmp_path, "song.wav", mp3_wav(make_mp3_stream()))

    output = read_result(remux_mpeglayer3_wav(source))

    assert not output.startswith(b"RIFF")


def test_source_file_is_left_unchanged(tmp_path):
    content = mp3_wav(make_mp3_stream())
    source = write(tmp_path, "song.wav", content)

    result = remux_mpeglayer3_wav(source)

    assert result is not None
    assert source.read_bytes() == content


def test_chunk_before_fmt_is_accepted(tmp_path):
    stream = make_mp3_stream(seed=1)
    content = mp3_wav(stream, leading=(chunk(b"JUNK", bytes(28)),))
    source = write(tmp_path, "junk.wav", content)

    output = read_result(remux_mpeglayer3_wav(source))

    # second frame: bytes 417 to 2 * 417 = 834
    assert stream[FRAME_LEN : 2 * FRAME_LEN] in output


@pytest.mark.parametrize(
    "format_tag, bits",
    [
        (0x0001, 16),  # PCM
        (0x0003, 32),  # IEEE float
        (0x0006, 8),  # A-law
        (0x0007, 8),  # mu-law
    ],
)
def test_other_wav_formats_return_none(tmp_path, format_tag, bits):
    source = write(tmp_path, "other.wav", plain_wav(format_tag, bits, bytes(4096)))

    assert remux_mpeglayer3_wav(source) is None


def test_bare_mp3_file_is_not_a_wav_and_returns_none(tmp_path):
    source = write(tmp_path, "bare.mp3", make_mp3_stream())

    assert remux_mpeglayer3_wav(source) is None


def test_non_audio_file_returns_none(tmp_path):
    source = write(tmp_path, "notes.wav", b"this is not audio\n" * 20)

    assert remux_mpeglayer3_wav(source) is None


def test_mp3_wav_without_data_chunk_returns_none(tmp_path):
    source = write(tmp_path, "nodata.wav", riff_wave(mp3_fmt_chunk()))

    assert remux_mpeglayer3_wav(source) is None


# NOT SETTLED: the new .mp3 file's location and name are unstated; should it sit beside the source with the same stem or in a temporary location, and may it overwrite an existing .mp3?

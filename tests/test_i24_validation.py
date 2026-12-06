"""24-bit arrays a caller supplies are validated once; arrays the package makes are not."""

import numpy as np
import pytest

import audio_samples as aus


def _words(values, shape=None):
    arr = np.array(values, dtype=np.uint32).view("V4")
    return arr.reshape(shape) if shape else arr


def test_valid_24_bit_mono_is_accepted():
    audio = aus.AudioSamples.from_array(_words([0, 1, 0x7FFFFF, 0x800000, 0xFFFFFF]), 8000)
    assert audio.dtype == "I24"
    assert audio.to_numpy().tolist() == [0, 1, 8388607, -8388608, -1]


def test_valid_24_bit_multichannel_is_accepted():
    audio = aus.AudioSamples.from_array(_words([[0, 1, 2], [0xFFFFFF, 4, 5]]), 8000)
    assert audio.dtype == "I24"
    assert audio.num_channels == 2


@pytest.mark.parametrize("bad", [0x01000000, 0x80000000, 0xFF000000, 0xFFFFFFFF])
def test_nonzero_top_byte_raises_value_error_mono(bad):
    with pytest.raises(ValueError, match="top byte"):
        aus.AudioSamples.from_array(_words([0, 5, bad, 7]), 8000)


def test_nonzero_top_byte_raises_value_error_multichannel():
    with pytest.raises(ValueError, match="top byte"):
        aus.AudioSamples.from_array(_words([[0, 1, 2], [3, 0x02000000, 5]]), 8000)


def test_nonzero_top_byte_in_a_strided_view_raises_value_error():
    base = _words([0, 0x01000000, 0, 0x01000000, 0, 0x01000000])
    assert aus.AudioSamples.from_array(base[0::2].copy(), 8000).dtype == "I24"
    with pytest.raises(ValueError, match="top byte"):
        aus.AudioSamples.from_array(base[1::2], 8000)


def test_private_constructors_check_too():
    with pytest.raises(ValueError, match="top byte"):
        aus.AudioSamples._new_mono_i24_from_np(_words([1, 0x01000000]), 8000)


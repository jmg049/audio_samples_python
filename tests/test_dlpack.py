"""DLPack exchange: ``AudioSamples.__dlpack__``, ``__dlpack_device__`` and ``from_dlpack``.

NumPy is the consumer and producer here. PyTorch and JAX use the same protocol.
"""

from __future__ import annotations

import numpy as np
import pytest

import audio_samples as aus
from audio_samples import AudioSamples

SAMPLE_DTYPES = [np.uint8, np.int16, np.int32, np.float32, np.float64]


def _address(arr: np.ndarray) -> int:
    return arr.__array_interface__["data"][0]


@pytest.mark.parametrize("dtype", SAMPLE_DTYPES)
def test_numpy_backed_mono_exports_without_copy(dtype):
    source = np.arange(1, 9).astype(dtype)
    audio = AudioSamples.new_mono(source, 8000)
    out = np.from_dlpack(audio)
    assert out.dtype == dtype and out.shape == (8,)
    assert _address(out) == _address(source)
    np.testing.assert_array_equal(out, source)


def test_numpy_backed_multi_exports_channels_first():
    source = np.arange(12, dtype=np.float32).reshape(2, 6)
    audio = AudioSamples.new_multi(source, 8000)
    out = np.from_dlpack(audio)
    assert out.shape == (2, 6)
    assert _address(out) == _address(source)


def test_owned_audio_exports_without_copy_and_keeps_its_data():
    audio = aus.generation.sine_wave(440.0, 0.01, 8000, dtype=np.float64)
    before = audio.to_numpy().copy()
    out = np.from_dlpack(audio)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, before)
    # From here on the audio views the exported memory: a second export shares it.
    assert _address(np.from_dlpack(audio)) == _address(out)
    np.testing.assert_array_equal(audio.to_numpy(), before)


def test_owned_stereo_exports_channels_first():
    audio = aus.generation.stereo_sine_wave(440.0, 0.01, 8000, dtype=np.float32)
    out = np.from_dlpack(audio)
    assert out.shape == (2, audio.samples_per_channel())
    np.testing.assert_array_equal(out, audio.to_numpy())


def test_in_place_changes_reach_the_exported_tensor():
    audio = AudioSamples.new_mono(np.ones(8, dtype=np.float64), 8000)
    out = np.from_dlpack(audio)
    audio.reverse_in_place()
    out_after = np.from_dlpack(audio)
    assert _address(out_after) == _address(out)


def test_exported_tensor_outlives_the_audio():
    audio = aus.generation.sine_wave(440.0, 0.01, 8000, dtype=np.float32)
    expected = audio.to_numpy().copy()
    out = np.from_dlpack(audio)
    del audio
    np.testing.assert_array_equal(out, expected)


def test_24_bit_audio_is_refused():
    audio = aus.generation.sine_wave(440.0, 0.01, 8000).to_format(aus.SampleType.I24)
    with pytest.raises(BufferError, match="24-bit"):
        np.from_dlpack(audio)


def test_device_is_cpu():
    audio = aus.generation.sine_wave(440.0, 0.01, 8000)
    assert audio.__dlpack_device__() == (1, 0)


def test_copy_true_gives_a_separate_buffer():
    source = np.arange(8, dtype=np.float32)
    audio = AudioSamples.new_mono(source, 8000)
    out = np.from_dlpack(audio, copy=True)
    assert _address(out) != _address(source)
    np.testing.assert_array_equal(out, source)


@pytest.mark.parametrize("dtype", SAMPLE_DTYPES)
def test_from_dlpack_keeps_the_type_and_shares_memory(dtype):
    source = np.arange(1, 9).astype(dtype)
    audio = AudioSamples.from_dlpack(source, 16000)
    assert audio.sample_rate == 16000
    assert audio.num_channels == 1
    out = audio.to_numpy()
    assert out.dtype == dtype
    assert _address(out) == _address(source)


def test_from_dlpack_multi_channel():
    source = np.arange(12, dtype=np.int16).reshape(3, 4)
    audio = AudioSamples.from_dlpack(source, 8000)
    assert audio.num_channels == 3 and audio.samples_per_channel() == 4
    assert _address(audio.to_numpy()) == _address(source)


def test_from_dlpack_round_trip():
    audio = aus.generation.stereo_sine_wave(440.0, 0.01, 8000, dtype=np.float64)
    back = AudioSamples.from_dlpack(audio, audio.sample_rate)
    np.testing.assert_array_equal(back.to_numpy(), audio.to_numpy())
    assert _address(back.to_numpy()) == _address(np.from_dlpack(audio))


@pytest.mark.parametrize("dtype", [np.int64, np.float16, np.uint16, np.complex64, np.bool_])
def test_from_dlpack_refuses_other_types(dtype):
    with pytest.raises(TypeError):
        AudioSamples.from_dlpack(np.zeros(8, dtype=dtype), 8000)


def test_from_dlpack_refuses_other_ranks():
    with pytest.raises(aus.AudioLayoutError, match="3 dimensions"):
        AudioSamples.from_dlpack(np.zeros((2, 2, 2), dtype=np.float32), 8000)
    with pytest.raises(aus.AudioLayoutError):
        AudioSamples.from_dlpack(np.array(1.0, dtype=np.float32), 8000)


def test_from_dlpack_refuses_empty():
    with pytest.raises(ValueError):
        AudioSamples.from_dlpack(np.zeros(0, dtype=np.float32), 8000)
    with pytest.raises(ValueError):
        AudioSamples.from_dlpack(np.zeros((2, 0), dtype=np.float32), 8000)


def test_from_dlpack_refuses_objects_without_dlpack():
    with pytest.raises(TypeError, match="__dlpack__"):
        AudioSamples.from_dlpack([1.0, 2.0], 8000)


def test_from_dlpack_read_only_tensor_is_copied_before_writing():
    source = np.arange(8, dtype=np.float64)
    source.setflags(write=False)
    audio = AudioSamples.from_dlpack(source, 8000)
    audio.reverse_in_place()
    np.testing.assert_array_equal(source, np.arange(8, dtype=np.float64))
    np.testing.assert_array_equal(audio.to_numpy(), np.arange(8, dtype=np.float64)[::-1])

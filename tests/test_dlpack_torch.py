"""DLPack exchange with PyTorch: ``torch.from_dlpack(audio)`` and
``AudioSamples.from_dlpack(tensor)`` share memory, for every sample type that
DLPack can carry. Skipped when PyTorch is not installed.
"""

from __future__ import annotations

import numpy as np
import pytest

import audio_samples as aus
from audio_samples import AudioSamples

torch = pytest.importorskip("torch")

# NumPy dtype and the matching torch dtype.
DTYPES = [
    (np.uint8, torch.uint8),
    (np.int16, torch.int16),
    (np.int32, torch.int32),
    (np.float32, torch.float32),
    (np.float64, torch.float64),
]
SAMPLE_TYPES = {
    np.uint8: aus.SampleType.U8,
    np.int16: aus.SampleType.I16,
    np.int32: aus.SampleType.I32,
    np.float32: aus.SampleType.F32,
    np.float64: aus.SampleType.F64,
}


def _address(arr: np.ndarray) -> int:
    return arr.__array_interface__["data"][0]


@pytest.mark.parametrize("np_dtype, torch_dtype", DTYPES)
def test_torch_from_dlpack_shares_mono_audio(np_dtype, torch_dtype):
    source = np.arange(1, 9).astype(np_dtype)
    audio = AudioSamples.new_mono(source, 8000)
    tensor = torch.from_dlpack(audio)
    assert tensor.dtype == torch_dtype
    assert tuple(tensor.shape) == (8,)
    assert tensor.data_ptr() == _address(source)
    # A write through the tensor shows in the audio.
    tensor[0] = 7
    assert audio.to_numpy()[0] == 7


@pytest.mark.parametrize("np_dtype, torch_dtype", DTYPES)
def test_torch_from_dlpack_shares_multi_channel_audio(np_dtype, torch_dtype):
    source = np.arange(12).reshape(2, 6).astype(np_dtype)
    audio = AudioSamples.new_multi(source, 8000)
    tensor = torch.from_dlpack(audio)
    assert tensor.dtype == torch_dtype
    assert tuple(tensor.shape) == (2, 6)
    assert tensor.data_ptr() == _address(source)
    np.testing.assert_array_equal(tensor.numpy(), source)


@pytest.mark.parametrize("np_dtype, torch_dtype", DTYPES)
def test_torch_from_dlpack_shares_owned_audio(np_dtype, torch_dtype):
    audio = aus.generation.stereo_sine_wave(440.0, 0.01, 8000, dtype=np.float64).to_format(
        SAMPLE_TYPES[np_dtype]
    )
    expected = audio.to_numpy().copy()
    tensor = torch.from_dlpack(audio)
    assert tensor.dtype == torch_dtype
    np.testing.assert_array_equal(tensor.numpy(), expected)
    # Once exported, the audio and the tensor use the same memory.
    assert tensor.data_ptr() == _address(audio.to_numpy())


@pytest.mark.parametrize("np_dtype, torch_dtype", DTYPES)
def test_from_dlpack_shares_a_torch_tensor(np_dtype, torch_dtype):
    tensor = torch.arange(1, 13, dtype=torch_dtype).reshape(3, 4)
    audio = AudioSamples.from_dlpack(tensor, 16000)
    assert audio.sample_rate == 16000
    assert audio.num_channels == 3 and audio.samples_per_channel() == 4
    out = audio.to_numpy()
    assert out.dtype == np_dtype
    assert _address(out) == tensor.data_ptr()
    # A write through the tensor shows in the audio.
    tensor[0, 0] = 9
    assert audio.to_numpy()[0, 0] == 9


@pytest.mark.parametrize("np_dtype, torch_dtype", DTYPES)
def test_from_dlpack_shares_a_mono_torch_tensor(np_dtype, torch_dtype):
    tensor = torch.arange(1, 9, dtype=torch_dtype)
    audio = AudioSamples.from_dlpack(tensor, 8000)
    assert audio.num_channels == 1
    assert _address(audio.to_numpy()) == tensor.data_ptr()


def test_in_place_audio_changes_reach_the_tensor():
    tensor = torch.arange(8, dtype=torch.float64)
    audio = AudioSamples.from_dlpack(tensor, 8000)
    audio.reverse_in_place()
    assert tensor.tolist() == list(range(7, -1, -1))


def test_round_trip_through_torch():
    audio = aus.generation.stereo_sine_wave(440.0, 0.01, 8000, dtype=np.float32)
    back = AudioSamples.from_dlpack(torch.from_dlpack(audio), audio.sample_rate)
    np.testing.assert_array_equal(back.to_numpy(), audio.to_numpy())
    assert _address(back.to_numpy()) == _address(audio.to_numpy())


def test_tensor_outlives_the_audio():
    audio = aus.generation.sine_wave(440.0, 0.01, 8000, dtype=np.float32)
    expected = audio.to_numpy().copy()
    tensor = torch.from_dlpack(audio)
    del audio
    np.testing.assert_array_equal(tensor.numpy(), expected)


def test_audio_outlives_the_tensor():
    tensor = torch.arange(8, dtype=torch.float32)
    audio = AudioSamples.from_dlpack(tensor, 8000)
    del tensor
    np.testing.assert_array_equal(audio.to_numpy(), np.arange(8, dtype=np.float32))


def test_non_contiguous_tensor():
    # Every other sample: a strided view.
    base = torch.arange(16, dtype=torch.float32)
    audio = AudioSamples.from_dlpack(base[::2], 8000)
    np.testing.assert_array_equal(audio.to_numpy(), np.arange(0, 16, 2, dtype=np.float32))


def test_transposed_tensor():
    # Shape (2, 4) but stored samples-first.
    base = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    audio = AudioSamples.from_dlpack(base.T, 8000)
    np.testing.assert_array_equal(audio.to_numpy(), base.T.numpy())


@pytest.mark.parametrize("torch_dtype", [torch.int64, torch.float16, torch.bfloat16, torch.bool])
def test_other_torch_types_are_refused(torch_dtype):
    with pytest.raises((TypeError, BufferError)):
        AudioSamples.from_dlpack(torch.zeros(8, dtype=torch_dtype), 8000)


def test_24_bit_audio_is_refused():
    audio = aus.generation.sine_wave(440.0, 0.01, 8000).to_format(aus.SampleType.I24)
    with pytest.raises(BufferError, match="24-bit"):
        torch.from_dlpack(audio)


def test_tensor_that_needs_grad_is_refused():
    tensor = torch.zeros(8, dtype=torch.float32, requires_grad=True)
    with pytest.raises((RuntimeError, BufferError, TypeError)):
        AudioSamples.from_dlpack(tensor, 8000)

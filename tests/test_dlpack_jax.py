"""DLPack exchange with JAX: ``jax.numpy.from_dlpack(audio)`` and
``AudioSamples.from_dlpack(array)`` for every sample type DLPack can carry. Skipped when JAX is
not installed.
"""

from __future__ import annotations

import numpy as np
import pytest

import audio_samples as aus
from audio_samples import AudioSamples

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

DTYPES = [np.uint8, np.int16, np.int32, np.float32, np.float64]
SAMPLE_TYPES = {np.uint8: "u8", np.int16: "i16", np.int32: "i32", np.float32: "f32", np.float64: "f64"}


@pytest.fixture(autouse=True)
def _x64():
    """JAX narrows 64-bit arrays to 32 bits unless x64 is enabled."""
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("np_dtype", DTYPES)
def test_jax_from_dlpack_mono_audio(np_dtype):
    source = np.arange(1, 9).astype(np_dtype)
    audio = AudioSamples.new_mono(source, 8000)
    array = jnp.from_dlpack(audio)
    assert array.dtype == np.dtype(np_dtype)
    assert array.shape == (8,)
    np.testing.assert_array_equal(np.asarray(array), source)


@pytest.mark.parametrize("np_dtype", DTYPES)
def test_jax_from_dlpack_multi_channel_audio(np_dtype):
    source = np.arange(12).reshape(2, 6).astype(np_dtype)
    audio = AudioSamples.new_multi(source, 8000)
    array = jnp.from_dlpack(audio)
    assert array.dtype == np.dtype(np_dtype)
    assert array.shape == (2, 6)
    np.testing.assert_array_equal(np.asarray(array), source)


@pytest.mark.parametrize("np_dtype", DTYPES)
def test_audio_from_jax_mono_array(np_dtype):
    source = jnp.arange(1, 9).astype(np_dtype)
    audio = AudioSamples.from_dlpack(source, 8000)
    assert audio.dtype == SAMPLE_TYPES[np_dtype]
    assert audio.sample_rate == 8000
    assert audio.num_channels == 1
    np.testing.assert_array_equal(audio.to_numpy(), np.asarray(source))


@pytest.mark.parametrize("np_dtype", DTYPES)
def test_audio_from_jax_multi_channel_array(np_dtype):
    source = jnp.arange(12).reshape(2, 6).astype(np_dtype)
    audio = AudioSamples.from_dlpack(source, 8000)
    assert audio.dtype == SAMPLE_TYPES[np_dtype]
    assert audio.num_channels == 2
    np.testing.assert_array_equal(audio.to_numpy(), np.asarray(source))


def test_round_trip_through_jax_keeps_samples():
    audio = aus.generation.sine_wave(440.0, 0.01, 8000)
    back = AudioSamples.from_dlpack(jnp.from_dlpack(audio), 8000)
    np.testing.assert_array_equal(back.to_numpy(), audio.to_numpy())

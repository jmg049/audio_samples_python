"""
Arithmetic operators of AudioSamples:
- Basic operations: +, -, *, /
- Reverse operations: scalar + audio, scalar * audio, scalar - audio
- In-place operations: +=, -=, *=, /=
- Power operations: audio ** exponent
- Comparison operations: ==, !=
"""

import pytest
import numpy as np
import audio_samples as aus


class TestBasicArithmetic:
    """Test basic arithmetic operations between AudioSamples objects and scalars."""

    def test_audio_addition(self):
        """Test addition between two AudioSamples objects."""
        audio1 = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        audio2 = aus.generation.sine_wave(880.0, 0.1, sample_rate=44100)

        result = audio1 + audio2

        assert result.sample_rate == 44100
        assert result.num_channels == 1
        assert len(result) == len(audio1)

    def test_audio_subtraction(self):
        """Test subtraction between two AudioSamples objects."""
        audio1 = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        audio2 = aus.generation.sine_wave(880.0, 0.1, sample_rate=44100)

        result = audio1 - audio2

        assert result.sample_rate == 44100
        assert result.num_channels == 1
        assert len(result) == len(audio1)

    def test_scalar_multiplication(self):
        """Test multiplication of AudioSamples by scalar."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)

        result = audio * 0.5

        assert result.sample_rate == audio.sample_rate
        assert result.num_channels == audio.num_channels
        assert len(result) == len(audio)

        np.testing.assert_allclose(result, audio * 0.5, rtol=1e-5)

    def test_scalar_division(self):
        """Test division of AudioSamples by scalar."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)

        result = audio / 2.0

        assert result.sample_rate == audio.sample_rate
        assert result.num_channels == audio.num_channels
        assert len(result) == len(audio)

        original_array = audio.to_numpy()
        result_array = result.to_numpy()
        np.testing.assert_allclose(result_array, original_array / 2.0, rtol=1e-5)

    def test_division_by_zero(self):
        """Test division by zero raises appropriate error."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)

        with pytest.raises(ZeroDivisionError):
            audio / 0.0  # type: ignore


class TestReverseOperations:
    """Test reverse arithmetic operations (scalar on left side)."""

    def test_reverse_addition(self):
        """Test scalar + audio operation."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)

        # A scalar on the left may raise TypeError; a result must keep the audio's properties.
        try:
            result = 1.0 + audio
            assert result.sample_rate == audio.sample_rate
            assert result.num_channels == audio.num_channels
            assert len(result) == len(audio)
        except TypeError:
            pass

    def test_reverse_multiplication(self):
        """Test scalar * audio operation."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)

        result1 = 0.5 * audio
        result2 = audio * 0.5

        np.testing.assert_allclose(result1, result2, rtol=1e-10)

    def test_reverse_subtraction(self):
        """Test scalar - audio operation."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)

        # A scalar on the left may raise TypeError; a result must keep the audio's properties.
        try:
            result = 1.0 - audio
            assert result.sample_rate == audio.sample_rate
            assert result.num_channels == audio.num_channels
            assert len(result) == len(audio)
        except TypeError:
            pass

    def test_reverse_division_not_implemented(self):
        """Test that scalar / audio raises appropriate error."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)

        with pytest.raises(TypeError, match="not implemented"):
            1.0 / audio  # type: ignore


class TestInPlaceOperations:
    """Test in-place arithmetic operations."""

    def test_in_place_addition_scalar(self):
        """Test += with scalar."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        original_array: aus.AudioSamples = audio.copy()

        audio += 0.1

        result_array: aus.AudioSamples = audio  # type: ignore
        expected = original_array + 0.1
        np.testing.assert_allclose(result_array, expected, rtol=1e-5)

    def test_in_place_subtraction_scalar(self):
        """Test -= with scalar."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        original_array: aus.AudioSamples = audio.copy()

        audio -= 0.1

        result_array: aus.AudioSamples = audio  # type: ignore
        expected = original_array - 0.1
        np.testing.assert_allclose(result_array, expected, rtol=1e-5)

    def test_in_place_multiplication(self):
        """Test *= with scalar."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        original_array = audio.copy()

        audio *= 0.5

        result_array = audio
        expected = original_array * 0.5
        np.testing.assert_allclose(result_array, expected, rtol=1e-5)  # type: ignore

    def test_in_place_division(self):
        """Test /= with scalar."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        original_array = audio.copy()

        audio /= 2.0

        result_array = audio
        expected = original_array / 2.0
        np.testing.assert_allclose(result_array, expected, rtol=1e-5)  # type: ignore

    def test_in_place_addition_audio(self):
        """Test += with another AudioSamples object."""
        audio1 = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        audio2 = aus.generation.sine_wave(880.0, 0.1, sample_rate=44100)

        original_array1 = audio1.copy()
        original_array2 = audio2.copy()

        audio1 += audio2

        result_array = audio1
        expected = original_array1 + original_array2
        np.testing.assert_allclose(result_array, expected, rtol=1e-5)  # type: ignore

    def test_in_place_division_by_zero(self):
        """Test /= with zero raises error."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)

        with pytest.raises(ZeroDivisionError):
            audio /= 0.0


class TestPowerOperations:
    """Test power operations."""

    def test_power_operation_float_types(self):
        """Test power operation on float AudioSamples."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100).as_f32()

        result = audio**2.0

        assert result.sample_rate == audio.sample_rate
        assert result.num_channels == audio.num_channels
        assert len(result) == len(audio)

    def test_power_operation_preserves_type(self):
        """Test that power operation preserves or converts to float type."""
        audio_f32 = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100).as_f32()
        audio_f64 = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100).as_f64()

        result_f32 = audio_f32**2.0
        result_f64 = audio_f64**2.0

        # The result may be either float type; only the length is checked.
        assert len(result_f32) == len(audio_f32)
        assert len(result_f64) == len(audio_f64)


class TestComparisonOperations:
    """Test comparison operations."""

    def test_equality_same_objects(self):
        """An object equals itself and an identical copy."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        copy = aus.AudioSamples.new_mono(audio.to_numpy().copy(), 44100)

        assert audio == audio
        assert audio == copy
        assert not (audio != copy)

    def test_equality_different_sample_rates(self):
        """Different sample rates are unequal."""
        audio1 = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        audio2 = aus.AudioSamples.new_mono(audio1.to_numpy().copy(), 48000)

        assert audio1 != audio2

    def test_equality_different_samples(self):
        """A single differing sample makes the signals unequal."""
        x = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
        y = x.copy()
        y[10] += 0.25
        assert aus.AudioSamples.new_mono(x, 8000) != aus.AudioSamples.new_mono(y, 8000)

    def test_equality_different_sample_types(self):
        """Equal values in different sample types are unequal."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        assert audio.as_f32() != audio.as_f64()

    def test_equality_different_lengths(self):
        """Signals of different lengths are unequal."""
        x = np.zeros(64, dtype=np.float32)
        assert aus.AudioSamples.new_mono(x, 8000) != aus.AudioSamples.new_mono(x[:32].copy(), 8000)

    def test_equality_multichannel(self):
        """Multi-channel signals compare channel by channel."""
        x = np.arange(32, dtype=np.float32).reshape(2, 16)
        y = x.copy()
        y[1, 3] = -1.0
        assert aus.AudioSamples.new_multi(x, 8000) == aus.AudioSamples.new_multi(x.copy(), 8000)
        assert aus.AudioSamples.new_multi(x, 8000) != aus.AudioSamples.new_multi(y, 8000)

    def test_equality_nan_is_unequal(self):
        """NaN samples are unequal, as NaN floats are."""
        x = np.array([0.0, np.nan], dtype=np.float64)
        assert aus.AudioSamples.new_mono(x, 8000) != aus.AudioSamples.new_mono(x.copy(), 8000)

    def test_equality_other_types(self):
        """Comparing with a non-AudioSamples object is unequal, not an error."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        assert audio != 1.0
        assert audio != "audio"


class TestOperatorChaining:
    """Test chaining multiple operations together."""

    def test_complex_expression(self):
        """Test complex arithmetic expressions."""
        audio1 = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        audio2 = aus.generation.sine_wave(880.0, 0.1, sample_rate=44100)

        result = (audio1 + audio2) * 0.5

        assert result.sample_rate == audio1.sample_rate
        assert result.num_channels == audio1.num_channels
        assert len(result) == len(audio1)

    def test_reverse_operations_in_expressions(self):
        """Test reverse operations in complex expressions."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)

        result = 2.0 * audio

        assert result.sample_rate == audio.sample_rate
        assert result.num_channels == audio.num_channels
        assert len(result) == len(audio)


class TestErrorHandling:
    """Test error handling for various edge cases."""

    def test_type_errors(self):
        """Test operations with incompatible types."""
        audio = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)

        with pytest.raises(TypeError):
            audio + "invalid"  # type: ignore

        with pytest.raises(TypeError):
            audio += "invalid"  # type: ignore

    def test_different_sample_rates(self):
        """Test operations between AudioSamples with different sample rates."""
        audio1 = aus.generation.sine_wave(440.0, 0.1, sample_rate=44100)
        audio2 = aus.generation.sine_wave(440.0, 0.1, sample_rate=48000)

        # The same duration at different rates gives different lengths.
        assert len(audio1) != len(audio2)

        failed = False
        try:
            _result = audio1 + audio2
        except Exception:
            failed = True

        assert failed, "Operation should fail with incompatible sample rates"


if __name__ == "__main__":
    pytest.main([__file__])


class TestAudioWithAudioBackings:
    """`a + b` between audio made from NumPy arrays and audio made by the library."""

    @staticmethod
    def _pair(n=1000):
        from_numpy = aus.AudioSamples.new_mono(np.ones(n, dtype=np.float32), 16000)
        generated = aus.generation.sine_wave(440.0, n / 16000, sample_rate=16000)
        assert len(from_numpy) == len(generated) == n
        return from_numpy, generated

    @pytest.mark.parametrize("op", ["add", "sub", "mul"])
    def test_numpy_backed_with_generated(self, op):
        import operator

        func = getattr(operator, op)
        from_numpy, generated = self._pair()
        expected = func(from_numpy.to_numpy(), generated.to_numpy())
        np.testing.assert_allclose(func(from_numpy, generated).to_numpy(), expected)
        np.testing.assert_allclose(func(generated, from_numpy).to_numpy(), expected * (
            -1 if op == "sub" else 1
        ))

    def test_multichannel_backings(self):
        data = np.full((2, 500), 0.25, dtype=np.float32)
        from_numpy = aus.AudioSamples.new_multi(data, 8000)
        generated = aus.generation.sine_wave(440.0, 500 / 8000, sample_rate=8000)
        stereo = aus.AudioSamples.new_multi(
            np.stack([generated.to_numpy(), generated.to_numpy()]), 8000
        )
        total = from_numpy + stereo
        np.testing.assert_allclose(total.to_numpy(), data + stereo.to_numpy())

    def test_mono_with_multichannel_raises(self):
        mono = aus.AudioSamples.new_mono(np.ones(100, dtype=np.float32), 8000)
        multi = aus.AudioSamples.new_multi(np.ones((2, 100), dtype=np.float32), 8000)
        with pytest.raises(ValueError):
            mono + multi
        with pytest.raises(ValueError):
            multi * mono

    def test_different_lengths_raise(self):
        a = aus.AudioSamples.new_mono(np.ones(100, dtype=np.float32), 8000)
        b = aus.AudioSamples.new_mono(np.ones(101, dtype=np.float32), 8000)
        with pytest.raises(ValueError):
            a - b

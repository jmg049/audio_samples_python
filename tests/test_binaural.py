"""
Binaural spectrogram methods of AudioSamples (ITD, IPD, ILD, ILR and the two
diffs) against the spectrograms functions called on the two channels directly.
"""

import numpy as np
import pytest

import audio_samples as aus
from audio_samples import spectrograms as sg

SR = 16000


def _stereo(delay=4, right_gain=0.5, n=8000, dtype=np.float64):
    t = np.arange(n) / SR
    tone = lambda tt: np.sin(2 * np.pi * 500.0 * tt) + 0.5 * np.sin(2 * np.pi * 3000.0 * tt)
    left = tone(t)
    right = right_gain * tone(t - delay / SR)
    data = np.stack([left, right]) * 0.5
    return aus.AudioSamples.new_multi(data.astype(dtype), SR)


def _channels(audio):
    data = np.asarray(audio.as_f64().to_numpy(), dtype=np.float64)
    return [np.ascontiguousarray(data[0]), np.ascontiguousarray(data[1])]


def _spec(sr=SR):
    stft = sg.StftParams(1024, 256, sg.WindowType.hanning, True)
    return sg.SpectrogramParams(stft, sr)


def _assert_same(result, expected):
    np.testing.assert_array_equal(result.data, expected.data)
    np.testing.assert_array_equal(result.frequencies, expected.frequencies)
    np.testing.assert_array_equal(result.times, expected.times)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int16])
def test_itd_equals_spectrograms_function(dtype):
    audio = _stereo(dtype=dtype)
    params = sg.ITDSpectrogramParams(_spec(), 400.0, 600.0)
    result = audio.itd_spectrogram(params)
    assert isinstance(result, sg.ItdSpectrogram)
    _assert_same(result, sg.compute_itd_spectrogram(_channels(audio), params))


def test_itd_measures_the_delay():
    params = sg.ITDSpectrogramParams(_spec(), 400.0, 600.0)
    itd = _stereo(delay=4).itd_spectrogram(params)
    row = list(itd.frequencies).index(500.0)
    assert itd.data[row, itd.n_frames // 2] == pytest.approx(4 / SR, abs=1e-6)


@pytest.mark.parametrize("wrapped", [True, False])
def test_ipd_equals_spectrograms_function(wrapped):
    audio = _stereo()
    params = sg.IPDSpectrogramParams(_spec(), 100.0, 4000.0, wrapped)
    result = audio.ipd_spectrogram(params)
    assert isinstance(result, sg.IpdSpectrogram)
    _assert_same(result, sg.compute_ipd_spectrogram(_channels(audio), params))


def test_ild_equals_spectrograms_function():
    audio = _stereo()
    params = sg.ILDSpectrogramParams(_spec(), 1700.0, 4600.0)
    result = audio.ild_spectrogram(params)
    assert isinstance(result, sg.IldSpectrogram)
    _assert_same(result, sg.compute_ild_spectrogram(_channels(audio), params))


def test_ilr_equals_spectrograms_function():
    audio = _stereo()
    params = sg.ILRSpectrogramParams(_spec(), 1700.0, 4600.0)
    result = audio.ilr_spectrogram(params)
    assert isinstance(result, sg.IlrSpectrogram)
    _assert_same(result, sg.compute_ilr_spectrogram(_channels(audio), params))


@pytest.mark.parametrize("test_dtype", [np.float64, np.float32])
def test_itd_diff_equals_spectrograms_function(test_dtype):
    reference = _stereo(delay=4)
    test = _stereo(delay=2, dtype=test_dtype)
    params = sg.ITDSpectrogramParams(_spec(), 400.0, 600.0)
    diff, mean_deg, mean_itd = reference.itd_spectrogram_diff(test, params)
    e_diff, e_deg, e_itd = sg.compute_itd_spectrogram_diff(
        _channels(reference), _channels(test), params
    )
    np.testing.assert_array_equal(diff, e_diff)
    np.testing.assert_equal((mean_deg, mean_itd), (e_deg, e_itd))


@pytest.mark.parametrize("test_dtype", [np.float64, np.int16])
def test_ilr_diff_equals_spectrograms_function(test_dtype):
    reference = _stereo(right_gain=0.5)
    test = _stereo(right_gain=0.8, dtype=test_dtype)
    params = sg.ILRSpectrogramParams(_spec(), 1700.0, 4600.0)
    diff, mean = reference.ilr_spectrogram_diff(test, params)
    e_diff, e_mean = sg.compute_ilr_spectrogram_diff(
        _channels(reference), _channels(test), params
    )
    np.testing.assert_array_equal(diff, e_diff)
    np.testing.assert_equal(mean, e_mean)


ALL_METHODS = [
    ("itd_spectrogram", lambda spec: sg.ITDSpectrogramParams(spec, 400.0, 600.0)),
    ("ipd_spectrogram", lambda spec: sg.IPDSpectrogramParams(spec, 100.0, 4000.0)),
    ("ild_spectrogram", lambda spec: sg.ILDSpectrogramParams(spec, 1700.0, 4600.0)),
    ("ilr_spectrogram", lambda spec: sg.ILRSpectrogramParams(spec, 1700.0, 4600.0)),
]


@pytest.mark.parametrize("name, make_params", ALL_METHODS)
def test_mono_raises_layout_error(name, make_params):
    mono = aus.sine_wave(500.0, 0.5, SR, dtype=np.float64)
    with pytest.raises(aus.AudioLayoutError):
        getattr(mono, name)(make_params(_spec()))


@pytest.mark.parametrize("name, make_params", ALL_METHODS)
def test_params_at_another_sample_rate_raise_parameter_error(name, make_params):
    with pytest.raises(aus.AudioParameterError):
        getattr(_stereo(), name)(make_params(_spec(sr=22050)))


def test_diff_with_mono_test_raises_layout_error():
    mono = aus.sine_wave(500.0, 0.5, SR, dtype=np.float64)
    params = sg.ITDSpectrogramParams(_spec(), 400.0, 600.0)
    with pytest.raises(aus.AudioLayoutError):
        _stereo(n=8000).itd_spectrogram_diff(mono, params)


def test_diff_with_another_length_raises_parameter_error():
    params = sg.ILRSpectrogramParams(_spec(), 1700.0, 4600.0)
    with pytest.raises(aus.AudioParameterError):
        _stereo(n=8000).ilr_spectrogram_diff(_stereo(n=6000), params)


@pytest.mark.parametrize(
    "make_params",
    [
        # 1000 to 1004 Hz rounds to one bin (bin width 15.6 Hz): an empty range.
        lambda: sg.ITDSpectrogramParams(_spec(), 1000.0, 1004.0),
        lambda: sg.IPDSpectrogramParams(_spec(), 1000.0, 1004.0),
        lambda: sg.ILDSpectrogramParams(_spec(), 1000.0, 1004.0),
        lambda: sg.ILRSpectrogramParams(_spec(), 1000.0, 1004.0),
        # The ITD divides by the bin frequency, so it cannot start at bin 0.
        lambda: sg.ITDSpectrogramParams(_spec(), 2.0, 600.0),
    ],
)
def test_empty_range_and_itd_at_bin_0_raise_value_error(make_params):
    # The params classes check the range when they are built, so a bad range
    # never reaches the methods.
    with pytest.raises(ValueError):
        make_params()

//! Binaural spectrograms of stereo audio: `AudioSamples.itd_spectrogram` and the other
//! interaural cues, through core's `AudioBinaural`.

use audio_samples::{AudioBinaural, AudioSamples, StandardSample};
use numpy::{Element, IntoPyArray};
use pyo3::prelude::*;
use spectrograms::python::{
    PyILDSpectrogramParams, PyILRSpectrogramParams, PyIPDSpectrogramParams, PyITDSpectrogramParams,
    PyIldSpectrogram, PyIlrSpectrogram, PyIpdSpectrogram, PyItdSpectrogram,
};

use crate::{
    PyAudioDataInner, PyAudioSamples, TypedAudioSamples, audio_err_to_py, dispatch_with_view,
};

/// Runs `$body` with both signals as `TypedAudioSamples` of one sample type: their own
/// when they match, float64 copies of both otherwise. Core reads binaural input as
/// float64 anyway, so the copies change no values.
macro_rules! dispatch_pair {
    ($a:expr, $b:expr, $py:expr, |$x:ident, $y:ident| $body:expr) => {{
        match (&$a.inner, &$b.inner) {
            (PyAudioDataInner::U8($x), PyAudioDataInner::U8($y)) => $body,
            (PyAudioDataInner::I16($x), PyAudioDataInner::I16($y)) => $body,
            (PyAudioDataInner::I24($x), PyAudioDataInner::I24($y)) => $body,
            (PyAudioDataInner::I32($x), PyAudioDataInner::I32($y)) => $body,
            (PyAudioDataInner::F32($x), PyAudioDataInner::F32($y)) => $body,
            (PyAudioDataInner::F64($x), PyAudioDataInner::F64($y)) => $body,
            _ => {
                let (a64, b64) = ($a.as_f64($py)?, $b.as_f64($py)?);
                match (&a64.inner, &b64.inner) {
                    (PyAudioDataInner::F64($x), PyAudioDataInner::F64($y)) => $body,
                    _ => Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "as_f64 did not return float64 audio",
                    )),
                }
            }
        }
    }};
}

#[pymethods]
impl PyAudioSamples {
    /// Interaural time difference (ITD) spectrogram, in seconds.
    ///
    /// Compares the left channel (channel 0) with the right channel (channel 1)
    /// bin by bin. Each value is the phase difference between left and right,
    /// wrapped to (-pi, pi], divided by 2 pi times the bin frequency. A
    /// positive value means the right channel lags the left. Bins where both
    /// channels are silent are 0. Above about 1.5 kHz the phase wraps and the
    /// ITD is ambiguous; use :meth:`ild_spectrogram` there.
    ///
    /// The result equals ``spectrograms.compute_itd_spectrogram([left, right],
    /// params)`` on the two channels as float64 in units of full scale.
    ///
    /// Args:
    ///
    ///     params (ITDSpectrogramParams): STFT parameters at the audio's sample
    ///         rate, the frequency range and the magnitude power. Building them
    ///         raises ``ValueError`` for a range that rounds to no STFT bins or
    ///         starts at bin 0.
    ///
    /// Returns:
    ///
    ///     ItdSpectrogram: ``data`` shaped (bins, frames), with ``frequencies``
    ///     and ``times`` axes.
    ///
    /// Raises:
    ///
    ///     AudioLayoutError: If the audio does not have exactly two channels.
    ///     AudioParameterError: If ``params`` use another sample rate than the audio.
    ///     AudioSpectrogramError: If the STFT fails, for example when the signal
    ///         is shorter than one frame without centring.
    #[pyo3(signature = (params: "ITDSpectrogramParams") -> "ItdSpectrogram")]
    fn itd_spectrogram(
        &self,
        py: Python<'_>,
        params: &PyITDSpectrogramParams,
    ) -> PyResult<PyItdSpectrogram> {
        let p = params.as_inner();
        dispatch_with_view!(self, py, |audio| {
            audio
                .itd_spectrogram(
                    p.spectrogram_params(),
                    p.start_freq(),
                    p.end_freq(),
                    Some(p.magphase_power()),
                )
                .map(|r| PyItdSpectrogram::from_result(py, r))
                .map_err(audio_err_to_py)
        })
    }

    /// Interaural phase difference (IPD) spectrogram, in radians.
    ///
    /// Compares the left channel (channel 0) with the right channel (channel 1)
    /// bin by bin. The result equals ``spectrograms.compute_ipd_spectrogram(
    /// [left, right], params)`` on the two channels as float64 in units of full
    /// scale.
    ///
    /// Args:
    ///
    ///     params (IPDSpectrogramParams): STFT parameters at the audio's sample
    ///         rate, the frequency range, and ``wrapped``: ``True`` wraps the
    ///         difference to [-pi, pi], ``False`` returns the raw difference of
    ///         the two phase angles. Building them raises ``ValueError`` for a
    ///         range that rounds to no STFT bins.
    ///
    /// Returns:
    ///
    ///     IpdSpectrogram: ``data`` shaped (bins, frames), with ``frequencies``
    ///     and ``times`` axes.
    ///
    /// Raises:
    ///
    ///     AudioLayoutError: If the audio does not have exactly two channels.
    ///     AudioParameterError: If ``params`` use another sample rate than the audio.
    ///     AudioSpectrogramError: If the STFT fails.
    #[pyo3(signature = (params: "IPDSpectrogramParams") -> "IpdSpectrogram")]
    fn ipd_spectrogram(
        &self,
        py: Python<'_>,
        params: &PyIPDSpectrogramParams,
    ) -> PyResult<PyIpdSpectrogram> {
        let p = params.as_inner();
        dispatch_with_view!(self, py, |audio| {
            audio
                .ipd_spectrogram(
                    p.spectrogram_params(),
                    p.start_freq(),
                    p.end_freq(),
                    p.wrapped(),
                )
                .map(|r| PyIpdSpectrogram::from_result(py, r))
                .map_err(audio_err_to_py)
        })
    }

    /// Interaural level difference (ILD) spectrogram, in dB.
    ///
    /// Each value is ``-20 * log10(|right| / |left|)``: positive when the left
    /// channel (channel 0) is louder, negative when the right channel
    /// (channel 1) is louder. The main localisation cue above about 1.5 kHz.
    /// The result equals ``spectrograms.compute_ild_spectrogram([left, right],
    /// params)`` on the two channels as float64 in units of full scale.
    ///
    /// Args:
    ///
    ///     params (ILDSpectrogramParams): STFT parameters at the audio's sample
    ///         rate and the frequency range. Building them raises ``ValueError``
    ///         for a range that rounds to no STFT bins.
    ///
    /// Returns:
    ///
    ///     IldSpectrogram: ``data`` shaped (bins, frames), with ``frequencies``
    ///     and ``times`` axes.
    ///
    /// Raises:
    ///
    ///     AudioLayoutError: If the audio does not have exactly two channels.
    ///     AudioParameterError: If ``params`` use another sample rate than the audio.
    ///     AudioSpectrogramError: If the STFT fails.
    #[pyo3(signature = (params: "ILDSpectrogramParams") -> "IldSpectrogram")]
    fn ild_spectrogram(
        &self,
        py: Python<'_>,
        params: &PyILDSpectrogramParams,
    ) -> PyResult<PyIldSpectrogram> {
        let p = params.as_inner();
        dispatch_with_view!(self, py, |audio| {
            audio
                .ild_spectrogram(p.spectrogram_params(), p.start_freq(), p.end_freq())
                .map(|r| PyIldSpectrogram::from_result(py, r))
                .map_err(audio_err_to_py)
        })
    }

    /// Interaural level ratio (ILR) spectrogram, between -1 and 1.
    ///
    /// With ``r = |right| / |left|``, each value is ``1 - r`` when ``r < 1``
    /// (left louder) and ``-(1 - 1/r)`` otherwise (right louder). The result
    /// equals ``spectrograms.compute_ilr_spectrogram([left, right], params)``
    /// on the two channels as float64 in units of full scale.
    ///
    /// Args:
    ///
    ///     params (ILRSpectrogramParams): STFT parameters at the audio's sample
    ///         rate and the frequency range. Building them raises ``ValueError``
    ///         for a range that rounds to no STFT bins.
    ///
    /// Returns:
    ///
    ///     IlrSpectrogram: ``data`` shaped (bins, frames), with ``frequencies``
    ///     and ``times`` axes.
    ///
    /// Raises:
    ///
    ///     AudioLayoutError: If the audio does not have exactly two channels.
    ///     AudioParameterError: If ``params`` use another sample rate than the audio.
    ///     AudioSpectrogramError: If the STFT fails.
    #[pyo3(signature = (params: "ILRSpectrogramParams") -> "IlrSpectrogram")]
    fn ilr_spectrogram(
        &self,
        py: Python<'_>,
        params: &PyILRSpectrogramParams,
    ) -> PyResult<PyIlrSpectrogram> {
        let p = params.as_inner();
        dispatch_with_view!(self, py, |audio| {
            audio
                .ilr_spectrogram(p.spectrogram_params(), p.start_freq(), p.end_freq())
                .map(|r| PyIlrSpectrogram::from_result(py, r))
                .map_err(audio_err_to_py)
        })
    }

    /// How far the ITD of ``test`` is from the ITD of this signal, the reference.
    ///
    /// Equals ``spectrograms.compute_itd_spectrogram_diff([ref_left, ref_right],
    /// [test_left, test_right], params)``. The two signals may have different
    /// sample types; both are read as float64 in units of full scale.
    ///
    /// Args:
    ///
    ///     test (AudioSamples): Stereo signal with this signal's sample rate and
    ///         length.
    ///     params (ITDSpectrogramParams): As for :meth:`itd_spectrogram`.
    ///
    /// Returns:
    ///
    ///     tuple[numpy.ndarray, float, float]: The ITD difference per frame,
    ///     its mean in degrees, and its mean in seconds.
    ///
    /// Raises:
    ///
    ///     AudioLayoutError: If either signal does not have exactly two channels.
    ///     AudioParameterError: If ``params`` use another sample rate than the
    ///         audio, or ``test`` has another sample rate or length.
    ///     AudioSpectrogramError: If the STFT fails.
    #[pyo3(signature = (test: "AudioSamples", params: "ITDSpectrogramParams") -> "tuple[NDArray[np.float64], float, float]")]
    fn itd_spectrogram_diff(
        &self,
        py: Python<'_>,
        test: &Self,
        params: &PyITDSpectrogramParams,
    ) -> PyResult<(Py<PyAny>, f64, f64)> {
        fn run<T: StandardSample + Element>(
            py: Python<'_>,
            reference: &TypedAudioSamples<T>,
            test: &TypedAudioSamples<T>,
            params: &PyITDSpectrogramParams,
        ) -> PyResult<(Py<PyAny>, f64, f64)> {
            let p = params.as_inner();
            let _guards = (reference.read_guard(py)?, test.read_guard(py)?);
            let test: AudioSamples<'_, T> = test.borrowed(py);
            let (diff, mean_degrees, mean_seconds) = reference
                .borrowed(py)
                .itd_spectrogram_diff(
                    &test,
                    p.spectrogram_params(),
                    p.start_freq(),
                    p.end_freq(),
                    Some(p.magphase_power()),
                )
                .map_err(audio_err_to_py)?;
            Ok((
                diff.into_pyarray(py).into_any().unbind(),
                mean_degrees,
                mean_seconds,
            ))
        }
        dispatch_pair!(self, test, py, |reference, test| run(
            py, reference, test, params
        ))
    }

    /// How far the ILR of ``test`` is from the ILR of this signal, the reference.
    ///
    /// Equals ``spectrograms.compute_ilr_spectrogram_diff([ref_left, ref_right],
    /// [test_left, test_right], params)``. The two signals may have different
    /// sample types; both are read as float64 in units of full scale.
    ///
    /// Args:
    ///
    ///     test (AudioSamples): Stereo signal with this signal's sample rate and
    ///         length.
    ///     params (ILRSpectrogramParams): As for :meth:`ilr_spectrogram`.
    ///
    /// Returns:
    ///
    ///     tuple[numpy.ndarray, float]: The ILR difference per frame and its mean.
    ///
    /// Raises:
    ///
    ///     AudioLayoutError: If either signal does not have exactly two channels.
    ///     AudioParameterError: If ``params`` use another sample rate than the
    ///         audio, or ``test`` has another sample rate or length.
    ///     AudioSpectrogramError: If the STFT fails.
    #[pyo3(signature = (test: "AudioSamples", params: "ILRSpectrogramParams") -> "tuple[NDArray[np.float64], float]")]
    fn ilr_spectrogram_diff(
        &self,
        py: Python<'_>,
        test: &Self,
        params: &PyILRSpectrogramParams,
    ) -> PyResult<(Py<PyAny>, f64)> {
        fn run<T: StandardSample + Element>(
            py: Python<'_>,
            reference: &TypedAudioSamples<T>,
            test: &TypedAudioSamples<T>,
            params: &PyILRSpectrogramParams,
        ) -> PyResult<(Py<PyAny>, f64)> {
            let p = params.as_inner();
            let _guards = (reference.read_guard(py)?, test.read_guard(py)?);
            let test: AudioSamples<'_, T> = test.borrowed(py);
            let (diff, mean) = reference
                .borrowed(py)
                .ilr_spectrogram_diff(&test, p.spectrogram_params(), p.start_freq(), p.end_freq())
                .map_err(audio_err_to_py)?;
            Ok((diff.into_pyarray(py).into_any().unbind(), mean))
        }
        dispatch_pair!(self, test, py, |reference, test| run(
            py, reference, test, params
        ))
    }
}

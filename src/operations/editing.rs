use audio_samples::{AudioEditing, AudioSamples, ConvertTo, I24};
use non_empty_slice::{NonEmptySlice, NonEmptyVec};
use numpy::PyArrayDescrMethods;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyList, PyType},
};

use crate::{
    PyAudioDataInner, PyAudioSamples, audio_err_to_py, dispatch_with_view, dispatch_with_view_mut,
    types::{PyFadeCurve, PyPadSide, PyPerturbationConfig},
};

#[pymethods]
impl PyAudioSamples {
    #[pyo3(signature = ())]
    /// Reverse the samples and return a new buffer.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Buffer containing the reversed samples.
    fn reverse(&self, py: Python<'_>) -> PyResult<Self> {
        dispatch_with_view!(self, py, |audio| {
            let reversed = audio.reverse();
            Ok(Self::from_audio_samples(reversed))
        })
    }

    #[pyo3(signature = ())]
    /// Reverse the samples in place.
    ///
    /// Modifies the signal in place and returns ``None``. If the ``AudioSamples``
    /// was created from a NumPy array (``new_mono``/``new_multi``), that array
    /// is modified too; pass ``arr.copy()`` to keep the original.
    ///
    /// Returns:
    ///
    ///     None: Operation mutates the current buffer.
    ///
    /// Raises:
    ///
    ///     AudioError: If reversal fails.
    fn reverse_in_place(&mut self, py: Python<'_>) -> PyResult<()> {
        dispatch_with_view_mut!(self, py, |mut audio| audio
            .reverse_in_place()
            .map_err(audio_err_to_py))
    }

    #[pyo3(signature = (start_seconds: "float", end_seconds: "float"))]
    /// Trim the buffer to the given time range.
    ///
    /// Args:
    ///
    ///     start_seconds (float): Inclusive start offset in seconds.
    ///     end_seconds (float): Exclusive end offset in seconds.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Buffer containing only the requested region.
    ///
    /// Raises:
    ///
    ///     AudioError: If the range is invalid or trimming fails.
    fn trim(&self, py: Python<'_>, start_seconds: f64, end_seconds: f64) -> PyResult<Self> {
        dispatch_with_view!(self, py, |audio| {
            let trimmed = audio
                .trim(start_seconds, end_seconds)
                .map_err(audio_err_to_py)?;
            Ok(Self::from_audio_samples(trimmed))
        })
    }

    #[pyo3(signature = (pad_start_seconds: "float", pad_end_seconds: "float", pad_value: "float"))]
    /// Pad the buffer with constant values on both sides.
    ///
    /// Args:
    ///
    ///     pad_start_seconds (float): Duration to pad before the signal.
    ///     pad_end_seconds (float): Duration to pad after the signal.
    ///     pad_value (float): Value used for padding.
    ///
    /// Returns:
    ///
    ///     AudioSamples: New buffer with the added padding.
    ///
    /// Raises:
    ///
    ///     AudioError: If padding fails or durations are invalid.
    fn pad(
        &self,
        py: Python<'_>,
        pad_start_seconds: f64,
        pad_end_seconds: f64,
        pad_value: f64,
    ) -> PyResult<Self> {
        dispatch_with_view!(self, py, |audio| {
            let audio = audio
                .pad(pad_start_seconds, pad_end_seconds, pad_value.convert_to())
                .map_err(audio_err_to_py)?;
            Ok(Self::from_audio_samples(audio))
        })
    }

    #[pyo3(signature = (target_num_samples: "int", pad_value: "float"))]
    /// Right-pad the buffer to a fixed sample count.
    ///
    /// Args:
    ///
    ///     target_num_samples (int): Desired total number of samples.
    ///     pad_value (float): Value used for padding.
    ///
    /// Returns:
    ///
    ///     AudioSamples: New buffer of ``target_num_samples`` samples. If the
    ///         buffer is already at least that long it is returned unchanged
    ///         (not truncated, no error).
    ///
    /// Raises:
    ///
    ///     AudioError: If padding fails.
    fn pad_samples_right(
        &self,
        py: Python<'_>,
        target_num_samples: usize,
        pad_value: f64,
    ) -> PyResult<Self> {
        dispatch_with_view!(self, py, |audio| {
            let audio = audio
                .pad_samples_right(target_num_samples, pad_value.convert_to())
                .map_err(audio_err_to_py)?;
            Ok(Self::from_audio_samples(audio))
        })
    }

    #[pyo3(signature = (target_duration_seconds: "float", pad_value: "float", pad_side: "PadSide"))]
    /// Pad the buffer to reach a target duration.
    ///
    /// Args:
    ///
    ///     target_duration_seconds (float): Desired total duration.
    ///     pad_value (float): Value used for padding.
    ///     pad_side (PadSide): Side to apply the padding.
    ///
    /// Returns:
    ///
    ///     AudioSamples: New buffer matching the requested duration.
    ///
    /// Raises:
    ///
    ///     AudioError: If padding fails or the target duration is invalid.
    fn pad_to_duration(
        &self,
        py: Python<'_>,
        target_duration_seconds: f64,
        pad_value: f64,
        pad_side: PyPadSide,
    ) -> PyResult<Self> {
        dispatch_with_view!(self, py, |audio| {
            let audio = audio
                .pad_to_duration(
                    target_duration_seconds,
                    pad_value.convert_to(),
                    pad_side.into(),
                )
                .map_err(audio_err_to_py)?;
            Ok(Self::from_audio_samples(audio))
        })
    }

    #[pyo3(signature = (segment_duration_seconds: "float"))]
    /// Split the buffer into equal-length segments.
    ///
    /// Args:
    ///
    ///     segment_duration_seconds (float): Duration of each segment.
    ///
    /// Returns:
    ///
    ///     list[AudioSamples]: List of segments that cover the original buffer.
    ///
    /// Raises:
    ///
    ///     AudioError: If segmentation fails or the duration is invalid.
    fn split(&self, py: Python<'_>, segment_duration_seconds: f64) -> PyResult<Vec<Self>> {
        dispatch_with_view!(self, py, |audio| {
            let segments = audio
                .split(segment_duration_seconds)
                .map_err(audio_err_to_py)?;
            Ok(segments
                .into_iter()
                .map(Self::from_audio_samples)
                .collect::<Vec<_>>())
        })
    }

    #[classmethod]
    #[pyo3(signature = (segments: "list[AudioSamples]"))]
    /// Concatenate multiple buffers end to end.
    ///
    /// Args:
    ///
    ///     segments (list[AudioSamples]): Non-empty list of buffers to join.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Combined buffer spanning all segments.
    ///
    /// Raises:
    ///
    ///     ValueError: If the segment list is empty.
    ///     TypeError: If segments differ in dtype or are not AudioSamples.
    ///     AudioError: If concatenation fails.
    fn concatenate(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        segments: &Bound<'_, PyList>,
    ) -> PyResult<Self> {
        if segments.is_empty() {
            return Err(PyValueError::new_err(
                "Cannot concatenate empty segment list",
            ));
        }

        // Extract PyAudioSamples from the list
        let segments_vec: Vec<PyRef<Self>> = segments
            .iter()
            .map(|item| {
                item.extract::<PyRef<Self>>()
                    .map_err(|e| PyTypeError::new_err(format!("Expected AudioSamples, got: {e}")))
            })
            .collect::<PyResult<Vec<_>>>()?;
        // SAFETY: we just checked that segments_vec is not empty, so this is safe
        let segments_vec = unsafe { NonEmptyVec::new_unchecked(segments_vec) };

        // Validate all segments have the same dtype
        let first_dtype = segments_vec.first().dtype(py);
        for segment in segments_vec.iter().skip(1) {
            if !segment.dtype(py).is_equiv_to(&first_dtype) {
                return Err(PyTypeError::new_err(
                    "All segments must have the same dtype for concatenation",
                ));
            }
        }
        let first_sr = segments_vec.first().sample_rate(py).get();
        for item in segments_vec.iter().skip(1) {
            crate::check_rates_match("concatenate", first_sr, item.sample_rate(py).get())?;
        }

        // Dispatch based on the dtype
        match &segments_vec.first().inner {
            PyAudioDataInner::U8(_) => {
                let audio_segments: Vec<_> = segments_vec
                    .iter()
                    .map(|seg| {
                        if let PyAudioDataInner::U8(typed) = &seg.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_segments = unsafe { NonEmptyVec::new_unchecked(audio_segments) };
                let concatenated = <AudioSamples<u8> as AudioEditing>::concatenate(&audio_segments)
                    .map_err(audio_err_to_py)?
                    .into_owned();
                Ok(Self::from_audio_samples(concatenated))
            }
            PyAudioDataInner::I16(_) => {
                let audio_segments: Vec<_> = segments_vec
                    .iter()
                    .map(|seg| {
                        if let PyAudioDataInner::I16(typed) = &seg.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_segments = unsafe { NonEmptyVec::new_unchecked(audio_segments) };
                let concatenated =
                    <AudioSamples<i16> as AudioEditing>::concatenate(&audio_segments)
                        .map_err(audio_err_to_py)?
                        .into_owned();
                Ok(Self::from_audio_samples(concatenated))
            }
            PyAudioDataInner::I24(_) => {
                let audio_segments: Vec<_> = segments_vec
                    .iter()
                    .map(|seg| {
                        if let PyAudioDataInner::I24(typed) = &seg.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_segments = unsafe { NonEmptyVec::new_unchecked(audio_segments) };
                let concatenated =
                    <AudioSamples<I24> as AudioEditing>::concatenate(&audio_segments)
                        .map_err(audio_err_to_py)?
                        .into_owned();
                Ok(Self::from_audio_samples(concatenated))
            }
            PyAudioDataInner::I32(_) => {
                let audio_segments: Vec<_> = segments_vec
                    .iter()
                    .map(|seg| {
                        if let PyAudioDataInner::I32(typed) = &seg.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_segments = unsafe { NonEmptyVec::new_unchecked(audio_segments) };
                let concatenated =
                    <AudioSamples<i32> as AudioEditing>::concatenate(&audio_segments)
                        .map_err(audio_err_to_py)?
                        .into_owned();
                Ok(Self::from_audio_samples(concatenated))
            }
            PyAudioDataInner::F32(_) => {
                let audio_segments: Vec<_> = segments_vec
                    .iter()
                    .map(|seg| {
                        if let PyAudioDataInner::F32(typed) = &seg.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_segments = unsafe { NonEmptyVec::new_unchecked(audio_segments) };
                let concatenated =
                    <AudioSamples<f32> as AudioEditing>::concatenate(&audio_segments)
                        .map_err(audio_err_to_py)?
                        .into_owned();
                Ok(Self::from_audio_samples(concatenated))
            }
            PyAudioDataInner::F64(_) => {
                let audio_segments: Vec<_> = segments_vec
                    .iter()
                    .map(|seg| {
                        if let PyAudioDataInner::F64(typed) = &seg.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_segments = unsafe { NonEmptyVec::new_unchecked(audio_segments) };
                let concatenated =
                    <AudioSamples<f64> as AudioEditing>::concatenate(&audio_segments)
                        .map_err(audio_err_to_py)?
                        .into_owned();
                Ok(Self::from_audio_samples(concatenated))
            }
        }
    }

    #[classmethod]
    #[pyo3(signature = (segments: "list[AudioSamples]"))]
    /// Concatenate multiple owned buffers end to end.
    ///
    /// Behaves identically to :meth:`concatenate`; it mirrors the crate's
    /// owned-segment variant. All segments must share the same dtype, sample
    /// rate, and channel count.
    ///
    /// Args:
    ///
    ///     segments (list[AudioSamples]): Non-empty list of buffers to join.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Combined buffer spanning all segments.
    ///
    /// Raises:
    ///
    ///     ValueError: If the segment list is empty.
    ///     TypeError: If segments differ in dtype or are not AudioSamples.
    ///     AudioError: If concatenation fails.
    fn concatenate_owned(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        segments: &Bound<'_, PyList>,
    ) -> PyResult<Self> {
        Self::concatenate(cls, py, segments)
    }

    #[classmethod]
    #[pyo3(signature = (sources: "list[AudioSamples]", weights: "Optional[list[float]]"=None))]
    /// Mix multiple buffers together with optional weights.
    ///
    /// Args:
    ///
    ///     sources (list[AudioSamples]): Non-empty list of buffers to mix.
    ///     weights (Optional[list[float]]): Optional mixing weights, matching the number of sources.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Mixed buffer containing the weighted sum.
    ///
    /// Raises:
    ///
    ///     ValueError: If the source list is empty.
    ///     TypeError: If sources differ in dtype or are not AudioSamples.
    ///     AudioError: If mixing fails.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 extracts a Python sequence into an owned Vec"
    )]
    fn mix(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        sources: &Bound<'_, PyList>,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        if sources.is_empty() {
            return Err(PyValueError::new_err("Cannot mix empty source list"));
        }

        let weights_slice: Option<&NonEmptySlice<f64>> = if let Some(w) = &weights
            && !w.is_empty()
        {
            // SAFETY: just checked for empty
            Some(unsafe { NonEmptySlice::new_unchecked(w) })
        } else {
            None
        };
        // Extract PyAudioSamples from the list
        let sources_vec: Vec<PyRef<Self>> = sources
            .iter()
            .map(|item| {
                item.extract::<PyRef<Self>>()
                    .map_err(|e| PyTypeError::new_err(format!("Expected AudioSamples, got: {e}")))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let [first, rest @ ..] = sources_vec.as_slice() else {
            return Err(PyValueError::new_err("Cannot mix empty source list"));
        };

        // Validate all sources have the same dtype
        let first_dtype = first.dtype(py);
        for source in rest {
            if !source.dtype(py).is_equiv_to(&first_dtype) {
                return Err(PyTypeError::new_err(
                    "All sources must have the same dtype for mixing",
                ));
            }
        }
        let first_sr = first.sample_rate(py).get();
        for item in rest {
            crate::check_rates_match("mix", first_sr, item.sample_rate(py).get())?;
        }

        // Dispatch based on the dtype
        match &first.inner {
            PyAudioDataInner::U8(_) => {
                let audio_sources: Vec<_> = sources_vec
                    .iter()
                    .map(|src| {
                        if let PyAudioDataInner::U8(typed) = &src.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_sources = unsafe { NonEmptyVec::new_unchecked(audio_sources) };
                let mixed = if let Some(w) = weights_slice {
                    <AudioSamples<u8> as AudioEditing>::mix(&audio_sources, Some(w))
                        .map_err(audio_err_to_py)?
                } else {
                    <AudioSamples<u8> as AudioEditing>::mix(&audio_sources, None)
                        .map_err(audio_err_to_py)?
                }
                .into_owned();
                Ok(Self::from_audio_samples(mixed))
            }
            PyAudioDataInner::I16(_) => {
                let audio_sources: Vec<_> = sources_vec
                    .iter()
                    .map(|src| {
                        if let PyAudioDataInner::I16(typed) = &src.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_sources = unsafe { NonEmptyVec::new_unchecked(audio_sources) };
                let mixed = if let Some(w) = weights_slice {
                    <AudioSamples<i16> as AudioEditing>::mix(&audio_sources, Some(w))
                        .map_err(audio_err_to_py)?
                } else {
                    <AudioSamples<i16> as AudioEditing>::mix(&audio_sources, None)
                        .map_err(audio_err_to_py)?
                }
                .into_owned();
                Ok(Self::from_audio_samples(mixed))
            }
            PyAudioDataInner::I24(_) => {
                let audio_sources: Vec<_> = sources_vec
                    .iter()
                    .map(|src| {
                        if let PyAudioDataInner::I24(typed) = &src.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_sources = unsafe { NonEmptyVec::new_unchecked(audio_sources) };
                let mixed = if let Some(w) = weights_slice {
                    <AudioSamples<I24> as AudioEditing>::mix(&audio_sources, Some(w))
                        .map_err(audio_err_to_py)?
                } else {
                    <AudioSamples<I24> as AudioEditing>::mix(&audio_sources, None)
                        .map_err(audio_err_to_py)?
                }
                .into_owned();
                Ok(Self::from_audio_samples(mixed))
            }
            PyAudioDataInner::I32(_) => {
                let audio_sources: Vec<_> = sources_vec
                    .iter()
                    .map(|src| {
                        if let PyAudioDataInner::I32(typed) = &src.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_sources = unsafe { NonEmptyVec::new_unchecked(audio_sources) };
                let mixed = if let Some(w) = weights_slice {
                    <AudioSamples<i32> as AudioEditing>::mix(&audio_sources, Some(w))
                        .map_err(audio_err_to_py)?
                } else {
                    <AudioSamples<i32> as AudioEditing>::mix(&audio_sources, None)
                        .map_err(audio_err_to_py)?
                }
                .into_owned();
                Ok(Self::from_audio_samples(mixed))
            }
            PyAudioDataInner::F32(_) => {
                let audio_sources: Vec<_> = sources_vec
                    .iter()
                    .map(|src| {
                        if let PyAudioDataInner::F32(typed) = &src.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;

                // SAFETY: have checked for non-empty already
                let weights_slice = weights
                    .as_ref()
                    .map(|w| unsafe { NonEmptySlice::new_unchecked(w) });
                // SAFETY: have checked for non-empty already
                let audio_sources = unsafe { NonEmptyVec::new_unchecked(audio_sources) };
                let mixed = if let Some(&w) = weights_slice.as_ref() {
                    <AudioSamples<f32> as AudioEditing>::mix(&audio_sources, Some(w))
                        .map_err(audio_err_to_py)?
                } else {
                    <AudioSamples<f32> as AudioEditing>::mix(&audio_sources, None)
                        .map_err(audio_err_to_py)?
                }
                .into_owned();
                Ok(Self::from_audio_samples(mixed))
            }
            PyAudioDataInner::F64(_) => {
                let audio_sources: Vec<_> = sources_vec
                    .iter()
                    .map(|src| {
                        if let PyAudioDataInner::F64(typed) = &src.inner {
                            typed.checked_with_view(py, |audio| audio.clone().into_owned())
                        } else {
                            Err(pyo3::exceptions::PyTypeError::new_err(
                                "all audio must have the same sample type",
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                // SAFETY: have checked for non-empty already
                let audio_sources = unsafe { NonEmptyVec::new_unchecked(audio_sources) };
                let mixed = if let Some(w) = weights_slice {
                    <AudioSamples<f64> as AudioEditing>::mix(&audio_sources, Some(w))
                        .map_err(audio_err_to_py)?
                } else {
                    <AudioSamples<f64> as AudioEditing>::mix(&audio_sources, None)
                        .map_err(audio_err_to_py)?
                }
                .into_owned();
                Ok(Self::from_audio_samples(mixed))
            }
        }
    }

    #[pyo3(signature = (duration_seconds: "float", curve: "FadeCurve"))]
    /// Apply an in-place fade-in envelope.
    ///
    /// Modifies the signal in place and returns ``None``. If the ``AudioSamples``
    /// was created from a NumPy array (``new_mono``/``new_multi``), that array
    /// is modified too; pass ``arr.copy()`` to keep the original.
    ///
    /// Args:
    ///
    ///     duration_seconds (float): Fade duration.
    ///     curve (FadeCurve): Curve controlling the fade shape.
    ///
    /// Returns:
    ///
    ///     None: Operation mutates the current buffer.
    ///
    /// Raises:
    ///
    ///     AudioError: If the fade fails or parameters are invalid.
    fn fade_in(
        &mut self,
        py: Python<'_>,
        duration_seconds: f64,
        curve: PyFadeCurve,
    ) -> PyResult<()> {
        dispatch_with_view_mut!(self, py, |mut audio| {
            audio
                .fade_in_in_place(duration_seconds, curve.inner)
                .map_err(audio_err_to_py)
        })
    }

    #[pyo3(signature = (duration_seconds: "float", curve: "FadeCurve"))]
    /// Apply an in-place fade-out envelope.
    ///
    /// Modifies the signal in place and returns ``None``. If the ``AudioSamples``
    /// was created from a NumPy array (``new_mono``/``new_multi``), that array
    /// is modified too; pass ``arr.copy()`` to keep the original.
    ///
    /// Args:
    ///
    ///     duration_seconds (float): Fade duration.
    ///     curve (FadeCurve): Curve controlling the fade shape.
    ///
    /// Returns:
    ///
    ///     None: Operation mutates the current buffer.
    ///
    /// Raises:
    ///
    ///     AudioError: If the fade fails or parameters are invalid.
    fn fade_out(
        &mut self,
        py: Python<'_>,
        duration_seconds: f64,
        curve: PyFadeCurve,
    ) -> PyResult<()> {
        dispatch_with_view_mut!(self, py, |mut audio| {
            audio
                .fade_out_in_place(duration_seconds, curve.inner)
                .map_err(audio_err_to_py)
        })
    }

    #[pyo3(signature = (count: "int"))]
    /// Repeat the buffer a fixed number of times.
    ///
    /// Args:
    ///
    ///     count (int): Number of repetitions; must be greater than zero.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Concatenated buffer containing the repeated audio.
    ///
    /// Raises:
    ///
    ///     AudioError: If repetition fails.
    fn repeat(&self, py: Python<'_>, count: usize) -> PyResult<Self> {
        dispatch_with_view!(self, py, |audio| {
            let repeated = audio.repeat(count).map_err(audio_err_to_py)?;
            Ok(Self::from_audio_samples(repeated))
        })
    }

    #[pyo3(signature = (threshold_db: "float"))]
    /// Trim leading and trailing silence below a threshold.
    ///
    /// Args:
    ///
    ///     threshold_db (float): Silence threshold in decibels.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Buffer with silence removed.
    ///
    /// Raises:
    ///
    ///     AudioError: If trimming fails.
    fn trim_silence(&self, py: Python<'_>, threshold_db: f64) -> PyResult<Self> {
        dispatch_with_view!(self, py, |audio| {
            let trimmed = audio.trim_silence(threshold_db).map_err(audio_err_to_py)?;
            Ok(Self::from_audio_samples(trimmed))
        })
    }

    #[pyo3(signature = (threshold_db: "float", min_silence_duration_seconds: "float"))]
    /// Remove every silent region longer than a minimum duration.
    ///
    /// Unlike :meth:`trim_silence`, which only trims leading and trailing
    /// silence, this removes interior silence runs as well. A region is treated
    /// as silent when its level stays below ``threshold_db`` for at least
    /// ``min_silence_duration_seconds``.
    ///
    /// Args:
    ///
    ///     threshold_db (float): Silence threshold in decibels.
    ///     min_silence_duration_seconds (float): Minimum duration, in seconds, a
    ///         silent run must reach before it is removed.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Buffer with qualifying silence removed.
    ///
    /// Raises:
    ///
    ///     AudioError: If trimming fails.
    fn trim_all_silence(
        &self,
        py: Python<'_>,
        threshold_db: f64,
        min_silence_duration_seconds: f64,
    ) -> PyResult<Self> {
        dispatch_with_view!(self, py, |audio| {
            let trimmed = audio
                .trim_all_silence(threshold_db, min_silence_duration_seconds)
                .map_err(audio_err_to_py)?;
            Ok(Self::from_audio_samples(trimmed))
        })
    }

    #[pyo3(signature = (config: "PerturbationConfig"))]
    /// Apply stochastic perturbations and return a new buffer.
    ///
    /// Args:
    ///
    ///     config (PerturbationConfig): Configuration describing perturbations to apply.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Perturbed buffer.
    ///
    /// Raises:
    ///
    ///     AudioError: If perturbation fails.
    fn perturb(&self, py: Python<'_>, config: &PyPerturbationConfig) -> PyResult<Self> {
        dispatch_with_view!(self, py, |audio| {
            let perturbed = audio.perturb(&config.inner).map_err(audio_err_to_py)?;
            Ok(Self::from_audio_samples(perturbed))
        })
    }

    #[pyo3(signature = (config: "PerturbationConfig"))]
    /// Apply stochastic perturbations in place.
    ///
    /// Modifies the signal in place and returns ``None``. If the ``AudioSamples``
    /// was created from a NumPy array (``new_mono``/``new_multi``), that array
    /// is modified too; pass ``arr.copy()`` to keep the original.
    ///
    /// Args:
    ///
    ///     config (PerturbationConfig): Configuration describing perturbations to apply.
    ///
    /// Returns:
    ///
    ///     None: Operation mutates the current buffer.
    ///
    /// Raises:
    ///
    ///     AudioError: If perturbation fails.
    fn perturb_in_place(&mut self, py: Python<'_>, config: &PyPerturbationConfig) -> PyResult<()> {
        dispatch_with_view_mut!(self, py, |mut audio| {
            audio
                .perturb_in_place(&config.inner)
                .map_err(audio_err_to_py)
        })
    }

    #[classmethod]
    #[pyo3(name = "stack", signature = (sources: "list[AudioSamples]"))]
    /// Stack multiple buffers along the channel axis.
    ///
    /// Args:
    ///
    ///     sources (list[AudioSamples]): Buffers to stack; must share dtype and sample rate.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Combined buffer with channels from each source.
    ///
    /// Raises:
    ///
    ///     AudioError: If stacking fails or sources are incompatible.
    #[allow(clippy::needless_pass_by_value)] // PyO3 extracts the list as a `Vec`.
    fn py_stack(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        sources: Vec<Bound<'_, Self>>,
    ) -> PyResult<Self> {
        Self::stack(py, &sources)
    }
}

//! DLPack exchange: `AudioSamples.__dlpack__`, `__dlpack_device__` and
//! `AudioSamples.from_dlpack`.
//!
//! Both directions go through NumPy's DLPack support, so the memory is shared,
//! not copied. Exporting owned samples first moves them into a NumPy array
//! (also without copying); the audio then views that array, as audio made with
//! `new_mono` does. The sample type never changes: 24-bit audio has no DLPack
//! type, and a tensor of a type that is not a sample type is refused.

use std::num::NonZeroU32;

use audio_samples::traits::StandardSample;
use ndarray::{Array1, Axis};
use numpy::{Element, PyArray1, PyArray2, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{PyAudioBacking, PyAudioDataInner, PyAudioSamples, make_audio_err};

/// DLPack device type of CPU memory.
const K_DL_CPU: i32 = 1;

impl<T: StandardSample + Element> PyAudioBacking<T> {
    /// A NumPy array that shares this buffer.
    ///
    /// Owned samples are moved into a NumPy array first, without copying, and the
    /// backing then holds that array. Later in-place changes write to the shared
    /// buffer; operations that replace the buffer leave the exported array as it was.
    fn share_as_numpy<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyUntypedArray> {
        use PyAudioBacking::{NumpyInterleaved, NumpyMono, NumpyMulti, OwnedMono, OwnedMulti};
        match self {
            OwnedMono(arr) => {
                let owned = std::mem::replace(arr, Array1::from_vec(Vec::new()));
                let handle = PyArray1::from_owned_array(py, owned);
                *self = NumpyMono(handle.clone().unbind());
                handle.as_untyped().clone()
            }
            OwnedMulti(arr) => {
                let owned =
                    std::mem::replace(arr, Array1::from_vec(Vec::new()).insert_axis(Axis(0)));
                let handle = PyArray2::from_owned_array(py, owned);
                *self = NumpyMulti(handle.clone().unbind());
                handle.as_untyped().clone()
            }
            NumpyMono(handle) => handle.bind(py).as_untyped().clone(),
            NumpyMulti(handle) | NumpyInterleaved(handle) => handle.bind(py).as_untyped().clone(),
        }
    }
}

impl PyAudioSamples {
    fn share_as_numpy<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyUntypedArray>> {
        Ok(match &mut self.inner {
            PyAudioDataInner::U8(t) => t.backing.share_as_numpy(py),
            PyAudioDataInner::I16(t) => t.backing.share_as_numpy(py),
            PyAudioDataInner::I32(t) => t.backing.share_as_numpy(py),
            PyAudioDataInner::F32(t) => t.backing.share_as_numpy(py),
            PyAudioDataInner::F64(t) => t.backing.share_as_numpy(py),
            PyAudioDataInner::I24(_) => {
                return Err(PyBufferError::new_err(
                    "24-bit audio has no DLPack type; convert it first with \
                     to_format(SampleType.I32) or to_format(SampleType.F32)",
                ));
            }
        })
    }
}

#[pymethods]
impl PyAudioSamples {
    /// Export the samples as a DLPack capsule, for ``torch.from_dlpack``,
    /// ``numpy.from_dlpack``, ``jax.numpy.from_dlpack`` and other array libraries.
    ///
    /// The tensor shares this audio's memory: nothing is copied. Mono audio gives a
    /// 1-D tensor ``[samples]`` and multi-channel audio a 2-D tensor
    /// ``[channels, samples]``, of the audio's own sample type. A tensor carries no
    /// sample rate.
    ///
    /// In-place methods called later write to the shared memory, so the tensor sees
    /// them. Audio that owned its samples views a NumPy array from here on, as
    /// audio made with ``new_mono`` does.
    ///
    /// The arguments are those of the DLPack protocol and are passed on to NumPy's
    /// ``ndarray.__dlpack__``. Call it through the consumer's ``from_dlpack``
    /// rather than directly.
    ///
    /// Raises:
    ///
    ///     BufferError: For 24-bit audio, which has no DLPack type; convert it with
    ///         ``to_format`` first. Also when NumPy cannot honour the arguments,
    ///         such as a device other than the CPU.
    #[pyo3(signature = (*, stream: "Any | None" = None, max_version: "tuple[int, int] | None" = None, dl_device: "tuple[int, int] | None" = None, copy: "bool | None" = None) -> "Any")]
    fn __dlpack__<'py>(
        slf: &Bound<'py, Self>,
        stream: Option<Bound<'py, PyAny>>,
        max_version: Option<Bound<'py, PyAny>>,
        dl_device: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let array = slf.borrow_mut().share_as_numpy(py)?;
        // Only the arguments given, so that NumPy releases without the newer
        // keywords still work for consumers that do not send them.
        let kwargs = PyDict::new(py);
        if let Some(v) = stream {
            kwargs.set_item("stream", v)?;
        }
        if let Some(v) = max_version {
            kwargs.set_item("max_version", v)?;
        }
        if let Some(v) = dl_device {
            kwargs.set_item("dl_device", v)?;
        }
        if let Some(v) = copy {
            kwargs.set_item("copy", v)?;
        }
        array.call_method("__dlpack__", (), Some(&kwargs))
    }

    /// The DLPack device of the samples: always ``(1, 0)``, the CPU.
    #[pyo3(signature = () -> "tuple[int, int]")]
    #[allow(clippy::unused_self)] // The protocol makes it a method.
    const fn __dlpack_device__(&self) -> (i32, i32) {
        (K_DL_CPU, 0)
    }

    /// Make audio from any object that supports DLPack: a PyTorch tensor, a JAX
    /// array, a NumPy array, ...
    ///
    /// The audio shares the tensor's memory, without copying, through
    /// ``numpy.from_dlpack``. A 1-D tensor gives mono audio and a 2-D tensor
    /// ``[channels, samples]`` multi-channel audio. The tensor's data type becomes
    /// the sample type unchanged; it must be one of uint8, int16, int32, float32
    /// and float64. A read-only tensor is copied before the first in-place change.
    ///
    /// Args:
    ///
    ///     x: An object with ``__dlpack__``, in CPU memory.
    ///     sample_rate (int): Sample rate in Hz. A tensor carries none.
    ///
    /// Returns:
    ///
    ///     AudioSamples: Audio viewing the tensor's memory.
    ///
    /// Raises:
    ///
    ///     AudioLayoutError: If the tensor is not 1-D or 2-D.
    ///     TypeError: If its data type is not a supported sample type, or ``x``
    ///         does not support DLPack.
    ///     ValueError: If it is empty.
    ///     RuntimeError, BufferError: From NumPy, if the tensor is not in CPU
    ///         memory or cannot be shared.
    ///
    /// Examples:
    ///
    ///     >>> import numpy as np, audio_samples as aus
    ///     >>> x = aus.AudioSamples.from_dlpack(np.zeros((2, 4), dtype=np.float32), 8000)
    ///     >>> x.num_channels, x.sample_rate
    ///     (2, 8000)
    #[staticmethod]
    #[pyo3(signature = (x: "Any", sample_rate: "int") -> "AudioSamples")]
    fn from_dlpack(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        sample_rate: NonZeroU32,
    ) -> PyResult<Self> {
        if !x.hasattr("__dlpack__")? {
            return Err(PyTypeError::new_err(format!(
                "from_dlpack expects an object with __dlpack__, such as a tensor or array; got {}",
                x.get_type().name()?
            )));
        }
        let array = py.import("numpy")?.call_method1("from_dlpack", (x,))?;
        let array = array.cast::<PyUntypedArray>()?;
        match array.ndim() {
            1 => Self::py_new_mono(py, array, sample_rate),
            2 => {
                crate::check_array_non_empty(array)?;
                Self::new_multi_untyped(py, array, sample_rate)
            }
            n => Err(make_audio_err(
                "AudioLayoutError",
                format!(
                    "from_dlpack expects a 1-D [samples] or 2-D [channels, samples] tensor, \
                     got {n} dimensions with shape {:?}",
                    array.shape()
                ),
                None,
                None,
                PyValueError::new_err,
            )),
        }
    }
}

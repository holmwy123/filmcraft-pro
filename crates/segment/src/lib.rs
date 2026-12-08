//! FilmCraft Pro AI masks: SAM 2.1 (Segment Anything 2) in Rust, on the GPU through burn's wgpu
//! backend or on the CPU.
//!
//! A port of Meta's SAM 2 (<https://github.com/facebookresearch/sam2>, Apache-2.0; see
//! `ATTRIBUTION.md`). [`Sam2`] loads a checkpoint's weights ([`Weights`]), encodes a frame once
//! ([`Sam2::encode`]) and turns clicks into masks ([`Sam2::predict`]); the video tracker carries a
//! mask from frame to frame through the model's memory.
//!
//! Tensors follow the reference's layouts (NCHW for maps, `[batch, tokens, channels]` for token
//! sequences); linear weights are stored transposed (`[in, out]`), as burn multiplies.

pub mod contour;
mod decoder;
mod hiera;
mod memory;
pub mod models;
mod nn;
mod prompt;
pub mod refine;
mod sam;
mod tracker;
mod weights;

pub use burn::tensor::Device;
pub use sam::{Config, Embedding, Point, Prediction, Sam2, logit_field};
pub use tracker::{Tracked, Tracker};
pub use weights::Weights;

/// The device to run on: the most powerful GPU (feature `gpu`) when one works, else the CPU
/// (feature `cpu`). Returns the device and what it is, for the user.
pub fn pick_device(prefer_gpu: bool) -> Option<(Device, &'static str)> {
    #[cfg(feature = "gpu")]
    if prefer_gpu {
        // a machine without a usable GPU fails on first use: try a small sum first
        let gpu = std::panic::catch_unwind(|| {
            let d = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
            let t = burn::tensor::Tensor::<1>::from_floats([1.0, 2.0], &d);
            let v: f32 = t.sum().into_scalar();
            (v == 3.0).then_some(d)
        });
        if let Ok(Some(d)) = gpu {
            return Some((d, "GPU"));
        }
    }
    let _ = prefer_gpu;
    #[cfg(feature = "cpu")]
    {
        Some((Device::flex(), "CPU"))
    }
    #[cfg(not(feature = "cpu"))]
    {
        None
    }
}

/// What can go wrong loading or running the model.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("weights: {0}")]
    Weights(String),
    #[error("the checkpoint has no tensor `{0}`")]
    Missing(String),
    #[error("tensor `{name}` has shape {got:?}, expected {want:?}")]
    Shape { name: String, got: Vec<usize>, want: Vec<usize> },
    #[error("{0}")]
    Input(String),
}

pub type Result<T> = std::result::Result<T, Error>;

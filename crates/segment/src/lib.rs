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
mod nn;
mod prompt;
mod sam;
mod tracker;
mod weights;

pub use burn::tensor::Device;
pub use sam::{Config, Embedding, Point, Prediction, Sam2};
pub use tracker::{Tracked, Tracker};
pub use weights::Weights;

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

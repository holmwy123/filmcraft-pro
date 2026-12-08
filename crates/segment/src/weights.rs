//! A checkpoint's tensors by name, as f32, ready to become burn tensors on a device.

use std::collections::HashMap;

use burn::tensor::{Device, Tensor, TensorData};

use crate::{Error, Result};

/// The named tensors of a SAM 2 checkpoint (the reference's `state_dict` names, with or without
/// the `model.` prefix of the released `.pt` files).
#[derive(Default)]
pub struct Weights {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Weights {
    /// From a `.safetensors` file's bytes (F32, F16 or BF16 tensors).
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self> {
        let st = safetensors::SafeTensors::deserialize(bytes).map_err(|e| Error::Weights(e.to_string()))?;
        let mut tensors = HashMap::new();
        for (name, view) in st.tensors() {
            let data = view.data();
            let values: Vec<f32> = match view.dtype() {
                safetensors::Dtype::F32 => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                safetensors::Dtype::F16 => data.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                safetensors::Dtype::BF16 => data.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect(),
                other => return Err(Error::Weights(format!("tensor `{name}` is {other:?}; expected a float type"))),
            };
            let name = name.strip_prefix("model.").unwrap_or(&name).to_string();
            tensors.insert(name, (view.shape().to_vec(), values));
        }
        Ok(Self { tensors })
    }

    /// From a released PyTorch checkpoint (`sam2.1_hiera_*.pt`: the state dict under `model`).
    pub fn from_pytorch_file(path: &std::path::Path) -> Result<Self> {
        let reader = pytorch_reader::PytorchReader::with_top_level_key(path, "model")
            .or_else(|_| pytorch_reader::PytorchReader::new(path))
            .map_err(|e| Error::Weights(format!("{}: {e}", path.display())))?;
        let mut tensors = HashMap::new();
        for (name, t) in reader.into_tensors() {
            let bytes = t.read().map_err(|e| Error::Weights(format!("{name}: {e}")))?;
            let values: Vec<f32> = match t.dtype() {
                pytorch_reader::DType::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                pytorch_reader::DType::F16 => bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                pytorch_reader::DType::BF16 => bytes.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect(),
                pytorch_reader::DType::F64 => {
                    bytes.chunks_exact(8).map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32).collect()
                }
                // integer buffers (none are weights SAM uses) are skipped
                _ => continue,
            };
            let name = name.strip_prefix("model.").unwrap_or(&name).to_string();
            tensors.insert(name, (t.shape().to_vec(), values));
        }
        Ok(Self { tensors })
    }

    /// From tensors already in memory (`name → (shape, values)`).
    pub fn from_map(tensors: HashMap<String, (Vec<usize>, Vec<f32>)>) -> Self {
        Self { tensors }
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// A tensor's values, flat.
    pub fn raw_values(&self, name: &str) -> Result<&[f32]> {
        Ok(&self.raw(name)?.1)
    }

    /// A tensor's shape and values.
    pub fn raw_shape_values(&self, name: &str) -> Result<(&Vec<usize>, &[f32])> {
        let (s, v) = self.raw(name)?;
        Ok((s, v))
    }

    pub(crate) fn raw(&self, name: &str) -> Result<&(Vec<usize>, Vec<f32>)> {
        self.tensors.get(name).ok_or_else(|| Error::Missing(name.to_string()))
    }

    /// The tensor `name` as a `D`-dimensional tensor; a tensor with leading 1s fits a smaller `D`.
    pub(crate) fn tensor<const D: usize>(&self, name: &str, device: &Device) -> Result<Tensor<D>> {
        let (shape, values) = self.raw(name)?;
        let mut shape = shape.clone();
        while shape.len() > D && shape.first() == Some(&1) {
            shape.remove(0);
        }
        while shape.len() < D {
            shape.insert(0, 1);
        }
        if shape.len() != D {
            return Err(Error::Shape { name: name.into(), got: shape, want: vec![0; D] });
        }
        Ok(Tensor::from_data(TensorData::new(values.clone(), shape), device))
    }
}

/// IEEE half → single precision.
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

//! Loading `model.safetensors` checkpoints produced by
//! `tools/convert_checkpoint.py`.

use burn::tensor::{Device, Tensor, TensorData};
use safetensors::{Dtype, SafeTensors};

use crate::config::ContentVecConfig;
use crate::error::{Error, Result};
use crate::linear::Linear;
use crate::model::ContentVec;

/// Read-only view over a safetensors file, bound to one device.
pub struct Loader<'a> {
    tensors: SafeTensors<'a>,
    device: Device,
}

impl<'a> Loader<'a> {
    pub fn new(bytes: &'a [u8], device: Device) -> Result<Self> {
        Ok(Self {
            tensors: SafeTensors::deserialize(bytes)?,
            device,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn has(&self, key: &str) -> bool {
        self.tensors.tensor(key).is_ok()
    }

    fn f32(&self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let view = self
            .tensors
            .tensor(key)
            .map_err(|_| Error::Weights(format!("missing tensor '{key}'")))?;

        if view.dtype() != Dtype::F32 {
            return Err(Error::Weights(format!(
                "tensor '{key}' is {:?}, only f32 checkpoints are supported",
                view.dtype()
            )));
        }

        let shape = view.shape().to_vec();
        let bytes = view.data();
        if bytes.len() % 4 != 0 {
            return Err(Error::Weights(format!(
                "tensor '{key}' has a non-multiple-of-4 byte length"
            )));
        }

        let mut values = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((values, shape))
    }

    fn expect_rank(key: &str, shape: &[usize], rank: usize) -> Result<()> {
        if shape.len() != rank {
            return Err(Error::Weights(format!(
                "tensor '{key}' has rank {}, expected {rank}",
                shape.len()
            )));
        }
        Ok(())
    }

    pub fn tensor1(&self, key: &str) -> Result<Tensor<1>> {
        let (values, shape) = self.f32(key)?;
        Self::expect_rank(key, &shape, 1)?;
        Ok(Tensor::from_data(TensorData::new(values, shape), &self.device))
    }

    pub fn tensor2(&self, key: &str) -> Result<Tensor<2>> {
        let (values, shape) = self.f32(key)?;
        Self::expect_rank(key, &shape, 2)?;
        Ok(Tensor::from_data(TensorData::new(values, shape), &self.device))
    }

    pub fn tensor3(&self, key: &str) -> Result<Tensor<3>> {
        let (values, shape) = self.f32(key)?;
        Self::expect_rank(key, &shape, 3)?;
        Ok(Tensor::from_data(TensorData::new(values, shape), &self.device))
    }

    pub fn try_tensor3(&self, key: &str) -> Result<Option<Tensor<3>>> {
        if !self.has(key) {
            return Ok(None);
        }
        self.tensor3(key).map(Some)
    }

    /// Reads `{prefix}.weight` (`[out, in]`, PyTorch layout) plus the optional
    /// `{prefix}.bias`, returning them as `[in, out]` for `matmul`.
    pub fn linear(&self, prefix: &str) -> Result<Linear> {
        let weight_key = format!("{prefix}.weight");
        let (values, shape) = self.f32(&weight_key)?;
        Self::expect_rank(&weight_key, &shape, 2)?;
        let bias = if self.has(&format!("{prefix}.bias")) {
            Some(self.tensor1(&format!("{prefix}.bias"))?)
        } else {
            None
        };
        Ok(self.build_linear(&values, &shape, bias))
    }

    fn build_linear(&self, values: &[f32], shape: &[usize], bias: Option<Tensor<1>>) -> Linear {
        let [out, inn] = [shape[0], shape[1]];
        let transposed = transpose(values, out, inn);
        Linear {
            weight: Tensor::from_data(TensorData::new(transposed, [inn, out]), &self.device),
            bias,
        }
    }

    /// Reads the four attention projections of one layer, supporting both the
    /// modern fairseq layout (`q_proj.weight`) and the older packed layouts
    /// (`in_proj_weight` / `q_proj_weight` next to `in_proj_bias`).
    pub fn attention(&self, key: &str) -> Result<[Linear; 4]> {
        if self.has(&format!("{key}.q_proj.weight")) {
            return Ok([
                self.linear(&format!("{key}.q_proj"))?,
                self.linear(&format!("{key}.k_proj"))?,
                self.linear(&format!("{key}.v_proj"))?,
                self.linear(&format!("{key}.out_proj"))?,
            ]);
        }

        let (weights, bias, embed) = self.packed_qkv(key)?;
        let out_proj = self.linear(&format!("{key}.out_proj"))?;

        let mut qkv = Vec::with_capacity(3);
        for (i, weight) in weights.into_iter().enumerate() {
            let bias = bias.as_ref().map(|values| {
                Tensor::from_data(
                    TensorData::new(values[i * embed..(i + 1) * embed].to_vec(), [embed]),
                    &self.device,
                )
            });
            qkv.push(Linear {
                weight: Tensor::from_data(TensorData::new(weight, [embed, embed]), &self.device),
                bias,
            });
        }

        let [q, k, v]: [Linear; 3] = qkv
            .try_into()
            .unwrap_or_else(|_| unreachable!("exactly three projections were built"));
        Ok([q, k, v, out_proj])
    }

    /// q/k/v weights from an older fairseq checkpoint, already transposed to
    /// `[embed, embed]`.
    fn packed_qkv(&self, key: &str) -> Result<(Vec<Vec<f32>>, Option<Vec<f32>>, usize)> {
        if self.has(&format!("{key}.in_proj_weight")) {
            let (values, shape) = self.f32(&format!("{key}.in_proj_weight"))?;
            if shape.len() != 2 || shape[1] * 3 != shape[0] {
                return Err(Error::Weights(format!(
                    "{key}.in_proj_weight has shape {shape:?}, expected [3 * embed, embed]"
                )));
            }
            let embed = shape[1];
            let slices = (0..3)
                .map(|i| {
                    let start = i * embed * embed;
                    transpose(&values[start..start + embed * embed], embed, embed)
                })
                .collect();
            return Ok((slices, self.packed_bias(key, embed)?, embed));
        }

        if self.has(&format!("{key}.q_proj_weight")) {
            let mut slices = Vec::with_capacity(3);
            let mut embed = 0usize;
            for name in ["q", "k", "v"] {
                let weight_key = format!("{key}.{name}_proj_weight");
                let (values, shape) = self.f32(&weight_key)?;
                Self::expect_rank(&weight_key, &shape, 2)?;
                if shape[0] != shape[1] {
                    return Err(Error::Weights(format!(
                        "{weight_key} has shape {shape:?}, expected a square matrix"
                    )));
                }
                embed = shape[1];
                slices.push(transpose(&values, shape[0], shape[1]));
            }
            return Ok((slices, self.packed_bias(key, embed)?, embed));
        }

        Err(Error::Weights(format!(
            "no attention projections found under '{key}'"
        )))
    }

    /// The packed `[3 * embed]` bias shared by q/k/v, if the checkpoint has one.
    fn packed_bias(&self, key: &str, embed: usize) -> Result<Option<Vec<f32>>> {
        if !self.has(&format!("{key}.in_proj_bias")) {
            return Ok(None);
        }
        let (values, shape) = self.f32(&format!("{key}.in_proj_bias"))?;
        if shape != [3 * embed] {
            return Err(Error::Weights(format!(
                "{key}.in_proj_bias has shape {shape:?}, expected [{}]",
                3 * embed
            )));
        }
        Ok(Some(values))
    }
}

fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    debug_assert_eq!(values.len(), rows * cols);
    let mut out = vec![0.0f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = values[i * cols + j];
        }
    }
    out
}

/// Deserialises a checkpoint into an executable model.
pub fn load(cfg: ContentVecConfig, bytes: &[u8], device: Device) -> Result<ContentVec> {
    let loader = Loader::new(bytes, device)?;
    ContentVec::load(cfg, &loader)
}

/// Convenience wrapper around [`load`] that reads both files from disk.
pub fn from_paths(
    config_path: &std::path::Path,
    checkpoint_path: &std::path::Path,
    device: Device,
) -> Result<ContentVec> {
    let cfg = ContentVecConfig::from_path(config_path)?;
    let bytes = std::fs::read(checkpoint_path)?;
    load(cfg, &bytes, device)
}

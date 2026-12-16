//! The three normalization flavours used by ContentVec.

use burn::tensor::{Tensor, module::layer_norm};

use crate::error::{Error, Result};
use crate::linear::Linear;
use crate::weights::Loader;

/// Epsilon used by every `fairseq`/`torch` normalization in the model.
const EPS: f64 = 1e-5;

/// Plain `torch.nn.LayerNorm` over the last dimension (fairseq's `LayerNorm`
/// is a thin wrapper around it with `eps=1e-5`).
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Tensor<1>,
    pub bias: Tensor<1>,
}

impl LayerNorm {
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        layer_norm(x, self.weight.clone(), Some(self.bias.clone()), EPS)
    }

    pub(crate) fn load(loader: &Loader, key: &str) -> Result<Self> {
        Ok(Self {
            weight: loader.tensor1(&format!("{key}.weight"))?,
            bias: loader.tensor1(&format!("{key}.bias"))?,
        })
    }
}

/// `torch.nn.GroupNorm` with an arbitrary number of groups, evaluated in fp32
/// exactly like fairseq's `Fp32GroupNorm`.
///
/// In ContentVec's feature extractor the first block uses
/// `Fp32GroupNorm(dim, dim)` — one group per channel — so this reduces to a
/// per-channel normalization over time, but the general form is kept so other
/// `extractor_mode` configurations stay expressible.
#[derive(Debug, Clone)]
pub struct GroupNorm {
    pub num_groups: usize,
    pub weight: Tensor<1>,
    pub bias: Tensor<1>,
}

impl GroupNorm {
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, c, t] = x.dims();
        let g = self.num_groups;
        debug_assert!(g > 0 && c % g == 0, "invalid group norm configuration");

        let per_group = c / g;
        let x = x.reshape([b, g, per_group, t]);
        let mean = x.clone().mean_dims(&[2, 3]);
        let centered = x - mean;
        let var = (centered.clone() * centered.clone()).mean_dims(&[2, 3]);
        let normalized = centered / (var + EPS).sqrt();

        let weight = self.weight.clone().reshape([1, g, per_group, 1]);
        let bias = self.bias.clone().reshape([1, g, per_group, 1]);
        (normalized * weight + bias).reshape([b, c, t])
    }

    pub(crate) fn load(loader: &Loader, key: &str, num_groups: usize) -> Result<Self> {
        let weight = loader.tensor1(&format!("{key}.weight"))?;
        let channels = weight.dims()[0];
        if channels != num_groups {
            return Err(Error::Weights(format!(
                "{key}: expected {num_groups} group-norm channels, got {channels}"
            )));
        }
        Ok(Self {
            num_groups,
            bias: loader.tensor1(&format!("{key}.bias"))?,
            weight,
        })
    }
}

/// `contentvec/modules/cond_layer_norm.py::CondLayerNorm`.
///
/// The speaker embedding is projected to a per-channel scale and shift, and the
/// input is normalized over *every axis but the leading one*. For the
/// `(T, B, C)` tensors the encoder feeds it that means statistics are computed
/// jointly over batch and channels — reproduced here on purpose.
#[derive(Debug, Clone)]
pub struct CondLayerNorm {
    /// `nn.Linear(speaker_dim, channels, bias=False)`, already stored as
    /// `[speaker_dim, channels]`.
    pub weight_ln: Linear,
    /// Same, for the shift.
    pub bias_ln: Linear,
}

impl CondLayerNorm {
    pub fn forward(&self, x: Tensor<3>, spk_emb: Tensor<2>) -> Tensor<3> {
        let weight = self.weight_ln.forward(spk_emb.clone());
        let bias = self.bias_ln.forward(spk_emb);

        let mean = x.clone().mean_dims(&[1, 2]);
        let centered = x - mean;
        let var = (centered.clone() * centered.clone()).mean_dims(&[1, 2]);
        let normalized = centered / (var + EPS).sqrt();

        normalized * weight.unsqueeze::<3>() + bias.unsqueeze::<3>()
    }

    pub(crate) fn load(loader: &Loader, key: &str) -> Result<Self> {
        Ok(Self {
            weight_ln: loader.linear(&format!("{key}.weight_ln"))?,
            bias_ln: loader.linear(&format!("{key}.bias_ln"))?,
        })
    }
}

/// Either flavor, chosen per layer by `encoder_layers_1`.
#[derive(Debug, Clone)]
pub enum Norm {
    Plain(LayerNorm),
    Cond(CondLayerNorm),
}

impl Norm {
    pub fn forward(&self, x: Tensor<3>, spk_emb: Option<&Tensor<2>>) -> Tensor<3> {
        match self {
            Self::Plain(ln) => ln.forward(x),
            Self::Cond(cln) => {
                let spk = spk_emb
                    .expect("speaker conditioned layer called without a speaker embedding");
                cln.forward(x, spk.clone())
            }
        }
    }
}

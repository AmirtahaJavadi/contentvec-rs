//! `wav2vec2_1.py::ConvFeatureExtractionModel`.
//!
//! A stack of strided 1-D convolutions that turns `[batch, 1, samples]` into
//! `[batch, 512, samples / 320]`. In the default `extractor_mode` only the very
//! first block is followed by a group norm, and every block is followed by
//! GELU. Dropout is a no-op at inference and is therefore not represented.

use burn::tensor::activation::gelu;
use burn::tensor::Tensor;

use crate::config::ContentVecConfig;
use crate::error::Result;
use crate::linear::Conv1d;
use crate::norm::GroupNorm;
use crate::weights::Loader;

/// One `ConvBlock` of the original model.
#[derive(Debug, Clone)]
pub struct ConvBlock {
    pub conv: Conv1d,
    pub norm: Option<GroupNorm>,
}

/// The convolutional feature extractor.
#[derive(Debug, Clone)]
pub struct FeatureExtractor {
    pub blocks: Vec<ConvBlock>,
}

impl FeatureExtractor {
    pub(crate) fn load(loader: &Loader, cfg: &ContentVecConfig) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.conv_feature_layers.len());

        for (i, &[_dim, _kernel, stride]) in cfg.conv_feature_layers.iter().enumerate() {
            let key = format!("feature_extractor.conv_layers.{i}.0");
            let weight = loader.tensor3(&format!("{key}.weight"))?;
            let bias = if cfg.conv_bias {
                Some(loader.tensor1(&format!("{key}.bias"))?)
            } else {
                None
            };

            // `default` mode: GroupNorm only on the first block, with one group
            // per channel (`Fp32GroupNorm(dim, dim)`).
            let norm = if i == 0 {
                let channels = cfg.conv_feature_layers[0][0];
                Some(GroupNorm::load(loader, "feature_extractor.conv_layers.0.2", channels)?)
            } else {
                None
            };

            blocks.push(ConvBlock {
                conv: Conv1d {
                    weight,
                    bias,
                    stride,
                    groups: 1,
                    padding: 0,
                },
                norm,
            });
        }

        Ok(Self { blocks })
    }

    /// `[batch, samples] -> [batch, channels, frames]`
    pub fn forward(&self, source: Tensor<2>) -> Tensor<3> {
        // `unsqueeze_dim` inserts at index 1 so the singleton channel lands
        // between batch and time: [B, T] -> [B, 1, T].
        let mut x = source.unsqueeze_dim::<3>(1);

        for block in &self.blocks {
            x = block.conv.forward(x);
            if let Some(norm) = &block.norm {
                x = norm.forward(x);
            }
            x = gelu(x);
        }

        x
    }
}

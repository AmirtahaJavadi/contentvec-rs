//! The top-level `ContentvecModel` inference graph.

pub mod attention;
pub mod encoder;
pub mod feature_extractor;

use burn::tensor::{Bool, Tensor};

use crate::config::ContentVecConfig;
use crate::error::{Error, Result};
use crate::linear::Linear;
use crate::norm::LayerNorm;
use crate::weights::Loader;

use encoder::TransformerEncoder;
use feature_extractor::FeatureExtractor;

/// Inference-only ContentVec.
///
/// Mirrors `contentvec/models/hubert/contentvec.py::ContentvecModel` with every
/// pre-training-only head removed (`mask_emb`, `final_proj`, `target_glu`,
/// contrastive logit heads, …).
#[derive(Debug, Clone)]
pub struct ContentVec {
    pub(crate) cfg: ContentVecConfig,
    pub(crate) feature_extractor: FeatureExtractor,
    /// `LayerNorm(embed)` applied to the convolutional features.
    pub(crate) layer_norm: LayerNorm,
    pub(crate) post_extract_proj: Option<Linear>,
    pub(crate) encoder: TransformerEncoder,
}

impl ContentVec {
    pub(crate) fn load(
        cfg: ContentVecConfig,
        loader: &Loader<'_>,
    ) -> Result<Self> {
        let feature_extractor = FeatureExtractor::load(loader, &cfg)?;
        let layer_norm = LayerNorm::load(loader, "layer_norm")?;

        let embed = cfg
            .conv_feature_layers
            .last()
            .ok_or_else(|| Error::Config("conv_feature_layers is empty".into()))?[0];
        let post_extract_proj = if embed != cfg.encoder_embed_dim {
            Some(loader.linear("post_extract_proj")?)
        } else {
            None
        };

        let encoder = TransformerEncoder::load(loader, &cfg)?;

        Ok(Self {
            cfg,
            feature_extractor,
            layer_norm,
            post_extract_proj,
            encoder,
        })
    }

    pub fn config(&self) -> &ContentVecConfig {
        &self.cfg
    }

    /// Runs the feature-extraction path.
    ///
    /// * `source` – `[batch, samples]` waveform, mono, at `cfg.sample_rate`.
    /// * `spk_emb` – `[batch, speaker_embedding_dim]`, required by the
    ///   conditioned layers (`encoder_layers_1 > 0`).
    /// * `input_lengths` – valid sample counts per batch item; `None` means the
    ///   whole batch is valid (the common single-utterance case).
    /// * `output_layer` – 1-based layer to stop at; `None` runs the whole stack.
    ///
    /// Returns `[batch, frames, encoder_embed_dim]` plus the feature-level
    /// padding mask when batching.
    pub fn extract_features(
        &self,
        source: Tensor<2>,
        spk_emb: Tensor<2>,
        input_lengths: Option<&[usize]>,
        output_layer: Option<usize>,
    ) -> Result<(Tensor<3>, Option<Tensor<2, Bool>>)> {
        let [batch, samples] = source.dims();
        let device = source.device();

        // fairseq subtracts one: `layer=output_layer - 1`.
        let tgt_layer = match output_layer {
            Some(0) => {
                return Err(Error::Message(
                    "output_layer is 1-based and must be at least 1".into(),
                ))
            }
            Some(layer @ 1..) => Some(layer - 1),
            None => None,
        };
        if let Some(layer) = tgt_layer {
            let total = self.cfg.encoder_layers + self.cfg.encoder_layers_1;
            if layer >= total {
                return Err(Error::Message(format!(
                    "output_layer {} exceeds the {total} encoder layers",
                    layer + 1
                )));
            }
        }

        if spk_emb.dims()[0] != batch {
            return Err(Error::Message(format!(
                "spk_emb batch {} does not match source batch {batch}",
                spk_emb.dims()[0]
            )));
        }

        // The input mask itself is only consumed by the `group_norm_masked`
        // extractor mode (unsupported here); fairseq derives the feature-level
        // mask straight from the valid sample counts below.
        if let Some(lengths) = input_lengths {
            if lengths.len() != batch {
                return Err(Error::Message(format!(
                    "expected {batch} input lengths, got {}",
                    lengths.len()
                )));
            }
            if let Some(&len) = lengths.iter().find(|&&l| l > samples) {
                return Err(Error::Message(format!(
                    "input length {len} exceeds the padded batch width {samples}"
                )));
            }
        }

        // Convolutional feature extractor: [B, T] -> [B, 512, T']
        let features = self.feature_extractor.forward(source);
        let frames = features.dims()[2];

        // fairseq recomputes the mask from the original sample counts.
        let feature_mask = match input_lengths {
            Some(lengths) => Some(pad_mask(
                &self.cfg.conv_output_lengths(lengths),
                frames,
                &device,
            )?),
            None => None,
        };

        let features = features.swap_dims(1, 2); // [B, T', 512]
        let features = self.layer_norm.forward(features);
        let features = match &self.post_extract_proj {
            Some(proj) => proj.forward(features),
            None => features,
        };

        let x = self.encoder.forward(
            features,
            &spk_emb,
            feature_mask.clone(),
            tgt_layer,
        );

        Ok((x, feature_mask))
    }
}

/// Builds a `[batch, width]` boolean mask where `true` marks padding.
fn pad_mask(lengths: &[usize], width: usize, device: &burn::tensor::Device) -> Result<Tensor<2, Bool>> {
    let mut data = Vec::with_capacity(lengths.len() * width);
    for &len in lengths {
        for t in 0..width {
            data.push(t >= len);
        }
    }
    Ok(Tensor::<2, Bool>::from_data(
        burn::tensor::TensorData::new(data, [lengths.len(), width]),
        device,
    ))
}

use serde::Deserialize;

use crate::error::{Error, Result};

/// The subset of `ContentvecConfig` that matters for inference.
///
/// The original dataclass lives in `contentvec/models/hubert/contentvec.py`; the
/// converter in `tools/convert_checkpoint.py` flattens the checkpoint's stored
/// config into this JSON shape. Every field has the same default as the
/// dataclass so a minimal file only has to describe the conv stack.
#[derive(Debug, Clone, Deserialize)]
pub struct ContentVecConfig {
    /// `[(dim, kernel_size, stride), ...]` for the convolutional feature extractor.
    pub conv_feature_layers: Vec<[usize; 3]>,

    /// One of `default`, `group_norm_masked`, `layer_norm`.
    #[serde(default = "default_extractor_mode")]
    pub extractor_mode: String,

    /// Whether the feature extractor's convolutions carry a bias.
    #[serde(default)]
    pub conv_bias: bool,

    /// Number of plain (speaker independent) transformer layers.
    #[serde(default = "default_encoder_layers")]
    pub encoder_layers: usize,

    /// Number of speaker conditioned (`TransformerSentenceEncoderLayer_1`) layers.
    #[serde(default = "default_encoder_layers_1")]
    pub encoder_layers_1: usize,

    /// Transformer width.
    #[serde(default = "default_embed_dim")]
    pub encoder_embed_dim: usize,

    /// Transformer FFN width.
    #[serde(default = "default_ffn_dim")]
    pub encoder_ffn_embed_dim: usize,

    /// Number of attention heads.
    #[serde(default = "default_heads")]
    pub encoder_attention_heads: usize,

    /// Activation used inside the FFN, `gelu` or `relu`.
    #[serde(default = "default_activation")]
    pub activation_fn: String,

    /// Only `false` is supported: the fairseq `TransformerEncoder_1.forward`
    /// path for `true` references an undefined variable and cannot run.
    #[serde(default)]
    pub layer_norm_first: bool,

    /// Kernel size of the convolutional positional embedding.
    #[serde(default = "default_conv_pos")]
    pub conv_pos: usize,

    /// Number of groups of the convolutional positional embedding.
    #[serde(default = "default_conv_pos_groups")]
    pub conv_pos_groups: usize,

    /// Sample rate the checkpoint was trained on.
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,

    /// Dimension of the speaker embedding fed to the conditioned layers.
    #[serde(default = "default_spk_dim")]
    pub speaker_embedding_dim: usize,
}

fn default_extractor_mode() -> String {
    "default".to_string()
}
fn default_encoder_layers() -> usize {
    12
}
fn default_encoder_layers_1() -> usize {
    1
}
fn default_embed_dim() -> usize {
    768
}
fn default_ffn_dim() -> usize {
    3072
}
fn default_heads() -> usize {
    12
}
fn default_activation() -> String {
    "gelu".to_string()
}
fn default_conv_pos() -> usize {
    128
}
fn default_conv_pos_groups() -> usize {
    16
}
fn default_sample_rate() -> usize {
    16000
}
fn default_spk_dim() -> usize {
    256
}

/// Activation functions available in `fairseq.utils.get_available_activation_fns`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Gelu,
    Relu,
}

impl Activation {
    /// Parse `ContentvecConfig::activation_fn`.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "gelu" | "gelu_pytorch_tanh" => Ok(Self::Gelu),
            "relu" => Ok(Self::Relu),
            other => Err(Error::Config(format!(
                "unsupported activation_fn '{other}' (only gelu and relu are implemented)"
            ))),
        }
    }
}

impl ContentVecConfig {
    /// Deserialize from a JSON document.
    pub fn from_json(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(json)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Read and validate a JSON config file.
    pub fn from_path(path: &std::path::Path) -> Result<Self> {
        let json = std::fs::read_to_string(path)?;
        Self::from_json(&json)
    }

    /// Checks the invariants the port relies on.
    pub fn validate(&self) -> Result<()> {
        if self.conv_feature_layers.is_empty() {
            return Err(Error::Config("conv_feature_layers is empty".into()));
        }
        if self.extractor_mode != "default" {
            return Err(Error::Config(format!(
                "extractor_mode '{}' is not implemented (only 'default')",
                self.extractor_mode
            )));
        }
        if self.layer_norm_first {
            return Err(Error::Config(
                "layer_norm_first=true is not supported by fairseq's \
                 TransformerEncoder_1.forward either"
                    .into(),
            ));
        }
        if self.encoder_embed_dim % self.encoder_attention_heads != 0 {
            return Err(Error::Config(format!(
                "encoder_embed_dim {} is not divisible by {} heads",
                self.encoder_embed_dim, self.encoder_attention_heads
            )));
        }
        if self.conv_pos % 2 != 0 {
            return Err(Error::Config(format!(
                "conv_pos {} must be even (fairseq pads by conv_pos // 2)",
                self.conv_pos
            )));
        }
        Ok(())
    }

    /// Frame counts produced by the convolutional stack.
    ///
    /// Equivalent to `ContentvecModel.forward_padding_mask`'s hard-coded
    /// `(len - 400) / 320 + 1`, but derived from `conv_feature_layers` so other
    /// configurations keep working. Results are clamped to zero for inputs too
    /// short to survive the stack (the original path would raise).
    pub fn conv_output_lengths(&self, input_lengths: &[usize]) -> Vec<usize> {
        input_lengths
            .iter()
            .map(|&len| {
                let mut len = len as i64;
                for entry in &self.conv_feature_layers {
                    let (kernel, stride) = (entry[1] as i64, entry[2] as i64);
                    len = (len - kernel).div_euclid(stride) + 1;
                }
                len.max(0) as usize
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The configuration shipped in `contentvec/config/contentvec/contentvec.yaml`.
    fn released() -> ContentVecConfig {
        ContentVecConfig::from_json(
            r#"{"conv_feature_layers": [[512,10,5],[512,3,2],[512,3,2],[512,3,2],[512,3,2],[512,2,2],[512,2,2]]}"#,
        )
        .expect("valid config")
    }

    #[test]
    fn conv_lengths_match_fairseq_formula() {
        let cfg = released();
        for len in [
            1usize, 10, 100, 399, 400, 401, 719, 720, 16000, 32000, 44100, 48000,
        ] {
            let want = ((len as i64 - 400).div_euclid(320) + 1).max(0) as usize;
            assert_eq!(
                cfg.conv_output_lengths(&[len])[0],
                want,
                "input length {len}"
            );
        }
    }

    #[test]
    fn one_second_of_audio_is_forty_nine_frames() {
        let cfg = released();
        assert_eq!(cfg.conv_output_lengths(&[16000]), vec![49]);
        assert_eq!(cfg.conv_output_lengths(&[8000, 16000]), vec![24, 49]);
    }

    #[test]
    fn rejects_impossible_configurations() {
        let mut cfg = released();
        cfg.encoder_attention_heads = 5; // 768 % 5 != 0
        assert!(cfg.validate().is_err());

        let mut cfg = released();
        cfg.extractor_mode = "layer_norm".into();
        assert!(cfg.validate().is_err());

        let mut cfg = released();
        cfg.conv_pos = 7; // odd, so SamePad cannot strip one frame
        assert!(cfg.validate().is_err());

        let mut cfg = released();
        cfg.layer_norm_first = true;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn defaults_fill_in_missing_fields() {
        let cfg = ContentVecConfig::from_json(
            r#"{"conv_feature_layers": [[512,10,5]]}"#,
        )
        .unwrap();
        assert_eq!(cfg.encoder_layers, 12);
        assert_eq!(cfg.encoder_layers_1, 1);
        assert_eq!(cfg.encoder_embed_dim, 768);
        assert_eq!(cfg.sample_rate, 16000);
        assert_eq!(cfg.speaker_embedding_dim, 256);
        assert_eq!(cfg.activation_fn, "gelu");
    }
}

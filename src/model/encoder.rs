//! `wav2vec2_1.py::TransformerEncoder_1` and its two layer flavours.
//!
//! At inference the encoder is a plain post-norm stack: `encoder_layers` plain
//! `TransformerSentenceEncoderLayer`s followed by `encoder_layers_1`
//! speaker-conditioned `TransformerSentenceEncoderLayer_1`s whose layer norms
//! are driven by the speaker embedding.

use burn::tensor::activation::{gelu, relu};
use burn::tensor::{Bool, Tensor};

use crate::config::{Activation, ContentVecConfig};
use crate::error::Result;
use crate::linear::{Conv1d, Linear};
use crate::model::attention::MultiHeadAttention;
use crate::norm::{LayerNorm, Norm};
use crate::weights::Loader;

/// Convolutional positional embedding: `weight_norm`ed `Conv1d`, `SamePad`,
/// `GELU`.
#[derive(Debug, Clone)]
pub struct PosConv {
    conv: Conv1d,
}

impl PosConv {
    fn load(loader: &Loader, groups: usize) -> Result<Self> {
        // A checkpoint saved before de-weight-norming would carry the plain
        // `weight`; the normal case stores `weight_g`/`weight_v`.
        let (weight, bias) = match loader.try_tensor3("encoder.pos_conv.0.weight")? {
            Some(weight) => (weight, loader.tensor1("encoder.pos_conv.0.bias")?),
            None => {
                let g = loader.tensor3("encoder.pos_conv.0.weight_g")?;
                let v = loader.tensor3("encoder.pos_conv.0.weight_v")?;
                let bias = loader.tensor1("encoder.pos_conv.0.bias")?;
                // `norm_except_dim(v, 2, dim=2)` reduces every axis but the
                // kernel axis, i.e. `g * v / ||v||_{out, in}`.
                let sq = v.clone() * v.clone();
                let norm = sq.sum_dims(&[0, 1]).sqrt();
                (g * (v / norm), bias)
            }
        };

        let kernel = weight.dims()[2];
        Ok(Self {
            conv: Conv1d {
                weight,
                bias: Some(bias),
                stride: 1,
                groups,
                padding: kernel / 2,
            },
        })
    }

    /// `[batch, time, channels] -> [batch, time, channels]`
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [_, _, time] = x.dims();
        let y = self.conv.forward(x);
        // `SamePad(kernel)` slices `x[:, :, :-1]` for even kernels, which
        // undoes the extra frame the symmetric padding introduced.
        gelu(y.narrow(2, 0, time))
    }
}

/// One encoder block.
#[derive(Debug, Clone)]
pub struct EncoderLayer {
    self_attn: MultiHeadAttention,
    self_attn_layer_norm: Norm,
    fc1: Linear,
    fc2: Linear,
    final_layer_norm: Norm,
    activation: Activation,
}

impl EncoderLayer {
    fn load(
        loader: &Loader,
        key: &str,
        cfg: &ContentVecConfig,
        self_attn_norm: Norm,
        final_norm: Norm,
    ) -> Result<Self> {
        Ok(Self {
            self_attn: MultiHeadAttention::load(
                loader,
                &format!("{key}.self_attn"),
                cfg.encoder_attention_heads,
                cfg.encoder_embed_dim,
            )?,
            self_attn_layer_norm: self_attn_norm,
            fc1: loader.linear(&format!("{key}.fc1"))?,
            fc2: loader.linear(&format!("{key}.fc2"))?,
            final_layer_norm: final_norm,
            activation: Activation::parse(&cfg.activation_fn)?,
        })
    }

    /// `layer_norm_first = false` (the only supported variant): residual
    /// additions happen *before* each layer norm.
    fn forward(
        &self,
        x: Tensor<3>,
        spk_emb: Option<&Tensor<2>>,
        key_padding_mask: Option<Tensor<2, Bool>>,
    ) -> Tensor<3> {
        let residual = x.clone();
        let attn = self.self_attn.forward(x, key_padding_mask);
        let x = residual + attn;
        let x = self.self_attn_layer_norm.forward(x, spk_emb);

        let residual = x.clone();
        let hidden = self.fc1.forward(x);
        let hidden = match self.activation {
            Activation::Gelu => gelu(hidden),
            Activation::Relu => relu(hidden),
        };
        let x = residual + self.fc2.forward(hidden);

        self.final_layer_norm.forward(x, spk_emb)
    }
}

/// The full transformer stack.
#[derive(Debug, Clone)]
pub struct TransformerEncoder {
    pos_conv: PosConv,
    layer_norm: LayerNorm,
    layers: Vec<EncoderLayer>,
    /// Number of leading plain layers (`args.encoder_layers`); the rest are
    /// speaker-conditioned.
    num_plain: usize,
}

impl TransformerEncoder {
    pub(crate) fn load(loader: &Loader, cfg: &ContentVecConfig) -> Result<Self> {
        let pos_conv = PosConv::load(loader, cfg.conv_pos_groups)?;
        let layer_norm = LayerNorm::load(loader, "encoder.layer_norm")?;

        let mut layers = Vec::with_capacity(cfg.encoder_layers + cfg.encoder_layers_1);
        for i in 0..cfg.encoder_layers {
            let key = format!("encoder.layers.{i}");
            // Plain layers use `torch.nn.LayerNorm` directly.
            let self_attn = Norm::Plain(LayerNorm::load(
                loader,
                &format!("{key}.self_attn_layer_norm"),
            )?);
            let final_norm =
                Norm::Plain(LayerNorm::load(loader, &format!("{key}.final_layer_norm"))?);
            layers.push(EncoderLayer::load(loader, &key, cfg, self_attn, final_norm)?);
        }
        for i in 0..cfg.encoder_layers_1 {
            let idx = cfg.encoder_layers + i;
            let key = format!("encoder.layers.{idx}");
            let self_attn = Norm::Cond(crate::norm::CondLayerNorm::load(
                loader,
                &format!("{key}.self_attn_layer_norm"),
            )?);
            let final_norm = Norm::Cond(crate::norm::CondLayerNorm::load(
                loader,
                &format!("{key}.final_layer_norm"),
            )?);
            layers.push(EncoderLayer::load(loader, &key, cfg, self_attn, final_norm)?);
        }

        Ok(Self {
            pos_conv,
            layer_norm,
            layers,
            num_plain: cfg.encoder_layers,
        })
    }

    /// `[batch, time, channels]` in, `[batch, time, channels]` out.
    pub fn forward(
        &self,
        x: Tensor<3>,
        spk_emb: &Tensor<2>,
        padding_mask: Option<Tensor<2, Bool>>,
        tgt_layer: Option<usize>,
    ) -> Tensor<3> {
        let x = match &padding_mask {
            // fairseq's `index_put(x, padding_mask, 0)`.
            Some(mask) => {
                let [b, t, c] = x.dims();
                let mask = mask
                    .clone()
                    .unsqueeze_dims::<3>(&[-1])
                    .expand([b, t, c]);
                x.mask_fill(mask, 0.0f32)
            }
            None => x,
        };

        // Positional convolution, `x = x + pos_conv(x^T)^T`.
        let x_conv = self.pos_conv.forward(x.clone().swap_dims(1, 2));
        let x = x + x_conv.swap_dims(1, 2);

        // [B, T, C] -> [T, B, C]
        let x = x.swap_dims(0, 1);
        let mut h = self.layer_norm.forward(x);

        for (i, layer) in self.layers.iter().enumerate() {
            let spk = (i >= self.num_plain).then_some(spk_emb);
            h = layer.forward(h, spk, padding_mask.clone());
            if Some(i) == tgt_layer {
                break;
            }
        }

        h.swap_dims(0, 1)
    }
}

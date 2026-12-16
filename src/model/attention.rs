//! `fairseq/modules/multihead_attention.py` reduced to what inference needs:
//! four learned projections, scaled dot-product attention with an optional
//! key-padding mask, and no dropout (evaluation mode).

use burn::tensor::{Bool, Tensor, activation::softmax};

use crate::error::Result;
use crate::linear::Linear;
use crate::weights::Loader;

#[derive(Debug, Clone)]
pub struct MultiHeadAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    num_heads: usize,
    /// `head_dim ** -0.5`, pre-computed like fairseq's `scaling` attribute.
    scaling: f32,
}

impl MultiHeadAttention {
    pub(crate) fn load(loader: &Loader, key: &str, num_heads: usize, embed_dim: usize) -> Result<Self> {
        if embed_dim % num_heads != 0 {
            return Err(crate::error::Error::Weights(format!(
                "{key}: embed_dim {embed_dim} not divisible by {num_heads} heads"
            )));
        }
        let [q, k, v, out] = loader.attention(key)?;
        Ok(Self {
            q,
            k,
            v,
            out,
            num_heads,
            scaling: (embed_dim as f64 / num_heads as f64).sqrt().recip() as f32,
        })
    }

    /// Self-attention over `(time, batch, channels)`.
    ///
    /// `key_padding_mask` is `[batch, time]` with `true` marking *padded*
    /// positions, matching fairseq's convention.
    pub fn forward(&self, x: Tensor<3>, key_padding_mask: Option<Tensor<2, Bool>>) -> Tensor<3> {
        let [t, b, c] = x.dims();
        let heads = self.num_heads;
        let head_dim = c / heads;
        let batched = b * heads;

        let q = self.q.forward(x.clone()).mul_scalar(self.scaling);
        let k = self.k.forward(x.clone());
        let v = self.v.forward(x);

        // [T, B, C] -> [T, B*H, Dh] -> [B*H, T, Dh]
        let q = q.reshape([t, batched, head_dim]).swap_dims(0, 1);
        let k = k.reshape([t, batched, head_dim]).swap_dims(0, 1);
        let v = v.reshape([t, batched, head_dim]).swap_dims(0, 1);

        let mut scores = q.matmul(k.swap_dims(1, 2)); // [B*H, T, T]

        if let Some(mask) = key_padding_mask {
            // [B, S] -> [B, 1, S] -> [B*H, S] -> [B*H, 1, S] -> [B*H, T, S]
            let mask = mask
                .unsqueeze_dims::<3>(&[1])
                .repeat_dim(1, heads)
                .reshape([batched, t])
                .unsqueeze_dims::<3>(&[1])
                .expand([batched, t, t]);
            scores = scores.mask_fill(mask, f32::NEG_INFINITY);
        }

        let probs = softmax(scores, 2);
        let context = probs.matmul(v); // [B*H, T, Dh]

        // Back to [T, B, C]; `reshape` materialises the permutation.
        self.out.forward(context.swap_dims(0, 1).reshape([t, b, c]))
    }
}

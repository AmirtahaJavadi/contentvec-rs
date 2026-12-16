//! Minimal building blocks shared by the model.

use burn::tensor::{Tensor, module::conv1d, ops::ConvOptions};

/// A `torch.nn.Linear` stored as `[in_features, out_features]`.
///
/// The transposition is done once at load time so the hot path is a single
/// `matmul` plus an optional bias add.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Tensor<2>,
    pub bias: Option<Tensor<1>>,
}

impl Linear {
    /// Applies `x @ W + b` over the last dimension of `x`.
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        // `unsqueeze` pads with leading ones, which is exactly what the batched
        // matmul check wants: `[1, ..., 1, in, out]`.
        let mut y = x.matmul(self.weight.clone().unsqueeze::<D>());
        if let Some(bias) = &self.bias {
            y = y + bias.clone().unsqueeze::<D>();
        }
        y
    }
}

/// A `torch.nn.Conv1d` restricted to the settings ContentVec uses.
#[derive(Debug, Clone)]
pub struct Conv1d {
    /// `[out_channels, in_channels / groups, kernel_size]`
    pub weight: Tensor<3>,
    pub bias: Option<Tensor<1>>,
    pub stride: usize,
    pub groups: usize,
    pub padding: usize,
}

impl Conv1d {
    /// Input/output layout: `[batch, channels, time]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let padding = self.padding;
        conv1d(
            x,
            self.weight.clone(),
            self.bias.clone(),
            ConvOptions::new_with_padding(
                [self.stride],
                [(padding, padding)],
                [1],
                self.groups,
            ),
        )
    }
}

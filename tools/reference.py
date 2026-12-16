"""Standalone PyTorch reimplementation of ContentVec's inference path.

This mirrors ``contentvec/models/hubert/contentvec.py`` and
``contentvec/models/wav2vec/wav2vec2_1.py`` closely enough that:

* every parameter ends up under the same state-dict key the Rust loader
  expects, and
* the forward pass reproduces fairseq's exact semantics (post-norm layers,
  ``weight_norm`` on the positional convolution, ``CondLayerNorm`` normalising
  over batch *and* channels, key-padding masks applied as ``-inf``).

It exists so the Rust port can be validated against real PyTorch operators
without needing fairseq installed.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def conv_output_lengths(cfg: dict, lengths) -> list[int]:
    """Frame counts after the convolutional stack (fairseq's `(L-400)/320+1`)."""
    out = []
    for length in lengths:
        length = int(length)
        for _dim, kernel, stride in cfg["conv_feature_layers"]:
            length = (length - kernel) // stride + 1
        out.append(max(length, 0))
    return out


def lengths_to_padding_mask(lengths, width: int) -> torch.Tensor:
    lengths = torch.as_tensor(lengths, dtype=torch.long)
    return torch.arange(width, dtype=torch.long)[None, :] >= lengths[:, None]


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #
class SamePad(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.remove = 1 if kernel_size % 2 == 0 else 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.remove] if self.remove else x


class CondLayerNorm(nn.Module):
    """``contentvec/modules/cond_layer_norm.py::CondLayerNorm``."""

    def __init__(self, dim_last: int, eps: float = 1e-5, dim_spk: int = 256):
        super().__init__()
        self.eps = eps
        self.weight_ln = nn.Linear(dim_spk, dim_last, bias=False)
        self.bias_ln = nn.Linear(dim_spk, dim_last, bias=False)

    def forward(self, x: torch.Tensor, spk_emb: torch.Tensor) -> torch.Tensor:
        weight = self.weight_ln(spk_emb)
        bias = self.bias_ln(spk_emb)
        # Normalises over every axis but the leading one: for (T, B, C) that is
        # batch *and* channels jointly.
        return F.layer_norm(x, x.size()[1:], weight, bias, self.eps)


class FairseqAttention(nn.Module):
    """``fairseq.modules.MultiheadAttention`` reduced to self-attention."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.num_heads = heads
        self.head_dim = dim // heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, key_padding_mask=None):
        tgt_len, bsz, embed_dim = x.shape
        heads = self.num_heads

        q = self.q_proj(x) * self.scaling
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(tgt_len, bsz * heads, self.head_dim).transpose(0, 1)
        k = k.view(tgt_len, bsz * heads, self.head_dim).transpose(0, 1)
        v = v.view(tgt_len, bsz * heads, self.head_dim).transpose(0, 1)

        attn = torch.bmm(q, k.transpose(1, 2))
        if key_padding_mask is not None:
            mask = key_padding_mask[:, None, :].repeat_interleave(heads, dim=0)
            attn = attn.masked_fill(mask, float("-inf"))

        probs = F.softmax(attn, dim=-1)
        ctx = torch.bmm(probs, v)
        ctx = ctx.transpose(0, 1).contiguous().view(tgt_len, bsz, embed_dim)
        return self.out_proj(ctx)


class PlainLayer(nn.Module):
    """``TransformerSentenceEncoderLayer`` with ``layer_norm_first=False``."""

    def __init__(self, dim: int, ffn: int, heads: int, activation: str):
        super().__init__()
        self.activation = activation
        self.self_attn = FairseqAttention(dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn)
        self.fc2 = nn.Linear(ffn, dim)
        self.final_layer_norm = nn.LayerNorm(dim)

    def _activate(self, x):
        return F.gelu(x) if self.activation == "gelu" else F.relu(x)

    def forward(self, x, spk_emb=None, key_padding_mask=None):
        residual = x
        x = self.self_attn(x, key_padding_mask)
        x = residual + x
        x = self.self_attn_layer_norm(x)

        residual = x
        x = self._activate(self.fc1(x))
        x = self.fc2(x)
        x = residual + x
        return self.final_layer_norm(x)


class CondLayer(PlainLayer):
    """``TransformerSentenceEncoderLayer_1``: identical, cond-normed layers."""

    def __init__(self, dim: int, ffn: int, heads: int, activation: str, dim_spk: int):
        super().__init__(dim, ffn, heads, activation)
        self.self_attn_layer_norm = CondLayerNorm(dim, dim_spk=dim_spk)
        self.final_layer_norm = CondLayerNorm(dim, dim_spk=dim_spk)

    def forward(self, x, spk_emb, key_padding_mask=None):
        residual = x
        x = self.self_attn(x, key_padding_mask)
        x = residual + x
        x = self.self_attn_layer_norm(x, spk_emb)

        residual = x
        x = self._activate(self.fc1(x))
        x = self.fc2(x)
        x = residual + x
        return self.final_layer_norm(x, spk_emb)


class ConvFeatureExtractionModel(nn.Module):
    def __init__(self, conv_layers, conv_bias: bool, mode: str = "default"):
        super().__init__()
        assert mode == "default", "only the default extractor mode is ported"
        blocks = []
        in_ch = 1
        for i, (dim, kernel, stride) in enumerate(conv_layers):
            layers = [nn.Conv1d(in_ch, dim, kernel, stride=stride, bias=conv_bias)]
            if i == 0:
                # `Fp32GroupNorm(dim, dim)` sits at index 2 because fairseq
                # keeps a Dropout module at index 1.
                layers.append(nn.Dropout(0.0))
                layers.append(nn.GroupNorm(dim, dim))
            layers.append(nn.GELU())
            blocks.append(nn.Sequential(*layers))
            in_ch = dim
        self.conv_layers = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        for block in self.conv_layers:
            x = block(x)
        return x


class TransformerEncoder(nn.Module):
    """``wav2vec2_1.py::TransformerEncoder_1``."""

    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["encoder_embed_dim"]
        kernel = cfg["conv_pos"]

        conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel,
            padding=kernel // 2,
            groups=cfg["conv_pos_groups"],
        )
        conv = nn.utils.weight_norm(conv, name="weight", dim=2)
        self.pos_conv = nn.Sequential(conv, SamePad(kernel), nn.GELU())

        layers = []
        for _ in range(cfg["encoder_layers"]):
            layers.append(
                PlainLayer(
                    dim,
                    cfg["encoder_ffn_embed_dim"],
                    cfg["encoder_attention_heads"],
                    cfg["activation_fn"],
                )
            )
        for _ in range(cfg["encoder_layers_1"]):
            layers.append(
                CondLayer(
                    dim,
                    cfg["encoder_ffn_embed_dim"],
                    cfg["encoder_attention_heads"],
                    cfg["activation_fn"],
                    cfg["speaker_embedding_dim"],
                )
            )
        self.layers = nn.ModuleList(layers)
        self.layer_norm = nn.LayerNorm(dim)
        self.num_layers = cfg["encoder_layers"]
        assert not cfg["layer_norm_first"]

    def forward(self, x, spk_emb, padding_mask=None, tgt_layer=None):
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0)

        x = x + self.pos_conv(x.transpose(1, 2)).transpose(1, 2)
        x = x.transpose(0, 1)
        x = self.layer_norm(x)

        for i, layer in enumerate(self.layers):
            if i < self.num_layers:
                x = layer(x, None, padding_mask)
            else:
                x = layer(x, spk_emb, padding_mask)
            if tgt_layer is not None and i == tgt_layer:
                break

        return x.transpose(0, 1)


class ContentVec(nn.Module):
    """``contentvec/models/hubert/contentvec.py::ContentvecModel`` (inference)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.feature_extractor = ConvFeatureExtractionModel(
            cfg["conv_feature_layers"], cfg["conv_bias"], cfg["extractor_mode"]
        )
        embed = cfg["conv_feature_layers"][-1][0]
        self.layer_norm = nn.LayerNorm(embed)
        self.post_extract_proj = (
            None
            if embed == cfg["encoder_embed_dim"]
            else nn.Linear(embed, cfg["encoder_embed_dim"])
        )
        self.encoder = TransformerEncoder(cfg)

    @torch.no_grad()
    def extract_features(self, source, spk_emb, input_lengths=None, output_layer=None):
        features = self.feature_extractor(source)

        padding_mask = None
        if input_lengths is not None:
            feat_lens = conv_output_lengths(self.cfg, input_lengths)
            padding_mask = lengths_to_padding_mask(feat_lens, features.shape[2])

        features = features.transpose(1, 2)
        features = self.layer_norm(features)
        if self.post_extract_proj is not None:
            features = self.post_extract_proj(features)

        tgt_layer = None if output_layer is None else output_layer - 1
        x = self.encoder(features, spk_emb, padding_mask, tgt_layer)
        return x, padding_mask


# --------------------------------------------------------------------------- #
# fixture initialisation
# --------------------------------------------------------------------------- #
def init_fixture(model: nn.Module, seed: int = 1234) -> nn.Module:
    """Deterministic, numerically sane random weights."""
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        if name.endswith("weight_ln.weight") or name.endswith("bias_ln.weight"):
            p.data.normal_(0.0, 0.10)
        elif name.endswith("layer_norm.weight") or name == "feature_extractor.conv_layers.0.2.weight":
            p.data.fill_(1.0).add_(0.05 * torch.randn_like(p))
        elif name.endswith("layer_norm.bias") or name == "feature_extractor.conv_layers.0.2.bias":
            p.data.normal_(0.0, 0.05)
        elif name.endswith("weight_g"):
            p.data.fill_(1.0).add_(0.05 * torch.randn_like(p))
        elif name.endswith("weight_v"):
            p.data.normal_(0.0, 0.05)
        elif p.dim() >= 2:
            p.data.normal_(0.0, 0.05)
        else:
            p.data.normal_(0.0, 0.02)
    return model


def default_small_config() -> dict:
    """A scaled-down but structurally faithful ContentVec configuration."""
    return {
        "conv_feature_layers": [
            [32, 10, 5],
            [32, 3, 2],
            [32, 3, 2],
            [32, 3, 2],
            [32, 2, 2],
            [32, 2, 2],
        ],
        "extractor_mode": "default",
        "conv_bias": False,
        "encoder_layers": 2,
        "encoder_layers_1": 1,
        "encoder_embed_dim": 48,
        "encoder_ffn_embed_dim": 96,
        "encoder_attention_heads": 4,
        "activation_fn": "gelu",
        "layer_norm_first": False,
        "conv_pos": 8,
        "conv_pos_groups": 4,
        "sample_rate": 16000,
        "speaker_embedding_dim": 16,
    }

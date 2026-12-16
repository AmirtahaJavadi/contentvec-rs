#!/usr/bin/env python3
"""Convert a fairseq ContentVec checkpoint into the two files `contentvec-rs` reads.

Input is a released ``.pt`` checkpoint (the object ``fairseq.checkpoint_utils`` /
the ContentVec repo produce). Output is:

* ``config.json``  — the flat schema ``ContentVecConfig`` deserialises, and
* ``model.safetensors`` — only the tensors the inference path actually uses.

Usage::

    python tools/convert_checkpoint.py checkpoint_best.pt --out converted/
    python tools/convert_checkpoint.py checkpoint_best.pt --out converted/ \\
        --config-json already-extracted-config.json

Fields that are not recorded in the checkpoint (``sample_rate``, the
speaker-embedding width) are taken from the task config or inferred from the
shaped of the conditioned layer norms, so no manual editing is normally needed.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

# Prefixes that belong to the inference graph. Everything else in the
# checkpoint (`mask_emb`, `final_proj`, `target_glu`, criterion heads, …) is
# pre-training only and is dropped.
KEEP_PREFIXES = (
    "feature_extractor.",
    "layer_norm.",
    "post_extract_proj.",
    "encoder.pos_conv.",
    "encoder.layer_norm.",
    "encoder.layers.",
)

MODEL_DEFAULTS = {
    "extractor_mode": "default",
    "conv_bias": False,
    "encoder_layers": 12,
    "encoder_layers_1": 1,
    "encoder_embed_dim": 768,
    "encoder_ffn_embed_dim": 3072,
    "encoder_attention_heads": 12,
    "activation_fn": "gelu",
    "layer_norm_first": False,
    "conv_pos": 128,
    "conv_pos_groups": 16,
}


def get(obj, key, default=None):
    """Read `key` from an OmegaConf ``DictConfig``, a mapping or a Namespace."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    if hasattr(obj, key):
        value = getattr(obj, key)
        return default if value is None else value
    return default


def as_dict(obj):
    """Flatten an OmegaConf node to plain containers when possible."""
    if obj is None:
        return None
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(obj):
            return OmegaConf.to_container(obj, resolve=True)
    except Exception:  # pragma: no cover - omegaconf is optional
        pass
    if isinstance(obj, dict):
        return dict(obj)
    return obj


def eval_conv_layers(expr):
    """`'[(512,10,5)] + [(512,3,2)] * 4'` -> `[[512,10,5], ...]`."""
    if isinstance(expr, str):
        try:
            expr = ast.literal_eval(expr)
        except (ValueError, SyntaxError):
            # The stored expression is a plain list literal in every released
            # config; fall back to a restricted eval if it ever is not.
            expr = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
    return [[int(v) for v in layer] for layer in expr]


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as first:
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception as second:
            raise SystemExit(
                f"could not read {path}:\n  weights_only=True  -> {first}\n"
                f"  weights_only=False -> {second}\n"
                "If the checkpoint stores fairseq dataclass objects, install "
                "fairseq (or extract the config by hand and pass --config-json)."
            ) from second


def split_configs(ckpt):
    """Return `(model_cfg, task_cfg)` however the checkpoint nests them."""
    cfg = ckpt.get("cfg") or ckpt.get("args")
    if cfg is None:
        return None, None

    nested_model = get(cfg, "model")
    nested_task = get(cfg, "task")
    if nested_model is not None or nested_task is not None:
        return as_dict(nested_model), as_dict(nested_task)

    # Older checkpoints store one flat Namespace holding the model fields.
    return as_dict(cfg), as_dict(get(cfg, "task_cfg") or ckpt.get("task_cfg"))


def infer_spk_dim(state) -> int:
    """Speaker width from a conditioned layer norm, else 256."""
    for key, value in state.items():
        if key.endswith("self_attn_layer_norm.weight_ln.weight") and value.ndim == 2:
            return int(value.shape[1])
        if key.endswith("final_layer_norm.weight_ln.weight") and value.ndim == 2:
            return int(value.shape[1])
    return 256


def infer_conv_bias(state) -> bool:
    return any(
        key.startswith("feature_extractor.conv_layers.") and key.endswith(".0.bias")
        for key in state
    )


def build_config(model_cfg, task_cfg, state, override: dict | None) -> dict:
    if model_cfg is None and override is None:
        raise SystemExit(
            "the checkpoint carries no readable config; pass --config-json "
            "with a config.json produced by hand"
        )

    cfg = dict(MODEL_DEFAULTS)
    for key in MODEL_DEFAULTS:
        value = get(model_cfg, key)
        if value is not None:
            cfg[key] = value

    if model_cfg is not None and get(model_cfg, "conv_feature_layers") is not None:
        cfg["conv_feature_layers"] = eval_conv_layers(
            get(model_cfg, "conv_feature_layers")
        )

    cfg["conv_bias"] = infer_conv_bias(state)
    cfg["sample_rate"] = int(get(task_cfg, "sample_rate", 16000) or 16000)
    cfg["speaker_embedding_dim"] = infer_spk_dim(state)

    if override:
        cfg.update(override)

    if "conv_feature_layers" not in cfg:
        raise SystemExit("could not determine conv_feature_layers")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path, help="fairseq .pt checkpoint")
    parser.add_argument(
        "--out", type=Path, default=Path("converted"), help="output directory"
    )
    parser.add_argument(
        "--config-json",
        type=Path,
        help="reuse an existing config.json instead of reading the checkpoint",
    )
    args = parser.parse_args()

    ckpt = load_checkpoint(args.checkpoint)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise SystemExit(
            f"{args.checkpoint} does not look like a fairseq checkpoint "
            "(no 'model' key)"
        )
    state = ckpt["model"]
    print(f"checkpoint: {args.checkpoint} ({len(state)} tensors)")

    if args.config_json is not None:
        cfg = json.loads(args.config_json.read_text())
        print(f"config:     {args.config_json}")
    else:
        model_cfg, task_cfg = split_configs(ckpt)
        cfg = build_config(model_cfg, task_cfg, state, None)
        print("config:     read from the checkpoint")

    kept = {}
    dropped = []
    for key, value in state.items():
        if any(key.startswith(prefix) for prefix in KEEP_PREFIXES):
            kept[key] = value.detach().cpu().contiguous().to(torch.float32)
        else:
            dropped.append(key)
    if not kept:
        raise SystemExit("no tensors matched the inference path")
    print(f"weights:    kept {len(kept)}, dropped {len(dropped)} pre-training tensors")
    if dropped:
        print("            e.g. " + ", ".join(dropped[:3]))

    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "config.json"
    weights_path = args.out / "model.safetensors"
    config_path.write_text(json.dumps(cfg, indent=2) + "\n")
    save_file(kept, str(weights_path))

    cfg_obj = {"conv_feature_layers": cfg["conv_feature_layers"]}
    layers = eval_conv_layers(cfg["conv_feature_layers"])
    downsample = 1
    for _dim, _k, stride in layers:
        downsample *= stride
    print(f"config:     {config_path}")
    print(f"weights:    {weights_path} ({weights_path.stat().st_size / 1e6:.1f} MB)")
    print(
        f"summary:    {cfg['encoder_layers']}+{cfg['encoder_layers_1']} layers, "
        f"{cfg['encoder_embed_dim']} dim, {cfg['encoder_attention_heads']} heads, "
        f"{downsample}x downsample, spk dim {cfg['speaker_embedding_dim']}"
    )
    del cfg_obj

    # Sanity: the shapes must satisfy the invariants the Rust side checks.
    if cfg["encoder_embed_dim"] % cfg["encoder_attention_heads"] != 0:
        raise SystemExit("encoder_embed_dim is not divisible by encoder_attention_heads")
    if cfg["conv_pos"] % 2 != 0:
        raise SystemExit("conv_pos must be even")


if __name__ == "__main__":
    sys.exit(main())

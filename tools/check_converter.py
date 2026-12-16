#!/usr/bin/env python3
"""Round-trip check for ``tools/convert_checkpoint.py``.

No released ContentVec checkpoint ships with this repository, so this script
builds a fairseq-shaped ``.pt`` out of the committed fixtures instead:

* nests the config the way fairseq does (``cfg.model`` / ``cfg.task``),
* stores ``conv_feature_layers`` as the Python list *expression* the released
  config uses (``'[(512,10,5)] + [(512,3,2)] * 4 + ...'``),
* adds pre-training tensors (``mask_emb``, ``final_proj``, ``target_glu``) that
  the converter must drop,

then asserts that the converted ``config.json`` / ``model.safetensors`` are
identical to ``tests/fixtures/``.

Usage::

    python tools/check_converter.py [output-dir]

Needs ``torch`` and ``safetensors``. The default output directory is the
git-ignored ``converted/`` at the repository root.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

root = Path(__file__).resolve().parents[1]
fixtures = root / "tests" / "fixtures"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "converted"
out.mkdir(parents=True, exist_ok=True)

cfg = json.loads((fixtures / "config.json").read_text())
state = dict(load_file(str(fixtures / "model.safetensors")))

# Pre-training-only tensors the converter has to leave behind.
state["mask_emb"] = torch.zeros(768)
state["final_proj.weight"] = torch.zeros(768, 512)
state["target_glu.weight"] = torch.zeros(768, 768)

# fairseq stores this as a Python list expression, not a nested list.
layers = cfg["conv_feature_layers"]
expr = f"[{tuple(layers[0])}]" + "".join(
    f" + [{tuple(layer)}] * 1" for layer in layers[1:]
)
checkpoint = out / "fake_checkpoint.pt"
torch.save(
    {
        "cfg": {
            "model": {
                **{k: v for k, v in cfg.items() if k != "conv_feature_layers"},
                "conv_feature_layers": expr,
            },
            "task": {"sample_rate": cfg["sample_rate"]},
        },
        "model": state,
        "optimizer": {"state": {}},
    },
    checkpoint,
)
print(f"fake checkpoint: {checkpoint} ({len(state)} tensors)")

proc = subprocess.run(
    [
        sys.executable,
        str(root / "tools" / "convert_checkpoint.py"),
        str(checkpoint),
        "--out",
        str(out),
    ],
    capture_output=True,
    text=True,
)
print(proc.stdout, end="")
if proc.returncode != 0:
    print(proc.stderr, file=sys.stderr)
    sys.exit(proc.returncode)

converted_cfg = json.loads((out / "config.json").read_text())
converted = load_file(str(out / "model.safetensors"))

for key in (
    "conv_feature_layers",
    "encoder_layers",
    "encoder_layers_1",
    "encoder_embed_dim",
    "encoder_attention_heads",
    "conv_pos",
    "conv_pos_groups",
    "sample_rate",
):
    assert converted_cfg[key] == cfg[key], (key, converted_cfg[key], cfg[key])
assert converted_cfg["speaker_embedding_dim"] == cfg["speaker_embedding_dim"] == 16
assert converted_cfg["conv_bias"] is False, "a bias-less extractor kept its bias"

original = load_file(str(fixtures / "model.safetensors"))
assert set(converted) == set(original), set(converted) ^ set(original)
for key, value in original.items():
    assert converted[key].dtype == torch.float32, key
    assert torch.equal(converted[key], value), key
assert not any(
    key in converted for key in ("mask_emb", "final_proj.weight", "target_glu.weight")
)

print(f"OK: {len(converted)} tensors preserved, config matches the fixture")

#!/usr/bin/env python3
"""Generate golden fixtures for the Rust integration tests.

Creates ``tests/fixtures`` containing a tiny but structurally faithful
ContentVec (random weights, fixed seeds), the waveforms it runs on, and the
expected outputs computed with real PyTorch operators.

Usage::

    python tools/gen_fixtures.py [--out tests/fixtures]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reference import ContentVec, default_small_config, init_fixture  # noqa: E402

# Sample counts used for the two batch items (must survive the conv stack).
LONG, SHORT = 4000, 3000
# Output layer 2 == "stop after the second plain layer".
LAYER_CASE = 2


def write_f32(path: Path, tensor: torch.Tensor) -> list[int]:
    tensor = tensor.detach().cpu().to(torch.float32).contiguous()
    path.write_bytes(tensor.numpy().tobytes())
    return list(tensor.shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "tests" / "fixtures",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = default_small_config()
    model = init_fixture(ContentVec(cfg)).eval()

    state = {
        key: value.detach().cpu().to(torch.float32).contiguous()
        for key, value in model.state_dict().items()
    }
    # `weight_norm` recomputes `weight` on the fly; real fairseq checkpoints
    # only store `weight_g`/`weight_v`, and that is the path we want covered.
    state.pop("encoder.pos_conv.0.weight", None)
    assert "encoder.pos_conv.0.weight_g" in state, sorted(state)[:20]
    save_file(state, str(args.out / "model.safetensors"))
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    torch.manual_seed(7)
    spk = torch.randn(2, cfg["speaker_embedding_dim"])
    batch = torch.zeros(2, LONG)
    for row, length in enumerate((LONG, SHORT)):
        batch[row, :length] = torch.randn(length) * 0.1
    single = batch[:1]

    cases = []

    def add(name, source, spk_rows, lengths, layer):
        output, _ = model.extract_features(
            source, spk[spk_rows], input_lengths=lengths, output_layer=layer
        )
        write_f32(args.out / f"{name}_input.f32", source)
        shape = write_f32(args.out / f"{name}_out.f32", output)
        cases.append(
            {
                "name": name,
                "input": f"{name}_input.f32",
                "input_shape": list(source.shape),
                "spk_rows": spk_rows,
                "lengths": lengths,
                "layer": layer,
                "expected": f"{name}_out.f32",
                "expected_shape": shape,
            }
        )
        print(f"  {name}: input {list(source.shape)} -> output {shape}")

    add("single", single, [0], None, None)
    add("batch", batch, [0, 1], [LONG, SHORT], None)
    add("layer", single, [0], None, LAYER_CASE)

    write_f32(args.out / "spk.f32", spk)

    manifest = {
        "config": "config.json",
        "checkpoint": "model.safetensors",
        "spk": {"file": "spk.f32", "shape": list(spk.shape)},
        "tolerance": 1e-4,
        "cases": cases,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote fixtures to {args.out}")


if __name__ == "__main__":
    main()

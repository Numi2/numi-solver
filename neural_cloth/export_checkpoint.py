"""Export the pinned public NeDO checkpoint and independent CPU inference fixtures."""

import argparse
import hashlib
import importlib
import struct
import sys
import types
from pathlib import Path

import numpy as np
import torch

CHECKPOINT_SHA = "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"
LAYERS = (
    "input_encoder.0",
    "input_encoder.2",
    "blocks.0.norm1",
    "blocks.0.projection",
    "blocks.0.norm2",
    "blocks.0.mlp.0",
    "blocks.0.mlp.2",
    "output_norm",
    "direction_head.0",
    "direction_head.2",
    "scale_head.0",
    "scale_head.2",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkpoint = args.upstream / "checkpoints/2026-12-05.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError("Unexpected NeDO checkpoint")
    # Only the upstream pure PyTorch network and state classes are needed.
    for name, path in (("nedo", "nedo"), ("nedo.nn", "nedo/nn")):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(args.upstream / path)]
        sys.modules[name] = pkg
    nn = importlib.import_module("nedo.nn.network")
    data = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = nn.LearnedOptimizer(**data["config"]["network"]).eval()
    model.load_state_dict(data["network"], strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "nedo-fp32.bin").open("wb") as out:
        out.write(b"NUMINED1")
        for layer in LAYERS:
            for field in ("weight", "bias"):
                t = data["network"][f"{layer}.{field}"]
                if t.ndim == 2:
                    t = t.T
                out.write(t.contiguous().numpy().astype("<f4").tobytes())
    count = 19
    pairs = {(i, i) for i in range(count)}
    for i in range(count - 1):
        pairs.update(((i, i + 1), (i + 1, i)))
    pairs.update(((3, 15), (15, 3), (7, 17), (17, 7)))
    graph = nn.MeshGraph.build(torch.tensor(sorted(pairs)).T.contiguous(), count)
    pins = torch.arange(count) % 8 == 0
    with torch.no_grad(), (args.output / "parity.bin").open("wb") as out:
        out.write(b"NEDOTST1")
        out.write(struct.pack("<III", count, len(pairs), 4))

        def write(t, dtype):
            out.write(t.detach().cpu().numpy().astype(dtype).tobytes())

        write(graph.row_ptr, "<u4")
        write(graph.neighbors, "<u4")
        write(pins, "<u4")
        xyz = torch.arange(count * 3).reshape(1, count, 3).float()
        history = model.initial_history(xyz)
        for i in range(4):
            gradient = torch.sin(0.23 * xyz + i) * (0.1 + (xyz % 7) / 3)
            if i == 3:
                gradient.zero_()
            update, history = model(
                gradient=gradient, history=history, pinned=pins, graph=graph
            )
            fraction = torch.where(
                pins, 0.0, torch.where(torch.arange(count) % 3 == 0, 0.37, 1.0)
            )
            history = nn.History(
                history.last_gradient,
                update * fraction[None, :, None],
                history.log_scale,
            )
            write(gradient, "<f4")
            write(update, "<f4")
            write(history.log_scale, "<f4")
            write(fraction, "<f4")
    print(
        "Exported",
        sum(t.numel() for t in model.parameters()),
        "parameters and four reference iterations",
    )


if __name__ == "__main__":
    main()

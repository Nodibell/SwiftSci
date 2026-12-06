#!/usr/bin/env python3
"""Generate YOLOX parity fixtures for SwiftDetectionTests.

Runs Megvii's own YOLOX code (Apache-2.0) in PyTorch and records inputs, the
intermediate feature maps and the outputs, so the Swift port can be compared
with the original layer by layer.

Two kinds of fixture:

  tiny-random  Small YOLOX models (width 0.0625, 3 classes; one standard, one
               depthwise) with random weights and random BatchNorm statistics,
               rounded to float16 and stored as F16 to keep the files small
               (the outputs are computed from the rounded values).
               Weights, input and outputs are committed to the repository,
               so the architecture is tested without downloading anything.

  pretrained   The official checkpoints converted by convert_yolox_weights.py.
               Only the input and outputs are written; the tests load the
               weights from SWIFTSCI_YOLOX_WEIGHTS.

Usage:
  python3 make_parity_fixtures.py --yolox-src YOLOX --out Fixtures [--pretrained-dir converted]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SIZES = {  # name: (depth, width, depthwise), from exps/default/yolox_*.py
    "nano": (0.33, 0.25, True),
    "tiny": (0.33, 0.375, False),
    "s": (0.33, 0.50, False),
    "m": (0.67, 0.75, False),
    "l": (1.0, 1.0, False),
    "x": (1.33, 1.25, False),
}


def build(depth: float, width: float, depthwise: bool, num_classes: int):
    from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead

    in_channels = [256, 512, 1024]
    backbone = YOLOPAFPN(depth, width, in_channels=in_channels, depthwise=depthwise)
    head = YOLOXHead(num_classes, width, in_channels=in_channels, depthwise=depthwise)
    model = YOLOX(backbone, head)
    for module in model.modules():  # as yolox_base.Exp.get_model
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eps = 1e-3
            module.momentum = 0.03
    return model


def randomize(model: torch.nn.Module, generator: torch.Generator) -> None:
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name.endswith("num_batches_tracked"):
                continue
            if name.endswith("running_var"):
                tensor.copy_(torch.rand(tensor.shape, generator=generator) * 1.5 + 0.25)
            elif name.endswith("running_mean"):
                tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.1)
            elif name.endswith("bn.weight"):
                tensor.copy_(torch.rand(tensor.shape, generator=generator) * 0.5 + 0.75)
            else:
                tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.1)


def record(model: torch.nn.Module, image: torch.Tensor) -> dict[str, torch.Tensor]:
    """Feature maps (NHWC, as MLX uses) and outputs for an NCHW BGR 0-255 input."""
    model.eval()
    nhwc = lambda t: t.permute(0, 2, 3, 1).contiguous()
    with torch.no_grad():
        dark = model.backbone.backbone(image)
        pan = model.backbone(image)
        model.head.decode_in_inference = False
        raw = model(image)
        model.head.decode_in_inference = True
        decoded = model(image)
    out = {"input": nhwc(image), "raw": raw.contiguous(), "decoded": decoded.contiguous()}
    for key in ("dark3", "dark4", "dark5"):
        out[key] = nhwc(dark[key])
    for index, tensor in enumerate(pan):
        out[f"pan{index}"] = nhwc(tensor)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yolox-src", type=Path, required=True, help="checkout of Megvii-BaseDetection/YOLOX")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pretrained-dir", type=Path, help="output of convert_yolox_weights.py")
    args = parser.parse_args()
    sys.path.insert(0, str(args.yolox_src))
    args.out.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator().manual_seed(20261205)
    for name, depthwise in (("tiny-random", False), ("tiny-random-dw", True)):
        model = build(0.33, 0.0625, depthwise, num_classes=3)
        randomize(model, generator)
        with torch.no_grad():
            for tensor in model.state_dict().values():
                if tensor.is_floating_point():
                    tensor.copy_(tensor.half().float())
        image = torch.randint(0, 256, (1, 3, 64, 96), generator=generator).float()
        weights = {k: (v.half() if v.is_floating_point() else v).contiguous()
                   for k, v in model.state_dict().items()}
        meta = {"depth": "0.33", "width": "0.0625", "depthwise": str(depthwise).lower(), "num_classes": "3"}
        save_file(weights, str(args.out / f"yolox-{name}.weights.safetensors"), metadata=meta)
        save_file(record(model, image), str(args.out / f"yolox-{name}.outputs.safetensors"), metadata=meta)
        print(f"{name}: {sum(t.numel() for t in weights.values())} weight values")

    if args.pretrained_dir:
        for size, (depth, width, depthwise) in SIZES.items():
            path = args.pretrained_dir / f"yolox_{size}.safetensors"
            if not path.exists():
                continue
            model = build(depth, width, depthwise, num_classes=80)
            model.load_state_dict(load_file(str(path)))
            image = torch.randint(0, 256, (1, 3, 128, 160), generator=generator).float()
            save_file(record(model, image), str(args.pretrained_dir / f"yolox_{size}.parity.safetensors"),
                      metadata={"size": size})
            print(f"{size}: parity outputs written")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generate YOLOX optimization fixtures for SwiftDetectionTests (YOLOX plan, X7).

Uses Megvii's own YOLOX code (Apache-2.0):

  schedule      yolox_warm_cos_lr for every iteration of a short run.
  resize        F.interpolate(bilinear, align_corners=False) of a batch, as multiscale
                training resizes it.
  steps         Two training iterations of the committed random-weight model on the X6
                batch: the loss in training mode, SGD from Exp.get_optimizer (Nesterov,
                three parameter groups) with fixed learning rates, and ModelEMA(0.9998)
                resumed at 3000 updates. Records the state dict of the model (weights and
                BatchNorm statistics) and of the average after the last step, for a subset of layers.

Usage:
  python3 make_optimization_fixtures.py --yolox-src YOLOX --fixtures Tests/SwiftDetectionTests/Fixtures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SCHEDULE = dict(lr=0.01 * 12 / 64, iters_per_epoch=7, epochs=20, warmup_epochs=5,
                warmup_lr_start=0.0, no_aug_epochs=3, min_lr_ratio=0.05)
# Two steps: from the third on, this tiny model (BatchNorm over 2x3 maps, batch 3) is so
# sensitive that PyTorch's own float32 and float64 runs differ by 0.3% in the stem weights.
STEP_RATES = [0.002, 0.001]
# Recorded tensors: decayed conv weights, BatchNorm weights, biases and running statistics
# from the first layer, the deepest backbone stage, the neck and every head branch.
RECORDED = ("backbone.backbone.stem.", "backbone.backbone.dark5.1.conv2.", "backbone.C3_n4.conv3.",
            "head.stems.0.", "head.cls_convs.1.0.", "head.cls_preds.", "head.reg_preds.", "head.obj_preds.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yolox-src", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.yolox_src))
    from yolox.exp import Exp
    from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
    from yolox.utils import ModelEMA
    from yolox.utils.lr_scheduler import yolox_warm_cos_lr

    out = {}
    s = SCHEDULE
    total = s["iters_per_epoch"] * s["epochs"]
    out["schedule"] = torch.tensor([
        yolox_warm_cos_lr(s["lr"], s["min_lr_ratio"], total, s["iters_per_epoch"] * s["warmup_epochs"],
                          s["warmup_lr_start"], s["iters_per_epoch"] * s["no_aug_epochs"], i)
        for i in range(total + 1)], dtype=torch.float64)

    training = load_file(str(args.fixtures / "yolox-training.safetensors"))
    images = training["input"].permute(0, 3, 1, 2).contiguous()
    labels = training["labels"]
    weights = {k: v.float() if v.is_floating_point() else v
               for k, v in load_file(str(args.fixtures / "yolox-tiny-random.weights.safetensors")).items()}
    model = YOLOX(YOLOPAFPN(0.33, 0.0625), YOLOXHead(3, 0.0625))
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eps = 1e-3
            module.momentum = 0.03
    model.load_state_dict(weights)
    model.train()

    exp = Exp()
    exp.model = model
    exp.warmup_epochs = 0
    optimizer = exp.get_optimizer(batch_size=12)
    ema = ModelEMA(model, 0.9998)
    ema.updates = 3000
    losses = []
    for rate in STEP_RATES:
        for group in optimizer.param_groups:
            group["lr"] = rate
        loss = model(images, labels)["total_loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema.update(model)
        losses.append(float(loss))
    out["steps.losses"] = torch.tensor(losses)
    for key, value in model.state_dict().items():
        if value.dtype.is_floating_point and key.startswith(RECORDED):
            out[f"steps.model.{key}"] = value.detach().contiguous()
    for key, value in ema.ema.state_dict().items():
        if value.dtype.is_floating_point and key.startswith(RECORDED):
            out[f"steps.ema.{key}"] = value.detach().contiguous()
    print(f"steps: losses {losses}, groups {[len(g['params']) for g in optimizer.param_groups]}")

    # Multiscale resizing (yolox_base.Exp.preprocess): bilinear, align_corners=False.
    generator = torch.Generator().manual_seed(11)
    batch = torch.rand((2, 3, 64, 96), generator=generator) * 255
    out["resize.input"] = batch.permute(0, 2, 3, 1).contiguous()
    for h, w in ((48, 64), (96, 128), (32, 160)):
        resized = torch.nn.functional.interpolate(batch, size=(h, w), mode="bilinear", align_corners=False)
        out[f"resize.{h}x{w}"] = resized.permute(0, 2, 3, 1).contiguous()

    save_file(out, str(args.fixtures / "yolox-optimization.safetensors"),
              metadata={"schedule": repr(SCHEDULE), "rates": repr(STEP_RATES)})
    return 0


if __name__ == "__main__":
    sys.exit(main())

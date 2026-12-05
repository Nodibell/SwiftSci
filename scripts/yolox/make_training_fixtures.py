#!/usr/bin/env python3
"""Generate YOLOX training fixtures (SimOTA and losses) for SwiftDetectionTests (YOLOX plan, X6).

Runs Megvii's own YOLOX training head (Apache-2.0) on a fixed batch with the committed
random-weight model (yolox-tiny-random.weights.safetensors, width 0.0625, 3 classes),
in training mode (BatchNorm uses batch statistics), with and without the L1 loss.

Records:
  input, labels           the batch (NHWC images; labels [batch, max, 5] = class, cx, cy, w, h)
  <mode>.losses            total, 5*iou, obj, cls, l1, num_fg / num_gt
  <mode>.fg<i>, .gt<i>, .iou<i>  SimOTA result per image: foreground mask over all anchors,
                           matched ground truth per foreground anchor, and its IoU
  <mode>.grad.<param>      gradients of the total loss for a few parameters (PyTorch layout)

Usage:
  python3 make_training_fixtures.py --yolox-src YOLOX --fixtures Tests/SwiftDetectionTests/Fixtures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

GRAD_PARAMS = [
    "backbone.backbone.stem.conv.conv.weight",
    "backbone.C3_n4.conv3.bn.weight",
    "head.cls_preds.1.weight",
    "head.cls_preds.2.weight",
    "head.reg_preds.1.bias",
    "head.obj_preds.2.weight",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yolox-src", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.yolox_src))
    from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead

    weights = {k: v.float() if v.is_floating_point() else v
               for k, v in load_file(str(args.fixtures / "yolox-tiny-random.weights.safetensors")).items()}
    generator = torch.Generator().manual_seed(6)
    images = torch.randint(0, 256, (3, 3, 64, 96), generator=generator).float()
    labels = torch.zeros((3, 4, 5))
    labels[0, 0] = torch.tensor([1, 30.0, 20.0, 24.0, 18.0])
    labels[0, 1] = torch.tensor([2, 70.0, 40.0, 40.0, 30.0])
    labels[0, 2] = torch.tensor([0, 50.0, 30.0, 90.0, 60.0])
    labels[1, 0] = torch.tensor([2, 12.0, 50.0, 10.0, 12.0])
    # image 2 has no objects

    out = {"input": images.permute(0, 2, 3, 1).contiguous(), "labels": labels}
    for mode, use_l1 in (("base", False), ("l1", True)):
        model = YOLOX(YOLOPAFPN(0.33, 0.0625), YOLOXHead(3, 0.0625))
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eps = 1e-3
                module.momentum = 0.03
        model.load_state_dict(weights)
        model.train()
        model.head.use_l1 = use_l1

        records = []
        original = model.head.get_assignments

        def recording(batch_idx, *rest, **kw):
            result = original(batch_idx, *rest, **kw)
            records.append((batch_idx, result))
            return result

        model.head.get_assignments = recording
        result = model(images, labels)
        total = result["total_loss"]
        total.backward()

        out[f"{mode}.losses"] = torch.tensor([
            float(total), float(result["iou_loss"]), float(result["conf_loss"]), float(result["cls_loss"]),
            float(result["l1_loss"]), float(result["num_fg"])])
        for batch_idx, (classes, fg_mask, ious, gt_inds, num_fg) in records:
            out[f"{mode}.fg{batch_idx}"] = fg_mask.to(torch.uint8).contiguous()
            out[f"{mode}.gt{batch_idx}"] = gt_inds.to(torch.int64).contiguous()
            out[f"{mode}.iou{batch_idx}"] = ious.float().contiguous()
        params = dict(model.named_parameters())
        for name in GRAD_PARAMS:
            out[f"{mode}.grad.{name}"] = params[name].grad.detach().contiguous()
        print(f"{mode}: total {float(total):.6f}, fg per image "
              f"{[int(r[1][4]) for r in records]}")

    # Synthetic predictions close to overlapping objects, fed straight to get_losses, so
    # dynamic k > 1 and anchors claimed by several objects are exercised. Gradients are
    # taken with respect to the head outputs.
    head = YOLOXHead(3, 0.0625)
    head.use_l1 = True
    sizes, strides = [(8, 12), (4, 6), (2, 3)], [8, 16, 32]
    xs, ys, ss = [], [], []
    for (h, w), stride in zip(sizes, strides):
        yv, xv = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        xs.append(xv.reshape(1, -1).float())
        ys.append(yv.reshape(1, -1).float())
        ss.append(torch.full((1, h * w), float(stride)))
    anchors = sum(h * w for h, w in sizes)
    syn_labels = torch.zeros((2, 3, 5))
    syn_labels[0, 0] = torch.tensor([0, 40.0, 30.0, 40.0, 36.0])
    syn_labels[0, 1] = torch.tensor([1, 48.0, 34.0, 44.0, 30.0])   # overlaps object 0
    syn_labels[0, 2] = torch.tensor([2, 80.0, 16.0, 20.0, 20.0])
    syn_labels[1, 0] = torch.tensor([1, 30.0, 40.0, 50.0, 40.0])
    centers_x = torch.cat([(x + 0.5) * s for x, s in zip(xs, ss)], 1)[0]
    centers_y = torch.cat([(y + 0.5) * s for y, s in zip(ys, ss)], 1)[0]
    boxes = torch.stack([
        centers_x + torch.randn(anchors, generator=generator) * 2,
        centers_y + torch.randn(anchors, generator=generator) * 2,
        30 + torch.rand(anchors, generator=generator) * 20,
        24 + torch.rand(anchors, generator=generator) * 20,
    ], 1)
    syn_outputs = torch.cat([
        boxes.unsqueeze(0).repeat(2, 1, 1),
        torch.randn((2, anchors, 4), generator=generator),
    ], 2).requires_grad_(True)
    syn_origin = torch.randn((2, anchors, 4), generator=generator).requires_grad_(True)
    records = []
    original = head.get_assignments

    def recording(batch_idx, *rest, **kw):
        result = original(batch_idx, *rest, **kw)
        records.append((batch_idx, result))
        return result

    head.get_assignments = recording
    loss, iou_loss, obj_loss, cls_loss, l1_loss, ratio = head.get_losses(
        None, xs, ys, ss, syn_labels, syn_outputs, [syn_origin.view(2, -1, 4)], torch.float32)
    loss.backward()
    out["synthetic.outputs"] = syn_outputs.detach().contiguous()
    out["synthetic.origin"] = syn_origin.detach().contiguous()
    out["synthetic.labels"] = syn_labels
    out["synthetic.losses"] = torch.tensor([float(loss), float(iou_loss), float(obj_loss), float(cls_loss),
                                            float(l1_loss), float(ratio)])
    out["synthetic.grad.outputs"] = syn_outputs.grad.contiguous()
    out["synthetic.grad.origin"] = syn_origin.grad.contiguous()
    for batch_idx, (classes, fg_mask, ious, gt_inds, num_fg) in records:
        out[f"synthetic.fg{batch_idx}"] = fg_mask.to(torch.uint8).contiguous()
        out[f"synthetic.gt{batch_idx}"] = gt_inds.to(torch.int64).contiguous()
        out[f"synthetic.iou{batch_idx}"] = ious.float().contiguous()
    print(f"synthetic: total {float(loss):.6f}, fg per image {[int(r[1][4]) for r in records]}")

    save_file(out, str(args.fixtures / "yolox-training.safetensors"),
              metadata={"model": "yolox-tiny-random.weights.safetensors"})
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generate YOLOX detector fixtures for SwiftDetectionTests (YOLOX plan, X5).

Uses Megvii's own YOLOX code (Apache-2.0): `preproc`, `postprocess` and the model.

  letterbox     Random 8-bit images and their `preproc` output (OpenCV INTER_LINEAR,
                grey 114, top-left). Committed.
  postprocess   Candidate rows from YOLOX-Nano on assets/dog.jpg and the detections
                `postprocess` keeps, for YOLOX's evaluation settings (0.01, 0.65,
                per class) and its demo settings (0.3, 0.3, class-agnostic). Committed.
  end-to-end    With --dataset: PyTorch YOLOX detections on a YOLO-format dataset
                (OpenCV decoding, conf 0.01, NMS 0.65 per class), normalized and
                clipped, as JSON next to the converted weights. Not committed.

Usage:
  python3 make_detector_fixtures.py --yolox-src YOLOX --weights-dir converted \\
      --out Fixtures [--dataset coco_car/images/val --sizes nano s]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file, save_file

SIZES = {"nano": (0.33, 0.25, True, 416), "tiny": (0.33, 0.375, False, 416), "s": (0.33, 0.50, False, 640),
         "m": (0.67, 0.75, False, 640), "l": (1.0, 1.0, False, 640), "x": (1.33, 1.25, False, 640)}


def build(size: str, weights_dir: Path):
    from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead

    depth, width, depthwise, _ = SIZES[size]
    model = YOLOX(YOLOPAFPN(depth, width, depthwise=depthwise), YOLOXHead(80, width, depthwise=depthwise))
    for module in model.modules():  # as yolox_base.Exp.get_model
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eps = 1e-3
            module.momentum = 0.03
    model.load_state_dict(load_file(str(weights_dir / f"yolox_{size}.safetensors")))
    return model.eval()


def letterbox_fixtures(out: Path) -> None:
    from yolox.data.data_augment import preproc

    rng = np.random.default_rng(20261205)
    tensors, meta = {}, {}
    cases = [((61, 97), (64, 96)), ((200, 300), (96, 128)), ((30, 20), (64, 64)), ((128, 128), (64, 64))]
    for index, ((h, w), (th, tw)) in enumerate(cases):
        # Smooth gradients plus noise, so interpolation errors are visible.
        yy, xx = np.mgrid[0:h, 0:w]
        base = np.stack([xx * 255 / max(w - 1, 1), yy * 255 / max(h - 1, 1), (xx + yy) * 127 / max(h + w - 2, 1)], -1)
        image = np.clip(base + rng.integers(-20, 21, size=(h, w, 3)), 0, 255).astype(np.uint8)
        boxed, ratio = preproc(image, (th, tw))  # CHW float32, BGR order kept
        tensors[f"image{index}"] = torch.from_numpy(image)
        tensors[f"letterboxed{index}"] = torch.from_numpy(boxed.transpose(1, 2, 0).astype(np.uint8).copy())
        meta[f"target{index}"] = f"{th}x{tw}"
        meta[f"ratio{index}"] = repr(float(ratio))
    save_file(tensors, str(out / "yolox-letterbox.safetensors"), metadata=meta)


def postprocess_fixtures(out: Path, yolox_src: Path, weights_dir: Path) -> None:
    from yolox.data.data_augment import preproc
    from yolox.utils import postprocess

    model = build("nano", weights_dir)
    image = cv2.imread(str(yolox_src / "assets" / "dog.jpg"))
    boxed, _ = preproc(image, (416, 416))
    with torch.no_grad():
        predictions = model(torch.from_numpy(boxed).unsqueeze(0))
    scores = predictions[0, :, 4] * predictions[0, :, 5:].max(1).values
    candidates = predictions[0, scores >= 0.001].contiguous()
    tensors = {"candidates": candidates}
    for name, (conf, nms, agnostic) in {"eval": (0.01, 0.65, False), "demo": (0.3, 0.3, True)}.items():
        result = postprocess(candidates.unsqueeze(0).clone(), 80, conf, nms, class_agnostic=agnostic)[0]
        tensors[name] = result.contiguous() if result is not None else torch.zeros((0, 7))
    save_file(tensors, str(out / "yolox-postprocess.safetensors"),
              metadata={"source": "YOLOX-Nano on YOLOX assets/dog.jpg, 416x416"})
    print(f"postprocess: {candidates.shape[0]} candidates, {tensors['eval'].shape[0]} eval / "
          f"{tensors['demo'].shape[0]} demo detections")


def end_to_end(dataset: Path, sizes: list[str], weights_dir: Path) -> None:
    from yolox.data.data_augment import preproc
    from yolox.utils import postprocess

    images = sorted(p for p in dataset.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for size in sizes:
        model = build(size, weights_dir)
        side = SIZES[size][3]
        result = {}
        for path in images:
            image = cv2.imread(str(path))
            h, w = image.shape[:2]
            boxed, ratio = preproc(image, (side, side))
            with torch.no_grad():
                output = postprocess(model(torch.from_numpy(boxed).unsqueeze(0)), 80, 0.01, 0.65)[0]
            rows = []
            if output is not None:
                for x1, y1, x2, y2, obj, cls_conf, cls in output.tolist():
                    x1, x2 = (min(max(v / ratio, 0), w) / w for v in (x1, x2))
                    y1, y2 = (min(max(v / ratio, 0), h) / h for v in (y1, y2))
                    rows.append([x1, y1, x2, y2, obj * cls_conf, int(cls)])
            result[path.name] = rows
        target = weights_dir / f"yolox_{size}.e2e-{dataset.parent.parent.name}.json"
        target.write_text(json.dumps(result))
        print(f"{size}: {len(images)} images -> {target.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yolox-src", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="images directory of a YOLO-format dataset")
    parser.add_argument("--sizes", nargs="+", default=["nano", "s"])
    args = parser.parse_args()
    sys.path.insert(0, str(args.yolox_src))
    args.out.mkdir(parents=True, exist_ok=True)
    letterbox_fixtures(args.out)
    postprocess_fixtures(args.out, args.yolox_src, args.weights_dir)
    if args.dataset:
        end_to_end(args.dataset, args.sizes, args.weights_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

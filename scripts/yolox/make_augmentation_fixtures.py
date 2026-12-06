#!/usr/bin/env python3
"""Generate YOLOX augmentation fixtures for SwiftDetectionTests (YOLOX plan, X7).

Uses Megvii's own YOLOX code (Apache-2.0) and OpenCV:

  hsv           cv2 BGR->HSV of every 8-bit colour cube corner and random pixels, and
                augment_hsv's arithmetic for fixed gains.
  warp          cv2.warpAffine of a test image with a fixed matrix (border 114).
  mosaic.<i>    MosaicDetection(TrainTransform(max_labels=120)) samples with yolox_base.Exp's
                settings (Mosaic, random affine, MixUp, HSV, flip) on a small synthetic
                dataset. Every random draw is recorded (kind, low, high, value), so the Swift
                port can replay it.
  plain.<i>     The same dataset with Mosaic closed (the last epochs): TrainTransform only.

Usage:
  python3 make_augmentation_fixtures.py --yolox-src YOLOX --fixtures Tests/SwiftDetectionTests/Fixtures
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

INPUT = (64, 96)  # (height, width)
SOURCES = [  # (height, width, labels as x1, y1, x2, y2, class)
    (50, 70, [[5, 6, 30, 40, 1], [40, 10, 66, 45, 0]]),
    (64, 96, [[10, 12, 50, 60, 2]]),
    (40, 40, []),
    (80, 60, [[2, 3, 20, 25, 0], [25, 30, 58, 78, 1], [30, 5, 45, 18, 2]]),
    (30, 90, [[60, 10, 61.5, 12, 1], [5, 2, 40, 28, 0]]),
]


def image(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([xx * 255 / max(w - 1, 1), yy * 255 / max(h - 1, 1),
                     (xx + yy) * 127 / max(h + w - 2, 1)], -1)
    return np.clip(base + rng.integers(-25, 26, size=(h, w, 3)), 0, 255).astype(np.uint8)


class Recorder:
    """Wraps Python's and NumPy's random draws and logs each scalar result."""

    def __init__(self):
        self.log = []
        self.random, self.uniform, self.randint = random.random, random.uniform, random.randint
        self.np_uniform, self.np_randint = np.random.uniform, np.random.randint

    def install(self):
        def rec_random():
            v = self.random()
            self.log.append((0, 0, 0, v))
            return v

        def rec_uniform(a, b):
            v = self.uniform(a, b)
            self.log.append((1, a, b, v))
            return v

        def rec_randint(a, b):
            v = self.randint(a, b)
            self.log.append((2, a, b, v))
            return v

        def rec_np_uniform(low, high, size):
            v = self.np_uniform(low, high, size)
            self.log.extend((1, low, high, x) for x in v)
            return v

        def rec_np_randint(low, high, size):
            v = self.np_randint(low, high, size)
            self.log.extend((2, low, high - 1, x) for x in v)
            return v

        random.random, random.uniform, random.randint = rec_random, rec_uniform, rec_randint
        np.random.uniform, np.random.randint = rec_np_uniform, rec_np_randint

    def take(self) -> torch.Tensor:
        out = torch.tensor(self.log, dtype=torch.float64).reshape(-1, 4)
        self.log = []
        return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yolox-src", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.yolox_src))
    from yolox.data.data_augment import TrainTransform
    from yolox.data.datasets.mosaicdetection import MosaicDetection

    rng = np.random.default_rng(20261205)
    out = {}

    # hsv: conversion of the colour-cube corners and random pixels, then fixed gains.
    corners = np.array([[b, g, r] for b in (0, 1, 127, 128, 254, 255) for g in (0, 1, 127, 128, 254, 255)
                        for r in (0, 1, 127, 128, 254, 255)], dtype=np.uint8)
    pixels = np.concatenate([corners, rng.integers(0, 256, size=(4000, 3)).astype(np.uint8)])[None]
    out["hsv.bgr"] = torch.from_numpy(pixels[0].copy())
    out["hsv.hsv"] = torch.from_numpy(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)[0].copy())
    gains = [(0, 0, 0), (3, -20, 15), (-5, 30, -30), (4, 0, 25), (-1, -30, 0)]
    out["hsv.gains"] = torch.tensor(gains, dtype=torch.int64)
    for i, (dh, ds, dv) in enumerate(gains):  # augment_hsv with these gains
        hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + dh) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] + ds, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] + dv, 0, 255)
        out[f"hsv.out{i}"] = torch.from_numpy(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[0].copy())

    # warp
    warp_src = image(rng, 120, 160)
    matrix = np.array([[0.62, 0.11, -14.3], [-0.09, 0.71, 6.8]])
    out["warp.src"] = torch.from_numpy(warp_src)
    out["warp.matrix"] = torch.from_numpy(matrix)
    out["warp.out"] = torch.from_numpy(cv2.warpAffine(warp_src, matrix, dsize=(96, 64), borderValue=(114, 114, 114)))

    # dataset
    images = [image(rng, h, w) for h, w, _ in SOURCES]
    labels = [np.array(lab, dtype=np.float64).reshape(-1, 5) for _, _, lab in SOURCES]
    for i, (img, lab) in enumerate(zip(images, labels)):
        out[f"source{i}.image"] = torch.from_numpy(img)
        out[f"source{i}.labels"] = torch.from_numpy(lab.copy()).reshape(-1, 5)

    class Source:
        input_dim = INPUT

        def __len__(self):
            return len(images)

        def load_anno(self, index):
            return labels[index].copy()

        def pull_item(self, index):
            return images[index].copy(), labels[index].copy(), images[index].shape[:2], index

    random.seed(7)
    np.random.seed(7)
    recorder = Recorder()
    recorder.install()
    # As yolox_base.Exp.get_dataset / get_data_loader pass them.
    mosaic = MosaicDetection(Source(), INPUT, mosaic=True, preproc=TrainTransform(max_labels=120, flip_prob=0.5, hsv_prob=1.0),
                             degrees=10.0, translate=0.1, mosaic_scale=(0.1, 2), mixup_scale=(0.5, 1.5), shear=2.0,
                             enable_mixup=True, mosaic_prob=1.0, mixup_prob=1.0)
    for name, enabled, indices in (("mosaic", True, [0, 1, 2, 3, 4, 0, 3, 1]), ("plain", False, [0, 1, 2, 3, 4])):
        mosaic.enable_mosaic = enabled
        recorder.take()
        for k, index in enumerate(indices):
            img, padded, _, _ = mosaic[index]
            out[f"{name}{k}.index"] = torch.tensor([index], dtype=torch.int64)
            out[f"{name}{k}.draws"] = recorder.take()
            out[f"{name}{k}.image"] = torch.from_numpy(img.transpose(1, 2, 0).astype(np.uint8).copy())
            out[f"{name}{k}.labels"] = torch.from_numpy(padded[(padded != 0).any(1)].copy()).reshape(-1, 5)
        print(f"{name}: {len(indices)} samples, labels {[int(out[f'{name}{k}.labels'].shape[0]) for k in range(len(indices))]}")

    save_file(out, str(args.fixtures / "yolox-augmentation.safetensors"),
              metadata={"input": repr(INPUT), "opencv": cv2.__version__})
    return 0


if __name__ == "__main__":
    sys.exit(main())

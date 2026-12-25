#!/usr/bin/env python3
"""Fine-tune YOLOX in PyTorch with the recipe YOLOXTrainer ports (YOLOX plan, X7).

Reference runs for comparing SwiftSci's YOLOXTrainer with Megvii's YOLOX (Apache-2.0). It uses
YOLOX's own MosaicDetection, TrainTransform, YoloBatchSampler, InfiniteSampler, DataLoader,
Exp.get_optimizer, LRScheduler, ModelEMA, load_ckpt and the model with its loss; only the parts
of yolox/core/trainer.py that need CUDA or distributed training are rewritten (the same steps
on one device). Datasets are read in YOLO format, as COCODataset would serve them.

Reads the same JSON spec as Tests/SwiftVisionTests/YOLOX/YOLOXFineTuneTests.swift:

  python3 finetune_reference.py --yolox-src YOLOX --spec spec.json --make-list IMAGES --count 2000
      writes spec["trainList"]: a seeded sample of image paths (both sides train on it)
  python3 finetune_reference.py --yolox-src YOLOX --spec spec.json --output pytorch.safetensors
      trains and writes the EMA weights (official layout, float32)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

SIZES = {"nano": (0.33, 0.25, True), "tiny": (0.33, 0.375, False), "s": (0.33, 0.50, False),
         "m": (0.67, 0.75, False), "l": (1.0, 1.0, False), "x": (1.33, 1.25, False)}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def label_path(image: Path, labels_dir: Path | None) -> Path:
    if labels_dir is not None:
        return labels_dir / (image.stem + ".txt")
    parts = list(image.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


class YoloFormatDataset:
    """COCODataset's pull_item / load_anno for YOLO-format labels (what MosaicDetection uses)."""

    def __init__(self, paths, side, labels_dir):
        self.input_dim = (side, side)
        self.side = side
        self.paths = paths
        self.annotations = []
        for path in paths:
            w, h = Image.open(path).size
            rows = []
            lp = label_path(Path(path), labels_dir)
            if lp.exists():
                for line in lp.read_text().split("\n"):
                    if not line.strip():
                        continue
                    c, cx, cy, bw, bh = (float(v) for v in line.split()[:5])
                    x1, y1 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
                    x2, y2 = min(float(w), max(x1, (cx + bw / 2) * w)), min(float(h), max(y1, (cy + bh / 2) * h))
                    if x2 > x1 and y2 > y1:
                        rows.append([x1, y1, x2, y2, c])
            res = np.array(rows, dtype=np.float64).reshape(-1, 5)
            r = min(side / h, side / w)
            res[:, :4] *= r
            self.annotations.append((res, (h, w)))

    def __len__(self):
        return len(self.paths)

    def load_anno(self, index):
        return self.annotations[index][0]

    def pull_item(self, index):
        img = cv2.imread(self.paths[index])
        r = min(self.side / img.shape[0], self.side / img.shape[1])
        img = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)),
                         interpolation=cv2.INTER_LINEAR).astype(np.uint8)
        return img, self.annotations[index][0].copy(), self.annotations[index][1], np.array([index])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yolox-src", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--make-list", type=Path, help="images directory to sample the training list from")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())

    if args.make_list:
        images = sorted(str(p) for p in args.make_list.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        chosen = sorted(random.Random(spec.get("seed", 0)).sample(images, min(args.count, len(images))))
        Path(spec["trainList"]).write_text("\n".join(chosen))
        print(f"{len(chosen)} of {len(images)} images -> {spec['trainList']}")
        return 0

    sys.path.insert(0, str(args.yolox_src))
    from yolox.data import DataLoader, InfiniteSampler, MosaicDetection, TrainTransform, YoloBatchSampler
    from yolox.data.dataloading import worker_init_reset_seed
    from yolox.exp import Exp
    from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
    from yolox.utils import LRScheduler, ModelEMA
    from yolox.utils.checkpoint import load_ckpt

    side = spec.get("inputSize") or (416 if spec["size"] in ("nano", "tiny") else 640)
    multiscale = spec.get("multiscale", True)
    labels_dir = Path(spec["trainLabels"]) if spec.get("trainLabels") else None

    # Exp with YOLOX's settings for this size (exps/default/yolox_{nano,tiny}.py).
    exp = Exp()
    depth, width, depthwise = SIZES[spec["size"]]
    exp.depth, exp.width, exp.num_classes = depth, width, len(spec["classes"])
    exp.input_size = (side, side)
    if spec["size"] in ("nano", "tiny"):
        exp.random_size = (10, 20)
        exp.mosaic_scale = (0.5, 1.5)
        exp.enable_mixup = False
        if spec["size"] == "nano":
            exp.mosaic_prob = 0.5
    exp.max_epoch = spec["epochs"]
    exp.warmup_epochs = spec.get("warmupEpochs", 5)
    exp.no_aug_epochs = spec.get("noAugmentationEpochs", 15)
    batch = spec.get("batchSize", 16)
    seed = spec.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = YOLOX(YOLOPAFPN(depth, width, depthwise=depthwise),
                  YOLOXHead(exp.num_classes, width, depthwise=depthwise))
    exp.model = model
    for module in model.modules():  # Exp.get_model's init_yolo
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eps, module.momentum = 1e-3, 0.03
    model.head.initialize_biases(1e-2)
    load_ckpt(model, {k: v.float() for k, v in load_file(spec["weights"]).items()})
    device = torch.device(args.device)
    if device.type == "mps":
        # YOLOXHead casts its grid with tensor.type(input.type()), and PyTorch has no
        # 'torch.mps.FloatTensor' type string; map such strings to .to(device, dtype).
        tensor_type = torch.Tensor.type
        dtypes = {"FloatTensor": torch.float32, "HalfTensor": torch.float16, "DoubleTensor": torch.float64}

        def mps_type(self, dtype=None, non_blocking=False, **kwargs):
            if isinstance(dtype, str) and dtype.startswith("torch.mps."):
                return self.to(device=device, dtype=dtypes[dtype.rsplit(".", 1)[1]], non_blocking=non_blocking)
            return tensor_type(self, dtype, non_blocking, **kwargs) if dtype is not None else tensor_type(self)

        torch.Tensor.type = mps_type
    model.to(device).train()

    paths = Path(spec["trainList"]).read_text().split("\n")
    dataset = MosaicDetection(
        YoloFormatDataset(paths, side, labels_dir), (side, side), mosaic=True,
        preproc=TrainTransform(max_labels=120, flip_prob=exp.flip_prob, hsv_prob=exp.hsv_prob),
        degrees=exp.degrees, translate=exp.translate, mosaic_scale=exp.mosaic_scale, mixup_scale=exp.mixup_scale,
        shear=exp.shear, enable_mixup=exp.enable_mixup, mosaic_prob=exp.mosaic_prob, mixup_prob=exp.mixup_prob)
    sampler = InfiniteSampler(len(dataset), seed=seed)
    batch_sampler = YoloBatchSampler(sampler=sampler, batch_size=batch, drop_last=False, mosaic=True)
    loader = DataLoader(dataset, num_workers=args.workers, pin_memory=False, batch_sampler=batch_sampler,
                        worker_init_fn=worker_init_reset_seed, persistent_workers=False)
    iters_per_epoch = len(loader)

    optimizer = exp.get_optimizer(batch)
    scheduler = LRScheduler("yoloxwarmcos", exp.basic_lr_per_img * batch, iters_per_epoch, exp.max_epoch,
                            warmup_epochs=exp.warmup_epochs, warmup_lr_start=exp.warmup_lr,
                            no_aug_epochs=exp.no_aug_epochs, min_lr_ratio=exp.min_lr_ratio)
    ema = ModelEMA(model, 0.9998)
    input_size = (side, side)
    print(f"PyTorch YOLOX fine-tune on {device}: {len(paths)} images, {iters_per_epoch} iterations per epoch")
    start = time.time()
    iterator = iter(loader)
    for epoch in range(exp.max_epoch):
        if epoch + 1 == exp.max_epoch - exp.no_aug_epochs:  # Trainer.before_epoch
            loader.close_mosaic()
            model.head.use_l1 = True
            iterator = iter(loader)
        window = []
        for it in range(iters_per_epoch):
            t0 = time.time()
            inps, targets, _, _ = next(iterator)
            inps, targets = inps.to(device).float(), targets.to(device).float()
            targets.requires_grad = False
            if input_size != (side, side):  # Exp.preprocess
                inps = torch.nn.functional.interpolate(inps, size=input_size, mode="bilinear", align_corners=False)
                targets[..., 1::2] *= input_size[1] / side
                targets[..., 2::2] *= input_size[0] / side
            outputs = model(inps, targets)
            loss = outputs["total_loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ema.update(model)
            progress = epoch * iters_per_epoch + it
            lr = scheduler.update_lr(progress + 1)
            for group in optimizer.param_groups:
                group["lr"] = lr
            window.append(float(loss))
            if (it + 1) % 50 == 0 or it + 1 == iters_per_epoch:
                print(f"epoch {epoch + 1}/{exp.max_epoch} iter {it + 1}/{iters_per_epoch} lr {lr:.2e} "
                      f"size {input_size[0]} loss {sum(window) / len(window):.3f} "
                      f"(iou {float(outputs['iou_loss']):.3f} obj {float(outputs['conf_loss']):.3f} "
                      f"cls {float(outputs['cls_loss']):.3f} l1 {float(outputs['l1_loss']):.3f}) "
                      f"{time.time() - t0:.2f}s/it", flush=True)
                window = []
            if multiscale and (progress + 1) % 10 == 0:  # Trainer.after_iter -> Exp.random_resize
                size = random.randint(*exp.random_size) if hasattr(exp, "random_size") else random.randint(
                    side // 32 - exp.multiscale_range, side // 32 + exp.multiscale_range)
                input_size = (32 * size, 32 * size)
    print(f"PyTorch YOLOX fine-tune: {exp.max_epoch * iters_per_epoch} iterations in {int(time.time() - start)} s")
    state = {k: v.detach().float().cpu().contiguous() if v.is_floating_point() else v.cpu().contiguous()
             for k, v in ema.ema.state_dict().items()}
    save_file(state, str(args.output), metadata={"format": "pt", "producer": "finetune_reference.py"})
    return 0


if __name__ == "__main__":
    sys.exit(main())

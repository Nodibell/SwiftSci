"""Reference values for SwiftSci's YOLOv8 detection loss (`YOLODetectionLossParityTests`).

Feeds identical random predictions and ground truth to Ultralytics `v8DetectionLoss` and writes the inputs and the
box / cls / dfl losses (gains applied, before the batch-size factor) as JSON.

    pip install ultralytics
    python Benchmarks/Python/yolo_loss_reference.py --out yolo_loss_reference.json
    SWIFTSCI_YOLO_LOSS_REFERENCE_JSON=$PWD/yolo_loss_reference.json swift test --filter YOLODetectionLossParityTests
"""
import argparse
import json

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--imgsz", type=int, default=160)
    parser.add_argument("--classes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.loss import v8DetectionLoss

    torch.manual_seed(args.seed)
    model = DetectionModel("yolov8n.yaml", nc=args.classes, verbose=False)
    model.args = get_cfg()
    criterion = v8DetectionLoss(model)
    b, nc, reg = 2, args.classes, 16
    sizes = [args.imgsz // s for s in (8, 16, 32)]
    feats = [torch.zeros(b, 1, n, n) for n in sizes]
    anchors = sum(n * n for n in sizes)
    boxes = torch.randn(b, 4 * reg, anchors) * 2
    scores = torch.randn(b, nc, anchors) * 2 - 2
    # Ground truth: image index, class, normalized xywh; image 1 also gets a tiny box (minimum-side enlargement).
    gt = [(0, 0, 0.30, 0.40, 0.30, 0.50), (0, 2, 0.70, 0.60, 0.25, 0.20), (0, 1, 0.50, 0.50, 0.90, 0.80),
          (1, 1, 0.25, 0.25, 0.20, 0.20), (1, 0, 0.62, 0.71, 0.05, 0.04)]
    batch = {"batch_idx": torch.tensor([g[0] for g in gt], dtype=torch.float32),
             "cls": torch.tensor([g[1] for g in gt], dtype=torch.float32),
             "bboxes": torch.tensor([g[2:] for g in gt], dtype=torch.float32)}
    _, loss, _ = criterion.get_assigned_targets_and_loss({"boxes": boxes, "scores": scores, "feats": feats}, batch)
    out = {
        "imgsz": args.imgsz, "classes": nc, "regMax": reg,
        # [B, A, 4·reg] and [B, A, nc], anchors ordered P3, P4, P5 row-major
        "distributions": boxes.permute(0, 2, 1).reshape(-1).tolist(),
        "logits": scores.permute(0, 2, 1).reshape(-1).tolist(),
        "groundTruth": [list(g) for g in gt],
        "box": float(loss[0]), "cls": float(loss[1]), "dfl": float(loss[2]),
    }
    with open(args.out, "w") as f:
        json.dump(out, f)
    print({k: out[k] for k in ("box", "cls", "dfl")})


if __name__ == "__main__":
    main()

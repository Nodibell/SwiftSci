# YOLOX in SwiftSci: a permissively licensed detector

Status: approved 2026-12-05. Target: SwiftSci 4.0.0 (changed 2026-12-06: there is no 3.18 release).

## Why

SwiftSci's YOLOv8/YOLO11 code is a port of Ultralytics YOLO and is licensed under the AGPL-3.0 (see `NOTICE`, 3.17.1). An app that ships it must follow the AGPL, including publishing its source. SwiftSci needs a detector that anyone can use, closed-source and commercial apps included, without those obligations.

YOLOX ([Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)) is licensed under Apache-2.0 (Copyright Megvii Inc.). Its README states no separate license or restriction for the pretrained weights. Its last dated update is February 2023: stable, no longer actively developed, which is fine for a port.

| Model | Input | COCO val mAP 50:95 | Params |
| --- | --- | --- | --- |
| YOLOX-Nano | 416 | 25.8 | 0.91 M |
| YOLOX-Tiny | 416 | 32.8 | 5.06 M |
| YOLOX-S | 640 | 40.5 | 9.0 M |
| YOLOX-M | 640 | 46.9 | 25.3 M |
| YOLOX-L | 640 | 49.7 | 54.2 M |
| YOLOX-X | 640 | 51.1 | 99.1 M |

YOLOv8/YOLO11 stay in SwiftSci, labelled AGPL-3.0.

## Decisions

| # | Question | Decision |
| --- | --- | --- |
| Y1 | Where it ships | 4.0.0. X1–X7 were merged into `main` and synced into `release/4.0.0`; no 3.x release carries them. |
| Y2 | Weights | Converted `.safetensors` files published as GitHub release assets (Apache-2.0 allows redistribution with attribution), plus the conversion script so anyone can reproduce them from the official `.pth` files. |
| Y3 | Reference runs | YOLOX and PyTorch installed locally in an isolated environment to generate parity fixtures. Fixtures are committed; the environment is not. |

## A clean boundary

Until 4.0, an app that imports `SwiftVision` links the AGPL YOLO code. In 4.0 that code leaves:

- **YOLOv8/11** move into the separate AGPL-3.0 module `SwiftYOLO`, and `SwiftVision` becomes MIT throughout (YOLOX-derived files carry Apache-2.0 attribution).
- **YOLOX** lives in `SwiftVision` (`Sources/SwiftVision/YOLOX/`), next to SwiftSci's own MIT detection code: `BoundingBox`, `YOLOAnnotationParser` and dataset sampling.
- **Written from scratch for YOLOX:** NMS, letterboxing and the Core ML / ONNX writers. Every file in `Sources/SwiftVision/YOLO/` is marked AGPL, small utilities included, so nothing is copied from there.

Rules for the port:

- Each Swift file is ported from named YOLOX source files. Its header gives the source path and commit: `Ported from YOLOX (Megvii), Apache-2.0`.
- Ultralytics code is not consulted, and nothing is written from recollection of it.
- `NOTICE` gains a YOLOX section, and `LICENSE-APACHE-2.0` is added.

## Pull requests

| # | PR | Verification |
| --- | --- | --- |
| X1 | This plan | — |
| X2 | Detection groundwork: `BoundingBox`, `YOLOAnnotationParser` and dataset sampling separated from the AGPL YOLO files; new NMS and letterbox | Behaviour unchanged; existing tests pass |
| X3 | Weights: shared SafeTensors reader (moved from `SwiftLLM`, MIT), `.pth` → `.safetensors` conversion script, weights as release assets | Round trip of every tensor |
| X4 | Architecture: CSPDarknet (Focus, CSP, SPP; depthwise for Nano), PAFPN, decoupled head | Outputs match PyTorch YOLOX within `1e-3` on fixtures |
| X5 | `YOLOXDetector`: decoding, `detect`, a `.yolox` engine in `NeuralObjectDetector`, mAP evaluation | COCO mAP close to the table above |
| X6 | Training: SimOTA assignment; IoU, objectness BCE, class BCE and late-epoch L1 losses | Assignment and losses match YOLOX within `1e-4` on a fixed batch |
| X7 | Augmentation and schedule: Mosaic, MixUp, random affine, HSV, flip, no strong augmentation in the last 15 epochs; SGD, warmup, cosine, EMA | Fine-tuning on a car and a facial-expression dataset compared with the same runs in PyTorch YOLOX |
| X8 | Core ML and ONNX export, written fresh | Exported models match `YOLOXDetector`: Core ML within `1e-4` on the official Nano and S weights; ONNX within `1e-6` in onnxruntime |
| X9 | DocC, Cookbook recipes, a `YOLODetector` → `YOLOXDetector` migration guide; part of 4.0.0 | Docs gate |

## Afterwards

- **Saura** switches to YOLOX for anything it distributes.
- **4.0:** YOLOv8/11 move into their own AGPL product. The YOLO items of Phase 4 build on YOLOX:
  - `CVPixelBuffer` input;
  - resumable training;
  - training throughput: BF16, compiled step, `asyncEval`, `vImage` augmentation.
- **Classification:** YOLOX only detects. For classification without the AGPL, use `TrainedVisionClassifier`, which uses Apple Vision features; `YOLOClassifier` stays AGPL.

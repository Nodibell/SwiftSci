"""Reference outputs for SwiftSci's YOLOv8 and YOLO11 parity tests (`YOLOReferenceParityTests`).

Runs Ultralytics' own pipeline on an ONNX export and writes the detections that the env-gated Swift test compares
against `YOLOv8Detector.loadWeights(contentsOf:)` + `detect(imageURL:)`.

    pip install ultralytics onnxruntime
    yolo export model=yolov8n.pt format=onnx imgsz=640 opset=12
    python Benchmarks/Python/yolo_reference.py --onnx yolov8n.onnx --size n --images bus.jpg zidane.jpg --out yolo_reference.json
    SWIFTSCI_YOLO_REFERENCE_JSON=$PWD/yolo_reference.json swift test --filter YOLOReferenceParityTests

Classification (`yolov8n-cls.pt`, `imgsz=224`): pass `--task classify`; the output feeds
`SWIFTSCI_YOLO_CLS_REFERENCE_JSON`. YOLO11 exports (`yolo11n.pt`, `yolo11n-cls.pt`): add `--architecture yolo11`.

Ultralytics YOLOv8 and YOLO11 weights are AGPL-3.0. They are used here only as an external test fixture and are never bundled
with SwiftSci.
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", required=True, help="Ultralytics YOLOv8 ONNX export (640x640, 80 COCO classes)")
    parser.add_argument("--images", nargs="+", required=True, help="Images to run")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--task", default="detect", choices=["detect", "classify"])
    parser.add_argument("--size", default="n", choices=["n", "s", "m", "l", "x"], help="Model size of --onnx")
    parser.add_argument("--architecture", default="yolov8", choices=["yolov8", "yolo11"],
                        help="Architecture family of --onnx")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from ultralytics import YOLO  # imported lazily so --help works without the dependency

    if args.task == "classify":
        model = YOLO(args.onnx, task="classify")
        images = []
        for image_path in args.images:
            probs = model.predict(image_path, imgsz=224, verbose=False)[0].probs
            top5 = [int(i) for i in probs.top5]
            images.append({"path": str(Path(image_path).resolve()),
                           "top5": [{"label": model.names[i], "probability": float(probs.data[i])} for i in top5]})
        payload = {"onnx": str(Path(args.onnx).resolve()), "size": args.size, "architecture": args.architecture,
                   "images": images}
        Path(args.out).write_text(json.dumps(payload, indent=2))
        print(f"Wrote {args.out}: {len(images)} image(s)")
        return

    model = YOLO(args.onnx, task="detect")
    images = []
    for image_path in args.images:
        result = model.predict(image_path, imgsz=640, conf=args.conf, iou=args.iou, verbose=False)[0]
        height, width = result.orig_shape
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            detections.append({
                "label": result.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                # Normalized to [0, 1] in the original image, matching SwiftSci's `BoundingBox` convention.
                "box": [x1 / width, y1 / height, x2 / width, y2 / height],
            })
        images.append({"path": str(Path(image_path).resolve()), "width": width, "height": height,
                       "detections": detections})

    payload = {
        "onnx": str(Path(args.onnx).resolve()),
        "size": args.size,
        "architecture": args.architecture,
        "confidenceThreshold": args.conf,
        "iouThreshold": args.iou,
        "images": images,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    total = sum(len(i["detections"]) for i in images)
    print(f"Wrote {args.out}: {len(images)} image(s), {total} detection(s)")


if __name__ == "__main__":
    main()

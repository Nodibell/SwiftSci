"""Convert an Ultralytics YOLOv8 or YOLO11 checkpoint (`.pt`) to SafeTensors for SwiftSci fine-tuning.

ONNX exports fuse BatchNorm into the convolutions. SwiftSci can fine-tune from them (BatchNorm statistics are
re-estimated on the first training batches), but starting from the unfused state dict reproduces Ultralytics
fine-tuning most closely. This writes the state dict in PyTorch layout with the `names` metadata, which
`YOLOv8Classifier.loadPretrainedWeights(contentsOf:)` / `loadWeights(contentsOf:)` read directly.

    pip install ultralytics
    python Benchmarks/Python/yolo_checkpoint_to_safetensors.py yolov8n-cls.pt yolov8n-cls.safetensors

Ultralytics YOLOv8 and YOLO11 weights are AGPL-3.0; SwiftSci never bundles or downloads them.
"""
import json
import struct
import sys


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    from ultralytics import YOLO

    model = YOLO(sys.argv[1]).model.float()
    state = {k: v.detach().cpu().contiguous().numpy() for k, v in model.state_dict().items()
             if v.dtype.is_floating_point}
    import torch

    # BatchNorm epsilon: 1e-3 for detection models, PyTorch's 1e-5 for classification models. SwiftSci folds it
    # into the running variances when loading.
    eps = next((m.eps for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)), 1e-3)
    metadata = {"names": str(model.names), "bn_eps": repr(float(eps))}
    header, offset, blobs = {"__metadata__": metadata}, 0, []
    for key, value in state.items():
        data = value.astype("float32").tobytes()
        header[key] = {"dtype": "F32", "shape": list(value.shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        blobs.append(data)
    encoded = json.dumps(header).encode()
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    with open(sys.argv[2], "wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for blob in blobs:
            f.write(blob)
    print(f"wrote {len(state)} tensors to {sys.argv[2]}")


if __name__ == "__main__":
    main()

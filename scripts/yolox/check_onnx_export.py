#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Runs the YOLOX ONNX exports with onnxruntime and compares them with the MLX outputs.

    YOLOX_EXPORT_CHECK_DIR=/tmp/yolox-onnx swift test --filter YOLOXExportTests
    python3 scripts/yolox/check_onnx_export.py /tmp/yolox-onnx

Needs numpy, onnx and onnxruntime. Input is [1, 3, 64, 96] BGR 0-255; three classes.
"""
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime as ort


def main(directory: pathlib.Path) -> int:
    image = np.fromfile(directory / "input.f32", dtype="<f4").reshape(1, 3, 64, 96)
    failures = 0
    models = sorted(directory.glob("*.onnx"))
    if not models:
        print(f"no .onnx files in {directory}")
        return 1
    for path in models:
        onnx.checker.check_model(onnx.load(str(path)), full_check=True)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        (output,) = session.run(["output"], {"images": image})
        expected = np.fromfile(path.with_suffix(".f32"), dtype="<f4").reshape(output.shape)
        error = float(np.max(np.abs(output - expected) / np.maximum(1.0, np.abs(expected))))
        ok = error < 1e-3
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {path.name}: output {list(output.shape)}, relative error {error:.2e}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(pathlib.Path(sys.argv[1])))

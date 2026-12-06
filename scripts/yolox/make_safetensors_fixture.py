#!/usr/bin/env python3
"""Write the cross-implementation SafeTensors fixture for SwiftSafeTensorsTests.

The fixture is written by the reference `safetensors` library from PyTorch
tensors, so SwiftSci's reader is checked against files it did not write.
`reference.json` lists the expected values.

Usage:
  python3 make_safetensors_fixture.py Tests/SwiftSafeTensorsTests/Fixtures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    values = [1.0, -2.5, 0.333251953125, 65504.0, 0.0, -0.0078125]
    tensors = {
        "conv.weight": torch.tensor(values, dtype=torch.float32).reshape(2, 1, 3),
        "conv.half": torch.tensor(values, dtype=torch.float16).reshape(3, 2),
        "conv.brain": torch.tensor([1.0, -3.0, 0.5, 256.0], dtype=torch.bfloat16),
        "bn.num_batches_tracked": torch.tensor(123456789012, dtype=torch.int64),
        "mask": torch.tensor([True, False, True]),
        "bytes": torch.tensor([0, 7, 255], dtype=torch.uint8),
        "empty": torch.zeros((0, 4), dtype=torch.float32),
    }
    save_file(tensors, str(out / "reference.safetensors"), metadata={"format": "pt", "fixture": "SwiftSci"})
    expected = {
        name: {
            "dtype": {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16",
                      torch.int64: "I64", torch.bool: "BOOL", torch.uint8: "U8"}[t.dtype],
            "shape": list(t.shape),
            "values": [float(v) if t.is_floating_point() else int(v) for v in t.reshape(-1).tolist()],
        }
        for name, t in sorted(tensors.items())
    }
    (out / "reference.json").write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

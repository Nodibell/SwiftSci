#!/usr/bin/env python3
"""Convert official YOLOX checkpoints (.pth) to .safetensors for SwiftSci.

YOLOX (https://github.com/Megvii-BaseDetection/YOLOX) is Copyright Megvii Inc.
and licensed under Apache-2.0. The converted files keep that license; their
`__metadata__` records the source file, its SHA-256 and the attribution.

For every input this script:
  1. loads the checkpoint with `torch.load(weights_only=True)`, which refuses
     arbitrary pickled objects (the .pth files come from the internet);
  2. writes `<name>.safetensors` with the model's state dict, unchanged;
  3. canonicalizes the JSON header, so the output is byte-for-byte reproducible;
  4. reads the file back and checks that every tensor is bit-identical;
  5. writes `<name>.manifest.json` with each tensor's dtype, shape and SHA-256,
     which SwiftSci's tests use to check its own reader on the same file.

Requirements: torch, safetensors, numpy (an isolated virtual environment is fine).

Usage:
  python3 convert_yolox_weights.py --output-dir out yolox_nano.pth yolox_s.pth ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ATTRIBUTION = {
    "license": "Apache-2.0",
    "copyright": "Copyright (c) Megvii Inc. (YOLOX)",
    "upstream": "https://github.com/Megvii-BaseDetection/YOLOX",
    "converter": "SwiftSci scripts/yolox/convert_yolox_weights.py",
}

SAFETENSORS_DTYPES = {
    torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16", torch.float64: "F64",
    torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
    torch.uint8: "U8", torch.bool: "BOOL",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Row-major little-endian bytes, as SafeTensors stores them."""
    flat = tensor.detach().contiguous().reshape(-1)
    if tensor.dtype == torch.bfloat16:
        return flat.view(torch.int16).numpy().astype("<i2").tobytes()
    array = flat.numpy()
    return array.astype(array.dtype.newbyteorder("<")).tobytes()


def canonicalize_header(path: Path) -> None:
    """Rewrite the JSON header with sorted keys and no spaces, padded to 8 bytes.

    `safetensors` writes `__metadata__` in hash-map order, so the same checkpoint
    would give different bytes on each run. Offsets are relative to the data
    buffer, so the tensor bytes stay as they are.
    """
    raw = path.read_bytes()
    length = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + length])
    encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + raw[8 + length:])


def convert(source: Path, output_dir: Path) -> dict:
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict) or not state:
        raise SystemExit(f"{source}: no model state dict found")

    tensors = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise SystemExit(f"{source}: entry {name!r} is not a tensor")
        if value.dtype not in SAFETENSORS_DTYPES:
            raise SystemExit(f"{source}: tensor {name!r} has unsupported dtype {value.dtype}")
        # A private, contiguous copy: SafeTensors does not allow shared storage.
        tensors[name] = value.detach().contiguous().clone()

    source_sha = sha256_file(source)
    metadata = {"format": "pt", "source": source.name, "source_sha256": source_sha, **ATTRIBUTION}
    target = output_dir / (source.stem + ".safetensors")
    save_file(tensors, str(target), metadata=metadata)
    canonicalize_header(target)

    reloaded = load_file(str(target))
    if reloaded.keys() != tensors.keys():
        raise SystemExit(f"{target}: tensor names differ after the round trip")
    for name, original in tensors.items():
        copy = reloaded[name]
        if copy.dtype != original.dtype or copy.shape != original.shape or not torch.equal(copy, original):
            raise SystemExit(f"{target}: tensor {name!r} differs after the round trip")

    manifest = {
        "file": target.name,
        "sha256": sha256_file(target),
        "metadata": metadata,
        "tensors": {
            name: {
                "dtype": SAFETENSORS_DTYPES[t.dtype],
                "shape": list(t.shape),
                "sha256": hashlib.sha256(tensor_bytes(t)).hexdigest(),
            }
            for name, t in sorted(tensors.items())
        },
    }
    manifest_path = output_dir / (source.stem + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    parameters = sum(t.numel() for t in tensors.values() if t.is_floating_point())
    print(f"{source.name} -> {target.name}: {len(tensors)} tensors, "
          f"{parameters / 1e6:.2f}M float values, round trip OK")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", type=Path, help="official YOLOX .pth files")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for checkpoint in args.checkpoints:
        convert(checkpoint, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

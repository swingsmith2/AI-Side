#!/usr/bin/env python3
"""Dump Qwen2.5 Q4_0 GGUF tensors to raw files for the CUDA inference demo."""

import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/ubuntu/WorkSpace/X/AI-Side/llama.cpp/gguf-py")
from gguf import GGUFReader

MODEL = Path("/home/ubuntu/WorkSpace/X/AI-Side/models/qwen2.5-0.5b-instruct-q4_0-local.gguf")
OUT = Path("/home/ubuntu/WorkSpace/X/AI-Side/cuda-infer/weights")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reader = GGUFReader(str(MODEL))
    index = []
    for tensor in reader.tensors:
        path = OUT / f"{tensor.name}.bin"
        data = tensor.data.tobytes()
        path.write_bytes(data)
        index.append(
            {
                "name": tensor.name,
                "type": tensor.tensor_type.name,
                "shape": [int(x) for x in tensor.shape],
                "nbytes": len(data),
            }
        )
        print(f"{tensor.name:32} {tensor.tensor_type.name:6} {tuple(int(x) for x in tensor.shape)} {len(data)}")
    (OUT / "index.json").write_text(json.dumps(index, indent=2))
    print(f"wrote {len(index)} tensors to {OUT}")


if __name__ == "__main__":
    main()

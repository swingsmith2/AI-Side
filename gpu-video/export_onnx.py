#!/usr/bin/env python3
"""Export a tiny frame classifier with a dynamic batch dimension."""

from pathlib import Path

import torch
from torch import nn


class TinyFrameNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def main() -> None:
    out = Path(__file__).resolve().parent / "models" / "tiny_frame.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = TinyFrameNet().eval()
    dummy = torch.randn(1, 3, 64, 64)
    torch.onnx.export(
        model,
        dummy,
        out,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
    )
    import onnx
    loaded = onnx.load(str(out), load_external_data=True)
    onnx.save(loaded, str(out), save_as_external_data=False)
    print(out)


if __name__ == "__main__":
    main()

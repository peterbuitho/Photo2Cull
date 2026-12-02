#!/usr/bin/env python3
"""
Export ARNIQA (ResNet-50 distortion manifold NR-IQA) to a static-shape ONNX
model for Photo2Cull (CoreML Apple NPU/GPU, NVIDIA CUDA, or CPU via Rust `ort`).

Usage:
    python3 scripts/export_arniqa_onnx.py
    python3 scripts/export_arniqa_onnx.py --out /path/to/arniqa.onnx
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pyiqa
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyiqa.archs.arniqa_arch import DATASET_INFO


def default_output_path() -> Path:
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "photo2cull" / "models" / "arniqa.onnx"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "photo2cull" / "models" / "arniqa.onnx"


class CleanARNIQA(nn.Module):
    """Exact replica of pyiqa ARNIQA forward pass using CoreML/ONNX-friendly ops."""

    def __init__(self, arniqa_net):
        super().__init__()
        self.encoder = arniqa_net.encoder
        reg = arniqa_net.regressor
        w = torch.as_tensor(reg.weights, dtype=torch.float32).reshape(1, -1)
        b = torch.as_tensor(reg.biases, dtype=torch.float32).reshape(1)
        self.head = nn.Linear(w.shape[1], 1)
        with torch.no_grad():
            self.head.weight.copy_(w)
            self.head.bias.copy_(b)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        lo, hi = DATASET_INFO[arniqa_net.regressor_dataset]["mos_range"]
        self.scale_min = float(lo)
        self.scale_max = float(hi)

    def _encode_one(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.mean) / self.std
        f = self.encoder(xn)
        return F.normalize(f, dim=1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ARNIQA runs full-scale (384x384) and half-scale (192x192), L2-normalizes & concats
        x_ds = F.interpolate(x, size=(192, 192), mode="bilinear", align_corners=False)
        f1 = self._encode_one(x)
        f2 = self._encode_one(x_ds)
        feat = torch.cat([f1, f2], dim=1)
        score = self.head(feat)
        return (score - self.scale_min) / (self.scale_max - self.scale_min)


def main():
    parser = argparse.ArgumentParser(description="Export ARNIQA ONNX for Photo2Cull")
    parser.add_argument("--out", type=Path, default=default_output_path())
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    metric = pyiqa.create_metric("arniqa", device="cpu")
    clean = CleanARNIQA(metric.net).eval()

    rng = np.random.default_rng(7)
    dummy = torch.from_numpy(rng.random((1, 3, 384, 384), dtype=np.float32))
    with torch.no_grad():
        ref = float(metric(dummy).item())
        ours = float(clean(dummy).item())
    diff = abs(ref - ours)
    print(f"Parity check vs pyiqa ARNIQA: ref={ref:.6f} ours={ours:.6f} max_abs_diff={diff:.2e}")
    if diff >= 1e-5:
        raise RuntimeError(f"Parity check failed: diff={diff} >= 1e-5")

    torch.onnx.export(
        clean,
        dummy,
        str(args.out),
        input_names=["input"],
        output_names=["score"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Exported {args.out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()

"""环境自检脚本：兼容 GitHub Codespaces (CPU) 与 家里 WSL2 RTX 5060 Ti (CUDA 12.8+)."""

from __future__ import annotations

import platform
import sys
import time

import numpy as np
import torch


def _parse_cuda_version(ver: str | None) -> tuple[int, ...]:
    if not ver:
        return (0, 0)
    return tuple(int(part) for part in ver.split(".") if part.isdigit())


def main() -> None:
    print("=== System & Runtime ===")
    print(f"Python  : {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"NumPy   : {np.__version__}")
    print(f"PyTorch : {torch.__version__}")
    print(f"CUDA    : {torch.version.cuda}")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"\n=== Compute Device ({device.type.upper()}) ===")

    if use_cuda:
        props = torch.cuda.get_device_properties(0)
        major, minor = torch.cuda.get_device_capability(0)
        vram_gb = props.total_memory / (1024**3)
        print(f"GPU Name          : {props.name}")
        print(f"VRAM              : {vram_gb:.2f} GB")
        print(f"Compute Capability: sm_{major}{minor}")
        if major >= 12 and _parse_cuda_version(torch.version.cuda) < (12, 8):
            print(
                "[WARNING] 检测到 Blackwell 架构 GPU (sm_120+)，建议通过 "
                "`uv sync --extra cu128` 安装 CUDA 12.8+ 版 PyTorch。"
            )
    else:
        print("未检测到 CUDA GPU，当前运行在 CPU 模式（适合 Codespaces 写代码与冒烟测试）。")

    print("\n=== MatMul Smoke Test ===")
    size = 1024 if use_cuda else 256
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    c = a @ b
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert c.shape == (size, size)
    assert torch.isfinite(c).all(), "MatMul output contains NaN/Inf!"
    print(f"PASS: ({size}x{size}) @ ({size}x{size}) on {device} finished in {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()

"""Step 6：张量维度与核心算子手写练习。

前置建议（严格按顺序，不跳步）：
    1. 概念总骨架：`phase1/00_mental_model.md`
    2. PyTorch API 基础：`phase1/00_pytorch_basics.md`（模块 1～3）+ `uv run python phase1/00_pytorch_basics_demo.py`
    3. 6 道微操热身：`uv run python phase1/01a_micro_drills.py`（建议先 6/6 通关）

直接运行本文件即可校验你的实现：
    uv run python phase1/01_tensor_exercises.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def batch_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """练习 1：实现 3D 批矩阵乘法 (B, M, K) @ (B, K, N) -> (B, M, N)。

    要求：
    1. 校验 a、b 均为 3 维张量，且第 0 维 batch size 相同、内维度 K 对齐，否则抛出 ValueError。
    2. 不使用 Python for 循环，使用张量运算返回结果。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 1: batch_matmul")


def apply_causal_mask(scores: torch.Tensor) -> torch.Tensor:
    """练习 2：为注意力分数矩阵加上上三角因果掩码（Causal Mask）。

    输入：
        scores: 形状为 (B, T, T) 的注意力分数张量（T 为序列长度）。
    输出：
        与 scores 同形状的新张量，其中满足 j > i 的位置（未来 token）被替换为 -inf，
        对角线及下三角（j <= i）保持原值。

    提示：
        查看 `torch.triu(..., diagonal=1)` 和 `Tensor.masked_fill(...)`，
        注意把 mask 创建在 `scores.device` 上，保证 CPU / GPU 通用。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 2: apply_causal_mask")


def stable_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """练习 3：不调用 F.softmax / torch.softmax，手写数值稳定的 Softmax。

    提示：
        1. 先沿 `dim` 求最大值（注意 `keepdim=True` 以触发广播机制）。
        2. 减去最大值后再做 `torch.exp`，防止大数值指数爆炸产生 Inf/NaN。
        3. 除以沿 `dim` 的指数和（同样 `keepdim=True`）。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 3: stable_softmax")


def run_checks(section: str = "all", force_cpu: bool = False) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if (not force_cpu) and torch.cuda.is_available() else "cpu")
    print(f"Running Phase 1 tensor checks (--section {section}) on {device}...\n")

    all_checks = {
        "1": ("1. batch_matmul", _check_batch_matmul),
        "2": ("2. apply_causal_mask", _check_causal_mask),
        "3": ("3. stable_softmax", _check_stable_softmax),
    }
    keys = ("1", "2", "3") if section == "all" else (section,)
    checks = [all_checks[k] for k in keys]

    passed = 0
    for name, fn in checks:
        try:
            fn(device)
            print(f"[PASS] {name}")
            passed += 1
        except NotImplementedError as exc:
            print(f"[TODO] {name} -> {exc}")
        except Exception as exc:
            print(f"[FAIL] {name} -> {type(exc).__name__}: {exc}")

    print(f"\n进度：{passed}/{len(checks)} 已通过")


def _check_batch_matmul(device: torch.device) -> None:
    a = torch.randn(4, 6, 8, device=device)
    b = torch.randn(4, 8, 5, device=device)
    out = batch_matmul(a, b)
    expected = torch.bmm(a, b)
    assert out.shape == (4, 6, 5), f"期望 shape (4, 6, 5)，实际得到 {tuple(out.shape)}"
    assert torch.allclose(out, expected, atol=1e-5), "结果与 torch.bmm 不一致"

    # 检查维度不匹配时是否能报错
    try:
        batch_matmul(torch.randn(4, 6, 7, device=device), b)
    except ValueError:
        return
    raise AssertionError("维度不匹配 (K=7 vs K=8) 时应抛出 ValueError")


def _check_causal_mask(device: torch.device) -> None:
    scores = torch.ones(2, 4, 4, device=device)
    masked = apply_causal_mask(scores)
    assert masked.shape == scores.shape
    for i in range(4):
        for j in range(4):
            val = masked[0, i, j].item()
            if j > i:
                assert val == float("-inf"), f"位置 ({i}, {j}) 应为 -inf，实际为 {val}"
            else:
                assert val == 1.0, f"位置 ({i}, {j}) 应保持 1.0，实际为 {val}"

    # 验证配合 softmax 后未来位置权重为 0
    probs = F.softmax(masked, dim=-1)
    upper = torch.triu(probs[0], diagonal=1)
    assert torch.allclose(upper, torch.zeros_like(upper)), "mask 后上三角 softmax 概率应为 0"


def _check_stable_softmax(device: torch.device) -> None:
    # 包含极大值，验证数值稳定性（不会出现 NaN/Inf）
    x = torch.tensor([[1000.0, 1001.0, 999.0], [-500.0, -501.0, -499.0]], device=device)
    out = stable_softmax(x, dim=-1)
    expected = F.softmax(x, dim=-1)
    assert torch.isfinite(out).all(), "输出包含 NaN 或 Inf，请检查是否减去了最大值"
    assert torch.allclose(out, expected, atol=1e-6), f"最大误差过大: {(out - expected).abs().max()}"

    x3d = torch.randn(3, 4, 5, device=device)
    assert torch.allclose(stable_softmax(x3d, dim=1), F.softmax(x3d, dim=1), atol=1e-6)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Phase 1 Step 6：核心张量算子练习校验器")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "all"],
        default="all",
        help="只校验指定题号（1~3）或全部（all）",
    )
    parser.add_argument("--cpu", action="store_true", help="强制在 CPU 上运行校验")
    args = parser.parse_args()
    run_checks(section=args.section, force_cpu=args.cpu)

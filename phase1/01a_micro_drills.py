"""Step 5：PyTorch 微操热身训练（7 道 1～5 行小练习，1:1 覆盖 `00_pytorch_basics.md` 全部 5 节 + 自动判题）。

强烈建议按“学 1 节 → 练 1 节”节奏推进：看完演示的 `--section K` 立刻跑下面对应命令校验！
    uv run python phase1/01a_micro_drills.py --section 1   # 模块 1：同设备布尔掩码
    uv run python phase1/01a_micro_drills.py --section 2   # 模块 2：transpose+reshape & keepdim 广播
    uv run python phase1/01a_micro_drills.py --section 3   # 模块 3：上三角 triu 掩码 + argmax 预测
    uv run python phase1/01a_micro_drills.py --section 4   # 模块 4：手写 1 步 Autograd 梯度下降
    uv run python phase1/01a_micro_drills.py --section 5   # 模块 5：Masked Mean Pooling + nn.Sequential
    uv run python phase1/01a_micro_drills.py               # 一次性校验全部 7 题
"""

from __future__ import annotations

import argparse
from typing import Any

import torch
from torch import nn


# ---------------------------------------------------------------------------
# Section 1 练习（对应 00_pytorch_basics.md 模块 1）：同设备布尔掩码
# ---------------------------------------------------------------------------
def drill_1_positive_mask(x: torch.Tensor) -> torch.Tensor:
    """返回与 x 同形状、同设备的 torch.bool 张量，元素严格大于 0 为 True，否则为 False。

    提示：只需 1 行，利用张量比较运算符 `>`。
    """
    raise NotImplementedError("请完成 Section 1 练习: drill_1_positive_mask（参考模块 1）")


# ---------------------------------------------------------------------------
# Section 2 练习（对应 00_pytorch_basics.md 模块 2）：transpose + reshape & keepdim 广播
# ---------------------------------------------------------------------------
def drill_2_transpose_and_flatten(x: torch.Tensor) -> torch.Tensor:
    """给定 3D 张量 x，形状为 (B, T, D)：
    1. 先交换最后两维，得到 (B, D, T)；
    2. 再把后两维展平，返回形状为 (B, D * T) 的 2D 张量。

    提示：注意 transpose 后内存不再连续，优先用 .reshape(...) 而不是直接 .view(...)！
    """
    raise NotImplementedError("请完成 Section 2a 练习: drill_2_transpose_and_flatten（参考模块 2）")


def drill_3_row_center(x: torch.Tensor) -> torch.Tensor:
    """给定 2D 浮点矩阵 x，形状为 (R, C)：
    让每一行都减去“本行的平均值”，返回同形状 (R, C) 张量（结果每行均值应接近 0）。

    提示：使用 x.mean(dim=-1, keepdim=True)，千万别漏 keepdim=True！
    """
    raise NotImplementedError("请完成 Section 2b 练习: drill_3_row_center（参考模块 2）")


# ---------------------------------------------------------------------------
# Section 3 练习（对应 00_pytorch_basics.md 模块 3）：triu 严格上三角掩码 & argmax 预测
# ---------------------------------------------------------------------------
def drill_3b_mask_future_and_argmax(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """【痛点】学完模块 3 的 `torch.triu`、`masked_fill` 与 `argmax` 后立刻小练一把，为 Step 6 做热身！

    给定 2D 注意力分数方阵 `scores`，形状为 `(T, T)`：
      1. 构造与 `scores` 同设备的严格上三角布尔掩码 `mask = torch.triu(..., diagonal=1)`；
      2. 用 `scores.masked_fill(mask, float("-inf"))` 得到 `masked`（未来位置变 `-inf`）；
      3. 沿最后一维取每行最大分数所在的列下标：`best_col = masked.argmax(dim=-1)`，shape `(T,)`；
      4. 返回 `(masked, best_col)`。
    """
    raise NotImplementedError("请完成 Section 3 练习: drill_3b_mask_future_and_argmax（参考模块 3）")


# ---------------------------------------------------------------------------
# Section 4 练习（对应 00_pytorch_basics.md 模块 4）：手写 1 步 Autograd 梯度下降
# ---------------------------------------------------------------------------
def drill_5_one_grad_step(
    w: torch.Tensor,
    x: torch.Tensor,
    y_true: torch.Tensor,
    lr: float,
) -> float:
    """给定标量参数 w (requires_grad=True)、输入 x、目标 y_true 与学习率 lr：
    1. 计算 loss = 0.5 * (w * x - y_true) ** 2；
    2. 调用 loss.backward() 算出 w.grad；
    3. 在 with torch.no_grad(): 下执行原地更新 w -= lr * w.grad；
    4. 调用 w.grad.zero_() 清零梯度；
    5. 返回更新前这一步的标量 loss.item()（纯 Python float）。
    """
    raise NotImplementedError("请完成 Section 4 练习: drill_5_one_grad_step（参考模块 4）")


# ---------------------------------------------------------------------------
# Section 5 练习（对应 00_pytorch_basics.md 模块 5）：Masked Mean Pooling + nn.Sequential
# ---------------------------------------------------------------------------
def drill_4_masked_mean(emb: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """给定：
        emb            : (B, T, D) 词向量
        attention_mask : (B, T)    float32 掩码，1.0 表示真词，0.0 表示补位 <pad>
    返回：
        (B, D) 每句话仅对真词位置求平均后的句子向量（如某句全为 0，用 clamp(min=1.0) 防除零）。

    提示：
        1. mask = attention_mask.unsqueeze(-1)     -> (B, T, 1)
        2. summed = (emb * mask).sum(dim=1)        -> (B, D)
        3. lengths = mask.sum(dim=1).clamp(min=1.0)-> (B, 1)
        4. 返回 summed / lengths
    """
    raise NotImplementedError("请完成 Section 5a 练习: drill_4_masked_mean（参考模块 2 & 5）")


def drill_6_build_mlp(in_dim: int, hidden_dim: int, num_classes: int) -> nn.Module:
    """返回一个 nn.Sequential 模型，按顺序包含：
        1. nn.LayerNorm(in_dim)
        2. nn.Linear(in_dim, hidden_dim)
        3. nn.ReLU()
        4. nn.Linear(hidden_dim, num_classes)
    """
    raise NotImplementedError("请完成 Section 5b 练习: drill_6_build_mlp（参考模块 5）")


# ---------------------------------------------------------------------------
# 自动判题区（无需修改下方代码）
# ---------------------------------------------------------------------------
def _check_1(device: torch.device) -> None:
    x = torch.tensor([[-1.0, 0.0, 2.5], [0.1, -3.0, 4.0]], device=device)
    out = drill_1_positive_mask(x)
    assert out.dtype == torch.bool, f"期望 dtype=torch.bool，实际 {out.dtype}"
    assert out.device == x.device, f"设备不一致：{out.device} vs {x.device}"
    expected = torch.tensor([[False, False, True], [True, False, True]], device=device)
    assert torch.equal(out, expected), f"结果不匹配：{out}"


def _check_2(device: torch.device) -> None:
    x = torch.arange(24, dtype=torch.float32, device=device).reshape(2, 3, 4)
    out = drill_2_transpose_and_flatten(x)
    expected = x.transpose(1, 2).reshape(2, 12)
    assert out.shape == (2, 12), f"期望 shape (2, 12)，实际 {tuple(out.shape)}"
    assert torch.equal(out, expected), "数值顺序与 transpose(1, 2).reshape(B, D*T) 不一致"


def _check_3(device: torch.device) -> None:
    x = torch.tensor([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]], device=device)
    out = drill_3_row_center(x)
    assert out.shape == x.shape, f"期望 shape {tuple(x.shape)}，实际 {tuple(out.shape)}"
    assert torch.allclose(out.mean(dim=-1), torch.zeros(2, device=device), atol=1e-6), "每行均值未归零"
    sq = torch.tensor([[1.0, 3.0], [10.0, 20.0]], device=device)
    sq_out = drill_3_row_center(sq)
    assert torch.allclose(sq_out, torch.tensor([[-1.0, 1.0], [-5.0, 5.0]], device=device), atol=1e-6), (
        "方阵测试失败：请确认使用了 dim=-1 且 keepdim=True！"
    )


def _check_3b(device: torch.device) -> None:
    scores = torch.tensor(
        [
            [1.0, 9.0, 8.0],  # 屏蔽未来后只能看第 0 列 -> best=0
            [5.0, 2.0, 9.0],  # 屏蔽第 2 列后第 0 列最大 -> best=0
            [1.0, 7.0, 3.0],  # 全部可见，第 1 列最大 -> best=1
        ],
        device=device,
    )
    masked, best_col = drill_3b_mask_future_and_argmax(scores)
    assert masked.shape == (3, 3) and masked.device == device
    assert masked[0, 1].item() == float("-inf") and masked[0, 0].item() == 1.0, (
        "严格上三角 (j > i) 应为 -inf，对角线应保留原值（注意 diagonal=1！）"
    )
    assert best_col.tolist() == [0, 0, 1], f"best_col 期望 [0, 0, 1]，实际 {best_col.tolist()}"


def _check_4(device: torch.device) -> None:
    emb = torch.tensor(
        [
            [[2.0, 4.0], [4.0, 8.0], [100.0, 100.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ],
        device=device,
    )
    mask = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]], device=device)
    out = drill_4_masked_mean(emb, mask)
    expected = torch.tensor([[3.0, 6.0], [0.0, 0.0]], device=device)
    assert out.shape == (2, 2), f"期望 shape (2, 2)，实际 {tuple(out.shape)}"
    assert torch.isfinite(out).all(), "全 0 mask 时出现 NaN/Inf，请加 .clamp(min=1.0)"
    assert torch.allclose(out, expected, atol=1e-6), f"期望 {expected.tolist()}，实际 {out.tolist()}"


def _check_5(device: torch.device) -> None:
    w = torch.tensor(2.0, device=device, requires_grad=True)
    x = torch.tensor(3.0, device=device)
    y_true = torch.tensor(10.0, device=device)
    loss_val = drill_5_one_grad_step(w, x, y_true, lr=0.05)
    assert isinstance(loss_val, float), f"应返回纯 Python float（用 loss.item()），实际 {type(loss_val)}"
    assert abs(loss_val - 8.0) < 1e-5, f"期望 loss=8.0，实际 {loss_val}"
    assert abs(w.item() - 2.6) < 1e-5, f"期望更新后 w=2.6，实际 {w.item()}"
    assert w.grad is not None and abs(w.grad.item()) < 1e-6, "更新后忘记调用 w.grad.zero_() 清零梯度！"


def _check_6(device: torch.device) -> None:
    model = drill_6_build_mlp(in_dim=8, hidden_dim=16, num_classes=2).to(device)
    x = torch.randn(4, 8, device=device)
    out = model(x)
    assert out.shape == (4, 2), f"期望输出 shape (4, 2)，实际 {tuple(out.shape)}"
    param_count = sum(p.numel() for p in model.parameters())
    assert param_count > 0, "未检测到可训练参数"


SECTION_CHECKS: dict[str, list[tuple[str, Any]]] = {
    "1": [("Section 1: drill_1_positive_mask", _check_1)],
    "2": [
        ("Section 2a: drill_2_transpose_and_flatten", _check_2),
        ("Section 2b: drill_3_row_center", _check_3),
    ],
    "3": [("Section 3: drill_3b_mask_future_and_argmax", _check_3b)],
    "4": [("Section 4: drill_5_one_grad_step", _check_5)],
    "5": [
        ("Section 5a: drill_4_masked_mean", _check_4),
        ("Section 5b: drill_6_build_mlp", _check_6),
    ],
}


def run_checks(section: str = "all", force_cpu: bool = False) -> None:
    device = torch.device("cuda" if (not force_cpu) and torch.cuda.is_available() else "cpu")
    keys = ("1", "2", "3", "4", "5") if section == "all" else (section,)
    drills = [item for k in keys for item in SECTION_CHECKS[k]]

    print(f"Running Phase 1 PyTorch micro-drills (--section {section}) on {device}...\n")
    passed = 0
    for name, fn in drills:
        try:
            fn(device)
            print(f"[PASS] {name}")
            passed += 1
        except NotImplementedError as exc:
            print(f"[TODO] {name} -> {exc}")
        except Exception as exc:
            print(f"[FAIL] {name} -> {type(exc).__name__}: {exc}")

    print(f"\n热身进度：{passed}/{len(drills)} 已通过")
    if passed == len(drills) and section == "all":
        print("恭喜通关全部 PyTorch 微操！下一步可以挑战 `uv run python phase1/01_tensor_exercises.py`。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1 Step 5：PyTorch 逐节微操热身校验器")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "5", "all"],
        default="all",
        help="只校验指定小节（1~5）或全部（all）",
    )
    parser.add_argument("--cpu", action="store_true", help="强制在 CPU 上运行校验")
    args = parser.parse_args()
    run_checks(section=args.section, force_cpu=args.cpu)

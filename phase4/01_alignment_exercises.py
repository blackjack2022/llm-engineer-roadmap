"""Phase 4 核心算法与显存账本手写练习（4 道渐进题，带自动判题）。

前置建议：
    请先精读 `phase4/00_mental_model.md`，并跑完配套演示：
        uv run python phase4/00_alignment_and_memory_demo.py --section all

直接运行本文件即可自动校验你的实现（目标：4/4 已通过）：
    uv run python phase4/01_alignment_exercises.py
"""

from __future__ import annotations

import math
import re

import torch
import torch.nn.functional as F


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """练习 1：手写数值稳定的 DPO 损失函数。

    输入（形状均为 `(B,)` 的一维张量，B 为 batch size）：
        policy_chosen_logps:   当前策略模型对 Chosen（更优回答）的整句对数概率。
        policy_rejected_logps: 当前策略模型对 Rejected（较差回答）的整句对数概率。
        ref_chosen_logps:      冻结参考模型对 Chosen 的整句对数概率。
        ref_rejected_logps:    冻结参考模型对 Rejected 的整句对数概率。
        beta:                  KL 惩罚温度系数（默认 0.1）。

    公式提示：
        1. 计算策略与参考的对数概率差：
           chosen_delta   = policy_chosen_logps - ref_chosen_logps
           rejected_delta = policy_rejected_logps - ref_rejected_logps
        2. 计算缩放后的隐式奖励差（margin）：
           logits = beta * (chosen_delta - rejected_delta)
        3. 使用 `F.logsigmoid(logits)` 取负再求 batch 均值，保证数值稳定（防止 log(0)）：
           loss = -F.logsigmoid(logits).mean()

    输出：
        标量张量（0 维 Tensor），表示整个 batch 的平均 DPO Loss。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 1: compute_dpo_loss")


def compute_grpo_group_advantages(
    rewards: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """练习 2：手写 GRPO 组内相对优势（Group Relative Advantage）。

    输入：
        rewards: 形状为 `(G,)`（单题 G 个采样）或 `(B, G)`（B 道题，每题 G 个采样）的浮点张量。
        eps:     防止标准差为 0 时除以 0 的极小常数（默认 1e-6）。

    要求：
        1. 沿最后一维 `dim=-1` 计算组内均值 `mean`（注意 `keepdim=True` 以支持 1D 和 2D 广播）。
        2. 沿最后一维 `dim=-1` 计算组内总体标准差 `std`（注意设置 `unbiased=False` 且 `keepdim=True`）。
        3. 返回 `(rewards - mean) / (std + eps)`。
        4. 当一整组奖励完全相等时（`std == 0`），分子全为 0、分母为 `eps`，结果应严格为全 0 且无 NaN/Inf。

    输出：
        与 `rewards` 形状和设备完全相同的相对优势张量。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 2: compute_grpo_group_advantages")


def estimate_static_memory_gb(
    num_params_b: float,
    zero_stage: int = 0,
    num_gpus: int = 1,
) -> float:
    """练习 3：手写 BF16 混合精度 + AdamW 在 ZeRO-0/1/2/3 下的单卡静态显存公式。

    记账口径（行业面试通用：1B 参数 × 1 Byte = 1.0 GB）：
        - BF16 模型参数：         2 Bytes / param
        - BF16 梯度：             2 Bytes / param
        - 优化器状态（共 12B）：  FP32 主权重 (4B) + AdamW 一阶动量 m (4B) + 二阶动量 v (4B)
        - 单卡未切分总计：        2 + 2 + 12 = 16 Bytes / param

    切分规则（N = num_gpus）：
        - zero_stage == 0（普通 DP）：不切分 -> (2 + 2 + 12) * P
        - zero_stage == 1：切分优化器状态 -> (2 + 2 + 12 / N) * P
        - zero_stage == 2：切分梯度 + 优化器状态 -> (2 + (2 + 12) / N) * P
        - zero_stage == 3：参数 + 梯度 + 优化器全切分 -> (16 / N) * P

    参数校验要求：
        - 若 `num_params_b <= 0`，抛出 `ValueError`。
        - 若 `zero_stage not in (0, 1, 2, 3)`，抛出 `ValueError`。
        - 若 `num_gpus < 1`，抛出 `ValueError`。

    输出：
        单卡静态显存占用（单位 GB，float 类型）。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 3: estimate_static_memory_gb")


def math_verifiable_reward(response: str, ground_truth: str) -> float:
    """练习 4：手写数学推理的可验证规则奖励（RLVR，防 Reward Hacking）。

    评分细则（总分范围 0.0 ~ 1.5）：
        1. 格式奖励（+0.5）：
           - 回复整体（忽略首尾空白）必须严格符合 `<think>...</think>` 后接 `<answer>...</answer>`
             （两个标签之间允许任意空白或换行，注意正则使用 `re.DOTALL` 匹配多行思考过程）。
           - 防空壳作弊：`<think>` 内部去除首尾空白后必须非空（长度 > 0），否则格式分给 0.0。
        2. 答案正确奖励（+1.0）：
           - 只有在成功匹配 `<think>...</think><answer>...</answer>` 结构后，提取 `<answer>` 内部文本，
             去除首尾空白并去掉千位分隔逗号（如 `"1,234"` -> `"1234"`）。
           - 优先按浮点数比较（`abs(float(pred) - float(gt)) < 1e-6`，兼容 `"42"` 与 `"42.0"`）；
             若无法转为浮点数，则退回去除空白后的字符串严格相等比较。
           - 答对加 1.0，答错加 0.0。

    注意：
        即使 `<think>` 为空导致格式分为 0.0，如果整体标签结构合法且 `<answer>` 数值正确，
        依然可以按规则拿到答案正确分（或按题意只在结构合法时提取 `<answer>`）。
        更严格地说：只要正则匹配到标签结构，`think` 非空给 +0.5，`<answer>` 正确给 +1.0。

    输出：
        float 总分（0.0 / 0.5 / 1.0 / 1.5）。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 4: math_verifiable_reward")


# =============================================================================
# 以下为自动判题代码（请勿修改）
# =============================================================================
def _check_dpo_loss(device: torch.device) -> None:
    # 1. Policy == Reference 时，无论 beta 为何值，DPO Loss 必等于 ln(2) ≈ 0.693147
    ref_c = torch.tensor([-20.0, -15.0], device=device)
    ref_r = torch.tensor([-22.0, -18.0], device=device)
    loss_init = compute_dpo_loss(ref_c, ref_r, ref_c, ref_r, beta=0.1)
    assert loss_init.ndim == 0, f"期望返回标量张量 (0 维)，实际 ndim={loss_init.ndim}"
    assert math.isclose(loss_init.item(), math.log(2.0), rel_tol=1e-5), (
        f"Policy==Ref 时 Loss 应为 ln(2)≈0.6931，实际得到 {loss_init.item():.6f}"
    )

    # 2. 学好时（Chosen 提升、Rejected 下降），Loss 应明显小于 ln(2)
    pol_c_good = ref_c + torch.tensor([10.0, 5.0], device=device)
    pol_r_good = ref_r - torch.tensor([10.0, 5.0], device=device)
    loss_good = compute_dpo_loss(pol_c_good, pol_r_good, ref_c, ref_r, beta=0.1)
    expected_good = -F.logsigmoid(0.1 * torch.tensor([20.0, 10.0], device=device)).mean()
    assert torch.allclose(loss_good, expected_good, atol=1e-5), (
        f"数值不匹配：期望 {expected_good.item():.6f}，实际 {loss_good.item():.6f}"
    )

    # 3. 极端大负值 margin 时，用 F.logsigmoid 不会出现 Inf/NaN
    pol_c_bad = torch.tensor([-1000.0], device=device)
    pol_r_bad = torch.tensor([0.0], device=device)
    loss_extreme = compute_dpo_loss(
        pol_c_bad,
        pol_r_bad,
        torch.tensor([0.0], device=device),
        torch.tensor([0.0], device=device),
        beta=1.0,
    )
    assert torch.isfinite(loss_extreme).all(), "极端输入下出现 NaN/Inf，请确认使用了 F.logsigmoid"


def _check_grpo_advantages(device: torch.device) -> None:
    # 1. 1D 单组测试
    r_1d = torch.tensor([1.5, 0.5, 0.0, 0.0], device=device)
    adv_1d = compute_grpo_group_advantages(r_1d, eps=1e-6)
    assert adv_1d.shape == (4,), f"期望 shape (4,)，实际 {tuple(adv_1d.shape)}"
    expected_1d = (r_1d - r_1d.mean()) / (r_1d.std(unbiased=False) + 1e-6)
    assert torch.allclose(adv_1d, expected_1d, atol=1e-5), "1D 组内优势计算结果不准确"
    assert adv_1d[0] > 0 and adv_1d[-1] < 0, "最高分样本优势应为正，最低分应为负"

    # 2. 2D 多题批量测试（含第 2 题全组奖励相等的边界情况！）
    r_2d = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],  # 全组相等，std == 0
        ],
        device=device,
    )
    adv_2d = compute_grpo_group_advantages(r_2d, eps=1e-6)
    assert adv_2d.shape == (2, 4), f"期望 shape (2, 4)，实际 {tuple(adv_2d.shape)}"
    assert torch.isfinite(adv_2d).all(), "全组奖励相等时出现 NaN/Inf，请检查 eps 位置"
    assert torch.allclose(adv_2d[1], torch.zeros(4, device=device), atol=1e-6), (
        f"全组奖励相等时优势应全为 0，实际得到 {adv_2d[1].tolist()}"
    )


def _check_static_memory(_device: torch.device) -> None:
    # 7B 模型经典面试数字校验
    assert math.isclose(estimate_static_memory_gb(7.0, 0, 1), 112.0, rel_tol=1e-6)
    assert math.isclose(estimate_static_memory_gb(7.0, 1, 4), 49.0, rel_tol=1e-6)
    assert math.isclose(estimate_static_memory_gb(7.0, 2, 4), 38.5, rel_tol=1e-6)
    assert math.isclose(estimate_static_memory_gb(7.0, 3, 4), 28.0, rel_tol=1e-6)
    assert math.isclose(estimate_static_memory_gb(1.5, 2, 2), 13.5, rel_tol=1e-6)

    # 非法输入必须抛出 ValueError
    for bad_args in [(0.0, 0, 1), (-3.0, 0, 1), (7.0, 4, 2), (7.0, -1, 2), (7.0, 2, 0)]:
        try:
            estimate_static_memory_gb(*bad_args)
        except ValueError:
            continue
        raise AssertionError(f"非法参数 {bad_args} 应抛出 ValueError")


def _check_math_reward(_device: torch.device) -> None:
    # 1. 完美回答（含多行思考 + 千位逗号）
    r1 = math_verifiable_reward(
        "<think>\n先算 500 * 2 = 1000\n再加 234 得 1234。\n</think>\n<answer>1,234</answer>",
        "1234",
    )
    assert math.isclose(r1, 1.5), f"完美回答应得 1.5，实际 {r1}"

    # 2. 格式对、答案错
    r2 = math_verifiable_reward("<think>瞎算一通</think><answer>99</answer>", "42")
    assert math.isclose(r2, 0.5), f"格式对答案错应得 0.5，实际 {r2}"

    # 3. 浮点数值等价（42.0 == 42）
    r3 = math_verifiable_reward("<think>6 * 7 = 42.0</think><answer> 42.0 </answer>", "42")
    assert math.isclose(r3, 1.5), f"42.0 与 42 数值等价应得 1.5，实际 {r3}"

    # 4. 空壳作弊：<think> 为空不应得格式分
    r4 = math_verifiable_reward("<think>   </think><answer>42</answer>", "42")
    assert math.isclose(r4, 1.0), f"空 think 应扣除 0.5 格式分（仅得 1.0），实际 {r4}"

    # 5. 枚举爆破作弊 / 缺少标签结构：应得 0.0
    r5 = math_verifiable_reward("答案可能是 41 42 43", "42")
    assert math.isclose(r5, 0.0), f"无标签结构应得 0.0，实际 {r5}"

    r6 = math_verifiable_reward("<think>枚举</think><answer>41 42 43</answer>", "42")
    assert math.isclose(r6, 0.5), f"枚举多个数字不应判为答对（仅得 0.5 格式分），实际 {r6}"


def run_checks() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 4 alignment & memory checks on {device}...\n")

    checks = [
        ("1. compute_dpo_loss", _check_dpo_loss),
        ("2. compute_grpo_group_advantages", _check_grpo_advantages),
        ("3. estimate_static_memory_gb", _check_static_memory),
        ("4. math_verifiable_reward", _check_math_reward),
    ]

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


if __name__ == "__main__":
    run_checks()

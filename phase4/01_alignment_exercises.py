"""Phase 4 核心算法与显存账本手写练习（严格 1:1 对应 demo 的 4 个小节，共 5 题，带自动判题）。

学习节奏（学完 1 小节 → 立刻练 1 小节，绝不光看不练）：
    - Section 1（DPO 偏好对齐）：`compute_dpo_loss`
        先看演示：uv run python phase4/00_alignment_and_memory_demo.py --section 1
        立刻校验：uv run python phase4/01_alignment_exercises.py --section 1
    - Section 2（GRPO 组内优势与可验证规则奖励）：`compute_grpo_group_advantages` + `math_verifiable_reward`
        先看演示：uv run python phase4/00_alignment_and_memory_demo.py --section 2
        立刻校验：uv run python phase4/01_alignment_exercises.py --section 2
    - Section 3（显存账本与 ZeRO 切分）：`estimate_static_memory_gb`
        先看演示：uv run python phase4/00_alignment_and_memory_demo.py --section 3
        立刻校验：uv run python phase4/01_alignment_exercises.py --section 3
    - Section 4（Gradient Checkpointing 激活重计算）：`forward_with_checkpointing`
        先看演示：uv run python phase4/00_alignment_and_memory_demo.py --section 4
        立刻校验：uv run python phase4/01_alignment_exercises.py --section 4

全量总验收（目标：5/5 已通过；纯 CPU 环境可加 `--cpu`）：
    uv run python phase4/01_alignment_exercises.py
    uv run python phase4/01_alignment_exercises.py --section all --cpu
"""

from __future__ import annotations

import argparse
import math
import re
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.checkpoint import checkpoint  # noqa: F401  # 允许用 checkpoint(...) 或 torch.utils.checkpoint.checkpoint(...)


# =============================================================================
# Section 1（对应 00_alignment_and_memory_demo.py --section 1）：DPO 偏好对齐
# =============================================================================
def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """[Section 1 · 练习 1] 手写数值稳定的 DPO 损失函数。

    先懂为什么要这么设计（痛点 → 本质）：
        - 为什么用对数概率 `logps` 而不是原始概率？整句几十个 token 概率(0~1)连乘会下溢变成 0.0；
          取 log 后连乘变加法，概率比值 `p_policy / p_ref` 也变成简单的减法。
        - 为什么算 `margin`（差值）？只看绝对分容易把好坏一起拉高；相减只逼“好回答比差回答赢更多”。
        - 为什么用 `-F.logsigmoid(logits)` 而不是 `-torch.log(torch.sigmoid(logits))`？
          当 `logits = -100` 时 `sigmoid` 会下溢成 0.0，接着算 `log(0.0)` 会直接炸出 `-inf/NaN`！

    输入（形状均为 `(B,)` 的一维张量，B 为 batch size）：
        policy_chosen_logps:   当前策略模型对 Chosen（更优回答）的整句对数概率（通常为负数）。
        policy_rejected_logps: 当前策略模型对 Rejected（较差回答）的整句对数概率（通常为负数）。
        ref_chosen_logps:      冻结参考模型对 Chosen 的整句对数概率。
        ref_rejected_logps:    冻结参考模型对 Rejected 的整句对数概率。
        beta:                  KL 惩罚温度系数（刹车力度，默认 0.1）。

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
    raise NotImplementedError("请完成 Section 1 练习: compute_dpo_loss")


# =============================================================================
# Section 2（对应 00_alignment_and_memory_demo.py --section 2）：GRPO 与规则奖励
# =============================================================================
def compute_grpo_group_advantages(
    rewards: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """[Section 2 · 练习 2] 手写 GRPO 组内相对优势（Group Relative Advantage）。

    先懂为什么要这么设计（痛点 → 本质）：
        - 为什么减 `mean`？单看绝对分分不清是送分题还是难题；减均值后变成“相对同组平均高/低多少”。
        - 为什么除 `std`？消除不同题分值尺度差异，防止某道高分值题垄断整批梯度。
        - 为什么 `keepdim=True`？保留最后一维长度为 1，才能让 `(B, G) - (B, 1)` 正确广播相减。
        - 为什么 `unbiased=False`？用总体标准差 `÷G` 而非样本标准差 `÷(G-1)`，避免 `G=1` 时除 0 出 NaN。
        - 为什么加 `eps`？当一整组全对或全错时 `std == 0`，不加 `eps` 会 `0/0 = NaN` 毁掉整个训练！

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
    raise NotImplementedError("请完成 Section 2 练习: compute_grpo_group_advantages")


def math_verifiable_reward(response: str, ground_truth: str) -> float:
    """[Section 2 · 练习 3] 手写数学推理的可验证规则奖励（RLVR，防 Reward Hacking）。

    先懂为什么要这么设计（痛点 → 本质）：
        - 为什么正则要加 `re.DOTALL`？默认情况下 `.` 不匹配换行符，而模型的 `<think>` 思考过程
          几乎一定会换行；不加 `re.DOTALL` 会把正常多行推导全部误判成 0 分！
        - 为什么要求 `<think>` 非空？防止模型学会输出空壳 `<think></think>` 白嫖格式分（Reward Hacking）。
        - 为什么只提取单一 `<answer>` 数值而非用 `in` 子串包含？防止模型枚举 `1 2 3 ... 100` 撞对答案。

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
    raise NotImplementedError("请完成 Section 2 练习: math_verifiable_reward")


# =============================================================================
# Section 3（对应 00_alignment_and_memory_demo.py --section 3）：显存账本与 ZeRO
# =============================================================================
def estimate_static_memory_gb(
    num_params_b: float,
    zero_stage: int = 0,
    num_gpus: int = 1,
) -> float:
    """[Section 3 · 练习 4] 手写 BF16 混合精度 + AdamW 在 ZeRO-0/1/2/3 下的单卡静态显存公式。

    先懂为什么要这么设计（痛点 → 本质）：
        - 为什么按 `1B 参数 × 1 Byte = 1.0 GB` 记账？参数量 `B=10^9`（十进制），而显存工具按
          二进制 `1 GiB = 1024^3` 统计（精确比值 `10^9 / 1024^3 ≈ 0.931 GiB`）；工程估算按 1:1
          既好心算，又自然多留约 7% 安全余量。
        - 为什么要有 FP32 主权重 (4B)？BF16 只有约 2~3 位有效数字，`1.0 - 0.0001` 会被四舍五入吞回 `1.0`；
          必须维护一份高精度总账本先加减再同步回 BF16。
        - 为什么要有 AdamW `m`/`v` (4+4=8B)？`m` 记梯度惯性方向，`v` 记波动幅度用来自动调节步长。

    记账口径：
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
    raise NotImplementedError("请完成 Section 3 练习: estimate_static_memory_gb")


# =============================================================================
# Section 4（对应 00_alignment_and_memory_demo.py --section 4）：Gradient Checkpointing
# =============================================================================
def forward_with_checkpointing(
    blocks: nn.ModuleList,
    x: torch.Tensor,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """[Section 4 · 练习 5] 手写 Gradient Checkpointing（梯度检查点 / 激活重计算）逐块前向传播。

    先懂为什么要这么设计（痛点 → 本质 → 类比）：
        1. 原始痛点（什么是激活值？为什么深层网络极易 OOM？）：
           前向传播经过每一层神经网络时，都会产出大量中间张量（叫做 **Activation 激活值**）。
           PyTorch 默认把每一层的激活值全缓存在显存里，留给反向传播用链式法则算梯度。
           一旦网络很深（如 32 层）或序列很长，激活值会瞬间撑爆显存，触发 **OOM（显存溢出）**！
        2. 一句话核心解法（时间换显存）：
           前向传播时，不再缓存每个 `block` 内部的中间激活值，只保存每个 `block` 的入口输入当“存档点”；
           等反向传播退回到该 `block` 时，再临时重新跑一遍前向把激活值现算出来（多花约 25%~33% 耗时，
           换取激活值显存下降 60%~80%，且前向结果与反向梯度与普通模式 **100% 数学等价**）。
        3. 工程类比：
           打游戏过 32 关：普通模式每帧录完整高清视频（爆内存）；Gradient Checkpointing 只在每关入口
           存轻量存档，回看细节时从该关入口快速重放一遍。
        4. 关键避坑——为什么必须显式写 `use_reentrant=False`？
           旧版 `use_reentrant=True` 强依赖“输入张量 `x` 必须满足 `requires_grad=True`”；一旦在真实训练中
           遇到冻结输入层或 **LoRA（低秩微调，基座冻结、只训小旁路）** 场景，旧版会导致梯度**静默丢失**
           （参数梯度变 `None`）甚至报错！新版 `use_reentrant=False` 改用 PyTorch 底层张量钩子，
           无论输入 `x` 是否带梯度都能安全回传，是 PyTorch 2.x 官方推荐写法。

    输入：
        blocks:         `nn.ModuleList`，按顺序堆叠的神经网络子模块列表（注意：`nn.ModuleList` 本身没有
                        `forward` 方法，必须用 `for block in blocks:` 逐块遍历）。
        x:              输入张量（可能是 `requires_grad=True`，也可能是冻结输入 `requires_grad=False`）。
        use_checkpoint: 是否开启梯度检查点（默认 `True`）。

    实现要求：
        遍历 `blocks` 中的每一个 `block`：
        - 当 `use_checkpoint=True` 时，调用：
              `x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)`
          （文件顶部也已导入 `checkpoint`，直接写 `checkpoint(block, x, use_reentrant=False)` 同样有效）
        - 当 `use_checkpoint=False` 时，直接普通前向调用：
              `x = block(x)`
        最后返回经过全部 `blocks` 处理后的张量 `x`。

    输出：
        经过 `blocks` 全部子模块依次前向计算后的输出张量 `torch.Tensor`。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成 Section 4 练习: forward_with_checkpointing")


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


class _CountingResidualBlock(nn.Module):
    """带 forward 调用计数的轻量残差块，用于客观检测反向传播是否真正触发激活重计算。"""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.forward_calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        return x + self.fc2(F.gelu(self.fc1(x)))


def _check_checkpointing(device: torch.device) -> None:
    torch.manual_seed(42)
    num_layers = 4
    hidden_dim = 16
    x_base = torch.randn(2, 5, hidden_dim, device=device)

    def _make_blocks(template: nn.ModuleList | None = None) -> nn.ModuleList:
        blocks = nn.ModuleList(
            [_CountingResidualBlock(hidden_dim) for _ in range(num_layers)]
        ).to(device)
        if template is not None:
            blocks.load_state_dict(template.state_dict())
        for block in blocks:
            block.forward_calls = 0
        return blocks

    def _call_student(
        blocks: nn.ModuleList,
        x_in: torch.Tensor,
        use_checkpoint: bool,
    ) -> torch.Tensor:
        try:
            return forward_with_checkpointing(blocks, x_in, use_checkpoint=use_checkpoint)
        except NotImplementedError as exc:
            if "ModuleList" in str(exc):
                raise AssertionError(
                    "nn.ModuleList 本身没有 forward 方法不能直接调用，请用 `for block in blocks:` 逐块遍历！"
                ) from exc
            raise

    # 0. 独立参考基线（防止未真正遍历 blocks 或直接返回输入 x 造成假通过）
    blocks_ref = _make_blocks()
    x_ref = x_base.clone().detach().requires_grad_(True)
    out_ref = x_ref
    for block in blocks_ref:
        out_ref = block(out_ref)
    out_ref.pow(2).mean().backward()

    # 1. 验证 use_checkpoint=False 路径（普通前向，反向传播不应触发激活重计算）
    blocks_normal = _make_blocks(blocks_ref)
    x_normal = x_base.clone().detach().requires_grad_(True)
    out_normal = _call_student(blocks_normal, x_normal, use_checkpoint=False)
    assert isinstance(out_normal, torch.Tensor), (
        f"期望返回 torch.Tensor，实际返回 {type(out_normal).__name__}"
    )
    assert out_normal.shape == out_ref.shape, (
        f"输出形状不匹配：期望 {tuple(out_ref.shape)}，实际 {tuple(out_normal.shape)}"
    )
    assert torch.allclose(out_normal, out_ref, atol=1e-5), (
        "use_checkpoint=False 前向输出与逐块计算结果不一致，请检查是否按顺序遍历了全部 blocks"
    )
    assert out_normal.requires_grad, (
        "use_checkpoint=False 的输出失去了梯度图（requires_grad=False），请勿使用 torch.no_grad() 或 detach()"
    )
    out_normal.pow(2).mean().backward()
    normal_calls = [block.forward_calls for block in blocks_normal]
    assert all(c == 1 for c in normal_calls), (
        f"use_checkpoint=False 时每块 forward 应只执行 1 次（不做重计算），实际为 {normal_calls}；"
        "请确认 use_checkpoint=False 分支直接执行 x = block(x)"
    )

    # 2. 验证 use_checkpoint=True 路径（带梯度输入：前向输出、输入梯度、全部层参数梯度均 100% 一致）
    blocks_ckpt = _make_blocks(blocks_ref)
    x_ckpt = x_base.clone().detach().requires_grad_(True)
    out_ckpt = _call_student(blocks_ckpt, x_ckpt, use_checkpoint=True)
    assert isinstance(out_ckpt, torch.Tensor), (
        f"use_checkpoint=True 期望返回 torch.Tensor，实际返回 {type(out_ckpt).__name__}"
    )
    assert out_ckpt.shape == out_normal.shape, (
        f"use_checkpoint=True 输出形状不匹配：期望 {tuple(out_normal.shape)}，实际 {tuple(out_ckpt.shape)}"
    )
    assert torch.allclose(out_ckpt, out_normal, atol=1e-5), (
        "use_checkpoint=True 与 False 的前向输出不一致（数学上必须 100% 等价）"
    )
    calls_before_backward = [block.forward_calls for block in blocks_ckpt]
    assert all(c == 1 for c in calls_before_backward), (
        f"前向传播阶段每块应只调用 1 次，实际调用了 {calls_before_backward} 次"
    )
    assert out_ckpt.requires_grad, (
        "use_checkpoint=True 的输出失去了梯度图（requires_grad=False），请检查是否误用了 no_grad()/detach()"
    )
    out_ckpt.pow(2).mean().backward()

    # 2a. 验证反向传播确实触发了 checkpoint 激活重计算（每块 forward 总调用次数应 >= 2）
    ckpt_calls = [block.forward_calls for block in blocks_ckpt]
    assert all(c >= 2 for c in ckpt_calls), (
        f"未检测到反向激活重计算（use_checkpoint=True 时每块 forward 仅执行 {ckpt_calls} 次，期望 >= 2 次）："
        "请确认在 use_checkpoint=True 分支真正调用了 "
        "torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)"
    )

    # 2b. 验证输入梯度 x.grad 100% 一致
    assert x_ckpt.grad is not None and x_normal.grad is not None, (
        "反向传播后输入张量 x.grad 为 None，梯度未能正常回传到输入"
    )
    assert torch.allclose(x_ckpt.grad, x_normal.grad, atol=1e-5), (
        "use_checkpoint=True 与 False 的输入梯度 x.grad 不一致"
    )

    # 2c. 验证所有层的全部参数梯度 100% 一致
    for (name_n, p_n), (name_c, p_c) in zip(
        blocks_normal.named_parameters(), blocks_ckpt.named_parameters()
    ):
        assert p_c.grad is not None, f"层参数 {name_c} 在 use_checkpoint=True 下梯度为 None"
        assert p_n.grad is not None, f"层参数 {name_n} 在 use_checkpoint=False 下梯度为 None"
        assert torch.allclose(p_c.grad, p_n.grad, atol=1e-5), (
            f"层参数 {name_c} 的梯度在 use_checkpoint=True 与 False 两种模式下不一致"
        )

    # 3. 验证冻结输入场景（x.requires_grad=False，模拟冻结 Embedding / LoRA 首层）
    #    若忘记显式传 use_reentrant=False（沿用旧版 use_reentrant=True），此处输出会失去梯度图或参数梯度变 None！
    blocks_frozen_normal = _make_blocks(blocks_ref)
    x_frozen_normal = x_base.clone().detach().requires_grad_(False)
    out_frozen_normal = _call_student(blocks_frozen_normal, x_frozen_normal, use_checkpoint=False)
    out_frozen_normal.pow(2).mean().backward()

    blocks_frozen_ckpt = _make_blocks(blocks_ref)
    x_frozen_ckpt = x_base.clone().detach().requires_grad_(False)
    out_frozen_ckpt = _call_student(blocks_frozen_ckpt, x_frozen_ckpt, use_checkpoint=True)
    assert out_frozen_ckpt.requires_grad, (
        "冻结输入场景（x.requires_grad=False，常见于 LoRA）下输出失去了梯度图！"
        "请确认调用 checkpoint 时显式传入了 use_reentrant=False"
    )
    out_frozen_ckpt.pow(2).mean().backward()

    frozen_calls = [block.forward_calls for block in blocks_frozen_ckpt]
    assert all(c >= 2 for c in frozen_calls), (
        f"冻结输入场景下未检测到激活重计算（调用次数 {frozen_calls}），"
        "请确认在 use_checkpoint=True 时调用了 checkpoint(block, x, use_reentrant=False)"
    )
    for (name_n, p_n), (name_c, p_c) in zip(
        blocks_frozen_normal.named_parameters(), blocks_frozen_ckpt.named_parameters()
    ):
        assert p_c.grad is not None, (
            f"冻结输入场景下层参数 {name_c} 梯度为 None！请确认显式传入了 use_reentrant=False"
        )
        assert torch.allclose(p_c.grad, p_n.grad, atol=1e-5), (
            f"冻结输入场景下层参数 {name_c} 梯度与普通模式不一致"
        )


SECTION_CHECKS: dict[str, list[tuple[str, Callable[[torch.device], None]]]] = {
    "1": [
        ("[Section 1] 1. compute_dpo_loss", _check_dpo_loss),
    ],
    "2": [
        ("[Section 2] 2. compute_grpo_group_advantages", _check_grpo_advantages),
        ("[Section 2] 3. math_verifiable_reward", _check_math_reward),
    ],
    "3": [
        ("[Section 3] 4. estimate_static_memory_gb", _check_static_memory),
    ],
    "4": [
        ("[Section 4] 5. forward_with_checkpointing", _check_checkpointing),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4 核心算法与显存账本手写练习（支持 --section 1~4 分节校验）"
    )
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="选择校验哪一个小节的练习（1: DPO, 2: GRPO & 规则奖励, 3: 显存账本, 4: Checkpointing, all: 全部）",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="强制使用 CPU 运行校验（方便在公司 Codespaces 或对比测试时使用）",
    )
    return parser.parse_args()


def run_checks(section: str = "all", force_cpu: bool = False) -> None:
    torch.manual_seed(42)
    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    print(f"Running Phase 4 alignment & memory checks on {device} (section={section})...\n")

    if section == "all":
        checks = [item for sec in ("1", "2", "3", "4") for item in SECTION_CHECKS[sec]]
    else:
        checks = SECTION_CHECKS[section]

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

    print(f"\n进度（section={section}）：{passed}/{len(checks)} 已通过")
    if passed == len(checks):
        next_map = {
            "1": "下一步：uv run python phase4/00_alignment_and_memory_demo.py --section 2",
            "2": "下一步：uv run python phase4/00_alignment_and_memory_demo.py --section 3",
            "3": "下一步：uv run python phase4/00_alignment_and_memory_demo.py --section 4",
            "4": "建议运行全量回归验收：uv run python phase4/01_alignment_exercises.py --section all",
            "all": "全部 5 道核心练习已通关！可以进入 phase4/02_dpo_grpo_zero_recipe.md 真机实战了。",
        }
        prefix = "Phase 4 全量校验通过" if section == "all" else f"Section {section} 校验通过"
        print(f"🎉 {prefix}！{next_map[section]}")


if __name__ == "__main__":
    cli_args = parse_args()
    run_checks(section=cli_args.section, force_cpu=cli_args.cpu)

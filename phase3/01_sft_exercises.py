"""Phase 3 核心手写练习：Prompt Masking、LoRALinear、数据清洗去重与 JSON 评测。

前置建议：
    动手前请先精读 `phase3/00_mental_model.md`，并运行完配套演示：
        uv run python phase3/00_sft_lora_demo.py

直接运行本文件即可自动判题校验你的实现（目标：4/4 已通过）：
    uv run python phase3/01_sft_exercises.py
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 练习 1：Prompt Masking（构造仅对 Assistant 回复算 Loss 的 labels）
# =============================================================================


def build_prompt_masked_labels(
    input_ids: torch.Tensor,
    assistant_start_idx: int,
    ignore_index: int = -100,
) -> torch.Tensor:
    """练习 1：根据 assistant_start_idx 构造 Prompt Masking 后的监督标签 labels。

    为什么需要它？
        痛点：全序列都算 Loss 会逼模型去背诵已知的 User 提问，浪费容量并稀释对答案的拟合；
        本质：前向仍喂完整序列（读懂题干），但把 Prompt 位置设为 `-100`——PyTorch `CrossEntropyLoss`
        默认 `ignore_index=-100`，遇到它直接跳过、梯度精确为 0，只批改 Assistant 答题区。

    输入：
        input_ids: 1D `(T,)` 或 2D `(B, T)` 的整型 Token ID 张量。
        assistant_start_idx: Assistant 回复开始的下标（包含该位置起都需要计算 Loss）。
        ignore_index: 需要屏蔽的 Prompt 位置填充值，默认 `-100`（PyTorch CrossEntropyLoss 默认跳过值）。

    输出：
        与 `input_ids` 同形状、同 dtype、同 device 的新张量 `labels`：
        - 下标 `< assistant_start_idx` 的所有位置被设为 `ignore_index`；
        - 下标 `>= assistant_start_idx` 的位置保留原 `input_ids` 的值；
        - 严禁原地修改传入的 `input_ids`！

    边界校验：
        - 若 `input_ids.ndim` 不是 1 或 2，抛出 `ValueError`。
        - 若 `assistant_start_idx < 0` 或 `assistant_start_idx > T`，抛出 `ValueError`。

    提示：
        先用 `labels = input_ids.clone()` 拷贝一份，再用切片 `labels[..., :assistant_start_idx] = ignore_index`。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 1: build_prompt_masked_labels")


# =============================================================================
# 练习 2：从零手写 LoRALinear（冻结基座 + 正确初始化 + Scaling + 幂等 Merge）
# =============================================================================


class LoRALinear(nn.Module):
    """练习 2：手写支持权重合并的 LoRA 线性层。

    数学公式：
        - 未合并时：y = base_linear(x) + (alpha / r) * ((x @ lora_A.T) @ lora_B.T)
        - 合并后  ：W_new = W_base + (alpha / r) * (lora_B @ lora_A)，推理直接走 base_linear(x)

    要求：
        1. `__init__(self, base_linear: nn.Linear, r: int = 4, alpha: float = 8.0)`:
           - 若 `r <= 0`，抛出 `ValueError`。
           - 保存 `self.base_linear`，并把 `base_linear` 的所有参数冻结（`requires_grad = False`）：
             避免为大基座权重计算梯度和存优化器状态，这正是 LoRA 省显存的核心。
           - 保存 `self.r = r`、`self.alpha = alpha`、`self.scaling = alpha / r`、`self.merged = False`。
             （除以 `r` 是为了归一化更新量级：把 `r` 调大时 `B@A` 求和项数变多，除以 `r` 后无需重新折腾学习率。）
           - 创建可训练参数 `self.lora_A`（形状 `(r, in_features)`，与 `base_linear.weight` 同 device/dtype），
             使用非零随机初始化（如 `nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))`）：
             全零会导致 A/B 两边梯度全为 0 而锁死；该初始化是 PyTorch `nn.Linear` 默认方案，可稳住初始信号方差。
           - 创建可训练参数 `self.lora_B`（形状 `(out_features, r)`，与 `base_linear.weight` 同 device/dtype），
             必须**全零初始化**（`nn.init.zeros_(self.lora_B)`）：保证第 0 步 `ΔW = B @ A = 0`，不往原模型注入噪声。
        2. `forward(self, x: torch.Tensor) -> torch.Tensor`:
           - 若 `self.merged` 为 True，直接返回 `self.base_linear(x)`。
           - 否则返回 `self.base_linear(x) + self.scaling * ((x @ self.lora_A.T) @ self.lora_B.T)`。
             （先算 `x @ A.T` 可把中间张量压在极小的 `(..., r)`，避免直接拼出巨大的 `(out, in)` 矩阵。）
        3. `merge(self) -> None`:
           - 必须具有**幂等性**（调用 1 次和调用多次效果完全相同）：如果 `self.merged` 已经是 True，直接 `return`，
             否则重复调用会把 `delta_w` 叠加两遍，直接把基座权重加歪！
           - 在 `torch.no_grad()` 上下文中，将 `self.scaling * (self.lora_B @ self.lora_A)` 加到
             `self.base_linear.weight` 上，然后设置 `self.merged = True`。
    """

    def __init__(self, base_linear: nn.Linear, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        # TODO: 删除下方 NotImplementedError 并完成你的实现
        raise NotImplementedError("请完成练习 2: LoRALinear.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: 删除下方 NotImplementedError 并完成你的实现
        raise NotImplementedError("请完成练习 2: LoRALinear.forward")

    def merge(self) -> None:
        # TODO: 删除下方 NotImplementedError 并完成你的实现
        raise NotImplementedError("请完成练习 2: LoRALinear.merge")


# =============================================================================
# 练习 3：数据清洗与精确/模糊去重
# =============================================================================


def clean_and_dedup_samples(
    records: list[dict[str, str]],
    min_len: int = 5,
    jaccard_threshold: float = 0.8,
) -> list[dict[str, str]]:
    """练习 3：对 SFT 样本列表执行质量过滤、精确去重与 3-gram Jaccard 模糊去重。

    为什么要三步连用？
        1) 长度过滤：空壳样本（如 `"{}"`）会教模型敷衍停机；
        2) 精确去重：完全重复的样本会让模型反复背同一题（过拟合）；
        3) 模糊去重：只改一个标点（`"登录按钮"` vs `"登录按钮！"`）会绕过精确去重。
           把文本切成 3 字符重叠片段（3-gram，例 `"确认支付"` -> `{"确认支", "认支付"}`），
           再用 Jaccard 相似度（交集 ÷ 并集，归一化到 `[0, 1]` 避免偏袒长句）就能精准揪出近似重复。

    输入：
        records: 样本列表，每条为 `{"instruction": str, "output": str}`。
        min_len: `output` 去除首尾空白后的最小允许字符长度（小于该长度则丢弃）。
        jaccard_threshold: 字符 3-gram Jaccard 相似度阈值（`>= 该阈值` 视为近似重复并丢弃）。

    处理规则（按顺序执行，保留先出现的样本）：
        1. 长度过滤：若 `record.get("output", "").strip()` 长度 `< min_len`，丢弃。
        2. 精确去重：按 `(instruction.strip(), output.strip())` 判重，已出现过则丢弃。
        3. 模糊去重：将 `instruction + " " + output` 转小写并去除所有空白字符后提取字符 3-gram 集合
           （若规范化后长度不足 3，则集合为 `{normalized}`），与已保留样本逐一计算 Jaccard 相似度
           `|A & B| / |A | B|`；若与任意已保留样本相似度 `>= jaccard_threshold`，则丢弃。

    输出：
        清洗并去重后的新列表（保持原始相对顺序）。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 3: clean_and_dedup_samples")


# =============================================================================
# 练习 4：结构化 JSON 预测自动评测与 Bad Case 归因
# =============================================================================


def evaluate_json_predictions(
    preds: list[str],
    golds: list[dict[str, Any]],
    required_keys: list[str] | None = None,
) -> dict[str, Any]:
    """练习 4：评测模型生成的 JSON 字符串，计算核心指标并收集 Bad Cases。

    输入：
        preds: 模型预测输出的原始字符串列表，长度为 N。
        golds: 对应的标准答案字典列表，长度为 N（若 `len(preds) != len(golds)` 或为空，抛出 `ValueError`）。
        required_keys: 必填字段名列表。若为 `None`，则对第 i 条样本默认取 `list(golds[i].keys())`。

    逐条判定逻辑（短路漏斗归因，每条错题只归入最先触发的错误类型——因为不同病因要开不同药方：语法错靠洗格式、缺字段靠补 Schema、值错靠强领域数据）：
        1. 尝试 `json.loads(pred)`，且解析结果必须是 `dict`（因为 `[]`、`123`、`"hi"` 虽是合法 JSON 但不是目标 UI 对象）；否则记为 `error_type = "invalid_json"`。
        2. 若 JSON 合法，检查是否包含该样本的全部必填字段；若有缺失，记为 `error_type = "missing_keys"`。
        3. 若字段齐全，检查 `parsed == gold`（用字典相等而非字符串相等，避免误杀仅 key 顺序不同的正确 JSON）；若不相等，记为 `error_type = "value_mismatch"`。
        4. 三关全过才计入 Exact Match（不加入 `bad_cases`）。

    返回字典格式：
        {
            "total": int,                   # 总样本数 N
            "json_valid_rate": float,       # JSON 合法数 / N
            "required_fields_rate": float,  # 字段完整数 / N
            "exact_match_rate": float,      # 精确匹配数 / N
            "bad_cases": [
                {
                    "index": int,           # 样本下标 i
                    "error_type": str,      # "invalid_json" | "missing_keys" | "value_mismatch"
                    "pred": str,
                    "gold": dict,
                },
                ...
            ],
        }
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 4: evaluate_json_predictions")


# =============================================================================
# 自动判题套件（请勿修改以下代码）
# =============================================================================


def _check_prompt_masked_labels(device: torch.device) -> None:
    # 1D 测试 + 不可变性校验
    ids_1d = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long, device=device)
    ids_snapshot = ids_1d.clone()
    labels_1d = build_prompt_masked_labels(ids_1d, assistant_start_idx=4)
    assert torch.equal(ids_1d, ids_snapshot), "严禁原地修改传入的 input_ids！"
    expected_1d = torch.tensor([-100, -100, -100, -100, 14, 15], dtype=torch.long, device=device)
    assert torch.equal(labels_1d, expected_1d), f"1D 结果不匹配：期望 {expected_1d.tolist()}，实际 {labels_1d.tolist()}"

    # 2D 测试 + 配合 CrossEntropyLoss 验证仅对 Assistant 区域算 Loss
    ids_2d = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 6, 7]], dtype=torch.long, device=device)
    labels_2d = build_prompt_masked_labels(ids_2d, assistant_start_idx=3)
    assert labels_2d.shape == ids_2d.shape and labels_2d.device == ids_2d.device
    assert (labels_2d[:, :3] == -100).all(), "Prompt 区域应全为 -100"
    assert torch.equal(labels_2d[:, 3:], ids_2d[:, 3:]), "Assistant 区域应保留原 token_id"

    logits = torch.randn(2, 5, 10, device=device)
    loss_full = F.cross_entropy(logits.view(-1, 10), labels_2d.view(-1), ignore_index=-100)
    loss_assistant_only = F.cross_entropy(logits[:, 3:, :].reshape(-1, 10), ids_2d[:, 3:].reshape(-1))
    assert torch.allclose(loss_full, loss_assistant_only, atol=1e-5), "Mask 后 Loss 应与仅取 Assistant 区域一致"

    # 边界非法校验
    for bad_idx in (-1, 6):
        try:
            build_prompt_masked_labels(ids_2d, assistant_start_idx=bad_idx)
        except ValueError:
            continue
        raise AssertionError(f"非法 assistant_start_idx={bad_idx} 时应抛出 ValueError")


def _check_lora_linear(device: torch.device) -> None:
    torch.manual_seed(0)
    base = nn.Linear(16, 12).to(device)
    x = torch.randn(5, 16, device=device)
    with torch.no_grad():
        base_out = base(x)

    lora = LoRALinear(base, r=4, alpha=8.0)

    # 1. 校验基座参数已冻结
    assert not lora.base_linear.weight.requires_grad, "base_linear.weight 必须冻结 (requires_grad=False)"
    assert not lora.base_linear.bias.requires_grad, "base_linear.bias 必须冻结 (requires_grad=False)"

    # 2. 校验形状、初始化与第 0 步恒等性
    assert lora.lora_A.shape == (4, 16), f"lora_A 形状应为 (4, 16)，实际 {tuple(lora.lora_A.shape)}"
    assert lora.lora_B.shape == (12, 4), f"lora_B 形状应为 (12, 4)，实际 {tuple(lora.lora_B.shape)}"
    assert lora.lora_A.requires_grad and lora.lora_B.requires_grad, "lora_A / lora_B 必须可训练"
    assert lora.lora_A.abs().sum().item() > 0, "lora_A 必须为非零随机初始化"
    assert torch.allclose(lora.lora_B, torch.zeros_like(lora.lora_B)), "lora_B 必须全零初始化"
    assert math.isclose(lora.scaling, 2.0, rel_tol=1e-6), f"scaling 应为 alpha/r=2.0，实际 {lora.scaling}"

    with torch.no_grad():
        out_step0 = lora(x)
    assert torch.allclose(out_step0, base_out, atol=1e-6), "第 0 步 (B=0) 输出必须与 base_linear 完全一致"

    # 3. 模拟训练更新 B 后，校验前向包含 LoRA 偏移 & merge 幂等一致
    with torch.no_grad():
        lora.lora_B.fill_(0.25)
        out_before_merge = lora(x)
    assert not torch.allclose(out_before_merge, base_out, atol=1e-4), "更新 B 后前向输出应产生 LoRA 偏移"

    lora.merge()
    assert lora.merged is True, "调用 merge() 后 self.merged 应设为 True"
    with torch.no_grad():
        out_after_merge = lora(x)
        out_direct_base = lora.base_linear(x)
    assert torch.allclose(out_before_merge, out_after_merge, atol=1e-5), "merge() 前后输出必须一致"
    assert torch.allclose(out_before_merge, out_direct_base, atol=1e-5), "merge() 后权重应已合入 base_linear"

    # 校验幂等性：再次调用 merge() 不应重复累加
    lora.merge()
    with torch.no_grad():
        out_after_second_merge = lora(x)
    assert torch.allclose(out_after_merge, out_after_second_merge, atol=1e-6), "merge() 必须幂等，不可重复叠加！"


def _check_clean_and_dedup(_device: torch.device) -> None:
    records = [
        {"instruction": "生成一个蓝色登录按钮", "output": '{"component": "Button", "text": "登录"}'},
        {"instruction": "生成一个蓝色登录按钮", "output": '{"component": "Button", "text": "登录"}'},  # 精确重复
        {"instruction": "生成一个蓝色登录按钮！", "output": '{"component": "Button", "text": "登录"}'},  # 模糊重复
        {"instruction": "生成一个空壳", "output": "{}"},  # 长度 < 5，应丢弃
        {"instruction": "生成一个垂直布局容器", "output": '{"component": "Column", "padding": 16}'},  # 正常保留
    ]
    cleaned = clean_and_dedup_samples(records, min_len=5, jaccard_threshold=0.8)
    assert len(cleaned) == 2, f"期望保留 2 条样本，实际保留 {len(cleaned)} 条: {cleaned}"
    assert cleaned[0]["output"] == records[0]["output"], "应保留最先出现的样本"
    assert cleaned[1]["output"] == records[4]["output"], "第 2 条保留样本应为垂直布局容器"


def _check_evaluate_json(_device: torch.device) -> None:
    golds = [
        {"component": "Button", "text": "登录", "enabled": True},
        {"component": "Button", "text": "提交", "enabled": False},
        {"component": "Button", "text": "保存", "enabled": True},
        {"component": "Button", "text": "删除", "enabled": True},
    ]
    preds = [
        '{"enabled": true, "text": "登录", "component": "Button"}',  # Exact Match（键序不同）
        '{"component": "Button", "text": "提交", "enabled": true}',  # value_mismatch
        '{"component": "Button", "text": "保存"}',  # missing_keys
        '```json\n{"component": "Button"',  # invalid_json
    ]

    report = evaluate_json_predictions(preds, golds, required_keys=["component", "text", "enabled"])
    assert report["total"] == 4
    assert math.isclose(report["json_valid_rate"], 0.75, abs_tol=1e-6), f"json_valid_rate 错误: {report}"
    assert math.isclose(report["required_fields_rate"], 0.50, abs_tol=1e-6), f"required_fields_rate 错误: {report}"
    assert math.isclose(report["exact_match_rate"], 0.25, abs_tol=1e-6), f"exact_match_rate 错误: {report}"

    bad_types = [(bc["index"], bc["error_type"]) for bc in report["bad_cases"]]
    expected_bad = [(1, "value_mismatch"), (2, "missing_keys"), (3, "invalid_json")]
    assert bad_types == expected_bad, f"bad_cases 归因错误：期望 {expected_bad}，实际 {bad_types}"


def run_checks() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 3 SFT/LoRA/Eval exercises on {device}...\n")

    checks = [
        ("1. build_prompt_masked_labels", _check_prompt_masked_labels),
        ("2. LoRALinear (init + forward + merge)", _check_lora_linear),
        ("3. clean_and_dedup_samples", _check_clean_and_dedup),
        ("4. evaluate_json_predictions", _check_evaluate_json),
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
    if passed == len(checks):
        print("恭喜通关 Phase 3 全部原理手写练习！下一步请按 phase3/02_qwen_lora_recipe.md 上 5060 Ti 实战。")


if __name__ == "__main__":
    run_checks()

"""Phase 3 核心原理可运行演示脚本（零外部大模型下载，CPU 即可秒跑）。

本脚本配套 `phase3/00_mental_model.md`，用最小可运行代码逐一验证 Phase 3 的 4 块核心积木：
    --section 1 : ChatML 格式拼接与 Prompt Masking (-100) 逐 Token Loss 对比
    --section 2 : 从零手写 LoRALinear（B=0 零步恒等性 / 参数占比 <5% / Merge 零误差验证）
    --section 3 : 数据工程清洗流水线（乱码截断过滤 / 精确去重 / 3-gram Jaccard 模糊去重 / Replay 混比）
    --section 4 : 结构化输出自动化评测流水线（Jetpack Compose JSON 合法率 / 字段完整率 / Exact Match / Bad Case 归因）

运行方式：
    uv run python phase3/00_sft_lora_demo.py                 # 运行全部 4 个模块
    uv run python phase3/00_sft_lora_demo.py --section 1     # 只运行模块 1
    uv run python phase3/00_sft_lora_demo.py --section 2 --cpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


# =============================================================================
# Section 1: ChatML 格式拼接与 Prompt Masking (-100)
# =============================================================================


class ToyChatTokenizer:
    """教学用极简词表分词器（无需下载任何外部 tokenizer 文件）。"""

    SPECIAL_TOKENS = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>"]

    def __init__(self, tokens: list[str]) -> None:
        vocab_list = list(self.SPECIAL_TOKENS)
        for tok in tokens:
            if tok not in vocab_list:
                vocab_list.append(tok)
        self.tok2id = {tok: idx for idx, tok in enumerate(vocab_list)}
        self.id2tok = {idx: tok for tok, idx in self.tok2id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.tok2id)

    def encode(self, tokens: list[str]) -> list[int]:
        unk_id = self.tok2id["<unk>"]
        return [self.tok2id.get(tok, unk_id) for tok in tokens]

    def decode_token(self, token_id: int) -> str:
        return self.id2tok.get(token_id, "<unk>")


def run_section_1(device: torch.device) -> None:
    print_banner("Section 1: ChatML 格式拼接与 Prompt Masking (-100)")

    # 构造一段真实的 ChatML 对话（按语义片段切分，方便一眼看清每个 Token 的位置）
    prompt_tokens = [
        "<|im_start|>",
        "system",
        "输出JSON",
        "<|im_end|>",
        "<|im_start|>",
        "user",
        "画一个",
        "提交",
        "按钮",
        "<|im_end|>",
        "<|im_start|>",
        "assistant",
    ]
    assistant_tokens = [
        '{"component":',
        '"Button",',
        '"text":',
        '"提交"}',
        "<|im_end|>",
    ]
    full_tokens = prompt_tokens + assistant_tokens
    assistant_start_idx = len(prompt_tokens)

    tokenizer = ToyChatTokenizer(full_tokens)
    input_ids = torch.tensor([tokenizer.encode(full_tokens)], dtype=torch.long, device=device)

    # 1. 构造两种 labels：未做 Mask（全序列算 Loss） vs Prompt Masking（Prompt 部分置 -100）
    labels_unmasked = input_ids.clone()
    labels_masked = input_ids.clone()
    labels_masked[:, :assistant_start_idx] = -100

    print(f"设备: {device} | 序列总长度 T = {input_ids.shape[1]} | Assistant 起始下标 = {assistant_start_idx}")
    print("\n[拼接后的 ChatML 序列与 labels 对比]")
    print(f"{'Pos':>3} | {'Token':<16} | {'input_id':>8} | {'label(未Mask)':>13} | {'label(已Mask)':>13}")
    print("-" * 68)
    for pos in range(len(full_tokens)):
        tok = full_tokens[pos]
        tid = input_ids[0, pos].item()
        l_un = labels_unmasked[0, pos].item()
        l_mk = labels_masked[0, pos].item()
        tag = "  <-- Assistant 回复区" if pos == assistant_start_idx else ""
        print(f"{pos:>3} | {tok:<16} | {tid:>8} | {l_un:>13} | {l_mk:>13}{tag}")

    # 2. 模拟 CausalLM 前向输出 logits: (B=1, T, V)
    torch.manual_seed(42)
    logits = torch.randn(1, len(full_tokens), tokenizer.vocab_size, device=device, requires_grad=True)

    # CausalLM 标准错位（Shift）：用第 t 步的 logits 预测第 t+1 步的真实 token
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels_unmasked = labels_unmasked[:, 1:].contiguous()
    shift_labels_masked = labels_masked[:, 1:].contiguous()

    # 逐位置计算 loss（reduction="none"）以便观察哪些位置真正贡献了 Loss
    per_tok_unmasked = F.cross_entropy(
        shift_logits.view(-1, tokenizer.vocab_size),
        shift_labels_unmasked.view(-1),
        ignore_index=-100,
        reduction="none",
    )
    per_tok_masked = F.cross_entropy(
        shift_logits.view(-1, tokenizer.vocab_size),
        shift_labels_masked.view(-1),
        ignore_index=-100,
        reduction="none",
    )

    loss_unmasked = F.cross_entropy(
        shift_logits.view(-1, tokenizer.vocab_size),
        shift_labels_unmasked.view(-1),
        ignore_index=-100,
    )
    loss_masked = F.cross_entropy(
        shift_logits.view(-1, tokenizer.vocab_size),
        shift_labels_masked.view(-1),
        ignore_index=-100,
    )

    print("\n[Next-Token 错位预测的逐位置 Loss 对比]")
    print(f"{'Step':>4} | {'预测目标 Token':<16} | {'未Mask Loss':>11} | {'已Mask Loss':>11}")
    print("-" * 56)
    for step in range(len(full_tokens) - 1):
        target_tok = full_tokens[step + 1]
        u_val = per_tok_unmasked[step].item()
        m_val = per_tok_masked[step].item()
        print(f"{step:>4} | {target_tok:<16} | {u_val:>11.4f} | {m_val:>11.4f}")

    # 验证反向传播后，Prompt 位置的梯度是否精确为 0
    loss_masked.backward()
    prompt_grad_norm = logits.grad[0, : assistant_start_idx - 1].abs().max().item()
    assistant_grad_norm = logits.grad[0, assistant_start_idx - 1 : -1].abs().max().item()

    print("\n[汇总结论]")
    print(f"  未 Mask 平均 Loss（全部 {len(full_tokens) - 1} 步）   : {loss_unmasked.item():.4f}")
    print(f"  已 Mask 平均 Loss（仅 Assistant {len(assistant_tokens)} 步）: {loss_masked.item():.4f}")
    print(f"  Prompt 预测步最大梯度值（应精确为 0.0） : {prompt_grad_norm:.6f}")
    print(f"  Assistant 预测步最大梯度值（非零）      : {assistant_grad_norm:.6f}")
    print("  -> 结论：ignore_index=-100 让模型读完完整上文，但只对 Assistant 回复（含 <|im_end|>）算分和更新权重。")


# =============================================================================
# Section 2: 从零手写极简 LoRALinear 并在迷你网络上实测
# =============================================================================


class DemoLoRALinear(nn.Module):
    """极简 LoRA 线性层：h = W x + (alpha / r) * B (A x)。"""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 4,
        alpha: float = 8.0,
        zero_init_b: bool = True,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.merged = False

        # 冻结基座权重：不计算梯度，也不需要存优化器状态
        for param in self.base_linear.parameters():
            param.requires_grad = False

        in_features = base_linear.in_features
        out_features = base_linear.out_features
        device = base_linear.weight.device
        dtype = base_linear.weight.dtype

        # A: (r, in_features) 随机初始化；B: (out_features, r) 全零初始化
        self.lora_A = nn.Parameter(torch.empty(r, in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.empty(out_features, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        if zero_init_b:
            nn.init.zeros_(self.lora_B)
        else:
            # 破坏性对照：如果 B 也随机初始化，第 0 步就会污染原模型输出
            nn.init.normal_(self.lora_B, mean=0.0, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        if self.merged:
            return base_out
        # x: (..., in_features) -> @ A^T: (..., r) -> @ B^T: (..., out_features)
        lora_out = (x @ self.lora_A.T) @ self.lora_B.T
        return base_out + self.scaling * lora_out

    @torch.no_grad()
    def merge_weights(self) -> None:
        """将 LoRA 旁路增量 delta_W = scaling * (B @ A) 永久合并回 base_linear.weight。"""
        if self.merged:
            return
        delta_w = self.scaling * (self.lora_B @ self.lora_A)
        self.base_linear.weight.add_(delta_w)
        self.merged = True


class MiniBackbone(nn.Module):
    """一个 2 层迷你网络，用于演示 LoRA 参数压缩与权重合并。"""

    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def run_section_2(device: torch.device) -> None:
    print_banner("Section 2: 手写 LoRALinear（B=0 恒等性 / 参数压缩 / Merge 零误差）")
    torch.manual_seed(42)

    dim = 256
    rank = 4
    alpha = 8.0
    x = torch.randn(16, dim, device=device)

    # 1. 验证第 0 步前向输出：B=0 vs B 随机初始化（破坏性对照）
    base_layer = nn.Linear(dim, dim).to(device)
    with torch.no_grad():
        base_y = base_layer(x)

    lora_good = DemoLoRALinear(base_layer, r=rank, alpha=alpha, zero_init_b=True)
    with torch.no_grad():
        good_y = lora_good(x)
    diff_zero_b = (good_y - base_y).abs().max().item()

    # 破坏性对照：B 不初始化为 0
    base_layer_copy = nn.Linear(dim, dim).to(device)
    base_layer_copy.load_state_dict(base_layer.state_dict())
    lora_bad = DemoLoRALinear(base_layer_copy, r=rank, alpha=alpha, zero_init_b=False)
    with torch.no_grad():
        bad_y = lora_bad(x)
    diff_rand_b = (bad_y - base_y).abs().max().item()

    print("[实验 2.1] 第 0 步（训练前）前向输出一致性校验")
    print(f"  标准 LoRA (B=0 初始化) 与原层最大误差   : {diff_zero_b:.8f}  (100% 一致!)")
    print(f"  破坏对照 (B 随机初始化) 与原层最大误差  : {diff_rand_b:.8f}  (未训先崩!)")

    # 2. 在 2 层迷你网络上挂载 LoRA，统计可训练参数占比
    model = MiniBackbone(dim=dim).to(device)
    model.fc1 = DemoLoRALinear(model.fc1, r=rank, alpha=alpha, zero_init_b=True)
    model.fc2 = DemoLoRALinear(model.fc2, r=rank, alpha=alpha, zero_init_b=True)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = trainable_params / total_params * 100

    print("\n[实验 2.2] 参数量压缩统计（dim=256, r=4, alpha=8.0）")
    print(f"  模型总参数量     : {total_params:,}")
    print(f"  可训练 LoRA 参数 : {trainable_params:,}")
    print(f"  可训练参数占比   : {ratio:.2f}%  (< 5%!)")

    # 3. 合成一个小目标，训练 25 步验证梯度正常回传、Loss 稳定下降
    target = torch.randn(16, dim, device=device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-2)

    print("\n[实验 2.3] 训练 25 步观察 Loss 收敛")
    for step in range(1, 26):
        optimizer.zero_grad()
        pred = model(x)
        loss = F.mse_loss(pred, target)
        loss.backward()
        optimizer.step()
        if step in (1, 5, 10, 20, 25):
            print(f"  Step {step:>2} | MSE Loss = {loss.item():.6f}")

    # 4. 合并权重（Merge LoRA）并验证合并前后推理输出一致
    model.eval()
    with torch.no_grad():
        out_before_merge = model(x)

    model.fc1.merge_weights()
    model.fc2.merge_weights()

    with torch.no_grad():
        out_after_merge = model(x)
        # 直接跳过 LoRA 旁路，仅用合并后的 base_linear 推理
        out_pure_base = model.fc2.base_linear(model.act(model.fc1.base_linear(x)))

    merge_diff = (out_before_merge - out_after_merge).abs().max().item()
    pure_base_diff = (out_before_merge - out_pure_base).abs().max().item()

    print("\n[实验 2.4] Merge LoRA 前后推理输出一致性验证")
    print(f"  Merge 前 vs Merge 后最大绝对误差        : {merge_diff:.8e}")
    print(f"  Merge 前 vs 纯 base_linear 推理最大误差 : {pure_base_diff:.8e}")
    assert merge_diff < 1e-4 and pure_base_diff < 1e-4, "Merge 前后输出差异过大！"
    print("  -> 结论：合并后可直接丢弃 A/B 旁路，上线推理实现 0 额外延迟、0 额外显存！")


# =============================================================================
# Section 3: 数据工程清洗流水线演示
# =============================================================================


def char_ngrams(text: str, n: int = 3) -> set[str]:
    """把文本切成字符级 n-gram 集合（中英文通用，适合教学演示模糊去重）。"""
    normalized = re.sub(r"\s+", "", text.lower())
    if len(normalized) < n:
        return {normalized} if normalized else set()
    return {normalized[i : i + n] for i in range(len(normalized) - n + 1)}


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def is_low_quality(text: str, min_len: int = 10) -> tuple[bool, str]:
    """规则过滤器：拦截过短、截断、乱码/控制字符样本。"""
    stripped = text.strip()
    if len(stripped) < min_len:
        return True, f"长度过短({len(stripped)} < {min_len})"
    if "\ufffd" in stripped or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", stripped):
        return True, "包含乱码或非法控制字符"
    if stripped.endswith("...") or stripped.endswith("……"):
        return True, "疑似截断未生成完"
    # 检测无意义重复刷屏字符（例如 "哈哈哈哈哈哈哈哈"）
    if re.search(r"(.)\1{6,}", stripped):
        return True, "包含异常连续重复字符"
    return False, "OK"


def run_section_3() -> None:
    print_banner("Section 3: 数据工程清洗流水线（过滤 / 精确去重 / 模糊去重 / Replay 混比）")

    raw_vertical_samples = [
        {
            "id": "V1",
            "domain": "compose_json",
            "instruction": "生成一个文本为确认支付的蓝色主按钮 JSON",
            "output": '{"component": "Button", "text": "确认支付", "style": "primary"}',
        },
        {
            "id": "V2_exact_dup",
            "domain": "compose_json",
            "instruction": "生成一个文本为确认支付的蓝色主按钮 JSON",
            "output": '{"component": "Button", "text": "确认支付", "style": "primary"}',
        },
        {
            "id": "V3_near_dup",
            "domain": "compose_json",
            "instruction": "生成一个文本为确认支付的蓝色主按钮 JSON！",
            "output": '{"component": "Button", "text": "确认支付", "style": "primary"}',
        },
        {
            "id": "V4_short",
            "domain": "compose_json",
            "instruction": "生成一个卡片",
            "output": "{}",
        },
        {
            "id": "V5_garbled",
            "domain": "compose_json",
            "instruction": "生成一个输入框",
            "output": '{"component": "TextField", "label": "姓名\ufffd\ufffd"}',
        },
        {
            "id": "V6_truncated",
            "domain": "compose_json",
            "instruction": "生成一个顶部导航栏",
            "output": '{"component": "TopAppBar", "title": "首页...',
        },
        {
            "id": "V7",
            "domain": "compose_json",
            "instruction": "生成一个带搜索提示词的文本输入框 JSON",
            "output": '{"component": "OutlinedTextField", "placeholder": "搜索商品", "singleLine": true}',
        },
        {
            "id": "V8",
            "domain": "compose_json",
            "instruction": "生成一个内边距 16dp 的垂直布局容器 JSON",
            "output": '{"component": "Column", "modifier": {"padding_dp": 16}}',
        },
        {
            "id": "V9",
            "domain": "compose_json",
            "instruction": "生成一个默认开启的开关组件 JSON",
            "output": '{"component": "Switch", "checked": true, "enabled": true}',
        },
    ]

    general_replay_pool = [
        {
            "id": "G1",
            "domain": "general_replay",
            "instruction": "用一句话解释 Kotlin 中 val 和 var 的区别。",
            "output": "val 声明只读引用（类似 Java 的 final），var 声明可重新赋值的可变引用。",
        },
        {
            "id": "G2",
            "domain": "general_replay",
            "instruction": "把下面这句话翻译成英文：今天下午三点召开技术评审会。",
            "output": "The technical review meeting will be held at 3:00 PM this afternoon.",
        },
    ]

    print(f"原始垂类样本数: {len(raw_vertical_samples)}")

    # Step 1: 质量与截断/乱码过滤
    stage1: list[dict[str, str]] = []
    print("\n[Step 1] 质量过滤（长度 / 乱码 / 截断）")
    for rec in raw_vertical_samples:
        bad, reason = is_low_quality(rec["output"], min_len=10)
        if bad:
            print(f"  [丢弃] {rec['id']:<14} -> {reason}")
        else:
            stage1.append(rec)

    # Step 2: 精确去重（SHA-256）
    stage2: list[dict[str, str]] = []
    seen_hashes: set[str] = set()
    print("\n[Step 2] 精确去重（Exact Deduplication）")
    for rec in stage1:
        canonical = f"{rec['instruction'].strip()}||{rec['output'].strip()}"
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            print(f"  [丢弃] {rec['id']:<14} -> 与已有样本完全重复")
        else:
            seen_hashes.add(digest)
            stage2.append(rec)

    # Step 3: 3-gram Jaccard 模糊去重（MinHash 的核心相似度原型）
    stage3: list[dict[str, str]] = []
    kept_ngrams: list[tuple[str, set[str]]] = []
    jaccard_threshold = 0.80
    print(f"\n[Step 3] 字符 3-gram Jaccard 模糊去重（阈值 >= {jaccard_threshold}）")
    for rec in stage2:
        full_text = rec["instruction"] + " " + rec["output"]
        grams = char_ngrams(full_text, n=3)
        dup_of: tuple[str, float] | None = None
        for kept_id, kept_set in kept_ngrams:
            sim = jaccard_similarity(grams, kept_set)
            if sim >= jaccard_threshold:
                dup_of = (kept_id, sim)
                break
        if dup_of is not None:
            print(f"  [丢弃] {rec['id']:<14} -> 与 {dup_of[0]} 相似度 {dup_of[1]:.3f} >= {jaccard_threshold}")
        else:
            stage3.append(rec)
            kept_ngrams.append((rec["id"], grams))

    # Step 4: 垂类 + 通用 Replay 混比（80% 垂类 + 20% 通用防灾难性遗忘）
    target_replay_ratio = 0.20
    num_replay = max(1, round(len(stage3) * target_replay_ratio / (1.0 - target_replay_ratio)))
    rng = random.Random(42)
    selected_replay = rng.sample(general_replay_pool, k=min(num_replay, len(general_replay_pool)))
    final_dataset = stage3 + selected_replay
    rng.shuffle(final_dataset)

    domain_counts = Counter(item["domain"] for item in final_dataset)
    print("\n[Step 4] 垂类 + 通用 Replay 混比结果")
    print(f"  清洗后垂类样本 : {len(stage3)} 条")
    print(f"  混入通用 Replay: {len(selected_replay)} 条")
    print(f"  最终训练集总数 : {len(final_dataset)} 条 | 分布: {dict(domain_counts)}")
    print("  -> 结论：先去脏去重再按 80:20 混入通用 Replay，兼顾垂类上限与通用能力防遗忘。")


# =============================================================================
# Section 4: 结构化输出自动化评测流水线演示（Jetpack Compose JSON）
# =============================================================================


def run_section_4() -> None:
    print_banner("Section 4: 结构化输出自动化评测流水线（Jetpack Compose JSON）")

    required_keys = ["component", "text", "enabled"]

    eval_cases: list[dict[str, Any]] = [
        {
            "id": "T1",
            "prompt": "生成一个可点击的登录按钮",
            "gold": {"component": "Button", "text": "登录", "enabled": True},
            "pred": '{"component": "Button", "text": "登录", "enabled": true}',
        },
        {
            "id": "T2",
            "prompt": "生成一个禁用的提交按钮",
            "gold": {"component": "Button", "text": "提交", "enabled": False},
            # 故意调换 JSON key 顺序，验证基于 dict 的结构化 Exact Match 不受键顺序影响
            "pred": '{"enabled": false, "text": "提交", "component": "Button"}',
        },
        {
            "id": "T3",
            "prompt": "生成一个可点击的取消按钮",
            "gold": {"component": "OutlinedButton", "text": "取消", "enabled": True},
            "pred": '{"component": "Button", "text": "取消", "enabled": true}',
        },
        {
            "id": "T4",
            "prompt": "生成一个可点击的保存草稿按钮",
            "gold": {"component": "Button", "text": "保存草稿", "enabled": True},
            "pred": '{"component": "Button", "text": "保存草稿"}',
        },
        {
            "id": "T5",
            "prompt": "生成一个可点击的下一步按钮",
            "gold": {"component": "Button", "text": "下一步", "enabled": True},
            "pred": '好的，这是你要的 JSON：\n```json\n{"component": "Button", "text": "下一步", "enabled": true}\n```',
        },
        {
            "id": "T6",
            "prompt": "生成一个可点击的删除按钮",
            "gold": {"component": "Button", "text": "删除", "enabled": True},
            "pred": '{"component": "Button", "text": "删',
        },
    ]

    total = len(eval_cases)
    json_valid = 0
    fields_complete = 0
    exact_match = 0
    bad_cases: list[dict[str, Any]] = []

    for case in eval_cases:
        pred_raw = case["pred"]
        gold = case["gold"]
        try:
            parsed = json.loads(pred_raw)
            if not isinstance(parsed, dict):
                raise ValueError("顶层必须是 JSON Object")
        except Exception as exc:
            bad_cases.append(
                {
                    "id": case["id"],
                    "error_type": "invalid_json",
                    "detail": f"JSON 解析失败: {exc}",
                    "pred": pred_raw,
                }
            )
            continue

        json_valid += 1
        missing = [k for k in required_keys if k not in parsed]
        if missing:
            bad_cases.append(
                {
                    "id": case["id"],
                    "error_type": "missing_keys",
                    "detail": f"缺少必填字段: {missing}",
                    "pred": pred_raw,
                }
            )
            continue

        fields_complete += 1
        if parsed == gold:
            exact_match += 1
        else:
            diffs = {k: (parsed.get(k), gold.get(k)) for k in set(parsed) | set(gold) if parsed.get(k) != gold.get(k)}
            bad_cases.append(
                {
                    "id": case["id"],
                    "error_type": "value_mismatch",
                    "detail": f"字段值不一致 (pred vs gold): {diffs}",
                    "pred": pred_raw,
                }
            )

    print(f"评测样本总数        : {total}")
    print(f"JSON 合法率         : {json_valid}/{total} ({json_valid / total * 100:.1f}%)")
    print(f"必填字段完整率      : {fields_complete}/{total} ({fields_complete / total * 100:.1f}%)")
    print(f"精确匹配率 (EM)     : {exact_match}/{total} ({exact_match / total * 100:.1f}%)")

    # 按错误类型归因统计
    error_counts = Counter(item["error_type"] for item in bad_cases)
    print("\n[Bad Case 归因分布]")
    for err_type, cnt in error_counts.items():
        print(f"  - {err_type:<16}: {cnt} 条")

    print("\n[Bad Case 明细]")
    for bc in bad_cases:
        preview = bc["pred"].replace("\n", "\\n")
        if len(preview) > 70:
            preview = preview[:67] + "..."
        print(f"  [{bc['id']}] ({bc['error_type']}) {bc['detail']}")
        print(f"       模型输出: {preview}")

    print("\n  -> 迭代建议：针对 T5（废话+代码块）可在 SFT 清洗阶段剔除 Markdown 包裹；针对 T4 缺字段可补充 Schema 约束样本。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3 SFT / LoRA / 数据工程 / 评测原理演示")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="选择运行哪一个演示模块（默认 all）",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="强制在 CPU 上运行（适合公司 Codespaces 或排障）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(force_cpu=args.cpu)
    # 固定 NumPy 随机种子，保证跨机器复现一致
    np.random.seed(42)

    if args.section in ("1", "all"):
        run_section_1(device)
    if args.section in ("2", "all"):
        run_section_2(device)
    if args.section in ("3", "all"):
        run_section_3()
    if args.section in ("4", "all"):
        run_section_4()

    print("\n演示运行完毕！下一步请打开 phase3/01_sft_exercises.py 完成 4 道手写练习。")


if __name__ == "__main__":
    main()

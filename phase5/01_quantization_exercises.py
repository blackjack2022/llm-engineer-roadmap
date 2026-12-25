"""Phase 5 核心算法手写练习：量化压缩、端侧性能预算与知识蒸馏损失。

采用“学完 1 小节 → 立刻练 1 小节（1:1 闭环）”体系，与 `00_quantization_and_perf_demo.py` 的 4 个小节一一对应：
    - Section 1：对称 INT8 量化与反量化（`symmetric_quantize_int8` & `dequantize_int8`）
    - Section 2：Group-wise 分组 INT4 模拟量化（`groupwise_fake_quantize_int4`）
    - Section 3：手机端侧权重体积、KV Cache 显存与解码速度上限（`estimate_mobile_llm_budget` + `estimate_kv_cache_gb`）
    - Section 4：带 T^2 缩放因子的白盒知识蒸馏联合损失（`distillation_loss`）

前置建议：
    如果你对对称量化、Scale 缩放系数、离群值（Outlier）、Group-wise 分组量化、
    Decode 带宽公式、KV Cache 或带 T^2 缩放的 KL 蒸馏损失还不熟悉，请先精读 `phase5/00_mental_model.md`，
    并按小节先跑对应演示再做本节练习：
        uv run python phase5/00_quantization_and_perf_demo.py --section 1 --cpu
        uv run python phase5/01_quantization_exercises.py --section 1 --cpu

运行方式（支持按小节单独判题或全量验收，目标：5/5 已通过）：
    uv run python phase5/01_quantization_exercises.py --section 1
    uv run python phase5/01_quantization_exercises.py --section 2
    uv run python phase5/01_quantization_exercises.py --section 3
    uv run python phase5/01_quantization_exercises.py --section 4
    uv run python phase5/01_quantization_exercises.py --section all   # 等价于不带参数直接运行
    uv run python phase5/01_quantization_exercises.py --section all --cpu
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F


# ============================================================================
# Section 1 练习（对应 demo --section 1）：对称 INT8 量化与反量化
# ============================================================================
def symmetric_quantize_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """练习 1A：实现每行对称 INT8 量化（范围 [-127, 127]）。

    为什么不用 [-128, 127]？
        8-bit 补码多出一个 -128；舍弃 -128 取对称区间 [-127, 127]，就能让浮点 0.0 精确对应整数 0，计算最简。

    输入：
        w: 形状为 (rows, cols) 的二维浮点张量。
    输出：
        (q, scale):
            - q: 形状为 (rows, cols)、dtype 为 torch.int8 的量化整数张量，值域 [-127, 127]。
            - scale: 形状为 (rows, 1)、与 w 同 dtype/device 的每行缩放系数。

    要求：
        1. 若 w 不是 2 维张量，抛出 ValueError。
        2. 每行独立计算 scale = max(|row|) / 127.0（用 dim=-1, keepdim=True 保留 (rows, 1)
           以便广播除法）；为防止全 0 行除以 0 产生 NaN，需将 scale 下限 clamp 到极小正数（如 1e-8）。
        3. 计算 q = round(w / scale)（连续小数吸附到整数格，最大误差 0.5*scale）并 clamp 到 [-127, 127]
           （防浮点误差算出 127.00001 转 int8 溢出），转为 torch.int8。
        4. 不使用 Python for 循环，使用向量化张量运算实现。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 1A: symmetric_quantize_int8")


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """练习 1B：将对称 INT8 量化结果反量化回浮点张量。

    输入：
        q: 形状为 (rows, cols)、dtype 为 torch.int8 的整数张量。
        scale: 形状为 (rows, 1) 的每行缩放系数张量。
    输出：
        与 scale 同 dtype 的浮点张量 w_hat = q * scale，形状为 (rows, cols)。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 1B: dequantize_int8")


# ============================================================================
# Section 2 练习（对应 demo --section 2）：Group-wise 分组 INT4 模拟量化
# ============================================================================
def groupwise_fake_quantize_int4(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """练习 2：实现 Group-wise 分组对称 INT4 模拟量化（Fake Quantize，范围 [-7, 7]）。

    背景：
        - 为什么要分组？当一行权重中混入单个离群大值（如 50.0）时，整行共用 1 把 scale 会毁掉正常小权重。
          把每行切分成若干长度为 group_size 的小组，每组各自计算 scale 并量化-反量化，就能把离群值关在笼子里。
        - 为什么叫“模拟量化（Fake Quantize）”？PyTorch 原生没有通用的 INT4 计算核，因此先“浮点→INT4格→浮点”
          来回走一趟，用来在写 C++/CUDA 打包代码前精准测量掉点程度。

    输入：
        w: 形状为 (rows, cols) 的二维浮点张量。
        group_size: 每组元素个数（默认 32），必须为正整数且能整除 cols。
    输出：
        与 w 同形状、同 dtype、同 device 的模拟量化（量化后再反量化）浮点张量。

    要求：
        1. 若 w 不是 2 维张量、group_size <= 0、或 cols % group_size != 0，抛出 ValueError。
        2. 将 w reshape 为 (rows, cols // group_size, group_size)，在最后一维上做对称 INT4
           量化（qmax = 7，scale 下限 1e-8 防除零变 NaN，round 吸附整数格并 clamp 到 [-7, 7] 防越界），
           再乘回 scale 并 reshape 回 (rows, cols)。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 2: groupwise_fake_quantize_int4")


# ============================================================================
# Section 3 练习（对应 demo --section 3）：手机端侧权重体积、KV Cache 与速度预算
# ============================================================================
def estimate_mobile_llm_budget(
    params_b: float,
    bits_per_weight: float,
    mem_bandwidth_gb_s: float,
) -> dict[str, float]:
    """练习 3a：根据物理公式估算手机端侧大模型权重体积与理论解码速度上限。

    输入：
        params_b: 模型参数量，单位为十亿（Billion），例如 3.0 表示 3B 模型（3 × 10^9 参数）。
        bits_per_weight: 每个权重平均占用的比特数（例如 FP16 为 16.0，Q4_K_M 约 4.8）。
        mem_bandwidth_gb_s: 手机内存有效带宽，单位 GB/s（按十进制 1 GB = 10^9 字节，例如 50.0）。
    输出：
        包含以下两个浮点键的字典：
        {
            "weight_gb": 模型权重总体积（GB，十进制 10^9 字节）,
            "max_decode_tokens_per_s": Decode 理论速度上限（Tokens/s）,
        }

    物理公式推导（为什么上限是“带宽 ÷ 体积”？）：
        Decode 阶段每吐出仅仅 1 个新字，都必须把整个模型权重从手机内存从头读到尾 1 遍。
        - weight_bytes = params_b * 1e9 * (bits_per_weight / 8.0)
        - weight_gb = weight_bytes / 1e9 = params_b * (bits_per_weight / 8.0)
        - max_decode_tokens_per_s = mem_bandwidth_gb_s / weight_gb

    要求：
        若任意输入参数 <= 0，抛出 ValueError。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 3a: estimate_mobile_llm_budget")


def estimate_kv_cache_gb(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    context_len: int,
    bytes_per_elem: int = 2,
) -> float:
    """练习 3b：根据模型结构与上下文长度估算 KV Cache 占用的内存（单位：GB，十进制 1e9 字节）。

    第一性原理与端侧痛点：
        - 为什么要存 KV Cache（键值缓存）？
          Decode（解码）阶段每吐出 1 个新 Token（词元），注意力机制都要回头核对前面所有历史 Token 的特征；
          如果不把历史算好的 Key（键）向量和 Value（值）向量存下来，每吐一个新字都得把整段历史从头重算一遍，
          生成越长越慢。
        - 端侧手机的死穴在哪里？
          与可以用 `mmap`（内存映射文件）按需加载、系统内存吃紧时随时丢弃的模型权重不同，KV Cache 是推理过程中
          动态写入的中间数据，常驻在 C++ 的 Native Heap（私有原生堆）里，系统无法替你回收。一旦把上下文窗口
          `context_len` 盲目开太大，KV Cache 线性暴涨就会直接触发 Android LMK（低内存杀手）强杀 App。
        - 工程类比：
          类似聊天页为了避免每来一条新消息就重新排版整屏历史，把每条历史消息的布局特征缓存在内存里；
          缓存条数上限（`context_len`）翻倍，内存占用就严格翻倍。

    输入：
        n_layers: Transformer 解码器总层数（例如 1.5B 模型常见 28 层），每层都独立保存自己的 K 和 V。
        n_kv_heads: 每层用于缓存 Key/Value 的注意力头数。主流端侧模型采用 GQA（Grouped-Query Attention，
            分组查询注意力），让多个查询头共享少量 KV 头（如 2 或 4），把 KV Cache 内存直接砍成几分之一。
        head_dim: 单个注意力头的向量维度（每个头用多少个浮点数表达特征，常见 64 或 128）。
        context_len: 上下文窗口长度（最多同时记住的历史 Token 数，对应演示里的 `n_ctx`，如 2048 / 4096 / 8192）。
        bytes_per_elem: 每个缓存数值占用的字节数（默认 2，即 FP16 半精度浮点；若做 INT8 KV 量化如 q8_0 则为 1）。

    输出：
        KV Cache 占用的内存体积（Python float，单位为十进制 GB，即 `total_bytes / 1e9`，
        与练习 3a 的 `weight_gb` 及 `00_quantization_and_perf_demo.py --section 3` 口径保持一致）。

    物理公式推导：
        - 每个历史 Token 在每一层都要存 **Key 与 Value 两份** 向量（所以最前面乘以 `2`）：
          total_bytes = 2 * n_layers * n_kv_heads * head_dim * context_len * bytes_per_elem
        - 换算为十进制 GB：
          kv_cache_gb = total_bytes / 1e9
        - 小学算术手算参考（1.5B 模型：`n_layers=28, n_kv_heads=2, head_dim=128, context_len=4096, bytes_per_elem=2`）：
          2 * 28 * 2 * 128 * 4096 * 2 = 117,440,512 字节 = 0.117440512 GB（约 0.117 GB）。

    要求：
        若任意输入参数（n_layers, n_kv_heads, head_dim, context_len, bytes_per_elem）<= 0，抛出 ValueError。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 3b: estimate_kv_cache_gb")


# ============================================================================
# Section 4 练习（对应 demo --section 4）：带 T^2 缩放因子的白盒知识蒸馏损失
# ============================================================================
def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 2.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """练习 4：实现带 T^2 缩放因子的白盒知识蒸馏联合损失。

    输入：
        student_logits: 形状 (B, C) 的学生模型原始输出打分（未做 Softmax）。
        teacher_logits: 形状 (B, C) 的教师模型原始输出打分（未做 Softmax）。
        targets: 形状 (B,) 的真实类别整数索引（dtype 为 torch.long）。
        temperature: 蒸馏温度 T > 0（默认 2.0），用于摊平概率分布暴露“暗知识”。
        alpha: 软标签蒸馏损失权重，范围 [0.0, 1.0]（默认 0.5）。
    输出：
        标量 Loss 张量（0 维 Tensor），支持对 student_logits 反向传播。

    数学定义与避坑理由：
        1. log_p_s = F.log_softmax(student_logits / T, dim=-1)
           （痛点：先 softmax 再取 log 易下溢变 -inf/NaN；PyTorch 的 kl_div 约定第 1 参数直接传 log_softmax。）
        2. p_t     = F.softmax(teacher_logits.detach() / T, dim=-1)
           （教师只需普通概率 softmax；且必须 .detach() 切断梯度，教师是考官，绝不能被学生反传改坏！）
        3. kd_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (T ** 2)
           （reduction="batchmean" 只按 batch 平均，避免默认 "mean" 连类别数也除掉导致梯度缩水；
             乘回 T^2 则是为了抵消 logits/T 带来的 1/T^2 梯度萎缩，保证软/硬标签量级平衡。）
        4. ce_loss = F.cross_entropy(student_logits, targets)
        5. total   = alpha * kd_loss + (1.0 - alpha) * ce_loss

    要求：
        若 temperature <= 0 或 alpha 不在 [0.0, 1.0] 内，抛出 ValueError。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 4: distillation_loss")


# ============================================================================
# 自动判题套件
# ============================================================================
def get_device(force_cpu: bool = False) -> torch.device:
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 5 端侧量化、预算估算与知识蒸馏练习自动判题（1:1 对应 demo 的 4 个小节）"
    )
    parser.add_argument(
        "--section",
        type=str,
        default="all",
        choices=["1", "2", "3", "4", "all"],
        help="选择要判题的小节（1..4 或 all，默认 all）",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="强制使用 CPU 运行判题（方便在公司 Codespaces 或对比设备时使用）",
    )
    return parser.parse_args()


def run_checks(section: str = "all", force_cpu: bool = False) -> None:
    torch.manual_seed(42)
    device = get_device(force_cpu=force_cpu)
    print(
        f"Running Phase 5 quantization & distillation checks on {device} "
        f"(section={section})...\n"
    )

    all_checks = [
        ("1", "Section 1 | 1. symmetric_quantize_int8 & dequantize_int8", _check_symmetric_int8),
        ("2", "Section 2 | 2. groupwise_fake_quantize_int4", _check_groupwise_int4),
        ("3", "Section 3 | 3a. estimate_mobile_llm_budget", _check_mobile_budget),
        ("3", "Section 3 | 3b. estimate_kv_cache_gb", _check_kv_cache_gb),
        ("4", "Section 4 | 4. distillation_loss", _check_distillation_loss),
    ]
    checks = [
        (name, fn)
        for sec, name, fn in all_checks
        if section == "all" or sec == section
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

    print(f"\n进度（section={section}）：{passed}/{len(checks)} 已通过")
    if passed == len(checks):
        if section in ("1", "2", "3"):
            next_sec = int(section) + 1
            print(
                f"🎉 Section {section} 已通关！立刻进入下一小节演示："
                f"uv run python phase5/00_quantization_and_perf_demo.py --section {next_sec}"
            )
        elif section == "4":
            print(
                "🎉 Section 4 已通关！建议再运行一次全量验收："
                "uv run python phase5/01_quantization_exercises.py --section all"
            )
        else:
            print(
                "🎉 Phase 5 全部 5 项核心算法练习已通关！"
                "下一步可进入 phase5/02_android_llamacpp_guide.md 开始蒸馏量化与 Android 真机部署。"
            )


def _check_symmetric_int8(device: torch.device) -> None:
    w = torch.randn(8, 32, device=device) * 2.5
    w[3] = 0.0  # 专门测试全 0 行防除零

    q, scale = symmetric_quantize_int8(w)
    assert q.shape == w.shape, f"q 形状应为 {tuple(w.shape)}，实际为 {tuple(q.shape)}"
    assert q.dtype == torch.int8, f"q 的 dtype 应为 torch.int8，实际为 {q.dtype}"
    assert scale.shape == (8, 1), f"scale 形状应为 (8, 1)，实际为 {tuple(scale.shape)}"
    assert int(q.min().item()) >= -127 and int(q.max().item()) <= 127, "q 必须落在 [-127, 127]"
    assert not torch.isnan(scale).any(), "scale 中不能出现 NaN（请检查全 0 行防除零）"

    w_hat = dequantize_int8(q, scale)
    assert w_hat.shape == w.shape and w_hat.dtype == w.dtype, "反量化结果形状或 dtype 不匹配"
    # 四舍五入吸附到最近整数格时，最坏情况刚好卡在两格正中间，因此误差理论上限是半格 (0.5 * scale)；1e-5 为浮点舍入容差。
    max_allowed_err = 0.5 * scale + 1e-5
    actual_err = (w - w_hat).abs()
    assert (actual_err <= max_allowed_err).all(), "反量化误差超过了理论半个刻度上限 (0.5 * scale)"

    try:
        symmetric_quantize_int8(torch.randn(4, device=device))
    except ValueError:
        return
    raise AssertionError("输入非 2D 张量时应抛出 ValueError")


def _check_groupwise_int4(device: torch.device) -> None:
    torch.manual_seed(7)
    w = torch.randn(16, 128, device=device) * 0.25
    # 每行注入 1 个强离群值
    w[:, 0] = 50.0

    w_grp = groupwise_fake_quantize_int4(w, group_size=32)
    assert w_grp.shape == w.shape and w_grp.dtype == w.dtype, "输出形状或 dtype 与输入不匹配"
    assert not torch.isnan(w_grp).any(), "输出中不能包含 NaN"

    # 参考：整行 INT4 模拟量化误差
    row_scale = torch.clamp(w.abs().amax(dim=-1, keepdim=True) / 7.0, min=1e-8)
    w_row = torch.round(w / row_scale).clamp(-7, 7) * row_scale

    mse_grp = ((w - w_grp) ** 2).mean().item()
    mse_row = ((w - w_row) ** 2).mean().item()
    assert mse_grp < mse_row * 0.2, (
        f"分组 INT4 MSE ({mse_grp:.6f}) 应显著低于整行 INT4 MSE ({mse_row:.6f})"
    )

    try:
        groupwise_fake_quantize_int4(torch.randn(4, 30, device=device), group_size=32)
    except ValueError:
        return
    raise AssertionError("列数不能被 group_size 整除时应抛出 ValueError")


def _check_mobile_budget(_device: torch.device) -> None:
    res = estimate_mobile_llm_budget(params_b=3.0, bits_per_weight=4.0, mem_bandwidth_gb_s=50.0)
    assert isinstance(res, dict), "返回值应为 dict"
    assert math.isclose(res["weight_gb"], 1.5, rel_tol=1e-6), f"期望 weight_gb=1.5，实际 {res['weight_gb']}"
    assert math.isclose(res["max_decode_tokens_per_s"], 50.0 / 1.5, rel_tol=1e-6), (
        f"期望 max_decode_tokens_per_s={50.0 / 1.5:.4f}，实际 {res['max_decode_tokens_per_s']}"
    )

    try:
        estimate_mobile_llm_budget(params_b=-1.0, bits_per_weight=4.0, mem_bandwidth_gb_s=50.0)
    except ValueError:
        return
    raise AssertionError("非正参数输入时应抛出 ValueError")


def _check_kv_cache_gb(_device: torch.device) -> None:
    # 1. 与 demo --section 3 中 1.5B 模型 @ n_ctx=4096、FP16(默认 bytes_per_elem=2) 完全一致
    gb_fp16 = estimate_kv_cache_gb(
        n_layers=28,
        n_kv_heads=2,
        head_dim=128,
        context_len=4096,
    )
    expected_fp16 = (2 * 28 * 2 * 128 * 4096 * 2) / 1e9
    assert isinstance(gb_fp16, float), f"返回值应为 float，实际为 {type(gb_fp16).__name__}"
    assert math.isclose(gb_fp16, expected_fp16, rel_tol=1e-6), (
        f"1.5B@4K FP16 期望 KV Cache={expected_fp16:.9f} GB，实际 {gb_fp16:.9f} GB"
        "（提示：别漏乘 2 表示 K 和 V 两份，并除以 1e9 换算为十进制 GB）"
    )

    # 2. 上下文长度翻倍到 8192，KV Cache 内存应严格线性翻倍
    gb_8k = estimate_kv_cache_gb(
        n_layers=28,
        n_kv_heads=2,
        head_dim=128,
        context_len=8192,
    )
    assert math.isclose(gb_8k, expected_fp16 * 2.0, rel_tol=1e-6), (
        f"context_len 翻倍后 KV Cache 应严格翻倍：期望 {expected_fp16 * 2.0:.9f} GB，实际 {gb_8k:.9f} GB"
    )

    # 3. INT8 KV 量化（bytes_per_elem=1）应将内存恰好砍半
    gb_int8 = estimate_kv_cache_gb(
        n_layers=28,
        n_kv_heads=2,
        head_dim=128,
        context_len=4096,
        bytes_per_elem=1,
    )
    assert math.isclose(gb_int8, expected_fp16 * 0.5, rel_tol=1e-6), (
        f"bytes_per_elem=1 时 KV Cache 应砍半：期望 {expected_fp16 * 0.5:.9f} GB，实际 {gb_int8:.9f} GB"
    )

    # 4. 边界校验：任意输入参数 <= 0 时必须抛出 ValueError
    invalid_cases = [
        (0, 2, 128, 4096, 2),
        (28, -2, 128, 4096, 2),
        (28, 2, 0, 4096, 2),
        (28, 2, 128, -1, 2),
        (28, 2, 128, 4096, 0),
    ]
    for bad_args in invalid_cases:
        try:
            estimate_kv_cache_gb(*bad_args)
        except ValueError:
            continue
        raise AssertionError(f"非正参数输入 {bad_args} 时应抛出 ValueError")


def _check_distillation_loss(device: torch.device) -> None:
    s_logits = torch.randn(6, 5, device=device, requires_grad=True)
    t_logits = torch.randn(6, 5, device=device, requires_grad=True)
    targets = torch.randint(0, 5, (6,), device=device)

    loss = distillation_loss(s_logits, t_logits, targets, temperature=3.0, alpha=0.6)
    assert loss.ndim == 0, f"Loss 应为标量，实际 ndim={loss.ndim}"

    # 校验数值与标准公式完全一致
    expected_kd = (
        F.kl_div(
            F.log_softmax(s_logits / 3.0, dim=-1),
            F.softmax(t_logits.detach() / 3.0, dim=-1),
            reduction="batchmean",
        )
        * (3.0 ** 2)
    )
    expected_ce = F.cross_entropy(s_logits, targets)
    expected = 0.6 * expected_kd + 0.4 * expected_ce
    assert torch.allclose(loss, expected, atol=1e-5), (
        f"蒸馏损失数值不匹配：实际 {loss.item():.6f} vs 期望 {expected.item():.6f}"
    )

    # 校验反向传播：梯度只回传给 student，绝不回传给 teacher
    loss.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all(), "student_logits 梯度异常"
    assert t_logits.grad is None, "teacher_logits 不应收到梯度（请记得 .detach()）"

    # 校验 alpha=0.0 时退化为纯交叉熵
    pure_ce = distillation_loss(s_logits.detach(), t_logits.detach(), targets, temperature=2.0, alpha=0.0)
    assert torch.allclose(pure_ce, expected_ce, atol=1e-5), "alpha=0.0 时应完全等于 F.cross_entropy"

    try:
        distillation_loss(s_logits.detach(), t_logits.detach(), targets, temperature=0.0, alpha=0.5)
    except ValueError:
        return
    raise AssertionError("temperature <= 0 时应抛出 ValueError")


if __name__ == "__main__":
    args = parse_args()
    run_checks(section=args.section, force_cpu=args.cpu)

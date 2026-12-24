"""Phase 1 前置基础演示：配套 `00_pytorch_basics.md` 的 5 个核心模块。

零外部下载，在 GitHub Codespaces (CPU) 和家里 WSL2 RTX 5060 Ti (CUDA) 均可直接运行：
    # 全量运行 5 个模块
    uv run python phase1/00_pytorch_basics_demo.py

    # 仅运行指定模块（1 ~ 5）
    uv run python phase1/00_pytorch_basics_demo.py --section 3
"""

from __future__ import annotations

import argparse
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def print_banner(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


def show(name: str, t: torch.Tensor) -> None:
    """统一打印张量的元信息（shape / dtype / device）与紧凑数值。"""
    print(
        f"[{name}] shape={tuple(t.shape)}, ndim={t.ndim}, "
        f"dtype={t.dtype}, device={t.device}"
    )
    print(t)
    print()


# ---------------------------------------------------------------------------
# 模块 1：Tensor 创建、dtype、元信息与设备迁移
# ---------------------------------------------------------------------------
def demo_section_1(device: torch.device) -> None:
    print_banner("模块 1：Tensor 创建、dtype (float32/long/bool)、元信息与 .to(device)")
    torch.manual_seed(42)

    # 1) 常见创建方式与三大高频 dtype
    x_float = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    token_ids = torch.full((2, 4), fill_value=0, dtype=torch.long)
    token_ids[0, :3] = torch.tensor([5, 12, 8], dtype=torch.long)
    token_ids[1, :2] = torch.tensor([3, 9], dtype=torch.long)
    valid_mask = token_ids != 0  # 自动生成 torch.bool 掩码

    show("x_float (float32 特征)", x_float)
    show("token_ids (long 离散索引，模拟动态 Padding)", token_ids)
    show("valid_mask (bool 掩码)", valid_mask)

    # 2) 随机张量与 .size() / .item()
    rand_3d = torch.randn(2, 3, 4)
    print(
        f"rand_3d 元信息: shape={tuple(rand_3d.shape)}, "
        f"size(0)={rand_3d.size(0)}, ndim={rand_3d.ndim}"
    )
    scalar = torch.tensor(3.14159)
    print(f"标量 Tensor -> Python float: scalar.item() = {scalar.item():.5f}\n")

    # 3) 设备迁移：Tensor.to(device) 返回新张量，不是原地修改
    x_on_device = x_float.to(device)
    same_zeros = torch.zeros_like(x_on_device)
    print(f"x_float.device (未接收返回值仍留在原设备) = {x_float.device}")
    print(f"x_on_device.device (接收返回值后)         = {x_on_device.device}")
    show("torch.zeros_like(x_on_device) (自动继承 shape/dtype/device)", same_zeros)


# ---------------------------------------------------------------------------
# 模块 2：形状变换与广播（Broadcasting）
# ---------------------------------------------------------------------------
def demo_section_2(device: torch.device) -> None:
    print_banner("模块 2：形状变换 (reshape/view/unsqueeze/squeeze/transpose) 与广播")
    torch.manual_seed(42)

    # 1) reshape vs view
    flat = torch.arange(12, device=device)
    mat_3x4 = flat.reshape(3, 4)
    mat_2x6 = flat.view(2, -1)  # -1 自动推导为 6
    show("flat", flat)
    show("flat.reshape(3, 4)", mat_3x4)
    show("flat.view(2, -1) -> (2, 6)", mat_2x6)

    # 2) transpose 与内存连续性（view 踩坑演示）
    t = torch.arange(24, device=device).reshape(2, 3, 4)
    t_transposed = t.transpose(1, 2)  # (2, 3, 4) -> (2, 4, 3)
    show("t.transpose(1, 2) -> (2, 4, 3)", t_transposed)
    print(f"t_transposed.is_contiguous() = {t_transposed.is_contiguous()}")
    try:
        _ = t_transposed.view(2, 12)
    except RuntimeError as exc:
        print(f"[预期报错演示] transpose 后直接 view(2, 12) 失败: {exc}")
    t_reshaped = t_transposed.reshape(2, 12)
    show("改用 t_transposed.reshape(2, 12) 成功", t_reshaped)

    # 3) unsqueeze / squeeze + 广播（对应 02_sentiment_classifier.py）
    emb = torch.ones(2, 3, 4, device=device)  # (B=2, T=3, D=4)
    attention_mask = torch.tensor(
        [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float32, device=device
    )  # (B=2, T=3)
    mask_3d = attention_mask.unsqueeze(-1)  # (B=2, T=3, 1)
    masked_emb = emb * mask_3d  # 广播: (2, 3, 4) * (2, 3, 1) -> (2, 3, 4)
    show("attention_mask (2, 3)", attention_mask)
    show("attention_mask.unsqueeze(-1) -> (2, 3, 1)", mask_3d)
    show("emb * mask_3d 广播结果 (2, 3, 4)", masked_emb)
    show("mask_3d.squeeze(-1) 还原为 (2, 3)", mask_3d.squeeze(-1))

    # 4) keepdim=True 在广播中的决定性作用
    scores = torch.tensor([[1.0, 4.0, 2.0], [10.0, 5.0, 8.0]], device=device)  # (2, 3)
    row_max_keep = scores.max(dim=-1, keepdim=True).values  # (2, 1)
    row_max_drop = scores.max(dim=-1).values  # (2,)
    show("scores - row_max(keepdim=True) 广播成功 (2, 3) - (2, 1)", scores - row_max_keep)
    try:
        _ = scores - row_max_drop
    except RuntimeError as exc:
        print(
            f"[预期报错演示] 漏写 keepdim=True 时 (2, 3) - (2,) 广播失败: {exc}\n"
        )


# ---------------------------------------------------------------------------
# 模块 3：矩阵乘法与张量算子（精准铺垫 01_tensor_exercises.py）
# ---------------------------------------------------------------------------
def demo_section_3(device: torch.device) -> None:
    print_banner("模块 3：矩阵乘法与张量算子 (@/bmm/triu/masked_fill/max/sum/exp)")
    torch.manual_seed(42)

    # 1) 3D 批矩阵乘法：(B, M, K) @ (B, K, N) -> (B, M, N)
    a = torch.randn(2, 3, 4, device=device)
    b = torch.randn(2, 4, 2, device=device)
    out_matmul = a @ b
    out_bmm = torch.bmm(a, b)
    show("a @ b (2, 3, 4) @ (2, 4, 2) -> (2, 3, 2)", out_matmul)
    print(f"a @ b 与 torch.bmm(a, b) 完全一致: {torch.allclose(out_matmul, out_bmm)}\n")

    # 2) 上三角 Causal Mask：torch.triu + masked_fill
    scores = torch.ones(2, 4, 4, device=device)
    causal_mask = torch.triu(
        torch.ones(4, 4, dtype=torch.bool, device=scores.device),
        diagonal=1,  # 严格上三角 (j > i)；注意 diagonal=0 会把主对角线也屏蔽！
    )
    masked_scores = scores.masked_fill(causal_mask, float("-inf"))
    show("causal_mask (diagonal=1, True 表示未来位置)", causal_mask)
    show("masked_scores = scores.masked_fill(causal_mask, -inf)", masked_scores)

    # 3) 数值稳定 Softmax 拆解：max(dim, keepdim) + exp + sum(dim, keepdim)
    logits = torch.tensor(
        [[1000.0, 1001.0, 999.0], [1.0, 2.0, 3.0]],
        dtype=torch.float32,
        device=device,
    )
    naive_exp = torch.exp(logits)
    show("反例：直接 torch.exp(logits) 会因 1000 溢出成 inf", naive_exp)

    max_result = logits.max(dim=-1, keepdim=True)
    show("logits.max(dim=-1, keepdim=True).values (记住要取 .values!)", max_result.values)
    show("logits.max(dim=-1, keepdim=True).indices", max_result.indices)

    shifted = logits - max_result.values
    exp_shifted = torch.exp(shifted)
    denom = exp_shifted.sum(dim=-1, keepdim=True)
    probs = exp_shifted / denom
    show("稳定 Softmax 输出 probs (每行和为 1.0，无 inf/NaN)", probs)
    print(
        f"每行概率和: {probs.sum(dim=-1).tolist()} | "
        f"与 torch.softmax 一致: {torch.allclose(probs, torch.softmax(logits, dim=-1))}\n"
    )


# ---------------------------------------------------------------------------
# 模块 4：自动求导基础（Autograd）
# ---------------------------------------------------------------------------
def demo_section_4(device: torch.device) -> None:
    print_banner("模块 4：自动求导 (requires_grad/backward/.grad/梯度清零/no_grad)")
    torch.manual_seed(42)

    # 模拟单神经元拟合 y = w * x + b，目标值 y_true = 10.0
    w = torch.tensor(2.0, device=device, requires_grad=True)
    b = torch.tensor(1.0, device=device, requires_grad=True)
    x = torch.tensor(3.0, device=device)
    y_true = torch.tensor(10.0, device=device)

    # 第 1 次前向 + 反向
    y_pred = w * x + b  # 2*3 + 1 = 7.0
    loss = (y_pred - y_true) ** 2  # (7 - 10)^2 = 9.0
    loss.backward()
    print(f"Step 1 | y_pred={y_pred.item():.2f}, loss={loss.item():.2f}")
    print(f"Step 1 | 解析解期望: dw=-18.0, db=-6.0")
    print(f"Step 1 | Autograd  : w.grad={w.grad.item():.2f}, b.grad={b.grad.item():.2f}\n")

    # 踩坑演示：不清零梯度直接再次 backward() 会导致梯度累加！
    loss_again = (w * x + b - y_true) ** 2
    loss_again.backward()
    print(
        f"[踩坑演示] 未清零梯度再算一次 backward(): "
        f"w.grad={w.grad.item():.2f} (累加成了 2 倍!), b.grad={b.grad.item():.2f}\n"
    )

    # 正确姿势：先清零 -> 前向 -> 反向 -> 在 torch.no_grad() 下更新参数
    w.grad.zero_()
    b.grad.zero_()
    loss_clean = (w * x + b - y_true) ** 2
    loss_clean.backward()
    lr = 0.05
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
        new_pred = w * x + b
        new_loss = (new_pred - y_true) ** 2
    print(
        f"清零并做 1 步梯度下降 (lr={lr}) 后: "
        f"w={w.item():.2f}, b={b.item():.2f}, "
        f"new_pred={new_pred.item():.2f}, new_loss={new_loss.item():.2f} (从 9.00 显著下降!)"
    )
    print(f"torch.no_grad() 内产出的张量 requires_grad={new_loss.requires_grad}\n")


# ---------------------------------------------------------------------------
# 模块 5：神经网络与数据加载核心 API（精准铺垫 02_sentiment_classifier.py）
# ---------------------------------------------------------------------------
class ToyTextDataset(Dataset[tuple[list[int], int]]):
    def __init__(self, samples: list[tuple[list[int], int]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.samples[idx]


def demo_collate_fn(
    batch: list[tuple[list[int], int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把变长序列动态补齐（Padding）到本 Batch 最大长度，并生成 attention_mask。"""
    pad_id = 0
    seqs, labels = zip(*batch)
    max_len = max(len(s) for s in seqs)
    batch_size = len(seqs)

    input_ids = torch.full((batch_size, max_len), fill_value=pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.float32)
    for i, seq in enumerate(seqs):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, : len(seq)] = 1.0
    targets = torch.tensor(labels, dtype=torch.long)
    return input_ids, attention_mask, targets


class MiniClassifier(nn.Module):
    """与 02_sentiment_classifier.py 同构的迷你版分类器，便于肉眼追踪 Shape。"""

    def __init__(
        self,
        vocab_size: int = 20,
        embed_dim: int = 6,
        hidden_dim: int = 8,
        num_classes: int = 2,
        dropout: float = 0.5,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        verbose: bool = False,
    ) -> torch.Tensor:
        emb = self.embedding(input_ids)  # (B, T, D)
        mask = attention_mask.unsqueeze(-1)  # (B, T, 1)
        summed = (emb * mask).sum(dim=1)  # (B, D)
        lengths = mask.sum(dim=1).clamp(min=1.0)  # (B, 1)
        pooled = summed / lengths  # (B, D)
        logits = self.net(pooled)  # (B, num_classes)
        if verbose:
            print(
                "前向 Shape 流水线:\n"
                f"  input_ids      : {tuple(input_ids.shape)}\n"
                f"  -> embedding   : {tuple(emb.shape)}\n"
                f"  -> mask(unsq)  : {tuple(mask.shape)}\n"
                f"  -> summed      : {tuple(summed.shape)}\n"
                f"  -> lengths     : {tuple(lengths.shape)}\n"
                f"  -> pooled      : {tuple(pooled.shape)}\n"
                f"  -> logits      : {tuple(logits.shape)}\n"
            )
        return logits


def demo_section_5(device: torch.device) -> None:
    print_banner("模块 5：nn.Module / Embedding / Linear / CrossEntropyLoss / DataLoader / train vs eval")
    torch.manual_seed(42)

    # 1) Dataset + DataLoader + collate_fn 动态 Padding
    samples = [
        ([2, 5, 7], 1),        # 长度 3，正向
        ([4, 9], 0),           # 长度 2，负向
        ([2, 6, 8, 11], 1),    # 长度 4，正向
        ([3, 10, 12], 0),      # 长度 3，负向
    ]
    dataset = ToyTextDataset(samples)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=demo_collate_fn)

    first_ids, first_mask, first_targets = next(iter(loader))
    show("Batch 0 - input_ids (动态 Padding 到 T=3)", first_ids)
    show("Batch 0 - attention_mask (1=真词, 0=<pad>)", first_mask)
    show("Batch 0 - targets (类别标签, long)", first_targets)

    # 2) 构建模型、追踪前向 Shape，并执行 3 步标准训练五步曲
    model = MiniClassifier(vocab_size=20, embed_dim=6, hidden_dim=8, num_classes=2, dropout=0.5).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-2)

    model.train()
    first_ids_dev = first_ids.to(device)
    first_mask_dev = first_mask.to(device)
    first_targets_dev = first_targets.to(device)

    for step in range(1, 4):
        optimizer.zero_grad()
        logits = model(first_ids_dev, first_mask_dev, verbose=(step == 1))
        loss = criterion(logits, first_targets_dev)
        loss.backward()
        optimizer.step()
        preds = logits.argmax(dim=-1)
        print(
            f"Train Step {step} | loss={loss.item():.4f} | "
            f"preds={preds.tolist()} vs targets={first_targets_dev.tolist()}"
        )
    print()

    # 3) 对比 model.train() 与 model.eval() + torch.no_grad() 下 Dropout 的行为差异
    model.train()
    out_train_1 = model(first_ids_dev, first_mask_dev)
    out_train_2 = model(first_ids_dev, first_mask_dev)
    print(
        f"model.train() 连续前向两次输出是否相同: "
        f"{torch.equal(out_train_1, out_train_2)} (Dropout 随机丢弃导致不同)"
    )

    model.eval()
    with torch.no_grad():
        out_eval_1 = model(first_ids_dev, first_mask_dev)
        out_eval_2 = model(first_ids_dev, first_mask_dev)
    show("model.eval() + torch.no_grad() 稳定输出 logits", out_eval_1)
    print(
        f"model.eval()  连续前向两次输出是否相同: "
        f"{torch.equal(out_eval_1, out_eval_2)} (关闭 Dropout 后完全确定!)\n"
    )


SECTIONS: dict[str, Callable[[torch.device], None]] = {
    "1": demo_section_1,
    "2": demo_section_2,
    "3": demo_section_3,
    "4": demo_section_4,
    "5": demo_section_5,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 PyTorch 核心 API 分段演示脚本（配套 00_pytorch_basics.md）"
    )
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "5", "all"],
        default="all",
        help="选择运行的模块编号（1~5）或 all（默认运行全部 5 个模块）",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="强制使用 CPU 运行（默认自动检测 CUDA）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    use_cuda = (not args.cpu) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"PyTorch {torch.__version__} | Running basics demo on device: {device}")

    if args.section == "all":
        for sec_id in ("1", "2", "3", "4", "5"):
            SECTIONS[sec_id](device)
    else:
        SECTIONS[args.section](device)

    print("演示完成！建议接下来对照教程去完成 `phase1/01_tensor_exercises.py`。")


if __name__ == "__main__":
    main()

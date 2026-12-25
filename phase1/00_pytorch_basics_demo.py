"""Step 4 配套演示：1:1 对应 `00_pytorch_basics.md` 的 5 个核心模块。

零外部下载，在 GitHub Codespaces (CPU) 和家里 WSL2 RTX 5060 Ti (CUDA) 均可直接运行：
    uv run python phase1/00_pytorch_basics_demo.py --section 1   # 每次只跑 1 个模块
    uv run python phase1/00_pytorch_basics_demo.py               # 全量运行 5 个模块
"""

from __future__ import annotations

import argparse
import io
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def print_banner(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


def show(name: str, t: torch.Tensor) -> None:
    """统一打印张量的元信息（shape / ndim / dtype / device）与紧凑数值。"""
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

    x_float = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    token_ids = torch.full((2, 4), fill_value=0, dtype=torch.long)
    token_ids[0, :3] = torch.tensor([5, 12, 8], dtype=torch.long)
    token_ids[1, :2] = torch.tensor([3, 9], dtype=torch.long)
    valid_mask = token_ids != 0  # 自动生成 torch.bool 掩码

    show("x_float (float32 特征小数)", x_float)
    show("token_ids (long 整数编号，0 表示补位)", token_ids)
    show("valid_mask (bool 开关掩码)", valid_mask)

    rand_3d = torch.randn(2, 3, 4)
    print(
        f"rand_3d 元信息: shape={tuple(rand_3d.shape)}, "
        f"size(0)={rand_3d.size(0)}, ndim={rand_3d.ndim}"
    )
    scalar = torch.tensor(3.14159)
    print(f"标量 Tensor -> Python float: scalar.item() = {scalar.item():.5f}\n")

    # 设备迁移：Tensor.to(device) 返回新张量，不是原地修改
    x_on_device = x_float.to(device)
    same_zeros = torch.zeros_like(x_on_device)
    print(f"x_float.device (原变量)              = {x_float.device}")
    print(f"x_on_device.device (接收返回值后)    = {x_on_device.device}")
    show("torch.zeros_like(x_on_device) (自动继承 shape/dtype/device)", same_zeros)


# ---------------------------------------------------------------------------
# 模块 2：内存步长 stride、形状变换与广播（Broadcasting）
# ---------------------------------------------------------------------------
def demo_section_2(device: torch.device) -> None:
    print_banner("模块 2：stride 步长、reshape/view/unsqueeze/transpose 与广播")
    torch.manual_seed(42)

    # 1) stride（内存步长）：为了“转置大矩阵时不拷贝搬家”，底层只记每维走 1 格跳过几个元素
    mat = torch.arange(6, device=device).reshape(2, 3)
    mat_t = mat.transpose(0, 1)
    print(f"原始 mat (2, 3)  stride={mat.stride()}, is_contiguous={mat.is_contiguous()}")
    print(f"转置 mat_t (3,2) stride={mat_t.stride()}, is_contiguous={mat_t.is_contiguous()}\n")

    # 2) reshape vs view：view 追求零拷贝所以强制要求内存连续；transpose 后不再连续，reshape 会自动兜底
    t = torch.arange(24, device=device).reshape(2, 3, 4)
    t_transposed = t.transpose(1, 2)  # (2, 3, 4) -> (2, 4, 3)
    try:
        _ = t_transposed.view(2, 12)
    except RuntimeError as exc:
        print(f"[预期报错演示] transpose 后内存不连续，直接 view(2, 12) 失败: {exc}")
    show("改用 t_transposed.reshape(2, 12) 自动安全变形", t_transposed.reshape(2, 12))

    # 3) unsqueeze / squeeze + 广播：不想把 (B, T) 的掩码真的复制 D 份浪费显存，补一个长度为 1 的维让 GPU 自动拉伸对齐
    emb = torch.ones(2, 3, 4, device=device)  # (B=2, T=3, D=4)
    attention_mask = torch.tensor(
        [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float32, device=device
    )  # (B=2, T=3)
    mask_3d = attention_mask.unsqueeze(-1)  # (B=2, T=3, 1)
    masked_emb = emb * mask_3d  # 广播: (2, 3, 4) * (2, 3, 1) -> (2, 3, 4)
    show("attention_mask.unsqueeze(-1) -> (2, 3, 1)", mask_3d)
    show("emb * mask_3d 广播结果 (2, 3, 4)", masked_emb)
    show("mask_3d.squeeze(-1) 还原为 (2, 3)", mask_3d.squeeze(-1))

    # 4) 轴归约（dim=-1 压扁最后一维）+ keepdim=True：保留长度为 1 才能和原矩阵对齐相减！
    scores = torch.tensor([[1.0, 4.0, 2.0], [10.0, 5.0, 8.0]], device=device)  # (2, 3)
    row_max_keep = scores.max(dim=-1, keepdim=True).values  # (2, 1)
    row_max_drop = scores.max(dim=-1).values  # (2,)
    show("scores - row_max(keepdim=True) 广播成功 (2, 3) - (2, 1)", scores - row_max_keep)
    try:
        _ = scores - row_max_drop
    except RuntimeError as exc:
        print(f"[预期报错演示] 漏写 keepdim=True 时 (2, 3) - (2,) 广播失败: {exc}\n")


# ---------------------------------------------------------------------------
# 模块 3：矩阵乘法、掩码与 Softmax 算子
# ---------------------------------------------------------------------------
def demo_section_3(device: torch.device) -> None:
    print_banner("模块 3：矩阵乘法 (@/bmm)、上三角掩码 (triu/masked_fill) 与稳定 Softmax")
    torch.manual_seed(42)

    # 1) 3D 批矩阵乘法：用一条 GPU 指令同时算完 B 组矩阵乘法，替代慢吞吞的 Python for 循环
    a = torch.randn(2, 3, 4, device=device)
    b = torch.randn(2, 4, 2, device=device)
    out_matmul = a @ b
    out_bmm = torch.bmm(a, b)
    show("a @ b (2, 3, 4) @ (2, 4, 2) -> (2, 3, 2)", out_matmul)
    print(f"a @ b 与 torch.bmm(a, b) 完全一致: {torch.allclose(out_matmul, out_bmm)}\n")

    # 2) 上三角因果掩码：防止模型并行训练预测当前词时“偷看后面的词”，把未来位置填成 -inf（exp 后变 0）
    scores = torch.ones(2, 4, 4, device=device)
    causal_mask = torch.triu(
        torch.ones(4, 4, dtype=torch.bool, device=scores.device),
        diagonal=1,  # 严格上三角 (j > i)；diagonal=0 会误伤主对角线（连自己都不能看）！
    )
    masked_scores = scores.masked_fill(causal_mask, float("-inf"))
    show("causal_mask (diagonal=1, True 表示不能偷看的未来位置)", causal_mask)
    show("masked_scores = scores.masked_fill(causal_mask, -inf)", masked_scores)

    # 3) 数值稳定 Softmax：直接算 exp(1000) 会炸成 inf，先减去本行最大值让指数最大只有 0，概率一模一样且绝不溢出
    logits = torch.tensor(
        [[1000.0, 1001.0, 999.0], [1.0, 2.0, 3.0]],
        dtype=torch.float32,
        device=device,
    )
    show("反例：直接 torch.exp(logits) 因 1000 太大溢出成 inf", torch.exp(logits))

    max_result = logits.max(dim=-1, keepdim=True)
    show("logits.max(dim=-1, keepdim=True).values (注意取 .values!)", max_result.values)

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
    print_banner("模块 4：自动求导 (requires_grad / backward / .grad / 清零 / no_grad)")
    torch.manual_seed(42)

    w = torch.tensor(2.0, device=device, requires_grad=True)
    b = torch.tensor(1.0, device=device, requires_grad=True)
    x = torch.tensor(3.0, device=device)
    y_true = torch.tensor(10.0, device=device)

    # Loss = 0.5 * (y_pred - y_true)^2（乘 0.5 使导数恰好等于误差 * 传动比）
    y_pred = w * x + b  # 7.0（比 10.0 偏小 -3.0）
    loss = 0.5 * (y_pred - y_true) ** 2  # 4.5
    loss.backward()
    print(f"Step 1 | y_pred={y_pred.item():.2f}, loss={loss.item():.2f}")
    print("Step 1 | 链式法则心算: w.grad = (-3.0)*3.0 = -9.0, b.grad = (-3.0)*1.0 = -3.0")
    print(f"Step 1 | Autograd 实测: w.grad = {w.grad.item():.2f}, b.grad = {b.grad.item():.2f}\n")

    # 踩坑演示：不清零梯度再次 backward() 会累加！
    loss_again = 0.5 * (w * x + b - y_true) ** 2
    loss_again.backward()
    print(
        f"[踩坑演示] 未清零梯度再算一次 backward(): "
        f"w.grad={w.grad.item():.2f} (翻倍累加了!), b.grad={b.grad.item():.2f}\n"
    )

    # 正确姿势：清零 -> 前向 -> 反向 -> torch.no_grad() 下迈一小步
    w.grad.zero_()
    b.grad.zero_()
    (0.5 * (w * x + b - y_true) ** 2).backward()
    lr = 0.1
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
        new_pred = w * x + b
        new_loss = 0.5 * (new_pred - y_true) ** 2
    print(
        f"清零并迈一步(lr={lr})后: w={w.item():.2f}, b={b.item():.2f} -> "
        f"new_pred={new_pred.item():.2f}, new_loss={new_loss.item():.2f} (从 4.50 显著下降!)"
    )
    print(f"torch.no_grad() 内产出的张量 requires_grad={new_loss.requires_grad}\n")


# ---------------------------------------------------------------------------
# 模块 5：神经网络积木（含 LayerNorm）、DataLoader 与 state_dict 保存加载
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
            nn.LayerNorm(embed_dim),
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
        emb = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1)
        summed = (emb * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / lengths
        logits = self.net(pooled)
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
    print_banner("模块 5：LayerNorm / nn.Module / DataLoader / train vs eval / 权重保存加载")
    torch.manual_seed(42)

    # 1) 直观体验 nn.LayerNorm 如何把失控的大数值拉回均值 0、标准差 1
    wild_features = torch.tensor([[1000.0, 2000.0, 3000.0, 4000.0]], device=device)
    layer_norm = nn.LayerNorm(4).to(device)
    normed = layer_norm(wild_features)
    print(f"LayerNorm 前: 数值={wild_features.tolist()}, 均值={wild_features.mean().item():.1f}")
    print(
        f"LayerNorm 后: 数值={[round(v, 3) for v in normed[0].tolist()]}, "
        f"均值={normed.mean().item():.4f}, 标准差={normed.std(unbiased=False).item():.4f}\n"
    )

    # 2) Dataset + DataLoader + collate_fn 动态 Padding
    samples = [
        ([2, 5, 7], 1),
        ([4, 9], 0),
        ([2, 6, 8, 11], 1),
        ([3, 10, 12], 0),
    ]
    loader = DataLoader(ToyTextDataset(samples), batch_size=2, shuffle=False, collate_fn=demo_collate_fn)
    first_ids, first_mask, first_targets = next(iter(loader))
    show("Batch 0 - input_ids (动态 Padding 到 T=3)", first_ids)
    show("Batch 0 - attention_mask (1=真词, 0=补位)", first_mask)

    # 3) 构建模型并跑 3 步标准训练五步曲
    model = MiniClassifier(vocab_size=20, embed_dim=6, hidden_dim=8, num_classes=2, dropout=0.5).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-2)

    ids_dev = first_ids.to(device)
    mask_dev = first_mask.to(device)
    targets_dev = first_targets.to(device)

    model.train()
    for step in range(1, 4):
        optimizer.zero_grad()
        logits = model(ids_dev, mask_dev, verbose=(step == 1))
        loss = criterion(logits, targets_dev)
        loss.backward()
        optimizer.step()
        print(f"Train Step {step} | loss={loss.item():.4f} | preds={logits.argmax(-1).tolist()}")
    print()

    # 4) 对比 model.train() 与 model.eval() + torch.no_grad()
    model.train()
    same_in_train = torch.equal(model(ids_dev, mask_dev), model(ids_dev, mask_dev))
    print(f"model.train() 连续两次输出是否相同: {same_in_train} (Dropout 随机丢弃导致不同)")

    model.eval()
    with torch.no_grad():
        out_before_save = model(ids_dev, mask_dev)
        same_in_eval = torch.equal(out_before_save, model(ids_dev, mask_dev))
    print(f"model.eval()  连续两次输出是否相同: {same_in_eval} (关闭 Dropout 后完全确定!)")

    # 5) state_dict 权重保存与重新加载（用内存缓冲区演示，不在磁盘留垃圾文件）
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)

    reloaded = MiniClassifier(vocab_size=20, embed_dim=6, hidden_dim=8, num_classes=2, dropout=0.5).to(device)
    reloaded.load_state_dict(torch.load(buf, map_location=device, weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        out_after_load = reloaded(ids_dev, mask_dev)
    print(f"重新加载 state_dict 后推理结果是否 100% 一致: {torch.equal(out_before_save, out_after_load)}\n")


SECTIONS: dict[str, Callable[[torch.device], None]] = {
    "1": demo_section_1,
    "2": demo_section_2,
    "3": demo_section_3,
    "4": demo_section_4,
    "5": demo_section_5,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 PyTorch 核心 API 分段演示脚本")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "5", "all"],
        default="all",
        help="选择运行的模块编号（1~5）或 all",
    )
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU 运行")
    args = parser.parse_args()

    device = torch.device("cuda" if (not args.cpu) and torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__} | Running basics demo on device: {device}")

    keys = ("1", "2", "3", "4", "5") if args.section == "all" else (args.section,)
    for sec_id in keys:
        SECTIONS[sec_id](device)
        print(
            f"\n👉 [模块 {sec_id} 看完啦！立刻动手校验] 完成 phase1/01a_micro_drills.py 的 Section {sec_id} 练习并运行：\n"
            f"   uv run python phase1/01a_micro_drills.py --section {sec_id}"
        )


if __name__ == "__main__":
    main()

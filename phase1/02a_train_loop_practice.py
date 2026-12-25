"""Step 7：手写完整 PyTorch 训练循环分步通关练习（5 个关口 + 自动验收）。

为什么需要这一步？
直接读完整成品 `02_sentiment_classifier.py` 容易“看懂了但自己写不出”。
本文件把 PyTorch 训练闭环拆成 5 个独立的 TODO 关口，每完成 1 关运行一次即可自动判题：
    uv run python phase1/02a_train_loop_practice.py

全部 5 关通过后，脚本会自动端到端跑 5 个 Epoch 验收 Loss 是否成功下降！
遇到卡壳时，可随时对照参考答案 `phase1/02_sentiment_classifier.py`。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# 关口 1：自定义 Dataset（告诉 DataLoader 数据总条数与如何按索引取第 idx 条）
# ---------------------------------------------------------------------------
class PracticeDataset(Dataset[tuple[list[int], int]]):
    def __init__(self, samples: list[tuple[list[int], int]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        # TODO 1.1: 返回数据集总样本数
        raise NotImplementedError("请完成关口 1: PracticeDataset.__len__")

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        # TODO 1.2: 返回第 idx 条样本 (token_ids_list, label)
        raise NotImplementedError("请完成关口 1: PracticeDataset.__getitem__")


# ---------------------------------------------------------------------------
# 关口 2：动态 Padding 的 collate_fn
# ---------------------------------------------------------------------------
def practice_collate_fn(
    batch: list[tuple[list[int], int]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将一批变长样本 [(seq, label), ...] 打包成规整张量：
    返回三元组 (input_ids, attention_mask, targets)：
      - input_ids      : shape (B, max_len), dtype=torch.long，空位填 pad_id
      - attention_mask : shape (B, max_len), dtype=torch.float32，真词填 1.0，补位填 0.0
      - targets        : shape (B,),         dtype=torch.long
    """
    # TODO 2: 实现动态 Padding 与 attention_mask 构造
    raise NotImplementedError("请完成关口 2: practice_collate_fn")


# ---------------------------------------------------------------------------
# 关口 3：搭建模型前向传播（Embedding -> Masked Mean Pooling -> LayerNorm/MLP）
# ---------------------------------------------------------------------------
class PracticeClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 16,
        hidden_dim: int = 16,
        num_classes: int = 2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        提示步骤（对照 00_pytorch_basics.md 模块 5）：
        1. emb = self.embedding(input_ids)              # (B, T) -> (B, T, D)
        2. mask = attention_mask.unsqueeze(-1)          # (B, T) -> (B, T, 1)
        3. summed = (emb * mask).sum(dim=1)             # (B, D)
        4. lengths = mask.sum(dim=1).clamp(min=1.0)     # (B, 1)
        5. pooled = summed / lengths                    # (B, D)
        6. 返回 self.net(pooled)                        # (B, num_classes) 原始 logits
        """
        # TODO 3: 实现前向传播
        raise NotImplementedError("请完成关口 3: PracticeClassifier.forward")


# ---------------------------------------------------------------------------
# 关口 4：标准训练循环五步曲（返回本轮平均 train_loss 与 train_acc）
# ---------------------------------------------------------------------------
def practice_train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """要求：
    1. 切到训练模式 `model.train()`；
    2. 遍历 loader 取出 (input_ids, attention_mask, targets) 并迁移到 `device`；
    3. 按顺序执行标准五步曲：
       optimizer.zero_grad() -> model(...) -> criterion(...) -> loss.backward() -> optimizer.step()
    4. 用 `loss.item() * batch_size` 累加总误差，用 `logits.argmax(dim=-1)` 统计答对样本数；
    5. 返回 `(平均 train_loss, 平均 train_acc)`（两个纯 Python float）。
    """
    # TODO 4: 实现单个 Epoch 的训练循环
    raise NotImplementedError("请完成关口 4: practice_train_one_epoch")


# ---------------------------------------------------------------------------
# 关口 5：验证集评估循环（不调参数！返回平均 val_loss 与 val_acc）
# ---------------------------------------------------------------------------
@torch.no_grad()
def practice_evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """要求：
    1. 切到评估模式 `model.eval()`（配合装饰器 @torch.no_grad() 既关 Dropout 又省显存）；
    2. 遍历 loader 算前向 logits 与 loss（绝不调用 backward 或 optimizer.step！）；
    3. 返回 `(平均 val_loss, 平均 val_acc)`。
    """
    # TODO 5: 实现验证评估循环
    raise NotImplementedError("请完成关口 5: practice_evaluate")


# ---------------------------------------------------------------------------
# 自动判题与端到端验收区（无需修改）
# ---------------------------------------------------------------------------
def _make_tiny_data() -> list[tuple[list[int], int]]:
    # 词表规则（清晰可学）：包含 [2, 3, 4] 为正面 (1)，包含 [5, 6, 7] 为负面 (0)
    pos = [([2, 3, 8], 1), ([2, 4], 1), ([3, 4, 8, 9], 1), ([2, 8, 3], 1)] * 8
    neg = [([5, 6, 8], 0), ([5, 7], 0), ([6, 7, 8, 9], 0), ([5, 9, 6], 0)] * 8
    return pos + neg


def _check_gate_1() -> None:
    ds = PracticeDataset([([2, 3], 1), ([5], 0)])
    assert len(ds) == 2, f"len(ds) 应为 2，实际 {len(ds)}"
    assert ds[1] == ([5], 0), f"ds[1] 应为 ([5], 0)，实际 {ds[1]}"


def _check_gate_2() -> None:
    ids, mask, targets = practice_collate_fn([([2, 3, 4], 1), ([5], 0)], pad_id=0)
    assert ids.shape == (2, 3) and ids.dtype == torch.long, f"ids 形状/类型错误: {ids.shape}, {ids.dtype}"
    assert mask.shape == (2, 3) and mask.dtype == torch.float32, f"mask 形状/类型错误: {mask.shape}, {mask.dtype}"
    assert targets.shape == (2,) and targets.dtype == torch.long, f"targets 形状/类型错误: {targets.shape}, {targets.dtype}"
    assert ids[1].tolist() == [5, 0, 0], f"短句补位错误: {ids[1].tolist()}"
    assert mask[1].tolist() == [1.0, 0.0, 0.0], f"attention_mask 标记错误: {mask[1].tolist()}"


def _check_gate_3(device: torch.device) -> None:
    model = PracticeClassifier(vocab_size=12, embed_dim=8, hidden_dim=8).to(device)
    ids = torch.tensor([[2, 3, 0], [5, 0, 0]], dtype=torch.long, device=device)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    logits = model(ids, mask)
    assert logits.shape == (2, 2), f"期望 logits shape (2, 2)，实际 {tuple(logits.shape)}"


def _check_gate_4_and_5(device: torch.device) -> tuple[bool, bool]:
    torch.manual_seed(42)
    samples = _make_tiny_data()
    ds = PracticeDataset(samples)
    loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=practice_collate_fn)
    model = PracticeClassifier(vocab_size=12, embed_dim=16, hidden_dim=16).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2)

    gate4_ok = False
    gate5_ok = False

    try:
        tr_loss_1, tr_acc_1 = practice_train_one_epoch(model, loader, criterion, optimizer, device)
        assert isinstance(tr_loss_1, float) and isinstance(tr_acc_1, float), "需返回两个纯 Python float"
        assert 0.0 <= tr_acc_1 <= 1.0, f"train_acc 应在 [0, 1] 之间，实际 {tr_acc_1}"
        for _ in range(4):
            tr_loss_last, tr_acc_last = practice_train_one_epoch(model, loader, criterion, optimizer, device)
        assert tr_loss_last < tr_loss_1, f"训练 5 轮后 train_loss 未下降 ({tr_loss_1:.4f} -> {tr_loss_last:.4f})"
        print(f"[PASS] 关口 4: practice_train_one_epoch (5 轮后 train_loss {tr_loss_1:.3f} -> {tr_loss_last:.3f}, train_acc={tr_acc_last:.2f})")
        gate4_ok = True
    except NotImplementedError as exc:
        print(f"[TODO] 关口 4: practice_train_one_epoch -> {exc}")
    except Exception as exc:
        print(f"[FAIL] 关口 4: practice_train_one_epoch -> {type(exc).__name__}: {exc}")

    try:
        before_params = [p.detach().clone() for p in model.parameters()]
        val_loss, val_acc = practice_evaluate(model, loader, criterion, device)
        after_params = [p.detach().clone() for p in model.parameters()]
        assert all(torch.equal(a, b) for a, b in zip(before_params, after_params)), (
            "验证阶段绝对不能修改模型参数！"
        )
        assert not model.training, "practice_evaluate 内忘记调用 model.eval()！"
        assert isinstance(val_loss, float) and 0.0 <= val_acc <= 1.0
        print(f"[PASS] 关口 5: practice_evaluate (val_loss={val_loss:.3f}, val_acc={val_acc:.2f})")
        gate5_ok = True
    except NotImplementedError as exc:
        print(f"[TODO] 关口 5: practice_evaluate -> {exc}")
    except Exception as exc:
        print(f"[FAIL] 关口 5: practice_evaluate -> {type(exc).__name__}: {exc}")

    return gate4_ok, gate5_ok


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 1 training loop practice on {device}...\n")

    passed = 0
    for name, fn in [
        ("关口 1: PracticeDataset", _check_gate_1),
        ("关口 2: practice_collate_fn", _check_gate_2),
        ("关口 3: PracticeClassifier.forward", lambda: _check_gate_3(device)),
    ]:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except NotImplementedError as exc:
            print(f"[TODO] {name} -> {exc}")
        except Exception as exc:
            print(f"[FAIL] {name} -> {type(exc).__name__}: {exc}")

    if passed == 3:
        g4, g5 = _check_gate_4_and_5(device)
        passed += int(g4) + int(g5)
    else:
        print("[WAIT] 关口 4 & 5：请先通过关口 1～3 后自动解锁验收！")

    print(f"\n闯关进度：{passed}/5 已通过")
    if passed == 5:
        print("恭喜！你已经能独立手写完整的 PyTorch 训练与验证闭环！")


if __name__ == "__main__":
    main()

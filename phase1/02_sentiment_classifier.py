"""Phase 1 任务 2：纯手写 PyTorch 文本情感分类训练循环。

特点：
- 不依赖高层训练框架，完整展示 Dataset / collate_fn 动态 Padding / DataLoader / 训练五步曲。
- 支持 `--fast-dev-run`：上班在公司 Codespaces (CPU) 几秒内跑通验证逻辑与 Tensor Shape。
- 支持自动检测 CUDA：下班在家里 WSL2 + RTX 5060 Ti 16GB 自动走 GPU 跑完整实验。
- 支持 `--dropout` / `--weight-decay`：方便观察过拟合与正则化消融对比。
- 支持 `--data-jsonl`：可替换为自己的外部 `.jsonl` 数据集（每行 {"text": ..., "label": 0/1}）。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import matplotlib
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# 在无图形界面的 Linux / Codespaces / WSL2 环境下使用非交互后端保存图片
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def build_synthetic_dataset(num_samples: int = 800, seed: int = 42) -> list[dict[str, Any]]:
    """生成可直接运行的轻量情感分类数据集，便于零下载跑通训练闭环。"""
    rng = random.Random(seed)
    pos_adj = [
        "smooth", "fast", "clean", "reliable", "great", "awesome",
        "helpful", "stable", "clear", "brilliant", "impressive", "responsive",
    ]
    neg_adj = [
        "slow", "buggy", "laggy", "terrible", "broken", "confusing",
        "unstable", "crashy", "awful", "noisy", "poor", "frustrating",
    ]
    nouns = [
        "app", "model", "latency", "memory", "experience", "release",
        "interface", "battery", "inference", "update", "workflow", "tool",
    ]
    fillers = [
        "this", "the", "overall", "really", "very", "quite",
        "today", "after update", "on device", "in practice",
    ]

    samples: list[dict[str, Any]] = []
    for _ in range(num_samples):
        label = rng.randint(0, 1)
        words_pool = pos_adj if label == 1 else neg_adj
        # 随机句子长度，刻意制造变长序列以练习 collate_fn 动态 Padding
        n_adj = rng.randint(1, 3)
        chosen_adj = rng.sample(words_pool, k=n_adj)
        chosen_noun = rng.choice(nouns)
        chosen_fillers = rng.sample(fillers, k=rng.randint(1, 3))
        tokens = chosen_fillers + [chosen_noun, "is"] + chosen_adj
        rng.shuffle(tokens)
        # 注入少量标签噪声（约 5%），便于观察长训练下的过拟合现象
        if rng.random() < 0.05:
            label = 1 - label
        samples.append({"text": " ".join(tokens), "label": label})
    return samples


def load_jsonl_dataset(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            records.append({"text": str(item["text"]), "label": int(item["label"])})
    return records


def tokenize(text: str) -> list[str]:
    return text.lower().strip().split()


class Vocab:
    def __init__(self, texts: list[str], min_freq: int = 1) -> None:
        freq: dict[str, int] = {}
        for text in texts:
            for tok in tokenize(text):
                freq[tok] = freq.get(tok, 0) + 1

        self.itos = [PAD_TOKEN, UNK_TOKEN]
        for tok, count in sorted(freq.items()):
            if count >= min_freq:
                self.itos.append(tok)
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOKEN]
        self.unk_id = self.stoi[UNK_TOKEN]

    def encode(self, text: str) -> list[int]:
        ids = [self.stoi.get(tok, self.unk_id) for tok in tokenize(text)]
        return ids if ids else [self.unk_id]

    def __len__(self) -> int:
        return len(self.itos)


class SentimentDataset(Dataset[tuple[list[int], int]]):
    def __init__(self, records: list[dict[str, Any]], vocab: Vocab) -> None:
        self.samples = [(vocab.encode(r["text"]), int(r["label"])) for r in records]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    """动态 Padding：把一个 batch 内变长序列对齐到本 batch 的最大长度，并返回有效位置 mask。"""

    def collate_fn(batch: list[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sequences, labels = zip(*batch)
        max_len = max(len(seq) for seq in sequences)
        batch_size = len(sequences)

        input_ids = torch.full((batch_size, max_len), fill_value=pad_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.float32)

        for i, seq in enumerate(sequences):
            seq_len = len(seq)
            input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :seq_len] = 1.0

        targets = torch.tensor(labels, dtype=torch.long)
        return input_ids, attention_mask, targets

    return collate_fn


class MeanPoolingClassifier(nn.Module):
    """Embedding + Masked Mean Pooling + MLP 文本分类模型。"""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.2,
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

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # input_ids: (B, T), attention_mask: (B, T)
        emb = self.embedding(input_ids)  # (B, T, D)
        mask = attention_mask.unsqueeze(-1)  # (B, T, 1)
        summed = (emb * mask).sum(dim=1)  # (B, D)
        lengths = mask.sum(dim=1).clamp(min=1.0)  # (B, 1)
        pooled = summed / lengths  # (B, D)
        return self.net(pooled)  # (B, num_classes)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for input_ids, attention_mask, targets in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        targets = targets.to(device)

        # 标准训练循环五步曲
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=-1)
        total_correct += (preds == targets).sum().item()
        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for input_ids, attention_mask, targets in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        targets = targets.to(device)

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=-1)
        total_correct += (preds == targets).sum().item()
        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def save_curves(history: dict[str, list[float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Loss Curve")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train Acc")
    ax2.plot(epochs, history["val_acc"], label="Val Acc")
    ax2.set_title("Accuracy Curve")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {output_path}")


@torch.no_grad()
def predict_text(
    model: nn.Module,
    vocab: Vocab,
    text: str,
    device: torch.device,
) -> tuple[str, float]:
    """单条新句子推理（Inference）：锁死权重、关 Dropout、关求导图，输出类别与置信度。"""
    model.eval()
    ids = vocab.encode(text)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)  # (B=1, T)
    attention_mask = torch.ones((1, len(ids)), dtype=torch.float32, device=device)  # (B=1, T)
    logits = model(input_ids, attention_mask)  # (1, 2)
    probs = torch.softmax(logits, dim=-1)[0]  # (2,)
    pred_id = int(probs.argmax().item())
    label_name = "正面(1)" if pred_id == 1 else "负面(0)"
    return label_name, float(probs[pred_id].item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 PyTorch Sentiment Classifier")
    parser.add_argument("--data-jsonl", type=Path, default=None, help="自定义 JSONL 数据集路径")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=32, help="批大小")
    parser.add_argument("--lr", type=float, default=3e-3, help="学习率")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout 比例")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW 权重衰减")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="快速冒烟模式（仅跑 2 个 epoch、少量样本，适合在公司 Codespaces CPU 上秒验代码）",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="保存 Loss/Acc 曲线图路径，例如 outputs/phase1_curves.png",
    )
    parser.add_argument(
        "--save-ckpt",
        type=Path,
        default=None,
        help="保存验证集 val_loss 最低时的最优权重，例如 outputs/best_sentiment.pt",
    )
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="训练完成后额外预测一条你自定义的英文评论",
    )
    parser.add_argument("--swanlab", action="store_true", help="将指标上报到 SwanLab")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 2 if args.fast_dev_run else args.epochs

    if args.data_jsonl is not None:
        records = load_jsonl_dataset(args.data_jsonl)
    else:
        num_samples = 128 if args.fast_dev_run else 800
        records = build_synthetic_dataset(num_samples=num_samples, seed=args.seed)

    rng = random.Random(args.seed)
    rng.shuffle(records)
    split_idx = int(len(records) * 0.8)
    train_records, val_records = records[:split_idx], records[split_idx:]

    vocab = Vocab([r["text"] for r in train_records])
    train_ds = SentimentDataset(train_records, vocab)
    val_ds = SentimentDataset(val_records, vocab)

    collate_fn = make_collate_fn(vocab.pad_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = MeanPoolingClassifier(
        vocab_size=len(vocab),
        dropout=args.dropout,
        pad_id=vocab.pad_id,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    swanlab_run = None
    if args.swanlab:
        import swanlab

        swanlab_run = swanlab.init(
            project="llm-engineer-roadmap-phase1",
            config={
                "epochs": epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "dropout": args.dropout,
                "weight_decay": args.weight_decay,
                "device": device.type,
            },
        )

    print(
        f"Training on {device} | train={len(train_ds)}, val={len(val_ds)}, "
        f"vocab={len(vocab)}, epochs={epochs}, fast_dev_run={args.fast_dev_run}"
    )
    print(
        "指标说明: train_loss/train_acc = 训练集(习题册)误差与答对率 | "
        "val_loss/val_acc = 验证集(模拟考)误差与答对率\n"
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        # 早停/最优权重跟踪：始终记住模拟考 val_loss 最低那一轮的旋钮数值
        is_best = va_loss < best_val_loss
        if is_best:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if swanlab_run is not None:
            swanlab_run.log(
                {
                    "train/loss": tr_loss,
                    "train/acc": tr_acc,
                    "val/loss": va_loss,
                    "val/acc": va_acc,
                },
                step=epoch,
            )

        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0:
            star = " *best*" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} | "
                f"val_loss={va_loss:.4f} val_acc={va_acc:.3f}{star}"
            )

    print(f"\n最优验证集轮次: Epoch {best_epoch:02d} (val_loss={best_val_loss:.4f})")
    if best_state is not None:
        model.load_state_dict(best_state)
        if args.save_ckpt is not None:
            args.save_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, args.save_ckpt)
            print(f"Saved best model checkpoint to {args.save_ckpt}")

    if args.save_plot is not None:
        save_curves(history, args.save_plot)

    # 推理演示：加载最优权重后，拿真实新句子验证模型到底能不能干活
    demo_texts = [
        "this app is really smooth and fast",
        "the update is buggy and very laggy",
        "clean interface and reliable workflow",
    ]
    if args.predict:
        demo_texts.append(args.predict)

    print("\n=== 推理演示（使用最优 Epoch 权重，model.eval() + torch.no_grad()）===")
    for text in demo_texts:
        label_name, confidence = predict_text(model, vocab, text, device)
        print(f"  \"{text}\" -> {label_name} (置信度 {confidence:.1%})")


if __name__ == "__main__":
    main()

"""Step 2 配套热身：7 道 1～3 行 AI 高频 Python 微操练习（1:1 覆盖 5 个小节 + 自动判题）。

学完 `00_python_for_kotlin_devs.md` 的 1 个模块并跑完 `00_python_basics_demo.py --section K` 后，
立刻只校验对应小节，形成“学 1 节 → 练 1 节”闭环：
    uv run python phase1/00_python_drills.py --section 1   # 模块 1：f-string 与 **kwargs
    uv run python phase1/00_python_drills.py --section 2   # 模块 2：zip(*batch) 拆包
    uv run python phase1/00_python_drills.py --section 3   # 模块 3：[:-1]/[1:] 与 0::2/1::2 切片
    uv run python phase1/00_python_drills.py --section 4   # 模块 4：字典/列表推导式 + zip/lambda 排序
    uv run python phase1/00_python_drills.py --section 5   # 模块 5：魔术方法 __len__ / __getitem__
    uv run python phase1/00_python_drills.py               # 一次性校验全部 7 题
"""

from __future__ import annotations

import argparse
from typing import Any


# ---------------------------------------------------------------------------
# Section 1 练习（对应模块 1）：f-string 格式化 + 关键字参数 **kwargs
# ---------------------------------------------------------------------------
def drill_0_format_and_kwargs(step: int, loss: float, **extras: Any) -> str:
    """【痛点】训练日志需要把小数对齐到固定位数，还要灵活接受额外的超参/指标记录。

    给定 `step`（整数）、`loss`（浮点）和任意额外关键字参数 `**extras`：
    返回一个格式化字符串，规则如下：
      - 若 `extras` 为空：返回 `f"step={step} | loss={loss:.4f}"`
      - 若 `extras` 非空：按 key 字母排序拼成 `k=v`，例如 `extras={"lr": 0.001, "acc": 0.9}` 时，
        返回 `"step=1 | loss=0.5000 | acc=0.9, lr=0.001"`
    提示：
      `extra_str = ", ".join(f"{k}={extras[k]}" for k in sorted(extras))`
    """
    raise NotImplementedError("请完成 Section 1 练习: drill_0_format_and_kwargs（参考模块 1）")


# ---------------------------------------------------------------------------
# Section 2 练习（对应模块 2）：拆开按行打包的 Batch (zip(*batch))
# ---------------------------------------------------------------------------
def drill_3_unpack_batch(batch: list[tuple[list[int], int]]) -> tuple[list[list[int]], list[int]]:
    """给定类似 DataLoader 传入的 batch = [([2, 5], 1), ([4, 9, 1], 0)]，
    将其拆分成两个普通 Python list 返回：(所有词序列列表, 所有标签列表)。

    提示：先用 `seqs, labels = zip(*batch)` 拆成两个元组，再用 `list(...)` 转成 list！
    """
    raise NotImplementedError("请完成 Section 2 练习: drill_3_unpack_batch（参考模块 2）")


# ---------------------------------------------------------------------------
# Section 3 练习（对应模块 3 切片）：GPT 错位切分 & RoPE 奇偶位拆分
# ---------------------------------------------------------------------------
def drill_1_shift_next_token(token_ids: list[int]) -> tuple[list[int], list[int]]:
    """给定一段 Token ID 列表（长度至少为 2），返回二元组 (inputs, targets)：
    - inputs  : 去掉最后一个元素（作为模型输入）
    - targets : 去掉第一个元素（作为每个位置预测的“下一个词”答案）

    示例：[10, 20, 30, 40] -> ([10, 20, 30], [20, 30, 40])
    提示：用切片 `[:-1]` 和 `[1:]`，只需 1 行！
    """
    raise NotImplementedError("请完成 Section 3a 练习: drill_1_shift_next_token（参考模块 3）")


def drill_2_split_even_odd(vec: list[float]) -> tuple[list[float], list[float]]:
    """给定长度为偶数的列表，返回 (偶数下标元素列表, 奇数下标元素列表)。

    示例：[0.0, 1.0, 2.0, 3.0, 4.0, 5.0] -> ([0.0, 2.0, 4.0], [1.0, 3.0, 5.0])
    提示：用步长切片 `[0::2]` 和 `[1::2]`，只需 1 行！
    """
    raise NotImplementedError("请完成 Section 3b 练习: drill_2_split_even_odd（参考模块 3）")


# ---------------------------------------------------------------------------
# Section 4 练习（对应模块 4）：字典推导式建词表 & zip + lambda 排序
# ---------------------------------------------------------------------------
def drill_4_encode_words(vocab_list: list[str], sentence: list[str], unk_id: int = 1) -> list[int]:
    """给定词表列表 vocab_list（下标即 ID）和一句分词后的词列表 sentence：
    1. 用字典推导式 + enumerate 构建 `stoi = {word: idx for idx, word in enumerate(vocab_list)}`；
    2. 用列表推导式 + `stoi.get(w, unk_id)` 把 sentence 编码成整数 ID 列表返回（生僻词回退到 unk_id）。
    """
    raise NotImplementedError("请完成 Section 4a 练习: drill_4_encode_words（参考模块 2 & 4）")


def drill_5_top_k_words(words: list[str], probs: list[float], k: int) -> list[str]:
    """给定候选词列表 words 和对应的概率列表 probs，按概率从大到小排序，
    返回前 k 个词（纯词名列表）。

    提示：
    1. 用 `zip(words, probs)` 配对成 `(word, prob)`；
    2. 用 `sorted(..., key=lambda item: item[1], reverse=True)` 降序排；
    3. 取前 `[:k]` 项并用列表推导式只取出词名 `w`。
    """
    raise NotImplementedError("请完成 Section 4b 练习: drill_5_top_k_words（参考模块 4）")


# ---------------------------------------------------------------------------
# Section 5 练习（对应模块 5 魔术方法 __len__ / __getitem__）：极简 Dataset 外壳
# ---------------------------------------------------------------------------
class DrillMiniDataset:
    """实现两个魔术方法，让这个类像 PyTorch Dataset 一样支持 `len(ds)` 和 `ds[idx]`。"""

    def __init__(self, items: list[str]) -> None:
        self.items = items

    def __len__(self) -> int:
        # TODO: 返回 self.items 的长度
        raise NotImplementedError("请完成 Section 5 练习: DrillMiniDataset.__len__（参考模块 5）")

    def __getitem__(self, idx: int) -> str:
        # TODO: 返回第 idx 个元素
        raise NotImplementedError("请完成 Section 5 练习: DrillMiniDataset.__getitem__（参考模块 5）")


# ---------------------------------------------------------------------------
# 自动判题区（无需修改）
# ---------------------------------------------------------------------------
def _check_0() -> None:
    s1 = drill_0_format_and_kwargs(1, 0.5)
    assert s1 == "step=1 | loss=0.5000", f"无额外参数时输出错误：{s1!r}"
    s2 = drill_0_format_and_kwargs(10, 0.12345, lr=0.001, acc=0.9)
    assert s2 == "step=10 | loss=0.1235 | acc=0.9, lr=0.001", f"带 **kwargs 时输出错误：{s2!r}"


def _check_1() -> None:
    x, y = drill_1_shift_next_token([10, 20, 30, 40])
    assert x == [10, 20, 30], f"inputs 期望 [10, 20, 30]，实际 {x}"
    assert y == [20, 30, 40], f"targets 期望 [20, 30, 40]，实际 {y}"


def _check_2() -> None:
    even, odd = drill_2_split_even_odd([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    assert even == [0.0, 2.0, 4.0], f"偶数位期望 [0.0, 2.0, 4.0]，实际 {even}"
    assert odd == [1.0, 3.0, 5.0], f"奇数位期望 [1.0, 3.0, 5.0]，实际 {odd}"


def _check_3() -> None:
    batch = [([2, 5], 1), ([4, 9, 1], 0), ([7], 1)]
    seqs, labels = drill_3_unpack_batch(batch)
    assert isinstance(seqs, list) and isinstance(labels, list), "返回值需要转为普通 list"
    assert seqs == [[2, 5], [4, 9, 1], [7]], f"seqs 实际 {seqs}"
    assert labels == [1, 0, 1], f"labels 实际 {labels}"


def _check_4() -> None:
    vocab = ["<pad>", "<unk>", "fast", "app"]
    ids = drill_4_encode_words(vocab, ["fast", "oov_word", "app"], unk_id=1)
    assert ids == [2, 1, 3], f"期望 [2, 1, 3]，实际 {ids}"


def _check_5() -> None:
    top2 = drill_5_top_k_words(["香蕉", "流畅", "卡顿", "稳定"], [0.02, 0.70, 0.08, 0.20], k=2)
    assert top2 == ["流畅", "稳定"], f"期望 ['流畅', '稳定']，实际 {top2}"


def _check_6() -> None:
    ds = DrillMiniDataset(["a", "b", "c"])
    assert len(ds) == 3, f"len(ds) 期望 3，实际 {len(ds)}"
    assert ds[0] == "a" and ds[-1] == "c", f"索引取值错误: ds[0]={ds[0]}, ds[-1]={ds[-1]}"


SECTION_CHECKS: dict[str, list[tuple[str, Any]]] = {
    "1": [("Section 1: drill_0_format_and_kwargs (f-string + **kwargs)", _check_0)],
    "2": [("Section 2: drill_3_unpack_batch (zip(*batch) 拆包)", _check_3)],
    "3": [
        ("Section 3a: drill_1_shift_next_token (切片 [:-1] / [1:])", _check_1),
        ("Section 3b: drill_2_split_even_odd (步长切片 0::2 / 1::2)", _check_2),
    ],
    "4": [
        ("Section 4a: drill_4_encode_words (字典/列表推导式 + dict.get)", _check_4),
        ("Section 4b: drill_5_top_k_words (zip + lambda 排序)", _check_5),
    ],
    "5": [("Section 5: DrillMiniDataset (__len__ / __getitem__)", _check_6)],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Step 2：AI 核心 Python 逐节练习校验器")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "5", "all"],
        default="all",
        help="只校验指定小节（1~5）或全部（all）",
    )
    args = parser.parse_args()

    keys = ("1", "2", "3", "4", "5") if args.section == "all" else (args.section,)
    drills = [item for k in keys for item in SECTION_CHECKS[k]]

    print(f"Running Phase 1 Python micro-drills (--section {args.section})...\n")
    passed = 0
    for name, fn in drills:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except NotImplementedError as exc:
            print(f"[TODO] {name} -> {exc}")
        except Exception as exc:
            print(f"[FAIL] {name} -> {type(exc).__name__}: {exc}")

    print(f"\nPython 热身进度：{passed}/{len(drills)} 已通过")
    if passed == len(drills) and args.section == "all":
        print("恭喜通关全部 Python 微操！下一步请进入 Step 3：`00_data_and_math_demo.py`。")


if __name__ == "__main__":
    main()

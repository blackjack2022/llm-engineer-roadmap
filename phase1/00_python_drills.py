"""Step 2 配套热身：6 道 1～3 行 AI 高频 Python 微操练习（纯标准库 + 自动判题）。

先读 `phase1/00_python_for_kotlin_devs.md` 并跑完 `phase1/00_python_basics_demo.py`，
再回来把下面 6 个 `TODO` 补齐（每题只需要 1～3 行代码！），目标 `6/6 已通过`：
    uv run python phase1/00_python_drills.py
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# 微操 1（对应模块 3 切片）：GPT 训练数据的错位切分
# ---------------------------------------------------------------------------
def drill_1_shift_next_token(token_ids: list[int]) -> tuple[list[int], list[int]]:
    """给定一段 Token ID 列表（长度至少为 2），返回二元组 (inputs, targets)：
    - inputs  : 去掉最后一个元素（作为模型输入）
    - targets : 去掉第一个元素（作为每个位置预测的“下一个词”答案）

    示例：[10, 20, 30, 40] -> ([10, 20, 30], [20, 30, 40])
    提示：用切片 `[:-1]` 和 `[1:]`，只需 1 行！
    """
    raise NotImplementedError("请完成 Python 微操 1（参考 00_python_for_kotlin_devs.md 模块 3）")


# ---------------------------------------------------------------------------
# 微操 2（对应模块 3 步长切片）：RoPE 奇偶下标拆分
# ---------------------------------------------------------------------------
def drill_2_split_even_odd(vec: list[float]) -> tuple[list[float], list[float]]:
    """给定长度为偶数的列表，返回 (偶数下标元素列表, 奇数下标元素列表)。

    示例：[0.0, 1.0, 2.0, 3.0, 4.0, 5.0] -> ([0.0, 2.0, 4.0], [1.0, 3.0, 5.0])
    提示：用步长切片 `[0::2]` 和 `[1::2]`，只需 1 行！
    """
    raise NotImplementedError("请完成 Python 微操 2（参考 00_python_for_kotlin_devs.md 模块 3）")


# ---------------------------------------------------------------------------
# 微操 3（对应模块 2 zip(*batch)）：拆开按行打包的 Batch
# ---------------------------------------------------------------------------
def drill_3_unpack_batch(batch: list[tuple[list[int], int]]) -> tuple[list[list[int]], list[int]]:
    """给定类似 DataLoader 传入的 batch = [([2, 5], 1), ([4, 9, 1], 0)]，
    将其拆分成两个普通 Python list 返回：(所有词序列列表, 所有标签列表)。

    提示：先用 `seqs, labels = zip(*batch)` 拆成两个元组，再用 `list(...)` 转成 list！
    """
    raise NotImplementedError("请完成 Python 微操 3（参考 00_python_for_kotlin_devs.md 模块 2）")


# ---------------------------------------------------------------------------
# 微操 4（对应模块 4 字典推导式 + enumerate + dict.get）：1 行建词表并编码
# ---------------------------------------------------------------------------
def drill_4_encode_words(vocab_list: list[str], sentence: list[str], unk_id: int = 1) -> list[int]:
    """给定词表列表 vocab_list（下标即 ID）和一句分词后的词列表 sentence：
    1. 用字典推导式 + enumerate 构建 `stoi = {word: idx for idx, word in enumerate(vocab_list)}`；
    2. 用列表推导式 + `stoi.get(w, unk_id)` 把 sentence 编码成整数 ID 列表返回（生僻词回退到 unk_id）。
    """
    raise NotImplementedError("请完成 Python 微操 4（参考 00_python_for_kotlin_devs.md 模块 2 & 4）")


# ---------------------------------------------------------------------------
# 微操 5（对应模块 4 lambda + sorted + zip）：选出概率最高的 Top-K 候选词
# ---------------------------------------------------------------------------
def drill_5_top_k_words(words: list[str], probs: list[float], k: int) -> list[str]:
    """给定候选词列表 words 和对应的概率列表 probs，按概率从大到小排序，
    返回前 k 个词（纯词名列表）。

    提示：
    1. 用 `zip(words, probs)` 配对成 `(word, prob)`；
    2. 用 `sorted(..., key=lambda item: item[1], reverse=True)` 降序排；
    3. 取前 `[:k]` 项并用列表推导式只取出词名 `w`。
    """
    raise NotImplementedError("请完成 Python 微操 5（参考 00_python_for_kotlin_devs.md 模块 4）")


# ---------------------------------------------------------------------------
# 微操 6（对应模块 5 魔术方法 __len__ / __getitem__）：手写极简 Dataset 外壳
# ---------------------------------------------------------------------------
class DrillMiniDataset:
    """实现两个魔术方法，让这个类像 PyTorch Dataset 一样支持 `len(ds)` 和 `ds[idx]`。"""

    def __init__(self, items: list[str]) -> None:
        self.items = items

    def __len__(self) -> int:
        # TODO: 返回 self.items 的长度
        raise NotImplementedError("请完成 Python 微操 6: __len__（参考模块 5）")

    def __getitem__(self, idx: int) -> str:
        # TODO: 返回第 idx 个元素
        raise NotImplementedError("请完成 Python 微操 6: __getitem__（参考模块 5）")


# ---------------------------------------------------------------------------
# 自动判题区（无需修改）
# ---------------------------------------------------------------------------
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


def main() -> None:
    print("Running Phase 1 Python micro-drills...\n")
    drills = [
        ("Python 微操 1: drill_1_shift_next_token (切片 [:-1] / [1:])", _check_1),
        ("Python 微操 2: drill_2_split_even_odd (步长切片 0::2 / 1::2)", _check_2),
        ("Python 微操 3: drill_3_unpack_batch (zip(*batch) 拆包)", _check_3),
        ("Python 微操 4: drill_4_encode_words (字典/列表推导式 + dict.get)", _check_4),
        ("Python 微操 5: drill_5_top_k_words (zip + lambda 排序)", _check_5),
        ("Python 微操 6: DrillMiniDataset (__len__ / __getitem__)", _check_6),
    ]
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
    if passed == len(drills):
        print("恭喜通关全部 Python 微操！接下来跑 `00_data_and_math_demo.py` 和 PyTorch 代码会顺畅很多！")


if __name__ == "__main__":
    main()

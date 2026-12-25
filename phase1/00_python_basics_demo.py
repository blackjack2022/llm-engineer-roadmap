"""Step 2 配套演示：面向 Kotlin / Android 工程师的 AI 核心 Python 语法分段演示。

特点：仅使用 Python 标准库（零第三方依赖），在 Codespaces 和家里 WSL2 上秒跑：
    uv run python phase1/00_python_basics_demo.py --section 1   # 语法外壳 / f-string / 关键字参数
    uv run python phase1/00_python_basics_demo.py --section 2   # 四大容器 / 拆包 / zip(*batch) 揭秘
    uv run python phase1/00_python_basics_demo.py --section 3   # 切片 [:-1] [1:] [0::2] 与方括号重载
    uv run python phase1/00_python_basics_demo.py --section 4   # 推导式 / enumerate / zip / lambda
    uv run python phase1/00_python_basics_demo.py --section 5   # 魔术方法 / dataclass / with / 4 大踩坑
"""

from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable


def print_banner(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


# ---------------------------------------------------------------------------
# 模块 1：语法外壳、f-string、默认/关键字参数与 **kwargs
# ---------------------------------------------------------------------------
def demo_section_1() -> None:
    print_banner("模块 1：f-string 格式化、关键字参数与 **kwargs")

    # 1) f-string：比 Kotlin 字符串模板多出便捷的对齐与小数位格式控制
    loss = 0.34567
    acc = 0.9234
    print(f"保留 4 位小数与百分比: train_loss={loss:.4f} | train_acc={acc:.1%}")
    print(f"表格右对齐示例      : {'step':>6s} | {'loss':>8s}")
    print(f"表格右对齐示例      : {12:6d} | {loss:8.4f}\n")

    # 2) 默认参数 + 关键字参数 + **kwargs（收集额外命名参数成字典）
    def train_config(lr: float = 3e-3, epochs: int = 10, **extras: object) -> None:
        print(f"lr={lr}, epochs={epochs}, 额外配置 extras={extras}")

    train_config(epochs=20, lr=1e-4, dropout=0.2, use_gpu=True)

    # 3) 占位变量 _（只关心循环次数，不污染命名空间）
    ticks = ["tick" for _ in range(3)]
    print(f"占位变量 _ 循环 3 次: {ticks}")


# ---------------------------------------------------------------------------
# 模块 2：四大容器、单元素元组、dict.get、set 交并集与 zip(*batch)
# ---------------------------------------------------------------------------
def demo_section_2() -> None:
    print_banner("模块 2：四大容器、安全查表 dict.get 与 zip(*batch) 彻底拆解")

    # 1) 单元素元组必须有逗号（解释为什么 1D Tensor 的 shape 打印成 (64,)）
    not_a_tuple = (64)
    is_a_tuple = (64,)
    print(f"(64)  的类型是 {type(not_a_tuple).__name__}，而 (64,) 的类型是 {type(is_a_tuple).__name__}\n")

    # 2) dict.get() 安全查词表（类似 Kotlin map[key] ?: default，防 KeyError 崩溃）
    vocab = {"<pad>": 0, "<unk>": 1, "fast": 2, "buggy": 3}
    print(f"查已有的词 'fast'    -> {vocab.get('fast', 1)}")
    print(f"查生僻词   'unknown' -> {vocab.get('unknown', 1)} (安全回退到 <unk>=1，不崩溃)\n")

    # 3) set 集合去重与交/并集（Phase 3 Jaccard 模糊去重的核心工具）
    ngrams_a = {"确认支", "认支付"}
    ngrams_b = {"确认支", "认支付", "支付！"}
    inter = ngrams_a & ngrams_b  # 交集
    union = ngrams_a | ngrams_b  # 并集
    print(f"集合交集 (&)={inter}, 并集 (|)={union}, Jaccard={len(inter) / len(union):.3f}\n")

    # 4) 彻底看懂 zip(*batch)（把“按样本行存”一键转置成“按列分开”）
    batch = [
        ([2, 5, 7], 1),  # 样本 0：(词序列, 标签)
        ([4, 9], 0),     # 样本 1：(词序列, 标签)
        ([2, 6], 1),     # 样本 2：(词序列, 标签)
    ]
    seqs, labels = zip(*batch)
    print(f"原始 batch (按行装): {batch}")
    print(f"zip(*batch) 拆出 seqs  : {seqs}")
    print(f"zip(*batch) 拆出 labels: {labels}")


# ---------------------------------------------------------------------------
# 模块 3：切片 [:-1] / [1:] / [0::2] 与方括号 __getitem__ 重载揭秘
# ---------------------------------------------------------------------------
def demo_section_3() -> None:
    print_banner("模块 3：切片魔法 (GPT 错位 / RoPE 奇偶位) 与方括号重载揭秘")

    # 1) 负下标与左闭右开切片
    tokens = ["我", "爱", "写", "代", "码"]
    print(f"原始序列 tokens      : {tokens}")
    print(f"倒数第 1 个 tokens[-1]: {tokens[-1]}")
    print(f"去掉最后 tokens[:-1] : {tokens[:-1]}  <-- GPT 训练时的输入 x")
    print(f"去掉开头 tokens[1:]  : {tokens[1:]}  <-- GPT 训练时的目标答案 y（右移 1 格！）")
    print(f"偶数下标 tokens[0::2]: {tokens[0::2]}        <-- Phase 2 RoPE 配对的前半组")
    print(f"奇数下标 tokens[1::2]: {tokens[1::2]}              <-- Phase 2 RoPE 配对的后半组\n")

    # 2) 用 15 行纯 Python 揭秘 Pandas df[["id", "text"]] 为何能跑通：
    #    原理就是重载了 __getitem__（1:1 对应 Kotlin 的 operator fun get）！
    class MiniTable:
        def __init__(self, columns: dict[str, list[object]]) -> None:
            self._cols = columns

        def __getitem__(self, key: str | list[str]) -> object:
            # 传单个字符串 -> 取单列；传字符串列表 -> 挑出多列组成子字典！
            if isinstance(key, list):
                return {col: self._cols[col] for col in key}
            return self._cols[key]

    df = MiniTable({"id": [1, 2], "text": ["fast", "laggy"], "label": [1, 0]})
    print(f'单层括号 df["text"]          -> {df["text"]}  (单列)')
    print(f'双层括号 df[["id", "label"]] -> {df[["id", "label"]]}  (子表，本质是传了列表给 __getitem__)')


# ---------------------------------------------------------------------------
# 模块 4：推导式、enumerate、zip 与 lambda
# ---------------------------------------------------------------------------
def demo_section_4() -> None:
    print_banner("模块 4：列表/字典推导式、enumerate、zip 与 lambda")

    # 1) 列表推导式 vs Kotlin .filter { }.map { }
    nums = [-2, 0, 3, 5, -1]
    pos_squares = [x * x for x in nums if x > 0]
    print(f"过滤正数再平方 [x*x for x in nums if x > 0]: {pos_squares}")

    # 2) enumerate + 字典推导式：1 行建词表 stoi / itos
    chars = ["<pad>", "快", "慢"]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    print(f"词→ID 词表 stoi: {stoi}")
    print(f"ID→词 词表 itos: {itos}\n")

    # 3) zip 并排遍历 + lambda 自定义排序键
    words = ["流畅", "卡顿", "界面"]
    probs = [0.72, 0.08, 0.20]
    pairs = list(zip(words, probs))
    # 按概率从大到小排（key=lambda item: item[1] 告诉 sorted 按元组的第 1 项排）
    ranked = sorted(pairs, key=lambda item: item[1], reverse=True)
    print(f"zip 配对后按概率降序排列: {ranked}")


# ---------------------------------------------------------------------------
# 模块 5：魔术方法 __call__、@dataclass、with、装饰器与 Kotlin 工程师 4 大踩坑
# ---------------------------------------------------------------------------
@dataclass
class MiniConfig:
    """@dataclass 对应 Kotlin 的 data class：自动生成构造函数、打印和相等比较。"""

    vocab_size: int = 100
    d_model: int = 64
    n_heads: int = 4


class FakeModule:
    """演示 PyTorch nn.Module 为什么写 model(x) 就能自动调用 forward(x)。"""

    def __init__(self, scale: float) -> None:
        self.scale = scale

    def forward(self, x: float) -> float:
        return x * self.scale

    def __call__(self, x: float) -> float:
        # 1:1 对应 Kotlin 的 operator fun invoke(x)
        print("  [__call__ 拦截入口] 框架可在此自动做前置检查，再转调 forward()")
        return self.forward(x)


def demo_section_5() -> None:
    print_banner("模块 5：__call__、@dataclass、with 上下文与 Kotlin 转 Python 4 大踩坑")

    # 1) @dataclass
    cfg = MiniConfig(vocab_size=256, d_model=128)
    print(f"@dataclass 自动可读打印: {cfg}")

    # 2) __call__ 让对象可以像函数一样被调用
    model = FakeModule(scale=2.0)
    print(f"调用 model(5.0) 的结果: {model(5.0)}\n")

    # 3) with 上下文管理器（模拟 torch.no_grad()：离开缩进块自动恢复原状态！）
    grad_enabled = True

    @contextmanager
    def fake_no_grad():
        nonlocal grad_enabled
        prev = grad_enabled
        grad_enabled = False
        try:
            yield
        finally:
            grad_enabled = prev

    print(f"进入 with 前 grad_enabled = {grad_enabled}")
    with fake_no_grad():
        print(f"在   with 内 grad_enabled = {grad_enabled}")
    print(f"离开 with 后 grad_enabled = {grad_enabled} (自动复原！)\n")

    # 4) 踩坑演示 A：整数除法 / vs //（和 Kotlin/Java 完全相反！）
    print(f"[踩坑 A] 5 / 2 = {5 / 2} (类型 {type(5 / 2).__name__}) | 整除必须写 5 // 2 = {5 // 2}")

    # 5) 踩坑演示 B：赋值是引用共享，不是拷贝
    a = [[1, 2], [3, 4]]
    b = a                  # 只是多了一个指针指向同一个列表！
    c = copy.deepcopy(a)   # 真正独立的深拷贝
    b[0][0] = 999
    print(f"[踩坑 B] 改 b[0][0]=999 后，原列表 a[0][0]={a[0][0]} (被连累改坏！), 深拷贝 c[0][0]={c[0][0]}")

    # 6) 踩坑演示 C：可变默认参数污染 vs None 正确写法
    def bad_append(x: int, buf: list[int] = []) -> list[int]:  # noqa: B006
        buf.append(x)
        return buf

    def good_append(x: int, buf: list[int] | None = None) -> list[int]:
        if buf is None:
            buf = []
        buf.append(x)
        return buf

    print(f"[踩坑 C] 错误默认参数 [] 连调两次: {bad_append(1)} -> {bad_append(2)} (竟然串数据了！)")
    print(f"[正确写法] 默认 None 连调两次    : {good_append(1)} -> {good_append(2)}")


SECTIONS: dict[str, Callable[[], None]] = {
    "1": demo_section_1,
    "2": demo_section_2,
    "3": demo_section_3,
    "4": demo_section_4,
    "5": demo_section_5,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Step 2：面向 Kotlin 工程师的 AI 核心 Python 演示")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "5", "all"],
        default="all",
        help="选择运行的模块编号（1~5）或 all",
    )
    args = parser.parse_args()
    keys = ("1", "2", "3", "4", "5") if args.section == "all" else (args.section,)
    for sec_id in keys:
        SECTIONS[sec_id]()
        print(
            f"\n👉 [模块 {sec_id} 看完啦！立刻动手校验] 完成 phase1/00_python_drills.py 的 Section {sec_id} 练习并运行：\n"
            f"   uv run python phase1/00_python_drills.py --section {sec_id}"
        )


if __name__ == "__main__":
    main()

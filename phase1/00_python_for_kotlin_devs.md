# Step 2：面向 Kotlin / Android 工程师的 AI 核心 Python 速成指南

> **为什么专门补这一章？**
> 你已经有多年的 Kotlin / Android 工程功底，**完全不需要**花两周从头啃厚厚的通用 Python 语法书（网页爬虫、GUI、传统后端那些在 AI 里根本用不上）。
>
> 但你在看教程代码时，一定会频繁撞见一些 Python “独门简写”——比如 `arr[0, 0]`、`df[["id", "text"]]`、`seqs, labels = zip(*batch)`、`x[..., 0::2]`、`with torch.no_grad():`、`model(x)`。如果看不懂这些语法外壳，很容易把“Python 写法不熟”误以为“AI 算法太难”。
>
> 本文把整个 **Phase 1 ～ Phase 5** 仓库里真正会用到的 Python 语法浓缩成 **5 大模块**，每一条都用 **“痛点 → Kotlin 1:1 翻译 → 底层本质 → 高频踩坑”** 讲透，30 分钟彻底扫清语言障碍！
>
> **推荐学法（读一章、跑一章，纯标准库零依赖，直接能跑）**：
> ```bash
> uv run python phase1/00_python_basics_demo.py --section 1   # 依次跑 1 ~ 5
> uv run python phase1/00_python_drills.py                   # 做完 6 道 1~3 行热身微操再往下走
> ```

---

## 全局地图：5 大模块解决什么阅读障碍？

| 模块 | 核心内容 | 你在教程里撞见的“怪写法”举例 | 对应演示命令 |
| :--- | :--- | :--- | :--- |
| **模块 1** | 语法外壳、类型标注、关键字参数、`f-string` | `from __future__ import annotations`、`f"{loss:.4f}"`、`if __name__ == "__main__":` | `--section 1` |
| **模块 2** | 四大容器、元组拆包与 `zip(*batch)` | `seqs, labels = zip(*batch)`、`(1,)`、`d.get(k, 0)`、`set_a & set_b` | `--section 2` |
| **模块 3** | 切片、多维索引 `...` 与方括号重载 | `seq[:-1]`、`x[..., 0::2]`、`arr[:, 0]`、`df[["id", "text"]]` | `--section 3` |
| **模块 4** | 推导式、`enumerate`、`zip` 与 `lambda` | `{ch: i for i, ch in enumerate(chars)}`、`df.map(lambda s: ...)` | `--section 4` |
| **模块 5** | 类、魔术方法、`@dataclass`、`with`、装饰器与 4 大坑 | `def __getitem__`、`model(x)`、`@torch.no_grad()`、`5 / 2` vs `5 // 2` | `--section 5` |

---

## 模块 1：Python 语法外壳与函数写法

> 运行本节演示：`uv run python phase1/00_python_basics_demo.py --section 1`  
> 本节立刻动手校验：`uv run python phase1/00_python_drills.py --section 1`

### 1.1 最基础的 Kotlin → Python 速查对照

| 概念 | Kotlin 写法 | Python 写法 | 一句话说明 |
| :--- | :--- | :--- | :--- |
| 代码块 | `{ ... }` 花括号 | 冒号 `:` + **4 空格缩进** | 缩进即作用域，对齐必须严格一致 |
| 变量声明 | `val x = 10` / `var y = 1.0` | `x = 10` / `y = 1.0` | 动态类型，无需写 `val`/`var` |
| 布尔与空值 | `true` / `false` / `null` | **`True`** / **`False`** / **`None`** | 首字母必须大写！判空写 `if x is None:` |
| 逻辑运算符 | `&&` / `||` / `!` | **`and`** / **`or`** / **`not`** | 直接写英文单词 |
| 字符串拼接 | `"loss = $loss"` | **`f"loss = {loss:.4f}"`** | 前面加 `f` 叫 **f-string**；`:.4f` 表示保留 4 位小数，`:.1%` 表示转百分比 |
| 占位变量 | `repeat(5) { ... }` | `for _ in range(5):` | `_` 表示“只关心循环次数，不用这个变量” |

### 1.2 为什么脚本里常看到类型标注和 `from __future__ import annotations`？
- **原始痛点**：Python 默认不写类型，函数一长根本看不出参数是 `Tensor` 还是 `list`。
- **解法（类型标注 Type Hints）**：
  ```python
  def train_step(x: list[int], lr: float = 1e-3, name: str | None = None) -> tuple[float, float]:
      ...
  ```
  - 这和 Kotlin 极像（`参数名: 类型 = 默认值`、`-> 返回类型`、`str | None` 类似 `String?`）。
  - **关键区别**：Python 运行时**默认不会强制做类型编译拦截**，类型标注主要是给 IDE 自动补全和给人看的“文档契约”。
  - **文件顶部的 `from __future__ import annotations`**：纯粹是为了兼容老版本 Python 解析新式类型标注（如 `list[int]`、`str | None`）不报错，当成固定样板行即可。

### 1.3 关键字参数与不定长参数（`*args` / `**kwargs`）
```python
# 1) 关键字参数（和 Kotlin 命名参数一模一样，不靠位置死记参数顺序！）
torch.zeros(2, 3, dtype=torch.float32)

# 2) 不定长参数：*args 收集多余的位置参数成元组，**kwargs 收集多余的“名字=值”成字典
def log_metrics(step: int, **kwargs) -> None:
    print(f"step={step}, extras={kwargs}")

log_metrics(1, train_loss=0.5, val_loss=0.6)  # extras={'train_loss': 0.5, 'val_loss': 0.6}
```

### 1.4 为什么每个 `.py` 脚本底部都有 `if __name__ == "__main__":`？
- **痛点**：Python 没有强制的 `fun main()`，文件里顶层写的代码在执行时都会从上往下跑。如果你在 `a.py` 里顶层写了 `train()`，以后 `b.py` 只是想 `import` 复用 `a.py` 里的某个工具函数，就会不小心把整个训练全触发！
- **解法**：Python 会给“直接运行的主文件”把内置变量 `__name__` 设为 `"__main__"`；如果是被别人 `import` 进来的，`__name__` 则是模块文件名。加上这句判断，就能做到 **“直接跑才执行入口，被别人导入只提供函数/类”**。

---

## 模块 2：四大内置容器、拆包与 `zip(*batch)`

> 运行本节演示：`uv run python phase1/00_python_basics_demo.py --section 2`  
> 本节立刻动手校验：`uv run python phase1/00_python_drills.py --section 2`

### 2.1 四大容器 1:1 映射 Kotlin

| Python 容器 | 写法示例 | Kotlin 类比 | 在 AI 代码里最常干嘛？ |
| :--- | :--- | :--- | :--- |
| **`list`**（列表） | `[1, 2, 3]` | `MutableList` | 存一批样本、Token ID 序列、历史 Loss 记录 |
| **`tuple`**（元组） | `(2, 3, 4)` | `Pair` / `Triple`（不可变多元素组） | 表示张量 `shape`、**函数返回多个值** |
| **`dict`**（字典） | `{"fast": 1, "buggy": 2}` | `MutableMap` | 词表 `stoi`（词→编号）、超参配置 `config` |
| **`set`**（集合） | `{"a", "b"}` | `MutableSet` | 文本去重、计算交集 `&` / 并集 `|`（Phase 3 模糊去重） |

> **2 个必记细节**：
> 1. **单元素元组必须多打一个逗号**：`(64)` 在 Python 里只是带括号的整数 `64`；`(64,)` 才是长度为 1 的元组（所以 1 维张量的 `shape` 打印出来是 `(64,)`！）。
> 2. **查字典优先用 `.get(key, 默认值)`**：直接写 `vocab["生僻词"]` 如果 key 不存在会直接抛 `KeyError` 崩溃；写 `vocab.get("生僻词", unk_id)` 查不到就安全回退（类似 Kotlin 的 `map[key] ?: unkId`）。

### 2.2 元组拆包（Unpacking）与最常看晕的 `seqs, labels = zip(*batch)`

- **普通拆包**：Python 函数写 `return tr_loss, tr_acc` 时，本质是打包返回一个元组 `(tr_loss, tr_acc)`；调用方直接写 `loss, acc = train_one_epoch(...)` 自动拆给两个变量（类比 Kotlin `val (loss, acc) = ...`）。
- **彻底拆透 `seqs, labels = zip(*batch)`**（出现在 `phase1/02_sentiment_classifier.py` 的 `collate_fn` 里）：
  - **原始痛点**：`DataLoader` 从数据集里抽出 3 条样本，交给 `collate_fn` 的 `batch` 长这样（**按样本一行一行装**）：
    ```python
    batch = [
        ([2, 5, 7], 1),   # 样本 0：(词序列, 标签)
        ([4, 9],    0),   # 样本 1：(词序列, 标签)
        ([2, 6],    1),   # 样本 2：(词序列, 标签)
    ]
    ```
    但我们想把所有词序列单独凑一堆、把所有标签单独凑一堆！
  - **拆解两步魔法**：
    1. **`*batch`（星号拆壳）**：把外层大列表的括号剥掉，等价于把 3 个元素当成 3 个独立参数传给 `zip(...)`：
       `zip(([2, 5, 7], 1), ([4, 9], 0), ([2, 6], 1))`
    2. **`zip(...)`（拉链按列配对）**：把第 0 列全部捏成一组，把第 1 列全部捏成一组！
       → 第 0 组 `seqs   = ([2, 5, 7], [4, 9], [2, 6])`
       → 第 1 组 `labels = (1, 0, 1)`
  - **一句话记住**：`zip(*batch)` 就是把“**按行存的成对数据**”一键转置成“**按列分开的两组数据**”！

---

## 模块 3：切片（Slicing）、多维索引 `...` 与方括号重载

> 运行本节演示：`uv run python phase1/00_python_basics_demo.py --section 3`  
> 本节立刻动手校验：`uv run python phase1/00_python_drills.py --section 3`

这一块是你在 AI 代码里**每天都会写 20 遍**的绝对高频核心！

### 3.1 负下标与一维切片 `a[start:stop:step]`
- **痛点**：在 Kotlin/Java 里取倒数第一个元素要写 `list[list.size - 1]`，切子数组要写 `subList(0, list.size - 1)`，又啰嗦又容易越界。
- **Python 解法**：
  - **负下标从尾部倒数**：`a[-1]` 是倒数第 1 个，`a[-2]` 是倒数第 2 个（PyTorch 里 `dim=-1` 也是同一套哲学，永远指“最后一维”）。
  - **切片公式 `a[起点 : 终点(不含) : 步长]`**（**左闭右开**；省略起点默认从 `0` 开始，省略终点默认到末尾，省略步长默认 `1`）：

| 写法 | 含义（假设 `seq = [10, 20, 30, 40, 50]`） | 结果 | AI / 大模型高频用途 |
| :--- | :--- | :--- | :--- |
| `seq[:3]` | 取前 3 个（下标 0, 1, 2） | `[10, 20, 30]` | 截断超长句子到 `max_len` |
| **`seq[:-1]`** | **去掉最后一个** | `[10, 20, 30, 40]` | **GPT 训练输入 `x`（前 $T-1$ 个词）** |
| **`seq[1:]`** | **去掉第一个** | `[20, 30, 40, 50]` | **GPT 训练标准答案 `y`（错位 1 格的下一个词！）** |
| **`seq[0::2]`** | 从下标 0 起每隔 2 个取（偶数位） | `[10, 30, 50]` | **Phase 2 RoPE 把向量两两配对旋转！** |
| **`seq[1::2]`** | 从下标 1 起每隔 2 个取（奇数位） | `[20, 40]` | **Phase 2 RoPE 另一半坐标！** |
| `seq[:]` | 从头到尾切一遍（产生一份浅拷贝新列表） | `[10, 20, 30, 40, 50]` | 快速复制列表防改坏原数据 |

### 3.2 多维逗号索引与省略号 `...`（NumPy / PyTorch 专属威力）
在 Kotlin 里访问二维数组写成 `arr[0][0]`，而 NumPy/PyTorch 写成 **`arr[0, 0]`**：
- **为什么发明逗号写法？**
  1. 一步直达底层内存地址，不用先切出第 0 行再取第 0 个；
  2. **跨行取整列**：`arr[:, 0]`（冒号 `:` = “这一维全都要”）能一口气抽出所有行的第 0 列，双括号 `[][]` 根本写不出来！
- **神秘的三个点 `...`（Ellipsis，省略号）是什么意思？**
  - **痛点**：同一个旋转位置编码函数 `apply_rope(x)`，有时收到的 `x` 是 3 维 `(B, T, D)`，有时是多头注意力 4 维 `(B, H, T, D)`。难道要写两套 `x[:, :, 0::2]` 和 `x[:, :, :, 0::2]`？
  - **解法**：`...` 代表 **“前面不管有几维，自动帮我补齐对应数量的 `:`（全都要）”**！所以一句 **`x[..., 0::2]`** 无论 2D、3D、4D 通吃！

### 3.3 为什么 Pandas 可以写 `df[["id", "text"]]` 和 `df[df["word_count"] >= 3]`？
- 这**不是**原生 Python `dict` 的语法，而是 Pandas 的 `DataFrame` 重载了方括号取值方法 `__getitem__`（完全等同于 Kotlin 的 **`operator fun get(key: Any)`**）：
  - `df["text"]`（单层括号传 1 个字符串）→ 取出**单列**；
  - `df[["id", "text"]]`（外层是 `df[...]`，内层 `["id", "text"]` 是一个普通列表）→ 等价于 SQL `SELECT id, text FROM df`；
  - `df[df["word_count"] >= 3]`（内层 `df["word_count"] >= 3` 先算出一个 `[True, False, True...]` 布尔列表，再塞进 `df[...]`）→ 等价于 SQL `WHERE word_count >= 3`，只保留为 `True` 的行！

---

## 模块 4：推导式、`enumerate`、`zip` 与 `lambda`

> 运行本节演示：`uv run python phase1/00_python_basics_demo.py --section 4`  
> 本节立刻动手校验：`uv run python phase1/00_python_drills.py --section 4`

### 4.1 列表推导式 & 字典推导式（最地道的 Python 写法）
- **痛点**：写 4 行 `res = []; for x in items: if ...: res.append(...)` 既冗长又难一眼看清数据变换逻辑。
- **Kotlin → Python 1:1 翻译**：

```kotlin
// Kotlin 写法
val squares = nums.filter { it > 0 }.map { it * it }
```
```python
# Python 列表推导式（读法：先看最前面“算什么”，再看“遍历谁”，最后看“留哪些”）
squares = [x * x for x in nums if x > 0]
```

**AI 代码里天天见到的字典推导式（1 行建词表！）**：
```python
chars = ["<pad>", "快", "慢"]
stoi = {ch: i for i, ch in enumerate(chars)}   # {'<pad>': 0, '快': 1, '慢': 2}
itos = {i: ch for i, ch in enumerate(chars)}   # {0: '<pad>', 1: '快', 2: '慢'}
```

### 4.2 两大遍历神器：`enumerate` 与 `zip`
- **`enumerate(items)`**：遍历时同时拿到**下标 `i` 和元素 `item`**（1:1 对应 Kotlin 的 `for ((i, item) in items.withIndex())`），永远不要写笨拙的 `for i in range(len(items)): item = items[i]`！
- **`zip(names, scores)`**：把两个列表像拉链一样并排同时遍历（1:1 对应 Kotlin 的 `names.zip(scores)`）：
  ```python
  for word, prob in zip(["流畅", "卡顿"], [0.92, 0.08]):
      print(f"{word}: {prob:.1%}")
  ```

### 4.3 `lambda` 单行匿名函数
- 1:1 对应 Kotlin 的单行 Lambda `{ s -> s.length }`：
  ```python
  # Kotlin: words.sortedBy { it.length }
  # Python:
  sorted(words, key=lambda s: len(s))
  ```
- 只适合简短的一行表达式；超过 1 行请老老实实用 `def` 定义具名函数。

---

## 模块 5：类、魔术方法、`@dataclass`、`with`、装饰器与 4 大高频踩坑

> 运行本节演示：`uv run python phase1/00_python_basics_demo.py --section 5`  
> 本节立刻动手校验：`uv run python phase1/00_python_drills.py --section 5`

### 5.1 类与 `self`
```python
class Counter:
    def __init__(self, start: int = 0) -> None:   # 构造函数，对应 Kotlin constructor
        self.value = start                        # self 就是显式写出来的 Kotlin `this`

    def add(self, delta: int) -> int:             # 所有实例方法第一个参数必须是 self（调用时不传）
        self.value += delta
        return self.value
```
继承父类时，子类构造函数必须写 **`super().__init__()`**（这就是写 PyTorch `nn.Module` 子类时忘写 `super().__init__()` 会直接崩溃的原因）。

### 5.2 魔术方法（双下划线 `__xxx__`）—— 揭秘 PyTorch 的所有“黑魔法”
Python 把运算符重载和内置协议都命名成 `__名字__`（读作 Dunder Methods），完全对应 Kotlin 的 `operator fun`：

| 魔术方法 | 触发语法 | Kotlin 类比 | PyTorch / AI 里的真实用处 |
| :--- | :--- | :--- | :--- |
| `__len__(self)` | `len(obj)` | `val size: Int` | `Dataset` 告诉 `DataLoader` 一共有多少条样本 |
| `__getitem__(self, idx)` | `obj[idx]` | `operator fun get(idx)` | `Dataset` 按下标取样本；Pandas `df[["id", "text"]]` 挑列 |
| **`__call__(self, *args)`** | **`obj(x)`** | **`operator fun invoke(x)`** | **`nn.Module` 重载了它，所以调模型写 `model(x)` 就能自动触发 `forward(x)`！** |

### 5.3 `@dataclass`（类比 Kotlin `data class`）
在 Phase 2 `02_mini_gpt.py` 中你会见到：
```python
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 100
    n_layers: int = 4
    d_model: int = 128
```
加上 `@dataclass` 后，Python 自动帮你生成 `__init__`、漂亮的 `print` 输出和 `==` 比较，专门用来装模型超参配置（就像 Kotlin 的 `data class GPTConfig(...)`）。

### 5.4 `with` 上下文管理器 & `@` 装饰器
1. **`with ...:`（自动成对开关资源/状态，类比 Kotlin 的 `.use { ... }`）**：
   - 痛点：打开文件怕中途抛异常忘了 `close()`；验证模型关闭求导怕忘了恢复开启。
   - 解法：进入 `with` 块自动执行“开启/关闭”，离开 `with` 块（哪怕报错）**保证自动清理复原**：
     ```python
     with open("data.jsonl", "r", encoding="utf-8") as f:
         lines = f.readlines()        # 离开缩进块自动关闭文件！

     with torch.no_grad():
         logits = model(x)            # 离开缩进块自动恢复梯度追踪！
     ```
2. **装饰器 `@xxx`（给函数套外衣的语法糖）**：
   - 看到 `@torch.no_grad()` 挂在 `def evaluate(...):` 头顶，不用发懵！它本质上只是把整个函数体自动包进 `with torch.no_grad():` 里，省去一层缩进。

### 5.5 Kotlin / Java 工程师转 Python 最容易踩的 4 个坑

1. **坑 1：除法 `/` 永远返回小数，整除必须写 `//`！（最容易中招）**
   - 在 Kotlin/Java 里：`5 / 2 == 2`（整数相除截断）。
   - 在 Python 里：**`5 / 2 == 2.5`**（浮点！）；要整数除法必须写 **`5 // 2 == 2`**！（算 `head_dim = d_model // n_heads` 时如果错写成 `/`，后面拿浮点数当张量维度立刻报错！）
2. **坑 2：`b = a` 是引用共享，不是复制！**
   - 改 `b.append(99)` 会把原列表 `a` 一起改掉；需要独立副本请用 `a.copy()`（嵌套结构用 `copy.deepcopy(a)`，PyTorch 张量用 `t.detach().clone()`）。
3. **坑 3：函数默认参数绝不能写可变容器（`[]` 或 `{}`）！**
   - 错误：`def add_item(x, items=[]):` —— 这个 `[]` 只在程序启动定义函数时创建**唯一一次**，所有调用共享同一个列表！
   - 正确：
     ```python
     def add_item(x, items: list | None = None) -> list:
         if items is None:
             items = []
         items.append(x)
         return items
     ```
4. **坑 4：`assert` 断言与 `raise ValueError`**
   - `assert 条件, "失败提示"`：快速自检形状/前提（本仓库所有练习判题都靠它）；
   - `raise ValueError("...")`：主动抛出参数非法异常（对应 Kotlin `throw IllegalArgumentException("...")`）。

---

## 立刻动手巩固（15 分钟彻底吃透）

1. **分段跑一遍纯标准库演示**，亲眼看到上面 5 个模块的实际输出：
   ```bash
   uv run python phase1/00_python_basics_demo.py --section 1   # 依次跑 1 ~ 5
   ```
2. **通关 6 道 1～3 行 Python 热身微操**（目标 `6/6 已通过`）：
   ```bash
   uv run python phase1/00_python_drills.py
   ```
3. 通关后再继续 Step 3（`00_data_and_math_demo.py`），你会发现原来觉得别扭的 Python / Pandas / NumPy 写法瞬间全变得亲切透明！

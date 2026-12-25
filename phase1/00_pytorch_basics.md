# Step 4：PyTorch 核心 API 第一性原理入门教程（面向 Android / Kotlin 工程师）

> **阅读前提**：请先读完 [00_mental_model.md](00_mental_model.md)（地基概念）和 [00_python_for_kotlin_devs.md](00_python_for_kotlin_devs.md)（Python 切片/拆包/魔术方法速成）。
>
> **编写原则**：本教程不按文档字母表堆砌 API，而是严格按 **“为什么需要它 → 用法与 Shape 变化 → 常见踩坑”** 拆成 5 个递进模块，**绝不提前使用没解释过的概念**。
>
> **推荐学法（读一章、跑一章）**：
> ```bash
> uv run python phase1/00_pytorch_basics_demo.py --section 1   # 每次只跑 1 个模块
> ```

---

## 全局路线图：这 5 个模块如何铺垫后续动手训练？

| 模块 | 核心主题 | 对应演示命令 | 对应后续动手练习 |
| :--- | :--- | :--- | :--- |
| **模块 1** | Tensor 创建、`dtype`、元信息与设备迁移 | `--section 1` | 所有脚本的基础设施（CPU / 5060 Ti 通用） |
| **模块 2** | 内存步长 `stride`、形状变换与广播 | `--section 2` | `01a_micro_drills.py` 微操题 1～3 |
| **模块 3** | 矩阵乘法、掩码与归约算子（Softmax 积木） | `--section 3` | **`01_tensor_exercises.py`**（3 道张量手写题） |
| **模块 4** | 自动求导（Autograd）与梯度管理 | `--section 4` | `01a_micro_drills.py` 微操题 5 |
| **模块 5** | 神经网络积木（含 `LayerNorm`）、数据加载与权重保存 | `--section 5` | **`02a_train_loop_practice.py`** & **`02_sentiment_classifier.py`** |

---

## 模块 1：Tensor 创建、`dtype`、元信息与设备迁移

> 运行本节演示：`uv run python phase1/00_pytorch_basics_demo.py --section 1`  
> 本节立刻动手校验：`uv run python phase1/01a_micro_drills.py --section 1`

### 1.1 为什么需要 Tensor？
- **原始问题**：如果用 Python `list` 嵌套 `for` 循环做几百万次加乘，每个数字都是独立对象（类似 Kotlin 的装箱 `List<List<Any>>`），既慢又没法交给显卡（GPU）并行算。
- **核心破局**：`torch.Tensor` 是一块**连续内存的多维数值数组**（类比 Kotlin/JVM 的 `FloatArray` + `DirectByteBuffer`），并且额外带两项能力：
  1. 可整块搬进 **GPU 显存**并行计算；
  2. 可记录计算步骤，供模块 4 自动算出梯度。

### 1.2 核心用法与 Shape 变化

#### (1) 创建 Tensor
```python
import torch

# 1. 从 Python 列表创建（显式写 dtype 是好习惯）
x = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]], dtype=torch.float32)  # shape: (2, 3)

# 2. 按指定形状快速生成
zeros = torch.zeros(2, 3)                    # 全 0，默认 float32，shape: (2, 3)
ones  = torch.ones(2, 3)                     # 全 1，默认 float32，shape: (2, 3)
pad   = torch.full((2, 4), fill_value=0, dtype=torch.long)  # 全部填成 0（补齐短句时常用）
rand  = torch.randn(2, 3)                    # 均值为 0、标准差为 1 的随机小数（模拟随机初始化参数）
seq   = torch.arange(0, 6)                   # [0, 1, 2, 3, 4, 5]，shape: (6,)

# 3. 照着已有张量的 shape / dtype / device 创建（最安全，不会跨设备报错）
same_zeros = torch.zeros_like(x)
```

#### (2) 三大高频数据类型 `dtype`（类比 Kotlin 的 `Float` / `Long` / `Boolean`）

| `dtype` | 解决什么问题 | 典型存放内容 |
| :--- | :--- | :--- |
| `torch.float32`（默认小数） | 存连续数值、参与加乘和梯度更新 | 模型参数、词向量特征、Loss、有效词权重掩码 |
| `torch.long`（64 位整数） | **存离散编号/下标**（整数本身不求导） | 词的整数 ID（Token ID）、分类标准答案标签（0 或 1） |
| `torch.bool`（布尔开关） | **存“是/否”条件掩码** | 标记哪些位置需要被屏蔽或保留 |

#### (3) 查看元信息与取出单个 Python 数值
```python
x = torch.randn(4, 6, 8)
x.shape        # torch.Size([4, 6, 8]) —— 调试 AI 代码第一眼永远先打印它！
x.size(0)      # 4 —— 取出第 0 维长度（常用来取当前这一批有几句话）
x.ndim         # 3 —— 维度个数（单个数字 0、一维向量 1、二维矩阵 2、三维批量矩阵 3）
x.dtype        # torch.float32
x.device       # device(type='cpu') 或 device(type='cuda', index=0)

scalar = torch.tensor(3.14)
scalar.item()  # 3.14（把“只有 1 个元素”的 Tensor 转回普通 Python float，打日志必用）
```

#### (4) 设备迁移：`.to(device)`（Codespaces CPU 与 家里 5060 Ti 通用）
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 方式 A：先创建再迁移（必须接返回值！）
x = torch.randn(2, 3)
x = x.to(device)

# 方式 B：直接指定在目标设备上创建（省一次内存拷贝，推荐）
mask = torch.ones(4, 4, device=x.device, dtype=torch.bool)
```

### 1.3 常见踩坑
1. **忘接 `x.to(device)` 的返回值**：`Tensor.to()` **不会原地修改 `x`**，只写 `x.to(device)` 后 `x` 依然留在 CPU 上；必须写成 `x = x.to(device)`。
2. **CPU Tensor 和 GPU Tensor 混着算**：例如输入张量 `x` 在显卡 `cuda:0` 上，你顺手新建的辅助张量没传 `device=x.device`（默认在 `cpu`），两者一运算立刻报 `Expected all tensors to be on the same device`。**铁律：函数里新建辅助张量一律传 `device=x.device` 或用 `torch.zeros_like(x)`。**
3. **索引/标签传错 `dtype`**：查 Embedding 表和算交叉熵标签**强制要求 `torch.long`**，传小数或 `int32` 会直接报错。

---

## 模块 2：内存步长 `stride`、形状变换与广播（Broadcasting）

> 运行本节演示：`uv run python phase1/00_pytorch_basics_demo.py --section 2`  
> 本节立刻动手校验：`uv run python phase1/01a_micro_drills.py --section 2`

### 2.1 为什么需要形状变换与广播？
还记得 [00_mental_model.md](00_mental_model.md) 里的黄金三维符号 **`(B, T, D)`**（`B`=几句话、`T`=每句几个词、`D`=每词多少维）吗？
- **原始问题 1**：上一层吐出 `(B, T, D)`，下一层乘法可能需要 `(B, D, T)`；难道每次变形都要把几百 MB 显存重新拷贝一遍吗？
- **原始问题 2**：把有效词掩码 `mask` 形状 `(B, T, 1)` 乘到词向量 `(B, T, D)` 上，难道要真的把 `mask` 复制 `D=64` 份浪费显存吗？
- **核心破局**：
  1. **内存步长（`stride`）**：不管 Tensor 是 2 维还是 3 维，底层显存其实都是**拉平的一维连续数组**。`stride` 记录了“沿每一维往前走 1 格，要跳过几个元素”。很多变形（如转置）只改 `stride` 元数据，**零拷贝**！
  2. **广播（Broadcasting）**：在逻辑上把长度为 `1` 的维度自动沿轴拉伸对齐，**不真正复制内存**就能完成逐元素加减乘除。

```text
直观理解 stride（以 2x3 矩阵 [[0, 1, 2], [3, 4, 5]] 为例）：
  底层一维内存始终是：[0, 1, 2, 3, 4, 5]
  - 正常读取 (2, 3)：换行跳 3 格，换列跳 1 格 → stride = (3, 1)  [连续]
  - 转置后   (3, 2)：换行跳 1 格，换列跳 3 格 → stride = (1, 3)  [底层没搬家，但不再按行连续！]
```

### 2.2 核心用法与 Shape 变化

#### (1) `reshape` vs `view`（重排形状）
```python
x = torch.arange(12)     # shape: (12,)
a = x.reshape(3, 4)      # shape: (3, 4)
b = x.view(2, -1)        # -1 表示“让 PyTorch 自动算出这一维是 6”，shape: (2, 6)
```
- **区别**：`view()` 严格要求底层内存**连续（`is_contiguous() == True`）**，零拷贝；`reshape()` 优先零拷贝，如果发现内存不连续（例如刚做过转置），会自动先整理拷贝一份再变形，不会报错。**日常优先用 `reshape()`。**

#### (2) `unsqueeze` 与 `squeeze`（增删长度为 1 的维度）
```python
# 真实场景：mask 是 (B=2, T=3)，想和词向量 (B=2, T=3, D=4) 相乘
attention_mask = torch.tensor([[1.0, 1.0, 0.0],
                               [1.0, 1.0, 1.0]])  # shape: (2, 3)

# 在最后插入一个长度为 1 的维度（dim=-1 表示最后一维）
mask_3d = attention_mask.unsqueeze(-1)            # shape: (2, 3, 1)

# 去掉指定位置长度为 1 的维度
back_2d = mask_3d.squeeze(-1)                     # shape: (2, 3)
```

#### (3) `transpose`（交换两个维度）
```python
x = torch.randn(2, 4, 8)     # shape: (B=2, T=4, D=8)
x_t = x.transpose(1, 2)      # 交换第 1 维和第 2 维 -> shape: (2, 8, 4)
# 用负索引 transpose(-2, -1) 永远表示“转置最后两个维度”
```

#### (4) 什么是“轴（`dim` / `axis`）”、“归约运算”与 `keepdim=True`？
- **原始痛点**：把一个 `(2, 3)` 矩阵想象成 **“2 个学生 × 3 门课”** 的成绩表。直接调 `x.sum()` 只会把 6 个数全加成一个总分，毫无意义；写双层 `for` 循环逐行/逐列加，数据一大就卡死。
- **核心解法（轴 = 给 `shape` 的每一维编号）**：
  - 在 NumPy 里叫 `axis`，在 PyTorch 里叫 **`dim`**，完全是同一个东西！`(2, 3)` 的第 `0` 轴是学生（长度 2），第 `1` 轴是科目（长度 3）；负索引 **`dim=-1`** 永远指“最后一轴”。
  - 所谓 **归约运算（Reduction）**，就是沿着指定轴把一排数压缩成 1 个数（如 `sum`、`mean`、`max`）。
  - **防混口诀：指定哪一轴，哪一轴就被“压扁消失”！**
    - `sum(dim=0)` → 压扁学生（2 消失），`(2, 3) -> (3,)`，得到 **3 门课各自的总分**；
    - `sum(dim=1)` → 压扁科目（3 消失），`(2, 3) -> (2,)`，得到 **2 个学生各自的总分**。
- **为什么要加 `keepdim=True`？**
  - 默认被压扁的那一维直接消失（`(2, 3) -> (2,)`），接下来如果想用“原分数 ÷ 本行总分”就会因为形状对不齐而出错；加上 **`keepdim=True`**，被压扁那一维会**保留成长度 `1`**（`(2, 3) -> (2, 1)`），正好配合下面的广播！

#### (5) Broadcasting（广播）两条黄金判断法则
10 秒判断任意两个张量能不能一起做逐元素 `+ - * /`：
1. **从最右边（最后一维）向左对齐**，维度少的那个自动在最左边补 `1`；
2. 对齐后的每一维，必须满足 **“两个数相等”** 或 **“其中至少有一个是 `1`”**，否则报错。

```text
示例 A（词向量屏蔽 <pad> 补位）：
  emb   : (B=2, T=3, D=64)
  mask  : (B=2, T=3,   1 )   <-- 用 unsqueeze(-1) 补出最后一维 1
  -------------------------
  结果  : (B=2, T=3, D=64)   ✓ 1 自动拉伸对齐 64

示例 B（每行减去“本行最大值”）：
  x     : (2, 4)
  x_max : (2, 1)             <-- 归约时加了 keepdim=True
  -------------------------
  x-max : (2, 4)             ✓ 每行减的都是自己那一行的最大值

示例 C（忘写 keepdim=True 的灾难！）：
  x     : (2, 4)
  x_max : (   2)             <-- 右对齐后被当成 (1, 2)！
  -------------------------
  结果  : 2 vs 4 不等且都不是 1 -> 报错！
          （更危险：如果 x 是 (4, 4) 方阵，(4, 4) - (4,) 甚至不报错，
            但会被当成 (4, 4) - (1, 4)，把“行最大值”错按“列”去减！）
```

### 2.3 常见踩坑
1. **`transpose` 后直接 `.view()` 报错**：因为步长不再连续，改用 `.reshape()` 或 `.contiguous().view()`。
2. **裸调 `.squeeze()` 不传维度**：测试时一次只输 1 条数据（`B=1`），不传 `dim` 会把 Batch 维度也一起删掉！**铁律：永远显式传参，如 `.squeeze(-1)`。**
3. **归约后还要和原张量做运算，忘写 `keepdim=True`**：牢记“归约后要回算，无脑加 `keepdim=True`”。

---

## 模块 3：矩阵乘法、掩码与 Softmax 算子（铺垫 `01_tensor_exercises.py`）

> 运行本节演示：`uv run python phase1/00_pytorch_basics_demo.py --section 3`  
> 本节立刻动手校验：`uv run python phase1/01a_micro_drills.py --section 3`

### 3.1 批矩阵乘法：`@` 与 `torch.bmm`
- **为什么需要**：一个 Batch 里有 `B` 条样本，每条样本都要做一次 2D 矩阵乘法 `(M, K) @ (K, N) -> (M, N)`。用 `for` 循环跑 `B` 次会饿死 GPU；批矩阵乘法一条指令把 `B` 组矩阵同时算完。
- **用法与 Shape**：
  ```python
  a = torch.randn(4, 6, 8)   # (B=4, M=6, K=8)
  b = torch.randn(4, 8, 5)   # (B=4, K=8, N=5)

  out1 = a @ b               # (4, 6, 5) —— 通用矩阵乘（支持 2D/3D/4D 及 Batch 广播）
  out2 = torch.bmm(a, b)     # (4, 6, 5) —— 严格 3D 批矩阵乘（Batch-Matrix-Multiply），要求两张量必须同为 3D 且 B、K 严格一致
  ```
- **核心对齐口诀**：**前维 `B` 对齐，内维 `K` 消掉，外维 `(M, N)` 保留**：`(B, M, K) @ (B, K, N) -> (B, M, N)`。
- **常见踩坑**：**千万别混淆 `*` 和 `@`**！`*` 是对应位置逐元素相乘，`@` 才是线性代数矩阵乘法。

### 3.2 上三角因果掩码（Causal Mask）：`torch.triu` + `masked_fill`
- **原始问题**：语言模型（如 GPT）训练时，会把一整句话（比如 `"我 爱 写 代码"`）一次性塞进模型并行算。当模型站在第 2 个字 `"爱"` 预测下一个字 `"写"` 时，它只能看自己和过去（`"我 爱"`），**绝对不能偷看未来的字（`"写 代码"`）**，就像做完形填空不能先翻答案页。
- **核心破局**：在一个 `(T, T)` 的位置关联打分表里（第 `i` 行代表当前正在预测的位置，第 `j` 列代表被参考的位置），把满足 **`j > i`（严格上三角，即未来位置）** 的分数全部改成 **`-inf`（负无穷）**。这样下一步过 Softmax 时 $e^{-\infty} = 0$，未来词的参考权重就彻底归零！
- **用法与 Shape**：
  ```python
  T = 4
  # torch.triu = Triangle Upper（保留上三角，其余置 False）
  # diagonal=1 表示“跳过主对角线（自己看自己允许），只选严格上三角 (j > i)”
  mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=scores.device), diagonal=1)
  # mask 示意（True = 需要遮住的未来位置）：
  # [[False,  True,  True,  True],
  #  [False, False,  True,  True],
  #  [False, False, False,  True],
  #  [False, False, False, False]]

  # scores: (B, T, T)，mask: (T, T) 通过右对齐自动广播为 (1, T, T) -> (B, T, T)
  masked_scores = scores.masked_fill(mask, float("-inf"))  # 返回新张量，shape: (B, T, T)
  ```
- **常见踩坑**：
  1. **忘写 `diagonal=1`**：默认 `diagonal=0` 会把主对角线（当前词自己）也遮成 `-inf`！第 0 个词什么都看不了，全行都是 `-inf`，做 Softmax 时直接算成 `NaN`。
  2. **`masked_fill` vs `masked_fill_`**：不带下划线返回新张量（安全）；带下划线 `_` 会原地修改原张量。

### 3.3 手写数值稳定 Softmax：`max` / `exp` / `sum`
- **原始问题**：`Softmax` 要计算 $e^{x_i} / \sum_j e^{x_j}$。但在 `float32` 精度下，只要某个分数达到 `1000`，$e^{1000}$ 就会溢出成 `inf`，最后 `inf / inf` 炸出 `NaN`！
- **数学破局**：分子分母同时除以 $e^{c}$（其中 $c = \max(x)$ 是本行最大值），等价于**先让本行每个数都减去本行最大值**再取指数：
  $$\frac{e^{x_i - c}}{\sum_j e^{x_j - c}} = \frac{e^{-c} e^{x_i}}{e^{-c} \sum_j e^{x_j}} = \frac{e^{x_i}}{\sum_j e^{x_j}}$$
  最终概率**一模一样**，但减完后最大的数变成了 `0`（$e^0 = 1$），彻底消灭上溢！
- **用法与 Shape**：
  ```python
  # x: (B=2, C=3)
  x_max = x.max(dim=-1, keepdim=True).values   # (2, 1) <-- 千万别漏 .values !
  shifted = x - x_max                          # (2, 3) 广播相减
  exp_x = torch.exp(shifted)                   # (2, 3)
  denom = exp_x.sum(dim=-1, keepdim=True)      # (2, 1)
  probs = exp_x / denom                        # (2, 3) 每行之和严格为 1.0
  ```
- **顺便认识两个高频好帮手**：
  - `tensor.clamp(min=1.0)`：把小于 `1.0` 的值强行托底到 `1.0`（防止算平均时遇到空句子除以 `0` 炸 `NaN`）。
  - `logits.argmax(dim=-1)`：直接返回最后一维最大值的**下标**（只想知道模型选了哪一类时，不用先算 Softmax，因为 $e^x$ 单调递增，最大值位置不变）。
- **高频大坑**：`x.max(dim=-1, keepdim=True)` 返回的是 `(values, indices)` **二元组**（同时告诉你“最大值是多少”和“它在第几格”），必须取 **`.values`** 才能做减法！

---

## 模块 4：自动求导基础（Autograd）

> 运行本节演示：`uv run python phase1/00_pytorch_basics_demo.py --section 4`  
> 本节立刻动手校验：`uv run python phase1/01a_micro_drills.py --section 4`

### 4.1 为什么需要 Autograd？
在 [00_mental_model.md](00_mental_model.md) 积木 4 里，我们手算了 2 个旋钮的链式法则；真实模型有几万～几十亿个旋钮，不可能手写求导公式。
- **核心机制**：只要给张量标上 `requires_grad=True`，PyTorch 会在前向传播时把每一步算术和**中间临时结果（术语叫“中间激活值”，就像我们手算例子里的 `a = 6`）**记进账本（计算图）；调用 `loss.backward()` 时，引擎从 `loss` 沿账本倒推一遍链式法则，自动把每个参数的梯度写进 `.grad`。

### 4.2 最小可运行代码对照
```python
# 拟合 y = w * x + b，目标答案 10.0（乘以 0.5 让误差导数恰好等于 y_pred - y_true，方便心算）
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(3.0)
y_true = torch.tensor(10.0)

# 1. 前向传播：y_pred = 2*3 + 1 = 7.0，比目标 10.0 偏小了 -3.0
y_pred = w * x + b
loss = 0.5 * (y_pred - y_true) ** 2          # 0.5 * (-3)^2 = 4.5

# 2. 反向传播（纯算账，不动参数）：
loss.backward()
# 链式法则：梯度 = 误差(-3.0) × 各自局部传动比
# w 传动比是 x=3.0 -> w.grad = -3.0 * 3.0 = -9.0（负的，说明该调大 w）
# b 传动比是 1.0   -> b.grad = -3.0 * 1.0 = -3.0（负的，说明该调大 b）
print(w.grad, b.grad)

# 3. 更新参数（在 torch.no_grad() 下改，不把“拧旋钮”这个动作也记进求导账本！）
lr = 0.1
with torch.no_grad():
    w -= lr * w.grad                         # 2.0 - 0.1*(-9.0) = 2.9（自动调大！）
    b -= lr * b.grad                         # 1.0 - 0.1*(-3.0) = 1.3
w.grad.zero_()                               # 清空账本，防止下一轮累加！
b.grad.zero_()
```

### 4.3 常见踩坑
1. **忘记清零梯度**：PyTorch 默认把多次 `backward()` 的梯度**累加**到 `.grad`（专门为显存不够时“多跑几个小 Batch 凑够一个大 Batch 再更新”而设计）。正常训练忘写 `zero_grad()`，新旧梯度混在一起会剧烈震荡。
2. **对非标量张量调 `.backward()`**：`loss` 必须是单个数字（`shape == ()`），否则先 `.mean()` 再 `.backward()`。
3. **打日志累加 Loss 忘写 `.item()` 导致显存泄漏**：写 `total_loss += loss` 会把整张历史计算图钉死在显存里直到 OOM！必须写成 `total_loss += loss.item()`（取出纯 Python 小数，断开计算图）。
4. **评估/推理忘写 `torch.no_grad()`**：不更新参数却依然缓存整张网络的中间激活值，白白浪费大量显存。

---

## 模块 5：神经网络积木、数据加载与权重保存（铺垫 `02a` 与 `02`）

> 运行本节演示：`uv run python phase1/00_pytorch_basics_demo.py --section 5`  
> 本节立刻动手校验：`uv run python phase1/01a_micro_drills.py --section 5`

### 5.1 Android 工程师秒懂的组件映射

| PyTorch 组件 | 解决什么问题 | Android / Kotlin 类比 |
| :--- | :--- | :--- |
| `Dataset` | 定义“总共有多少条数据”和“按索引取第 `i` 条” | 数据仓库 `Repository`（`size` + `get(i)`） |
| `DataLoader` + `collate_fn` | 自动打乱、分批；把变长句子补齐成矩形 Batch + 生成 `mask` | 分页加载器 + 变长数组对齐适配器 |
| `nn.Module` | 封装网络层与前向逻辑，自动管理全部参数和 `.to(device)` | `ViewGroup` / Compose 组件树（统一管理子状态） |
| `nn.Embedding` | 把整数 Token ID 查表映射成可训练浮点向量 | 可动态调优的 `FloatArray[词表大小][维度D]` |
| `nn.Linear` + `nn.ReLU` | 矩阵乘矩阵加偏置 + 逐元素条件开关 | 加权算分 + 软 `if-else` 门控 |
| **`nn.LayerNorm`** | **防止深层网络数值越乘越炸或越缩越小** | **音频“自动增益控制”：每层输出统一拉回标准音量** |
| `nn.Dropout` | 训练时随机关掉部分神经元防死记硬背 | 刻意注入的局部故障演练（Chaos Testing） |
| `nn.CrossEntropyLoss` | 内置数值稳定 Softmax + 交叉熵，直接给 `logits` 算扣分 | 可求导的连续误差打分器 |
| `model.train()` / `model.eval()` | 切换“训练期（开 Dropout）”与“考试期（关随机性）” | Debug 注入模式 vs Release 确定性模式 |

### 5.2 重点补齐 1：为什么需要 `nn.LayerNorm`（层归一化）？
- **原始问题**：数据经过一层又一层矩阵乘法，数值很容易越乘越大（冲爆 `float32` 变 `NaN`）或者越乘越小（缩成 `0` 导致梯度消失、学不动）。
- **核心破局**：`nn.LayerNorm(D)` 对**每一条样本自己的 `D` 个特征维度**做一次标准化——减掉本行均值、除以本行标准差，再乘上可学习的缩放/偏移旋钮，把数值稳稳拉回 **均值 ≈ `0`、标准差 ≈ `1`** 的舒适区间！
- **Shape 变化**：**输入输出形状完全不变**，`(B, D) -> (B, D)` 或 `(B, T, D) -> (B, T, D)`。
  ```python
  norm = nn.LayerNorm(normalized_shape=64)
  x = torch.randn(32, 64) * 1000.0   # 数值飙到上千
  y = norm(x)                        # shape 仍是 (32, 64)，但每行均值 ≈ 0，标准差 ≈ 1！
  ```
  > 以后 Phase 2 你在现代大模型（Llama / Qwen）里看到的 `RMSNorm`，就是 `LayerNorm` 的精简加速版！

### 5.3 核心流水线代码（数据打包 → 模型前向 → 训练五步曲）

#### (1) `Dataset` + `collate_fn` + `DataLoader`
```python
from torch.utils.data import Dataset, DataLoader

class ToyDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples          # [(token_ids_list, label), ...]
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        return self.samples[idx]        # 返回单条变长样本

def collate_fn(batch, pad_id=0):
    seqs, labels = zip(*batch)
    max_len = max(len(s) for s in seqs)
    B = len(seqs)

    # 补齐到本批最长长度 max_len，同时用 attention_mask 标出 1=真词, 0=补位
    input_ids = torch.full((B, max_len), fill_value=pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.float32)
    for i, s in enumerate(seqs):
        input_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        attention_mask[i, :len(s)] = 1.0
    targets = torch.tensor(labels, dtype=torch.long)
    return input_ids, attention_mask, targets

loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
```

#### (2) `nn.Module` 搭建分类模型（含 `LayerNorm` 与完整 Shape 追踪）
```python
from torch import nn

class MiniTextClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 8, hidden_dim: int = 16, num_classes: int = 2):
        super().__init__()  # 必须写！初始化内部参数登记表
        # padding_idx=0：保证编号 0 (<pad>) 对应的向量永远是全 0 且不参与更新
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(p=0.2),
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(input_ids)            # (B, T) -> (B, T, D)
        mask = attention_mask.unsqueeze(-1)        # (B, T) -> (B, T, 1)
        summed = (emb * mask).sum(dim=1)           # (B, T, D) -> (B, D) 屏蔽补位后沿句长求和
        lengths = mask.sum(dim=1).clamp(min=1.0)   # (B, T, 1) -> (B, 1) 真词个数（托底 1 防除 0）
        pooled = summed / lengths                  # (B, D) / (B, 1) -> (B, D) 广播求真词平均
        return self.net(pooled)                    # (B, D) -> (B, num_classes) 输出原始 logits
```

#### (3) 训练五步曲 + 评估模式 + 权重保存加载（`state_dict`）
```python
criterion = nn.CrossEntropyLoss()  # 内置稳定 Softmax + 交叉熵，直接喂原始 logits！
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

# 训练模式
model.train()
for input_ids, attention_mask, targets in train_loader:
    input_ids, attention_mask, targets = input_ids.to(device), attention_mask.to(device), targets.to(device)
    optimizer.zero_grad()                        # 1. 清空上一轮梯度账本
    logits = model(input_ids, attention_mask)    # 2. 前向传播 -> (B, 2)
    loss = criterion(logits, targets)            # 3. 算标量 Loss
    loss.backward()                              # 4. 反向传播算所有参数的 .grad
    optimizer.step()                             # 5. 优化器更新全部参数

# 验证 / 推理模式（两句缺一不可！）
model.eval()
with torch.no_grad():
    val_logits = model(val_ids, val_mask)

# 保存与加载最优权重（只存“拧好的旋钮字典” state_dict，不存脆弱的整对象 pickle）
torch.save(model.state_dict(), "outputs/best_model.pt")
model.load_state_dict(torch.load("outputs/best_model.pt", map_location=device, weights_only=True))
```

### 5.4 常见踩坑
1. **在 `nn.CrossEntropyLoss` 前手动多加了一层 `Softmax`**：它会内部帮你算稳定 Softmax；自己提前算等于做两次 Softmax，会让梯度严重变小、学不动。**分类模型最后一层直接吐原始 `logits`。**
2. **只写 `model.eval()` 忘写 `torch.no_grad()`（或反过来）**：`eval()` 关随机性（Dropout）但不省显存；`no_grad()` 省显存但不关 Dropout；且下一轮训练前记得切回 `model.train()`。
3. **调模型写了 `model.forward(x)` 而不是 `model(x)`**：`model(x)` 才会走完 PyTorch 的标准调用入口（包含框架内部的前后回调处理），永远写 `model(x)`。
4. **用普通 Python `list` 存多个子层**：`self.layers = [nn.Linear(...)]` 不会被登记进 `model.parameters()`，训练时压根更新不到！必须用 `nn.Sequential` 或 `nn.ModuleList`。
5. **变长句子忘传 `collate_fn`**：默认 `DataLoader` 会尝试直接把长短不一的序列硬拼成矩形，立刻报错。

---

## 下一步做什么？
不要一口气冲去写大题！严格按梯度走：
1. 跑完配套演示：[00_pytorch_basics_demo.py](00_pytorch_basics_demo.py)
2. 做 6 道 3～5 行微操热身：[01a_micro_drills.py](01a_micro_drills.py)（填平“看懂”到“会写”的鸿沟）
3. 再攻克核心张量题：[01_tensor_exercises.py](01_tensor_exercises.py)
4. 接着分步手写训练循环：[02a_train_loop_practice.py](02a_train_loop_practice.py)
5. 最后对照完整参考实现跑消融实验与真句子推理：[02_sentiment_classifier.py](02_sentiment_classifier.py)

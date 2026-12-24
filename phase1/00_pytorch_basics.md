# PyTorch 核心 API 第一性原理入门教程（面向 Android / Kotlin 工程师）

> **为什么先看这份文档？**
> 直接打开 `01_tensor_exercises.py` 或 `02_sentiment_classifier.py`，看到 `unsqueeze(-1)`、`torch.triu(..., diagonal=1)`、`keepdim=True`、`loss.backward()`、`nn.Embedding`，很容易觉得像在背“天书咒语”。
>
> 这份教程不堆砌 API 手册，而是严格按 **第一性原理（为什么需要它 → 怎么用 & Shape 怎么变 → 高频踩坑）**，把 Phase 1 后续所有练习与训练代码真正用到的 PyTorch 核心 API 拆成 **5 个循序渐进的模块**。
>
> **建议学法（边读边跑）**：每看完 1 个模块，立刻在终端运行配套脚本对应章节，亲眼看 Tensor 的数值和 `.shape` 变化：
> ```bash
> # 运行全部 5 个模块
> uv run python phase1/00_pytorch_basics_demo.py
>
> # 或按模块分段运行（推荐：读一章、跑一章）
> uv run python phase1/00_pytorch_basics_demo.py --section 1
> ```

---

## 全局路线图：这 5 个模块如何铺垫后续实战？

| 模块 | 核心主题 | 对应配套演示 | 直接铺垫的后续实战 |
| :--- | :--- | :--- | :--- |
| **模块 1** | Tensor 创建、`dtype`、元信息与设备迁移 | `--section 1` | 所有脚本的基础设施（CPU / 5060 Ti 通用写法） |
| **模块 2** | 形状变换与广播机制（Broadcasting） | `--section 2` | `01` 的 Softmax 广播、`02` 的 `attention_mask.unsqueeze(-1)` |
| **模块 3** | 矩阵乘法与张量算子 | `--section 3` | **精准铺垫 `01_tensor_exercises.py`**（3 个手写练习全覆盖） |
| **模块 4** | 自动求导（Autograd）与梯度管理 | `--section 4` | `02` 的 `zero_grad()` / `backward()` / `torch.no_grad()` |
| **模块 5** | 神经网络模块与数据加载流水线 | `--section 5` | **精准铺垫 `02_sentiment_classifier.py`** 完整训练闭环 |

---

## 模块 1：Tensor 创建、`dtype`、元信息与设备迁移

> 运行本节演示：`uv run python phase1/00_pytorch_basics_demo.py --section 1`

### 1.1 为什么需要 Tensor？

- **原始问题**：神经网络的本质是对成千上万个数字做批量加乘。如果用 Python `list` 嵌套 `for` 循环，每个数字都是独立堆对象（类似 Kotlin 里的装箱 `List<List<Any>>`），既慢又无法交给 GPU 并行计算。
- **核心破局**：`torch.Tensor` 是一块**连续内存的多维数值数组**（类比 Kotlin/JVM 的 `FloatArray` + `DirectByteBuffer`），但多出两项“超能力”：
  1. 可一键搬到 **CUDA GPU 显存**上，让数千个核心并行算矩阵；
  2. 支持**自动求导（Autograd）**，能记住每一步算术轨迹用来反向更新参数。

### 1.2 核心用法与 Shape 变化

#### (1) 创建 Tensor

```python
import torch

# 1. 从 Python 列表创建（指定 dtype 是好习惯）
x = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]], dtype=torch.float32)  # shape: (2, 3)

# 2. 按形状快速生成
zeros = torch.zeros(2, 3)                    # 全 0，默认 float32，shape: (2, 3)
ones  = torch.ones(2, 3)                     # 全 1，默认 float32，shape: (2, 3)
pad   = torch.full((2, 4), fill_value=0, dtype=torch.long)  # 指定填充值（动态 Padding 常用）
rand  = torch.randn(2, 3)                    # 标准正态分布 N(0, 1)，模拟权重/特征
seq   = torch.arange(0, 6)                   # [0, 1, 2, 3, 4, 5]，shape: (6,)

# 3. 照着已有张量的 shape/dtype/device 创建（非常安全，不会跨设备报错）
same_zeros = torch.zeros_like(x)             # 与 x 同 shape、同 dtype、同 device
```

#### (2) 三大高频 `dtype`（务必分清，就像 Kotlin 的 `Float` / `Long` / `Boolean`）

| `dtype` | 典型用途 | 常见使用场景 |
| :--- | :--- | :--- |
| `torch.float32`（默认浮点） | 神经网络权重、特征向量、Loss、浮点权重 Mask | `nn.Linear`、`nn.Embedding` 输出、`attention_mask` |
| `torch.long`（即 `int64`） | **离散索引**（Token ID、分类标签） | `nn.Embedding(input_ids)`、`nn.CrossEntropyLoss(logits, targets)` |
| `torch.bool` | **条件掩码**（哪些位置有效/需要屏蔽） | `torch.triu(..., diagonal=1)`、`Tensor.masked_fill(mask, ...)` |

#### (3) 查看元信息 & 单值提取

```python
x = torch.randn(4, 6, 8)
x.shape      # torch.Size([4, 6, 8]) —— 调试 AI 代码的第一眼永远看它！
x.size(0)    # 4 —— 取第 0 维长度（batch_size 常用）
x.ndim       # 3 —— 维度数量（标量 0、向量 1、矩阵 2、3D 批矩阵 3）
x.dtype      # torch.float32
x.device     # device(type='cpu') 或 device(type='cuda', index=0)

scalar = torch.tensor(3.14)
scalar.item()  # 3.14 (纯 Python float，仅限单元素 Tensor，日志记录 Loss 必用)
```

#### (4) 设备迁移：`.to(device)`（Codespaces CPU 与 家里 5060 Ti 通用写法）

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 方式 A：创建后迁移（注意必须接返回值！）
x = torch.randn(2, 3)
x = x.to(device)

# 方式 B：直接在目标设备上创建（更省一次拷贝，01_tensor_exercises.py 强烈推荐）
mask = torch.ones(4, 4, device=x.device, dtype=torch.bool)
```

### 1.3 常见踩坑

1. **忘记接收 `Tensor.to(device)` 的返回值**：
   - 错误：`x.to(device)` —— `Tensor.to()` **不是原地修改**，返回的是新张量，`x` 仍然留在 CPU！
   - 正确：`x = x.to(device)`。（对比：`model.to(device)` 会原地把内部参数搬过去，但习惯上仍写成 `model = model.to(device)`。）
2. **CPU Tensor 和 GPU Tensor 混算**：
   - 在写 `apply_causal_mask(scores)` 时，如果 `scores` 在 `cuda` 上，而你写了 `torch.ones(T, T)`（默认在 CPU），两者一做 `masked_fill` 就会炸 `RuntimeError: Expected all tensors to be on the same device`。
   - **铁律**：在函数里新建辅助张量时，一律传 `device=scores.device` 或用 `torch.zeros_like(scores)`。
3. **`dtype` 传错**：
   - `nn.Embedding` 和 `nn.CrossEntropyLoss` 的索引/标签**强制要求 `torch.long`（`int64`）**，传 `float32` 或 `int32` 会直接报错。

---

## 模块 2：形状变换与广播（Broadcasting）

> 运行本节演示：`uv run python phase1/00_pytorch_basics_demo.py --section 2`

### 2.1 为什么需要形状变换与广播？

- **原始问题**：
  1. 神经网络像一条强类型数据流水线：上一层吐出 `(B, T, D)`，下一层可能要求 `(B, D, T)` 或 `(B, T, 1)`，必须无痛调整维度视图；
  2. 如果要把一个句子权重 `mask` `(B, T, 1)` 乘到词向量 `emb` `(B, T, D)` 上，难道要先把 `mask` 复制 `D=64` 份浪费显存吗？
- **核心破局**：
  - **形状变换**大多只改“读取步长元数据（`stride`）”，几乎零拷贝；
  - **广播（Broadcasting）**在逻辑上自动把长度为 `1` 的维度沿轴“拉伸对齐”，**不真正复制内存**就能完成逐元素运算。

### 2.2 核心用法与 Shape 变化

#### (1) `reshape` vs `view`（重排形状）

```python
x = torch.arange(12)      # shape: (12,)
a = x.reshape(3, 4)       # shape: (3, 4)
b = x.view(2, -1)         # -1 表示“自动推导这一维”，shape: (2, 6)
```

- **区别**：`view()` 严格要求张量在内存中**连续（contiguous）**，零拷贝；`reshape()` 优先零拷贝（等同 `view`），但如果内存不连续会自动先拷贝再变形，不会报错。**日常优先用 `reshape()`**。

#### (2) `unsqueeze` 与 `squeeze`（增删长度为 1 的维度）

```python
# 02_sentiment_classifier.py 中的真实场景：
attention_mask = torch.tensor([[1.0, 1.0, 0.0],
                               [1.0, 1.0, 1.0]])  # shape: (B=2, T=3)

# 在最后插入一维（dim=-1），准备与词向量 (B=2, T=3, D=4) 相乘
mask_3d = attention_mask.unsqueeze(-1)            # shape: (2, 3, 1)

# 去掉指定长度为 1 的维度
back_2d = mask_3d.squeeze(-1)                     # shape: (2, 3)
```

#### (3) `transpose`（交换两个维度）

```python
k = torch.randn(2, 4, 8)     # shape: (B=2, T=4, D=8)
k_t = k.transpose(1, 2)      # 交换第 1 维和第 2 维 -> shape: (2, 8, 4)
# 也可以用负索引写 transpose(-2, -1)，无论 3D 还是 4D（多头注意力）都能转置最后两维！
```

#### (4) Broadcasting（广播）维度对齐规则

记住 **两条黄金法则**，10 秒判断任意两个张量能否广播：

1. **从最右边（最后一维）向左对齐**，缺少的高维自动在左边补 `1`；
2. 对齐后的每一维，只要满足 **“两者相等”** 或 **“其中至少一个是 1”**，就能广播，结果该维取较大值；否则直接报 `RuntimeError`。

```text
示例 A（02_sentiment_classifier.py 的 Masked Mean Pooling）：
  emb   : (B=2, T=3, D=64)
  mask  : (B=2, T=3,   1 )   <-- 由 (2, 3).unsqueeze(-1) 得到
  -------------------------
  结果  : (B=2, T=3, D=64)   ✓ 第 2 维 1 自动对齐到 64

示例 B（01_tensor_exercises.py 的 Stable Softmax）：
  x     : (B=2, T=4)
  x_max : (B=2,   1)         <-- 由 x.max(dim=-1, keepdim=True).values 得到
  -------------------------
  x-max : (B=2, T=4)         ✓ 每行各自减去“本行”的最大值

示例 C（没有 keepdim=True 的反例！）：
  x     : (B=2, T=4)
  x_max : (     2  )         <-- 右对齐后被当成 (1, 2)！
  -------------------------
  结果  : 2 vs 4 不相等且都不是 1 -> 报错！
          （更可怕的是：如果 x 是 (4, 4) 方阵，(4, 4) - (4,) 不会报错，
            但会被当成 (4, 4) - (1, 4)，错把“行最大值”按列去减！）
```

### 2.3 常见踩坑

1. **`transpose` 后直接调用 `view` 报错**：
   - `transpose` 只改 stride 没搬数据，内存变不连续了。调用 `.view(...)` 会抛 `RuntimeError`。
   - **解法**：改用 `.reshape(...)`，或者显式 `.contiguous().view(...)`。
2. **裸调 `.squeeze()` 不传 `dim`**：
   - 训练时 `batch_size=32` 没问题，上线推理来 1 条数据时 `batch_size=1`，裸调 `.squeeze()` 会把第 0 维 Batch 也一起削掉导致维度崩盘！
   - **铁律**：永远写明维度，例如 `.squeeze(-1)`。
3. **归约运算忘写 `keepdim=True` 导致静默广播错误**：
   - 方阵 `(T, T)` 减去长度为 `T` 的 1D 向量不会报错，但语义完全反了（按列广播而非按行广播）。归约后还要和原张量做运算时，**无脑加 `keepdim=True`**。

---

## 模块 3：矩阵乘法与张量算子（精准铺垫 `01_tensor_exercises.py`）

> 运行本节演示：`uv run python phase1/00_pytorch_basics_demo.py --section 3`

这一节把 `01_tensor_exercises.py` 三道手写题要用到的全部积木逐一拆透。

### 3.1 批矩阵乘法：`@` 与 `torch.bmm`

- **为什么需要**：在 Attention 里，每个样本都要算一次相似度矩阵 `Q @ K^T`。一个 Batch 有 `B` 个样本，用 `for` 循环跑 `B` 次会饿死 GPU；批矩阵乘法一次把 `B` 组矩阵并行算完。
- **用法与 Shape**：
  ```python
  a = torch.randn(4, 6, 8)   # (B=4, M=6, K=8)
  b = torch.randn(4, 8, 5)   # (B=4, K=8, N=5)

  out1 = a @ b               # (4, 6, 5) —— 通用矩阵乘，支持 2D/3D/4D 及 Batch 广播
  out2 = torch.bmm(a, b)     # (4, 6, 5) —— 严格 3D 批矩阵乘，不做广播，要求两张量必须同为 3D 且 B、K 严格匹配
  ```
- **核心对齐口诀**：**前维（Batch）对齐，内维（`K`）消掉，外维（`M`, `N`）保留**：`(B, M, K) @ (B, K, N) -> (B, M, N)`。
- **常见踩坑**：
  - 混淆 `*` 和 `@`：`*` 是**逐元素相乘**（要求 shape 相同或可广播），`@` 才是**线性代数矩阵乘法**！
  - `01_tensor_exercises.py` 练习 1 要求在维度不是 3D、或 `B` 不等、或 `K` 不对齐时主动 `raise ValueError`，检查 `a.ndim == 3`、`b.ndim == 3`、`a.shape[0] == b.shape[0]`、`a.shape[2] == b.shape[1]` 即可。

### 3.2 上三角掩码：`torch.triu` + `masked_fill`

- **为什么需要**：语言模型训练时整句话是一起喂进去并行算的。预测第 $i$ 个词时，只能看位置 $j \le i$（自己和过去），**绝对不能偷看 $j > i$（未来词）**。做法是把注意力分数矩阵的上三角（$j > i$）填成 $-\infty$，这样经过 Softmax 后 $e^{-\infty} = 0$，未来词的注意力权重就彻底清零。
- **用法与 Shape**：
  ```python
  T = 4
  # 创建 (T, T) 的布尔上三角掩码，diagonal=1 表示“不含主对角线，仅严格上三角 (j > i)”
  mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=scores.device), diagonal=1)
  # mask 示意（True 代表未来位置）：
  # [[False,  True,  True,  True],
  #  [False, False,  True,  True],
  #  [False, False, False,  True],
  #  [False, False, False, False]]

  # scores: (B, T, T)，mask: (T, T) 会自动向右对齐广播成 (1, T, T) -> (B, T, T)
  masked_scores = scores.masked_fill(mask, float("-inf"))  # 返回新张量，shape: (B, T, T)
  ```
- **常见踩坑**：
  - **`diagonal=0` vs `diagonal=1`**：默认 `diagonal=0` 会把主对角线（当前 token 自己）也设成 `True`！结果第 0 行全变 `-inf`，做 Softmax 时 $0/0$ 直接出 `NaN`！因果掩码必须是 `diagonal=1`。
  - **`mask` 的 `dtype` 与 `device`**：`masked_fill` 要求 `mask` 是 `torch.bool`，且必须和 `scores` 在同一 `device` 上。
  - **`masked_fill` vs `masked_fill_`**：不带下划线返回新张量（安全）；带下划线 `_` 是原地修改，可能污染输入或破坏 Autograd 计算图。

### 3.3 沿轴归约与数值稳定 Softmax：`max` / `exp` / `sum`

- **为什么需要**：模型输出的原始分数（`logits`）范围是 $(-\infty, +\infty)$，要变成和为 1 的概率分布，公式是：
  $$\text{Softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$$
  但计算机里 `float32` 遇到 $e^{1000}$ 会直接溢出成 `inf`，然后 `inf / inf = NaN`！
  **第一性原理破局**：分子分母同乘 $e^{-c}$（即先对每个元素减去本行最大值 $c = \max(x)$）：
  $$\frac{e^{x_i - c}}{\sum_j e^{x_j - c}} = \frac{e^{-c} e^{x_i}}{e^{-c} \sum_j e^{x_j}} = \frac{e^{x_i}}{\sum_j e^{x_j}}$$
  数学结果完全不变，但指数里的最大数变成了 $0$（$e^0 = 1$），彻底杜绝上溢！
- **用法与 Shape**：
  ```python
  # x: (B=2, C=3)
  x_max = x.max(dim=-1, keepdim=True).values   # shape: (2, 1) <-- 注意 .values !
  shifted = x - x_max                          # shape: (2, 3)（广播）
  exp_x = torch.exp(shifted)                   # shape: (2, 3)
  denom = exp_x.sum(dim=-1, keepdim=True)      # shape: (2, 1)
  probs = exp_x / denom                        # shape: (2, 3)，每行之和严格为 1.0
  ```
- **顺便认识两个高频好帮手**（`02_sentiment_classifier.py` 会用到）：
  - `tensor.clamp(min=1.0)`：把小于 `1.0` 的值截断为 `1.0`（防止除零，例如全 `<pad>` 句子长度为 0 时 `summed / lengths` 不炸 `NaN`）。
  - `logits.argmax(dim=-1)`：直接返回最后一维最大值的**下标**（分类预测时不需要先做 Softmax，因为 `exp` 单调递增，最大值位置不变）。
- **高频大坑（几乎每个新手必踩）**：
  - **`x.max(dim=-1)` 返回的是二元组 `(values, indices)`，不是单个 Tensor！**
    - 不传 `dim`：`x.max()` 返回整个张量的全局最大值（单个标量 Tensor）。
    - 传了 `dim`：`x.max(dim=-1, keepdim=True)` 返回 `torch.return_types.max(values=..., indices=...)`，**必须取 `.values` 或 `[0]`** 才能做减法！

---

## 模块 4：自动求导基础（Autograd）

> 运行本节演示：`uv run python phase1/00_pytorch_basics_demo.py --section 4`

### 4.1 为什么需要自动求导？

- **原始问题**：哪怕一个迷你模型也有几万个参数，GPT 级别更是几十亿～数千亿参数。每次预测错了，怎么知道每个参数应该调大还是调小、调多少？手推偏导公式绝对不可能。
- **核心破局**：PyTorch 的 **Autograd（动态计算图）** 就像 Android 的调用链 Trace：只要张量标记了 `requires_grad=True`，它在前向计算中的每一次加减乘除都会被自动记录下来；调用 `loss.backward()` 时，引擎从 `loss` 倒着应用高中微积分的**链式法则**，一次性把每个参数的偏导数（梯度）算出来并存到 `.grad` 属性里。

### 4.2 核心用法与机制拆解

```python
# 1. 声明可学习参数（requires_grad=True 开启追踪）
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(3.0)
y_true = torch.tensor(10.0)

# 2. 前向传播（自动构建计算图）：y_pred = 2*3 + 1 = 7，误差 = (7 - 10)^2 = 9
y_pred = w * x + b
loss = (y_pred - y_true) ** 2

# 3. 反向传播：沿着计算图自动求偏导
loss.backward()
# d(loss)/dw = 2 * (y_pred - y_true) * x = 2 * (-3) * 3 = -18.0
# d(loss)/db = 2 * (y_pred - y_true) * 1 = 2 * (-3) * 1 = -6.0
print(w.grad, b.grad)  # tensor(-18.), tensor(-6.)

# 4. 手动模拟一步梯度下降（必须在 no_grad 下修改参数，且之后要清零梯度）
lr = 0.05
with torch.no_grad():
    w -= lr * w.grad   # w = 2.0 - 0.05 * (-18.0) = 2.9（往正确方向逼近！）
    b -= lr * b.grad   # b = 1.0 - 0.05 * (-6.0)  = 1.3
w.grad.zero_()         # 清空梯度，避免下一轮累加！
b.grad.zero_()
```

#### 为什么必须有 `torch.no_grad()`？

验证/推理阶段我们**只需要结果，不更新参数**。如果不包 `with torch.no_grad():`（或装饰器 `@torch.no_grad()`），PyTorch 仍会傻傻地保存每一层的中间激活值来建计算图——白白浪费大量显存，还拖慢速度。

### 4.3 常见踩坑

1. **忘记清零梯度（`optimizer.zero_grad()` / `.grad.zero_()`）**：
   - PyTorch **默认把每次 `backward()` 的梯度累加到 `.grad` 上**（设计初衷：显存不够时，连续跑 4 个小 Batch 累加梯度再更新一次，等效于 4 倍大 Batch，即 Gradient Accumulation）。
   - 如果正常训练忘了清零，第 10 步的梯度里还混着第 1~9 步的历史残余，模型会剧烈震荡甚至 Loss 爆炸！（后面 Step 3 破坏性实验里你会亲手验证它。）
2. **对非标量张量直接 `.backward()`**：
   - `loss` 必须是单个标量（`shape == ()`）。如果 `loss` 是 `(B,)` 向量，直接调 `.backward()` 会报 `RuntimeError: grad can be implicitly created only for scalar outputs`——先 `.mean()` 或 `.sum()` 即可。
3. **累加日志 Loss 时忘写 `.item()` 导致内存/显存泄漏**：
   - 错误：`total_loss += loss` —— `loss` 带着整张计算图的引用，循环几百个 Batch 后所有历史计算图全被钉死在显存里直到 OOM！
   - 正确：`total_loss += loss.item()`（取出纯 Python `float`，彻底断开计算图）。

---

## 模块 5：神经网络与数据加载核心 API（精准铺垫 `02_sentiment_classifier.py`）

> 运行本节演示：`uv run python phase1/00_pytorch_basics_demo.py --section 5`

这一节把 `02_sentiment_classifier.py` 里从数据加载到模型前向、再到标准训练五步曲的全部核心 API 串成一条清晰流水线。

### 5.1 Android 工程师秒懂的架构映射

| PyTorch 组件 | 解决什么问题 | Android / Kotlin 类比 |
| :--- | :--- | :--- |
| `Dataset` | 定义“总共有多少条数据”和“按索引取第 `i` 条” | 数据仓库 `Repository`（实现 `size` 和 `get(index)`） |
| `DataLoader` + `collate_fn` | 自动打乱、分批、多进程预取；把变长样本补齐拼成一个 Batch 矩阵 | `PagingSource` + 批打包适配器（对齐变长数组） |
| `nn.Module` | 封装网络层与前向逻辑，自动递归注册所有可学习参数并支持 `.to(device)` | `ViewGroup` / Jetpack Compose 组件树（统一管理子状态与生命周期） |
| `nn.Embedding` | 把离散整数 Token ID 映射成稠密可学习向量 | 可梯度更新的 `HashMap<Int, FloatArray>` 查表层 |
| `nn.Linear` + `nn.ReLU` | 线性空间变换 + 非线性激活（赋予拟合复杂边界的能力） | 仿射投影 + 阈值门控（`max(0, x)`） |
| `nn.Dropout` | 训练时随机丢弃部分神经元防止“死记硬背” | 刻意注入的局部故障演练（Chaos Testing） |
| `nn.CrossEntropyLoss` | 将原始分数转概率并与真实类别算交叉熵惩罚 | 可微的“连续打分裁判” |
| `model.train()` / `model.eval()` | 切换“训练模式（开 Dropout）”与“考试模式（关随机性）” | Debug/Chaos 开关 vs Release 确定性执行 |

### 5.2 核心用法与 Shape 追踪

#### (1) `Dataset` + `collate_fn` + `DataLoader`（变长文本动态 Padding）

```python
from torch.utils.data import Dataset, DataLoader

class ToyDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples          # [(token_ids_list, label), ...]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]        # 返回单条样本（长度各不相同）

def collate_fn(batch, pad_id=0):
    seqs, labels = zip(*batch)
    max_len = max(len(s) for s in seqs)
    B = len(seqs)

    # 统一补齐到本 Batch 最长长度 max_len，并用 attention_mask 标记哪些是真词
    input_ids = torch.full((B, max_len), fill_value=pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.float32)
    for i, s in enumerate(seqs):
        input_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        attention_mask[i, :len(s)] = 1.0
    targets = torch.tensor(labels, dtype=torch.long)
    return input_ids, attention_mask, targets

loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
```

- **Shape 变化**：单条变长 `list[int]` → 经 `collate_fn` 打包为 `input_ids: (B, T_max)`（`long`）、`attention_mask: (B, T_max)`（`float32`）、`targets: (B,)`（`long`）。

#### (2) `nn.Module` 搭建分类模型（完整追踪每一步 Shape）

```python
from torch import nn

class MiniTextClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 8, hidden_dim: int = 16, num_classes: int = 2):
        super().__init__()  # 必须写！用于初始化内部参数注册表
        # padding_idx=0: ID 为 0 的 <pad> 向量永远保持全 0 且不参与梯度更新
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.net = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(input_ids)            # (B, T) -> (B, T, D)
        mask = attention_mask.unsqueeze(-1)        # (B, T) -> (B, T, 1)
        summed = (emb * mask).sum(dim=1)           # (B, T, D) -> (B, D)  屏蔽 <pad> 后沿句长求和
        lengths = mask.sum(dim=1).clamp(min=1.0)   # (B, T, 1) -> (B, 1)  统计有效词数防除 0
        pooled = summed / lengths                  # (B, D) / (B, 1) -> (B, D) 广播求真词平均
        logits = self.net(pooled)                  # (B, D) -> (B, num_classes)
        return logits
```

#### (3) 损失函数、优化器与标准训练五步曲

```python
criterion = nn.CrossEntropyLoss()  # 内置 LogSoftmax + NLLLoss，直接收未归一化的 logits！
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

# 训练模式：开启 Dropout 等训练期行为
model.train()
for input_ids, attention_mask, targets in train_loader:
    input_ids, attention_mask, targets = input_ids.to(device), attention_mask.to(device), targets.to(device)

    optimizer.zero_grad()                        # 1. 清空上一轮梯度
    logits = model(input_ids, attention_mask)    # 2. 前向传播 -> (B, 2)
    loss = criterion(logits, targets)            # 3. 计算标量 Loss（targets 必须是 long 且 shape=(B,)）
    loss.backward()                              # 4. 反向传播，计算所有参数的 .grad
    optimizer.step()                             # 5. 优化器根据 .grad 更新参数

# 验证模式：关随机性 + 关计算图（两者缺一不可！）
model.eval()
with torch.no_grad():
    val_logits = model(val_ids, val_mask)
```

### 5.3 常见踩坑

1. **在 `nn.CrossEntropyLoss` 前手动加了 `Softmax`**：
   - `CrossEntropyLoss` 内部已经帮你做了数值稳定的 `LogSoftmax`。如果你自己先 `F.softmax(logits)` 再喂给它，相当于做了一次**双重 Softmax**，会导致梯度严重变小、模型学不动！
   - **铁律**：分类模型最后一层 `Linear` 直接输出原始 `logits`，不要加 `Softmax`。
2. **只写 `model.eval()` 忘写 `torch.no_grad()`（或反过来）**：
   - `model.eval()` 管的是**层的行为**（关 Dropout、固定 BatchNorm 统计量），但**不会关闭 Autograd**（依然白占显存）；
   - `torch.no_grad()` 管的是**不建计算图**，但**不会关闭 Dropout**（验证结果依然随机抖动）。
   - 验证完进入下一个 epoch 训练前，千万别忘了切回 `model.train()`！
3. **调模型写了 `model.forward(x)` 而不是 `model(x)`**：
   - `nn.Module` 重载了 `__call__`，直接写 `model(x)` 才会触发 PyTorch 的前后 Hook 机制。永远写 `model(x)`。
4. **`__init__` 忘写 `super().__init__()` 或用普通 `list` 存子层**：
   - 把多个 `nn.Linear` 放进普通 Python `list`（`self.layers = [nn.Linear(...)]`），PyTorch 注册不到里面的参数，`model.parameters()` 和 `model.to(device)` 都会漏掉它们。正确做法是用 `nn.Sequential` 或 `nn.ModuleList`。
5. **变长样本忘记传 `collate_fn`**：
   - 默认 `DataLoader` 会尝试用 `torch.stack` 把 Batch 内样本直接叠起来，只要两条句子长度不一样，立刻报错 `RuntimeError: stack expects each tensor to be equal size`。

---

## 动手巩固：下一步做什么？

1. **立刻运行演示脚本**，亲眼核对上面 5 个模块的 Tensor 值与 Shape 输出：
   ```bash
   uv run python phase1/00_pytorch_basics_demo.py
   ```
2. **攻克张量手写练习**：打开 [phase1/01_tensor_exercises.py](01_tensor_exercises.py)，对照本教程**模块 1～3**完成 3 个 `TODO` 函数，直到 `3/3 已通过`。
3. **读懂并跑通完整训练脚本**：对照本教程**模块 4～5**精读 [phase1/02_sentiment_classifier.py](02_sentiment_classifier.py)，先跑 `--fast-dev-run`，再去完成 `phase1/README.md` 里的正则化对比与破坏性实验！

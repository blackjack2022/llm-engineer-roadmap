# Phase 1：Python、核心数学与 PyTorch 基础（2～3 周）

> **阶段目标**：完成从 Kotlin/Java 到 Python + PyTorch 张量编程的思维切换，不依赖高层封装库，纯手写一个完整的神经网络训练循环。

---

## 学习内容拆解

### 第 1 周：Python 数据科学栈与张量思维
- **NumPy 核心**：
  - 多维数组（`ndarray`）的 `shape`、`dtype`、`stride` 概念
  - **广播机制（Broadcasting）** 与轴操作（`sum(axis=...)`、`reshape`、`transpose`）——这是后续写 Attention 的核心基本功
- **Pandas & JSONL 处理**：
  - 熟练读取/清洗文本数据集（`.jsonl` / `.parquet`），掌握高效批处理与正则清洗
- **Linux & GPU 环境**：
  - 熟悉 `conda` / `uv` 虚拟环境管理、`tmux` 后台挂起任务、`nvidia-smi` 查看显存与 GPU 利用率

### 第 2 周：深度学习核心数学直觉
不需要从头推导全套传统数理统计，聚焦大模型最常用的 4 个概念：
1. **线性代数**：矩阵乘法维度对齐、点积（Dot Product）作为相似度度量的几何意义。
2. **微积分与反向传播**：复合函数链式法则、梯度下降（SGD / AdamW 的动量与自适应学习率直觉）。
3. **概率与信息论**：Softmax 温度系数（Temperature）对概率分布的影响、**交叉熵损失（Cross-Entropy Loss）**、**KL 散度（KL Divergence）**（后续 RLHF/DPO 核心）。
4. **推荐可视化资源**：3Blue1Brown《线性代数的本质》《深度学习》系列视频。

### 第 3 周：PyTorch 核心实战
- `torch.Tensor` 创建、设备迁移（`.to('cuda')`）、`requires_grad` 与 `autograd` 自动求导机制
- `nn.Module` 编写自定义网络层、`nn.Linear`、`nn.Embedding`、`nn.LayerNorm`
- `Dataset` 与 `DataLoader`（多进程加载、`collate_fn` 动态 Padding）
- 标准训练循环五步曲：
  1. `optimizer.zero_grad()`
  2. `outputs = model(inputs)`
  3. `loss = criterion(outputs, targets)`
  4. `loss.backward()`
  5. `optimizer.step()`

---

## 本阶段必做实战任务

1. **张量维度练习**：手写实现 Batch 矩阵乘法、Mask 填充（`masked_fill`）和 Softmax，不用 `F.softmax` 验证结果一致。
2. **独立训练项目**：使用 PyTorch 从零写一个文本情感分类模型（如 Embedding + Mean Pooling + MLP 或简单 TextCNN），跑通训练集/验证集，画出 Loss 与 Accuracy 曲线，观察过拟合现象并尝试用 Dropout / Weight Decay 缓解。

---

## 验收标准
- [ ] 能不查文档手写出标准的 PyTorch `Dataset` + `DataLoader` + 训练/验证循环。
- [ ] 看到任意报错的张量维度不匹配（Shape Mismatch），能迅速定位是哪一维没有对齐。
- [ ] 理解训练时为什么需要 `model.train()` 和 `model.eval()` + `with torch.no_grad():`。

# Phase 1 实战工作区（第一性原理完整渐进版）

对应学习计划：[phases/phase1-python-pytorch-math.md](../phases/phase1-python-pytorch-math.md) ｜ 学习方法：[docs/feynman-study-plan.md](../docs/feynman-study-plan.md) ｜ 教学铁律：[AGENTS.md](../AGENTS.md)

> **核心设计**：严格执行 **“学 1 小节 → 跑 1 小节演示 → 立刻通关该小节练习”**（所有演示与微操均支持 `--section K` 1:1 逐节验收），彻底杜绝“光看 demo 不动手”。

---

## 全流程总览（Step 0 → Step 8）

| 步骤 | 文件 | 学什么 / 练什么 | 逐节闭环命令（演示 + 立刻练习） |
| :--- | :--- | :--- | :--- |
| **Step 0** | [check_env.py](check_env.py) | 环境与 GPU（Codespaces CPU / 家里 5060 Ti `sm_120`）校验 | `uv run python phase1/check_env.py` |
| **Step 1** | [00_mental_model.md](00_mental_model.md) | **零基础概念总骨架**：5 块地基积木 + `train_loss`/`val_loss` 拆解 + 点积 / 温度系数 / KL 散度 | 纯阅读（约 15 分钟，零未定义术语） |
| **Step 2** | [00_python_for_kotlin_devs.md](00_python_for_kotlin_devs.md)<br>[00_python_basics_demo.py](00_python_basics_demo.py)<br>[00_python_drills.py](00_python_drills.py) | **AI 核心 Python 速成（5 节 1:1 闭环）**：`f-string`/`**kwargs`、`zip(*batch)`、切片 `[:-1]`/`0::2`、推导式、`__getitem__`/`__call__` | 每节 `K=1..5` 成对跑：<br>`uv run python phase1/00_python_basics_demo.py --section K`<br>`uv run python phase1/00_python_drills.py --section K`（全通 7/7） |
| **Step 3** | [00_data_and_math_demo.py](00_data_and_math_demo.py)<br>[00_data_and_math_drills.py](00_data_and_math_drills.py) | **数据与数学直觉（4 节 1:1 闭环）**：NumPy 轴操作/广播、JSONL 清洗去重、点积与链式法则手算、温度系数与 KL 散度 | 每节 `K=1..4` 成对跑：<br>`uv run python phase1/00_data_and_math_demo.py --section K`<br>`uv run python phase1/00_data_and_math_drills.py --section K`（全通 6/6） |
| **Step 4** | [00_pytorch_basics.md](00_pytorch_basics.md)<br>[00_pytorch_basics_demo.py](00_pytorch_basics_demo.py)<br>[01a_micro_drills.py](01a_micro_drills.py) | **PyTorch 核心 API 基础（5 节 1:1 闭环）**：Tensor/设备、`stride`/广播、`triu`/掩码、Autograd、`LayerNorm`/MLP | 每节 `K=1..5` 成对跑：<br>`uv run python phase1/00_pytorch_basics_demo.py --section K`<br>`uv run python phase1/01a_micro_drills.py --section K`（全通 7/7） |
| **Step 5** | [01a_micro_drills.py](01a_micro_drills.py) | **PyTorch 微操总复测**：一次性复测模块 1～5 全部 7 道热身微操 | `uv run python phase1/01a_micro_drills.py`（目标 7/7） |
| **Step 6** | [01_tensor_exercises.py](01_tensor_exercises.py) | **核心张量算子手写**：`batch_matmul`、Causal Mask、稳定 Softmax（支持 `--section 1..3` 逐题校验） | `uv run python phase1/01_tensor_exercises.py --section 1`（1~3 / all） |
| **Step 7** | [02a_train_loop_practice.py](02a_train_loop_practice.py) | **5 关分步手写训练循环**：`Dataset` → `collate_fn` → `forward` → 五步训练 → 验证循环 | `uv run python phase1/02a_train_loop_practice.py`（目标 5/5） |
| **Step 8** | [02_sentiment_classifier.py](02_sentiment_classifier.py) | **完整参考项目**：最优权重保存（早停）、曲线绘图、新句子推理试玩与破坏性实验 | 见下方 CPU / GPU 实战命令 |

---

## 怎么看懂 Step 8 的训练日志？

运行训练脚本后，你会看到类似下面的 4 个指标（详细原理见 [00_mental_model.md](00_mental_model.md) 第 5 节）：
```text
Epoch 20/20 | train_loss=0.0521 train_acc=0.985 | val_loss=0.2140 val_acc=0.931
```
- **`train_loss` / `train_acc`**：在**训练集（平时刷的习题册）**上的误差扣分（越低越好）和答对率（越高越好）。
- **`val_loss` / `val_acc`**：在**验证集（模拟考卷，不调旋钮）**上的误差扣分和答对率。
- **核心体检口诀**：如果 `train_loss` 继续猛降，但 **`val_loss` 见底反弹上升**，说明开始**过拟合（死记硬背）**，应当保留 `val_loss` 最低那一轮的最优权重（脚本已自动跟踪最佳轮次，可用 `--save-ckpt` 存盘）。

---

## Step 8 实战命令与破坏性实验（Break-it Tests）

### 1. 上班在公司（GitHub Codespaces · CPU）
几秒内跑通训练、查看最优权重轮次并体验真实句子推理：
```bash
uv run python phase1/02_sentiment_classifier.py --fast-dev-run
uv run python phase1/02_sentiment_classifier.py --epochs 15 --predict "this update is really smooth and fast"
```

### 2. 下班在家里（WSL2 · RTX 5060 Ti 16GB）
对比“无正则化” vs “Dropout + Weight Decay”曲线，并保存 `val_loss` 最低的最优权重：
```bash
# Baseline（关闭正则化，观察过拟合）
uv run python phase1/02_sentiment_classifier.py --epochs 40 --dropout 0.0 --weight-decay 0.0 --save-plot outputs/baseline_curves.png

# 正则化对比 + 保存最优 Checkpoint
uv run python phase1/02_sentiment_classifier.py --epochs 40 --dropout 0.3 --weight-decay 1e-2 --save-plot outputs/reg_curves.png --save-ckpt outputs/best_sentiment.pt
```

### 3. 必做破坏性实验（费曼验收：先预测后果，再故意改坏验证！）
- **实验 A（极端学习率）**：
  ```bash
  uv run python phase1/02_sentiment_classifier.py --epochs 20 --lr 10.0   # 预测：震荡/炸裂？
  uv run python phase1/02_sentiment_classifier.py --epochs 20 --lr 1e-6   # 预测：原地不动？
  ```
- **实验 B（注释 `optimizer.zero_grad()`）**：临时注释 `train_one_epoch` 中的 `optimizer.zero_grad()`，观察历史梯度累加引发的 `train_loss` / `val_loss` 异常（测完还原）。
- **实验 C（屏蔽 `attention_mask`）**：把 `attention_mask` 改为全 1，观察 `<pad>` 占位符拉偏均值后 `val_acc` 的变化（测完还原）。

---

## 支持扩展自己的数据集
支持传入自定义 `.jsonl` 文件（每行 `{"text": "...", "label": 0 或 1}`）：
```bash
uv run python phase1/02_sentiment_classifier.py --data-jsonl data/my_sentiment.jsonl --epochs 20
```

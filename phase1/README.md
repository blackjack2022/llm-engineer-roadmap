# Phase 1 实战工作区（第一性原理完整渐进版）

对应学习计划：[phases/phase1-python-pytorch-math.md](../phases/phase1-python-pytorch-math.md) ｜ 学习方法：[docs/feynman-study-plan.md](../docs/feynman-study-plan.md) ｜ 教学铁律：[AGENTS.md](../AGENTS.md)

> **核心设计**：严格按 **“先立概念骨架 → 再补 AI 核心 Python 语法与微操 → 再看数据与数学直觉 → 再学 PyTorch API 演示 → 再做 3 行微操热身 → 再挑战核心张量题 → 再分步手写训练循环 → 最后精读完整项目与做破坏性实验”** 铺平每一步，绝不跳级。

---

## 全流程总览（Step 0 → Step 8）

| 步骤 | 文件 | 学什么 / 练什么 | 运行 / 阅读命令 |
| :--- | :--- | :--- | :--- |
| **Step 0** | [check_env.py](check_env.py) | 环境与 GPU（Codespaces CPU / 家里 5060 Ti `sm_120`）校验 | `uv run python phase1/check_env.py` |
| **Step 1** | [00_mental_model.md](00_mental_model.md) | **零基础概念总骨架**：5 块地基积木 + `train_loss`/`val_loss` 拆解 + 点积 / 温度系数 / KL 散度 | 纯阅读（约 15 分钟，零未定义术语） |
| **Step 2** | [00_python_for_kotlin_devs.md](00_python_for_kotlin_devs.md)<br>[00_python_basics_demo.py](00_python_basics_demo.py)<br>[00_python_drills.py](00_python_drills.py) | **给 Kotlin 工程师的 AI 核心 Python 速成**：切片 `[:-1]`/`0::2`、`zip(*batch)`、`df[[...]]` 重载、推导式、`__call__`/`with` 与 4 大踩坑 | `uv run python phase1/00_python_basics_demo.py --section 1`（1~5）<br>`uv run python phase1/00_python_drills.py`（目标 6/6） |
| **Step 3** | [00_data_and_math_demo.py](00_data_and_math_demo.py) | **第 1～2 周实操演示**：NumPy `stride`/轴操作/广播 + Pandas/JSONL 清洗 + 链式法则手算对照 + 温度系数 & KL 散度 | `uv run python phase1/00_data_and_math_demo.py --section 1`（1~4） |
| **Step 4** | [00_pytorch_basics.md](00_pytorch_basics.md)<br>[00_pytorch_basics_demo.py](00_pytorch_basics_demo.py) | **PyTorch 核心 API 基础**（5 大模块，含 `stride` 图解、`LayerNorm`、`state_dict` 保存加载） | `uv run python phase1/00_pytorch_basics_demo.py --section 1`（1~5） |
| **Step 5** | [01a_micro_drills.py](01a_micro_drills.py) | **6 道 1～5 行 PyTorch 微操热身题**（填平“看懂演示”到“独立手写”的断层） | `uv run python phase1/01a_micro_drills.py`（目标 6/6） |
| **Step 6** | [01_tensor_exercises.py](01_tensor_exercises.py) | **核心张量算子手写**：`batch_matmul`、Causal Mask、稳定 Softmax | `uv run python phase1/01_tensor_exercises.py`（目标 3/3） |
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

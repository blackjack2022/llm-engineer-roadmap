# 学习进度与实验日志（Progress & Experiment Log）

> 建议每次完成一个阶段任务或跑完一次训练实验，在这里记录关键指标、踩坑总结和下一步计划。

---

## 当前断点（Hand-off，每次结束前花 2 分钟更新并 `git push`）

- **当前阶段**：Phase 1 - 环境初始化与张量思维练习
- **刚刚完成**：配置好 GitHub Codespaces (CPU) + 家里 WSL2 RTX 5060 Ti (`cu128`) 双端无缝脚手架
- **下次第一步**：运行 `uv run python phase1/check_env.py` 验证环境，然后完成 `phase1/01_tensor_exercises.py` 中的 3 个张量练习
- **运行环境 / 数据位置**：Codespaces (CPU) / 家里 WSL2 (RTX 5060 Ti 16GB)

---

## 阶段打卡

| 日期 | 所属阶段 | 完成内容 | 核心收获 / 踩坑记录 |
| :--- | :--- | :--- | :--- |
| YYYY-MM-DD | Phase 1 | 初始化学习计划仓库 | 确立学习路线与每周节奏 |

---

## 实验对比记录模板（Phase 2～5 使用）

### 实验 #[编号]：[实验名称，如 Qwen2.5-3B LoRA 垂类微调]
- **日期**：YYYY-MM-DD
- **硬件环境**：如 1x RTX 4090 (24GB)
- **基座模型**：
- **数据集**：训练集条数 / 测试集条数 / 数据配比
- **关键超参**：`lr`、`batch_size`、`lora_r`、`epochs`
- **评测结果**：
  - Baseline 指标：
  - 实验后指标：
- **Bad Case 分析与下一步改进**：

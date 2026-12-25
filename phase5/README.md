# Phase 5 实战工作区：端侧大模型与 Android 部署

对应学习计划：[phases/phase5-ondevice-llm-android.md](../phases/phase5-ondevice-llm-android.md) ｜ 学习规范：[AGENTS.md](../AGENTS.md)

> **本阶段定位**：把你的 **Android / Kotlin / NDK 底层工程功底** 与 **大模型微调、蒸馏、量化压缩能力** 深度融合，打造“数据构造 → 小模型蒸馏 → 量化压缩 → Android 真机离线推理与 Profiler 压测”的简历差异化王牌项目。

---

## 文件说明

| 文件 | 对应步骤 / 任务 | 运行 / 阅读方式 |
| :--- | :--- | :--- |
| `00_mental_model.md` | **Step 1**：端侧大模型第一性原理总骨架（物理瓶颈、解码带宽公式、蒸馏、量化与 Android 工程） | 精读并完成文末费曼自检 |
| `00_quantization_and_perf_demo.py` | **Step 2 & 3（学）**：4 段式可运行演示（对称量化与离群值灾难、分组量化、端侧资源与 KV Cache 估算、知识蒸馏） | `uv run python phase5/00_quantization_and_perf_demo.py --section 1` |
| `01_quantization_exercises.py` | **Step 2 & 3（练）**：与演示 1:1 对应的 4 小节共 5 道手写练习（支持 `--section 1..4/all` 与 `--cpu`） | `uv run python phase5/01_quantization_exercises.py --section 1` |
| `02_android_llamacpp_guide.md` | **Step 4 & 5**：家里 RTX 5060 Ti 蒸馏量化 + Android NDK / JNI / `llama.cpp` 真机部署与压测手册 | 按阶段 A → B → C 实战落地 |

---

## 推荐渐进学习路线（Step 0 → Step 5）

### Step 0：环境自检
确认 Python、PyTorch 与当前算力设备（公司 Codespaces CPU 或家里 RTX 5060 Ti CUDA）正常：
```bash
uv run python phase1/check_env.py
```

### Step 1：建立端侧大模型的第一性原理直觉
先不碰 C++ 编译，精读 [00_mental_model.md](00_mental_model.md)，按顺序打通 5 块积木：
1. 手机跑大模型的三大物理死穴（RAM/LMK 低内存杀手、内存带宽、温控降频）
2. 端侧核心物理公式：`Tokens/s ≈ 手机内存带宽 / 模型权重字节数`
3. 知识蒸馏（黑盒 CoT 蒸馏 vs 白盒软标签 KL 蒸馏）
4. 量化的本质、离群值灾难与分组量化（`GGUF Q4_K_M` / `AWQ` / `GPTQ`）
5. Android 端侧推理工程（`mmap` 零拷贝内存映射 vs `read()`、JNI + `callbackFlow`、大小核绑核、KV Cache 权衡）

### Step 2 & Step 3（1:1 闭环）：学 1 节原理演示 → 立刻练 1 节手写题
本阶段零外部大模型下载、纯 CPU 几秒可跑完。**不要一口气看完 4 节演示再回头刷题**——请严格按下方 4 步对照表，每跑完 1 节演示看清数值规律，立刻打开 [01_quantization_exercises.py](01_quantization_exercises.py) 闭卷手写并判题，打通一节再进下一节：

| 步数 / 小节 | 本节核心内容与对应手写题 | ① 先跑演示（看清原理与数值） | ② 立刻动手校验（闭卷手写 + 自动判题） |
| :--- | :--- | :--- | :--- |
| **第 1 步（Section 1）** | 对称 INT8/INT4 量化与单离群值（Outlier）灾难<br>练习 1A/1B：`symmetric_quantize_int8` & `dequantize_int8` | `uv run python phase5/00_quantization_and_perf_demo.py --section 1` | `uv run python phase5/01_quantization_exercises.py --section 1` |
| **第 2 步（Section 2）** | Group-wise 分组 INT4 拯救离群值与真实压缩比<br>练习 2：`groupwise_fake_quantize_int4` | `uv run python phase5/00_quantization_and_perf_demo.py --section 2` | `uv run python phase5/01_quantization_exercises.py --section 2` |
| **第 3 步（Section 3）** | 手机端侧权重体积、KV Cache（键值缓存）显存与解码速度上限<br>练习 3a：`estimate_mobile_llm_budget` + 练习 3b：`estimate_kv_cache_gb` | `uv run python phase5/00_quantization_and_perf_demo.py --section 3` | `uv run python phase5/01_quantization_exercises.py --section 3` |
| **第 4 步（Section 4）** | 白盒知识蒸馏：纯硬标签 vs 带 $T^2$ 缩放软标签 KL（$T^2$ 用于抵消 `logits / T` 导致的软标签梯度缩小）<br>练习 4：`distillation_loss` | `uv run python phase5/00_quantization_and_perf_demo.py --section 4` | `uv run python phase5/01_quantization_exercises.py --section 4` |

> **小贴士**：
> - 在公司 GitHub Codespaces（纯 CPU）或需要强制对比 CPU 设备时，上述任意命令末尾均可追加 `--cpu`（例如 `uv run python phase5/01_quantization_exercises.py --section 1 --cpu`）。
> - 4 个小节逐一打通后，运行一次全量验收（目标：`5/5 已通过`）：
> ```bash
> # 全量重跑 4 节演示（可选复习）
> uv run python phase5/00_quantization_and_perf_demo.py --section all
>
> # 全量校验全部 5 项手写练习（--section 默认即为 all）
> uv run python phase5/01_quantization_exercises.py --section all
> ```

### Step 4：小模型蒸馏与 GGUF 多位宽量化（家里 RTX 5060 Ti 16GB）
按照 [02_android_llamacpp_guide.md](02_android_llamacpp_guide.md) 的 **阶段 A**：
- 选定 1.5B～3B 端侧基座（如 `Qwen2.5-1.5B-Instruct` 或 `Llama-3.2-1B-Instruct`），用大模型教师生成的垂直场景推理数据完成微调；
- 将模型转换为 GGUF 格式，并量化为 `Q8_0`、`Q4_K_M`、`Q4_0`（以及对比用的 `Q2_K`）；
- 在同一份验证集上记录 **文件体积 vs 困惑度（PPL，衡量模型猜下一词有多拿不准，越低越好）/ 任务准确率** 对比表。

### Step 5：Android 真机部署与性能 Profiling（Android Studio + 真机 ADB）
按照 [02_android_llamacpp_guide.md](02_android_llamacpp_guide.md) 的 **阶段 B & 阶段 C**：
- 用 Android NDK CMake 交叉编译 `arm64-v8a` 版 `llama.cpp`（开启 `dotprod` / `i8mm` 硬件向量指令，否则退回慢速标量指令）；
- 编写 JNI 桥接层与 Kotlin `callbackFlow` 流式输出封装，确保退出页面时释放 Native 内存；
- 用 `adb shell dumpsys meminfo` 和日志埋点采集 **加载耗时、TTFT（首字延迟）、Tokens/s、峰值 PSS（真实物理内存总账）/ Native Heap（C++ 私有堆，两者对照看 `mmap` 是否生效）**，并完成全部 3 个真机破坏性实验。

---

## 上班 / 下班双端分工速查

### 上班在公司（GitHub Codespaces · CPU）
适合做**不依赖大显卡与真机**的算法理解、代码编写与源码精读：
```bash
# 1. 按“学 1 节 → 练 1 节”节奏逐节打通（示例：Section 1，可依次替换为 2 / 3 / 4）
uv run python phase5/00_quantization_and_perf_demo.py --section 1 --cpu
uv run python phase5/01_quantization_exercises.py --section 1 --cpu

# 2. 全部完成后全量验收（目标 5/5 已通过）
uv run python phase5/01_quantization_exercises.py --section all --cpu

# 3. 编写/完善评测脚本、Kotlin UI 与 JNI 接口层代码、精读 llama.cpp 的 ggml-quants.c 与 llama.cpp 源码
```

### 下班在家里（WSL2 RTX 5060 Ti 16GB + Android 真机）
适合做**需要 GPU 算力、大文件量化与真机硬件 Profiling** 的重活：
```bash
# 1. 在 RTX 5060 Ti 上跑小模型蒸馏微调与 GGUF 多位宽量化
# 2. Android Studio 编译 arm64-v8a .so，通过 adb push 模型到真机私有目录
# 3. 跑真机 ADB 内存监控与 3 组破坏性实验，导出性能曲线与 Benchmark 表格
```

> **仓库安全提醒**：严禁把 `*.gguf`、`*.safetensors`、`*.pt` 模型权重文件或超大 `.so` 二进制提交到 Git 仓库（`.gitignore` 已忽略常见权重格式，提交前请再次确认）。

---

## 破坏性实验清单（Break-it Tests）

遵循费曼检验法：**每次实验前先写出你的预测，再运行验证并解释偏差**。

### 离线 Python 侧（公司 CPU 即可完成）
1. **单离群值毁灭实验**：在 `00_quantization_and_perf_demo.py --section 1` 中，观察仅仅 1 个数值 `50.0` 如何把整行 `[-0.5, 0.5]` 的正常权重在 INT4 下全部碾成 `0`。
2. **蒸馏温度缩放实验**：在 `01_quantization_exercises.py` 通过后，临时把 `distillation_loss` 中的 `* (temperature ** 2)` 删掉，观察 $T=4.0$ 时软标签梯度被缩小 16 倍对训练的影响（验证后记得还原）。

### Android 真机侧（详见 `02_android_llamacpp_guide.md` 阶段 C）
3. **量化位宽极限对比（`Q8_0` vs `Q4_K_M` vs `Q2_K`）**：预测谁的解码速度最快、谁会开始胡言乱语（复读机/逻辑崩塌）。
4. **线程数与大小核对比（8 线程全开 vs 仅绑 4 大核）**：预测为什么“线程开满”反而可能让 `Tokens/s` 下降、机身更快发烫降频。
5. **上下文窗口压力对比（`n_ctx=1024` vs `4096` vs `8192`）**：预测 `Native Heap` / `PSS` 暴涨幅度、TTFT 变慢幅度，以及何时触发系统 LMK 杀进程。

---

## 简历王牌项目验收标准

完成 Phase 5 时，你的个人开源项目仓库应具备以下可展示的硬核交付物：
- [ ] **算法闭环**：清晰的垂直场景（如离线日程结构化提取 / 离线文档问答）黑盒蒸馏数据构造与微调脚本，给出“原始小模型 vs 微调小模型”的量化评测提升。
- [ ] **压缩对比表**：同一评测集下 `FP16` / `Q8_0` / `Q4_K_M` / `Q4_0` / `Q2_K` 的 **模型体积、精度损失、真机解码速度** 完整 Benchmark 表格。
- [ ] **Android 工程落地**：可运行的 Kotlin + JNI + `llama.cpp` 离线 Demo App，支持流式吐字、中断生成、`mmap` 加载与无 Native 内存泄漏的生命周期管理。
- [ ] **真机 Profiling 报告**：包含实测机型芯片（如骁龙 8 Gen 3 / 天玑 9300）、模型加载耗时、TTFT、Tokens/s、峰值 PSS/Native Heap 曲线，以及 3 组破坏性实验的结论与调优收益。

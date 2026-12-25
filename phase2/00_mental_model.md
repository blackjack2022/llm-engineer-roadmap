# Phase 2 第一性原理概念总骨架：从零看透 Transformer 与现代 GPT

> **阅读建议**：不要把本文当“数学字典”背诵。请按顺序一站一站往下读，每一站都是为了解决上一站撞上的死胡同。读完对应章节后，立刻按 **“看 1 节演示 → 写 1 节算子 → 跑 1 节校验（1:1 闭环）”** 顺序运行 `phase2/00_components_demo.py --section K` 与 `phase2/01_attention_exercises.py --section K`，亲手把直觉变成代码肌肉记忆。

---

## 第 1 站：为什么不能只用 Mean Pooling 或循环神经网络（RNN）？

在 Phase 1 的情感分类任务里，我们把一句话里每个词的向量直接取平均值（Mean Pooling，平均池化）来代表整句话。为什么到了“生成一段连贯文字”的任务里，这招彻底行不通了？

1. **原始问题是什么？**
   语言里的每个词，意思强烈依赖**上下文**和**语序**。比如“**苹果**手机很好用”和“我吃了一个**苹果**”，以及“猫咬了狗”和“狗咬了猫”。我们需要让每个词都能根据句子里的其他词，动态更新自己的理解。
2. **最朴素的笨办法是什么？为什么行不通？**
   - **笨办法 A（平均池化 Mean Pooling）**：把所有词向量加起来求平均。死穴是**丢掉了语序**（“猫咬狗”和“狗咬猫”算出来一模一样），而且所有词权重相等，关键动词被大量虚词稀释。
   - **笨办法 B（循环神经网络 RNN，Recurrent Neural Network）**：像人逐字读书一样，从左到右一次读 1 个词，把历史记忆塞进一个固定长度的隐藏状态向量里往下传。死穴有两个：
     1. **无法并行计算**：算第 100 个词必须干等第 99 个词算完，GPU 里几千个算力核心只能排队摸鱼；
     2. **长距离遗忘**：几千字前的线索塞进固定大小的内存槽，传到后面早就被冲淡了。
3. **一句话核心本质**
   别再排单队一个传一个了——**让句子里的每一个词，同时直接和其他所有词两两“对话”，按相关性动态加权汇总信息。**
4. **Android 工程类比**
   - RNN 像是在单线程里用 `for` 循环串行遍历链表，每一步都依赖上一步结果，根本用不上多核；
   - 而接下来要登场的机制，相当于把整条消息列表直接放进一个支持并发全表检索的内存矩阵，所有位置一步到位同时算完。

---

## 第 2 站：自注意力机制（Self-Attention）与 Q / K / V

为了实现“每个词直接向全句所有词查资料”，研究者发明了 **Self-Attention（自注意力机制）**，并把每个词拆出了三个角色：**Q（Query，查询）**、**K（Key，键）**、**V（Value，值）**。

1. **原始问题是什么？**
   假设句子是 `"我 爱 写 代码"`，当模型处理 `"写"` 这个词时，怎么知道它该重点关注 `"我"`（谁在写）和 `"代码"`（写什么），而少关注不相关的词？
2. **最朴素的笨办法是什么？为什么行不通？**
   直接拿两个词的原始词向量算相似度（**点积 Dot Product**：对应位置数字两两相乘再相加；比如同方向的 `[1, 0] · [2, 0] = 2` 分数大，垂直无关的 `[1, 0] · [0, 1] = 0` 分数小），然后按相似度对原始词向量加权求和。死穴是：**“一个词想找什么”和“它能提供什么信息”往往不是一回事**。比如动词 `"写"` 想找的是“动作对象（名词）”，但它自身提供给别人的信息是“这是一个动作”。如果用同一个向量既当提问者又当回答者，表达能力被锁死了。
3. **一句话核心本质**
   给每个词的向量分别乘以三个**可学习的权重矩阵**（训练时由误差自动微调的变换表）$W_Q, W_K, W_V$，变出三个“分身”：
   - **Query（Q，查询向量）**：我现在想找什么信息？（“谁是我要操作的对象？”）
   - **Key（K，键向量）**：我贴在脑门上的索引标签是什么？（“我是一个名词/宾语”）
   - **Value（V，值向量）**：如果你选中了我，我实际交付给你的干货内容是什么？
   然后用当前词的 $Q$ 去和全句每个词的 $K$ 做点积打分，再经过 **Softmax**（因为原始点积分数可能是 `-100` 或 `+500`，不能直接当百分比用；Softmax 先做指数 $e^x$ 全部转正并放大高分差距，再除以总和，把任意实数压成 **0~1 之间且相加严格等于 1 的概率权重**），最后按权重把各个词的 $V$ 加权汇总成当前词的新表示。
4. **Android / 生活类比**
   这几乎就是 **带模糊匹配的 `HashMap` / 搜索引擎**：
   - `HashMap.get(query)` 是精确命中 1 个键；
   - Self-Attention 是“软查询（Soft Lookup）”：拿你的 `Query` 和表里所有 `Key` 算匹配度（比如 70%、20%、10%），再把对应的 `Value` 按 `0.7 * V1 + 0.2 * V2 + 0.1 * V3` 融合成最终结果。

### 小数字直觉手算
假设句子只有 2 个词（`"写"` 和 `"代码"`），单个向量的维度（元素个数）$d_k = 2$（`d` = dimension 维度，`k` = Key/Query）：
- 词 1（`"写"`）的查询 $q_1 = [1, 0]$
- 两个词的键 $k_1 = [1, 0]$（自己）、$k_2 = [2, 0]$（`"代码"`）
- 两个词的值 $v_1 = [10, 0]$、$v_2 = [0, 20]$
- 算匹配分数（点积）：$q_1 \cdot k_1 = 1\times1 + 0\times0 = 1$，$q_1 \cdot k_2 = 1\times2 + 0\times0 = 2$
- 经 Softmax 变成概率权重：$e^1 \approx 2.72$，$e^2 \approx 7.39$，总和 $\approx 10.11$ → 权重 $\approx [0.27, 0.73]$
- 加权汇总输出：$0.27 \times [10, 0] + 0.73 \times [0, 20] = [2.7, 14.6]$——`"写"` 成功把 73% 的 `"代码"` 语义融合进了自己！

---

## 第 3 站：为什么要除以 $\sqrt{d_k}$？（Scaled Dot-Product Attention）

在写 Self-Attention 代码时，你会看到分数矩阵总会多除一个 $\sqrt{d_k}$（缩放点积注意力，Scaled Dot-Product Attention），其中 $d_k$ 是单个头里 $Q$ 和 $K$ 向量的维度。这绝不是拍脑袋凑的系数。

1. **原始问题是什么？**
   当向量维度 $d_k$ 很大时（例如现代大模型常见的 `64` 或 `128`），训练很容易突然“学不动”（梯度消失）。
2. **最朴素的笨办法是什么？为什么行不通？**
   直接把 $Q K^T$（这里 $K^T$ 是把 $K$ 的行和列互换的**转置**操作：因为 $Q$ 和 $K$ 的形状都是 `(词数, d_k)`，直接相乘维度对不上；把 $K$ 转置成 `(d_k, 词数)` 后，才能算出 `(词数, 词数)` 的两两打分表）丢进 Softmax。死穴在于**方差随维度线性放大**：
   - **方差（Variance）** 衡量一堆数字波动得有多猛（方差越大，数字越容易飙到极大的正数或负数；**标准差**是方差开根号，表示平均偏离幅度）；
   - 假设 $q$ 和 $k$ 每个元素都是均值 `0`、方差 `1` 的随机数；
   - 两个长度 $d_k = 100$ 的向量做点积，是 100 对乘积相加，结果的方差会暴涨到 `100`（标准差变成 `10`），分数动辄出现 `+20` 和 `-15`。
   - Softmax 里面有指数 $e^x$：$e^{20} \approx 4.85 \times 10^8$，直接把最大那一项压成 `0.999999`，其余全压成 `0.000000`。此时 Softmax 处于极度**饱和区**（改一点输入，输出几乎卡死不动，也就是**导数几乎为 0**），反向传播的“纠错信号（梯度）”直接断流。
3. **一句话核心本质**
   把点积结果除以 $\sqrt{d_k}$，就能把分数的方差精准拉回 `1`，让 Softmax 始终工作在有梯度的温和区间。
4. **Android / 生活类比**
   就像图像或音频信号进放大器前必须做**自动增益控制（AGC）**：麦克风路数一多音量直接爆表削波（Clipping），所有细节全变成刺耳的满格方波；先按通道数的平方根衰减回标准电平，后续处理器才能分辨细腻差别。

### 简洁公式
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

> **配套实验**：运行 `uv run python phase2/00_components_demo.py --section 2`，亲眼对比 `d_k = 512` 缩放前后 Softmax 权重的尖峰差异。

---

## 第 4 站：因果掩码（Causal Mask）与下一个词预测（Next-Token Prediction）

GPT 这类**自回归语言模型（Autoregressive / Causal Language Model）**的核心训练目标非常纯粹：**给定前面所有词，预测紧接着的下一个词（Next-Token Prediction）**。

1. **原始问题是什么？**
   训练时我们有一整句话 `"我 爱 写 代码"`，想利用 GPU 一次性并行算出：
   - 看 `"我"` → 预测 `"爱"`
   - 看 `"我 爱"` → 预测 `"写"`
   - 看 `"我 爱 写"` → 预测 `"代码"`
   但如果直接用全连接的 Self-Attention，位置 0（`"我"`）就能直接看到位置 1（`"爱"`）的 $K$ 和 $V$——相当于考试时直接瞄了右边同桌的答案，训练 **Loss（损失，衡量“预测错得有多离谱”的扣分，越小越好）** 瞬间归零，真上考场（生成新文本）时一问三不知。
2. **最朴素的笨办法是什么？为什么行不通？**
   - 笨办法：训练时也像 RNN 一样，把长度为 $T$ 的句子拆成 $T$ 条样本分别跑 $T$ 次**前向传播**（从输入算出预测结果的一趟计算）。死穴是计算量暴增 $T$ 倍，完全浪费了 Transformer 的并行优势。
   - 另一个常见错误：在 Softmax **之后**把未来位置强行清零。死穴是清零后这一行概率加起来不再等于 `1`，破坏了概率分布。
3. **一句话核心本质**
   在 Softmax **之前**，把分数矩阵里“右上角（列号 $j >$ 行号 $i$，即未来位置）”全部填成负无穷 $-\infty$（这就是 **Causal Mask，因果掩码 / 下三角掩码**）。经过 Softmax 后，$e^{-\infty} = 0$，未来词的权重严格为 `0`，且可见历史词的权重之和依然严格等于 `1`。
4. **Android / 生活类比**
   就像给每个位置的考生左右两侧立起**单向挡板**：你只能回头看自己已经写过的历史草稿（下三角 + 对角线），绝对看不到后面还没考到的题目（上三角被 $-\infty$ 彻底屏蔽）。

### 训练时的错位对齐（Shift by 1）
先提前剧透一个概念：**token（词元）** 是文字切分后的最小积木块，**token ID** 是它在词表里的整数编号（详见第 9 站）。假设一条序列的 token IDs 是 `[10, 20, 30, 40, 50]`（切片里 `:` 表示保留全部批次，`:-1` 表示去掉最后一个，`1:` 表示去掉第一个）：
- 模型输入 `input_ids = seq[:, :-1]` → `[10, 20, 30, 40]`
- 标准答案 `targets   = seq[:, 1:]`  → `[20, 30, 40, 50]`
- 位置 0 输入 `10` 预测 `20`，位置 1 输入 `10, 20` 预测 `30`……一次前向传播同时产生 $T-1$ 份**监督信号**（用来对照纠错的“标准答案”）！

> **本节 1:1 实战闭环（Section 2）**：先运行 `uv run python phase2/00_components_demo.py --section 2` 观察缩放打分与因果掩码，再立刻完成 `phase2/01_attention_exercises.py` 中的 `scaled_dot_product_attention` 并运行 `uv run python phase2/01_attention_exercises.py --section 2`。

---

## 第 5 站：多头注意力（MHA，Multi-Head Attention）

1. **原始问题是什么？**
   一句话里同时存在多种截然不同的关系。比如 `"小明把他的电脑借给了小红，因为它坏了"`，`"它"` 需要从指代关系看 `"电脑"`，同时从语法动作看 `"借给"`。如果只有 1 组注意力权重，所有关系被迫挤在同一张权重表里互相打架。
2. **最朴素的笨办法是什么？为什么行不通？**
   把单个头做大几倍、或者干脆独立跑 8 个完整模型再拼接。死穴是前者依然只有 1 组 Softmax 分布（只能聚焦一处），后者计算量和参数量直接翻 8 倍。
3. **一句话核心本质**
   **不增加总维度，而是把总维度 $d_{\text{model}}$（模型里每个词向量的总长度）切成 $H$ 份（每份维度 $d_k = d_{\text{model}} / H$），并行跑 $H$ 套独立的注意力计算，最后把 $H$ 份结果再拼回 $d_{\text{model}}$。** 这就是 **MHA（Multi-Head Attention，多头注意力）**。
4. **Android / 生活类比**
   就像在手机上同时开 8 个轻量子协程/观察者去分析同一份日志：1 号头专门盯主谓宾语法、2 号头专门盯代词指代、3 号头专门盯情绪关键词……总带宽（向量总维度）没变，但视角从 1 个变成了 $H$ 个。

### 张量形状变化（务必熟记）
设批次大小 `B`（Batch，一次并行训练几条句子）、序列长度 `T`（Time/Token 数）、总隐藏维度 `D = H * head_dim`（`H` 为头数，`head_dim` 为单头维度）：
1. 输入 `x`: `(B, T, D)`
2. 线性映射并拆分多头 + **转置**：`q, k, v`: `(B, T, H, head_dim) -> (B, H, T, head_dim)`
   - *为什么要多这一步转置？* 因为矩阵乘法 `@` 只认**最后两个维度**！把头数 `H` 挪到前面，才能让每个头各自独立并行算 `(T, head_dim) @ (head_dim, T) = (T, T)` 的打分表；不转置的话就会变成不同头之间瞎混乘。
3. 批矩阵乘法算注意力：`out`: `(B, H, T, head_dim)`
4. 转置并拼接回总维度：`out`: `(B, T, D)`，再过输出投影矩阵 $W_O$（把各头独立看来的信息做一次融合搅拌，否则各头各说各话互相不通气）。

---

## 第 6 站：KV Cache 显存痛点与 MHA → MQA → GQA 的演进

到了推理生成阶段（比如 ChatGPT 一个字一个字往外吐），我们立刻会撞上两堵墙：**重复计算墙**和**显存墙**。

### 6.1 为什么需要 KV Cache（键值缓存）？
1. **原始问题是什么？**
   生成第 100 个字时，需要把前 99 个字的 $K$ 和 $V$ 都拿来做注意力。生成第 101 个字时，前 100 个字的 $K$ 和 $V$ 其实**一个数都没变**（因为有 Causal Mask，新词不会影响旧词的计算）。
2. **笨办法与死穴**：每吐 1 个新字，就把整篇历史对话从头重算一遍 $K$ 和 $V$。算力浪费呈 $O(T^2)$ 增长（长度翻 10 倍，累计计算量翻 100 倍），长对话直接卡死。
3. **一句话核心本质**：把历史所有 token 已经算好的 $K$ 和 $V$ 缓存在 GPU 显存里（**KV Cache**）；每生成 1 个新 token，只算这 1 个新 token 的 $q_{\text{new}}, k_{\text{new}}, v_{\text{new}}$，把 $k_{\text{new}}, v_{\text{new}}$ 追加到缓存末尾，再拿 $q_{\text{new}}$ 去查整个缓存。
4. **Android 类比**：就像 RecyclerView / 图片加载库里的 **LruCache**，或者数据库查询结果缓存——已经算好的只读历史直接复用，绝不每滚动 1 像素就全量重解码。

### 6.2 KV Cache 爆显存 → MQA 与 GQA（分组查询注意力）
1. **原始问题是什么？**
   KV Cache 虽省了算力，却极其吃显存！来看一笔账（以 7B/8B 级别模型为例：32 层、32 个头、每头 128 维、`fp16` 半精度浮点数每个数字占 2 字节、上下文长度 4096）：
   $$\text{单条请求 KV Cache} = 2 \text{ (K和V)} \times 32 \text{层} \times 32 \text{头} \times 128 \text{维} \times 4096 \text{长度} \times 2 \text{字节} \approx 2.15 \text{ GB}$$
   如果并发 8 个用户、或者上下文拉长到 32K，光缓存就能把 16GB 显存的 RTX 5060 Ti 直接撑爆（**OOM，Out Of Memory 显存溢出**）。
2. **笨办法与死穴**：
   - **MQA（Multi-Query Attention，多查询注意力）**：干脆让所有 32 个 Query 头**全部共享 1 份** Key 和 Value 头（KV Cache 直接缩小 32 倍）。死穴是压缩太狠，模型理解和生成质量会明显掉点。
3. **一句话核心本质**
   取折中黄金点——**GQA（Grouped-Query Attention，分组查询注意力）**：把 32 个 Query 头分成 8 组，**每组 4 个 Query 头共享 1 份 Key/Value 头**（`n_heads = 32, n_kv_heads = 8`）。KV Cache 显存立刻降为原来的 $1/4$，同时模型质量几乎与完整 MHA 持平！这也是 Llama 3、Qwen 2.5/3、Mistral 等现代大模型的绝对标配。
4. **Android / 生活类比**
   - **MHA**：32 个业务线程，每个线程各自维护一份私有大缓存（极占内存）；
   - **MQA**：32 个线程全挤在 1 个全局单例缓存上（太省内存但表达/粒度不够）；
   - **GQA**：按业务线分成 8 个组，每组 4 个线程共享 1 份组内缓存（内存与性能的最优平衡）。

> **本节 1:1 实战闭环（Section 4）**：先运行 `uv run python phase2/00_components_demo.py --section 4` 对比显存账本与 KV Cache 提速，再立刻完成 `phase2/01_attention_exercises.py` 中的 `gqa_attention_with_kv_cache` 并运行 `uv run python phase2/01_attention_exercises.py --section 4`。

---

## 第 7 站：位置信息怎么编码？从绝对位置编码到 RoPE（旋转位置编码）

1. **原始问题是什么？**
   仔细看第 2 站的公式 $\text{softmax}(QK^T/\sqrt{d_k})V$：它本质上是对集合里所有元素做加权求和，**完全没有顺序概念**！如果你把 `"猫 咬 狗"` 的词向量打乱成 `"狗 咬 猫"`，Self-Attention 算出来的每个词的新表示只是跟着换了位置，数值竟然一模一样。
2. **最朴素的笨办法是什么？为什么行不通？**
   **绝对位置编码（Absolute Positional Embedding）**（2017 原始 Transformer 和 GPT-2 的做法）：给位置 `0, 1, 2, ..., 1023` 各分配一个固定向量，直接**加**到词向量上。
   死穴有两个：
   - **无法泛化到更长文本**：训练时最大长度是 `1024`，推理遇到第 `1025` 个词，位置表里根本没这个索引；
   - **抓不住“相对距离”**：模型其实更关心“词 A 在词 B 前面 3 个位置”，而不是“词 A 在第 507 位、词 B 在第 510 位”。
3. **一句话核心本质**
   **RoPE（Rotary Position Embedding，旋转位置编码）**：不再往词向量上“加”位置，而是把 $Q$ 和 $K$ 向量的每两个相邻数字看成一个二维平面坐标 $(x_0, x_1)$，**按 token 所在的位置编号 $m$ 旋转一个角度 $m\theta$**。
   神奇的几何性质出现了：二维平面上两个向量分别旋转 $m\theta$ 和 $n\theta$ 后再做点积，结果**只取决于它们的夹角差 $(m - n)\theta$**——也就是**天然编码了相对位置**！
4. **Android / 生活类比**
   想象两根钟表指针：不管现在是 1 点和 3 点（位置 1 和 3），还是 7 点和 9 点（位置 7 和 9），两根指针的**夹角都是 60 度**。RoPE 就是给不同频率的“小表盘”统一按位置拨动角度，内积一算直接得到准确的相对距离。

### 简洁公式（二维配对旋转）
*为什么公式里突然冒出 $\cos$ 和 $\sin$？* 因为在二维平面里，把任意坐标点 $(x, y)$ 逆时针旋转角度 $\phi$ **且绝对不改变它的长度**，几何公式正是：
$$\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix} = \begin{pmatrix} x_{2i}\cos\phi - x_{2i+1}\sin\phi \\ x_{2i}\sin\phi + x_{2i+1}\cos\phi \end{pmatrix}$$
小数字验算：点 $(1, 0)$ 旋转 $90^\circ$（$\cos 90^\circ = 0, \sin 90^\circ = 1$）→ $(1\times 0 - 0\times 1,\ 1\times 1 + 0\times 0) = (0, 1)$，长度依然是 `1`！
- **为什么不同维度转速不同？** $\theta_i = 10000^{-2i/d}$：如果所有维度转得一样快，要么相邻词太难区分，要么隔得远了转一圈又“撞角度”；让低维转得快（像秒针，分辨相邻 1~2 个词），高维转得慢（像时针，分辨几千字外的远距离关系），就能同时覆盖近距和远距。
- **为什么只旋转 $Q$ 和 $K$，不旋转 $V$？** 因为只有 $Q \cdot K$ 点积打分需要“相对距离”信息；$V$ 是被取走的内容干货，不需要转角度。

---

## 第 8 站：深层网络怎么训不崩？残差连接 + Pre-Norm / RMSNorm + SwiGLU

把几十层 Attention 叠在一起时，还需要三块稳定器与加速器，这也是 2017 年经典 Transformer 和现代 LLM（Llama 3 / Qwen）最明显的工程进化。

### 8.1 残差连接（Residual Connection）与 Pre-Norm
1. **原始问题**：网络叠到 32 层甚至 80 层后，反向传播的梯度连乘几十次，很容易衰减到 `0`（梯度消失）或溢出成 `NaN`（Not a Number，数值爆表变成非法值，即梯度爆炸）。
2. **笨办法与死穴**：硬堆层数、或者用早期 2017 年的 **Post-Norm**（先算子层加残差，最后才做归一化：`Norm(x + Sublayer(x))`）。Post-Norm 在深层网络里必须配合极其脆弱的 **Warmup**（学习率热身：开头几步步子迈极小，防止参数刚随机初始化就被猛踢飞）调参，稍不留神就训练发散。
3. **一句话核心本质**：
   - **残差连接**：每层只学“增量修改” `x = x + Sublayer(x)`，主干道永远保留一条梯度直通底层的“高速公路”。
   - **Pre-Norm**：把归一化挪到子层**之前**（`x = x + Sublayer(Norm(x))`），主干道彻底无阻挡，训练稳定性暴增。
4. **Android 类比**：就像 Git 的增量 Commit 或 Jetpack Compose 的状态叠加——不要每次从零重写整份文件，而是在原有基线上打一个安全补丁（Delta）。

### 8.2 RMSNorm（Root Mean Square Layer Normalization）
1. **原始问题**：经典 **LayerNorm（层归一化）** 每一层都要遍历整个向量做两次统计：先求均值 $\mu$（把中心拉回 0），再求方差 $\sigma^2$（把幅度拉回 1）。在几十亿参数的大模型里，这会带来可观的显存读写与同步开销。
2. **笨办法与死穴**：完全不做归一化会导致数值越叠越大；坚持用 LayerNorm 每次都要多算一次减均值，实测发现“平移均值”对深层 Transformer 贡献微乎其微，真正起作用的是**缩放幅度**。
3. **一句话核心本质**：**RMSNorm 干脆砍掉“减均值”这一步，只计算向量元素的均方根（RMS），把向量除以 RMS 再乘以可学习缩放参数 $\gamma$**。效果几乎等价 LayerNorm，但计算更简、速度更快。
4. **简洁公式与小数字验算**：
   $$\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}, \qquad \text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \odot \gamma$$
   - $\varepsilon$（epsilon，如 `1e-6`）：防止向量全为 `0` 时出现“除以 0 → `NaN`”的极小保底常数；
   - $\gamma$（gamma，代码里常叫 `weight`）：可学习的逐通道缩放系数，允许网络在把幅度压回 1 之后，再按需要给重要维度调大音量；
   - 小数字例：若 $x = [3, 4]$，平方平均是 $(9 + 16) / 2 = 12.5$，$\text{RMS} = \sqrt{12.5} \approx 3.54$，归一化后 $x/\text{RMS} \approx [0.85, 1.13]$（根本没减均值！）。

### 8.3 SwiGLU 门控前馈网络（FFN）
1. **原始问题**：Attention 负责把不同位置的信息“搬运汇总”，但每个位置自身还需要一个**前馈网络（FFN，Feed-Forward Network）**做非线性思考和知识存储。如果没有**非线性激活函数**（如 ReLU / GELU / SiLU），哪怕叠 100 层线性矩阵乘法 $W_2(W_1 x)$，数学上也会直接坍缩成 1 个普通矩阵，永远学不会复杂规律！
2. **笨办法与死穴**：经典的 2 层线性层 + `ReLU`（直接把负数一刀砍成 `0`，容易让神经元“彻底失活”）或 `GELU` 表达能力不够细腻；如果硬把隐藏层宽度无限加宽，参数量和算力又暴涨。
3. **一句话核心本质**：**SwiGLU 引入“双支路门控”**——一条支路负责提取候选特征（`W_up(x)`），另一条支路过平滑激活函数 `SiLU` 当作“水龙头阀门”（`SiLU(W_gate(x))`），两者逐元素相乘（$\odot$）动态放行重要特征、关掉噪声通道，最后由 `W_down` 映射回原维度。
4. **Android / 生活类比**：就像音频混音台上的**推子（Fader）**：一路输入原始声音信号，另一路根据上下文动态控制每个频段开关到百分之多少。
5. **简洁公式**：
   $$\text{SwiGLU}(x) = W_{\text{down}}\big(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big), \qquad \text{SiLU}(z) = z \cdot \sigma(z)$$
   其中 $\sigma(z)$（Sigmoid）会把任意实数压成 `(0, 1)` 之间的“阀门开度百分比”。

> **本节 1:1 实战闭环（Section 3）**：先运行 `uv run python phase2/00_components_demo.py --section 3` 验证 RoPE 相对位置不变性、RMSNorm 与 SwiGLU，再立刻完成 `phase2/01_attention_exercises.py` 中的 `rms_norm`、`apply_rope`、`swiglu_ffn` 并运行 `uv run python phase2/01_attention_exercises.py --section 3`。

---

## 第 9 站：文字怎么变成数字？BPE（Byte-Pair Encoding）分词器

1. **原始问题是什么？**
   神经网络只认识整数 ID 和浮点矩阵，不认识汉字或英文字母。我们需要一套规则（**Tokenizer，分词器**）把任意文本切成一串整数 ID（称为 **Token**），同时还能无损还原回原文本。
2. **最朴素的笨办法是什么？为什么行不通？**
   - **按字符切（Character-level）**：词表很小（比如 **ASCII** 英文字符集只有 128 个基础符号），但一句 500 字的文章会变成 500+ 个 token，序列太长导致 Attention 计算量暴涨，且模型得从单个字母死记硬背拼写。
   - **按完整单词切（Word-level）**：词表瞬间爆炸到几百万，稍微遇到拼写错误、新词或代码变量名就会变成 `<UNK>`（**OOV，Out-Of-Vocabulary，词表外未知词**）导致信息永久丢失。
3. **一句话核心本质**
   **BPE（Byte-Pair Encoding，字节对编码）**：先从最底层的单字节（256 个基础字节，覆盖任何 **UTF-8** 文本、永不 OOV）出发，在海量语料里反复统计**“哪一对相邻符号一起出现得最频繁”**，就把这一对合并成一个新 token 加入词表，循环直到达到目标词表大小（`vocab_size`）。常见整词（如 `"the"`, `"function"`）变成 1 个 token，生僻词则自动拆成常见词根或字节。
4. **Android / 生活类比**
   这就像手机里的 **ZIP / 字典压缩算法**：高频重复出现的短语直接编成 1 个短代号，罕见字符老老实实退回单字节编码，既省长度又绝不丢字。

### 两个必懂的工程实战结论
1. **为什么中文在早期英文主导词表里 Token 消耗特别大？**
   UTF-8 编码下，1 个英文字母只占 `1` 字节，而 1 个常用汉字占 `3` 字节。如果 BPE 词表主要在英文语料上训练，中文字符对很少被合并，1 个汉字往往会被拆成 2～3 个字节 token！这直接导致同样字数的中文比英文消耗更多上下文窗口和 API 费用（现代多语言模型如 Qwen、DeepSeek 通过扩大中文语料占比和词表大小解决了这一问题）。
2. **词表大小（`vocab_size`）如何影响显存与参数量？**
   模型最底层的 **Embedding 查表矩阵**（按整数 ID 查出对应词向量）和顶层的输出分类头 **`lm_head`**（把隐藏向量变回词表里每个词的原始打分）形状都是 `(vocab_size, d_model)`。例如当 `d_model = 4096` 时，`vocab_size` 从 `32,000` 扩到 `152,000`（如 Qwen），仅 Embedding 一张表就从 `1.3 亿` 参数涨到 `6.2 亿` 参数！

> **本节 1:1 实战闭环（Section 1）**：先运行 `uv run python phase2/00_components_demo.py --section 1` 观察 BPE 字节对合并与中英文消耗对比，再立刻完成 `phase2/01_attention_exercises.py` 中的 `bpe_count_and_merge_once` 并运行 `uv run python phase2/01_attention_exercises.py --section 1`。

---

## 第 10 站：推理性能的终极真相 —— Prefill vs Decode 与 Perplexity

### 10.1 Prefill（预填充）vs Decode（解码生成）
当你给大模型发一段 2000 字的 Prompt，它先停顿 0.5 秒，然后开始每秒蹦出几十个字。这两个阶段的硬件瓶颈截然不同：

1. **原始问题是什么？**
   为什么买了一张算力高达几十 **TFLOPS**（每秒万亿次浮点运算）的 GPU，推理吐字速度还是上不去，GPU 算力利用率监控里经常只有 5%～10%？
2. **一句话核心本质**
   LLM 推理严格分为两个阶段：
   - **Prefill（预填充阶段）**：一次性把你输入的全部 2000 个 Prompt token **并行**送进模型，算出初始 KV Cache 和第 1 个回复 token。此时是在做大规模 **矩阵 × 矩阵**（简称 **GEMM**）运算，加载一次权重能服务 2000 个 token，GPU 计算单元吃得满满当当 —— 属于 **Compute-bound（计算受限）**。
   - **Decode（解码阶段）**：每次只能拿刚刚生成的 **1 个**新 token 去算下一个 token（自回归串行）。每吐 1 个字，GPU 都必须把几十 GB 的模型权重和 KV Cache **从显存（VRAM，类似手机内存）搬运到计算核心的片上高速缓存（SRAM，类似 CPU L1 缓存）**，却只做了一次极小的 **向量 × 矩阵**（简称 **GEMV**）乘法！90% 以上的时间都在等显存带宽搬运数据，计算核心严重挨饿 —— 属于 **Memory-bound（访存受限 / 带宽受限）**。
3. **Android 工程类比**
   - **Prefill** 像在后台线程一次性把 2000 张图片批量交给 GPU 渲染管线（瓶颈在算力）；
   - **Decode** 像是在循环里每处理 1 个字节都要重新从磁盘读取 10GB 文件（瓶颈完全在 I/O 带宽，换再快的 CPU 主频也没用，必须靠 **量化压缩权重体积** + **GQA 压缩 KV Cache** + **Batching 批量并发** 才能提速）。

### 10.2 怎么衡量语言模型学得好不好？交叉熵 Loss 与 Perplexity（困惑度，PPL）
1. **原始问题**：
   - 预测下一个词是多分类选择题，为什么用 **交叉熵 Loss（Cross-Entropy Loss）** 而不是简单的平方误差？因为我们要衡量模型给“正确答案”分配的概率 `p` 有多高：`Loss = -ln(p)`（`ln` 是以 `e≈2.718` 为底的自然对数）。如果正确答案概率 `p = 0.9`，Loss 只有 `0.105`；如果自信猜错只给了 `p = 0.01`，Loss 会暴罚到 `4.605`！
   - 接着问题来了：Loss 从 `4.6` 降到 `2.3`，这个数字到底直观代表什么水平？
2. **一句话核心本质**：**Perplexity（困惑度）就是交叉熵 Loss 的自然指数**：
   $$\text{PPL} = e^{\text{Loss}}$$
   它的物理直觉极其好懂：**模型在预测下一个词时，平均在多少个等概率候选词之间犹豫不决。**
   - 刚随机初始化的模型（假设词表大小 `V = 100`）：猜每个词概率都是 `1/100`，`Loss = ln(100) ≈ 4.605`，`PPL = 100`（相当于 100 个词里完全瞎蒙）；
   - 训练收敛后如果 `Loss = 1.1`，`PPL ≈ 3.0`（相当于模型每次都能把范围精准缩小到 3 个靠谱候选词里选）。

> **本节 1:1 实战闭环（Section 5）**：先运行 `uv run python phase2/00_components_demo.py --section 5` 观察错位对齐与初始 Loss 基线，再立刻完成 `phase2/01_attention_exercises.py` 中的 `compute_next_token_loss` 并运行 `uv run python phase2/01_attention_exercises.py --section 5`。

---

## 全景总结：Classic Transformer (2017) vs Modern LLM (Llama 3 / Qwen / DeepSeek)

| 模块 | Classic GPT / Transformer (2017~2019) | Modern LLM (Llama 3 / Qwen / DeepSeek) | 为什么进化？（一句话因果） |
| :--- | :--- | :--- | :--- |
| **位置编码** | 绝对位置编码（加在 Embedding 上） | **RoPE（旋转位置编码，作用在 Q/K）** | 原生编码相对距离，长上下文外推更强 |
| **归一化位置与类型** | Post-Norm / LayerNorm | **Pre-Norm + RMSNorm** | 省去均值计算更快，深层残差主干道训练更稳 |
| **注意力机制** | MHA（每个 Q 头独享 K/V 头） | **GQA（多组 Q 共享少量 K/V 头）** | 大幅削减长上下文 KV Cache 显存与访存带宽 |
| **前馈网络（FFN）** | 2 层 Linear + ReLU / GELU | **3 层 Linear 的 SwiGLU 门控结构** | 门控机制动态过滤特征，同参数下表达更强 |

> **图例补漏**：下图中最后的 **`Logits`** 指的是还没经过 Softmax 转成概率之前，模型对词表里每个候选词打出的**原始得分向量**（形状 `(B, T, V)`，`V` = 词表大小）。

```mermaid
flowchart TD
    In["Token IDs (B, T)"] --> Emb["Token Embedding (B, T, D)"]
    Emb --> BlockStart["进入 N 层 Modern Transformer Block"]
    subgraph Block["Modern Transformer Block (Pre-Norm)"]
        direction TB
        B1["x"] --> N1["RMSNorm"]
        N1 --> Attn["GQA + RoPE + Causal Mask + KV Cache"]
        Attn --> Add1(("+ 残差连接"))
        B1 --> Add1
        Add1 --> N2["RMSNorm"]
        N2 --> FFN["SwiGLU FFN"]
        FFN --> Add2(("+ 残差连接"))
        Add1 --> Add2
    end
    BlockStart --> B1
    Add2 --> FinalNorm["Final RMSNorm"]
    FinalNorm --> Head["LM Head (Linear -> Vocab Size)"]
    Head --> Logits["Logits (B, T, V) -> Next-Token Loss / 采样"]
```

---

## 下一步行动：学 1 节 → 练 1 节（5 步 1:1 闭环）
概念骨架已经搭好！不要一口气看完 5 个演示再回头背代码，严格按每小节 **“跑演示 → 写对应函数 → 跑单节校验”** 逐关推进（详细函数对照表见 [README.md](README.md)）：
```bash
# Section 1：BPE 分词 -> 补全 bpe_count_and_merge_once
uv run python phase2/00_components_demo.py --section 1
uv run python phase2/01_attention_exercises.py --section 1

# Section 2：Scaled Dot-Product Attention -> 补全 scaled_dot_product_attention
uv run python phase2/00_components_demo.py --section 2
uv run python phase2/01_attention_exercises.py --section 2

# Section 3：RoPE + RMSNorm + SwiGLU -> 补全 rms_norm / apply_rope / swiglu_ffn
uv run python phase2/00_components_demo.py --section 3
uv run python phase2/01_attention_exercises.py --section 3

# Section 4：GQA + KV Cache -> 补全 gqa_attention_with_kv_cache
uv run python phase2/00_components_demo.py --section 4
uv run python phase2/01_attention_exercises.py --section 4

# Section 5：Next-Token Prediction 错位 Loss -> 补全 compute_next_token_loss
uv run python phase2/00_components_demo.py --section 5
uv run python phase2/01_attention_exercises.py --section 5

# 全量 7 题总验收（目标：7/7 已通过）
uv run python phase2/01_attention_exercises.py --section all
```

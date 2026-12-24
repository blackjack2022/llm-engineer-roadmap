# Phase 5 实战手册：Android + JNI + `llama.cpp` 真机部署与性能压测

> **适用环境分工**：
> - **阶段 A**：在家里 **WSL2 Ubuntu 24.04 + RTX 5060 Ti 16GB** 上执行（小模型蒸馏微调、GGUF 转换、多位宽量化与离线评测）。
> - **阶段 B & C**：在 **Android Studio（NDK）+ Android 真机（开启 USB 调试 / ADB）** 上执行（交叉编译 `arm64-v8a`、JNI 流式封装、Kotlin `callbackFlow` 集成与真机 Profiling 压测）。

---

## 阶段 A：小模型蒸馏微调 → GGUF 转换与多位宽量化（家里 5060 Ti）

### A.1 端侧基座选型与黑盒蒸馏微调要点
在 8GB～12GB 主流手机上，建议优先选 **1.5B～3B** 且自带 **GQA（Grouped-Query Attention，分组查询注意力，大幅省 KV Cache）** 的开源指令模型，例如：
- `Qwen/Qwen2.5-1.5B-Instruct`（中文极强，Q4_K_M 仅约 `1.0 GB`）
- `Qwen/Qwen2.5-3B-Instruct`（综合能力更强，Q4_K_M 约 `1.9 GB`）
- `meta-llama/Llama-3.2-1B-Instruct` / `3B-Instruct`

**黑盒蒸馏工作流（复用 Phase 3 的 LoRA 微调管线）**：
1. **定义垂直离线任务**：例如“中文自然语言 → 严格结构化日程 JSON 提取”（含时间解析、冲突提醒、待办拆解）。
2. **教师生成蒸馏数据**：用云端大模型（Teacher）对 1,000～3,000 条真实场景指令生成 **“简短思维链（CoT）+ 严格 JSON 输出”**，再用脚本做格式校验与去重。
3. **微调并合并权重（Merge LoRA）**：在家里 RTX 5060 Ti 上用 LoRA 微调 1.5B/3B 学生模型，训练完成后务必将 LoRA 适配器合并回完整 Hugging Face 权重目录（如 `./merged-qwen2.5-1.5b-schedule/`），因为 GGUF 转换脚本读取的是合并后的完整权重。

### A.2 编译 `llama.cpp` 工具链并导出 FP16 GGUF
在 WSL2 终端执行（不要放在本 Git 仓库内提交，建议放在 `~/workspace/llama.cpp`）：

```bash
# 1. 拉取并编译 llama.cpp（用于量化与离线困惑度评测）
mkdir -p ~/workspace && cd ~/workspace
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j$(nproc)

# 2. 将合并后的 Hugging Face 模型转换为未量化的 FP16 GGUF（作为所有量化的母版）
python3 convert_hf_to_gguf.py \
  ~/workspace/merged-qwen2.5-1.5b-schedule \
  --outfile ~/workspace/models/student-1.5b-f16.gguf \
  --outtype f16
```

### A.3 生成多档量化权重（`Q8_0` / `Q4_K_M` / `Q4_0` / `Q2_K`）
```bash
cd ~/workspace/llama.cpp

# 几乎无损对照档（8.5 bit/w）
./build/bin/llama-quantize ~/workspace/models/student-1.5b-f16.gguf ~/workspace/models/student-1.5b-q8_0.gguf Q8_0

# 端侧黄金甜点档（4.8 bit/w，超块混合精度）
./build/bin/llama-quantize ~/workspace/models/student-1.5b-f16.gguf ~/workspace/models/student-1.5b-q4_k_m.gguf Q4_K_M

# 朴素分组 INT4 对照档（4.5 bit/w，纯 CPU 解码极快）
./build/bin/llama-quantize ~/workspace/models/student-1.5b-f16.gguf ~/workspace/models/student-1.5b-q4_0.gguf Q4_0

# 极端压缩破坏性实验档（约 3.0 bit/w，观察“脑死亡/复读机”边界）
./build/bin/llama-quantize ~/workspace/models/student-1.5b-f16.gguf ~/workspace/models/student-1.5b-q2_k.gguf Q2_K
```

### A.4 离线精度与体积对比（困惑度 PPL + 业务 JSON 准确率）
- **什么是 PPL（Perplexity，困惑度）？** 衡量语言模型对测试文本有多“困惑”的指标，数值越低越好；量化如果造成严重掉点，PPL 会明显飙升。

```bash
# 用同一份验证文本跑困惑度对比
for q in f16 q8_0 q4_k_m q4_0 q2_k; do
  echo "=== Testing $q ==="
  ls -lh ~/workspace/models/student-1.5b-${q}.gguf
  ./build/bin/llama-perplexity \
    -m ~/workspace/models/student-1.5b-${q}.gguf \
    -f ~/workspace/eval_valid.txt \
    -ngl 99
done
```

把结果填入你的项目 README Benchmark 表：

| 量化档位 | 文件体积 (MB) | 相对 FP16 压缩比 | 验证集 PPL (越低越好) | 业务 JSON 合法率 (%) |
| :--- | :---: | :---: | :---: | :---: |
| `FP16` | _待测_ | `1.00x` | _待测_ | _待测_ |
| `Q8_0` | _待测_ | _待测_ | _待测_ | _待测_ |
| `Q4_K_M` | _待测_ | _待测_ | _待测_ | _待测_ |
| `Q4_0` | _待测_ | _待测_ | _待测_ | _待测_ |
| `Q2_K` | _待测_ | _待测_ | _待测_ | _待测_ |

---

## 阶段 B：Android NDK 交叉编译 + JNI 流式封装 + Kotlin `callbackFlow`

### B.1 为什么必须针对 `arm64-v8a` 开启 `dotprod` 与 `i8mm`？
- **NDK（Native Development Kit）**：Android 官方用于编译 C/C++ 原生动态库（`.so`）的工具链。
- **`arm64-v8a`**：现代 Android 手机的 64 位 ARM 架构指令集。
- **`dotprod`（点积扩展）与 `i8mm`（INT8 矩阵乘扩展）**：ARMv8.2+ CPU 内置的专用 SIMD 向量指令，能一条指令并行算完多个 INT8 乘加；开启后 `llama.cpp` 在手机 CPU 上的解码速度通常能提升 **2～4 倍**。

#### `app/build.gradle.kts` 关键配置
```kotlin
android {
    defaultConfig {
        ndk {
            // 端侧大模型仅针对 64 位 ARM，避免打包无用的 32 位库
            abiFilters += listOf("arm64-v8a")
        }
        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DANDROID_STL=c++_shared",
                    "-DGGML_OPENMP=OFF",          // Android 端用 llama.cpp 自带线程池更可控
                    "-DLLAMA_BUILD_COMMON=ON"
                )
                cppFlags += listOf("-O3", "-march=armv8.2-a+dotprod+i8mm")
            }
        }
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
        }
    }
}
```

#### `app/src/main/cpp/CMakeLists.txt` 核心骨架
```cmake
cmake_minimum_required(VERSION 3.22.1)
project(ondevice_llm LANGUAGES C CXX)

# 引入本地子模块或源码目录中的 llama.cpp
set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR} llama_build)

add_library(llm_jni SHARED llama_bridge.cpp)

target_compile_options(llm_jni PRIVATE -O3 -march=armv8.2-a+dotprod+i8mm)
target_link_libraries(llm_jni PRIVATE llama common log android)
```

### B.2 C++ JNI 流式桥接核心骨架（`llama_bridge.cpp`）

**Android JNI 防坑三大铁律**：
1. **必须用指针句柄（`jlong`）管理 Native 实例**，并在 `nativeReleaseModel` 中严格按反向顺序释放 `sampler -> context -> model`，杜绝 Native Heap 泄漏。
2. **开启 `model_params.use_mmap = true`**，让权重走内核页缓存（LMK 友好且冷启动快）。
3. **循环回调 Kotlin 时必须立刻 `env->DeleteLocalRef(jtoken)`**：Android ART 的 JNI 局部引用表上限通常仅 512～8192 条，生成长文本时不及时释放局部 `jstring` 会直接触发 `JNI ERROR: local reference table overflow` 崩溃！

```cpp
#include <jni.h>
#include <android/log.h>
#include <atomic>
#include <string>
#include <vector>
#include "llama.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "LLM_JNI", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "LLM_JNI", __VA_ARGS__)

struct EngineHandle {
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    std::atomic<bool> cancel_flag{false};
};

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_ondevicellm_LlamaEngine_nativeLoadModel(
    JNIEnv* env, jobject /*thiz*/, jstring jpath, jint n_ctx, jint n_threads) {

    const char* model_path = env->GetStringUTFChars(jpath, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.use_mmap = true;   // 关键：零拷贝内存映射，大幅降低 LMK 杀进程风险
    mparams.use_mlock = false; // 手机端切勿锁定物理内存，否则系统无法回收页缓存

    llama_model* model = llama_model_load_from_file(model_path, mparams);
    env->ReleaseStringUTFChars(jpath, model_path);
    if (!model) {
        LOGE("Failed to load GGUF model");
        return 0L;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_threads = n_threads;       // Decode 线程数（建议设为大核数，如 4）
    cparams.n_threads_batch = n_threads; // Prefill 线程数

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        LOGE("Failed to create llama_context");
        return 0L;
    }

    auto* handle = new EngineHandle{model, ctx, false};
    LOGI("Model loaded successfully. n_ctx=%d, n_threads=%d", n_ctx, n_threads);
    return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_ondevicellm_LlamaEngine_nativeCancel(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong ptr) {
    if (auto* h = reinterpret_cast<EngineHandle*>(ptr)) {
        h->cancel_flag.store(true);
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_ondevicellm_LlamaEngine_nativeGenerateStream(
    JNIEnv* env, jobject /*thiz*/, jlong ptr, jstring jprompt, jint max_tokens, jobject callback) {

    auto* h = reinterpret_cast<EngineHandle*>(ptr);
    if (!h || !h->model || !h->ctx) return;
    h->cancel_flag.store(false);

    const char* prompt_cstr = env->GetStringUTFChars(jprompt, nullptr);
    std::string prompt(prompt_cstr);
    env->ReleaseStringUTFChars(jprompt, prompt_cstr);

    jclass cb_cls = env->GetObjectClass(callback);
    jmethodID on_token_mid = env->GetMethodID(cb_cls, "onToken", "(Ljava/lang/String;)V");

    // 1. Tokenize 输入 Prompt（略去错误检查细节，实际项目按 llama_tokenize 返回长度分配）
    const llama_vocab* vocab = llama_model_get_vocab(h->model);
    std::vector<llama_token> tokens(prompt.size() + 32);
    int n_prompt = llama_tokenize(vocab, prompt.c_str(), prompt.size(),
                                  tokens.data(), tokens.size(), true, true);
    tokens.resize(n_prompt);

    // 2. 清空上一轮 KV Cache，执行 Prefill
    llama_kv_self_clear(h->ctx);
    llama_batch batch = llama_batch_get_one(tokens.data(), n_prompt);
    if (llama_decode(h->ctx, batch) != 0) {
        LOGE("Prefill llama_decode failed");
        return;
    }

    // 3. 构造采样器（Greedy / Top-p）并进入 Decode 逐字吐出循环
    llama_sampler* sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    for (int step = 0; step < max_tokens && !h->cancel_flag.load(); ++step) {
        llama_token next_tok = llama_sampler_sample(sampler, h->ctx, -1);
        if (llama_vocab_is_eog(vocab, next_tok)) break;

        char piece[256];
        int n = llama_token_to_piece(vocab, next_tok, piece, sizeof(piece), 0, true);
        if (n > 0) {
            std::string piece_str(piece, n);
            jstring jpiece = env->NewStringUTF(piece_str.c_str());
            env->CallVoidMethod(callback, on_token_mid, jpiece);
            env->DeleteLocalRef(jpiece); // 关键：防止局部引用表溢出！
        }

        batch = llama_batch_get_one(&next_tok, 1);
        if (llama_decode(h->ctx, batch) != 0) break;
    }

    llama_sampler_free(sampler);
    env->DeleteLocalRef(cb_cls);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_ondevicellm_LlamaEngine_nativeReleaseModel(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong ptr) {
    if (auto* h = reinterpret_cast<EngineHandle*>(ptr)) {
        h->cancel_flag.store(true);
        if (h->ctx) llama_free(h->ctx);
        if (h->model) llama_model_free(h->model);
        delete h;
        llama_backend_free();
        LOGI("Native model & context released");
    }
}
```

> **提示**：`llama.cpp` 的 C API 在不同版本间偶有命名微调（如 `llama_kv_self_clear` vs `llama_memory_clear`），实际编译时以你拉取版本的 `include/llama.h` 为准。

### B.3 Kotlin 层 `callbackFlow` 流式封装与生命周期安全释放

```kotlin
package com.example.ondevicellm

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import java.io.Closeable
import java.util.concurrent.atomic.AtomicLong

fun interface TokenCallback {
    fun onToken(piece: String)
}

class LlamaEngine : Closeable {
    companion object {
        init {
            System.loadLibrary("llm_jni")
        }
    }

    private val nativeHandle = AtomicLong(0L)

    fun loadModel(modelPath: String, nCtx: Int = 2048, nThreads: Int = 4): Boolean {
        close() // 若已加载旧模型，先彻底释放，防 Native Heap 翻倍泄漏
        val ptr = nativeLoadModel(modelPath, nCtx, nThreads)
        nativeHandle.set(ptr)
        return ptr != 0L
    }

    /**
     * 将 C++ 同步阻塞的逐字回调转为冷流 Flow<String>：
     * - 运行在 Dispatchers.Default（CPU 密集型调度器，绝不阻塞主线程 UI）
     * - 收集端取消（用户点停止 / 退出页面）时，awaitClose 立刻触发 nativeCancel()
     */
    fun generateStream(prompt: String, maxTokens: Int = 256): Flow<String> = callbackFlow {
        val ptr = nativeHandle.get()
        require(ptr != 0L) { "Model not loaded. Call loadModel() first." }

        val job = launch(Dispatchers.Default) {
            nativeGenerateStream(ptr, prompt, maxTokens) { piece ->
                trySend(piece)
            }
            close() // 生成自然结束，关闭 Flow
        }

        awaitClose {
            nativeCancel(ptr)
            job.cancel()
        }
    }.flowOn(Dispatchers.Default)

    override fun close() {
        val ptr = nativeHandle.getAndSet(0L)
        if (ptr != 0L) {
            nativeReleaseModel(ptr)
        }
    }

    private external fun nativeLoadModel(path: String, nCtx: Int, nThreads: Int): Long
    private external fun nativeGenerateStream(ptr: Long, prompt: String, maxTokens: Int, cb: TokenCallback)
    private external fun nativeCancel(ptr: Long)
    private external fun nativeReleaseModel(ptr: Long)
}
```

在 `ViewModel` 中务必绑定生命周期释放：
```kotlin
override fun onCleared() {
    super.onCleared()
    llamaEngine.close() // 退出页面时立刻归还 Native Heap 与 mmap 映射
}
```

---

## 阶段 C：真机 Profiling 监控与 3 个必做破坏性实验

### C.1 推送模型到真机私有目录
```bash
PKG="com.example.ondevicellm"
adb push ~/workspace/models/student-1.5b-q4_k_m.gguf /sdcard/Android/data/${PKG}/files/
```

### C.2 核心指标采集：ADB 内存监控脚本 + Kotlin 耗时埋点

1. **Kotlin 侧精确打点**（记录 `loadMs`、`ttftMs`、`decodeTokensPerSec`）：
   - `loadStart = SystemClock.elapsedRealtime()` → `loadModel()` 返回后算 `loadMs`；
   - `genStart = SystemClock.elapsedRealtime()` → 收到 **第 1 个 Token** 时记录 `firstTokenTime`，算出 `TTFT = firstTokenTime - genStart`；
   - 后续每收到 1 个 Token 计数 `tokenCount++`，结束时算出 `Decode Tokens/s = (tokenCount - 1) / ((endTime - firstTokenTime) / 1000.0)`。

2. **ADB 定时采集真机 `PSS` 与 `Native Heap` 脚本**（保存为 `monitor_mem.sh`，推理期间在电脑终端跑）：
```bash
#!/usr/bin/env bash
PKG="${1:-com.example.ondevicellm}"
echo "timestamp,native_heap_kb,total_pss_kb"
while true; do
  TS=$(date +%H:%M:%S)
  OUT=$(adb shell dumpsys meminfo "$PKG")
  NATIVE=$(echo "$OUT" | awk '/Native Heap/ {print $3; exit}')
  PSS=$(echo "$OUT" | awk '/TOTAL PSS:/ {print $3; exit}')
  echo "${TS},${NATIVE:-0},${PSS:-0}"
  sleep 1
done
```

> **读懂输出的关键**：如果加载 `1.1 GB` 的 GGUF 后，`TOTAL PSS` 增加不多、且 `Native Heap` 只涨了约 `200～400 MB`（KV Cache + 计算缓冲），说明 `mmap` 生效且非常健康；如果 `Native Heap` 暴涨超过 `1.5 GB`，说明你把权重读进了匿名堆或发生了 Native 泄漏！

---

### C.3 三个必做真机破坏性实验（先预测，再实测，把数据写进简历报告）

#### 破坏性实验 1：量化位宽极限对比（`Q8_0` vs `Q4_K_M` vs `Q2_K`）
- **实验前先预测**：
  1. `Q8_0` 与 `Q4_K_M` 相比，体积大将近 2 倍，真机 `Tokens/s` 会掉多少？是否符合 `带宽 / 体积` 公式？
  2. `Q2_K` 体积最小、速度最快，但输出质量会在哪种问题上最先崩塌（例如 JSON 括号不闭合、陷入复读机）？
- **固定变量**：同一台手机、同一条 200 字 Prompt、`n_ctx=2048`、`n_threads=4`。

#### 破坏性实验 2：异构大小核线程数对比（8 线程全开 vs 仅绑 4 大核）
- **实验前先预测**：
  - 现代手机都是 8 核，但把 `n_threads` 从 `4` 改成 `8` 时，真机 `Tokens/s` 是变快还是变慢？连续生成 5 轮后机身温度与第 5 轮降频幅度有何差异？
- **实测方法**：对比 `n_threads = 2, 4, 6, 8` 四组配置，记录第 1 轮与连续推理 3 分钟后的 `Tokens/s`。你会直观验证“小核拖慢同步屏障”的物理现象！

#### 破坏性实验 3：长短 Context 窗口压力对比（`n_ctx=1024` vs `4096` vs `8192`）
- **实验前先预测**：
  - 把 `n_ctx` 从 `1024` 拉大到 `8192` 后，`Native Heap` 涨了多少 MB？输入一段 2000 字长文档时，首字延迟（TTFT）会从几秒飙升到几秒？在 8GB 手机切后台再切回时，哪一档最先被 LMK 杀掉？
- **实测记录表模板**（完成后直接放入你的开源项目报告）：

| 实验维度 | 配置参数 | 加载耗时 (ms) | TTFT (ms) | Decode (Tokens/s) | Native Heap (MB) | TOTAL PSS (MB) | 观察结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 量化对比 | `Q8_0` | _待测_ | _待测_ | _待测_ | _待测_ | _待测_ | _待填_ |
| 量化对比 | `Q4_K_M` | _待测_ | _待测_ | _待测_ | _待测_ | _待测_ | _待填_ |
| 量化对比 | `Q2_K` | _待测_ | _待测_ | _待测_ | _待测_ | _待测_ | _待填_ |
| 线程对比 | `n_threads=4` | _待测_ | _待测_ | _待测_ | _待测_ | _待测_ | _待填_ |
| 线程对比 | `n_threads=8` | _待测_ | _待测_ | _待测_ | _待测_ | _待测_ | _待填_ |
| 上下文对比 | `n_ctx=1024` | _待测_ | _待测_ | _待测_ | _待测_ | _待测_ | _待填_ |
| 上下文对比 | `n_ctx=4096` | _待测_ | _待测_ | _待测_ | _待测_ | _待测_ | _待填_ |
| 上下文对比 | `n_ctx=8192` | _待测_ | _待测_ | _待测_ | _待测_ | _待测_ | _待填_ |

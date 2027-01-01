# AI-Side

从 CUDA 访存、GEMM，到 llama.cpp、vLLM、TensorRT-LLM，再到量化推理，并把 Qwen2.5-0.5B Instruct Q4_0 部署到安卓环境。

测试机器是 RTX 3060 Laptop，6 GB 显存，Compute Capability 8.6。下面的数字都来自本机实测。

## 安卓部署结果

在 Google Play 游戏电脑版模拟器上安装 llama.cpp Android 示例，加载 Qwen2.5-0.5B Instruct Q4_0 后可以完成对话。应用常驻内存大约 822 MB，上下文 8192。

![部署到安卓机](android-deploy/部署到安卓机.png)

0.5B 模型适合验证端侧能否加载和生成。开放式长回答容易重复，这是模型规模本身的限制。

## 优化前后对比

### CUDA 访存

`N = 4,194,304` 个 float。有用数据量相同，只改线程访问的地址间隔。

| stride | Kernel | 有效带宽 |
| --- | --- | --- |
| 1 | 0.109 ms | 307 GB/s |
| 2 | 0.231 ms | 145 GB/s |
| 4 | 0.461 ms | 73 GB/s |
| 8 | 0.938 ms | 36 GB/s |
| 32 | 1.123 ms | 30 GB/s |

归约把同样的 `N` 个数加起来：

| 写法 | Kernel |
| --- | --- |
| 全局 `atomicAdd` | 6.71 ms |
| shared memory 分块归约 | 0.058 ms |

shared memory 版本大约快 115 倍。

### GEMM

`C = A × B`，FP32，`N = 2048`。

| 实现 | Kernel | GFLOPS |
| --- | --- | --- |
| CPU | 1500.7 ms | 11.4 |
| 朴素 CUDA | 22.47 ms | 764 |
| tiled-16 | 16.53 ms | 1039 |
| tiled-32 | 16.86 ms | 1019 |
| cuBLAS | 2.87 ms | 5995 |

分块后比朴素 CUDA 更快。cuBLAS 仍是这张卡上的上界。

### 权重量化

本地 Qwen2.5-0.5B-Instruct 先转成 BF16 GGUF，再量化。速度用 `llama-bench`，prompt 512，生成 128。困惑度用 WikiText-2 前 40 段，上下文 512，越低越好。

| 模型 | 权重大小 | Prefill | 生成速度 | 困惑度 |
| --- | --- | --- | --- | --- |
| BF16 | 942 MiB | 16984 token/s | 231 token/s | 13.76 |
| Q8_0 | 501 MiB | 23762 token/s | 386 token/s | 13.81 |
| Q4_K_M | 374 MiB | 19669 token/s | 448 token/s | 14.06 |
| Q4_0 | 330 MiB | 19511 token/s | 473 token/s | 15.79 |

Q8_0 几乎保住 BF16 的质量。Q4_K_M 生成更快，困惑度升到 14.06。Q4_0 文件最小、生成最快，困惑度升到 15.79。

同一套官方 Q4_K_M，GPU 生成 451 token/s，CPU 生成 84 token/s。

### KV Cache 量化

权重固定为本地 Q4_K_M，只改 K/V 的存储类型。上下文 32768 时：

| KV 类型 | KV 大小 |
| --- | --- |
| FP16 | 384 MiB |
| Q8_0 | 204 MiB |
| Q4_0 | 108 MiB |

32K 上下文、`K=Q8_0`、`V=Q4_0` 时，KV 从 384 MiB 降到 156 MiB，整卡占用从 1056 MiB 降到 829 MiB。预填充从 7911 token/s 到 7796 token/s，困惑度从 12.73 升到 12.88。

上下文 512 时，V 压到 Q4_0 的困惑度是 14.14；K 压到 Q4_0 的困惑度是 117.67。K 比 V 更敏感。

短上下文里，KV 量化会变慢，因为每一步都要还原压缩后的 K/V：

| KV | Prefill 512 | 生成 128 | 已有 4096 token 后再生成 |
| --- | --- | --- | --- |
| FP16 | 19612 token/s | 421 token/s | 199 token/s |
| Q8_0 | 12319 token/s | 370 token/s | 184 token/s |
| Q4_0 | 8209 token/s | 235 token/s | 210 token/s |

### 推理引擎

同一模型，prompt 512，生成 128。

| 引擎 | 精度 | Prefill | 生成速度 |
| --- | --- | --- | --- |
| llama.cpp | Q4_K_M | 20310 token/s | 451 token/s |
| vLLM | FP16 | 30133 token/s | 177 token/s |
| TensorRT-LLM | BF16 | 48685 token/s | 219 token/s |

Prefill 是 TensorRT-LLM 最快。生成阶段是 llama.cpp 的 Q4 最快，因为每个 token 读取的权重字节更少。

### 自定义 CUDA 算子

| 算子 | 优化前 | 优化后 |
| --- | --- | --- |
| Q4_0 反量化 | 单线程拆整块，0.449 ms，44.3 GB/s | warp 合并写出，0.075 ms，265.3 GB/s |
| Q4 GEMV | 先反量化再乘，0.135 ms | 融合反量化和点积，0.022 ms |

RMSNorm 0.018 ms，RoPE 0.020 ms。校验误差为 0。

### 完整前向

`cuda-infer` 用上述算子跑完 Qwen2.5-0.5B Q4_0。和 llama.cpp 对拍：首 token 都是 576，随后 8 个 greedy token 一致。logit 余弦相似度 0.999593，平均绝对误差 0.065，最大绝对误差 0.401。误差来自激活精度：llama.cpp 把激活量化成 Q8_1，`cuda-infer` 使用 FP32。

## 目录

| 目录 | 内容 |
| --- | --- |
| `cuda-vector-add` | CUDA 向量加法 |
| `cuda-memory` | 访存实验 |
| `cuda-gemm` | GEMM |
| `cuda-ops` | Q4_0 反量化、RMSNorm、RoPE、融合 GEMV |
| `cuda-infer` | Qwen2.5-0.5B Q4_0 完整前向 |
| `quant-lab` | 量化实验 |
| `vllm-bench` | vLLM 基准 |
| `trtllm-bench` | TensorRT-LLM 基准 |
| `android-deploy` | 安卓部署产物和结果截图 |
| `llama.cpp` | 上游 llama.cpp，需单独检出 |
| `models` | 本地 GGUF，不纳入版本库 |

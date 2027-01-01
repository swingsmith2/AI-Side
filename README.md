# AI-Side

从 CUDA 访存、GEMM，到 llama.cpp、vLLM、TensorRT-LLM，再到量化推理，并把 Qwen2.5-0.5B Instruct Q4_0 部署到安卓环境。

## 安卓部署结果

在 Google Play 游戏电脑版模拟器上安装 llama.cpp Android 示例，加载 Qwen2.5-0.5B Instruct Q4_0 后可以完成对话。

![部署到安卓机](android-deploy/部署到安卓机.png)

0.5B 模型适合验证端侧能否加载和生成。开放式长回答容易重复，这是模型规模本身的限制。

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

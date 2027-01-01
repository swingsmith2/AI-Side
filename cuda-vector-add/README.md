# cuda-vector-add

RTX 3060（sm_86）上的 CUDA Vector Add：CPU 对照、Kernel 计时、端到端计时和正确性校验。

Toolkit 装在用户目录 `~/.local/cuda-13.4`（WSL 不安装 Linux 显卡驱动）。

```bash
export PATH="$HOME/.local/cuda-13.4/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.local/cuda-13.4/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/cuda_vector_add
./build/cuda_vector_add 1024
./build/cuda_vector_add 4194304
```

# cuda-memory

CUDA 访存实验：合并访问对比跨步访问、grid-stride 覆盖全数组、shared memory 归约。

```bash
source ~/.bashrc
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/cuda_memory
./build/cuda_memory 16777216
```

先看 `Validation` 是否为 `PASSED`，再比 Kernel 时间和有效带宽。

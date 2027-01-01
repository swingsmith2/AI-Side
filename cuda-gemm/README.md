# cuda-gemm

行主序方阵乘法 `C = A × B`：CPU 对照、朴素 CUDA、shared memory 分块、cuBLAS。

```bash
source ~/.bashrc
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/cuda_gemm
./build/cuda_gemm 2048
```

先看每一行的 `check` 是否为 `PASSED`，再比 Kernel 时间和 GFLOPS。

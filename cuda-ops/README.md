# CUDA ops: Q4_0 dequant, RMSNorm, RoPE

Three kernels used by Qwen2.5-0.5B inference:

- `Q4_0` dequant: 32 weights share one FP16 scale, values stored as signed 4-bit integers. The naive kernel lets one thread unpack a whole block. The warp kernel lets 32 threads write 32 contiguous floats.
- RMSNorm: `y = x / sqrt(mean(x^2) + eps) * weight`, hidden size 896, eps `1e-6`
- RoPE: NeoX-style rotary embedding, head dim 64, theta `1e6`
- Q4 GEMV: compare dequant-then-multiply with a fused kernel that never writes the FP32 weight matrix

```bash
source ~/.bashrc
cd ~/WorkSpace/X/AI-Side/cuda-ops
cmake -S . -B build -G Ninja
cmake --build build
./build/cuda_ops
```

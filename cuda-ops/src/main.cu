#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::cerr << "CUDA error: " << cudaGetErrorString(err__)           \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// Same layout as llama.cpp block_q4_0: 32 signed 4-bit values + one FP16 scale.
static constexpr int QK4_0 = 32;

struct block_q4_0 {
    __half d;
    uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_q4_0) == 18, "Q4_0 block must be 18 bytes");

struct Timer {
    cudaEvent_t start{};
    cudaEvent_t stop{};

    Timer() {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }
    ~Timer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    void begin() { CUDA_CHECK(cudaEventRecord(start)); }

    float endMs() {
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

template <typename Launch>
double benchKernel(Launch launch, int warmup, int iterations) {
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    Timer timer;
    timer.begin();
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CUDA_CHECK(cudaGetLastError());
    return static_cast<double>(timer.endMs()) / iterations;
}

bool closeEnough(float got, float ref, float abs_tol, float rel_tol) {
    float scale = std::max(1.0f, std::fabs(ref));
    return std::fabs(got - ref) <= abs_tol + rel_tol * scale;
}

float maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

// One thread unpacks one Q4_0 block into 32 floats.
// Adjacent threads write blocks 32 floats apart, so the stores are strided.
__global__ void dequantQ4_0Naive(const block_q4_0* in, float* out, int nblocks) {
    int block = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (block >= nblocks) {
        return;
    }

    const block_q4_0& b = in[block];
    float d = __half2float(b.d);
    float* y = out + block * QK4_0;

    for (int j = 0; j < QK4_0 / 2; ++j) {
        int x0 = static_cast<int>(b.qs[j] & 0x0F) - 8;
        int x1 = static_cast<int>(b.qs[j] >> 4) - 8;
        y[j] = static_cast<float>(x0) * d;
        y[j + QK4_0 / 2] = static_cast<float>(x1) * d;
    }
}

// One warp owns one Q4_0 block. Lane t writes out[t], so a warp stores 32 contiguous floats.
__global__ void dequantQ4_0Warp(const block_q4_0* in, float* out, int nblocks) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int warp = tid / 32;
    int lane = tid & 31;
    int warps = static_cast<int>(gridDim.x * blockDim.x) / 32;

    for (int block = warp; block < nblocks; block += warps) {
        const block_q4_0& b = in[block];
        float d = __half2float(b.d);
        int j = lane & 15;
        int q = b.qs[j];
        int nibble = (lane < 16) ? (q & 0x0F) : (q >> 4);
        out[block * QK4_0 + lane] = static_cast<float>(nibble - 8) * d;
    }
}

__global__ void copyFloat(const float* in, float* out, int n) {
    int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        out[i] = in[i];
    }
}

void dequantQ4_0Cpu(const std::vector<block_q4_0>& in, std::vector<float>& out) {
    int nblocks = static_cast<int>(in.size());
    for (int i = 0; i < nblocks; ++i) {
        float d = __half2float(in[i].d);
        for (int j = 0; j < QK4_0 / 2; ++j) {
            int x0 = static_cast<int>(in[i].qs[j] & 0x0F) - 8;
            int x1 = static_cast<int>(in[i].qs[j] >> 4) - 8;
            out[i * QK4_0 + j] = static_cast<float>(x0) * d;
            out[i * QK4_0 + j + QK4_0 / 2] = static_cast<float>(x1) * d;
        }
    }
}

// One block owns one row. Threads cooperate on the sum of squares, then write the normalized row.
__global__ void rmsNorm(const float* x, const float* weight, float* y, int cols, float eps) {
    extern __shared__ float sdata[];

    int row = static_cast<int>(blockIdx.x);
    int tid = static_cast<int>(threadIdx.x);
    const float* row_x = x + static_cast<size_t>(row) * cols;
    float* row_y = y + static_cast<size_t>(row) * cols;

    float sum = 0.0f;
    for (int i = tid; i < cols; i += blockDim.x) {
        float v = row_x[i];
        sum += v * v;
    }
    sdata[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    float scale = rsqrtf(sdata[0] / static_cast<float>(cols) + eps);
    for (int i = tid; i < cols; i += blockDim.x) {
        row_y[i] = row_x[i] * scale * weight[i];
    }
}

void rmsNormCpu(const std::vector<float>& x, const std::vector<float>& weight,
                std::vector<float>& y, int rows, int cols, float eps) {
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int c = 0; c < cols; ++c) {
            double v = x[static_cast<size_t>(r) * cols + c];
            sum += v * v;
        }
        float scale = 1.0f / std::sqrt(static_cast<float>(sum / cols) + eps);
        for (int c = 0; c < cols; ++c) {
            size_t i = static_cast<size_t>(r) * cols + c;
            y[i] = x[i] * scale * weight[c];
        }
    }
}

// NeoX RoPE: rotate (i, i + head_dim/2). Matches Qwen2 / llama.cpp rope_neox.
__global__ void ropeNeox(const float* x, float* y, int tokens, int heads, int head_dim,
                         float theta_base) {
    int pair = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int half = head_dim / 2;
    int pairs_per_token = heads * half;
    int total_pairs = tokens * pairs_per_token;
    if (pair >= total_pairs) {
        return;
    }

    int token = pair / pairs_per_token;
    int rem = pair % pairs_per_token;
    int head = rem / half;
    int i = rem % half;

    float freq = 1.0f / powf(theta_base, (2.0f * i) / static_cast<float>(head_dim));
    float angle = static_cast<float>(token) * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    size_t base = (static_cast<size_t>(token) * heads + head) * head_dim;
    float x0 = x[base + i];
    float x1 = x[base + i + half];
    y[base + i] = x0 * c - x1 * s;
    y[base + i + half] = x0 * s + x1 * c;
}

__device__ float warpReduceSum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

// y = W x, W is already FP32. One warp owns one output row.
__global__ void gemvF32(const float* W, const float* x, float* y, int rows, int cols) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int warp = tid / 32;
    int lane = tid & 31;
    int warps = static_cast<int>(gridDim.x * blockDim.x) / 32;

    for (int row = warp; row < rows; row += warps) {
        float sum = 0.0f;
        const float* w = W + static_cast<size_t>(row) * cols;
        for (int c = lane; c < cols; c += 32) {
            sum += w[c] * x[c];
        }
        sum = warpReduceSum(sum);
        if (lane == 0) {
            y[row] = sum;
        }
    }
}

// y = W x, W stays in Q4_0. One warp unpacks one block at a time and never writes FP32 weights.
__global__ void gemvQ4Fused(const block_q4_0* W, const float* x, float* y, int rows, int cols) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int warp = tid / 32;
    int lane = tid & 31;
    int warps = static_cast<int>(gridDim.x * blockDim.x) / 32;
    int nblocks = cols / QK4_0;

    for (int row = warp; row < rows; row += warps) {
        const block_q4_0* row_blocks = W + static_cast<size_t>(row) * nblocks;
        float sum = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const block_q4_0& blk = row_blocks[b];
            float d = __half2float(blk.d);
            int j = lane & 15;
            int q = blk.qs[j];
            int nibble = (lane < 16) ? (q & 0x0F) : (q >> 4);
            float w = static_cast<float>(nibble - 8) * d;
            sum += w * x[b * QK4_0 + lane];
        }
        sum = warpReduceSum(sum);
        if (lane == 0) {
            y[row] = sum;
        }
    }
}

void gemvCpu(const std::vector<float>& W, const std::vector<float>& x, std::vector<float>& y,
             int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum += static_cast<double>(W[static_cast<size_t>(r) * cols + c]) * x[c];
        }
        y[r] = static_cast<float>(sum);
    }
}

void ropeNeoxCpu(const std::vector<float>& x, std::vector<float>& y, int tokens, int heads,
                 int head_dim, float theta_base) {
    int half = head_dim / 2;
    for (int token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            size_t base = (static_cast<size_t>(token) * heads + head) * head_dim;
            for (int i = 0; i < half; ++i) {
                float freq = 1.0f / std::pow(theta_base, (2.0f * i) / static_cast<float>(head_dim));
                float angle = static_cast<float>(token) * freq;
                float c = std::cos(angle);
                float s = std::sin(angle);
                float x0 = x[base + i];
                float x1 = x[base + i + half];
                y[base + i] = x0 * c - x1 * s;
                y[base + i + half] = x0 * s + x1 * c;
            }
        }
    }
}

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    constexpr int warmup = 10;
    constexpr int iterations = 50;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "CUDA ops for Qwen2.5-0.5B shapes\n";
    std::cout << "================================\n";

    // ----- Q4_0 dequant: one FFN weight matrix, 4864 x 896 -----
    {
        const int rows = 4864;
        const int cols = 896;
        const int n = rows * cols;
        const int nblocks = n / QK4_0;

        std::vector<block_q4_0> h_q(nblocks);
        for (int i = 0; i < nblocks; ++i) {
            h_q[i].d = __float2half(0.02f + 0.01f * dist(rng));
            for (int j = 0; j < QK4_0 / 2; ++j) {
                uint8_t lo = static_cast<uint8_t>(rng() & 0x0F);
                uint8_t hi = static_cast<uint8_t>(rng() & 0x0F);
                h_q[i].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }

        std::vector<float> h_ref(n), h_got(n);
        dequantQ4_0Cpu(h_q, h_ref);

        block_q4_0* d_q = nullptr;
        float* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(block_q4_0)));
        CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(block_q4_0), cudaMemcpyHostToDevice));

        int threads = 256;
        int naive_blocks = (nblocks + threads - 1) / threads;
        int warp_blocks = (nblocks * 32 + threads - 1) / threads;
        auto launch_naive = [&]() { dequantQ4_0Naive<<<naive_blocks, threads>>>(d_q, d_out, nblocks); };
        auto launch_warp = [&]() { dequantQ4_0Warp<<<warp_blocks, threads>>>(d_q, d_out, nblocks); };

        launch_naive();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        float err_naive = maxAbsDiff(h_got, h_ref);

        launch_warp();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        float err_warp = maxAbsDiff(h_got, h_ref);

        double bytes = static_cast<double>(nblocks) * sizeof(block_q4_0) + static_cast<double>(n) * sizeof(float);
        double ms_naive = benchKernel(launch_naive, warmup, iterations);
        double ms_warp = benchKernel(launch_warp, warmup, iterations);

        float* d_copy = nullptr;
        CUDA_CHECK(cudaMalloc(&d_copy, n * sizeof(float)));
        int copy_blocks = (n + threads - 1) / threads;
        auto launch_copy = [&]() { copyFloat<<<copy_blocks, threads>>>(d_out, d_copy, n); };
        double ms_copy = benchKernel(launch_copy, warmup, iterations);
        double copy_bytes = static_cast<double>(n) * sizeof(float) * 2.0;

        std::cout << "\n[1] Q4_0 dequant  matrix=" << rows << "x" << cols
                  << "  blocks=" << nblocks << "\n";
        std::cout << "    packed size = " << (nblocks * sizeof(block_q4_0) / 1024.0 / 1024.0)
                  << " MiB, FP32 size = " << (n * sizeof(float) / 1024.0 / 1024.0) << " MiB\n";
        std::cout << "    naive  max abs err = " << err_naive
                  << (err_naive == 0.0f ? "  PASSED" : "  CHECK")
                  << "  time = " << ms_naive << " ms  bandwidth = " << (bytes / (ms_naive * 1.0e6))
                  << " GB/s\n";
        std::cout << "    warp   max abs err = " << err_warp
                  << (err_warp == 0.0f ? "  PASSED" : "  CHECK")
                  << "  time = " << ms_warp << " ms  bandwidth = " << (bytes / (ms_warp * 1.0e6))
                  << " GB/s\n";
        std::cout << "    FP32 copy ceiling = " << ms_copy << " ms  bandwidth = "
                  << (copy_bytes / (ms_copy * 1.0e6)) << " GB/s\n";

        CUDA_CHECK(cudaFree(d_copy));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_out));
    }

    // ----- RMSNorm: 512 tokens, hidden 896 -----
    {
        const int rows = 512;
        const int cols = 896;
        const int n = rows * cols;
        const float eps = 1e-6f;

        std::vector<float> h_x(n), h_w(cols), h_ref(n), h_got(n);
        for (float& v : h_x) v = dist(rng);
        for (float& v : h_w) v = 0.5f + 0.5f * dist(rng);
        rmsNormCpu(h_x, h_w, h_ref, rows, cols, eps);

        float *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, cols * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), cols * sizeof(float), cudaMemcpyHostToDevice));

        int threads = 256;
        auto launch = [&]() {
            rmsNorm<<<rows, threads, threads * sizeof(float)>>>(d_x, d_w, d_y, cols, eps);
        };
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));

        float err = maxAbsDiff(h_got, h_ref);
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (!closeEnough(h_got[i], h_ref[i], 1e-5f, 1e-4f)) {
                ok = false;
                break;
            }
        }
        double ms = benchKernel(launch, warmup, iterations);
        double bytes = static_cast<double>(n) * sizeof(float) * 2.0 + static_cast<double>(cols) * sizeof(float);
        double gbps = bytes / (ms * 1.0e6);

        std::cout << "\n[2] RMSNorm  tokens=" << rows << " hidden=" << cols << " eps=1e-6\n";
        std::cout << "    max abs err = " << err << (ok ? "  PASSED" : "  FAILED") << "\n";
        std::cout << "    kernel time = " << ms << " ms, effective bandwidth = " << gbps << " GB/s\n";

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_y));
    }

    // ----- RoPE: 512 tokens, 14 Q heads, head dim 64 -----
    {
        const int tokens = 512;
        const int heads = 14;
        const int head_dim = 64;
        const int n = tokens * heads * head_dim;
        const float theta = 1000000.0f;

        std::vector<float> h_x(n), h_ref(n), h_got(n);
        for (float& v : h_x) v = dist(rng);
        ropeNeoxCpu(h_x, h_ref, tokens, heads, head_dim, theta);

        float *d_x = nullptr, *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        int pairs = tokens * heads * (head_dim / 2);
        int threads = 256;
        int blocks = (pairs + threads - 1) / threads;
        auto launch = [&]() { ropeNeox<<<blocks, threads>>>(d_x, d_y, tokens, heads, head_dim, theta); };
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));

        float err = maxAbsDiff(h_got, h_ref);
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (!closeEnough(h_got[i], h_ref[i], 1e-5f, 1e-4f)) {
                ok = false;
                break;
            }
        }
        double ms = benchKernel(launch, warmup, iterations);
        double bytes = static_cast<double>(n) * sizeof(float) * 2.0;
        double gbps = bytes / (ms * 1.0e6);

        std::cout << "\n[3] RoPE NeoX  tokens=" << tokens << " heads=" << heads
                  << " head_dim=" << head_dim << " theta=" << theta << "\n";
        std::cout << "    max abs err = " << err << (ok ? "  PASSED" : "  FAILED") << "\n";
        std::cout << "    kernel time = " << ms << " ms, effective bandwidth = " << gbps << " GB/s\n";

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y));
    }

    // ----- Decode-style GEMV: one token times a Q4 FFN matrix -----
    {
        const int rows = 4864;
        const int cols = 896;
        const int n = rows * cols;
        const int nblocks = n / QK4_0;

        std::vector<block_q4_0> h_q(nblocks);
        for (int i = 0; i < nblocks; ++i) {
            h_q[i].d = __float2half(0.02f + 0.01f * dist(rng));
            for (int j = 0; j < QK4_0 / 2; ++j) {
                uint8_t lo = static_cast<uint8_t>(rng() & 0x0F);
                uint8_t hi = static_cast<uint8_t>(rng() & 0x0F);
                h_q[i].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
        std::vector<float> h_w(n), h_x(cols), h_ref(rows), h_unfused(rows), h_fused(rows);
        dequantQ4_0Cpu(h_q, h_w);
        for (float& v : h_x) v = dist(rng);
        gemvCpu(h_w, h_x, h_ref, rows, cols);

        block_q4_0* d_q = nullptr;
        float *d_w = nullptr, *d_x = nullptr, *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(block_q4_0)));
        CUDA_CHECK(cudaMalloc(&d_w, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x, cols * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, rows * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(block_q4_0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), cols * sizeof(float), cudaMemcpyHostToDevice));

        int threads = 256;
        int warp_blocks = (nblocks * 32 + threads - 1) / threads;
        int gemv_blocks = (rows * 32 + threads - 1) / threads;
        auto launch_unfused = [&]() {
            dequantQ4_0Warp<<<warp_blocks, threads>>>(d_q, d_w, nblocks);
            gemvF32<<<gemv_blocks, threads>>>(d_w, d_x, d_y, rows, cols);
        };
        auto launch_fused = [&]() { gemvQ4Fused<<<gemv_blocks, threads>>>(d_q, d_x, d_y, rows, cols); };

        launch_unfused();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_unfused.data(), d_y, rows * sizeof(float), cudaMemcpyDeviceToHost));

        launch_fused();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_fused.data(), d_y, rows * sizeof(float), cudaMemcpyDeviceToHost));

        float err_unfused = maxAbsDiff(h_unfused, h_ref);
        float err_fused = maxAbsDiff(h_fused, h_ref);
        bool ok_unfused = true;
        bool ok_fused = true;
        for (int i = 0; i < rows; ++i) {
            if (!closeEnough(h_unfused[i], h_ref[i], 1e-3f, 1e-4f)) ok_unfused = false;
            if (!closeEnough(h_fused[i], h_ref[i], 1e-3f, 1e-4f)) ok_fused = false;
        }

        double ms_unfused = benchKernel(launch_unfused, warmup, iterations);
        double ms_fused = benchKernel(launch_fused, warmup, iterations);
        double q_mib = nblocks * sizeof(block_q4_0) / 1024.0 / 1024.0;
        double fp32_mib = n * sizeof(float) / 1024.0 / 1024.0;

        std::cout << "\n[4] Q4 GEMV  y = W x   W=" << rows << "x" << cols << "\n";
        std::cout << "    packed W = " << q_mib << " MiB, dequant workspace = " << fp32_mib << " MiB\n";
        std::cout << "    unfused max abs err = " << err_unfused
                  << (ok_unfused ? "  PASSED" : "  FAILED")
                  << "  time = " << ms_unfused << " ms\n";
        std::cout << "    fused   max abs err = " << err_fused
                  << (ok_fused ? "  PASSED" : "  FAILED")
                  << "  time = " << ms_fused << " ms\n";

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y));
    }

    return 0;
}

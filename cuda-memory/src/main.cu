#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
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

// Adjacent threads touch adjacent addresses. One warp lands in a few cache lines.
__global__ void copyStrided(const float* in, float* out, size_t n, int stride) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) {
        size_t i = tid * static_cast<size_t>(stride);
        out[i] = in[i];
    }
}

__global__ void vectorAddOnePerThread(const float* A, const float* B, float* C, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

// Each thread walks the array with step = total threads, so a small grid still covers N.
__global__ void vectorAddGridStride(const float* A, const float* B, float* C, size_t N) {
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
        C[i] = A[i] + B[i];
    }
}

__global__ void reduceAtomic(const float* in, float* out, size_t n) {
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        atomicAdd(out, in[i]);
    }
}

// Load with a grid-stride loop, then reduce inside the block with shared memory.
__global__ void reduceShared(const float* in, float* partial, size_t n) {
    extern __shared__ float sdata[];

    unsigned tid = threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float sum = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        sum += in[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    // Sequential addressing: tid and tid+s stay in step, fewer shared-memory bank conflicts.
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial[blockIdx.x] = sdata[0];
    }
}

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

bool closeEnough(double got, double ref, double rel) {
    double scale = std::max(1.0, std::fabs(ref));
    return std::fabs(got - ref) <= rel * scale;
}

int main(int argc, char** argv) {
    size_t n = 1ull << 22;
    if (argc > 1) {
        n = std::stoull(argv[1]);
    }
    if (n < 1024 || (n & (n - 1)) != 0) {
        std::cerr << "N must be a power of two and at least 1024.\n";
        return EXIT_FAILURE;
    }

    const int threads = 256;
    const int warmup = 5;
    const int iterations = 50;

    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout << "====================================\n";
    std::cout << " CUDA Memory Access Lab\n";
    std::cout << "====================================\n";
    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << "\n";
    std::cout << "Warp size: " << prop.warpSize << "\n";
    std::cout << "Shared memory per block: " << prop.sharedMemPerBlock / 1024 << " KB\n";
    std::cout << "N: " << n << "\n";
    std::cout << "Threads per block: " << threads << "\n";

    bool allPassed = true;

    // ------------------------------------------------------------------
    // 1. Coalesced vs strided copy. Same number of useful floats each time.
    // ------------------------------------------------------------------
    std::cout << "\n========== 1. Coalesced vs strided copy ==========\n";
    std::cout << std::left << std::setw(10) << "stride"
              << std::setw(14) << "kernel_ms"
              << std::setw(16) << "useful_GB/s"
              << "check\n";

    const int strides[] = {1, 2, 4, 8, 16, 32};
    for (int stride : strides) {
        size_t span = n * static_cast<size_t>(stride);
        size_t bytes = span * sizeof(float);

        std::vector<float> h_in(span, 0.0f);
        std::vector<float> h_out(span, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            h_in[i * static_cast<size_t>(stride)] = static_cast<float>(i);
        }

        float* d_in = nullptr;
        float* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, bytes));
        CUDA_CHECK(cudaMalloc(&d_out, bytes));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_out, 0, bytes));

        size_t blocks = (n + threads - 1) / threads;
        auto launch = [&]() {
            copyStrided<<<static_cast<unsigned>(blocks), threads>>>(d_in, d_out, n, stride);
        };
        double ms = benchKernel(launch, warmup, iterations);

        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
            size_t idx = i * static_cast<size_t>(stride);
            if (h_out[idx] != h_in[idx]) {
                ok = false;
                break;
            }
        }
        allPassed = allPassed && ok;

        // Useful traffic: read n floats and write n floats.
        double usefulGB = (2.0 * static_cast<double>(n) * sizeof(float)) / 1e9;
        double bw = usefulGB / (ms / 1000.0);

        std::cout << std::left << std::setw(10) << stride
                  << std::fixed << std::setprecision(4) << std::setw(14) << ms
                  << std::setprecision(2) << std::setw(16) << bw
                  << (ok ? "PASSED" : "FAILED") << "\n";

        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
    }

    // ------------------------------------------------------------------
    // 2. One thread per element vs grid-stride, including a short grid.
    // ------------------------------------------------------------------
    std::cout << "\n========== 2. One-per-thread vs grid-stride ==========\n";

    std::vector<float> h_A(n), h_B(n), h_C(n), h_ref(n);
    for (size_t i = 0; i < n; ++i) {
        h_A[i] = static_cast<float>(i % 97);
        h_B[i] = static_cast<float>(i % 13);
        h_ref[i] = h_A[i] + h_B[i];
    }

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    size_t vecBytes = n * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_A, vecBytes));
    CUDA_CHECK(cudaMalloc(&d_B, vecBytes));
    CUDA_CHECK(cudaMalloc(&d_C, vecBytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), vecBytes, cudaMemcpyHostToDevice));

    size_t fullBlocks = (n + threads - 1) / threads;
    const unsigned shortBlocks = 256;

    auto checkAdd = [&](const char* name, bool expectPass) {
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, vecBytes, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
            if (h_C[i] != h_ref[i]) {
                ok = false;
                break;
            }
        }
        std::cout << name << ": " << (ok ? "PASSED" : "FAILED");
        if (!expectPass) {
            std::cout << "  (short grid cannot cover N with one element per thread)";
        }
        std::cout << "\n";
        if (expectPass) {
            allPassed = allPassed && ok;
        } else {
            // The short one-per-thread launch is supposed to fail. A pass would mean the test is wrong.
            allPassed = allPassed && !ok;
        }
        return ok;
    };

    CUDA_CHECK(cudaMemset(d_C, 0, vecBytes));
    double oneMs = benchKernel(
        [&]() {
            vectorAddOnePerThread<<<static_cast<unsigned>(fullBlocks), threads>>>(d_A, d_B, d_C, n);
        },
        warmup, iterations);
    checkAdd("one-per-thread, full grid", true);

    CUDA_CHECK(cudaMemset(d_C, 0, vecBytes));
    double strideMs = benchKernel(
        [&]() {
            vectorAddGridStride<<<static_cast<unsigned>(fullBlocks), threads>>>(d_A, d_B, d_C, n);
        },
        warmup, iterations);
    checkAdd("grid-stride, full grid", true);

    CUDA_CHECK(cudaMemset(d_C, 0, vecBytes));
    vectorAddOnePerThread<<<shortBlocks, threads>>>(d_A, d_B, d_C, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    checkAdd("one-per-thread, 256 blocks", false);

    CUDA_CHECK(cudaMemset(d_C, 0, vecBytes));
    double shortStrideMs = benchKernel(
        [&]() {
            vectorAddGridStride<<<shortBlocks, threads>>>(d_A, d_B, d_C, n);
        },
        warmup, iterations);
    checkAdd("grid-stride, 256 blocks", true);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "one-per-thread full grid kernel: " << oneMs << " ms\n";
    std::cout << "grid-stride full grid kernel:    " << strideMs << " ms\n";
    std::cout << "grid-stride 256-block kernel:    " << shortStrideMs << " ms\n";

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    // ------------------------------------------------------------------
    // 3. Global atomic reduction vs shared-memory reduction.
    // ------------------------------------------------------------------
    std::cout << "\n========== 3. Reduction ==========\n";

    std::vector<float> h_in(n, 1.0f);
    const double refSum = static_cast<double>(n);

    float* d_in = nullptr;
    float* d_atomic = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, vecBytes));
    CUDA_CHECK(cudaMalloc(&d_atomic, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), vecBytes, cudaMemcpyHostToDevice));

    size_t reduceBlocks = std::min(fullBlocks, static_cast<size_t>(1024));

    CUDA_CHECK(cudaMemset(d_atomic, 0, sizeof(float)));
    // Time the kernel only. The output is cleared again before the checksum launch.
    double atomicMs = benchKernel(
        [&]() {
            reduceAtomic<<<static_cast<unsigned>(reduceBlocks), threads>>>(d_in, d_atomic, n);
        },
        warmup, iterations);
    CUDA_CHECK(cudaMemset(d_atomic, 0, sizeof(float)));
    reduceAtomic<<<static_cast<unsigned>(reduceBlocks), threads>>>(d_in, d_atomic, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float atomicSum = 0.0f;
    CUDA_CHECK(cudaMemcpy(&atomicSum, d_atomic, sizeof(float), cudaMemcpyDeviceToHost));
    bool atomicOk = closeEnough(atomicSum, refSum, 1e-4);
    allPassed = allPassed && atomicOk;

    float* d_partial = nullptr;
    CUDA_CHECK(cudaMalloc(&d_partial, reduceBlocks * sizeof(float)));
    double sharedMs = benchKernel(
        [&]() {
            reduceShared<<<static_cast<unsigned>(reduceBlocks), threads, threads * sizeof(float)>>>(
                d_in, d_partial, n);
        },
        warmup, iterations);

    std::vector<float> h_partial(reduceBlocks);
    CUDA_CHECK(cudaMemcpy(h_partial.data(), d_partial, reduceBlocks * sizeof(float),
                          cudaMemcpyDeviceToHost));
    double sharedSum = 0.0;
    for (float v : h_partial) {
        sharedSum += v;
    }
    bool sharedOk = closeEnough(sharedSum, refSum, 1e-4);
    allPassed = allPassed && sharedOk;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "atomicAdd kernel:      " << atomicMs << " ms, sum=" << atomicSum
              << ", " << (atomicOk ? "PASSED" : "FAILED") << "\n";
    std::cout << "shared-memory kernel:  " << sharedMs << " ms, sum=" << sharedSum
              << ", " << (sharedOk ? "PASSED" : "FAILED") << "\n";
    if (sharedMs > 0.0) {
        std::cout << "atomic / shared:       " << (atomicMs / sharedMs) << "x slower for atomic\n";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_atomic));
    CUDA_CHECK(cudaFree(d_partial));

    std::cout << "\nValidation: " << (allPassed ? "PASSED" : "FAILED") << "\n";
    return allPassed ? EXIT_SUCCESS : EXIT_FAILURE;
}

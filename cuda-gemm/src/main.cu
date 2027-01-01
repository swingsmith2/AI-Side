#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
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

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st__ = (call);                                          \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                   \
            std::cerr << "cuBLAS error: " << static_cast<int>(st__)            \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// One thread computes one C element. A is reused from global memory for every column.
__global__ void gemmNaive(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) {
            sum += A[row * n + k] * B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

// Each block owns a TILE x TILE patch of C and walks K in TILE-wide steps.
template <int TILE>
__global__ void gemmTiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    int tiles = (n + TILE - 1) / TILE;
    for (int t = 0; t < tiles; ++t) {
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < n && aCol < n) ? A[row * n + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < n && col < n) ? B[bRow * n + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; ++k) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

void gemmCPU(const std::vector<float>& A,
             const std::vector<float>& B,
             std::vector<float>& C,
             int n) {
    std::fill(C.begin(), C.end(), 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            float a = A[i * n + k];
            for (int j = 0; j < n; ++j) {
                C[i * n + j] += a * B[k * n + j];
            }
        }
    }
}

// Row-major C = A * B is column-major C = B * A with the same buffers.
void gemmCublas(cublasHandle_t handle,
                const float* A,
                const float* B,
                float* C,
                int n) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             n, n, n,
                             &alpha,
                             B, n,
                             A, n,
                             &beta,
                             C, n));
}

struct Check {
    float maxAbs = 0.0f;
    bool passed = false;
};

Check compare(const std::vector<float>& got, const std::vector<float>& ref) {
    Check c;
    for (size_t i = 0; i < ref.size(); ++i) {
        c.maxAbs = std::max(c.maxAbs, std::fabs(got[i] - ref[i]));
    }
    // FP32 accumulation order differs across CPU, naive CUDA, tiled CUDA, and cuBLAS.
    c.passed = c.maxAbs < 1e-2f;
    return c;
}

template <typename Launch>
double benchMs(Launch launch, int warmup, int iterations) {
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start{};
    cudaEvent_t stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return static_cast<double>(total) / iterations;
}

double gflops(int n, double ms) {
    double flops = 2.0 * static_cast<double>(n) * n * n;
    return flops / (ms / 1000.0) / 1e9;
}

void printRow(const char* name, double ms, int n, const Check& check) {
    std::cout << std::left << std::setw(16) << name
              << std::right << std::fixed
              << std::setw(12) << std::setprecision(3) << ms
              << std::setw(12) << std::setprecision(1) << gflops(n, ms)
              << std::setw(14) << std::setprecision(6) << check.maxAbs
              << "  " << (check.passed ? "PASSED" : "FAILED") << "\n";
}

int main(int argc, char** argv) {
    int n = 1024;
    if (argc > 1) {
        n = std::stoi(argv[1]);
    }
    if (n < 16 || n > 4096) {
        std::cerr << "N must be in 16..4096.\n";
        return EXIT_FAILURE;
    }

    const int warmup = 3;
    const int iterations = 10;

    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout << "====================================\n";
    std::cout << " CUDA GEMM Benchmark\n";
    std::cout << "====================================\n";
    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << "\n";
    std::cout << "Matrix: " << n << " x " << n << "  (C = A x B, row-major, FP32)\n";

    size_t elems = static_cast<size_t>(n) * static_cast<size_t>(n);
    size_t bytes = elems * sizeof(float);
    std::vector<float> h_A(elems), h_B(elems), h_ref(elems), h_got(elems);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < elems; ++i) {
        h_A[i] = dist(rng);
        h_B[i] = dist(rng);
    }

    auto cpuStart = std::chrono::high_resolution_clock::now();
    gemmCPU(h_A, h_B, h_ref, n);
    auto cpuEnd = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));

    std::cout << "\n"
              << std::left << std::setw(16) << "impl"
              << std::right << std::setw(12) << "kernel_ms"
              << std::setw(12) << "GFLOPS"
              << std::setw(14) << "max_abs_err"
              << "  check\n";

    Check cpuCheck{0.0f, true};
    printRow("cpu", cpuMs, n, cpuCheck);

    bool allPassed = true;

    auto runGpu = [&](const char* name, auto launch) {
        CUDA_CHECK(cudaMemset(d_C, 0, bytes));
        double ms = benchMs(launch, warmup, iterations);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        Check check = compare(h_got, h_ref);
        allPassed = allPassed && check.passed;
        printRow(name, ms, n, check);
    };

    dim3 naiveBlock(16, 16);
    dim3 naiveGrid((n + 15) / 16, (n + 15) / 16);
    runGpu("naive", [&]() {
        gemmNaive<<<naiveGrid, naiveBlock>>>(d_A, d_B, d_C, n);
    });

    dim3 tile16Block(16, 16);
    dim3 tile16Grid((n + 15) / 16, (n + 15) / 16);
    runGpu("tiled-16", [&]() {
        gemmTiled<16><<<tile16Grid, tile16Block>>>(d_A, d_B, d_C, n);
    });

    dim3 tile32Block(32, 32);
    dim3 tile32Grid((n + 31) / 32, (n + 31) / 32);
    runGpu("tiled-32", [&]() {
        gemmTiled<32><<<tile32Grid, tile32Block>>>(d_A, d_B, d_C, n);
    });

    runGpu("cublas", [&]() {
        gemmCublas(handle, d_A, d_B, d_C, n);
    });

    std::cout << "\nValidation: " << (allPassed ? "PASSED" : "FAILED") << "\n";

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    return allPassed ? EXIT_SUCCESS : EXIT_FAILURE;
}

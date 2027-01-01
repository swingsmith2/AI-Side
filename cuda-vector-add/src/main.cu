#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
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

// One thread computes one element. Threads past N are idle.
__global__ void vectorAdd(const float* A, const float* B, float* C, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

void vectorAddCPU(const std::vector<float>& A,
                  const std::vector<float>& B,
                  std::vector<float>& C) {
    for (size_t i = 0; i < A.size(); ++i) {
        C[i] = A[i] + B[i];
    }
}

struct Args {
    size_t n = 1ull << 22;  // 4,194,304
    int threads = 256;
    int warmup = 10;
    int iterations = 100;
};

void printUsage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [N] [--threads T] [--warmup W] [--iters I]\n"
              << "  N defaults to 4194304 (1<<22)\n";
}

Args parseArgs(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                printUsage(argv[0]);
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            printUsage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (a == "--threads") {
            args.threads = std::stoi(need("--threads"));
        } else if (a == "--warmup") {
            args.warmup = std::stoi(need("--warmup"));
        } else if (a == "--iters") {
            args.iterations = std::stoi(need("--iters"));
        } else if (!a.empty() && a[0] != '-') {
            args.n = std::stoull(a);
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            printUsage(argv[0]);
            std::exit(EXIT_FAILURE);
        }
    }
    if (args.n == 0 || args.threads <= 0 || args.threads > 1024 ||
        args.warmup < 0 || args.iterations <= 0) {
        std::cerr << "Invalid arguments. N > 0, threads in 1..1024, iters > 0.\n";
        std::exit(EXIT_FAILURE);
    }
    return args;
}

int main(int argc, char** argv) {
    const Args args = parseArgs(argc, argv);
    const size_t N = args.n;
    const int threadsPerBlock = args.threads;

    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    const size_t blocksPerGrid = (N + static_cast<size_t>(threadsPerBlock) - 1) /
                                 static_cast<size_t>(threadsPerBlock);
    if (blocksPerGrid > static_cast<size_t>(prop.maxGridSize[0])) {
        std::cerr << "Grid too large for this GPU: " << blocksPerGrid << "\n";
        return EXIT_FAILURE;
    }

    std::cout << "====================================\n";
    std::cout << " CUDA Vector Addition Benchmark\n";
    std::cout << "====================================\n";
    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << "\n";
    std::cout << "Global Memory: " << (prop.totalGlobalMem / (1024 * 1024)) << " MB\n";
    std::cout << "Vector Size: " << N << "\n";
    std::cout << "Threads per Block: " << threadsPerBlock << "\n";
    std::cout << "Blocks per Grid: " << blocksPerGrid << "\n";

    std::vector<float> h_A(N);
    std::vector<float> h_B(N);
    std::vector<float> h_CPU(N);
    std::vector<float> h_GPU(N);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < N; ++i) {
        h_A[i] = dist(rng);
        h_B[i] = dist(rng);
    }

    // CPU: average of the same iteration count used for the kernel.
    for (int i = 0; i < args.warmup; ++i) {
        vectorAddCPU(h_A, h_B, h_CPU);
    }
    auto cpuStart = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < args.iterations; ++i) {
        vectorAddCPU(h_A, h_B, h_CPU);
    }
    auto cpuEnd = std::chrono::high_resolution_clock::now();
    const double cpuMs =
        std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count() /
        args.iterations;

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;
    const size_t bytes = N * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    auto e2eStart = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));
    vectorAdd<<<static_cast<unsigned>(blocksPerGrid), threadsPerBlock>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_GPU.data(), d_C, bytes, cudaMemcpyDeviceToHost));
    auto e2eEnd = std::chrono::high_resolution_clock::now();
    const double gpuE2eMs =
        std::chrono::duration<double, std::milli>(e2eEnd - e2eStart).count();

    for (int i = 0; i < args.warmup; ++i) {
        vectorAdd<<<static_cast<unsigned>(blocksPerGrid), threadsPerBlock>>>(d_A, d_B, d_C, N);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t startEvent{};
    cudaEvent_t stopEvent{};
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));
    CUDA_CHECK(cudaEventRecord(startEvent));
    for (int i = 0; i < args.iterations; ++i) {
        vectorAdd<<<static_cast<unsigned>(blocksPerGrid), threadsPerBlock>>>(d_A, d_B, d_C, N);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stopEvent));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));

    float totalKernelMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalKernelMs, startEvent, stopEvent));
    const double avgKernelMs = static_cast<double>(totalKernelMs) / args.iterations;

    float maxError = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        maxError = std::max(maxError, std::fabs(h_CPU[i] - h_GPU[i]));
    }
    const bool passed = maxError < 1e-5f;

    // Read A, read B, write C.
    const double trafficGB = (3.0 * static_cast<double>(bytes)) / 1e9;

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n========== Results ==========\n";
    std::cout << "CPU Time (avg):          " << cpuMs << " ms\n";
    std::cout << "GPU End-to-End Time:     " << gpuE2eMs << " ms\n";
    std::cout << "GPU Kernel Average:      " << avgKernelMs << " ms\n";
    std::cout << "Max Error:               " << maxError << "\n";
    if (avgKernelMs > 0.0) {
        const double bandwidth = trafficGB / (avgKernelMs / 1000.0);
        std::cout << "Kernel Effective BW:     " << bandwidth << " GB/s\n";
    }
    if (gpuE2eMs > 0.0) {
        std::cout << "CPU / GPU End-to-End:    " << (cpuMs / gpuE2eMs) << "x\n";
    }
    std::cout << "Validation:              " << (passed ? "PASSED" : "FAILED") << "\n";

    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error: %s at %s:%d\n",                  \
                         cudaGetErrorString(err__), __FILE__, __LINE__);       \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

__global__ void scale(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        for (int k = 0; k < 256; ++k) {
            v = v * 1.00001f + 0.00001f;
        }
        x[i] = v;
    }
}

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static float checksum(const float* x, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i += 1024) {
        s += x[i];
    }
    return static_cast<float>(s);
}

int main() {
    const int n = 1 << 24;  // 16,777,216 floats, 64 MiB
    const int bytes = n * static_cast<int>(sizeof(float));
    const int chunks = 8;
    const int chunk_n = n / chunks;
    const int chunk_bytes = chunk_n * static_cast<int>(sizeof(float));
    const int threads = 256;
    const int iters = 8;

    std::vector<float> pageable(n, 1.0f);
    float* pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&pinned, bytes));
    for (int i = 0; i < n; ++i) {
        pinned[i] = 1.0f;
    }

    float* d_sync = nullptr;
    float* d_a = nullptr;
    float* d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sync, bytes));
    CUDA_CHECK(cudaMalloc(&d_a, chunk_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, chunk_bytes));

    cudaStream_t streams[2];
    CUDA_CHECK(cudaStreamCreate(&streams[0]));
    CUDA_CHECK(cudaStreamCreate(&streams[1]));

    auto run_pageable = [&]() {
        CUDA_CHECK(cudaMemcpy(d_sync, pageable.data(), bytes, cudaMemcpyHostToDevice));
        int blocks = (n + threads - 1) / threads;
        scale<<<blocks, threads>>>(d_sync, n);
        CUDA_CHECK(cudaMemcpy(pageable.data(), d_sync, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    auto run_pinned = [&]() {
        CUDA_CHECK(cudaMemcpy(d_sync, pinned, bytes, cudaMemcpyHostToDevice));
        int blocks = (n + threads - 1) / threads;
        scale<<<blocks, threads>>>(d_sync, n);
        CUDA_CHECK(cudaMemcpy(pinned, d_sync, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    auto run_overlap = [&]() {
        float* buf[2] = {d_a, d_b};
        for (int c = 0; c < chunks; ++c) {
            int s = c % 2;
            float* host = pinned + c * chunk_n;
            CUDA_CHECK(cudaMemcpyAsync(buf[s], host, chunk_bytes, cudaMemcpyHostToDevice, streams[s]));
            int blocks = (chunk_n + threads - 1) / threads;
            scale<<<blocks, threads, 0, streams[s]>>>(buf[s], chunk_n);
            CUDA_CHECK(cudaMemcpyAsync(host, buf[s], chunk_bytes, cudaMemcpyDeviceToHost, streams[s]));
        }
        CUDA_CHECK(cudaStreamSynchronize(streams[0]));
        CUDA_CHECK(cudaStreamSynchronize(streams[1]));
    };

    run_pageable();
    run_pinned();
    run_overlap();

    auto bench = [&](auto&& fn) {
        double start = now_ms();
        for (int i = 0; i < iters; ++i) {
            fn();
        }
        return (now_ms() - start) / iters;
    };

    double pageable_ms = bench(run_pageable);
    double pinned_ms = bench(run_pinned);
    double overlap_ms = bench(run_overlap);

    std::printf("CUDA Stream overlap\n");
    std::printf("elements: %d  bytes: %d  chunks: %d  iters: %d\n", n, bytes, chunks, iters);
    std::printf("pageable sync:  %.3f ms\n", pageable_ms);
    std::printf("pinned sync:    %.3f ms\n", pinned_ms);
    std::printf("pinned 2-stream: %.3f ms\n", overlap_ms);
    std::printf("pinned vs pageable: %.2fx\n", pageable_ms / pinned_ms);
    std::printf("overlap vs pinned:  %.2fx\n", pinned_ms / overlap_ms);
    std::printf("checksum pageable %.3f pinned %.3f\n", checksum(pageable.data(), n), checksum(pinned, n));

    CUDA_CHECK(cudaStreamDestroy(streams[0]));
    CUDA_CHECK(cudaStreamDestroy(streams[1]));
    CUDA_CHECK(cudaFree(d_sync));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFreeHost(pinned));
    return 0;
}

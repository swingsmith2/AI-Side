#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unordered_map>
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

static constexpr int N_LAYERS = 24;
static constexpr int N_EMBD = 896;
static constexpr int N_HEAD = 14;
static constexpr int N_HEAD_KV = 2;
static constexpr int HEAD_DIM = 64;
static constexpr int N_FF = 4864;
static constexpr int N_VOCAB = 151936;
static constexpr int QK = 32;
static constexpr float RMS_EPS = 1e-6f;
static constexpr float ROPE_THETA = 1000000.0f;

struct block_q4_0 {
    __half d;
    uint8_t qs[QK / 2];
};
struct block_q8_0 {
    __half d;
    int8_t qs[QK];
};

struct Tensor {
    std::string type;
    std::vector<int> shape;
    void* data = nullptr;
    size_t nbytes = 0;
};

__device__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__global__ void rmsnorm_kernel(const float* x, const float* w, float* y, int cols, float eps) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < cols; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    float scale = rsqrtf(sdata[0] / cols + eps);
    for (int i = tid; i < cols; i += blockDim.x) {
        y[i] = x[i] * scale * w[i];
    }
}

__global__ void rope_kernel(float* x, int heads, int pos) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int half = HEAD_DIM / 2;
    int total = heads * half;
    if (tid >= total) return;
    int head = tid / half;
    int i = tid % half;
    float freq = 1.0f / powf(ROPE_THETA, (2.0f * i) / HEAD_DIM);
    float angle = pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    float* h = x + head * HEAD_DIM;
    float x0 = h[i];
    float x1 = h[i + half];
    h[i] = x0 * c - x1 * s;
    h[i + half] = x0 * s + x1 * c;
}

__global__ void add_bias_kernel(float* y, const float* bias, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += bias[i];
}

__global__ void add_kernel(float* y, const float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

__global__ void silu_mul_kernel(float* gate, const float* up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void gemv_q4_kernel(const block_q4_0* W, const float* x, float* y, int rows, int cols) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid / 32;
    int lane = tid & 31;
    int warps = (gridDim.x * blockDim.x) / 32;
    int nblocks = cols / QK;
    for (int row = warp; row < rows; row += warps) {
        const block_q4_0* row_blocks = W + static_cast<size_t>(row) * nblocks;
        float sum = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const block_q4_0& blk = row_blocks[b];
            float d = __half2float(blk.d);
            int j = lane & 15;
            int q = blk.qs[j];
            int nibble = (lane < 16) ? (q & 0x0F) : (q >> 4);
            sum += static_cast<float>(nibble - 8) * d * x[b * QK + lane];
        }
        sum = warp_sum(sum);
        if (lane == 0) y[row] = sum;
    }
}

__global__ void gemv_q8_kernel(const block_q8_0* W, const float* x, float* y, int rows, int cols) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid / 32;
    int lane = tid & 31;
    int warps = (gridDim.x * blockDim.x) / 32;
    int nblocks = cols / QK;
    for (int row = warp; row < rows; row += warps) {
        const block_q8_0* row_blocks = W + static_cast<size_t>(row) * nblocks;
        float sum = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const block_q8_0& blk = row_blocks[b];
            float d = __half2float(blk.d);
            sum += static_cast<float>(blk.qs[lane]) * d * x[b * QK + lane];
        }
        sum = warp_sum(sum);
        if (lane == 0) y[row] = sum;
    }
}

__global__ void embed_q8_kernel(const block_q8_0* table, int token, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_EMBD) return;
    int nblocks = N_EMBD / QK;
    const block_q8_0* row = table + static_cast<size_t>(token) * nblocks;
    const block_q8_0& blk = row[i / QK];
    out[i] = static_cast<float>(blk.qs[i % QK]) * __half2float(blk.d);
}

__global__ void attn_kernel(const float* q, const float* kcache, const float* vcache,
                            float* out, int pos) {
    int head = blockIdx.x;
    int kv_head = head / (N_HEAD / N_HEAD_KV);
    int tid = threadIdx.x;
    extern __shared__ float smem[];
    float* scores = smem;

    const float* qh = q + head * HEAD_DIM;
    float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    for (int t = tid; t <= pos; t += blockDim.x) {
        const float* kh = kcache + (static_cast<size_t>(t) * N_HEAD_KV + kv_head) * HEAD_DIM;
        float dot = 0.0f;
        for (int i = 0; i < HEAD_DIM; ++i) dot += qh[i] * kh[i];
        scores[t] = dot * scale;
    }
    __syncthreads();

    if (tid == 0) {
        float maxv = scores[0];
        for (int t = 1; t <= pos; ++t) maxv = fmaxf(maxv, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            scores[t] = expf(scores[t] - maxv);
            sum += scores[t];
        }
        for (int t = 0; t <= pos; ++t) scores[t] /= sum;
    }
    __syncthreads();

    if (tid < HEAD_DIM) {
        float acc = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            const float* vh = vcache + (static_cast<size_t>(t) * N_HEAD_KV + kv_head) * HEAD_DIM;
            acc += scores[t] * vh[tid];
        }
        out[head * HEAD_DIM + tid] = acc;
    }
}

__global__ void store_kv_kernel(float* cache, const float* src, int pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = N_HEAD_KV * HEAD_DIM;
    if (i < n) cache[static_cast<size_t>(pos) * n + i] = src[i];
}

static std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "missing %s\n", path.c_str());
        std::exit(1);
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static Tensor load_tensor(const std::string& dir, const std::string& name, const std::string& type,
                          std::vector<int> shape) {
    auto bytes = read_file(dir + "/" + name + ".bin");
    Tensor t;
    t.type = type;
    t.shape = std::move(shape);
    t.nbytes = bytes.size();
    CUDA_CHECK(cudaMalloc(&t.data, t.nbytes));
    CUDA_CHECK(cudaMemcpy(t.data, bytes.data(), t.nbytes, cudaMemcpyHostToDevice));
    return t;
}

static void gemv_q4(const Tensor& W, const float* x, float* y) {
    int cols = W.shape[0];
    int rows = W.shape[1];
    int threads = 256;
    int blocks = (rows * 32 + threads - 1) / threads;
    gemv_q4_kernel<<<blocks, threads>>>(static_cast<const block_q4_0*>(W.data), x, y, rows, cols);
}

static void gemv_q8(const Tensor& W, const float* x, float* y) {
    int cols = W.shape[0];
    int rows = W.shape[1];
    int threads = 256;
    int blocks = (rows * 32 + threads - 1) / threads;
    gemv_q8_kernel<<<blocks, threads>>>(static_cast<const block_q8_0*>(W.data), x, y, rows, cols);
}

int main(int argc, char** argv) {
    const char* weight_dir = argc > 1 ? argv[1] : "/home/ubuntu/WorkSpace/X/AI-Side/cuda-infer/weights";
    const char* token_path = argc > 2 ? argv[2] : "/tmp/cuda-infer-tokens.txt";
    const int n_predict = argc > 3 ? std::atoi(argv[3]) : 8;
    const char* logit_path = argc > 4 ? argv[4] : "/tmp/cuda-infer-ours-logits.bin";
    const char* ref_logit_path = argc > 5 ? argv[5] : "/tmp/cuda-infer-llama-logits.bin";

    std::vector<int> tokens;
    {
        std::ifstream in(token_path);
        int id;
        while (in >> id) tokens.push_back(id);
    }
    if (tokens.empty()) {
        std::fprintf(stderr, "no tokens in %s\n", token_path);
        return 1;
    }

    std::unordered_map<std::string, Tensor> W;
    auto load = [&](const std::string& name, const std::string& type, std::vector<int> shape) {
        W[name] = load_tensor(weight_dir, name, type, std::move(shape));
    };
    load("token_embd.weight", "Q8_0", {N_EMBD, N_VOCAB});
    load("output_norm.weight", "F32", {N_EMBD});
    for (int i = 0; i < N_LAYERS; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        load(p + "attn_norm.weight", "F32", {N_EMBD});
        load(p + "attn_q.weight", "Q4_0", {N_EMBD, N_EMBD});
        load(p + "attn_k.weight", "Q4_0", {N_EMBD, N_HEAD_KV * HEAD_DIM});
        load(p + "attn_v.weight", "Q4_0", {N_EMBD, N_HEAD_KV * HEAD_DIM});
        load(p + "attn_q.bias", "F32", {N_EMBD});
        load(p + "attn_k.bias", "F32", {N_HEAD_KV * HEAD_DIM});
        load(p + "attn_v.bias", "F32", {N_HEAD_KV * HEAD_DIM});
        load(p + "attn_output.weight", "Q4_0", {N_EMBD, N_EMBD});
        load(p + "ffn_norm.weight", "F32", {N_EMBD});
        load(p + "ffn_gate.weight", "Q4_0", {N_EMBD, N_FF});
        load(p + "ffn_up.weight", "Q4_0", {N_EMBD, N_FF});
        load(p + "ffn_down.weight", "Q4_0", {N_FF, N_EMBD});
    }

    const int max_seq = 256;
    float *x, *xb, *q, *k, *v, *att, *hb, *hb2, *logits;
    CUDA_CHECK(cudaMalloc(&x, N_EMBD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&xb, N_EMBD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&q, N_EMBD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&k, N_HEAD_KV * HEAD_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&v, N_HEAD_KV * HEAD_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&att, N_EMBD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&hb, N_FF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&hb2, N_FF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&logits, N_VOCAB * sizeof(float)));

    std::vector<float*> kcache(N_LAYERS), vcache(N_LAYERS);
    size_t kv_bytes = static_cast<size_t>(max_seq) * N_HEAD_KV * HEAD_DIM * sizeof(float);
    for (int i = 0; i < N_LAYERS; ++i) {
        CUDA_CHECK(cudaMalloc(&kcache[i], kv_bytes));
        CUDA_CHECK(cudaMalloc(&vcache[i], kv_bytes));
    }

    auto forward = [&](int token, int pos) {
        embed_q8_kernel<<<(N_EMBD + 255) / 256, 256>>>(
            static_cast<const block_q8_0*>(W["token_embd.weight"].data), token, x);

        for (int layer = 0; layer < N_LAYERS; ++layer) {
            std::string p = "blk." + std::to_string(layer) + ".";
            rmsnorm_kernel<<<1, 256, 256 * sizeof(float)>>>(
                x, static_cast<const float*>(W[p + "attn_norm.weight"].data), xb, N_EMBD, RMS_EPS);

            gemv_q4(W[p + "attn_q.weight"], xb, q);
            gemv_q4(W[p + "attn_k.weight"], xb, k);
            gemv_q4(W[p + "attn_v.weight"], xb, v);
            add_bias_kernel<<<(N_EMBD + 255) / 256, 256>>>(q, static_cast<const float*>(W[p + "attn_q.bias"].data), N_EMBD);
            add_bias_kernel<<<(N_HEAD_KV * HEAD_DIM + 255) / 256, 256>>>(
                k, static_cast<const float*>(W[p + "attn_k.bias"].data), N_HEAD_KV * HEAD_DIM);
            add_bias_kernel<<<(N_HEAD_KV * HEAD_DIM + 255) / 256, 256>>>(
                v, static_cast<const float*>(W[p + "attn_v.bias"].data), N_HEAD_KV * HEAD_DIM);

            rope_kernel<<<(N_HEAD * HEAD_DIM / 2 + 255) / 256, 256>>>(q, N_HEAD, pos);
            rope_kernel<<<(N_HEAD_KV * HEAD_DIM / 2 + 255) / 256, 256>>>(k, N_HEAD_KV, pos);
            store_kv_kernel<<<1, 256>>>(kcache[layer], k, pos);
            store_kv_kernel<<<1, 256>>>(vcache[layer], v, pos);
            attn_kernel<<<N_HEAD, 64, max_seq * sizeof(float)>>>(q, kcache[layer], vcache[layer], att, pos);
            gemv_q4(W[p + "attn_output.weight"], att, xb);
            add_kernel<<<(N_EMBD + 255) / 256, 256>>>(x, xb, N_EMBD);

            rmsnorm_kernel<<<1, 256, 256 * sizeof(float)>>>(
                x, static_cast<const float*>(W[p + "ffn_norm.weight"].data), xb, N_EMBD, RMS_EPS);
            gemv_q4(W[p + "ffn_gate.weight"], xb, hb);
            gemv_q4(W[p + "ffn_up.weight"], xb, hb2);
            silu_mul_kernel<<<(N_FF + 255) / 256, 256>>>(hb, hb2, N_FF);
            gemv_q4(W[p + "ffn_down.weight"], hb, xb);
            add_kernel<<<(N_EMBD + 255) / 256, 256>>>(x, xb, N_EMBD);
        }

        rmsnorm_kernel<<<1, 256, 256 * sizeof(float)>>>(
            x, static_cast<const float*>(W["output_norm.weight"].data), xb, N_EMBD, RMS_EPS);
        gemv_q8(W["token_embd.weight"], xb, logits);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    for (int i = 0; i < static_cast<int>(tokens.size()); ++i) {
        forward(tokens[i], i);
    }

    std::vector<float> h_logits(N_VOCAB);
    CUDA_CHECK(cudaMemcpy(h_logits.data(), logits, N_VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
    {
        std::ofstream out(logit_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(h_logits.data()), sizeof(float) * N_VOCAB);
    }

    auto host_argmax = [&](const std::vector<float>& v) {
        return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
    };
    int next = host_argmax(h_logits);

    std::vector<float> ref(N_VOCAB);
    {
        std::ifstream in(ref_logit_path, std::ios::binary);
        in.read(reinterpret_cast<char*>(ref.data()), sizeof(float) * N_VOCAB);
    }
    float max_diff = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < N_VOCAB; ++i) {
        max_diff = std::max(max_diff, std::fabs(h_logits[i] - ref[i]));
        dot += static_cast<double>(h_logits[i]) * ref[i];
        na += static_cast<double>(h_logits[i]) * h_logits[i];
        nb += static_cast<double>(ref[i]) * ref[i];
    }
    double cosine = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    int ref_next = host_argmax(ref);

    std::printf("cuda-infer prompt tokens: %zu\n", tokens.size());
    std::printf("cuda-infer first_token %d\n", next);
    std::printf("llama.cpp first_token %d\n", ref_next);
    std::printf("logit max abs diff %.6f\n", max_diff);
    std::printf("logit cosine %.6f\n", cosine);

    std::printf("cuda-infer gen:");
    int pos = static_cast<int>(tokens.size());
    for (int i = 0; i < n_predict; ++i) {
        std::printf(" %d", next);
        forward(next, pos++);
        CUDA_CHECK(cudaMemcpy(h_logits.data(), logits, N_VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        next = host_argmax(h_logits);
    }
    std::printf("\n");
    return 0;
}

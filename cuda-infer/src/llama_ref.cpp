#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static void silent_log(enum ggml_log_level, const char*, void*) {}

static int argmax(const float* x, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (x[i] > x[best]) best = i;
    }
    return best;
}

int main(int argc, char** argv) {
    const char* model_path = argc > 1 ? argv[1]
        : "/home/ubuntu/WorkSpace/X/AI-Side/models/qwen2.5-0.5b-instruct-q4_0-local.gguf";
    const char* prompt = argc > 2 ? argv[2] : "KV cache stores keys and values.";
    const int n_predict = argc > 3 ? std::atoi(argv[3]) : 8;
    const char* token_path = argc > 4 ? argv[4] : "/tmp/cuda-infer-tokens.txt";
    const char* logit_path = argc > 5 ? argv[5] : "/tmp/cuda-infer-llama-logits.bin";

    llama_log_set(silent_log, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    llama_model* model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load model\n");
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = 256;
    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "failed to create context\n");
        return 1;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tokens(256);
    int n_tokens = llama_tokenize(vocab, prompt, static_cast<int32_t>(std::string(prompt).size()),
                                  tokens.data(), static_cast<int32_t>(tokens.size()), false, true);
    if (n_tokens < 0) {
        std::fprintf(stderr, "tokenize failed\n");
        return 1;
    }
    tokens.resize(n_tokens);

    {
        std::ofstream out(token_path);
        for (int i = 0; i < n_tokens; ++i) {
            out << tokens[i] << (i + 1 == n_tokens ? '\n' : ' ');
        }
    }

    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    for (int i = 0; i < n_tokens; ++i) {
        int idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, i + 1 == n_tokens);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        std::fprintf(stderr, "prefill failed\n");
        return 1;
    }

    float* logits = llama_get_logits_ith(ctx, -1);
    {
        std::ofstream out(logit_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(logits), sizeof(float) * n_vocab);
    }

    std::printf("llama.cpp tokens:");
    for (int id : tokens) std::printf(" %d", id);
    std::printf("\n");

    std::vector<llama_token> gen;
    llama_token next = argmax(logits, n_vocab);
    int n_past = n_tokens;
    for (int i = 0; i < n_predict; ++i) {
        gen.push_back(next);
        llama_batch_ext_clear(batch);
        int idx = llama_batch_ext_add_token(batch, 0, next);
        llama_pos pos = n_past++;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "decode failed\n");
            return 1;
        }
        logits = llama_get_logits_ith(ctx, -1);
        next = argmax(logits, n_vocab);
    }

    std::printf("llama.cpp gen:");
    for (llama_token id : gen) {
        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        std::printf(" %d", id);
        if (n > 0) std::fwrite(buf, 1, n, stdout);
    }
    std::printf("\n");
    std::printf("llama.cpp first_token %d\n", gen.front());

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

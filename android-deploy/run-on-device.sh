#!/system/bin/sh
cd /data/local/tmp/llama.cpp
export LD_LIBRARY_PATH=/data/local/tmp/llama.cpp/lib
./bin/llama-cli -m ./qwen2.5-0.5b-instruct-q4_0-local.gguf -c 2048 -n 64 -p "KV cache stores keys and values."

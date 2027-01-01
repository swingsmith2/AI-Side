"""Offline vLLM benchmark for Qwen2.5-0.5B-Instruct on a 6GB GPU."""

import os
import time
from pathlib import Path

# The weights are already cached. Do not contact Hugging Face on startup.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = str(
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"
    / "snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
)
PROMPT_TOKENS = 512
GEN_TOKENS = 128


def build_prompt(tokenizer, n_tokens: int) -> str:
    # A single token repeated survives decode/encode, so the prompt length stays exact.
    token_id = tokenizer.encode(" cache", add_special_tokens=False)[0]
    return tokenizer.decode([token_id] * n_tokens)


def timed_generate(llm, prompt: str, max_tokens: int) -> float:
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    start = time.perf_counter()
    llm.generate([prompt], params, use_tqdm=False)
    return time.perf_counter() - start


def main() -> None:
    if not Path(MODEL).is_dir():
        raise SystemExit(f"local model directory missing: {MODEL}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prompt = build_prompt(tokenizer, PROMPT_TOKENS)
    actual = len(tokenizer.encode(prompt, add_special_tokens=False))

    llm = LLM(
        model=MODEL,
        dtype="half",
        max_model_len=2048,
        gpu_memory_utilization=0.70,
        enforce_eager=False,
    )

    # Warmup so the first timed run is not compile or graph capture.
    timed_generate(llm, prompt, 8)

    prefill_s = timed_generate(llm, prompt, 1)
    full_s = timed_generate(llm, prompt, GEN_TOKENS)
    decode_s = max(full_s - prefill_s, 1e-9)
    decode_tokens = GEN_TOKENS - 1

    print("====================================")
    print(" vLLM Benchmark")
    print("====================================")
    print("model: Qwen/Qwen2.5-0.5B-Instruct")
    print("dtype: half")
    print(f"prompt tokens: {actual}")
    print(f"generated tokens: {GEN_TOKENS}")
    print(f"prefill+1 token: {prefill_s * 1000:.1f} ms")
    print(f"prefill throughput: {actual / prefill_s:.1f} token/s")
    print(f"decode throughput: {decode_tokens / decode_s:.1f} token/s")
    print(f"end-to-end {GEN_TOKENS} tokens: {full_s * 1000:.1f} ms")


if __name__ == "__main__":
    main()

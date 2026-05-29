"""Benchmark LLM inference on AMD Instinct MI300X using vLLM."""
import time
from vllm import LLM, SamplingParams

MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
PROMPTS = [
    "Explain quantum computing in simple terms.",
    "Write a Python function to sort a list.",
    "What are the benefits of open-source AI?",
]
NUM_TOKENS = 256

def benchmark():
    print(f"Loading model: {MODEL}")
    llm = LLM(model=MODEL, gpu_memory_utilization=0.9)
    params = SamplingParams(temperature=0.7, max_tokens=NUM_TOKENS)

    print(f"Warmup run...")
    llm.generate(["Hello"], params)

    print(f"Benchmarking {len(PROMPTS)} prompts x {NUM_TOKENS} tokens...")
    start = time.time()
    outputs = llm.generate(PROMPTS, params)
    elapsed = time.time() - start

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    throughput = total_tokens / elapsed

    print(f"\n{'='*50}")
    print(f"Model:        {MODEL}")
    print(f"GPU:          AMD Instinct MI300X")
    print(f"Prompts:      {len(PROMPTS)}")
    print(f"Total tokens: {total_tokens}")
    print(f"Time:         {elapsed:.2f}s")
    print(f"Throughput:   {throughput:.1f} tokens/sec")
    print(f"{'='*50}")

if __name__ == "__main__":
    benchmark()

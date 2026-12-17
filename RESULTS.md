# Results

## 2026-12-17 · Forge vs vLLM (days 53–54)

**Setup**
- GPU: NVIDIA GeForce RTX 4060 (8 GB)
- Model: Llama 3.2 1B Instruct, bfloat16 on both servers
- Forge: one request at a time (a lock around generation), no batching
- vLLM 0.35.0: FlashAttention 2 for attention, FlashInfer for sampling, prefix caching off, `--max-model-len 500 --gpu-memory-utilization 0.8`
- Benchmark (`bench.py`): 32 different prompts ("Write a 200-word story about …"), 128 output tokens each, temperature 0, streaming, K requests in flight

**Results** (medians; p90/p99 in brackets)

| K  | Server | TTFT                   | TPOT                  | E2E                  | Throughput  |
|----|--------|------------------------|-----------------------|----------------------|-------------|
| 1  | Forge  | 23 ms (28 / 37)        | 16.0 ms (16.3 / 16.6) | 2.06 s (2.09 / 2.14) | 62 tok/s    |
| 1  | vLLM   | 16 ms (18 / 19)        | 10.4 ms (10.4 / 10.4) | 1.34 s (1.34 / 1.34) | 96 tok/s    |
| 4  | Forge  | 6.2 s (6.24 / 6.25)    | 16.0 ms (16.2 / 16.5) | 8.24 s (8.28 / 8.30) | 62 tok/s    |
| 4  | vLLM   | 35 ms (37 / 37)        | 10.6 ms (10.6 / 10.6) | 1.38 s (1.38 / 1.38) | 372 tok/s   |
| 16 | Forge  | 30.9 s (31.05 / 31.07) | 16.0 ms (16.1 / 17.1) | 32.9 s (33.10 / 33.11) | 62 tok/s  |
| 16 | vLLM   | 83 ms (88 / 88)        | 11.0 ms (11.2 / 11.3) | 1.48 s (1.48 / 1.49) | 1,382 tok/s |

**Gaps and best guesses at causes**
- **Throughput**: Forge stays at 62 tok/s at every K, because the lock runs requests one after another. vLLM batches all in-flight requests into each step and reads the weights once for all of them, so its throughput grows almost linearly with K (about 22× ahead of Forge at K=16).
- **TTFT under load**: Forge's grows with K because requests queue behind the lock (about 31 s at K=16). vLLM's stays under 100 ms.
- **TPOT at K=1**: Forge is about 1.5× slower (16.0 vs 10.4 ms). Guess: per-step overhead. Forge launches many small GPU operations from Python, rebuilds the RoPE tables on the CPU every step, and runs `repeat_interleave` and `torch.cat`. vLLM replays each step as one CUDA graph. The 4060's memory bandwidth (about 272 GB/s for about 2.5 GB of weights) puts the floor at about 9 ms per token, so vLLM is near that limit.

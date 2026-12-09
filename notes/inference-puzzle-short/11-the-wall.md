# Piece 11 — The Wall

> *Every engine piece from here on is a way around one wall: generating a token
> means reading the whole model from memory, and memory is slow.*

## The piece

This piece is the **problem** the rest of the puzzle solves. It's two facts already on the table:

1. **The loop is sequential** (Piece 1): one token at a time.
2. **A GPU computes far faster than it reads memory** (Piece 4).

Together: generating one token runs a single vector through the model, reading every weight to use it
once. The arithmetic units idle while memory streams in. And there's a second, growing pile to read: the
**KV cache**.

## Compute-bound versus memory-bound

On an H100, the math rate divided by memory bandwidth is about **300 operations per byte**. Work with more
operations per byte is **compute-bound**; work with fewer is **memory-bound**.

**Training and prefill are compute-bound.** Each weight is loaded once and used for thousands of tokens.

**Decode is memory-bound.** Each weight is loaded and multiplied by **one** vector: 2 operations per 2-byte
weight, about **1 operation per byte**, hundreds of times below the threshold. So decode speed is set by how fast
you can read the weights:

```
time per token ≈ model bytes / memory bandwidth
7B FP16 on A100:  14 GB / 2.0 TB/s ≈ 7 ms  →  ≤ ~140 tokens/s at batch size 1
```

No kernel can beat that at batch size 1. The ways forward: **read fewer bytes** (Pieces 12, 16), **use each read
for more work** (Pieces 13, 14), or **get more tokens per read** (Piece 15).

**Batching** is the big lever. Serve 32 users per step and each weight read does 32 times the work at almost the
same cost. The whole game of serving is: batch as much as possible. And what limits the batch is memory again: the
KV cache.

## The KV cache

Attention needs every past token's keys and values (Piece 7), so engines **cache** them instead of recomputing.

```
KV bytes/token = 2 × layers × kv_heads × head_dim × bytes
Llama-2-7B:      2 × 32 × 32 × 128 × 2 ≈ 0.5 MB
```

A 4,096-token conversation needs about **2 GB**. On an 80 GB GPU with a 14 GB model, that's only about 30
conversations. **The KV cache, not the weights, limits batch size.** And decode reads each sequence's cache every
step; for long contexts, that rivals reading the weights.

So Shazeer's 2019 **multi-query attention** suddenly mattered. In May 2023 **Joshua Ainslie** and colleagues at
Google proposed **grouped-query attention (GQA)**: a few KV heads shared by groups of query heads, keeping most of
MQA's savings with little quality loss. **Llama-2-70B** used 8 KV heads instead of 64; **Llama-3-8B** uses 8 instead
of 32, so four times as many users fit. It's an architecture change made almost entirely for inference.

And early servers **wasted** the cache, reserving each request a contiguous chunk for its **maximum** length. The vLLM
team later measured that only **20–40%** of reserved KV memory held real data. That's Piece 14.

## The first servers

Before ChatGPT there were NVIDIA's **FasterTransformer** (fast CUDA kernels, hard to extend), NVIDIA's **Triton
Inference Server**, Microsoft's **DeepSpeed-Inference**, and Hugging Face's simple `generate()`. Most used **static
batching**: run a group until **all** finish. If one request wants 500 tokens and fifteen want 20, fifteen slots sit
empty for 480 steps while newcomers wait. That's Piece 13.

## Smaller weights

Halve the bytes per weight and decode nearly doubles in speed, with room left for more cache. LLMs resisted naive
quantization: in August 2022 **Tim Dettmers**'s ***LLM.int8()*** showed that beyond about 6.7B parameters a few
**outlier** dimensions break 8-bit rounding, and kept those in 16-bit (in the **bitsandbytes** library). Then came
**GPTQ** (Frantar, Alistarh, and colleagues, October 2022; 3–4-bit, one layer at a time), **SmoothQuant** (November
2022; shift activation outliers into weights), **AWQ** (Lin, Han, and colleagues, June 2023; protect the most important
weights), and **QLoRA** (May 2023; fine-tune a 65B model on one GPU). At 4 bits a 7B model is about 4 GB: laptop-sized.

## The leak and the laptop

On **February 24, 2023**, Meta announced **LLaMA** (7B–65B), trained on up to **1.4T** tokens following the inference
logic of Piece 9. **LLaMA-13B beat GPT-3** on most benchmarks. Its architecture was pre-norm RMSNorm, SwiGLU, and RoPE,
almost exactly the model in your engine. Weights went to approved researchers; around **March 3** someone posted a torrent
link on 4chan, and the model was everywhere.

**Alpaca** (Stanford, March 13) fine-tuned LLaMA-7B on 52,000 generated instructions for a few hundred dollars. **Vicuna**
(late March) fine-tuned LLaMA-13B on shared ChatGPT conversations, from students and faculty at Berkeley, CMU, Stanford, and
UCSD who became **LMSYS** and launched the **Chatbot Arena**. Serving that demo on a university budget is where Piece 14
begins. A leaked Google memo, *"We Have No Moat,"* captured the mood. **Llama 2** (July 2023) came with a commercial license
and GQA. Thousands of companies now needed to **serve** open models.

On **March 10, 2023**, Bulgarian engineer **Georgi Gerganov**, who had written **whisper.cpp** on his tiny **ggml** library,
released **llama.cpp**: a few hundred lines of C++ that quantized LLaMA to 4 bits and ran it on a **MacBook CPU**, "hacked
together in an evening." Hundreds of contributors added GPU backends and the **GGUF** format; **Ollama** and **LM Studio**
made local models nearly one-click. Same model, different engine, hardware an order of magnitude cheaper. Its secret was
respecting the wall: on a laptop, bandwidth is everything, so shrink the weights. It also proved one person can build a real
engine from scratch.

**GPT-4** arrived on March 14, 2023, with almost no disclosed details. By that spring the shape of the problem was clear, and
GPUs were so scarce that startups bragged about how many they had.

## Where this piece fits

```
                  THE WALL: decode reads everything, computes little
                                     │
   ┌─────────────┬──────────────┬────┴─────────┬──────────────┬─────────────┐
   ▼             ▼              ▼              ▼              ▼
 fewer bytes   reuse reads    stop wasting   more tokens    read only part
 in attention  across users   the cache      per read       of the model
 (Piece 12)    (Piece 13)     (Piece 14)     (Piece 15)     (Piece 16)
```

---

## Forge Connection

```python
min_ms_per_tok = n_params * bytes_per_param / bandwidth * 1000   # 8B BF16 on H100 ≈ 4.8 ms
max_tokens     = (gpu_mem - weight_bytes - headroom) // kv_per_token
```

Far slower than the bound at batch 1 means overhead, not the GPU. Time prefill and decode separately. Your **KV cache
reset** is the first rung of the ladder: contiguous cache with reset → per-slot caches with continuous batching (Piece 13)
→ paged blocks (Piece 14) → prefix caching (Piece 14). Quantize last, after BF16 is correct.

## Worked Example: how many users fit, and how fast

Let's serve Llama-3-8B (BF16) on one 80 GB H100 and work out the real limits.

**Memory budget.**
- Weights: 16 GB.
- Activations and workspace: say 4 GB of headroom.
- Left for the KV cache: about **60 GB**.
- KV per token: 128 KB (8 KV heads thanks to GQA).
- Total cache capacity: 60 GB ÷ 128 KB ≈ **470,000 tokens**.

If the average conversation holds 2,000 tokens (prompt plus answer so far), about **235 conversations** fit at once. Without GQA (32 KV
heads, 512 KB per token), only about 58 would fit. With naive max-length allocation at 8,192 tokens per request, only about 57 would fit
even with GQA, whatever their real length. That's the waste Piece 14 eliminates.

**Speed at batch size 1.** Each step reads 16 GB of weights plus one conversation's cache (2,000 × 128 KB ≈ 0.26 GB). At 3.35 TB/s
that's about **4.9 ms**, so roughly 200 tokens per second for one user, with the GPU's arithmetic over 99% idle.

**Speed at batch size 200.** Each step still reads the 16 GB of weights once, but now also 200 caches: 200 × 0.26 GB ≈ 52 GB. Total
reads ≈ 68 GB, about **20 ms** per step. Each user sees a token every 20 ms (50 tokens per second, still faster than anyone reads),
and the GPU produces 200 tokens per step: about **10,000 tokens per second** in total, 50 times the batch-1 throughput.

**What this shows.**
- Batching multiplies throughput enormously while each user stays comfortably fast.
- At large batches, the **KV cache reads** (52 GB) outweigh the **weight reads** (16 GB). Long conversations make every step slower for
  everyone in the batch. That's why cache size per token (GQA, MLA, FP8 KV) became such a priority.
- The binding limit on batch size is cache **capacity**: run out of the 60 GB and you can't admit more users, however idle the arithmetic
  is.

**With 4-bit weights.** Weights shrink to about 4–5 GB, freeing roughly 11 GB more for cache (about 90,000 more tokens) and cutting the
weight-read part of each step by three quarters. At batch 1 that makes decode roughly 3× faster. At batch 200, where cache reads dominate,
the gain is smaller, unless the cache is quantized too.

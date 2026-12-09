# Piece 12 — Moving Fewer Bytes

> *On a modern GPU, arithmetic is cheap and moving data is expensive. The piece
> that taught the field to count bytes instead of operations started with attention.*

## The piece

The attention **kernel**, the GPU program that computes `softmax(QKᵀ/√d)V`. In an engine it's a
family: prefill kernels (many queries, many keys), decode kernels (one query, a long cache), and variants
for paged caches, shared prefixes, and FP8. As contexts grow, it's where more and more time goes.

## The quadratic problem

Attention compares every query with every key: an N×N matrix per head, per layer. From 2019 to 2021,
dozens of **approximate** attention schemes (sparse patterns, low-rank tricks, hashing) promised linear
cost. Few were adopted. They often hurt quality and often weren't faster on real GPUs. They optimized the
wrong thing.

## A student counts bytes

In May 2022 Stanford PhD student **Tri Dao**, with Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré,
posted ***FlashAttention***. His insight: the cost of attention wasn't arithmetic. It was **memory traffic**.

A GPU has large, slower **HBM** (tens of GB at 2–3 TB/s) and tiny, much faster on-chip **SRAM** (about 192 KB
per compute unit on an A100, ~20 MB total). Standard attention wrote the whole N×N score matrix to HBM, read it
back for the softmax, wrote it again, and read it again to multiply by V. The shuffling dominated.

FlashAttention **never writes the matrix**. It splits Q, K, and V into **tiles** that fit in SRAM, computes
scores, softmax, and the weighted sum on-chip, and writes only the output. The hard part is the softmax, which
needs a whole row's max and sum. The answer is the **online softmax** (Milakov and Gimelshein, NVIDIA, 2018):

```
m = -inf; l = 0; acc = 0
for each tile (K_j, V_j):
    s = q @ K_j.T
    m_new = max(m, max(s)); scale = exp(m - m_new)
    p = exp(s - m_new)
    l = l * scale + sum(p);  acc = acc * scale + p @ V_j;  m = m_new
out = acc / l
```

It's **exact**, not an approximation, with memory linear in sequence length, and several times faster. It went into
PyTorch and nearly every framework, and made long contexts practical.

Its deeper legacy is **IO-awareness**: count the bytes, not just the FLOPs. It's the wall (Piece 11) discovered from
the other side.

## Fusion, graphs, and Triton

The same idea applies everywhere as **kernel fusion**. Each kernel writes its output to HBM for the next to read back,
so chains of small operations (residual add, RMSNorm, RoPE, cache write) waste round trips. Engines fuse them: RMSNorm
with residual, SiLU-and-multiply for SwiGLU, RoPE with the cache write.

There's a CPU-side version too. Launching a kernel costs microseconds of CPU time, and a small-batch decode step may
launch hundreds, leaving the GPU idle between them. **CUDA graphs** record a whole decode step once and replay it with one
launch.

In 2021 OpenAI released **Triton** (by **Philippe Tillet**, from his Harvard PhD work), a Python-like language for writing
GPU kernels at the level of tiles. Many engine kernels are written in it, and `torch.compile` generates Triton kernels
automatically.

## Kernels for decode

Decode is a different shape: **one** query per sequence against a **long** cache, too little parallel work to fill the GPU.
**FlashDecoding** (October 2023) also split the work along the **cache length**, then merged partial results with the same
online-softmax rescaling. **FlashInfer** (2024, University of Washington and collaborators including Zihao Ye) became a kernel
library built for serving (paged caches, variable-length batches, shared prefixes) that vLLM and SGLang plug into.
**FlashAttention-2** (July 2023) reorganized the work for about another 2×.

## Meeting Hopper

The H100 added **WGMMA** (bigger asynchronous tensor-core instructions), **TMA** (a hardware unit for asynchronous tile
copies), and **FP8**. FlashAttention-2 reached only about 35% of its peak. **FlashAttention-3** (July 2024; Jay Shah, Ganesh
Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao) used **warp specialization** (producer warps load, consumer
warps compute), **ping-pong scheduling** (hide the softmax behind matmuls), and FP8, reaching about 75% of peak in FP16 and
nearly 1.2 PFLOP/s in FP8. Every GPU generation needs new kernels; kernel writing became one of computing's most valuable
skills.

## Where this piece fits

```
   Piece 7 (math) ──► [ attention kernel ] ◄── Piece 14 (paged KV layout)
   Piece 4 (memory) ─┘        ▲
                       Piece 8 (positions)
```

When vLLM paged its cache, it had to write a new kernel to gather scattered blocks; libraries like FlashInfer exist so engines
can change layouts without rewriting attention. And the IO-aware mindset runs through every engine piece: batching reuses bytes
(13), paging stops wasting them (14), speculation gets more tokens per byte (15), compressed caches store fewer (16).

---

## Forge Connection

Start with `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)`; for prefill on top of a cache you'll
need an explicit, offset mask. Implement the online softmax once in plain PyTorch over cache chunks and check it matches
one-shot attention. If decode slows as conversations grow, attention over the cache is the culprit and split-KV kernels are the
fix. If a profile of a batch-1 decode step shows gaps between tiny kernels, you're launch-bound: fuse, `torch.compile`, or use
CUDA graphs.

## Worked Example: counting attention's bytes

Take one attention head during **prefill** of a 8,192-token prompt, head dimension 128, BF16.

**Naive attention.**
- Read Q, K, V: 3 × 8,192 × 128 × 2 bytes ≈ 6.3 MB.
- Write the score matrix S: 8,192 × 8,192 × 2 bytes ≈ **134 MB**.
- Read S, write the softmax P: another **268 MB**.
- Read P to compute P·V: another **134 MB**.
- Write the output: about 2 MB.

Total traffic ≈ **545 MB** per head per layer. With 32 heads and 32 layers, that's about 560 GB of memory traffic just for attention,
about 0.17 seconds at 3.35 TB/s.

**FlashAttention.**
- Read Q, K, V: about 6.3 MB, plus re-reading K and V tiles once per query tile. With query tiles of 128 rows, there are 64 tiles, each
  re-reading K and V (about 4.2 MB): roughly **270 MB**.
- Write the output: about 2 MB.
- The N×N matrix never leaves the chip.

Total ≈ **280 MB**, about half the naive version here, and the difference grows with sequence length: naive traffic grows with N², while
FlashAttention's re-reads can be cut further with larger tiles. In practice, FlashAttention is several times faster, partly from the
bytes saved and partly because fusing the steps avoids launching separate kernels and keeps tensor cores busy.

**Decode is different.** One new token per sequence, attending to a cache of 8,192 tokens:
- Read the query: 256 bytes.
- Read K and V for this head: 2 × 8,192 × 128 × 2 ≈ **4.2 MB**.
- Operations: about 2 × 2 × 8,192 × 128 ≈ 4.2 million.

That's about **1 operation per byte**, deeply memory-bound, just like the weight matmuls of Piece 11. No kernel trick removes the need to
read the cache once per step. What kernels can do is read it **in parallel across the GPU** (FlashDecoding splits the 8,192 tokens into
chunks handled by different compute units), and models can make the cache **smaller** (GQA, MLA, FP8 KV).

**Fusion, counted.** RMSNorm on a [200, 4096] decode batch: read 1.6 MB, write 1.6 MB. Then the residual add: read 3.2 MB, write 1.6 MB.
Fused, it's one read of the input and residual and one write, about 4.9 MB instead of 8 MB. Tiny per operation, but there are dozens per
layer and 32 layers per step.

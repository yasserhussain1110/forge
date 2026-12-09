# Piece 12 — Moving Fewer Bytes

> *On a modern GPU, doing arithmetic is cheap and moving data is expensive. The
> piece that taught the field to count bytes instead of operations started with
> attention, and then spread to everything.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [■] 8 Position
 [■] 9 Scale      [■] 10 Manners  [■] 11 The Wall  [■] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

This piece is the attention **kernel**: the GPU program that actually computes
`softmax(QKᵀ/√d)V` (Piece 7). In an engine like vLLM it's not one kernel but a
family: one for prefill (many queries, many keys), one for decode (one query per
sequence, a long cache), variants for paged caches (Piece 14), for shared prefixes,
for FP8.

It sits right on top of the wall from Piece 11. Attention is where the KV cache gets
read, and as contexts grow to tens of thousands of tokens, it's where a growing share
of an engine's time goes. This piece is about the realization that made attention
fast: **the problem was never the math.**

## The quadratic problem

Attention compares every query with every key. For a sequence of length N, the score
matrix QKᵀ is N × N. At N = 8,192, that's 67 million entries, per head, per layer. Double
the length, and the matrix gets four times bigger.

Everybody knew attention was quadratic, and from 2019 to 2021 there was a flood of
research into **approximate** attention: sparse patterns (attend to only some positions),
low-rank approximations, hashing tricks, kernel methods. Papers reported linear-time
attention variants with names like Reformer, Linformer, Performer, and Longformer. Few
of them were widely adopted. They often hurt quality, and many weren't actually faster in
practice, on real GPUs, at realistic sizes.

Why weren't they faster? Because they were optimizing the wrong thing.

## A student counts bytes

In May 2022 a Stanford PhD student named **Tri Dao**, with **Dan Fu**, **Stefano Ermon**,
**Atri Rudra**, and **Christopher Ré**, posted ***"FlashAttention: Fast and
Memory-Efficient Exact Attention with IO-Awareness."***

Dao's insight was that the cost of attention on a GPU wasn't dominated by the number of
floating-point operations. It was dominated by **memory traffic**: reading and writing
data between the GPU's compute units and its main memory.

### The two memories

Recall from Piece 4 that a GPU has layers of memory:

- **HBM** (high-bandwidth memory), the main memory: large (40–80 GB), fast by normal
  standards (2–3 TB/s), but far from the compute units.
- **SRAM** (on-chip shared memory): tiny (about 192 KB per streaming multiprocessor on an
  A100, around 20 MB across all 108 of them) but something like an order of magnitude faster.

Standard attention implementations did this:

1. Compute S = QKᵀ and **write** the whole N×N matrix to HBM.
2. **Read** S back, compute P = softmax(S), and **write** P to HBM.
3. **Read** P back, compute O = PV, and write O.

Those N×N reads and writes to slow HBM dominated the run time. The matrix multiplications
were fast. Shuffling the giant intermediate matrix in and out of memory was slow. The
approximate methods reduced the arithmetic but often kept the shuffling.

### Never write the matrix

FlashAttention never writes the N×N matrix to HBM at all. It splits Q, K, and V into
**tiles** small enough to fit in SRAM. For each tile of queries, it loops over tiles of keys
and values, computing scores, softmax, and the weighted sum of values **on-chip**, and
accumulates the output as it goes. Only the final output is written back.

The tricky part is the softmax. A softmax needs the maximum and the sum over the **entire**
row before it can normalize any element. How can you compute it one tile at a time?

### The online softmax

The answer is the **online softmax**, described in 2018 by **Maxim Milakov** and **Natalia
Gimelshein** at NVIDIA. Keep a running maximum and a running sum. When a new tile arrives with
a bigger maximum, rescale what you've accumulated so far:

```
m = -inf; l = 0; acc = 0
for each tile of keys/values (K_j, V_j):
    s     = q @ K_j.T                       # scores for this tile
    m_new = max(m, max(s))
    scale = exp(m - m_new)                  # rescale old accumulators
    p     = exp(s - m_new)
    l     = l * scale + sum(p)
    acc   = acc * scale + p @ V_j
    m     = m_new
out = acc / l
```

The result is **mathematically exact**, not an approximation. It gives the same output as
standard attention (up to floating-point rounding), with memory that grows **linearly** with
sequence length instead of quadratically, and runs much faster because it barely touches HBM.
For training, FlashAttention also avoided storing the attention matrix for the backward pass,
recomputing pieces of it instead, because recomputing was cheaper than reading.

FlashAttention gave several-fold training speedups on long sequences and made much longer
context windows practical (Piece 8). It was integrated into PyTorch, Hugging Face, and
essentially every training and inference framework.

### The lesson

FlashAttention's deeper legacy is a way of thinking, called **IO-awareness**: on modern
hardware, **moving data is usually more expensive than computing on it**, so design algorithms
around the memory hierarchy. Count the bytes, not just the FLOPs.

That's the same insight as Piece 11's wall, discovered from the other side. The wall says decode
is slow because it reads too many bytes per operation. FlashAttention says attention is slow
because it reads and writes too many bytes it didn't need to. Every remaining piece in the engine
is, in some way, an application of this lesson.

## Fusing everything

The same idea applies far beyond attention, under the name **kernel fusion**. Every time a GPU
kernel finishes, it writes its output to HBM, and the next kernel reads it back. A sequence of
small operations (add the residual, compute RMSNorm, multiply by the weight, apply RoPE, write to
the cache) can spend more time on those round trips than on the actual math. Fusing them into
one kernel keeps intermediate values on-chip.

Inference engines are full of fused kernels: fused RMSNorm with residual add, fused
SiLU-and-multiply for SwiGLU, fused RoPE plus cache write. Each one saves a few round trips to
HBM per layer, per token, which adds up over 32 layers and thousands of tokens.

There's a CPU-side version of the same problem. Launching a GPU kernel takes a few
microseconds of CPU time. A decode step for a small model might launch hundreds of kernels, each
doing only microseconds of work, so at small batch sizes the GPU can sit idle waiting for the CPU
to tell it what to do next. **CUDA graphs** fix this by recording the whole sequence of kernel
launches for a decode step once and then replaying it with a single launch. Most engines capture
CUDA graphs for common batch sizes during startup.

## Writing kernels gets easier

Writing fast GPU kernels in raw CUDA is hard. In 2021 OpenAI released **Triton**, a language
created by **Philippe Tillet** (it grew out of his PhD work at Harvard) that let people write GPU
kernels in Python-like code, working at the level of tiles rather than individual threads, while
the compiler handled much of the low-level optimization. Many engine kernels, and many research
prototypes of new ones, are written in it. PyTorch's compiler, `torch.compile`, generates Triton
kernels automatically, fusing operations without anyone writing a kernel by hand.

## Attention for decoding

FlashAttention was designed for training and prefill, where many queries attend to many keys. Decode
is a different shape: **one** query per sequence, attending to a **long** KV cache. With a few
sequences and long contexts, there isn't enough parallel work across queries to keep a GPU's many
compute units busy, and most of them idle.

**FlashDecoding** (October 2023, Tri Dao and colleagues) fixed this by also splitting the work along
the **key/value length**: different thread blocks handle different chunks of the same sequence's cache
in parallel, each producing a partial result with its own running max and sum, and a final step
combines them with the same online-softmax rescaling. For long contexts it gave big speedups in decode
attention.

**FlashInfer** (2024, from the University of Washington and collaborators, including **Zihao Ye**)
became a library of attention kernels built specifically for **serving**: paged KV caches (Piece 14),
variable-length batches, shared prefixes, many attention variants, with a flexible design that engines
could plug into. vLLM, SGLang, and others adopted it as a kernel backend.

**FlashAttention-2** (July 2023) had meanwhile reorganized how work was divided among GPU threads, for
roughly another 2× over the original.

## Meeting Hopper

Then the hardware moved. NVIDIA's **H100** (Hopper architecture, 2022) introduced features older kernels
didn't use:

- **WGMMA**: new tensor core instructions that operate on larger tiles, asynchronously, across a group of
  warps.
- **TMA** (Tensor Memory Accelerator): a hardware unit that copies tiles between HBM and shared memory
  asynchronously, freeing threads from address calculations.
- **FP8** tensor cores, with roughly twice FP16's throughput.

FlashAttention-2 reached only about 35% of the H100's theoretical peak. In July 2024 **Jay Shah**,
**Ganesh Bikshandi**, **Ying Zhang**, **Vijay Thakkar**, **Pradeep Ramani**, and **Tri Dao** published
***FlashAttention-3***, which used them explicitly:

- **Warp specialization**: some warps only load data (producers), others only compute (consumers),
  running asynchronously.
- **Ping-pong scheduling**: overlapping the softmax of one tile with the matrix multiply of another, so
  the slower exponential operations hide behind tensor-core work.
- **FP8** support, with techniques to reduce quantization error.

It reached about 75% of peak in FP16 and approached 1.2 PFLOP/s in FP8. The general lesson: **every new
GPU generation needs new kernels** to use it fully. Kernel writing for AI became one of the most valuable
specialized skills in computing, and every new chip (Blackwell's FP4, AMD's MI300X) restarts the race.

## Where this piece fits

The attention kernel is where three other pieces meet:

```
     Piece 7 (attention math) ──┐
                                ▼
     Piece 4 (GPU memory) ──► [ attention kernel ] ◄── Piece 14 (paged KV layout)
                                ▲
     Piece 8 (RoPE, positions) ─┘
```

It implements Piece 7's math, shaped by Piece 4's memory hierarchy, reading the cache in whatever layout
Piece 14 chooses. When vLLM introduced its paged cache, it had to write a new attention kernel that could
gather keys and values from scattered blocks. Kernel libraries like FlashInfer exist precisely so engines can
change their cache layout and scheduling without rewriting attention from scratch.

And the IO-aware mindset is the thread that connects the whole engine half of the puzzle. Batching (Piece 13)
reuses each byte of weights for many requests. Paging (Piece 14) stops wasting bytes of cache. Speculation
(Piece 15) gets more tokens per byte read. Compressed caches (Piece 16) store fewer bytes per token. They're
all FlashAttention's lesson, applied somewhere else.

---

## Forge Connection

**Use a fused attention kernel first.** In PyTorch:

```python
out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
```

dispatches to a FlashAttention-style kernel when the inputs allow (right dtypes, layouts, no unsupported
masks). It's correct, fast, and a good baseline. For **prefill on top of an existing cache**, `is_causal=True`
assumes square alignment; you'll need an explicit mask or a kernel that understands offsets (Piece 7).

**Write the online softmax yourself once.** Implement attention over the cache in chunks with the running
max/sum trick, in plain PyTorch, and check it matches the one-shot version. It's the best way to understand
FlashAttention, FlashDecoding, and how partial results from different chunks combine.

```python
def chunked_attention(q, K, V, chunk=256):
    m = torch.full(q.shape[:-1], -float("inf"))
    l = torch.zeros(q.shape[:-1])
    acc = torch.zeros_like(q)
    for i in range(0, K.shape[-2], chunk):
        s = q @ K[..., i:i+chunk, :].transpose(-1, -2) / q.shape[-1] ** 0.5
        m_new = torch.maximum(m, s.amax(-1))
        scale = torch.exp(m - m_new)
        p = torch.exp(s - m_new[..., None])
        l = l * scale + p.sum(-1)
        acc = acc * scale[..., None] + p @ V[..., i:i+chunk, :]
        m = m_new
    return acc / l[..., None]
```

**Decode attention is its own problem.** One query against a long cache is memory-bound and low-parallelism.
If decode slows down a lot as conversations get longer, attention over the cache is the likely culprit, and
split-KV (FlashDecoding-style) kernels are the fix.

**Look for launch overhead.** Profile a decode step at batch size 1 (e.g. with `torch.profiler` or Nsight
Systems). If the GPU timeline is full of gaps between tiny kernels, you're CPU-bound on launches. Fusing ops,
`torch.compile`, or capturing the decode step in a CUDA graph will help more than any kernel tuning.

---

*Next: Piece 13 — Taking Turns. A 1959 memo about sharing a computer, a Korean team that schedules one token at
a time, and the trick that lets a 10,000-token prompt arrive without freezing everyone else's answers.*

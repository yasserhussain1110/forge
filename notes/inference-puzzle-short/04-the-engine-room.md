# Piece 4 — The Engine Room

> *Every idea in this book was waiting on a machine fast enough to try it. When it
> arrived, it had been built for video games.*

## The piece

The **GPU** is the board the whole puzzle sits on. Every engine design decision responds to
what GPUs are fast at, slow at, and how much memory they have.

## A billion times too slow

Training GPT-3 took roughly **3 × 10²³** floating-point operations. A 1950s computer would need
far longer than the age of the universe. The PDP-10s of 1970s AI labs had about a megabyte of
memory and ran about a million instructions per second; an H100 does about a billion times more
floating-point work per second. Many early "failures" were failures of hardware.

## Specialized hardware, twice

**LISP machines** from **Symbolics** (which in 1985 registered symbolics.com, the first `.com`
domain), LMI, and others were built to run symbolic AI fast. In 1987 cheaper general workstations
caught up and the market collapsed. Lesson: **specialized hardware wins only until general hardware
catches up.**

IBM's **Deep Blue**, with **480 custom chess chips** searching ~200 million positions a second, beat
**Garry Kasparov** on May 11, 1997. It proved enough compute beats cleverness at a well-defined task,
and that its compute was useless for anything else. AI needed compute that was massive *and* general.

## Built to draw triangles

NVIDIA's **GeForce 256** (1999), marketed as the first **GPU**, had many simple cores doing the same
operation on different data, with high memory bandwidth, the opposite of a CPU's few powerful cores.
Researchers hacked non-graphics math onto GPUs by disguising it as shading. In 2007 NVIDIA released
**CUDA**, and **Jensen Huang** bet the company on general-purpose GPU computing, putting it on every
chip years before a market existed.

Neural networks are mostly matrix multiplication, which is exactly what GPUs do. In 2009 Raina,
Madhavan, and **Andrew Ng** reported ~70× speedups; in 2010 Dan Cireșan in Schmidhuber's lab set an
MNIST record with a plain deep net on GPUs. Meanwhile Google Brain (founded 2011 by Ng, Jeff Dean, and
Greg Corrado) trained its famous "cat neuron" on **16,000 CPU cores**.

## ImageNet and two GPUs in a bedroom

**Fei-Fei Li** suspected vision was starved of data. Starting in 2007, her team labeled millions of web
images using **Amazon Mechanical Turk** workers. **ImageNet** (2009) grew to over 14 million images, and
its annual challenge (from 2010) measured top-5 error on 1,000 categories. Hand-engineered methods got
about 28% and 26%.

In 2012 **Alex Krizhevsky**, urged on by **Ilya Sutskever** in Hinton's Toronto lab, trained a
convolutional network on two **GTX 580** gaming cards (3 GB each), reportedly in his bedroom. Too big for
one card, it was **split across two GPUs**: model parallelism born of necessity. **AlexNet** scored
**15.3%** against second place's **26.2%**. It combined scale, GPUs, ReLU, dropout, and data augmentation.
Within three years hand-designed vision features had nearly vanished.

Hinton, Krizhevsky, and Sutskever formed **DNNresearch** and auctioned it at a conference hotel in Lake
Tahoe; per Cade Metz's *Genius Makers*, Google won at a reported **$44 million**, over Microsoft, Baidu,
and DeepMind. Facebook hired LeCun to found **FAIR**; Google bought DeepMind. Everyone needed GPUs.

## NVIDIA becomes an AI company

NVIDIA shipped **cuDNN** (2014) and added **tensor cores** (2017). Jensen Huang hand-delivered the first
**DGX-1** to OpenAI in 2016. Google built its own chip, the **TPU** (2016), and the first one was built
for **inference**: Google had calculated that neural speech for every user would otherwise double its
data centers. Inference cost was reshaping hardware before anyone had heard of ChatGPT.

As models outgrew single GPUs, NVIDIA's **Megatron-LM** (2019) split each layer's matrices across GPUs:
**tensor parallelism**, now standard for serving big models, alongside pipeline and expert parallelism.

## The modern engine room

| | A100 (2020) | H100 SXM (2022) |
|---|---|---|
| BF16 math | ~312 TFLOP/s | ~990 TFLOP/s |
| HBM bandwidth | ~2.0 TB/s | ~3.35 TB/s |
| Memory | 40/80 GB | 80 GB |

An H100 can do about **300** operations in the time it reads one byte from main memory. That ratio is the
most important number in this book (Piece 11). And GPU memory has layers: large **HBM**, and tiny, much
faster on-chip **SRAM** (Piece 12).

Since then: the **H200** (more, faster memory), **Blackwell** (FP4, NVL72 racks of 72 GPUs acting as
one), AMD's **MI300X**, and fast inference chips from Groq and Cerebras. The Lisp-machine question of
specialized versus general hardware is open again.

## Where this piece fits

GPUs explain why transformers won (parallel matmuls) and why models are their size (what labs could
afford). And their mismatch, huge arithmetic with comparatively slow memory, is the central problem of
inference that Pieces 11–16 work around.

---

## Forge Connection

```python
ridge = 990e12 / 3.35e12   # ≈ 295 FLOPs/byte on H100: below this you're memory-bound
```

Use BF16 so tensor cores engage. For tensor parallelism: column-parallel QKV and MLP up/gate,
row-parallel attention-out and MLP down, one all-reduce after each. Time GPU work with
`torch.cuda.synchronize()` or CUDA events, or you're timing Python.

## Worked Example: is this operation compute-bound or memory-bound?

The most useful habit in inference engineering is asking, for any operation, how many floating-point operations it does per
byte it moves. Compare it to the GPU's ratio (about 295 on an H100) and you know which resource limits it.

**A decode matmul.** One token's 4,096-wide vector times a 4,096 × 4,096 BF16 weight matrix.
- Bytes read: the matrix, 4,096 × 4,096 × 2 ≈ 33.6 MB (the vector is tiny).
- Operations: one multiply and one add per weight, 2 × 4,096 × 4,096 ≈ 33.6 million.
- Ratio: about **1 operation per byte**. Far below 295. **Memory-bound.** Time ≈ 33.6 MB ÷ 3.35 TB/s ≈ 10 µs, while the math
  alone would take about 0.03 µs.

**The same matmul with 64 tokens** (a decode batch of 64 users).
- Bytes: still about 33.6 MB for the weights (the 64 vectors add about 0.5 MB).
- Operations: 64 times more, about 2.1 billion.
- Ratio: about **63**. Still memory-bound, but each byte now does 63 times the useful work, for nearly the same time.

**The same matmul with 2,048 tokens** (a long prompt in prefill).
- Bytes: about 33.6 MB of weights plus about 34 MB of activations in and out.
- Operations: about 69 billion.
- Ratio: about **1,000**. Well above 295. **Compute-bound.** Time ≈ 69 billion ÷ 990 trillion per second ≈ 70 µs.

**What this tells you.**
- Single-user decode wastes over 99% of the GPU's arithmetic. That's the wall of Piece 11.
- Batching decode across users is nearly free until the ratio approaches 295, which for a single matmul like this takes
  batches of a few hundred.
- Prefill is already efficient. Making it faster means better kernels, not bigger batches.

**And attention?** During decode, one query reads that sequence's whole KV cache. For a 4,000-token context with 8 KV heads of
dimension 128, that's 4,000 × 8 × 128 × 2 (K and V) × 2 bytes ≈ 16 MB per layer, for only a few operations per byte. Batching
doesn't help here, since every user has their own cache. That's why long conversations get slower and why Pieces 12, 14, and 16
work so hard on the cache.

# Piece 11 — The Wall

> *Every engine piece from here on is a way around one wall: generating a token
> requires reading the entire model from memory, and memory is slow.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [■] 8 Position
 [■] 9 Scale      [■] 10 Manners  [■] 11 The Wall  [ ] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

This piece is the **problem** that the rest of the puzzle solves. It's made of two
facts, and both have been sitting on the table since earlier pieces:

1. **The loop is sequential** (Piece 1). Each token depends on all the ones before it,
   so you generate one at a time.
2. **The GPU computes far faster than it reads memory** (Piece 4).

Put them together, and you get the wall. Generating a single token means running a
single vector through the whole model, which means reading every weight from memory
to use it exactly once. The GPU's enormous arithmetic power sits idle, waiting on
memory. And there's a second, growing pile of memory to read too: the **KV cache**
(Piece 7), the keys and values of every token so far.

Once you see this wall, every engine piece makes sense. Pieces 12 through 16 are all
ways of climbing it, going around it, or making it shorter.

## Two different jobs

For most of deep learning's history, the hard, expensive part was **training**.
Inference was an afterthought: load the weights, do a forward pass, done. An image
classifier looks at a picture once and gives you a label.

Large language models broke that in two ways.

**Scale of use.** A frontier model is trained once, over weeks or months. Then it's served to
millions of people, continuously, for a year or more. Total inference compute for a popular
model can far exceed what training took (Piece 10).

**Autoregression.** An LLM doesn't produce its answer in one pass. It produces **one token per
forward pass**. A 500-token answer takes 500 passes, each waiting for the one before. You can't
generate token 300 until you know token 299.

And this one-token-at-a-time process runs into a completely different bottleneck from training.

## Compute versus memory

Recall the two speeds of a GPU from Piece 4:

| | NVIDIA A100 (2020) | NVIDIA H100 SXM (2022) |
|---|---|---|
| Dense FP16/BF16 math | ~312 TFLOP/s | ~990 TFLOP/s |
| Memory bandwidth (HBM) | ~2.0 TB/s | ~3.35 TB/s |

Divide math rate by bandwidth: about **156 floating-point operations per byte** for an A100,
about **300** for an H100. That's the chip's **arithmetic intensity** threshold. A computation
doing more operations than that per byte it reads is limited by math: **compute-bound**. One
doing fewer is limited by memory: **memory-bound**, with the math units idle, waiting for data.

### Training and prefill are compute-bound

During training, and during **prefill** (processing a whole prompt at once, made possible by the
causal mask from Piece 7), each weight is loaded once and then used for many tokens. Multiplying
2,048 tokens by a weight matrix means each byte of weights takes part in thousands of operations.
The math units stay busy. That's what GPUs are good at.

### Decode is memory-bound

During **decode**, you generate one token. Each weight matrix is loaded and multiplied by a
**single** vector. Each weight is used for one multiply-add: 2 floating-point operations per
weight, and a BF16 weight is 2 bytes. That's about **1 operation per byte**, 150 to 300 times
below the threshold. The math units spend almost all their time waiting.

So the speed of decode is set almost entirely by **how fast you can read the model's weights**.
A rough lower bound at batch size 1:

```
time per token ≈ (model size in bytes) / (memory bandwidth)
```

For a 7-billion-parameter model in FP16 (about 14 GB) on an A100:

```
14 GB / 2.0 TB/s ≈ 7 ms per token  →  at most ~140 tokens/second
```

No kernel cleverness can beat that number at batch size 1 on that chip. The only ways forward are
to **read fewer bytes** (smaller weights, smaller caches, smarter kernels: Pieces 12 and 16), to
**use each read for more work** (batching: Pieces 13 and 14), or to **get more tokens per read**
(speculation: Piece 15).

### Batching: the main way over

The biggest lever is batching. Generate tokens for **32 users at once**, and you load each weight
once and multiply it by 32 vectors instead of one. Same memory traffic, 32 times the useful work.
Up to a point, throughput scales almost linearly with batch size while each request barely slows
down.

So the whole game of LLM serving is: **batch as many requests as possible.** And what limits how
many you can batch turns out to be memory again. Not memory for the weights: memory for the **KV
cache**.

## The KV cache

When a transformer generates token *t*, every attention layer needs the keys and values of tokens
1 through *t−1*. Recomputing them every step would make generation quadratic. So every engine
**caches** them as they're computed: the **KV cache**, the price of attention's perfect memory
(Piece 6).

It adds up fast. Per token, per layer, you store a key and a value for every KV head:

```
KV bytes per token = 2 (K and V) × n_layers × n_kv_heads × head_dim × bytes_per_value
```

For **Llama-2-7B** (32 layers, 32 KV heads, head dim 128, FP16):

```
2 × 32 × 32 × 128 × 2 bytes = 524,288 bytes ≈ 0.5 MB per token
```

One 4,096-token conversation needs about **2 GB**. On an 80 GB GPU holding a 14 GB model, the
remaining ~60 GB fits the caches of only about 30 such conversations. The KV cache, not the
weights, limits batch size, and so limits throughput.

And the cache is read every step too. During decode, each new token's attention reads the whole
cache of its sequence. For long conversations, reading the KV cache can cost as much as reading
the weights.

### Shrinking the cache: MQA and GQA

This is why Noam Shazeer's 2019 **multi-query attention** (Piece 7) suddenly mattered: all query
heads sharing one key/value head shrinks the cache by the number of heads. It cost some quality,
though. In May 2023 **Joshua Ainslie** and colleagues at Google proposed the compromise,
**grouped-query attention (GQA)**: a few KV heads, each shared by a group of query heads, getting
most of MQA's savings with almost none of its quality loss, and showed you could convert an existing
model to it cheaply.

**Llama-2-70B** used GQA with 8 KV heads instead of 64, cutting its cache per token by 8×.
**Llama-3-8B** uses 8 KV heads instead of 32: a 4× reduction, which means four times as many
concurrent users on the same GPU. Nearly every major open model since uses GQA. It's an architecture
change made almost entirely for the sake of inference.

### Wasting the cache

There was another problem, and it would turn out to be the most valuable one to fix. Early serving
systems handled the KV cache naively. A common approach was to allocate, for each request, a
contiguous chunk of memory big enough for the **maximum** possible length. If the maximum was 2,048
tokens and a request produced 200, about 90% of its reservation sat empty. Requests of different
sizes left gaps between allocations: **fragmentation**. The vLLM team would later measure that
existing systems effectively used only **20–40%** of the memory they reserved for the cache. Most of
the GPU's most precious resource was being wasted. That's Piece 14.

## The first serving systems

Before ChatGPT, serving large transformers was already a problem for big tech companies, and some
tools existed:

- **NVIDIA FasterTransformer** (from around 2019–2020): highly optimized CUDA kernels for
  transformer inference, with fused operations, INT8 support, and tensor parallelism. Fast, but
  hard to use and extend.
- **NVIDIA Triton Inference Server** (not to be confused with OpenAI's Triton language): a
  general-purpose server for deploying models.
- **DeepSpeed-Inference** (Microsoft, 2022): optimized kernels and parallelism for big models.
- **Hugging Face Transformers**' `generate()`: how most researchers ran models. Simple, flexible,
  slow for serving at scale.

Most did **static batching**: collect a group of requests, run them together until **all** finish,
then start the next group. For text generation, that's terrible. Requests produce different numbers of
tokens. If one request in a batch of 16 wants 500 tokens and the others want 20, the other 15 finish
quickly and their slots sit **empty** for 480 steps. New requests wait in line the whole time. Piece
13 is the fix.

## Making the weights smaller

The other way to lower the wall is to shrink what you read. If each weight is 1 byte instead of 2,
you read half as much per token, and decode can be nearly twice as fast. The model also takes half the
memory, leaving more room for the KV cache.

Quantization (storing numbers with fewer bits) was old for neural networks, but LLMs had a peculiar
problem. In August 2022 **Tim Dettmers** and colleagues published ***LLM.int8()***, showing that in
models beyond about 6.7 billion parameters, a few feature dimensions develop **outliers**, values far
larger than everything else. Naive 8-bit quantization destroyed them and broke the model. The fix kept
the outlier dimensions in 16-bit and quantized the rest. Released in the **bitsandbytes** library, it
let people run models twice as big on the same GPU.

Then the field pushed to 4 bits and below:

- **GPTQ** (October 2022, **Elias Frantar**, **Dan Alistarh**, and colleagues at IST Austria) quantized
  weights to 3 or 4 bits one layer at a time, using second-order information to compensate for
  rounding errors. A 175B model could be quantized in a few hours on one GPU.
- **SmoothQuant** (November 2022, MIT and NVIDIA) moved the difficulty of activation outliers into the
  weights so both could be quantized to 8 bits.
- **AWQ** (June 2023, **Ji Lin**, **Song Han**, and colleagues at MIT) protected the small fraction of
  weights most important to accuracy by scaling them, based on activation statistics.
- **QLoRA** (May 2023, Dettmers et al.) made it possible to *fine-tune* a 65B model on a single 48 GB
  GPU, using 4-bit weights and small trainable adapters.

At 4 bits a 7B model fits in about 4 GB: small enough for a laptop. Which, within weeks of a leak,
is exactly where people put it.

## The leak

On **February 24, 2023**, Meta AI announced **LLaMA**, a family of models with 7, 13, 33, and 65
billion parameters. The paper, led by **Hugo Touvron** and including **Guillaume Lample** and others,
followed the inference logic of Piece 9: train smaller models on far more data than "optimal," because
they're cheaper to run. LLaMA saw up to **1.4 trillion tokens** of publicly available data.

The results were striking. **LLaMA-13B outperformed GPT-3 (175B)** on most benchmarks. LLaMA-65B was
competitive with Chinchilla and PaLM-540B. The architecture gathered the best pieces so far: decoder-only,
**pre-norm with RMSNorm**, **SwiGLU** MLPs, **RoPE**. It is, almost exactly, the model in your engine.

Meta released the weights only to approved researchers through an application form. About a week later,
around **March 3, 2023**, someone posted a BitTorrent link to the weights on 4chan. Within days the model
was everywhere. Meta filed takedown requests, but it was too late.

The leak set off an explosion:

- **Alpaca** (Stanford, March 13): LLaMA-7B fine-tuned on 52,000 instruction-following examples generated
  with OpenAI's text-davinci-003. The team reported data generation under $500 and fine-tuning under $100,
  and that it behaved qualitatively like text-davinci-003 in their tests.
- **Vicuna** (late March): LLaMA-13B fine-tuned on about 70,000 conversations people had shared from ChatGPT,
  by students and faculty from UC Berkeley, CMU, Stanford, and UC San Diego who soon organized as **LMSYS**.
  They launched an online demo, and later the **Chatbot Arena**, where people compare anonymous models
  head-to-head. Keep an eye on this group: serving that demo on a university budget is where Piece 14 begins.
- Hundreds of other fine-tunes appeared on Hugging Face within weeks.

A leaked internal Google memo that spring, *"We Have No Moat, And Neither Does OpenAI,"* argued open-source
models were catching up with startling speed. In July 2023 Meta officially released **Llama 2** in 7B, 13B,
and 70B sizes, under a license permitting commercial use, with GQA in the 70B. Open-weight models were a
permanent part of the landscape, and that meant thousands of companies suddenly needed to **serve** them.

## One programmer, one laptop

On **March 10, 2023**, a week after the leak, a Bulgarian software engineer named **Georgi Gerganov** pushed
the first version of **llama.cpp** to GitHub.

Gerganov had already built **whisper.cpp**, a pure C/C++ implementation of OpenAI's Whisper speech model, on
his own small tensor library, **ggml**. He knew how to make neural networks fast on ordinary CPUs without
Python, PyTorch, or CUDA. The first llama.cpp was a few hundred lines of C++ that loaded LLaMA's weights,
**quantized them to 4 bits**, and ran inference on a **MacBook's CPU**. The README said it was hacked together
in an evening. It ran the 7B model at several tokens per second on an Apple M1.

That changed what people thought was possible. Running a GPT-3-class model had seemed to require a data
center. Now anyone with a decent laptop could run one locally, offline, privately. Hundreds of contributors
added more models, GPU backends (Metal, CUDA, Vulkan, and more), better quantization schemes, and a single-file
format, **GGUF** (August 2023), bundling weights, tokenizer, and metadata. Tools like **Ollama** and **LM
Studio** built on it to make local models nearly one-click.

llama.cpp showed that **inference engineering matters independently of model research.** Same model; the
engine made it run on hardware an order of magnitude cheaper. And it showed something encouraging for anyone
building an engine to learn: a working LLM engine can be built by one person, from scratch, with careful
knowledge of the model's math and the hardware's limits. Its secret was simply respecting the wall: on a
laptop, memory bandwidth is everything, so make the weights as small as possible.

## Spring 2023

On **March 14, 2023**, OpenAI released **GPT-4**, with a technical report that disclosed essentially nothing
about its architecture or size. It scored around the top 10% on a simulated bar exam (GPT-3.5 had been around
the bottom 10%) and could accept images.

By that spring the shape of the inference problem was clear:

- **Decode is memory-bandwidth-bound.** Every token reads every weight.
- **Batching is the key to throughput**, but static batching wastes slots.
- **The KV cache limits batch size**, and naive allocation wastes most of it.
- **Attention over long contexts** moves enormous amounts of memory.
- **Weights can be quantized** to 8 or 4 bits with modest quality loss.
- **Open models** exist, so anyone can build and study serving systems.

GPUs were so scarce that companies spent fortunes on H100s and startups bragged about their GPU counts. Every
percentage point of serving efficiency was worth real money. The next five pieces are the answers, and several
of them had already been published, waiting for this moment.

## Where this piece fits

The wall is the hole in the middle of the puzzle that the engine pieces fill:

```
                    THE WALL: decode reads everything, computes little
                                      │
     ┌──────────────┬─────────────────┼─────────────────┬────────────────┐
     ▼              ▼                 ▼                 ▼                ▼
 read fewer    reuse each read   don't waste the    get more tokens   read only part
 bytes in      for many          cache memory       per read          of the model
 attention     requests                                               per token
 (Piece 12)    (Piece 13)        (Piece 14)         (Piece 15)        (Piece 16)
```

---

## Forge Connection

**Measure your engine against the bandwidth bound.** This is the single most useful number for understanding
decode:

```python
model_bytes    = n_params * bytes_per_param          # e.g. 8e9 * 2 = 16 GB
bandwidth      = 3.35e12                              # H100 HBM, bytes/sec
min_ms_per_tok = model_bytes / bandwidth * 1000      # ≈ 4.8 ms for 8B BF16
```

If your batch-1 decode is far slower, the bottleneck is overhead (Python, kernel launches, synchronization,
unnecessary copies), not the GPU. If you're close, you're near the hardware limit, and the only ways forward are
batching, quantization, or speculation.

**Prefill and decode are different workloads.** Time them separately. TTFT is dominated by prefill
(compute-bound, parallel over tokens); TPOT by decode (memory-bound, sequential).

**Size your KV cache before your batch.**

```python
kv_per_token = 2 * n_layers * n_kv_heads * head_dim * dtype_bytes
max_tokens   = (gpu_mem - weight_bytes - activation_headroom) // kv_per_token
```

That number, not the GPU's compute, decides how many concurrent sequences you can serve.

**Resetting the cache is where memory management starts.** Your "KV cache reset" work is the first rung of the
ladder this whole half of the book climbs:

1. One contiguous cache, one request at a time, reset between requests (where many engines start).
2. A contiguous cache per slot, static batch (several requests; wait for all).
3. Continuous batching: free one slot and admit a new request mid-flight (Piece 13).
4. Paged cache: a block pool and block tables, no max-length reservations (Piece 14).
5. Prefix caching: reuse blocks across requests (Piece 14).

**Quantize last.** Get BF16 correct and fast first. Quantization changes the numbers, so it makes correctness
checks against a reference fuzzier. Add it once everything else is solid, and compare quality (e.g. perplexity,
Piece 1) before and after.

---

*Next: Piece 12 — Moving Fewer Bytes. A Stanford PhD student notices that attention's real cost isn't math but
memory traffic, rewrites it to live in a GPU's tiniest, fastest memory, and changes how everyone writes GPU code.*

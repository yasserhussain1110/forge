# Chapter 8 — The Inference Problem (2022–2023)

> *Training a model is like building a power plant. Serving it is like paying
> the electricity bill for a city, every day, forever.*

---

## 1. Two different jobs

For most of the history of deep learning, the hard, glamorous, expensive part
was **training**. Inference, running a trained model on new inputs, was an
afterthought. Load the weights, do a forward pass, done. An image classifier
looks at a picture once and gives you a label.

Large language models changed that, for two reasons.

**Reason one: scale of use.** A frontier model is trained once, over weeks or
months. Then it's served to millions of people, continuously, for a year or
more. The total compute spent on inference for a popular model can far exceed
what was spent training it.

**Reason two: autoregression.** An LLM doesn't produce its answer in one pass.
It produces **one token per forward pass**. A 500-token answer takes 500 passes
through the full model, each one waiting for the previous one to finish,
because each new token depends on all the ones before it. You cannot generate
token 300 until you know token 299.

And it turns out that this one-token-at-a-time process runs into a completely
different bottleneck from training. To understand why, you have to understand
something about GPUs that most people who used them before 2022 didn't need to
think hard about.

## 2. Compute vs. memory

A modern GPU has two properties that matter here:

| | NVIDIA A100 (2020) | NVIDIA H100 SXM (2022) |
|---|---|---|
| Dense FP16/BF16 math | ~312 TFLOP/s | ~990 TFLOP/s |
| Memory bandwidth (HBM) | ~2.0 TB/s | ~3.35 TB/s |
| Memory capacity | 40 or 80 GB | 80 GB |

Divide the math rate by the memory bandwidth. For an A100, that's about **156
floating-point operations per byte** loaded from memory. For an H100, about 300.
That ratio is the GPU's **arithmetic intensity** threshold. If your computation
does *more* than ~150–300 operations for every byte it reads, you're limited by
math: **compute-bound**. If it does *fewer*, the math units sit idle waiting for
data: **memory-bound**.

### Training is compute-bound

During training (and during **prefill**, when the model processes a whole
prompt at once), each weight is loaded from memory once and then used for many
tokens. Multiplying a batch of 2,048 tokens by a weight matrix means each byte of
weights participates in thousands of operations. The GPU's math units stay busy.
That's what GPUs are good at.

### Decoding is memory-bound

During **decode**, you're generating one token. Each weight matrix is loaded from
memory and multiplied by a **single** vector. Each weight is used for just one
multiply-add: two floating-point operations per weight, and a weight in FP16 is
two bytes. That's about **1 operation per byte**, roughly 150 to 300 times below
the threshold. The math units spend almost all their time idle, waiting for
weights to stream in from memory.

So the speed of decode is set almost entirely by **how fast you can read the
model's weights from memory**. A rough lower bound on the time per token at
batch size 1:

```
time per token ≈ (model size in bytes) / (memory bandwidth)
```

For a 7-billion-parameter model in FP16 (about 14 GB) on an A100:

```
14 GB / 2.0 TB/s ≈ 7 ms per token  →  at most ~140 tokens/second
```

No matter how clever your kernels are, at batch size 1 you can't beat that
number on that hardware without changing something more fundamental: making the
weights smaller, or using each weight load for more tokens.

### Batching is the way out

The second option is what serving systems do. If you're generating tokens for
**32 users at once**, you load each weight once and multiply it by 32 vectors
instead of one. Same memory traffic, 32 times the useful work. The GPU's idle
math units finally get used. Up to a point, batching makes throughput scale
almost linearly with batch size while barely slowing down each individual
request.

So the whole game of LLM serving is: **batch as many requests as possible**.
And the thing that limits how many requests you can batch turns out to be
memory again, but not memory for the weights. It's memory for the **KV cache**.

## 3. The KV cache

When a transformer generates token *t*, its attention layers need the keys and
values for every previous token 1 through *t−1*. Recomputing them from scratch at
every step would mean running the entire prefix through the model again for every
new token, making generation quadratic in length. So every inference system
**caches** the keys and values once they're computed. This is the **KV cache**.

The KV cache trades memory for compute. And the memory adds up fast. For each
token, for each layer, you store one key vector and one value vector per KV head:

```
KV bytes per token = 2 (K and V) × n_layers × n_kv_heads × head_dim × bytes_per_value
```

For **Llama-2-7B** (32 layers, 32 KV heads, head dim 128, FP16):

```
2 × 32 × 32 × 128 × 2 bytes = 524,288 bytes ≈ 0.5 MB per token
```

A single 4,096-token conversation needs about **2 GB** of KV cache. On an 80 GB
GPU holding a 14 GB model, the remaining ~60 GB holds the KV caches for only about
30 such sequences. The KV cache, not the weights, is what limits batch size.

This explains why the multi-query and grouped-query attention ideas from Chapter
6 suddenly mattered so much. **Llama-2-70B** uses grouped-query attention with 8
KV heads instead of 64, cutting its KV cache per token by 8×. **Llama-3-8B**
uses 8 KV heads instead of 32: a 4× reduction, which means four times as many
concurrent users on the same GPU.

### And there was another problem

Early serving systems handled the KV cache naively. A common approach was to
allocate, for each request, a contiguous chunk of memory big enough for the
**maximum** possible sequence length. If the maximum was 2,048 tokens but a
request only produced 200, about 90% of its reservation sat empty and unusable.
Requests of different lengths left gaps between allocations: **fragmentation**.
The vLLM team later measured that existing systems effectively used only
**20–40%** of the memory they reserved for KV cache. Most of the GPU's most
precious resource was being wasted.

Fixing that is Chapter 9. First, let's look at the other big problems people
solved in 2022.

## 4. The first serving systems

Before ChatGPT, serving large transformers was already a problem for the big
tech companies, and some infrastructure existed:

- **NVIDIA FasterTransformer** (from around 2019–2020) was a library of highly
  optimized CUDA kernels for transformer inference, with fused operations,
  INT8 support, and tensor parallelism. It was fast but hard to use and extend.
- **NVIDIA Triton Inference Server** (not to be confused with OpenAI's Triton
  language) was a general-purpose server for deploying models.
- **DeepSpeed-Inference** (Microsoft, 2022) brought optimized kernels and
  parallelism for big models.
- **Hugging Face Transformers**' `generate()` function was how most
  researchers ran models: simple, flexible, and slow for serving at scale.

Most of these did **static batching**: collect a group of requests, run them
together until **all** of them finish, then start the next group. This has a
terrible flaw for text generation. Requests produce different numbers of tokens.
If one request in a batch of 16 wants 500 tokens and the others want 20, the
other 15 finish quickly, and then their slots sit **empty** for 480 steps while
the long one finishes. New requests wait in line the whole time.

## 5. FlashAttention

In May 2022, a Stanford PhD student named **Tri Dao**, with **Dan Fu**,
**Stefano Ermon**, **Atri Rudra**, and **Christopher Ré**, posted ***"FlashAttention:
Fast and Memory-Efficient Exact Attention with IO-Awareness."***

The paper was about a problem everyone knew about: attention is quadratic in
sequence length. For a sequence of length N, the attention score matrix QKᵀ is
N × N. For N = 8,192 that's 67 million entries per head per layer. Most attempts
to fix this tried to **approximate** attention with something cheaper. Few of
those approximations were widely adopted, because they hurt quality and often
weren't actually faster in practice.

Dao's insight was that the real problem wasn't the number of math operations.
It was **memory traffic**.

### The GPU memory hierarchy

A GPU has two very different kinds of memory:

- **HBM** (high-bandwidth memory): the GPU's main memory. Large (40–80 GB) and
  fast by normal standards (2–3 TB/s), but far away from the compute units.
- **SRAM** (on-chip shared memory): tiny (around 20 MB in total on an A100,
  spread across 108 streaming multiprocessors at up to ~192 KB each) but
  something like an order of magnitude faster.

Standard attention implementations did this:

1. Compute S = QKᵀ, and **write** the whole N×N matrix to HBM.
2. **Read** S back, compute P = softmax(S), and **write** P to HBM.
3. **Read** P back, compute O = PV, and write O.

Those N×N reads and writes to slow HBM dominated the run time. The math itself
was fast. The shuffling of the giant intermediate matrix in and out of memory
was slow.

### Tiling and the online softmax

FlashAttention never writes the N×N matrix to HBM at all. It splits Q, K, and V
into **tiles** small enough to fit in SRAM. For a tile of queries, it loops over
tiles of keys and values, computing the scores, the softmax, and the weighted
sum of values **on-chip**, and accumulating the output as it goes.

The tricky part is the softmax. Softmax needs the maximum and the sum over the
**entire** row before you can normalize any element. How can you compute it one
tile at a time?

The answer is the **online softmax** (described by Maxim Milakov and Natalia
Gimelshein at NVIDIA in 2018). Keep a running maximum and a running sum. When a
new tile arrives with a bigger maximum, rescale everything accumulated so far:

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

The result is **mathematically exact**, not an approximation. It produces the
same output as standard attention (up to floating-point rounding), using memory
that grows **linearly** with sequence length instead of quadratically, and runs
much faster because it barely touches HBM.

FlashAttention gave training speedups of several times on long sequences and made
much longer context windows practical. It was integrated into PyTorch, Hugging
Face, and essentially every training and inference framework. **FlashAttention-2**
(July 2023) reorganized the work across GPU threads for roughly another 2×.
**FlashAttention-3** (2024) came later (Chapter 10).

FlashAttention's broader lesson changed how people think about GPU
programming: **on modern hardware, moving data is usually more expensive than
computing on it.** Count the bytes, not just the FLOPs. This mindset, called
**IO-awareness**, runs through everything in the rest of this book.

## 6. Orca and continuous batching

In July 2022, at the OSDI systems conference, a team from **Seoul National
University** and the startup **FriendliAI**, led by **Gyeong-In Yu** and **Joo
Seong Jeong** with **Byung-Gon Chun**, presented ***"Orca: A Distributed
Serving System for Transformer-Based Generative Models."***

Orca attacked the static batching problem directly with an idea they called
**iteration-level scheduling**. Instead of scheduling whole requests, schedule
**individual decode steps**. After every single iteration (one token for each
running request), the scheduler can:

- remove any requests that just finished, and return their results right away,
- add new requests from the queue into the freed slots.

The batch is no longer a fixed group that starts and ends together. It's a
**continuously changing** set of in-flight requests. A request that finishes
after 20 tokens leaves immediately, and someone else takes its slot on the very
next step. The industry soon called this **continuous batching** (NVIDIA calls
it **in-flight batching**).

There was a complication. Different requests in the batch are at different
positions: one is processing a 500-token prompt (prefill), another is generating
its 37th token, another its 200th. Their attention computations have different
shapes and can't be naively stacked into one matrix. Orca's answer was
**selective batching**: batch the operations that don't care about sequence
position (the big matrix multiplies in the QKV projections and MLP, where all
tokens can simply be concatenated) and run the attention operation separately
per request.

Orca reported throughput improvements of more than 30× over FasterTransformer at
the same latency, for a GPT-3-175B-sized model. Continuous batching became the
foundation of every serious LLM serving system. It's arguably the single
biggest throughput improvement in LLM serving.

## 7. Speculative decoding

Another idea from late 2022 attacked the sequential nature of decode itself.

In November 2022, **Yaniv Leviathan**, **Matan Kalman**, and **Yossi Matias** at
Google posted ***"Fast Inference from Transformers via Speculative Decoding."***
In February 2023, a DeepMind team led by **Charlie Chen** independently posted a
nearly identical method called **speculative sampling**.

The idea: decode is memory-bound, so the big model's forward pass costs about
the same whether it processes 1 token or 5. So:

1. Use a small, fast **draft model** to guess the next *k* tokens (say, 4).
2. Run the big **target model** once on all *k* guesses in parallel (like a tiny
   prefill), getting its own probabilities at each position.
3. Accept the guesses one by one, as long as they agree with what the big model
   would have produced (using a clever acceptance rule based on the two models'
   probabilities). At the first disagreement, take the big model's correction
   and stop.

If the draft model is right most of the time, you get several tokens for the
price of one big-model pass. And the acceptance rule is designed so the output
has **exactly the same distribution** as if the big model had generated every
token itself. It's a pure speedup, with no quality loss. Reported speedups were
around 2–3× on suitable tasks.

Speculative decoding opened a whole research area. Later variants dropped the
separate draft model entirely, as you'll see in Chapter 9.

## 8. Shrinking the weights: quantization

The other way out of the memory-bandwidth trap is to make the weights smaller.
If each weight takes 1 byte instead of 2, you read half as much memory per token,
and decode can be nearly twice as fast. Plus the model takes half the GPU
memory, leaving more room for the KV cache.

Quantization (storing numbers with fewer bits) was old for neural networks, but
LLMs had a peculiar problem. In August 2022, **Tim Dettmers** and colleagues
published ***LLM.int8()***, showing that in models beyond about 6.7 billion
parameters, a few feature dimensions develop **outliers**, values far larger
than everything else. Naive 8-bit quantization destroyed these outliers and
broke the model. Their fix kept the outlier dimensions in 16-bit and quantized
the rest to 8-bit. Released in the **bitsandbytes** library, it let people run
models twice as big on the same GPU.

Then the field pushed to 4 bits and below:

- **GPTQ** (October 2022, **Elias Frantar**, **Dan Alistarh**, and colleagues at
  IST Austria) quantized weights to 3 or 4 bits, one layer at a time, using
  second-order information to compensate for rounding errors. A 175B model could
  be quantized in a few hours on one GPU.
- **SmoothQuant** (November 2022, MIT and NVIDIA) moved the difficulty of
  activation outliers into the weights so that both could be quantized to 8 bits.
- **AWQ** (June 2023, **Ji Lin**, **Song Han**, and colleagues at MIT) protected
  the small fraction of weights most important to accuracy by scaling, based on
  activation statistics.
- **QLoRA** (May 2023, Dettmers et al.) made it possible to **fine-tune** a 65B
  model on a single 48 GB GPU, using 4-bit weights and small trainable adapters.

At 4 bits, a 7B model fits in about 4 GB, small enough for a laptop or a phone.

## 9. The leak

On **February 24, 2023**, Meta AI announced **LLaMA** (Large Language Model Meta
AI), a family of models with 7, 13, 33, and 65 billion parameters. The paper,
led by **Hugo Touvron** and including **Guillaume Lample** and others, made a
Chinchilla-informed argument: train smaller models on far more data than
"optimal," because they're cheaper to run. LLaMA was trained on up to **1.4
trillion tokens** of publicly available data.

The results were striking. **LLaMA-13B outperformed GPT-3 (175B)** on most
benchmarks. LLaMA-65B was competitive with the best models of the day, like
Chinchilla and PaLM-540B.

The architecture was a careful collection of the best ideas so far: a
decoder-only transformer with **pre-normalization using RMSNorm**, **SwiGLU**
MLPs, and **rotary position embeddings**. This is, almost exactly, the model in
your engine.

Meta released the weights only to approved researchers, through an application
form. About a week later, on around **March 3, 2023**, someone posted a
BitTorrent link to the weights on 4chan. Within days the full model was
everywhere. Meta filed takedown requests, but it was too late.

The leak set off an explosion of open-source activity:

- **Alpaca** (Stanford, March 13): LLaMA-7B fine-tuned on 52,000
  instruction-following examples generated using OpenAI's text-davinci-003. The
  team reported that the data generation cost under $500 and the fine-tuning
  under $100, and that it behaved, qualitatively, similarly to text-davinci-003
  in their tests.
- **Vicuna** (late March): LLaMA-13B fine-tuned on about 70,000 conversations
  people had shared from ChatGPT, by a group of students and faculty from UC
  Berkeley, CMU, Stanford, and UC San Diego who would soon organize as **LMSYS**.
  They launched an online demo, and later the **Chatbot Arena**, where people
  compared anonymous models head-to-head.
- Hundreds of other fine-tunes appeared on Hugging Face within weeks.

A leaked internal Google memo from that spring, titled *"We Have No Moat, And
Neither Does OpenAI,"* argued that open-source models were catching up with
startling speed, and that the community could iterate faster than any company.
Whether or not it was right about moats, it captured the mood.

In July 2023 Meta released **Llama 2** officially, with a license permitting
commercial use, in 7B, 13B, and 70B sizes. The 70B used **grouped-query
attention** (from the GQA paper by **Joshua Ainslie** and colleagues at Google,
May 2023). Open-weight models were now a permanent part of the landscape.

## 10. One programmer, one laptop

On **March 10, 2023**, a week after the leak, a Bulgarian software engineer
named **Georgi Gerganov** pushed the first version of a project called
**llama.cpp** to GitHub.

Gerganov had already built **whisper.cpp**, a pure C/C++ implementation of
OpenAI's Whisper speech recognition model, on top of his own small tensor
library, **ggml**. He knew how to make neural networks run fast on ordinary
CPUs without Python, PyTorch, or CUDA.

The first version of llama.cpp was a few hundred lines of C++ that loaded LLaMA's
weights, **quantized them to 4 bits**, and ran inference on a **MacBook's CPU**.
The README said it was hacked together in an evening. It could run the 7B model
at several tokens per second on an Apple M1 laptop.

That changed what people thought was possible. Running a GPT-3-class language
model had seemed like something that required a data center. Now anyone with a
decent laptop could run one locally, offline, privately. The project exploded.
Within weeks there were contributions from hundreds of developers: support for
more models, GPU backends (Metal for Macs, CUDA, Vulkan, and others), better
quantization schemes, and a file format, **GGUF** (August 2023), that bundled
weights, tokenizer, and metadata into one file.

llama.cpp showed that **inference engineering matters independently of model
research.** The model was the same. The engine made it run on hardware that was
an order of magnitude cheaper. Tools like **Ollama** and **LM Studio** built on
it to make local LLMs nearly one-click.

For anyone building an inference engine to learn, llama.cpp is a lesson in
itself: a working LLM engine can be built by one person, from scratch, with
nothing but careful knowledge of the model's math and the hardware's limits.

## 11. GPT-4 and the state of things in spring 2023

On **March 14, 2023**, OpenAI released **GPT-4**. Its technical report
disclosed essentially nothing about its architecture, size, data, or training
methods, citing competition and safety. It was much more capable than GPT-3.5,
scoring around the top 10% on a simulated bar exam (where GPT-3.5 had been
around the bottom 10%), and it could accept images as input.

By spring 2023 the shape of the inference problem was clear:

- **Decode is memory-bandwidth-bound.** Every token requires reading every weight.
- **Batching is the key to throughput**, and continuous batching is the right way
  to batch.
- **The KV cache limits batch size**, and naive allocation wasted most of it.
- **Attention needs to be IO-aware** (FlashAttention).
- **Weights can be quantized** to 8 or 4 bits with modest quality loss.
- **Speculative decoding** could break the one-token-per-pass barrier.
- **Open models** existed, so anyone could build and study serving systems.

Demand was enormous. GPUs were so scarce that companies spent fortunes on H100s
and startups bragged about their GPU counts. Every percentage point of serving
efficiency was worth real money.

The biggest remaining waste was the KV cache memory. A team at Berkeley, some of
the same people serving the Vicuna demo, was about to borrow an idea from
operating systems to fix it.

---

## Forge Connection

**Measure your engine against the bandwidth bound.** This is the most useful
single number for understanding decode performance:

```python
model_bytes   = n_params * bytes_per_param          # e.g. 8e9 * 2 = 16 GB
bandwidth     = 3.35e12                              # H100 HBM, bytes/sec
min_ms_per_tok = model_bytes / bandwidth * 1000      # ~4.8 ms for 8B FP16
```

If your batch-1 decode is far slower than this, the bottleneck is overhead
(Python, kernel launches, synchronization, unnecessary copies), not the GPU.
If you're close, you're already near the hardware limit, and the only ways
forward are batching, quantization, or speculative decoding.

**Prefill and decode are different workloads.** Prefill (processing the prompt)
is compute-bound and parallel over tokens. Decode is memory-bound and sequential.
Time to first token (TTFT) is dominated by prefill. Time per output token (TPOT)
is dominated by decode. Most serious engines track both separately, and you
should too.

**Size your KV cache before your batch.** Compute KV bytes per token from your
model's config, then work out how many tokens fit in the GPU memory left after
loading the weights. That number, not the GPU's compute, decides how many
concurrent sequences you can serve.

```python
kv_per_token = 2 * n_layers * n_kv_heads * head_dim * dtype_bytes
max_tokens   = (gpu_mem - weight_bytes - activation_headroom) // kv_per_token
```

**Resetting the cache is the simplest form of memory management.** Your recent
"KV cache reset" work is the starting point of the whole story that follows.
Static allocation plus reset per request is what early systems did. Continuous
batching requires freeing *one* sequence's cache while others keep running, and
admitting a new one into its space. That's the problem PagedAttention solves.

**FlashAttention is a drop-in for your attention kernel.** If you're on NVIDIA
hardware and using PyTorch, `torch.nn.functional.scaled_dot_product_attention`
dispatches to a FlashAttention-style kernel when it can. For decode with a
growing cache, specialized kernels (like FlashDecoding or FlashInfer, Chapter 9)
do better, because a single query attending to a long cache has a very
different shape from training.

---

*Next: Chapter 9 — Paging the Cache (2023–2024). A Berkeley team treats the KV
cache like virtual memory, vLLM becomes the default open-source serving engine,
and a wave of rivals (TGI, TensorRT-LLM, SGLang) pushes serving further with
prefix caching, chunked prefill, and smarter speculative decoding.*

# Chapter 10 — Thinking Out Loud: Efficiency, Reasoning, and Forge (2024–2025)

> *In 2024 and 2025, inference stopped being the cost center behind the
> research. It became the research.*

---

## 1. A quant fund builds a lab

In 2015, three engineers from Zhejiang University, led by **Liang Wenfeng**,
founded a quantitative hedge fund in Hangzhou called **High-Flyer**. Like
Renaissance Technologies (whose founders included the IBM speech researchers
from Chapter 3), High-Flyer made its money by applying machine learning to
financial markets. To do that, it built up large GPU clusters, reportedly
including around 10,000 NVIDIA A100s acquired before U.S. export controls
restricted sales of top-end chips to China.

In 2023 Liang spun out an AI research lab called **DeepSeek**, funded by the
fund, with the stated goal of pursuing general intelligence. DeepSeek hired
mostly young researchers, many fresh from Chinese universities. It had no product
to sell and no outside investors to satisfy. And because of export controls, it
had to make do with less hardware than American labs, particularly the H800, a
version of the H100 with reduced chip-to-chip bandwidth built for the Chinese
market.

Constraint has a way of forcing invention. DeepSeek's papers over the next two
years would be among the most important in inference engineering.

## 2. Multi-head latent attention

In May 2024 DeepSeek released **DeepSeek-V2**: a mixture-of-experts model with
236 billion total parameters, of which 21 billion were active per token. It
introduced a new attention design aimed squarely at the KV cache:
**multi-head latent attention (MLA)**.

Recall the tradeoff from Chapter 6. Full multi-head attention keeps a separate
key and value for every head, which is expensive to cache. Multi-query and
grouped-query attention shrink the cache by **sharing** K and V across heads,
which costs some quality.

MLA took a different approach: **compression**. For each token, instead of
caching full keys and values for every head, cache a single small **latent
vector** (512 dimensions in DeepSeek-V2), produced by a learned down-projection.
At attention time, the per-head keys and values are reconstructed from the
latent by learned up-projections.

```
standard MHA cache per token:   2 × n_heads × head_dim   (e.g. 2 × 128 × 128 = 32,768 values)
MLA cache per token:            d_latent + d_rope         (512 + 64 = 576 values)
```

That's a reduction of more than 50× compared to full multi-head attention, and
DeepSeek reported MLA matched or exceeded standard attention's quality.

Two clever details made it work in practice:

- **Weight absorption.** Reconstructing full keys from the latent at every step
  would cost compute. But because everything is linear, the up-projection
  matrices can be mathematically folded into the query projection and the output
  projection ahead of time. At inference, attention can be computed directly
  against the compressed latents.
- **Decoupled RoPE.** Rotary embeddings break the weight-absorption trick,
  because the rotation depends on position and sits between the two matrices
  you'd want to merge. DeepSeek's fix was to carry position information in a small
  separate set of dimensions (64 per token) that get RoPE applied and are cached
  alongside the latent, while the compressed part stays position-free.

DeepSeek reported that, compared to its previous 67B dense model, DeepSeek-V2
cut the KV cache by **93.3%** and increased maximum generation throughput by
**5.76×**. It priced its API so aggressively that it set off a price war among
Chinese AI companies.

MLA was a sign that **architecture design was now being driven by inference
costs**. Model designers weren't just asking "what's the most accurate model?"
They were asking "what's the most accurate model *per byte of KV cache and per
byte of memory bandwidth*?"

## 3. DeepSeek-V3 and the $6 million question

On December 26, 2024, DeepSeek released **DeepSeek-V3**: **671 billion** total
parameters, **37 billion** active per token, trained on **14.8 trillion** tokens.
It performed comparably to the best closed models of the moment, like GPT-4o and
Claude 3.5 Sonnet, on many benchmarks, and its weights were open.

The technical report contained a number that would soon shake markets. The
official training run took **2.788 million H800 GPU-hours**. At an assumed
rental price of $2 per GPU-hour, that's about **$5.6 million**. The report
explicitly noted this figure covered only the final training run, not the
research, experiments, failed runs, or the cost of owning the cluster. But the
headline number was a small fraction of what frontier models were believed to
cost.

How did they do it? The report described a long list of efficiency techniques:

- **FP8 training.** Most large models trained in BF16. DeepSeek-V3 did most of
  its matrix multiplications in 8-bit floating point, with careful fine-grained
  scaling to keep precision, roughly doubling math throughput and halving memory
  for those operations.
- **Fine-grained MoE** with 256 routed experts per layer (8 active per token)
  plus a shared expert, and a new **auxiliary-loss-free load balancing**
  method to keep experts evenly used without hurting quality.
- **DualPipe**, a pipeline-parallel schedule that overlapped computation with
  communication to hide the H800's limited interconnect bandwidth.
- **Multi-token prediction (MTP)**: training the model to predict an extra future
  token as well, which improved training and could be reused at inference as a
  built-in draft for **speculative decoding**.
- Custom low-level kernels, including some hand-written in PTX (NVIDIA's
  assembly-like intermediate language) to control communication precisely.

## 4. Reasoning models

Meanwhile, a different shift was happening at OpenAI.

On **September 12, 2024**, OpenAI released a preview of **o1**, a model trained
to **think before answering**. Given a problem, o1 generated a long internal
**chain of thought**, sometimes thousands of tokens of exploring, checking, and
backtracking, before producing its final answer. The reasoning tokens were hidden
from users, but billed.

On hard math, competitive programming, and science questions, o1 was far better
than GPT-4o. OpenAI's announcement included a pair of plots that would define a
new era. One showed accuracy improving smoothly as **training compute** for
reinforcement learning increased. The other showed accuracy improving smoothly as
**test-time compute** increased: the more tokens the model was allowed to think
for, the better it did.

This was the chain-of-thought finding from 2022, turned into a trained
capability and a new scaling axis. Before, the way to a better model was a
bigger pretraining run. Now there was a second way: let the model **think
longer** at inference time. In December 2024 OpenAI announced **o3**, with
dramatic jumps on several hard benchmarks, reportedly at very high inference cost
for its most intensive settings.

How o1 was trained was not disclosed in detail. The broad idea was understood:
**reinforcement learning** on problems with checkable answers (math with known
solutions, code with tests), rewarding the model when its reasoning reached a
correct answer, so that it learned which kinds of thinking worked.

## 5. DeepSeek-R1

On **January 20, 2025**, DeepSeek released **DeepSeek-R1**, a reasoning model
built on DeepSeek-V3, with performance comparable to o1 on math, code, and
reasoning benchmarks. The weights were released under the **MIT license**, and
the accompanying paper explained exactly how it was trained.

The most striking result in the paper was **R1-Zero**. DeepSeek took the base V3
model and applied reinforcement learning **directly**, with no supervised
examples of reasoning at all. The rewards were simple and rule-based: was the
final answer correct, and was it in the right format? The RL algorithm was
**GRPO** (group relative policy optimization), which DeepSeek had introduced in
early 2024. It compared each answer to the others in a group of samples for the
same question, avoiding the need for a separate learned value model.

Under this pressure, the model's responses grew longer and longer as training
progressed. It learned, on its own, to check its work, try alternative
approaches, and revisit earlier steps. The paper highlighted an "aha moment" in
which the model, mid-solution, noted that it should re-evaluate a step, in
language that read like a person catching their own mistake. Nobody had shown
it examples of doing that. It emerged because it led to correct answers.

R1-Zero's outputs were sometimes hard to read, mixing languages. The final R1
used a small amount of curated "cold start" reasoning data before RL, plus
further rounds of training, to make it more readable and generally useful.
DeepSeek also **distilled** R1's reasoning into smaller open models (based on
Qwen and Llama), producing small reasoning models that ran on a single GPU.

### The market reaction

The DeepSeek app reached the top of the U.S. App Store. On **January 27, 2025**,
NVIDIA's stock fell about 17% in one day, erasing nearly $600 billion of market
value, at the time the largest single-day loss for any company in U.S. stock
market history. The fear was that if frontier models could be trained and served
this cheaply, perhaps the world didn't need as many GPUs as everyone had assumed.

The opposite view (often summarized by reference to the **Jevons paradox**, the
19th-century observation that more efficient coal engines led to *more* coal
use, not less) was that cheaper AI would mean vastly more AI usage. Reasoning
models in particular consumed far more inference tokens per question than older
models. Demand for inference compute kept rising.

### Open-sourcing the stack

In late February 2025, DeepSeek held an "Open Source Week," releasing a piece of
its infrastructure each day, including:

- **FlashMLA**: optimized decode kernels for MLA on Hopper GPUs,
- **DeepEP**: a communication library for expert-parallel MoE,
- **DeepGEMM**: FP8 matrix multiplication kernels,
- **DualPipe** and other parallelism and storage tools.

vLLM, SGLang, and other engines integrated these quickly. For the open-source
inference community, it was a gift: production-grade solutions to problems they
were actively working on.

## 6. What reasoning did to inference

Reasoning models changed the shape of inference workloads.

A chat model answering a question might generate 200–500 tokens. A reasoning
model on a hard problem might generate **5,000 to 50,000**. This meant:

- **Decode dominates.** Almost all of the cost is in generating tokens, one at a
  time, the memory-bound phase.
- **KV caches get huge.** A single 30,000-token reasoning trace in a big model
  can need many gigabytes of KV cache. Memory per request goes up, so batch sizes
  go down.
- **Latency matters differently.** Users wait for the model to finish thinking.
  Faster decode directly means faster answers.
- **Sampling many attempts helps.** Methods like generating many solutions and
  picking the most common answer (**self-consistency**) or using a verifier make
  shared-prefix caching and parallel sampling even more valuable.

Every technique from Chapters 8 and 9 became more important, and new ones
became necessary.

## 7. FlashAttention-3 and the Hopper era

NVIDIA's **H100** (Hopper architecture, 2022) was a very different chip from the
A100. It introduced new hardware features that older kernels didn't use:

- **WGMMA**: new tensor core instructions that operate on larger tiles,
  asynchronously, across a group of warps.
- **TMA** (Tensor Memory Accelerator): a hardware unit that copies tiles between
  global memory and shared memory asynchronously, freeing threads from address
  calculations.
- **FP8** tensor cores, with roughly twice the throughput of FP16.

FlashAttention-2 reached only about 35% of the H100's theoretical peak. In July
2024 **Jay Shah**, **Ganesh Bikshandi**, **Ying Zhang**, **Vijay Thakkar**,
**Pradeep Ramani**, and **Tri Dao** published ***FlashAttention-3***, which used
these features explicitly:

- **Warp specialization**: some warps only load data (producers), others only
  compute (consumers), running asynchronously with each other.
- **Ping-pong scheduling**: overlapping the softmax of one tile with the matrix
  multiply of another, so the slower exponential operations hide behind tensor
  core work.
- **FP8 support** with techniques to reduce quantization error.

It reached about 75% of the H100's peak in FP16 and approached 1.2 PFLOP/s in
FP8. The general lesson: **every new GPU generation requires new kernels** to
use it fully, and kernel writing for AI became one of the most valuable
specialized skills in computing.

The hardware kept moving. NVIDIA's **H200** (2024) added more and faster memory
(141 GB of HBM3e at about 4.8 TB/s), which directly helped memory-bound decode.
The **Blackwell** generation (B200, GB200, from late 2024 into 2025) added
**FP4** tensor cores, more memory, and **NVL72** racks connecting 72 GPUs with
high-bandwidth NVLink into what behaved like one giant GPU, aimed squarely at
serving huge MoE models. **AMD**'s MI300X (late 2023), with 192 GB of memory,
became a credible alternative, with vLLM and SGLang supporting it. Specialized
inference chips from companies like **Groq** and **Cerebras** competed on
extreme decode speed.

## 8. Splitting prefill from decode

Chapter 8 noted that prefill and decode are very different workloads: prefill is
compute-bound and bursty, decode is memory-bound and steady. Chunked prefill
mixed them carefully on the same GPU. A different idea emerged in 2024: put them
on **different GPUs** entirely.

This is **disaggregated serving**:

1. A request arrives and goes to a **prefill** worker, which processes the prompt
   and produces the KV cache.
2. The KV cache is **transferred** over a fast network to a **decode** worker.
3. The decode worker generates the response.

Each pool can be sized and configured for its job: prefill machines optimized for
compute, decode machines for memory bandwidth and capacity, with different
parallelism settings. Prefill bursts no longer interfere with decode latency.

Papers including **Splitwise** (Microsoft, 2024), **DistServe** (Peking
University and UC San Diego, OSDI 2024), and **Mooncake** (from Moonshot AI,
serving its Kimi chatbot, 2024) developed the idea. Mooncake built its whole
architecture around the KV cache as the central resource, with a distributed KV
cache store spanning GPU memory, CPU memory, and SSDs across the cluster.

By 2025 this was becoming production infrastructure: NVIDIA's **Dynamo**
(announced March 2025) and the open-source **llm-d** project (from Red Hat,
Google, IBM, and others, 2025) built orchestration layers for disaggregated,
cache-aware serving on top of engines like vLLM and SGLang.

The arc from Chapter 8 to here is worth noticing. The KV cache started as a
simple optimization. Then it became the main limit on batch size. Then it got
paged, shared, and prefix-cached. Now it's a **distributed data structure** moved
between machines, stored in tiers, and routed to. Much of the engineering of
modern LLM serving is really the engineering of the KV cache.

## 9. Longer contexts

Context windows exploded. GPT-3 had 2,048 tokens. Llama 2 had 4,096. By 2024,
128,000 tokens was common for open models, and Google's **Gemini 1.5** (February
2024) offered a million tokens, with research results up to ten million.

Several techniques made this possible.

**Stretching RoPE.** A model trained on 4,096 tokens has never seen rotation
angles beyond position 4,096, and it breaks down when positions go beyond that.
In June 2023, Meta researchers proposed **Position Interpolation**: squeeze the
positions of a long sequence into the trained range (dividing positions by a
factor), then briefly fine-tune. Around the same time, a community member posting
on Reddit as "bloc97" proposed **NTK-aware scaling**, which instead raised the
RoPE base so high-frequency dimensions were barely changed while low-frequency
ones were stretched. **YaRN** (August 2023, **Bowen Peng**, **Jeffrey
Quesnelle**, and colleagues) refined this further. Llama 3.1 shipped with its
own RoPE scaling scheme for 128K context. All of these are, at bottom, different
ways of adjusting the θᵢ frequencies from Chapter 7.

**Sparse and local attention.** Mistral 7B (September 2023) used **sliding
window attention**, where each layer attends only to the last 4,096 tokens, but
information can travel further through stacked layers. Later models like
Google's **Gemma 2** alternated between local sliding-window layers and global
full-attention layers, cutting the KV cache for the local layers.

**Distributed attention.** **Ring Attention** (2023) split a very long sequence
across many GPUs and passed blocks of keys and values around a ring, so the full
attention could be computed without any single GPU holding the whole context.

**KV cache compression.** Engines added **FP8 KV caches** (halving cache memory
for a small quality cost) and research explored keeping only the most important
tokens, or quantizing keys and values more aggressively.

## 10. Beyond attention?

Attention's KV cache grows linearly with context, and its compute grows
quadratically. Some researchers asked whether there was a better way.

In December 2023 **Albert Gu** (Carnegie Mellon) and **Tri Dao** (Princeton)
introduced **Mamba**, a **selective state space model**. Like an RNN, it carries a
fixed-size state through the sequence, so generation costs the same per token
regardless of context length, with no growing KV cache. Unlike older RNNs, it can
be trained efficiently in parallel, and its state updates are **input-dependent**
(selective), which lets it decide what to remember. **Mamba-2** (May 2024)
connected it more closely to attention.

Pure state space models generally lagged transformers on tasks requiring precise
recall of specific earlier information, which is exactly what a KV cache is good
at. So the practical result was mostly **hybrids**: AI21's **Jamba** (March
2024) and several later models interleaved a few attention layers with many Mamba
or other linear-attention layers, getting most of the quality with a much smaller
KV cache.

It's the RNN-versus-transformer tradeoff from Chapter 3, back again, now with
better tools on both sides. Whether future models will keep attention at the
center or move further toward fixed-size state remains one of the open
questions in the field.

## 11. The open-model ecosystem

By 2025 open-weight models had become remarkably capable. Meta's **Llama 3**
(April 2024, trained on about 15 trillion tokens, with a new 128K-token
vocabulary) and **Llama 3.1** (July 2024, including a 405B model) pushed open
models close to the frontier. Alibaba's **Qwen** series, Google's **Gemma**,
Microsoft's **Phi**, Mistral's models, and DeepSeek's models gave developers a
rich choice of sizes and licenses, and reasoning variants of open models
appeared rapidly after R1.

The inference engines evolved with them. vLLM rearchitected its core in early
2025 (a redesign it called V1) to reduce CPU overhead and simplify the scheduler,
since at high GPU speeds, Python bookkeeping between steps had become a real
bottleneck. SGLang pushed aggressive optimizations for huge MoE models like
DeepSeek-V3, including large-scale expert parallelism across many nodes. Engines
added **structured output** with fast grammar engines such as **XGrammar** (2024),
so models could be forced to produce valid JSON for tools and agents. **Tool use**
and **agents** (models calling functions, browsing, writing and running code in
loops) made serving workloads even more prefix-heavy and multi-turn, which made
prefix caching even more valuable. Protocols like Anthropic's **Model Context
Protocol** (November 2024) standardized how models connect to external tools.

Under all of it, the basic loop was unchanged: tokenize, prefill, decode one
token at a time, sample, detokenize, stream. Same as Shannon in 1948, with a lot
more machinery around it.

---

## Epilogue — The Long Road to Your Engine

Let's go back to the beginning.

In 1943, in a kitchen in Chicago, a runaway teenager and a neurologist wrote down
a neuron as a threshold on a weighted sum. In 1948, Shannon generated fake English
by predicting the next word from the ones before. In 1949, Hebb suggested that
learning lives in the strength of connections. In 1958, Rosenblatt built a machine
whose weights turned on little motors as it learned.

Then came seventy years of false starts, winters, and slow accumulation:
backpropagation, invented twice and ignored before it mattered; LSTMs; word
embeddings; GPUs built for video games; a dataset labeled by crowd workers; two
graphics cards in a bedroom; attention, invented to help translation look back
at the source sentence; the Transformer, invented to make translation train
faster; scaling laws; RoPE, from a blog post; RLHF; ChatGPT; and then, almost
overnight, a world that needed to run these models for hundreds of millions of
people.

That last part, running the models, is where you are. And here's what this
history suggests about it.

### The pieces you've built are the pieces history built

Look at forge's recent commit log: a KV cache, cache reset, a detokenizer,
streaming detokenization. Each of those is a real piece of the story:

| What you built | Where it comes from |
|---|---|
| Embedding lookup + LM head | Bengio's neural LM (2003) |
| Attention | Bahdanau (2014), Transformer (2017) |
| RoPE | Su et al. (2021) |
| RMSNorm, SwiGLU | Zhang & Sennrich (2019), Shazeer (2020) |
| KV cache | Every autoregressive transformer since 2017 |
| Cache reset between requests | Pre-2022 static serving |
| Tokenizer / streaming detokenizer | BPE (Sennrich 2016), byte-level BPE (GPT-2, 2019) |
| The generate loop | Shannon (1948) |

You haven't been learning random disconnected facts. You've been rebuilding,
in order, the same components the field built.

### The road ahead follows the same order

If you keep going, the natural sequence of next projects is the sequence history
took:

1. **Correctness first.** Greedy decoding that matches a reference
   implementation token for token. Every later optimization is checked against it.
2. **Measure.** Time to first token, time per output token, and your decode speed
   compared to the memory-bandwidth bound (Chapter 8).
3. **Batching.** Run several sequences at once with a static batch.
4. **Continuous batching.** Admit and retire sequences every iteration (Orca,
   2022).
5. **Paged KV cache.** Block pool and block tables (vLLM, 2023).
6. **Prefix caching.** Reuse blocks across requests (SGLang/vLLM, 2023–24).
7. **Chunked prefill.** A token budget per iteration (Sarathi, 2023).
8. **Quantization.** 8-bit, then 4-bit weights (2022–23).
9. **Speculative decoding.** Draft and verify (2022–24).
10. **Better kernels.** FlashAttention-style attention, fused ops, CUDA graphs.

Each step is something a small team, often a single PhD student, figured out in
the last few years. None of them requires knowing everything. Each one requires
understanding the one before it.

### On feeling lost

If you've felt that this field is hard, the history agrees with you. It took
brilliant people seventy years to get here, with plenty of wrong turns. The
people who invented the Transformer didn't know it would power chatbots. The
people who invented PagedAttention were students trying to save GPU money on a
demo. Even now, nobody fully understands *why* next-token prediction at scale
produces something that looks so much like understanding. That question, the one
Shannon's guessing game raised in 1951, is still open.

You don't need the whole picture to make progress. Nobody had it. Walter Pitts
didn't have it in 1943, and Woosuk Kwon didn't have it in 2023. What each of them
had was one problem, understood well enough to solve.

So pick the next box in the diagram, and build it.

---

## Forge Connection

**A final map of an inference engine, by year.**

```
1948  Shannon          generate loop: predict next symbol, append, repeat
1986  backprop         (how the weights were made; not needed at inference)
2003  Bengio           embedding table, softmax over vocabulary
2014  Bahdanau         attention
2015  ResNet           residual stream: h = h + f(h)
2016  Sennrich         BPE tokenizer
2017  Vaswani et al.   transformer block, causal mask, multi-head attention
2019  GPT-2            pre-norm, byte-level BPE (→ streaming detokenizer)
2019  Shazeer          multi-query attention (→ GQA 2023: smaller KV cache)
2019  Zhang & Sennrich RMSNorm
2020  Shazeer          SwiGLU MLP
2021  Su et al.        RoPE
2022  FlashAttention   IO-aware attention kernels
2022  Orca             continuous batching
2022  Leviathan et al. speculative decoding
2022  LLM.int8 / GPTQ  weight quantization
2023  vLLM             PagedAttention: paged KV cache, block tables
2023  SGLang           RadixAttention: prefix caching across requests
2023  Sarathi          chunked prefill
2024  DeepSeek-V2      MLA: compressed latent KV cache
2024  FlashAttention-3 Hopper-native kernels, FP8
2024  DistServe et al. disaggregated prefill/decode
2025  reasoning models decode-heavy workloads, huge KV caches
```

Forge sits somewhere around the 2017–2021 rows today. Every row below that is a
project waiting for you.

---

*End of the book.*

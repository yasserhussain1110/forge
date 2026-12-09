# Piece 16 — Experts and Thinkers

> *For years, models were designed for accuracy and engines served whatever came
> out. In 2024 that reversed: models began to be built for the engine, and new
> kinds of models leaned on inference harder than ever.*

## The piece

Two pieces from the same lab in the same year. **Experts**: **mixture-of-experts** models that read only
part of their weights per token, and **latent attention** that stores far less per token, both aimed at the
wall. **Thinkers**: **reasoning models** that generate thousands of tokens of thought, turning inference
compute into intelligence and making every engine piece matter more.

## A quant fund builds a lab

In 2015 **Liang Wenfeng** and fellow Zhejiang University engineers founded the hedge fund **High-Flyer**, which
built large GPU clusters (reportedly ~10,000 A100s before U.S. export controls). In 2023 Liang spun out
**DeepSeek**: young researchers, no product to sell, no outside investors, and, thanks to export controls, the
**H800**, an H100 with reduced chip-to-chip bandwidth. Constraint forced invention, and nearly every DeepSeek idea
was about doing more with fewer bytes.

## Experts

**Mixture of experts** (Piece 9) replaces each MLP with many experts and a **router** that sends each token to a
few. For inference, fewer weights touched per token means fewer bytes read. In December 2023 **Mistral** released
**Mixtral 8x7B** via a bare torrent link: ~**47B** total parameters, ~**13B** active per token, matching Llama 2 70B
and GPT-3.5 on many benchmarks at roughly 13B-model speed.

The catches: **every expert must be in memory** (you save bandwidth, not capacity); tokens in a batch hit different
experts, so engines need **grouped GEMM** kernels; popular experts become hot spots; and spreading experts across GPUs
(**expert parallelism**) means all-to-all token shuffles. At big batch sizes, tokens collectively touch most experts
each step, so bandwidth savings shrink while compute savings remain.

## Latent attention

In May 2024 **DeepSeek-V2** (236B total, 21B active) introduced **multi-head latent attention (MLA)**. Instead of
sharing K and V across heads (MQA/GQA), **compress** them: cache one small **latent vector** per token (512 dims),
and reconstruct per-head keys and values with learned up-projections.

```
full MHA:  2 × 128 heads × 128 dims = 32,768 values per token per layer
MLA:       512 + 64                 =    576
```

Over 50× smaller, with reported quality matching or beating standard attention. **Weight absorption** folds the
up-projections into the query and output projections, so attention runs directly on latents. **Decoupled RoPE**
keeps position in a separate 64-dim slice, because rotation blocks absorption. DeepSeek reported a **93.3%** smaller
cache and **5.76×** throughput versus its earlier 67B dense model, and priced its API low enough to start a price war.
Shazeer's lone 2019 inference tweak had become a design principle: the best model **per byte of cache and bandwidth**.

## DeepSeek-V3

On December 26, 2024, **DeepSeek-V3**: **671B** total, **37B** active, **14.8T** tokens, competitive with GPT-4o and
Claude 3.5 Sonnet on many benchmarks, open weights. The final run took **2.788 million H800 GPU-hours**, about **$5.6
million** at $2/hour; the report was explicit that this excluded research, failed runs, and the cluster itself. The
tricks: **FP8 training**; 256 fine-grained experts (8 active) plus a shared one, with **auxiliary-loss-free load
balancing**; **DualPipe** to hide slow interconnect; **multi-token prediction**, reusable as a speculative draft (Piece
15); and custom kernels partly in PTX.

## Thinkers

On **September 12, 2024**, OpenAI previewed **o1**, trained to **think before answering**, with hidden chains of thought
thousands of tokens long. It was far stronger on hard math, code, and science, and OpenAI showed accuracy rising smoothly
with both RL training compute and **test-time compute**: think longer, do better. Chain-of-thought (Piece 9) had become a
trained ability and a **new scaling axis**. **o3** followed in December.

On **January 20, 2025**, **DeepSeek-R1** matched o1 on many benchmarks, under the **MIT license**, with its training method
published. **R1-Zero** applied RL **directly** to the base model, with only rule-based rewards (correct answer, right format),
using **GRPO**, which compares each answer to others sampled for the same question instead of training a value model. Answers
grew longer as the model learned, unprompted, to check its work and backtrack, including an "aha moment" of self-correction
that read like a person catching a mistake. It's AlphaGo's move 37 in language. The final R1 added a little curated "cold
start" data for readability, and DeepSeek **distilled** it into small open models.

The app topped the U.S. App Store. On **January 27, 2025**, NVIDIA fell about 17%, nearly $600 billion, then the largest
one-day loss for any U.S. company. The counterargument was the **Jevons paradox**: cheaper AI means more AI, and reasoning
models burn far more tokens. Inference demand kept climbing. In February, DeepSeek's "Open Source Week" released **FlashMLA**,
**DeepEP**, **DeepGEMM**, and more, which vLLM and SGLang absorbed quickly.

## What thinking does to an engine

Reasoning answers run **5,000–50,000 tokens**, not a few hundred. **Decode dominates**, so every bandwidth saver matters more.
**KV caches swell**, shrinking batches unless compressed (MLA, FP8 KV) and paged. Users **wait on thinking**, so decode speed is
answer speed. And **many samples** per problem (self-consistency, verifiers) make prefix sharing and parallel sampling (Piece 14)
more valuable.

## Other roads

**Mamba** (Albert Gu and Tri Dao, December 2023) is a **selective state space model**: a fixed-size, input-dependent state like an
RNN, but trainable in parallel, with no growing cache. Pure versions lagged at precise recall, so **hybrids** like AI21's **Jamba**
(2024) mixed a few attention layers with many Mamba layers. The RNN-versus-attention table of Piece 6 is still being negotiated.

Meanwhile open models flourished (**Llama 3** and **3.1** up to 405B, **Qwen**, **Gemma**, **Phi**, Mistral, DeepSeek), and **agents**
and **tool use**, standardized by protocols like Anthropic's **Model Context Protocol** (November 2024), made traffic more multi-turn
and prefix-heavy. Under it all, Shannon's loop was unchanged.

## Where this piece fits

Here the two halves fuse. MoE and MLA are **model** pieces that exist for the **engine**'s wall. Reasoning is a **training** piece
(Piece 10's RL) whose effect is to move intelligence into **inference-time compute**. After 2024 you can't design a frontier model
without thinking about serving it, or build an engine without knowing what the next model will demand.

---

## Forge Connection

```python
def kv_bytes_per_token(c, b=2):
    if c.attn == "mla": return c.n_layers * (c.kv_lora_rank + c.qk_rope_dim) * b
    return 2 * c.n_layers * c.n_kv_heads * c.head_dim * b
```

For MoE, start with a readable loop over experts (route with softmax and top-k, then sum weighted expert outputs), matching the
reference's routing details exactly, before reaching for grouped GEMM. If you serve a reasoning model, test with tens of thousands of
output tokens and watch per-token decode time, KV memory per request, and preemptions.

## Worked Example: three ways to store a long thought

A reasoning model writes a 32,000-token chain of thought. How much KV cache does that one request need, under different attention designs?
(Illustrative configurations, BF16.)

| Design | Per token, per layer | Layers | Per token | 32K tokens |
|---|---|---|---|---|
| Full MHA, 32 heads × 128 dims | 2 × 32 × 128 × 2 B = 16 KB | 32 | 512 KB | **16 GB** |
| GQA, 8 KV heads × 128 dims | 2 × 8 × 128 × 2 B = 4 KB | 32 | 128 KB | **4 GB** |
| MLA, 512 latent + 64 RoPE dims | 576 × 2 B ≈ 1.1 KB | 61 | ~70 KB | **~2.2 GB** |

The MLA row uses DeepSeek-V3's 61 layers. Even with nearly twice the layers of the others and a vastly larger model, its cache per
token is about half GQA's and about a seventh of full MHA's. On an 80 GB GPU with 60 GB for cache, full MHA fits about 3 such reasoning
requests, GQA about 15, MLA about 27 (ignoring that DeepSeek-V3's weights need many GPUs). An FP8 cache halves each number again.

**MoE, counted.** DeepSeek-V3 has 671B parameters but uses 37B per token. In FP8 (1 byte per parameter), all experts need about 671 GB of
memory spread across GPUs, but a single token's forward pass reads only about 37 GB of them. At batch 1, that's the bandwidth cost of a
37B dense model with the knowledge of a 671B one. At large batches, different tokens choose different experts, and a step may touch most
of the 671 GB. Bandwidth savings shrink, but compute per token stays at about 2 × 37B operations.

**Reasoning, counted.** A chat answer of 300 tokens on an 8B model at 50 tokens per second (batched) takes 6 seconds. A 32,000-token
reasoning trace at the same rate takes over 10 minutes, and its cache grows the whole time, slowing every step for the rest of the batch.
Ask for 8 attempts and pick the majority answer, and you need 8 times the decode, but, with prefix sharing, the prompt is cached only once.
This is why every bandwidth-saving and memory-saving piece in this book matters more for reasoning models than for anything that came
before.

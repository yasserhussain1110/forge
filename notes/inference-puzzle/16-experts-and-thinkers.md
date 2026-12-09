# Piece 16 — Experts and Thinkers

> *For years, models were designed for accuracy and engines were built to serve
> whatever came out. In 2024 that reversed: model designers started building for
> the engine, and new kinds of models put more weight on inference than ever.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [■] 8 Position
 [■] 9 Scale      [■] 10 Manners  [■] 11 The Wall  [■] 12 Fewer Bytes
 [■] 13 Turns     [■] 14 Paging   [■] 15 Guessing  [■] 16 Experts
```

---

## The piece

This last piece before the finale is really two, cut from the same lab in the same
year.

**Experts**: models where each token uses only a fraction of the weights (**mixture of
experts**), and attention designs that store far less per token (**latent
attention**). These are model architectures, but they exist to beat the wall (Piece
11): read fewer bytes per token, store fewer bytes per token.

**Thinkers**: **reasoning models** that generate thousands of tokens of thought before
answering. They turn inference compute into a new way of making models smarter, and
they make every engine piece matter more.

Both arrived, in their most influential form, from a lab most of the world hadn't heard
of until January 2025.

## A quant fund builds a lab

In 2015 three engineers from Zhejiang University, led by **Liang Wenfeng**, founded a
quantitative hedge fund in Hangzhou called **High-Flyer**. Like Renaissance
Technologies (whose founders included the IBM translation researchers of Piece 9),
High-Flyer made its money applying machine learning to markets. To do that it built large
GPU clusters, reportedly including around 10,000 NVIDIA A100s acquired before U.S.
export controls restricted sales of top-end chips to China.

In 2023 Liang spun out an AI research lab called **DeepSeek**, funded by the fund, with the
stated goal of pursuing general intelligence. It hired mostly young researchers, many fresh
from Chinese universities. It had no product to sell and no outside investors to satisfy.
And because of export controls, it had to make do with less hardware than American labs,
particularly the **H800**, a version of the H100 with reduced chip-to-chip bandwidth built
for the Chinese market.

Constraint has a way of forcing invention. DeepSeek's papers over the next two years would be
among the most important in inference engineering, because nearly every idea in them was
about doing more with fewer bytes.

## Experts: reading only part of the model

Recall the **mixture of experts** from Piece 9: instead of one MLP per layer, many "expert"
MLPs, with a small **router** sending each token to just a few. Google's Switch Transformer
had used it in 2021 to reach a trillion parameters for training. For inference, MoE is a
direct attack on the wall: if each token only uses a fraction of the weights, each token only
needs to **read** a fraction of the weights.

In December 2023 **Mistral AI** released **Mixtral 8x7B** as open weights, by posting a magnet
link for a torrent on social media with no announcement text. Each layer had 8 expert MLPs; the
router sent each token to 2. Total parameters: about **47 billion**. Active per token: about
**13 billion**. It matched or beat Llama 2 70B and GPT-3.5 on many benchmarks while running at
roughly the speed of a 13B model.

MoE created new problems for engines:

- **All the experts must be in memory**, all 47B worth, even though each token uses a fraction.
  You save bandwidth, not capacity.
- **Tokens in a batch go to different experts**, so the MLP is no longer one big matmul but many
  smaller ones of uneven sizes. Engines need **grouped GEMM** kernels that run them efficiently
  together.
- **Load imbalance**: if the router sends most tokens to a few popular experts, those become a
  bottleneck while others idle.
- When experts are spread across GPUs, tokens have to be **shuffled between GPUs** to reach
  their experts and back (**expert parallelism**), an all-to-all communication pattern that
  stresses the interconnect.

There's a subtle interaction with batching, too. At batch size 1, an MoE model reads only the active
experts. At large batch sizes, the tokens collectively touch **most** of the experts every step, so
the bandwidth savings shrink, while the compute savings remain. MoE fits the wall differently depending
on load, like speculation (Piece 15).

## Latent attention: storing less per token

In May 2024 DeepSeek released **DeepSeek-V2**: an MoE with 236 billion total parameters, 21 billion
active per token. It introduced a new attention design aimed squarely at the KV cache: **multi-head
latent attention (MLA)**.

Recall the tradeoff from Pieces 7 and 11. Full multi-head attention caches a separate key and value for
every head. Multi-query and grouped-query attention shrink the cache by **sharing** K and V across heads,
at some cost in quality.

MLA took a different route: **compression**. For each token, instead of caching full keys and values for
every head, cache a single small **latent vector** (512 dimensions in DeepSeek-V2), produced by a learned
down-projection. At attention time, the per-head keys and values are reconstructed from the latent by
learned up-projections.

```
standard MHA cache per token:   2 × n_heads × head_dim   (e.g. 2 × 128 × 128 = 32,768 values)
MLA cache per token:            d_latent + d_rope         (512 + 64 = 576 values)
```

That's more than **50×** smaller than full multi-head attention, and DeepSeek reported MLA matched or
exceeded standard attention's quality.

Two clever details made it work in practice:

- **Weight absorption.** Reconstructing full keys from the latent every step would cost compute. But
  because everything is linear, the up-projection matrices can be folded into the query projection and the
  output projection ahead of time. At inference, attention can be computed directly against the compressed
  latents.
- **Decoupled RoPE.** Rotary embeddings (Piece 8) break the absorption trick, because the rotation depends on
  position and sits between the two matrices you'd want to merge. DeepSeek's fix: carry position in a small
  separate set of dimensions (64 per token) that get RoPE and are cached alongside the latent, while the
  compressed part stays position-free. Piece 8's clock, moved to its own little drawer.

DeepSeek reported that, compared to its previous 67B dense model, V2 cut the KV cache by **93.3%** and raised
maximum generation throughput **5.76×**. It priced its API so aggressively that it set off a price war among
Chinese AI companies.

MLA is the clearest sign of the reversal this piece is about. Shazeer's multi-query attention (Piece 7) had
been a lone inference-minded tweak in 2019. By 2024, **model design was being driven by inference cost**.
The question was no longer only "what's the most accurate model?" but "what's the most accurate model **per
byte of KV cache and per byte of memory bandwidth**?"

## DeepSeek-V3 and the $6 million question

On December 26, 2024, DeepSeek released **DeepSeek-V3**: **671 billion** total parameters, **37 billion**
active per token, trained on **14.8 trillion** tokens. It performed comparably to the best closed models of the
moment, like GPT-4o and Claude 3.5 Sonnet, on many benchmarks, and its weights were open.

The technical report contained a number that would soon shake markets. The official training run took **2.788
million H800 GPU-hours**. At an assumed rental price of $2 per GPU-hour, about **$5.6 million**. The report
explicitly said this covered only the final run, not the research, experiments, failed runs, or owning the
cluster. But the headline number was a small fraction of what frontier models were believed to cost.

The report described a long list of efficiency techniques:

- **FP8 training**: most matrix multiplications in 8-bit floating point, with fine-grained scaling to keep
  precision, roughly doubling math throughput and halving memory for those operations.
- **Fine-grained MoE** with 256 routed experts per layer (8 active per token) plus a shared expert, and a new
  **auxiliary-loss-free load balancing** method to keep experts evenly used without hurting quality.
- **DualPipe**, a pipeline-parallel schedule that overlapped computation with communication to hide the H800's
  limited interconnect.
- **Multi-token prediction (MTP)**: training the model to also predict an extra future token, which helped
  training and could be reused at inference as a built-in draft for speculative decoding (Piece 15).
- Custom low-level kernels, some written in PTX (NVIDIA's assembly-like intermediate language) to control
  communication precisely.

## Thinkers: spending inference to get smarter

Meanwhile, a different shift was happening at OpenAI.

On **September 12, 2024**, OpenAI released a preview of **o1**, a model trained to **think before answering**.
Given a problem, o1 generated a long internal **chain of thought** (Piece 9), sometimes thousands of tokens of
exploring, checking, and backtracking, before producing its final answer. The reasoning tokens were hidden from
users, but billed.

On hard math, competitive programming, and science questions, o1 was far better than GPT-4o. OpenAI's announcement
included a pair of plots that defined a new era. One showed accuracy improving smoothly as **training compute** for
reinforcement learning increased. The other showed accuracy improving smoothly as **test-time compute** increased:
the more tokens the model was allowed to think, the better it did.

That's the "let's think step by step" finding from 2022, turned into a trained capability and a **new scaling axis**.
Before, the way to a better model was a bigger pretraining run (Piece 9). Now there was a second way: let the model
**think longer at inference time**. In December 2024 OpenAI announced **o3**, with dramatic jumps on several hard
benchmarks, reportedly at very high inference cost for its most intensive settings.

How o1 was trained wasn't disclosed in detail. The broad idea was understood: **reinforcement learning** (Piece 10)
on problems with checkable answers (math with known solutions, code with tests), rewarding the model when its
reasoning reached a correct answer, so it learned which kinds of thinking worked.

### DeepSeek-R1

On **January 20, 2025**, DeepSeek released **DeepSeek-R1**, a reasoning model built on V3, comparable to o1 on math,
code, and reasoning benchmarks. The weights were released under the **MIT license**, and the paper explained exactly
how it was trained.

The most striking result was **R1-Zero**. DeepSeek took the base V3 model and applied reinforcement learning
**directly**, with no supervised examples of reasoning at all. The rewards were simple and rule-based: was the final
answer correct, and was it in the right format? The algorithm was **GRPO** (group relative policy optimization), which
DeepSeek had introduced in early 2024: it compares each answer to the others in a group of samples for the same question,
avoiding the need for a separate learned value model.

Under this pressure, the model's responses grew longer and longer as training went on. It learned, on its own, to check
its work, try alternative approaches, and revisit earlier steps. The paper highlighted an "aha moment" in which the model,
mid-solution, noted that it should re-evaluate a step, in language that read like a person catching their own mistake.
Nobody had shown it examples. It emerged because it led to correct answers. It's AlphaGo's move 37 (Piece 10), in
language: behavior nobody taught, discovered because it wins.

R1-Zero's outputs were sometimes hard to read, mixing languages. The final R1 used a small amount of curated "cold start"
reasoning data before RL, plus further training rounds, to make it readable and generally useful. DeepSeek also
**distilled** R1's reasoning into smaller open models (based on Qwen and Llama), producing small reasoning models that ran
on a single GPU.

### The market reaction

The DeepSeek app reached the top of the U.S. App Store. On **January 27, 2025**, NVIDIA's stock fell about 17% in one day,
erasing nearly $600 billion of market value, at the time the largest single-day loss for any company in U.S. stock market
history. The fear: if frontier models could be trained and served this cheaply, maybe the world didn't need as many GPUs.

The opposite view, often summarized by the **Jevons paradox** (the 19th-century observation that more efficient coal engines
led to *more* coal use, not less), was that cheaper AI would mean vastly more AI use. And reasoning models in particular
consumed far more inference tokens per question than older models. Demand for inference kept rising.

### The stack, opened

In late February 2025 DeepSeek held an "Open Source Week," releasing a piece of its infrastructure each day, including
**FlashMLA** (optimized decode kernels for MLA on Hopper GPUs), **DeepEP** (a communication library for expert-parallel MoE),
**DeepGEMM** (FP8 matrix-multiplication kernels), and **DualPipe** and other parallelism and storage tools. vLLM, SGLang, and
others integrated them quickly. For the open-source inference community it was a gift: production-grade solutions to problems
they were actively working on.

## What thinking does to an engine

Reasoning models changed the shape of inference workloads.

A chat model answering a question might generate 200–500 tokens. A reasoning model on a hard problem might generate **5,000 to
50,000**. That means:

- **Decode dominates.** Nearly all the cost is in the memory-bound phase (Piece 11), so every bandwidth-saving piece matters
  more: quantization, GQA and MLA, MoE, speculation.
- **KV caches get huge.** One 30,000-token reasoning trace in a big model can need many gigabytes of cache. Memory per request
  goes up, so batch sizes go down, unless the cache is compressed (MLA, FP8 KV caches) and managed tightly (paging, Piece 14).
- **Latency matters differently.** Users wait for the model to finish thinking, so faster decode directly means faster answers.
- **Sampling many attempts helps.** Methods like generating many solutions and taking the most common answer
  (**self-consistency**), or scoring candidates with a **verifier** model, make shared-prefix caching and parallel sampling
  (Piece 14) even more valuable: twenty attempts at one problem share one long prompt.

Every engine piece became more important, and new ones became necessary.

## Other roads

Not everyone thought the answer was a better KV cache. Some asked whether the cache was necessary at all.

In December 2023 **Albert Gu** (Carnegie Mellon) and **Tri Dao** (Princeton, of FlashAttention, Piece 12) introduced **Mamba**,
a **selective state space model**. Like an RNN (Piece 6), it carries a **fixed-size state** through the sequence, so generation
costs the same per token regardless of context length, with no growing cache. Unlike older RNNs, it trains efficiently in
parallel, and its state updates are **input-dependent** (selective), letting it decide what to remember. **Mamba-2** (May 2024)
connected it more closely to attention.

Pure state space models generally lagged transformers on tasks requiring precise recall of specific earlier information, which is
exactly what a KV cache is good at. So the practical result was mostly **hybrids**: AI21's **Jamba** (March 2024) and several
later models interleaved a few attention layers with many Mamba or other linear-attention layers, getting most of the quality with
a much smaller cache. It's the tradeoff table from Piece 6, renegotiated with better tools on both sides, and still open.

Engines also learned to store the cache more cheaply directly: **FP8 KV caches** halve cache memory for a small quality cost, and
research explored keeping only the most important tokens or quantizing keys and values more aggressively.

## The world the engine now serves

By 2025 open-weight models had become remarkably capable. Meta's **Llama 3** (April 2024, about 15 trillion training tokens, a
128K-token vocabulary) and **Llama 3.1** (July 2024, including a 405B model) pushed open models close to the frontier. Alibaba's
**Qwen** series, Google's **Gemma**, Microsoft's **Phi**, Mistral's models, and DeepSeek's gave developers a rich choice of sizes and
licenses, and reasoning variants of open models appeared rapidly after R1.

What people did with them changed too. **Tool use** and **agents** (models calling functions, browsing, writing and running code in
loops) made traffic even more multi-turn and prefix-heavy. Protocols like Anthropic's **Model Context Protocol** (November 2024)
standardized how models connect to external tools. Structured output (Piece 14) became essential, because agents need valid JSON.
SGLang pushed aggressive optimizations for huge MoE models like DeepSeek-V3, including large-scale expert parallelism across many
nodes. And disaggregated serving (Piece 13) moved from papers into production.

Under all of it, the basic loop was unchanged: tokenize, prefill, decode one token at a time, sample, detokenize, stream. Shannon's
loop, with an enormous machine built around it.

## Where this piece fits

Experts and thinkers are the pieces where the two halves of the puzzle, model and engine, finally fuse.

MoE and MLA are **model** pieces (they change the weights and the attention math of Piece 7) whose only reason to exist is the
**engine's** wall. Reasoning is a **training** piece (reinforcement learning, Piece 10) whose result is to move a model's
intelligence into **inference-time compute**, making every engine piece more valuable. After 2024, you can't design a frontier model
without thinking about how it will be served, and you can't build an engine without knowing what the next model will demand of it.

---

## Forge Connection

**Compute the cache for each attention type.**

```python
def kv_bytes_per_token(cfg, dtype_bytes=2):
    if cfg.attn == "mla":
        return cfg.n_layers * (cfg.kv_lora_rank + cfg.qk_rope_dim) * dtype_bytes
    return 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * dtype_bytes
```

Run it for a dense GQA model and an MLA model at 32K tokens, and the reason DeepSeek built MLA becomes obvious.

**MoE routing, in its simplest form.**

```python
def moe_mlp(x, router_w, experts, top_k=2):
    scores = torch.softmax(x @ router_w, dim=-1)           # [tokens, n_experts]
    topw, topi = scores.topk(top_k, dim=-1)
    topw = topw / topw.sum(-1, keepdim=True)              # renormalize (model-dependent!)
    out = torch.zeros_like(x)
    for e, expert in enumerate(experts):
        rows, slot = (topi == e).nonzero(as_tuple=True)    # which tokens chose expert e
        if rows.numel():
            out[rows] += topw[rows, slot, None] * expert(x[rows])
    return out
```

The loop over experts is the slow, readable version. Production engines replace it with a grouped GEMM. Routing details (softmax
before or after top-k, renormalization, shared experts, bias terms) vary by model; match the reference implementation exactly.

**Plan for long outputs.** If you serve a reasoning model, test with `max_tokens` in the tens of thousands. Watch three things as
the output grows: decode time per token (attention over a growing cache, Piece 12), KV memory per request (Piece 11), and whether
your scheduler starts preempting (Piece 13). These are the pressures every engine in this chapter was rebuilt around.

---

*Next: Piece 17 — The Picture on the Box. We follow the same request one more time, naming every piece as it passes, and then look
at where your own engine sits in the puzzle.*

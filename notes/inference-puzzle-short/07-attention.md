# Piece 7 — Attention

> *The central piece was cut in two stages: first as a patch to help translation
> look back at its source, and three years later as the whole machine.*

## The piece

```python
q, k, v = x @ Wq, x @ Wk, x @ Wv
weights = softmax(q @ k.T / sqrt(head_dim) + causal_mask)
out     = weights @ v
```

Every token produces a **query** (what am I looking for?), a **key** (what do I contain?), and a
**value** (what do I hand over?). Queries are compared with earlier tokens' keys; the scores become
weights; the output is a blend of values. It's where tokens talk to each other, and it's the reason the
engine half of the puzzle exists: the keys and values must be kept for every past token.

## Looking back

In September 2014 **Dzmitry Bahdanau**, visiting **Yoshua Bengio**'s Montreal lab, with **Kyunghyun
Cho**, fixed seq2seq's bottleneck. Keep the encoder's state for **every** source word. At each decoding
step, score how relevant each one is right now, softmax the scores into weights, and feed the weighted
average to the decoder. When writing "chat," the weights land on "cat." The model learned these
**alignments** by itself; drawn as heat maps, you could watch it reorder words between languages.
Bahdanau later said he was thinking of how human translators move their eyes back and forth.

In 2015 Minh-Thang Luong and colleagues showed a plain **dot product** worked well for the score, and dot
products are matrix multiplication, which GPUs love. In 2016 Google switched Translate to **GNMT**, an
8-layer LSTM encoder-decoder with attention, residual connections, and wordpieces, served on TPUs. The
problem ALPAC had declared hopeless was now handled by neural networks for hundreds of millions of people.
But recurrence still did the heavy lifting, one word at a time.

## What if it's all you need?

In 2016 **Jakob Uszkoreit** at Google proposed **self-attention**: let every word attend to every other word
in the same sentence, in parallel, and drop the LSTM. Colleagues (reportedly including his father, the
linguist Hans Uszkoreit) were skeptical. The motive was **speed**: an LSTM must process word 49 before word
50; self-attention is all matrix multiplications, done at once.

The paper had eight authors, listed in random order as equal contributors: **Ashish Vaswani** and **Niki
Parmar** (architecture and experiments), **Uszkoreit** (the core idea), **Noam Shazeer** (scaled dot-product
and multi-head attention, the position scheme, and a rewrite of the code that made results dramatically better),
**Llion Jones** (code, inference, visualizations), intern **Aidan Gomez** and **Łukasz Kaiser** (the
Tensor2Tensor library), and **Illia Polosukhin** (early versions). Uszkoreit liked the sound of "Transformer."
Jones supplied the Beatles-inspired title: ***"Attention Is All You Need"*** (June 2017).

## Inside the block

- **Scaled dot-product attention:** `softmax(QKᵀ/√d_k)V`. Dividing by √d_k keeps scores from growing with
  dimension and pushing the softmax into a near one-hot region with tiny gradients. Forget it in an engine and
  attention gets far too sharp.
- **Multi-head attention:** split into several heads, each learning its own relationship (a pronoun's referent,
  the previous word, a verb's subject), then concatenate and mix with `W_O`.
- **Feed-forward network**, residual connections, and layer norm around each sublayer.
- **The causal mask:** future positions get −∞ before the softmax, so a decoder can **train on whole sentences
  in parallel** while behaving as if it generates one token at a time. It's also why an engine can **prefill** a
  prompt in one pass.
- **Positional encodings**, because attention alone ignores order (Piece 8).

On WMT 2014 English–German, the big model scored **28.4 BLEU**, more than 2 points above the best previous
results, and trained in **3.5 days on 8 P100 GPUs** (the base model in 12 hours). It was a translation paper; it
didn't predict chatbots. Every one of the eight later left Google, founding or joining Cohere, Character.AI,
Adept and Essential AI, Inceptive, Sakana AI, NEAR, and OpenAI.

## The fork: GPT and BERT

**GPT** (June 2018; Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever) kept only the **decoder**: 12
layers, about **117M** parameters, trained on next-token prediction over ~7,000 unpublished books, then fine-tuned,
setting records on 9 of 12 tasks. ULMFiT and ELMo showed the same pretrain-then-fine-tune idea that year. GPT-1 is
the direct ancestor of the model in your engine.

**BERT** (October 2018; Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova) kept only the **encoder**,
with no causal mask, trained by hiding 15% of tokens and filling them in. BERT-Large (~340M) crushed benchmarks and
went into Google Search. For a couple of years encoders were the serious tool and decoders the cousin that wrote text,
until decoders got big enough to do everything by prompt (Piece 9). For an engine the difference is fundamental: an
encoder reads once and is done; a decoder runs the loop.

## Polishing the block

2019 brought Transformer-XL, XLNet, **RoBERTa** (training choices matter as much as architecture), **T5** and its C4
dataset, and Sparse Transformers. Four small changes landed in your engine:

- **Pre-norm** (GPT-2): `x = x + Attn(Norm(x))`, for stable deep training.
- **RMSNorm** (Zhang and Sennrich, 2019): divide by the root mean square; skip the mean.
- **SwiGLU** (Shazeer, 2020): a gated MLP with three matrices, whose paper jokingly credited its success to divine
  benevolence.
- **Multi-query attention** (Shazeer, November 2019): many query heads sharing **one** key/value head, because
  during generation the bottleneck is reading keys and values from memory. Almost nobody noticed. Its compromise
  form, **GQA**, became standard in 2023 (Piece 11). It's the first sign of model design shaped by inference cost.

## Where this piece fits

Attention consumes Piece 5's vectors, adds into Piece 6's residual stream, needs Piece 8's positions, and replaced
the RNN's fixed memory with per-token keys and values: the **KV cache**, which drives Pieces 11, 12, and 14. Its
causal mask splits serving into **prefill** and **decode**, two modes the scheduler (Piece 13) must juggle.

---

## Forge Connection

```python
def block(h, pos, cache):
    x = rms_norm(h, w1)                                # pre-norm, RMSNorm (2019)
    q, k, v = x @ Wq, x @ Wk, x @ Wv                   # 2017
    q, k = rope(q, pos), rope(k, pos)                  # 2021 (Piece 8)
    cache.append(k, v)                                 # Piece 11
    K, V = repeat_kv(cache.k, n_rep), repeat_kv(cache.v, n_rep)   # GQA
    h = h + (softmax(q @ K.T / sqrt(hd) + mask) @ V) @ Wo         # residual (2015)
    x = rms_norm(h, w2)
    return h + (silu(x @ Wg) * (x @ Wu)) @ Wd          # SwiGLU (2020)
```

Divide by `sqrt(head_dim)`, softmax in float32. Decode needs no mask; prefilling on top of a cache needs a
**rectangular** mask with the right offset. Check `num_key_value_heads`: store only the KV heads, not one per query
head.

## Worked Example: attention by hand

Take three tokens, "the cat sat", with tiny 2-dimensional queries, keys, and values (real heads use 64–128 dimensions). We compute
the output for the last token, "sat".

| Token | Key | Value |
|---|---|---|
| the | (1, 0) | (1, 0) |
| cat | (0, 2) | (0, 1) |
| sat | (1, 1) | (1, 1) |

The query for "sat" is **(0, 1)**: roughly, "I'm looking for a noun."

**Scores.** Dot the query with each key: the → 0×1 + 1×0 = **0**; cat → 0×0 + 1×2 = **2**; sat → 0×1 + 1×1 = **1**.

**Scale.** Divide by √2 ≈ 1.41: 0, 1.41, 0.71.

**Softmax.** e⁰ = 1, e¹·⁴¹ ≈ 4.1, e⁰·⁷¹ ≈ 2.0. The sum is 7.1, so the weights are **0.14, 0.58, 0.28**. "sat" pays most attention to
"cat."

**Blend values.** 0.14 × (1,0) + 0.58 × (0,1) + 0.28 × (1,1) = **(0.42, 0.86)**. That's the attention output for "sat": mostly "cat's"
information, a bit of its own, a little of "the."

**The causal mask.** When computing "cat"'s output, its query may only see "the" and "cat"; the score for "sat" is set to −∞, so its
weight is exactly 0. During prefill all three rows are computed at once with this mask. During decode, a new fourth token would compute
just one row, against the three cached keys and values plus its own.

**What the cache holds.** After this step, the engine has stored the keys and values for all three tokens. When token four arrives, it
computes only its own query, key, and value, and reuses the cached ones. Without the cache it would recompute "the", "cat", and "sat"
through every layer again, and with 300 tokens of answer that redundancy would grow quadratically.

**Heads and GQA.** A real layer does this in parallel for 32 query heads. With GQA and 8 KV heads, query heads 0–3 all use KV head 0,
heads 4–7 use KV head 1, and so on. The cache stores 8 sets of keys and values per token instead of 32.

**Why √d matters.** If our vectors had 128 dimensions with similar-sized entries, raw dot products would be roughly 8 times larger
(√128 ≈ 11 versus √2 ≈ 1.4), and the softmax would put nearly all weight on one token. Dividing by √d keeps the weights in a useful
range, at any head size.

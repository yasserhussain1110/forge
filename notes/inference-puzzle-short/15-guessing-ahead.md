# Piece 15 — Guessing Ahead

> *The loop says one token at a time. The wall says each token costs a full read of
> the model. This piece guesses several tokens cheaply, then checks them all in one read.*

## The piece

**Speculative decoding**:

```
draft:   propose k tokens cheaply         " the" " cat" " sat" " on"
verify:  one big-model pass over all k    ✓      ✓      ✓      ✗ → " in"
accept:  agreed prefix + 1 correction     4 tokens for 1 big pass
```

Because decode is memory-bound (Piece 11), the big model's pass costs nearly the same for one token or
five. The extra positions use arithmetic the GPU had idle anyway.

## An old trick from processors

CPUs reach branches before knowing which way they'll go. Rather than stall, they **predict**, run ahead
speculatively, and discard the work if wrong. Good predictors are usually right, so speculation is a big
win, and it's in essentially every modern processor. Language generation has the same shape. The hard part
was doing it for *sampling* without changing the answers.

## Draft and verify

In November 2022 **Yaniv Leviathan**, **Matan Kalman**, and **Yossi Matias** at Google posted *"Fast
Inference from Transformers via Speculative Decoding"*; in February 2023 a DeepMind team led by **Charlie Chen**
independently posted nearly the same method, **speculative sampling**.

1. A small **draft model** with the same tokenizer generates *k* tokens.
2. The big **target model** runs **once** over all *k*, like a tiny prefill, giving its probabilities at each
   position.
3. Accept drafted tokens in order; at the first rejection, substitute a corrected token from the big model and
   stop. If all are accepted, take a bonus token.

The acceptance rule, for draft probability *q(x)* and target probability *p(x)*: accept if *p ≥ q*; otherwise
accept with probability *p/q*; on rejection, resample from the leftover distribution `max(0, p − q)`. This
guarantees the output has **exactly** the big model's distribution. With greedy decoding, just accept while the
draft matches the target's argmax. It's a pure speedup, reported around **2–3×** on suitable tasks.

Speculation spends extra compute to save memory reads, a great trade at **small batch sizes** where arithmetic
idles. At **large batch sizes**, continuous batching (Piece 13) has already filled that arithmetic with other users'
tokens, so speculation can hurt throughput. Engines tune it to load.

## No draft model needed

- **Lookahead decoding** (LMSYS, November 2023) generated candidate n-grams from the model's own earlier iterations
  via **Jacobi iteration**, and verified them in parallel.
- **Medusa** (Tianle Cai and colleagues, January 2024) added extra **heads** predicting tokens further ahead,
  forming a **tree** of candidates verified in one pass with a **tree attention mask**.
- **EAGLE** (Yuhui Li and colleagues, January 2024) trained a one-layer head that predicts the big model's next
  **hidden features**, which proved far more accurate; it and its successors are among the strongest methods.
- **Prompt lookup** proposes whatever followed the latest tokens somewhere in the prompt. Nearly free, and great for
  editing, summarizing, and document Q&A.
- **Multi-token prediction**: DeepSeek-V3 (Piece 16) trained an extra prediction module that doubles as a built-in
  draft.

## Fitting it into the engine

Speculation touches many pieces at once:

- **KV cache (11, 14):** verification writes K/V for all drafted positions; rejected ones must be rolled back. With
  paging, that's just reducing the token count and freeing emptied blocks.
- **Scheduler (13):** a speculating request adds *k*+1 tokens to the budget.
- **Attention (7, 12):** verification is a small prefill on a cache (rectangular mask) or a tree (tree mask).
- **Positions (8):** drafts get consecutive positions; after rejection, restart from the right one.
- **Sampling (1):** both models' post-temperature distributions must be used consistently, or the exactness guarantee
  breaks.

## Where this piece fits

Every other engine piece accepts "one token per request per step" and makes steps cheaper or fuller. This one changes
the number of tokens per step. Its value depends on the wall (11), it competes with batching (13) for idle arithmetic,
paging (14) makes its rollbacks cheap, and in Piece 16 it gets built into the model itself.

---

## Forge Connection

Greedy verification: draft *k* tokens, run the target once over them, accept the prefix matching the target's argmax,
append the target's own next token, and truncate the cache to `len(seq) + accepted_drafts`. Correctness test: under
greedy decoding, output with speculation must be **identical** to output without it. Start with **prompt lookup**: no
second model, yet it exercises multi-token verification, rollback, and variable tokens per step. Log the **acceptance
rate**; near 1 token per pass means you're only adding overhead.

## Worked Example: is speculation worth it?

Let's estimate the speedup for Llama-3-8B at batch size 1 with a small draft model.

**Costs.** One target forward pass at batch 1 is memory-bound at about **5 ms** (Piece 11). Verifying 4 drafted tokens is still memory-bound
(5 tokens per weight read instead of 1), so it costs barely more, about **5.5 ms**. A draft model 10× smaller costs about **0.5 ms** per token,
so drafting 4 tokens costs about **2 ms**.

**Acceptance.** Suppose each drafted token matches the target's choice with probability 0.8, independently (a rough simplification). The
expected number of tokens produced per round, counting the correction or bonus token, is:

1 + 0.8 + 0.8² + 0.8³ + 0.8⁴ ≈ 1 + 0.8 + 0.64 + 0.51 + 0.41 = **3.36 tokens**

**Speedup.** One round costs 2 + 5.5 = 7.5 ms and yields 3.36 tokens: about **2.2 ms per token**, versus 5 ms without speculation. Roughly
**2.2×** faster.

**With worse drafts.** At acceptance 0.5: 1 + 0.5 + 0.25 + 0.125 + 0.0625 ≈ 1.94 tokens per 7.5 ms ≈ 3.9 ms per token, only about 1.3×
faster. At 0.3, it's about 1.43 tokens per 7.5 ms, **slower** than not speculating. Acceptance rate is everything.

**With prompt lookup.** Drafting costs nearly 0 ms. When editing code, acceptance can be very high for long copied stretches and near zero
elsewhere. Even at 0.5 average acceptance, 1.94 tokens per 5.5 ms ≈ 2.8 ms per token: about 1.8× faster, for free.

**At batch size 200.** The target step is no longer purely limited by weight reads; it's also reading 200 caches (Piece 11), and the
arithmetic is increasingly busy. Verifying 5 tokens per request means 1,000 tokens per step instead of 200, which costs substantially more
compute, and rejected tokens are wasted work that other users' tokens could have used. The same speculation that gave 2.2× at batch 1 might
give little or nothing here, or even reduce total throughput. That's why engines tune speculation to load.

**A greedy check, by hand.** Draft: " the cat sat on". Target's argmax after the prefix: " the", then " cat", then " sat", then " in". The
first three match; the fourth doesn't. Accept " the cat sat", append the target's " in", roll the cache back to drop the K/V written for
" on". Four tokens for one target pass, and the output is exactly what greedy decoding without speculation would have produced.

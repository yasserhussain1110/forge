# Piece 15 — Guessing Ahead

> *The loop says one token at a time. The wall says each token costs a full read
> of the model. This piece cheats on the first rule without breaking the second:
> guess several tokens cheaply, then check them all in one read.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [■] 8 Position
 [■] 9 Scale      [■] 10 Manners  [■] 11 The Wall  [■] 12 Fewer Bytes
 [■] 13 Turns     [■] 14 Paging   [■] 15 Guessing  [ ] 16 Experts
```

---

## The piece

This piece is **speculative decoding**. In an engine, it's an optional stage around the
forward pass:

```
draft:   propose k tokens cheaply            " the" " cat" " sat" " on"
verify:  run the big model ONCE on all k     ✓      ✓      ✓      ✗ → " in"
accept:  keep the agreed prefix + 1 fix      " the cat sat in"   (4 tokens, 1 big pass)
```

It goes after the oldest constraint in the puzzle, Shannon's loop (Piece 1): you can't
know token 300 until you have token 299. And it exploits the wall (Piece 11): because
decode is memory-bound, the big model's forward pass costs almost the same whether it
processes one token or five. The extra four positions use arithmetic the GPU had sitting
idle anyway.

## An old trick from processors

Computer architects met this problem decades ago. A processor running a program reaches
a branch ("if x > 0, go here, else go there") and doesn't yet know which way it'll go,
because x is still being computed. Waiting stalls the pipeline. So processors **guess**:
they predict the likely direction, run ahead speculatively, and if the guess was wrong,
throw away the speculative work and continue down the right path. Good branch predictors
are right the vast majority of the time, so speculation is a big net win. It's in
essentially every modern CPU.

The structure is the same in language generation. A cheap guess, run ahead, verify, and
discard what was wrong. What took a while was proving it could be done for *sampling*
without changing the answers.

## Draft and verify

In November 2022, **Yaniv Leviathan**, **Matan Kalman**, and **Yossi Matias** at Google
posted ***"Fast Inference from Transformers via Speculative Decoding."*** In February 2023 a
DeepMind team led by **Charlie Chen** independently posted a nearly identical method called
**speculative sampling**. (It's a common pattern in this book: a piece cut in two places at
once, because the shape of the hole was obvious to anyone who'd stared at the wall.)

The method:

1. A small, fast **draft model** (same tokenizer, much smaller, say 1B parameters for a 70B
   target) generates the next *k* tokens autoregressively, as usual. It's cheap because it's
   small.
2. The big **target model** runs **once** on all *k* drafted tokens in parallel, exactly like a
   tiny prefill (Piece 11), producing its own probabilities at each of the *k* positions plus
   one more.
3. Go through the drafted tokens in order and decide whether to **accept** each one, using the
   two models' probabilities. At the first rejection, replace that token with a correction
   sampled from the big model and stop. If all *k* are accepted, take a bonus token from the
   big model's final position for free.

### The acceptance rule

Here's the clever part. For a drafted token *x*, let *q(x)* be the draft model's probability
and *p(x)* the target model's:

- If *p(x) ≥ q(x)*, accept it.
- Otherwise, accept it with probability *p(x) / q(x)*.
- If rejected, sample a replacement from the "leftover" distribution, proportional to
  `max(0, p − q)`.

This rule guarantees that the final output has **exactly the same distribution** as if the big
model had generated every token itself. It's not an approximation. With greedy decoding it's even
simpler: accept drafted tokens as long as they match the big model's argmax.

So speculative decoding is a **pure speedup with no quality cost**. If the draft model agrees with
the big one most of the time (and for much text, like common phrases, code boilerplate, and
predictable continuations, a small model does), you get several tokens per big-model pass. The
papers reported speedups around **2–3×** on suitable tasks.

### When it helps, and when it doesn't

Speculation spends **extra compute** (verifying tokens that may be rejected, plus running the draft
model) to save **memory reads**. That's a great trade when the GPU's arithmetic is idle, which is
exactly the situation at **small batch sizes**, where decode is most memory-bound (Piece 11).

At **large batch sizes**, the picture changes. Continuous batching (Piece 13) has already filled the
idle arithmetic with other users' tokens. Now the wasted verification work competes with real work,
and speculation can make total throughput worse. So engines typically use speculation where latency
matters most and load is light, and turn it down when the GPU is busy. It's a piece that fits
differently depending on what's around it.

## No draft model needed

A separate draft model is a hassle: it has to share the tokenizer, it takes memory, and finding one
that's both fast and accurate isn't always possible. A string of methods got rid of it.

**Lookahead decoding** (LMSYS, November 2023, from the same group behind Vicuna and the Chatbot Arena)
generated candidate n-grams from the model's own previous iterations, using a technique based on
**Jacobi iteration** (a classical method for solving equations by repeatedly updating all unknowns in
parallel), and verified them in parallel.

**Medusa** (January 2024, **Tianle Cai** and colleagues) added a few extra **decoding heads** on top of
the base model's last hidden state, each trained to predict a token further ahead: one for the next
token, one for the one after, and so on. Combining each head's top guesses produces a **tree** of
candidate continuations, which is verified in one forward pass using a specially shaped **tree attention
mask** (each candidate attends only to its own ancestors, Piece 7).

**EAGLE** (January 2024, **Yuhui Li** and colleagues) trained a small, one-layer draft head that predicts
the base model's next **hidden features** rather than tokens directly, using the features the big model
had already computed. Predicting at the feature level turned out to be much more accurate, and EAGLE and
its successors became some of the most effective speculative methods.

**Prompt lookup** (n-gram speculation) is the cheapest of all. For tasks like editing code, summarizing,
or answering questions about a document, the output often copies spans of the input. So look for the last
few generated tokens somewhere in the prompt, and propose whatever followed them there. It's almost free,
and for copy-heavy tasks it works remarkably well.

**Multi-token prediction.** Some models are now trained to predict more than one future token. DeepSeek-V3
(Piece 16) included **multi-token prediction (MTP)** as a training objective, and the extra prediction
module can be reused at inference as a built-in draft. The model ships with its own speculator.

All the major engines added speculative decoding support, usually with several of these methods
available.

## Fitting it into the engine

Speculation touches several other pieces at once, which is what makes it tricky to implement well:

- **The KV cache (Pieces 11, 14).** The verification pass writes keys and values for all *k* drafted
  positions. When some are rejected, those cache entries must be discarded: the sequence's length rolls
  back. With a paged cache, rollback is cheap: just reduce the token count and free any block that's now
  empty. The draft model (if there is one) needs its own cache, and it must roll back too.
- **The scheduler (Piece 13).** A speculating request contributes *k*+1 tokens to the batch, not 1, so
  the token budget has to account for it. And the scheduler must decide, under load, how much to speculate.
- **Attention (Pieces 7, 12).** Verifying *k* tokens is a small prefill on top of an existing cache, which
  needs the rectangular causal mask, or, for tree-based methods, a tree mask.
- **Positions (Piece 8).** Drafted tokens get consecutive positions after the current length; after a
  rejection, the next round starts from the correct position, not from where the drafts went.
- **Sampling (Piece 1).** The acceptance rule needs the full probability distributions from both models,
  after temperature and top-p are applied, and has to use them consistently, or the "exact distribution"
  guarantee quietly breaks.

## Where this piece fits

Speculative decoding is the piece that loosens the sequential constraint of the loop without changing
what the loop produces. Every other engine piece accepts "one token per request per step" and makes each
step cheaper or more crowded. This one changes the number of tokens per step.

It's also a good example of how pieces in this puzzle interact. Its value depends on the wall (Piece 11):
it's only worthwhile because decode is memory-bound. It competes with batching (Piece 13) for the same idle
arithmetic. It's made cheap to roll back by paging (Piece 14). And, in Piece 16, it gets built into the
model itself.

---

## Forge Connection

**Greedy verification, the simplest version.** With temperature 0, the rule is: accept drafted tokens
while they match the target's argmax.

```python
def speculative_step(target, draft, seq, k=4):
    # 1. draft k tokens
    drafted = []
    for _ in range(k):
        drafted.append(int(draft.next_logits(seq + drafted).argmax()))

    # 2. verify all k in one target pass (a small prefill on top of the cache)
    logits = target.forward(drafted, positions=range(len(seq), len(seq) + k))
    # logits[i] predicts the token AFTER drafted[i]; the token after seq comes from the
    # previous step's last logits, kept as target.last_logits
    preds = [int(target.last_logits.argmax())] + [int(l.argmax()) for l in logits]

    # 3. accept the matching prefix, then take the target's own next token
    accepted = []
    for i, tok in enumerate(drafted):
        if tok != preds[i]:
            break
        accepted.append(tok)
    accepted.append(preds[len(accepted)])      # correction, or bonus if all matched

    # 4. roll back the cache to drop rejected drafts: keep seq + the accepted drafts.
    #    (the final correction/bonus token isn't in the cache yet; it's fed next step)
    target.cache.truncate(len(seq) + len(accepted) - 1)
    return accepted
```

(Details like exactly when `last_logits` is updated vary by implementation; the point is the shape:
draft, verify once, accept a prefix, roll back.)

**The correctness test is easy.** Under greedy decoding, the output with speculation must be
**identical** to the output without it. Any difference is a bug, almost always in positions, masks, or
cache rollback.

**Start with prompt lookup.** It needs no second model and no training, and it exercises every hard
part of the integration: multi-token verification, cache rollback, variable tokens per step. Once it
works, swapping in a draft model is mostly plumbing.

**Measure acceptance rate.** Log the average number of tokens accepted per verification pass. If it's
near 1, speculation is just adding overhead. Acceptance depends heavily on the task: high for code and
copying, lower for creative writing at high temperature.

---

*Next: Piece 16 — Experts and Thinkers. A hedge fund's AI lab compresses the KV cache by more than 50×,
trains a frontier model for a headline-grabbing price, teaches a model to reason through reinforcement
learning alone, and changes what inference engines have to do.*

# Piece 8 — Position

> *Attention is a machine for comparing tokens, and it has no idea what order
> they're in. The piece that fixes this is small, elegant, and responsible for
> some of the most frustrating bugs in any engine.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [■] 8 Position
 [ ] 9 Scale      [ ] 10 Manners  [ ] 11 The Wall  [ ] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

Look at the attention equation from Piece 7 again:

```
softmax(Q Kᵀ / √d) V
```

Nothing in it mentions position. If you shuffle the input tokens, each token gets
exactly the same attention output, just in a shuffled order. To attention alone, "dog
bites man" and "man bites dog" are the same bag of words.

An RNN (Piece 6) never had this problem, because it read tokens in order. When the
Transformer threw away recurrence for speed, it threw away order too, and had to put it
back some other way. This piece is the story of the ways people tried, and of the one
that won: **rotary position embedding**, or **RoPE**, a small function applied to the
queries and keys in every attention layer of most modern models.

## First attempt: add a signal

The original Transformer (2017) solved it by **adding** a position signal to each
token's embedding before the first layer. The signal was a fixed pattern of sines and
cosines at different frequencies:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Each pair of dimensions oscillates at its own rate, from very fast (the first pair,
which completes a cycle every few positions) to very slow (the last pair, which barely
moves across thousands of positions). Together they give every position a unique
fingerprint, like a clock where each hand moves at a different speed. The authors chose
sinusoids partly because the relationship between two positions can, in principle, be
expressed with linear operations, which might help the model reason about relative
position.

Remember the pieces: **pairs of dimensions**, **sines and cosines**, a base of
**10000**. They'll come back.

## Second attempt: learn it

GPT-1, GPT-2, and GPT-3, and BERT, used something simpler: **learned absolute position
embeddings**. Just add a second embedding table, indexed by position instead of token,
and let training figure out what each position's vector should be.

This worked, but it had two problems.

First, it encoded **absolute** position: "I am token 57." But what usually matters in
language is **relative** position: "that adjective was two words before me." A model
with absolute positions has to learn, separately at every location, that "two positions
back" means the same thing at position 57 as at position 1,057.

Second, it had a hard **ceiling**. A model trained with 2,048 position embeddings
simply has no vector for position 2,049. Context length was baked into the weights.

Both approaches also **mixed** position into the token's content, by adding it to the
embedding at the very bottom of the model. Every layer above had to untangle "what is
this token" from "where is this token."

## Third attempt: relative positions

Researchers proposed ways to make attention depend on **relative** distance directly. In
2018 **Peter Shaw**, **Jakob Uszkoreit**, and **Ashish Vaswani** (two of the Transformer
authors) added learned relative-position terms inside attention. **Transformer-XL** (2019)
refined the idea for long contexts. Google's **T5** (2019) added a learned bias to each
attention score based on the bucketed distance between the two tokens. In 2021 **Ofir
Press**, **Noah Smith**, and **Mike Lewis** proposed **ALiBi**, which simply subtracts a
penalty proportional to distance from each attention score, with no learned parameters
at all, and showed it handled sequences longer than those seen in training.

These worked, but many of them were complicated, added parameters, or didn't play nicely
with the fast attention kernels and caches that serving systems needed. The field wanted
something that was relative by construction, parameter-free, and cheap.

## A blog post in Shenzhen

In early 2021 a researcher named **Jianlin Su**, working at the Chinese company **Zhuiyi
Technology** in Shenzhen, was thinking about exactly this problem. He wrote up his ideas
first on his Chinese-language blog, *Scientific Spaces* (kexue.fm), and then, with
co-authors **Yu Lu**, **Shengfeng Pan**, **Ahmed Murtadha**, **Bo Wen**, and **Yunfeng
Liu**, in an April 2021 arXiv paper: ***"RoFormer: Enhanced Transformer with Rotary
Position Embedding."***

Su asked a precise question: is there a way to put position into the query and key
vectors so that their **dot product depends only on their content and the distance
between them**?

His answer was **rotation**.

### The idea

Take a query vector and split its dimensions into pairs. Treat each pair as a point on a
2D plane (or, equivalently, as a complex number). For a token at position *m*, **rotate**
each pair by an angle *m·θᵢ*, where each pair has its own frequency θᵢ:

```
θᵢ = 10000^(-2i/d)        # i = 0, 1, ..., d/2 - 1

[q'₂ᵢ  ]   [cos(m·θᵢ)  -sin(m·θᵢ)] [q₂ᵢ  ]
[q'₂ᵢ₊₁] = [sin(m·θᵢ)   cos(m·θᵢ)] [q₂ᵢ₊₁]
```

Do the same to the key at position *n*, rotating by *n·θᵢ*.

Now the key property. When you take the dot product of two rotated vectors, the
rotations combine: rotating one by *m·θ* and the other by *n·θ* affects their dot product
exactly as rotating by the **difference**, *(m − n)·θ*, would. The absolute positions
cancel out.

```
⟨ R(mθ)q , R(nθ)k ⟩ = ⟨ q , R((n−m)θ) k ⟩
```

The attention score between two tokens depends only on what they contain and **how far
apart they are**. Relative position, by construction, with no learned parameters.

### The clock

Look at the frequencies: they're the original Transformer's sinusoids, with the same base
of 10000. RoPE takes the 2017 position signal and, instead of *adding* it to the
embedding, uses it to *rotate* the queries and keys.

The intuition for a five-year-old (the request in our prologue): imagine every token in a
sentence is holding a clock with many hands. The first hand spins very fast, the last one
very slowly. Each token's hands are turned according to where it sits in the sentence. When
two tokens compare notes in attention, they don't care what time each clock shows. They only
notice how far apart the hands are. The fast hands tell them about nearby words; the slow
hands tell them about words far away.

### Why it won

RoPE had a list of properties that made it nearly ideal:

- It's **relative** by construction.
- It touches **only Q and K**, never V and never the residual stream, so position doesn't
  pollute the token's content.
- It's applied **inside every attention layer**, so every layer gets fresh position
  information.
- It has **no learned parameters**.
- It works with fast attention kernels and with the **KV cache**: a key is rotated once,
  by its own position, when it's computed, and stored that way forever.
- Attention between distant tokens tends to decay naturally.

Within months, an open-source group called **EleutherAI** (Piece 9) used it in **GPT-J-6B**
(June 2021). Google's **PaLM** (2022) used it. Then Meta's **LLaMA** (2023) used it, and
through LLaMA, nearly every open model that followed: Llama 2 and 3, Mistral, Qwen, Gemma,
DeepSeek, and on and on. A blog post by a researcher at a mid-sized Chinese AI company became
the position encoding for most of the world's language models.

## Stretching the clock

RoPE solved relative position. It didn't immediately solve **length**.

A model trained on sequences of 4,096 tokens has seen rotation angles only up to position
4,096. Beyond that, the slow hands of the clock reach angles the model never saw during
training, and attention breaks down. Context lengths kept climbing anyway: GPT-3 had 2,048
tokens; Llama 2 had 4,096; by 2024, 128,000 was common for open models, and Google's **Gemini
1.5** (February 2024) offered a million tokens, with research results up to ten million. Much
of that growth came from clever ways of stretching RoPE.

**Position Interpolation** (June 2023, **Shouyuan Chen** and colleagues at Meta): instead of
letting positions run past the trained range, **squeeze** them in. Divide every position by a
factor (say 4), so a 16,000-token sequence occupies the same angle range as 4,000. Then
fine-tune briefly. It worked surprisingly well.

**NTK-aware scaling** (mid-2023): a community member posting on Reddit as "bloc97" noticed that
interpolation squashes the fast hands along with the slow ones, blurring the model's sense of
nearby word order. The fix was to raise the RoPE **base** instead, which barely changes the
high-frequency (fast) dimensions while stretching the low-frequency (slow) ones. It worked even
without fine-tuning.

**YaRN** (August 2023, **Bowen Peng**, **Jeffrey Quesnelle**, and colleagues) refined this
further, treating different frequency bands differently and adjusting the attention temperature.

Meanwhile, model makers built longer contexts in from the start by changing the base. **Llama
3** uses `rope_theta = 500,000` instead of 10,000, which slows every hand of the clock so the
model can distinguish positions much farther apart. **Llama 3.1** added its own frequency-band
scaling scheme for 128K context.

All of these are, at bottom, different ways of choosing the θᵢ. Same clock, different gears.

### Other ways to go long

Not all long-context tricks are about position. **Mistral 7B** (September 2023) used **sliding
window attention**: each layer attends only to the last 4,096 tokens, but because layers stack,
information can still travel farther. Google's **Gemma 2** alternated local sliding-window
layers with global full-attention layers, saving cache memory on the local ones. **Ring
Attention** (2023) split very long sequences across many GPUs, passing blocks of keys and values
around a ring so no single GPU had to hold the whole context. And in Piece 16, DeepSeek's
attention design will have to separate RoPE out into its own small set of dimensions, because
rotation gets in the way of a compression trick.

## Where this piece fits

RoPE is a small piece that sits between the projections and the attention scores in every
layer:

```
x → [Wq, Wk, Wv] → q, k, v → [RoPE on q and k] → attention → ...
                                     │
                              positions from the
                              engine's bookkeeping
```

That last arrow is why it matters so much to an engine. RoPE needs each token's **absolute
position**, and the model has no way to know it on its own. The engine must supply it, for
every token in every request, every step. During prefill, positions run 0 to N−1. During
decode, the new token's position is the number of tokens already in its sequence's cache. In a
batch of 200 requests at different points in their conversations (Piece 13), each one has its
own position. And with prefix caching (Piece 14), a reused block's keys were rotated for
specific positions, so it can only be reused at the same positions.

Get the positions right and RoPE quietly works. Get them wrong and the model runs without any
error and produces text that slowly, or suddenly, falls apart.

---

## Forge Connection

**RoPE as most engines implement it** (the "split halves" convention used by Hugging Face's
Llama code):

```python
def rope_cache(head_dim, max_pos, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_pos).float(), inv_freq)   # [max_pos, head_dim/2]
    return angles.cos(), angles.sin()

def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(x, cos, sin, positions):
    # x: [num_tokens, n_heads, head_dim]; positions: [num_tokens] absolute positions
    c = torch.cat([cos[positions], cos[positions]], dim=-1)[:, None, :]
    s = torch.cat([sin[positions], sin[positions]], dim=-1)[:, None, :]
    return x * c + rotate_half(x) * s
```

Precompute the cos/sin tables once at startup, up to your maximum context length, in float32.

**The three classic RoPE bugs:**

1. **Wrong decode position.** The new token's position is `len(sequence) - 1` after appending,
   i.e. the number of tokens already cached. Passing `0` every step makes every token think it's
   first; output falls apart right after the first generated token.
2. **Wrong pairing convention.** The RoFormer paper pairs adjacent dimensions (0,1), (2,3)...
   Hugging Face Llama pairs dimension *i* with *i + d/2* (`rotate_half`). Checkpoints are
   converted with their Q and K weights permuted to match one convention. Mix them up and the
   model runs, produces plausible text, and is measurably worse. Compare against a reference.
3. **Wrong base or scaling.** Read `rope_theta` and `rope_scaling` from the config. Llama 3 is
   500,000, not 10,000, and Llama 3.1 adds `rope_type: "llama3"` frequency scaling. Ignoring these
   works fine on short prompts and breaks on long ones, which makes it easy to miss.

**Batched positions.** Once you batch several sequences (Piece 13), pass a `positions` tensor
with one entry per token, not a single offset. Each sequence is at its own position.

**Rotate before caching.** Apply RoPE to K **before** writing it into the KV cache, and never
rotate cached keys again. The cache holds already-positioned keys.

---

*Next: Piece 9 — Scale. A 1990 hedge-fund-bound translation team, a 2007 paper that already
used the phrase "large language models," physicists who found straight lines on log plots, and
a 70-billion-parameter model that proved everyone had been training wrong.*

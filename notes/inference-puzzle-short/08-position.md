# Piece 8 — Position

> *Attention can't tell "dog bites man" from "man bites dog." The piece that fixes
> this is small, elegant, and behind some of the most frustrating bugs in any engine.*

## The piece

Nothing in `softmax(QKᵀ/√d)V` mentions order. Shuffle the tokens and each gets the same output,
shuffled. An RNN read in order; the Transformer gave that up for speed and had to put order back.
Today most models do it with **rotary position embedding (RoPE)**, applied to queries and keys in every
attention layer.

## Three earlier attempts

**Add a signal (2017).** The original Transformer added fixed sines and cosines to each embedding:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```

Each dimension pair oscillates at its own rate, fast to slow, like a clock with many hands. Note the
**pairs**, the **sines and cosines**, and the base **10000**.

**Learn it.** GPT-1/2/3 and BERT learned a position embedding table. But that encodes **absolute**
position ("I am token 57") when language mostly cares about **relative** position ("two words back"), it
has a hard ceiling at the trained length, and like the sinusoids, it mixes position into content at the bottom
of the model.

**Relative schemes.** Shaw, Uszkoreit, and Vaswani (2018), Transformer-XL (2019), T5's distance-bucket biases
(2019), and **ALiBi** (Press, Smith, and Lewis, 2021, a simple distance penalty that extrapolated well) all made
attention depend on distance. Many were complicated or awkward for fast kernels and caches.

## A blog post in Shenzhen

In early 2021 **Jianlin Su**, at Zhuiyi Technology in Shenzhen, worked out an answer on his Chinese-language blog
*Scientific Spaces*, then in the April 2021 paper ***RoFormer*** with Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen,
and Yunfeng Liu. His question: can position go into the queries and keys so their dot product depends only on content
and **distance**?

His answer was **rotation**. Split a vector into pairs and treat each as a point on a plane. For a token at position
*m*, rotate pair *i* by angle *m·θᵢ*, with θᵢ = 10000^(−2i/d). Do the same to the key at position *n*. When you take
their dot product, the rotations combine into one by **(m − n)·θ**. Absolute positions cancel; only distance remains.

```
⟨ R(mθ)q , R(nθ)k ⟩ = ⟨ q , R((n−m)θ) k ⟩
```

The frequencies are the 2017 sinusoids. RoPE uses them to **rotate** instead of **add**.

For a five-year-old: every word holds a clock with many hands, the first spinning fast and the last very slowly, set
by where the word sits. When two words compare notes, they ignore the time on each clock and notice only how far apart
the hands are. Fast hands tell about nearby words; slow hands about distant ones.

Why it won: relative by construction, applied **only to Q and K** (content in V and the residual stream stays clean),
fresh in every layer, **no parameters**, compatible with fast kernels and with caching (a key is rotated once and
stored). **GPT-J** (EleutherAI, June 2021) adopted it, then **PaLM**, then **LLaMA**, and through LLaMA nearly every open
model. A blog post became the position system of most of the world's language models.

## Stretching the clock

A model trained on 4,096 tokens has never seen larger angles; push past that and attention breaks down. Yet contexts grew
from 2,048 (GPT-3) to 4,096 (Llama 2) to 128K for open models by 2024, and to a million in Google's **Gemini 1.5**.

- **Position Interpolation** (Meta, June 2023): squeeze positions into the trained range, then fine-tune briefly.
- **NTK-aware scaling** (a Reddit user, "bloc97," 2023): raise the base instead, barely changing the fast hands while
  stretching the slow ones.
- **YaRN** (Peng, Quesnelle, and colleagues, August 2023): treat frequency bands differently.
- **Llama 3** sets `rope_theta = 500,000`; **Llama 3.1** adds its own band scaling for 128K.

All are ways of choosing the θᵢ: same clock, different gears. Other long-context tools include **sliding-window
attention** (Mistral 7B), alternating local/global layers (**Gemma 2**), and **Ring Attention** across GPUs. In Piece 16,
DeepSeek moves RoPE into its own small set of dimensions because rotation blocks a compression trick.

## Where this piece fits

RoPE sits between the Q/K projections and the attention scores, and it needs each token's **absolute position**, which
only the engine knows. Prefill: positions 0..N−1. Decode: the number of tokens already cached. A batch of 200 requests:
200 different positions. Prefix caching: reused keys were rotated for specific positions. Get them right and RoPE quietly
works. Get them wrong and the model runs without errors and falls apart.

---

## Forge Connection

```python
inv_freq = 1.0 / (base ** (torch.arange(0, hd, 2).float() / hd))
angles = torch.outer(torch.arange(max_pos).float(), inv_freq)
cos, sin = angles.cos(), angles.sin()

def rotate_half(x):
    a, b = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    return torch.cat((-b, a), -1)

def apply_rope(x, positions):            # x: [tokens, heads, hd]
    c = torch.cat([cos[positions]] * 2, -1)[:, None]
    s = torch.cat([sin[positions]] * 2, -1)[:, None]
    return x * c + rotate_half(x) * s
```

The three classic bugs: **decode position** (must be the cache length, not 0), **pairing convention** (adjacent
pairs vs. Hugging Face's split halves, which must match how the checkpoint was converted), and **base/scaling**
(read `rope_theta` and `rope_scaling`; failures show only on long prompts). Rotate K **before** caching, and pass one
position per token when batching.

## Worked Example: RoPE on one pair of dimensions

Take a single dimension pair with frequency θ = 0.5 radians per position (a fairly fast hand of the clock). A query vector's pair is
**q = (1, 0)** and a key's pair is **k = (1, 0)**: identical content.

**Rotate by position.** A token at position m is rotated by angle m × 0.5.
- Query at position 5: angle 2.5 rad → q' = (cos 2.5, sin 2.5) ≈ (−0.80, 0.60).
- Key at position 3: angle 1.5 rad → k' = (cos 1.5, sin 1.5) ≈ (0.07, 1.00).

**Dot product.** q' · k' ≈ −0.80 × 0.07 + 0.60 × 1.00 ≈ **0.54**. That's cos(2.5 − 1.5) = cos(1.0) ≈ 0.54. It depends only on the
**distance**, 2 positions.

**Shift both.** Query at position 105, key at 103. Angles 52.5 and 51.5 rad. The dot product is cos(52.5 − 51.5) = cos(1.0) ≈ **0.54**
again. Same distance, same score, anywhere in the sequence. That's the relative-position property, with no learned parameters.

**Many hands.** A real head of dimension 128 has 64 pairs with θᵢ = 10000^(−2i/128), from θ₀ = 1 (a full turn every ~6 positions) down to
θ₆₃ ≈ 0.00012 (a full turn every ~50,000 positions). Nearby tokens are distinguished by the fast pairs; distant ones by the slow pairs.

**Why the base changes things.** With base 500,000 (Llama 3), the slowest pair has θ ≈ 0.0000023, a full turn every ~2.6 million
positions, so even tokens 100,000 apart still have distinguishable angles on the slow hands.

**The decode bug, shown.** Suppose your engine forgets to advance positions and rotates every generated token as position 0. The first
generated token is fine. The second, also at "position 0," looks to attention like it's the same distance from the prompt tokens as the
first one, and like it sits at distance zero from the first generated token. Each new token's sense of order collapses, and the text
degrades quickly. Under greedy decoding you'll usually see it within the first few tokens: the output starts plausibly, then repeats or
derails.

**The pairing bug, shown.** If the checkpoint expects pairs (0, 64), (1, 65), ... (split halves) and you rotate (0, 1), (2, 3), ...
(adjacent), every rotation mixes the wrong dimensions. Nothing crashes. The model just behaves as if position information were scrambled,
which shows up as noticeably worse text than the reference implementation produces.

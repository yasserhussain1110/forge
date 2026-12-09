# Piece 9 — Scale

> *Why is your model 8 billion parameters, not 8 million or 8 trillion? Because of a
> thirty-year argument about data versus cleverness, settled by straight lines on a
> log plot, and then bent by the cost of inference.*

## The piece

```json
{ "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32,
  "num_key_value_heads": 8, "intermediate_size": 14336, "vocab_size": 128256 }
```

These config numbers, plus how many tokens the model was trained on, decide how hard it is to serve:
weight memory, time per token, KV cache size, GPU count.

## Data beats cleverness

At IBM in the 1970s and 80s, **Fred Jelinek**'s team beat rule-based speech recognition with
probability: hidden Markov models plus Shannon-style **n-grams**. He's credited with the line *every time I
fire a linguist, the speech recognizer's performance goes up* (he reportedly called it a joke). Around 1990
IBM's **Candide** (Peter Brown, the Della Pietra brothers, Robert Mercer) learned French-to-English
translation from millions of sentences of Canadian parliamentary records, with no grammar rules at all. Brown
and Mercer then left for the hedge fund **Renaissance Technologies**.

Google brought web-scale data: **MapReduce** (2004), Google Translate on statistical methods (2006), and a
2007 paper titled ***"Large Language Models in Machine Translation"*** (Brants et al.), about n-gram models
trained on **two trillion tokens**, which found a crude smoothing method nicknamed **"Stupid Backoff"** worked
about as well as clever ones. In 2009 Halevy, Norvig, and Pereira's essay ***"The Unreasonable Effectiveness of
Data"*** told the field to follow the data. IBM's **Watson** (2011 *Jeopardy!*) was perhaps the last showcase
of the hand-built pipeline approach.

In 2019 **Rich Sutton** summarized seventy years in ***"The Bitter Lesson"***: general methods that scale with
compute, like search and learning, beat methods built on human knowledge in the long run.

N-gram counts couldn't keep turning data into capability. Transformers could.

## OpenAI bets on size

**OpenAI** was founded in December 2015 as a nonprofit (backers included Sam Altman, Elon Musk, Greg Brockman,
and Ilya Sutskever). On February 14, 2019, it announced **GPT-2**: **1.5B** parameters, 48 layers, 1,024-token
context, trained on **WebText** (about 40 GB from ~8 million pages linked from Reddit posts with at least 3
karma). Untrained for any task, it did tasks **zero-shot** from prompts. Its showcase sample continued a prompt
about English-speaking unicorns in the Andes with a coherent multi-paragraph news story (the best of ten tries).

OpenAI withheld the full model over misuse fears and released it in stages through November 2019, kicking off a
lasting debate about responsible release. It created a **capped-profit** company, and Microsoft invested **$1
billion**.

## Straight lines

In January 2020 OpenAI's **Jared Kaplan** (a physicist) and **Sam McCandlish** published ***"Scaling Laws for
Neural Language Models."*** Across hundreds of models, loss fell as a **power law** in parameters, data, and
compute, straight lines on log-log plots over six orders of magnitude, with no wall in sight. Architecture
details mattered little. You could now forecast a model's quality before spending millions.

**GPT-3** (May 2020, ~31 authors led by Tom Brown): **175B** parameters, 96 layers, width 12,288, 2,048 context,
~300B tokens, ~3 × 10²³ FLOPs. Its headline was **in-context learning**: show a few examples in the prompt
("sea otter => loutre de mer ... cheese =>") and it continues the pattern, an ability that grew with scale. It
shipped as an **API** (June 2020), paid per token: the first frontier model served as a service.

## Scale spreads

**EleutherAI**, a Discord group, built **The Pile** (825 GB) and open models: GPT-Neo, **GPT-J-6B** (first big
model with RoPE), GPT-NeoX-20B. **Codex** powered **GitHub Copilot** (2021). **DALL-E**, **CLIP**, and then
**Stable Diffusion** (2022) brought scale to images. In 2021 senior OpenAI researchers including Dario and Daniela
Amodei founded **Anthropic**. Labs raced: Gopher (280B), Megatron-Turing NLG (530B), **PaLM** (540B, with SwiGLU,
RoPE, multi-query attention), OPT-175B (with a candid training logbook), BLOOM (176B, from a thousand-person
collaboration). Google's **Switch Transformer** reached a trillion parameters with **mixture of experts** (Piece
16).

Researchers documented **emergent abilities** that seemed to appear suddenly with scale (a claim later debated).
And **chain-of-thought** prompting (Jason Wei et al., January 2022), plus "Let's think step by step" (Kojima et al.),
showed models reason better when they write their reasoning out: more tokens, more computation. Remember that for
Piece 16.

## Everyone was training wrong

In March 2022 DeepMind (Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, and colleagues) redid the scaling
experiments and found size and data should grow **together**, about **20 tokens per parameter**. GPT-3 had seen
under 2. **Chinchilla**, 70B parameters on 1.4T tokens with Gopher's compute, beat Gopher, GPT-3, and MT-NLG.

Here's the inference twist. A quarter of the parameters means roughly a quarter the cost to **serve**, forever. And
since a popular model is trained once but served billions of times, it pays to go further: train a **smaller** model
on **far more** data. LLaMA did (Piece 11). Llama 3's 8B model saw about 15 trillion tokens, nearly 2,000 per
parameter. (Mensch co-founded **Mistral AI** on that logic.) The size of the model in your engine was chosen, partly,
by people thinking about the same costs you are.

## Where this piece fits

Scale sets the dimensions of every other piece: bytes read per token (Piece 11), KV bytes per token, GPUs needed
(Piece 4). In-context learning and chain-of-thought make prompts and answers long. And GPT-3's API turned serving into
a business, waiting for the product (Piece 10) that would turn it into an emergency.

---

## Forge Connection

```python
attn = d*(nq*hd) + 2*d*(nkv*hd) + (nq*hd)*d
mlp  = 3*d*ff
total = L*(attn + mlp + 2*d) + V*d*(1 if tied else 2) + d     # Llama-3-8B ≈ 8.0e9
```

`total × bytes_per_param` is what decode reads per step. Few-shot prompts are just long, **repeated** prefills,
which is why prefix caching (Piece 14) matters. Inference cost depends on parameters and context length, not on how
long the model trained, so a heavily trained small model is the best deal you can serve.

## Worked Example: sizing three models

Let's compare three models through the numbers that matter for serving, all in BF16 (2 bytes per parameter).

| | GPT-3 (2020) | Chinchilla (2022) | Llama-3-8B (2024) |
|---|---|---|---|
| Parameters | 175 B | 70 B | 8 B |
| Training tokens | 300 B | 1.4 T | ~15 T |
| Tokens per parameter | ~1.7 | ~20 | ~1,900 |
| Weight memory | 350 GB | 140 GB | 16 GB |
| H100s just to hold weights | 5+ | 2+ | 1 |
| Min decode time per token (one H100's bandwidth) | — (multi-GPU) | — (multi-GPU) | ~4.8 ms |

**Reading the table.**
- GPT-3 needs more memory than any single GPU has just for its weights, so serving it requires tensor parallelism (Piece 4) across
  several GPUs, plus room for the KV cache. Every generated token means reading 350 GB from memory, split across those GPUs.
- Chinchilla is less than half GPT-3's size yet better, because it saw about five times more data. Serving it costs well under half
  as much per token.
- Llama-3-8B fits on one GPU with room to spare, and per token it reads about 1/22 of GPT-3's weights. It was trained on fifty times
  GPT-3's data, which is why it's useful at all.

**Training cost, roughly.** Training compute is about 6 × parameters × tokens. GPT-3: 6 × 175e9 × 300e9 ≈ 3.2 × 10²³. Llama-3-8B: 6 ×
8e9 × 15e12 ≈ 7.2 × 10²³, more than GPT-3, spent on a model 22 times smaller. The lab paid more once to make every token cheaper forever.

**Inference cost, roughly.** Each generated token costs about 2 × parameters in operations. Serving a billion tokens costs about 2 ×
8e9 × 1e9 = 1.6 × 10¹⁹ operations for Llama-3-8B, versus 3.5 × 10²⁰ for GPT-3. A popular model generates far more than a billion tokens
a day, so within days or weeks, the lifetime inference bill passes the one-time training bill. That arithmetic is why "train smaller,
longer" won.

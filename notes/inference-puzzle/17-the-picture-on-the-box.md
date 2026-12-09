# Piece 17 — The Picture on the Box

> *We started by looking at the picture on the lid. Now that every piece is on
> the table, let's put them together, and see that the picture was made of
> eighty years of people who never saw it.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [■] 8 Position
 [■] 9 Scale      [■] 10 Manners  [■] 11 The Wall  [■] 12 Fewer Bytes
 [■] 13 Turns     [■] 14 Paging   [■] 15 Guessing  [■] 16 Experts
```

---

## One request, again

Let's follow the request from the prologue one more time. This time, at every step,
we'll name the piece and the people whose work it is.

> **Explain RoPE like I'm five.**

**The front door.** The request arrives as JSON in the API format that OpenAI made
standard when it turned GPT-3 into a service in 2020 (Piece 9). The engine renders the
conversation through the model's **chat template**, the formatting the model learned
during instruction tuning and RLHF (Piece 10), a descendant of the work of Christiano,
Leike, Ouyang, and the InstructGPT team. ELIZA used templates too, in 1966, to fake
understanding (Piece 1). This template just tells the model who's speaking.

**Words become numbers.** A **byte-level BPE tokenizer** (Piece 5) chops the text into
token IDs, using a compression trick Philip Gage published in 1994, adapted by Sennrich,
Haddow, and Birch in 2016, and taken to bytes by GPT-2 in 2019.

**Waiting in line.** The **scheduler** (Piece 13) picks up the request between two forward
passes. It's doing what Fernando Corbató's CTSS did in 1961 and what John McCarthy proposed
in 1959: letting many users share one machine by taking turns. Its turns are single tokens,
the idea of Gyeong-In Yu, Joo Seong Jeong, Byung-Gon Chun, and the Orca team.

**Has anyone said this before?** The engine hashes the prompt block by block and finds the
system prompt already in its **prefix cache** (Piece 14), the idea that Lianmin Zheng, Ying
Sheng, and the SGLang team built a radix tree around in 2023.

**Finding memory.** The **block manager** (Piece 14) hands out free KV blocks and records them
in a block table: virtual memory, from Tom Kilburn's Atlas in Manchester, 1962, applied to a
neural network's cache by Woosuk Kwon, Zhuohan Li, Ion Stoica, and the vLLM team in 2023.

**Prefill.** The uncached part of the prompt runs through the model all at once, possible
because of the **causal mask** of the 2017 Transformer (Piece 7). Each token ID is looked up in
an **embedding table** (Piece 5), Yoshua Bengio's 2003 idea that meaning can be a location,
made famous by Mikolov's word2vec. The vectors pass through dozens of **transformer blocks**:

- normalized by **RMSNorm** (Zhang and Sennrich, 2019; Piece 7),
- projected into **queries, keys, and values** (Vaswani, Shazeer, Parmar, Uszkoreit, Jones,
  Gomez, Kaiser, Polosukhin, 2017; Piece 7),
- **rotated by position** (Jianlin Su and colleagues, 2021, first on a blog in Shenzhen; Piece
  8),
- with keys and values shared across groups of heads (**GQA**: Shazeer 2019, Ainslie 2023;
  Pieces 7 and 11),
- compared in **attention** (Bahdanau, Cho, and Bengio, 2014, inspired by translators' eyes
  moving back and forth; Piece 7),
- computed by a kernel that never writes the score matrix to slow memory (**FlashAttention**:
  Tri Dao and colleagues, 2022, using Milakov and Gimelshein's online softmax; Piece 12),
- with the new keys and values written into scattered cache blocks (Piece 14),
- **added** back to the residual stream (He, Zhang, Ren, and Sun's ResNet, 2015, echoing
  Hochreiter and Schmidhuber's LSTM, 1997; Piece 6),
- and passed through a **SwiGLU MLP** (Shazeer, 2020; Piece 7), three layers of
  Rosenblatt's perceptrons (1958; Piece 2) with a smooth activation descended from the
  sigmoids of 1986 (Piece 3).

All of it multiplies by **weights** (Piece 2), connection strengths in the sense Donald Hebb
described in 1949, as McCulloch and Pitts first formalized them in a Chicago kitchen in 1943.
Those weights were found by **gradient descent** (Widrow and Hoff, 1960) and
**backpropagation** (Linnainmaa 1970, Werbos 1974, Rumelhart, Hinton, and Williams 1986;
Piece 3), optimized with **Adam** (Kingma and Ba, 2014), on trillions of tokens because of
**scaling laws** and **Chinchilla** (Kaplan, McCandlish, Hoffmann, and colleagues; Piece 9),
and in a size chosen partly to be cheap to serve.

It all runs on a **GPU** (Piece 4), designed to draw video games, made programmable by CUDA in
2007 on Jensen Huang's bet, and proven for neural networks by Alex Krizhevsky's two GTX 580s in
2012, on a dataset Fei-Fei Li built with tens of thousands of crowd workers.

**The first token.** The last position's vector is multiplied by the **LM head** (Piece 5) to get
a score for every token. A **sampler** with temperature and **nucleus sampling** (Holtzman and
colleagues, 2019; Piece 1) picks " Imagine". A **streaming detokenizer** (Piece 5) holds it until
its bytes form complete characters, and sends it. The first word appears.

**Decode.** Now the loop: one token at a time, each attending to the cache, each requiring a read
of every weight. This is Claude Shannon's loop from 1948 (Piece 1), and it hits **the wall** (Piece
11): the GPU computes far faster than it reads. To climb the wall, the scheduler packs our request
with a hundred others into each pass (Piece 13), so every byte read serves a hundred users. Maybe a
draft head guesses the next few tokens and the big model checks them at once (**speculative
decoding**: Leviathan, Kalman, Matias, Chen, and colleagues, 2022–23; Piece 15). Maybe the model is a
**mixture of experts** and reads only some of its weights per token, or caches compressed **latent**
keys and values (DeepSeek, 2024; Piece 16).

**Done.** The model emits its **end-of-turn token**, learned during instruction tuning (Piece 10). The
scheduler retires the request the same step (Orca's iteration-level scheduling). Its blocks return to
the pool, or stay in the prefix cache, with reference counts and an eviction policy straight out of an
operating-systems textbook (Piece 14). On the very next step, someone else's request takes its place.

The person reads: *Imagine every word in a sentence is holding a little clock...*

Every word of that answer passed through the work of a few hundred people, spread across eighty years,
most of whom were solving a different problem.

## How the pieces lock together

Here's the puzzle assembled, with the connections that hold it together:

```
                      THE MODEL                                  THE ENGINE
  ┌──────────────────────────────────────────┐   ┌──────────────────────────────────────────┐
  │                                          │   │                                          │
  │  1 Loop ◄─────────── 10 Manners          │   │  11 The Wall  (decode is memory-bound)   │
  │   │  (predict, append, repeat)           │   │     │                                    │
  │   ▼                                      │   │     ├──► 12 Fewer Bytes (kernels)        │
  │  5 Words ──► 7 Attention ◄── 8 Position  │   │     ├──► 13 Turns (batching, scheduler)  │
  │   │              │                       │   │     │        │                           │
  │   │              ▼                       │   │     │        ▼                           │
  │   │       6 Memory (residual, KV) ───────┼───┼──►  │    14 Paging (KV blocks, prefixes)  │
  │   │                                      │   │     ├──► 15 Guessing (speculation)       │
  │   ▼                                      │   │     └──► 16 Experts (MoE, MLA)           │
  │  2 Weights ◄── 3 Learning ◄── 9 Scale    │   │                                          │
  │                                          │   │                                          │
  └──────────────────┬───────────────────────┘   └───────────────────┬──────────────────────┘
                     │                                               │
                     └──────────────────► 4 Engine Room (GPU) ◄──────┘
```

A few of the connections are worth calling out, because they're the ones that make the puzzle a
puzzle rather than a list.

**Attention created the engine's central problem.** When the Transformer replaced the RNN's
fixed-size memory with per-token keys and values (Pieces 6 and 7), it bought perfect recall and fast
training at the price of a **cache that grows with every token**. That one decision is why Pieces 11,
12, 14, and much of 16 exist.

**The loop and the GPU are mismatched.** Shannon's loop is sequential (Piece 1). The GPU is parallel and
starved for bandwidth (Piece 4). Every engine piece is a way of reconciling them: run many loops at once
(13), make each loop step read less (12, 16), or make each step produce more than one token (15).

**Scale set the dimensions, and inference set the scale.** Scaling laws said bigger is better (Piece 9).
Chinchilla said train with more data. Then inference economics said: train smaller models on far more data,
because they'll be served billions of times. The size of the model in your engine is a compromise between
the model pieces and the engine pieces.

**The scheduler and the memory had to be redesigned together.** Continuous batching (13) without paging
(14) wastes memory; paging without continuous batching doesn't have much to do. They're two halves of one
piece, cut a year apart, in Seoul and Berkeley.

**The model learned to serve the engine.** Multi-query attention (2019), grouped-query attention (2023),
latent attention (2024), mixture of experts, multi-token prediction: model architectures increasingly exist
to make inference cheap. By the end of the story, the two halves of the puzzle are no longer separate.

## Patterns in the pieces

Step back from the individual pieces and a few patterns repeat throughout the story.

**Pieces were cut for other puzzles.** Gradient descent was for cancelling echoes on phone lines. The GPU was
for video games. Attention was for translation; the Transformer, for training translation faster. Virtual
memory was for 1960s mainframes. Byte pair encoding was for file compression. Speculative execution was for
CPUs. Almost nobody in this book was trying to build what we ended up with. The pieces fit anyway, because they
were all solving versions of the same underlying problems: how to learn from data, how to compute in parallel,
and how to manage scarce memory.

**Ideas arrive before their moment.** Backpropagation was discovered at least three times before 1986 made it
matter. Bengio's neural language model (2003) waited a decade for GPUs. Shazeer's multi-query attention (2019)
waited four years for the serving crisis that made it essential. The perceptron waited sixty years. When you read
an old paper that seems to have had the idea first, this is usually why: the idea was ready and the rest of the
puzzle wasn't.

**Data and compute beat cleverness, and then cleverness comes back.** The symbolic AI of Piece 2, hand-written
knowledge, lost to learned weights. The statistics of Piece 9 beat linguistics. Sutton's bitter lesson says general
methods that scale with compute win. But the engine half of the puzzle is all cleverness: PagedAttention,
FlashAttention, continuous batching, and speculative decoding are clever ideas about how to use the compute well.
The bitter lesson applies to what the model knows. It doesn't apply to the engineering of running it.

**Systems ideas come back.** Time-sharing (1961) became continuous batching. Virtual memory (1962) became
PagedAttention. Copy-on-write and LRU eviction became KV sharing and prefix caching. Speculative execution became
speculative decoding. Specialized hardware losing to general hardware (the Lisp machines) is a question still being
asked of AI chips. If you know operating systems and computer architecture, you already know half the engine.

**Count the bytes.** From the wall (Piece 11) to FlashAttention (Piece 12) to MLA (Piece 16), the deepest lesson of
the engine half is that moving data costs more than computing on it. It's the single most useful instinct for anyone
building an engine.

## Where forge sits in the puzzle

Look at forge's recent commit log: a KV cache, cache reset, a detokenizer, streaming detokenization. Each of those
is a real piece of this puzzle:

| What you built | Piece | Where it comes from |
|---|---|---|
| The generate loop | 1 | Shannon (1948) |
| Loading the weights | 2 | Hebb (1949), McCulloch–Pitts (1943) |
| Embedding lookup + LM head | 5 | Bengio's neural LM (2003) |
| Attention | 7 | Bahdanau (2014), Transformer (2017) |
| RoPE | 8 | Su et al. (2021) |
| RMSNorm, SwiGLU | 7 | Zhang & Sennrich (2019), Shazeer (2020) |
| Residual stream | 6 | ResNet (2015), LSTM (1997) |
| KV cache | 6, 11 | Every autoregressive transformer since 2017 |
| Cache reset between requests | 11 | Pre-2022 static serving |
| Tokenizer / streaming detokenizer | 5 | BPE (Sennrich 2016), byte-level BPE (GPT-2, 2019) |

You haven't been learning random, disconnected facts. You've been placing pieces, and they're the same pieces the field
placed, roughly in the same order. In puzzle terms, forge has most of the model half assembled and the first edge of the
engine half in place.

### The pieces still on the table

The remaining pieces, in a good order to build them, which is also roughly the order history built them:

1. **Correctness first.** Greedy decoding that matches a reference implementation token for token (Piece 1). Every later
   piece is checked against it.
2. **Measure.** Time to first token, time per output token, and decode speed compared to the memory-bandwidth bound (Pieces
   10 and 11).
3. **Batching.** Several sequences at once with a static batch (Piece 11).
4. **Continuous batching.** Admit and retire sequences every iteration (Piece 13; Orca, 2022).
5. **Paged KV cache.** Block pool and block tables (Piece 14; vLLM, 2023).
6. **Prefix caching.** Reuse blocks across requests (Piece 14; SGLang/vLLM, 2023–24).
7. **Chunked prefill.** A token budget per iteration (Piece 13; Sarathi, 2023).
8. **Quantization.** 8-bit, then 4-bit weights (Piece 11; 2022–23).
9. **Speculative decoding.** Draft and verify, starting with prompt lookup (Piece 15; 2022–24).
10. **Better kernels.** FlashAttention-style attention, fused ops, CUDA graphs (Piece 12).

Each step is something a small team, often a single PhD student, figured out in the last few years. None of them requires
knowing everything. Each one requires understanding the piece next to it.

## On feeling lost

If you've felt that this field is hard, the history agrees with you. It took brilliant people eighty years to assemble this
puzzle, with two winters and plenty of wrong turns. Walter Pitts was a runaway teenager reading in a library. Frank Rosenblatt
died thinking his idea had failed. Hinton, LeCun, and Bengio spent a decade being told they were working on a dead end. The people
who invented the Transformer didn't know it would power chatbots. The people who invented PagedAttention were students trying to
save GPU money on a demo.

Nobody ever had the whole picture. Even now, nobody fully understands *why* next-token prediction at scale produces something
that behaves so much like understanding. That question, the one Shannon's guessing game raised in 1951, is still open.

What each of these people had was one piece, understood well enough to cut it into the right shape. That's all you need too.

So look at the table, pick up the next piece, and fit it.

---

## Forge Connection

**The whole puzzle, by date.**

```
1943  McCulloch & Pitts  the neuron as computation                         Piece 2
1948  Shannon            generate loop: predict next symbol, append        Piece 1
1949  Hebb               knowledge lives in connection weights             Piece 2
1958  Rosenblatt         learned weights; the dot product                  Piece 2
1960  Widrow & Hoff      gradient descent                                  Piece 3
1961  Corbató (CTSS)     time-sharing          → continuous batching       Piece 13
1962  Kilburn (Atlas)    virtual memory/paging → PagedAttention            Piece 14
1986  Rumelhart et al.   backprop (how the weights were made)              Piece 3
1997  Hochreiter & S.    LSTM: additive memory path                        Piece 6
2003  Bengio             embedding table, softmax over vocabulary          Piece 5
2007  NVIDIA             CUDA                                              Piece 4
2012  Krizhevsky et al.  AlexNet on GPUs                                   Piece 4
2013  Mikolov et al.     word2vec                                          Piece 5
2014  Bahdanau et al.    attention                                         Piece 7
2015  He et al.          residual stream: h = h + f(h)                     Piece 6
2016  Sennrich et al.    BPE tokenizer                                     Piece 5
2017  Vaswani et al.     transformer block, causal mask, multi-head        Piece 7
2019  GPT-2              pre-norm, byte-level BPE (→ streaming detok)      Pieces 5, 7
2019  Shazeer            multi-query attention (→ GQA 2023)                Pieces 7, 11
2019  Zhang & Sennrich   RMSNorm                                           Piece 7
2019  Holtzman et al.    nucleus sampling                                  Piece 1
2020  Shazeer            SwiGLU MLP                                        Piece 7
2020  Kaplan et al.      scaling laws                                      Piece 9
2021  Su et al.          RoPE                                              Piece 8
2022  Hoffmann et al.    Chinchilla                                        Piece 9
2022  Ouyang et al.      InstructGPT / RLHF                                Piece 10
2022  Dao et al.         FlashAttention                                    Piece 12
2022  Yu et al. (Orca)   continuous batching                               Piece 13
2022  Leviathan et al.   speculative decoding                              Piece 15
2022  Dettmers; Frantar  LLM.int8, GPTQ weight quantization                Piece 11
2023  Gerganov           llama.cpp                                         Piece 11
2023  Kwon et al.        PagedAttention / vLLM                             Piece 14
2023  Zheng et al.       RadixAttention / SGLang                           Piece 14
2023  Agrawal et al.     chunked prefill                                   Piece 13
2024  DeepSeek-V2        MLA: compressed latent KV cache                   Piece 16
2024  Shah, Dao et al.   FlashAttention-3                                  Piece 12
2024  DistServe et al.   disaggregated prefill/decode                      Piece 13
2025  DeepSeek-R1, o1    reasoning: decode-heavy workloads                 Piece 16
```

Forge sits somewhere around the 2017–2021 rows today, with its KV cache work reaching into 2022. Every row below that is a piece
waiting on the table.

---

*End of the book.*

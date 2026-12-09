# Piece 17 — The Picture on the Box

> *Every piece is on the table. Let's put them together, and see that the picture
> was made by eighty years of people who never saw it.*

## One request, again

> **Explain RoPE like I'm five.**

**The front door.** JSON in the API format OpenAI made standard with GPT-3 (Piece 9), rendered through a
**chat template** learned in instruction tuning (Piece 10). ELIZA used templates in 1966 to fake
understanding (Piece 1); this one just says who's speaking.

**Words become numbers.** A **byte-level BPE tokenizer** (Piece 5): Gage's 1994 compression trick, adapted by
Sennrich, Haddow, and Birch in 2016, taken to bytes by GPT-2.

**Waiting in line.** The **scheduler** (Piece 13) does what McCarthy proposed in 1959 and Corbató built in 1961,
time-sharing, with single tokens as turns, as Orca's team showed in 2022.

**Has anyone said this before?** The **prefix cache** (Piece 14) finds the system prompt already computed, thanks to
SGLang's radix tree and vLLM's block hashing.

**Finding memory.** The **block manager** (Piece 14): Kilburn's Atlas virtual memory (1962), applied by Kwon, Li,
Stoica, and the vLLM team (2023).

**Prefill.** Possible in one pass because of the 2017 **causal mask** (Piece 7). Tokens become vectors in Bengio's
**embedding table** (2003; Piece 5). Then dozens of blocks: **RMSNorm** (2019), **queries, keys, values** (the eight
authors of 2017), **RoPE** (Jianlin Su, 2021; Piece 8), **GQA** (Shazeer 2019, Ainslie 2023), **attention** (Bahdanau,
Cho, Bengio, 2014) computed by **FlashAttention** (Tri Dao, 2022; Piece 12), keys and values written to scattered
blocks, **added** to the residual stream (ResNet 2015, echoing the LSTM of 1997; Piece 6), and a **SwiGLU MLP** (2020)
built from Rosenblatt's perceptrons (1958).

The **weights** (Piece 2) are connection strengths in Hebb's 1949 sense, formalized by McCulloch and Pitts in a Chicago
kitchen in 1943. They were found by **gradient descent** (Widrow and Hoff, 1960) and **backprop** (Linnainmaa, Werbos,
Rumelhart, Hinton, Williams; Piece 3) on trillions of tokens, sized by **scaling laws** and **Chinchilla** (Piece 9), and
partly chosen to be cheap to serve. It all runs on a **GPU** (Piece 4), built for games, made programmable by CUDA, proven
by Krizhevsky's two cards on Fei-Fei Li's ImageNet.

**The first token.** The **LM head** scores every token, a **nucleus sampler** (Holtzman, 2019) picks " Imagine", and a
**streaming detokenizer** waits for complete characters before sending it (Pieces 1, 5).

**Decode.** Shannon's 1948 loop (Piece 1), one token at a time, against **the wall** (Piece 11). The scheduler packs our
request with a hundred others so each byte read serves a hundred people. Maybe a draft guesses ahead (**speculative
decoding**; Piece 15). Maybe the model reads only some experts or caches compressed **latents** (DeepSeek; Piece 16).

**Done.** An **end-of-turn token** learned in RLHF (Piece 10). The request leaves the batch that same step; its blocks return
to the pool or stay cached, managed with reference counts and LRU eviction straight from an OS textbook (Piece 14).

The answer begins: *Imagine every word in a sentence is holding a little clock...*

## How the pieces lock together

```
               THE MODEL                                    THE ENGINE
  1 Loop ◄──── 10 Manners                     11 The Wall (decode is memory-bound)
   │                                              ├──► 12 Fewer Bytes
   ▼                                              ├──► 13 Turns ──► 14 Paging
  5 Words ──► 7 Attention ◄── 8 Position          ├──► 15 Guessing
                 │                                └──► 16 Experts
                 ▼
          6 Memory (residual, KV) ───────────────► 11, 12, 14
  2 Weights ◄── 3 Learning ◄── 9 Scale
                     \                          /
                      ──────► 4 Engine Room ◄───
```

- **Attention created the engine's central problem.** Swapping the RNN's fixed state for per-token keys and values bought
  perfect recall and fast training at the price of a **cache that grows with every token**. That one decision is why Pieces
  11, 12, 14, and much of 16 exist.
- **The loop and the GPU are mismatched.** Sequential steps on parallel, bandwidth-starved hardware. Every engine piece runs
  more loops at once (13), reads less per step (12, 16), or gets more tokens per step (15).
- **Inference set the scale.** Scaling laws said bigger; Chinchilla said more data; serving economics said smaller models on
  far more data.
- **Scheduler and memory are one piece cut twice**, in Seoul (2022) and Berkeley (2023).
- **Models learned to serve the engine**: MQA, GQA, MLA, MoE, multi-token prediction.

## Patterns

**Pieces were cut for other puzzles.** Gradient descent for phone lines, GPUs for games, attention for translation, virtual
memory for mainframes, BPE for compression, speculation for CPUs. They fit because they solved versions of the same problems:
learning from data, computing in parallel, managing scarce memory.

**Ideas arrive before their moment.** Backprop was found three times before 1986. Bengio's 2003 model waited for GPUs. Multi-query
attention waited four years for the serving crisis.

**Data beats cleverness, then cleverness comes back.** The bitter lesson governs what the model knows. The engine is all
cleverness about using compute well.

**Systems ideas return.** Time-sharing became continuous batching; virtual memory became PagedAttention; copy-on-write and LRU
became KV sharing and prefix caching; speculative execution became speculative decoding. If you know operating systems, you know
half the engine.

**Count the bytes.** From the wall to FlashAttention to MLA, moving data costs more than computing on it.

## Where forge sits

| What you built | Piece | Origin |
|---|---|---|
| Generate loop | 1 | Shannon (1948) |
| Loading weights | 2 | Hebb (1949), McCulloch–Pitts (1943) |
| Embeddings + LM head | 5 | Bengio (2003) |
| Attention | 7 | Bahdanau (2014), Transformer (2017) |
| RoPE | 8 | Su et al. (2021) |
| RMSNorm, SwiGLU | 7 | 2019, 2020 |
| Residual stream | 6 | ResNet (2015), LSTM (1997) |
| KV cache + reset | 6, 11 | Autoregressive transformers; pre-2022 serving |
| Tokenizer, streaming detokenizer | 5 | BPE (2016), byte-level BPE (2019) |

Most of the model half is in place, and the first edge of the engine half. The pieces still on the table, in a good order, which
is roughly the order history built them:

1. **Correctness:** greedy output matching a reference token for token.
2. **Measure:** TTFT, TPOT, and decode speed against the bandwidth bound.
3. **Static batching.**
4. **Continuous batching** (Orca, 2022).
5. **Paged KV cache** (vLLM, 2023).
6. **Prefix caching** (SGLang/vLLM, 2023–24).
7. **Chunked prefill** (Sarathi, 2023).
8. **Quantization** (2022–23).
9. **Speculative decoding**, starting with prompt lookup (2022–24).
10. **Better kernels:** FlashAttention-style attention, fusion, CUDA graphs.

## On feeling lost

It took brilliant people eighty years to assemble this puzzle, through two winters. Pitts was a runaway reading in a library.
Rosenblatt died believing his idea had failed. Hinton, LeCun, and Bengio were told for a decade they were wasting their time. The
Transformer's authors didn't foresee chatbots. PagedAttention's inventors were students trying to save GPU money on a demo. Nobody
ever had the whole picture, and nobody yet fully understands why next-token prediction at scale behaves so much like understanding.

What each of them had was one piece, understood well enough to cut it into the right shape. That's all you need too.

Pick up the next piece, and fit it.

---

## Forge Connection: the puzzle by date

```
1943 McCulloch & Pitts  neuron as computation          2017 Vaswani et al.   transformer, causal mask
1948 Shannon            the generate loop              2019 Shazeer          multi-query attention
1949 Hebb               knowledge in weights           2019 Holtzman et al.  nucleus sampling
1958 Rosenblatt         learned weights                2020 Kaplan et al.    scaling laws; SwiGLU
1960 Widrow & Hoff      gradient descent               2021 Su et al.        RoPE
1961 Corbató            time-sharing → batching        2022 Chinchilla; InstructGPT; FlashAttention;
1962 Kilburn            paging → PagedAttention             Orca; speculative decoding; LLM.int8/GPTQ
1986 Rumelhart et al.   backprop                       2023 llama.cpp; vLLM; SGLang; chunked prefill; GQA
1997 Hochreiter & S.    LSTM                           2024 MLA; FlashAttention-3; disaggregation
2003 Bengio             embeddings, softmax            2025 DeepSeek-R1, o1: reasoning workloads
2007 NVIDIA             CUDA
2012 Krizhevsky et al.  AlexNet
2014 Bahdanau et al.    attention
2015 He et al.          residual stream
2016 Sennrich et al.    BPE
```

## Worked Example: your first three engine milestones

If forge is where the table above says it is, here's what the next three pieces look like as concrete, testable milestones.

**Milestone 1: a reference test.** Pick a small open model (a 1B Llama-style checkpoint is ideal for fast iteration). Write a script that
runs 20 varied prompts through Hugging Face Transformers with greedy decoding for 64 tokens and saves the token IDs. Run the same prompts
through forge. Every token must match, or match up to the first point where the two implementations' top-two logits are within a tiny
margin (BF16 rounding can legitimately flip near-ties). This test guards every later milestone.

**Milestone 2: measure against the wall.** For batch size 1, record time to first token for a 1,000-token prompt and time per output token.
Compute the bandwidth bound (`weight_bytes / bandwidth`). If you're within about 1.5× of the bound, decode is healthy. If you're 5× slower,
profile: the problem is almost always Python overhead, synchronization, or recomputing things the cache should have saved.

**Milestone 3: continuous batching with per-slot caches.** Allocate a fixed number of slots (say 8), each with a contiguous max-length cache.
Run a loop that, every step, removes finished requests, admits waiting ones into free slots, and runs one forward pass over all active slots
with per-slot positions. Test it by firing 50 requests with random lengths at random times: each request's output must equal its output when
run alone. When this passes, you've built Orca's core idea, and you're ready to replace the per-slot caches with Piece 14's block pool.

Each milestone is small enough to finish, and each one is a piece of the puzzle clicking into place.

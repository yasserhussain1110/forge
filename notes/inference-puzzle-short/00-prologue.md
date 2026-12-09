# Prologue — One Request

> *Every puzzle box has a picture on the lid. This is ours.*

Somewhere, right now, someone types into a chat box:

> **Explain RoPE like I'm five.**

Within a fraction of a second, words begin to appear, a few at a time. It feels like
one act, a question and an answer. It's actually one of the most elaborate machines
people have ever built, and almost every part of it has a story. Some of those stories
are eighty years old. Some are eighteen months old.

This book is arranged like a jigsaw puzzle. Each chapter is one **piece** of a modern
inference engine like **vLLM**, the open-source system that serves large language
models to millions of people. Each chapter tells how that piece came to exist, usually
invented for a completely different problem, and then shows how it locks into its
neighbors.

First, the picture on the lid. Let's follow that request through the machine.

## The journey

**The front door.** The request arrives at an API server as JSON: messages, a model
name, settings like `temperature: 0.7`.

**Words become numbers.** The engine wraps the conversation in the model's **chat
template** and runs a **tokenizer**, which chops it into pieces from a vocabulary of
maybe 128,000 **tokens**. From here on the model sees only integers.

**Waiting in line.** On this GPU, a couple of hundred other conversations are in
progress. A **scheduler** wakes every few milliseconds and decides who runs in the next
step. Our request gets in.

**Has anyone said this before?** A **prefix cache** notices that thousands of
conversations start with the same system prompt, and reuses work already done.

**Finding memory.** A **block manager** hands out small fixed-size blocks of GPU memory
for the model's notes about this conversation, the **KV cache**, and records them in a
**block table**.

**Prefill.** The prompt's tokens go through the model at once. Each becomes a vector via
an **embedding table**, then passes through dozens of **transformer blocks**: normalized,
turned into **queries, keys, and values**, **rotated by position** (RoPE), **attending** to
earlier tokens through a memory-efficient kernel (**FlashAttention**), with results
**added** to a running vector and passed through an **MLP**. The billions of **weights**
were learned by **backpropagation** on trillions of tokens, then tuned with **human
feedback**. All of it runs on a **GPU**, a chip designed for video games.

**The first token.** The final vector becomes a score for every token in the vocabulary.
A **sampler** picks " Imagine". A **detokenizer** turns it back into text and streams it.

**Decode.** Now the model generates **one token at a time**, each requiring a read of
essentially all its weights from memory. Reading is slow; arithmetic is fast. To make
each read count, the scheduler packs our request together with a hundred others. Maybe a
small model **guesses ahead** and the big one checks several tokens at once. Maybe the
model is a **mixture of experts** and only reads part of itself per token.

**Done.** The model emits an **end-of-turn token**. Its memory blocks go back to the pool.
On the very next step, someone else takes its place.

## The pieces

```
 THE PUZZLE: a modern inference engine
 ─────────────────────────────────────────────────────────────
  1  The Loop .............. predict the next token, repeat
  2  The Weights ........... where the knowledge lives
  3  Learning .............. how the weights were found
  4  The Engine Room ....... the GPU
  5  Words as Numbers ...... tokens, embeddings, detokenizer
  6  Memory in a Sequence .. recurrence, residuals
  7  Attention ............. the transformer block
  8  Position .............. RoPE
  9  Scale ................. why models are this size
 10  Manners ............... RLHF and the chat model
 11  The Wall .............. why decode is memory-bound
 12  Moving Fewer Bytes .... FlashAttention and kernels
 13  Taking Turns .......... continuous batching
 14  Paging ................ PagedAttention and vLLM
 15  Guessing Ahead ........ speculative decoding
 16  Experts and Thinkers .. MoE, DeepSeek, reasoning
 17  The Picture on the Box  how it all fits; where forge fits
 ─────────────────────────────────────────────────────────────
```

Pieces 1–10 are the **model**: they took eighty years and two "AI winters." Pieces
11–16 are the **engine**: they mostly came together in under three years, after ChatGPT
made the world need to run giant models for hundreds of millions of people. Piece 4 sits
under everything.

The pieces weren't cut in order, or for this puzzle. Gradient descent was invented to
cancel echoes on phone lines. Virtual memory was invented in 1962 for a computer in
Manchester. Attention was invented to help translation. They fit anyway.

Each chapter ends with a **Forge Connection**, showing where the piece lives in code for
anyone building an engine of their own.

## Worked Example: the request in numbers

To make the picture on the lid concrete, here are rough numbers for our request served by an 8-billion-parameter
Llama-style model on one H100 GPU. Treat them as ballpark figures; every engine and setup differs.

**The prompt.** With a short system prompt and the chat template, "Explain RoPE like I'm five" becomes about **40
tokens**. The answer will be about **300 tokens**.

**The weights.** 8 billion parameters at 2 bytes each (BF16) is **16 GB**, loaded once at startup and kept on the GPU.
The H100 has 80 GB, so about 60 GB remains for everything else, mostly the KV cache.

**The KV cache.** Each token needs 128 KB of keys and values across all 32 layers (Piece 6 shows the arithmetic). Our
340-token conversation needs about **43 MB**. The free 60 GB could hold roughly 470,000 tokens' worth of cache, which is
hundreds of conversations at once. That's why the scheduler can batch so many requests.

**Prefill.** The 40 prompt tokens go through the model together. That's about 2 × 8 billion × 40 ≈ **640 billion
floating-point operations**. At the H100's peak of about a quadrillion per second, the arithmetic takes well under a
millisecond; in practice, with overheads and other requests sharing the step, the first token arrives in tens to a few
hundred milliseconds, mostly from queueing and scheduling.

**Decode.** Each of the 300 answer tokens requires reading all 16 GB of weights. At the H100's 3.35 TB/s of memory
bandwidth, that takes at least **4.8 ms** per step. If our request were alone, the answer would stream at no more than
about 200 tokens per second. But it isn't alone: if the scheduler packs 100 requests into each step, that same 4.8 ms
read produces 100 tokens, one for each user. Each user still sees tokens arrive every few milliseconds, but the GPU now
delivers thousands of tokens per second in total.

**The total.** Our user waits maybe a quarter of a second for the first word, then watches about 300 tokens stream over
a few seconds. During those seconds, the same GPU served a hundred other people.

Keep these numbers in mind. Nearly every piece in the second half of the book is about the gap between the arithmetic,
which takes almost no time, and the memory reads, which take nearly all of it.

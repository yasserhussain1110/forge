# Prologue — One Request

> *Every puzzle box has a picture on the lid. This is ours.*

---

## Forty milliseconds

Somewhere, right now, someone is typing into a chat box:

> **Explain RoPE like I'm five.**

They press Enter. Within a fraction of a second, words start appearing on their
screen, one small chunk at a time, like someone typing very fast on the other
end. A few seconds later there's a complete, sensible, friendly explanation of
rotary position embeddings.

It feels like a single act, a question and an answer. It's actually one of the
most elaborate pieces of machinery humans have ever built, and almost every part
of it has a story. Some of those stories are eighty years old. Some are eighteen
months old. A few of them involve people who were mocked for decades for working
on the ideas that make that answer possible.

This book is about those stories. It's arranged like a jigsaw puzzle. Each
chapter is a **piece**: one part of a modern inference engine like **vLLM**, the
open-source system that serves large language models to millions of people. Each
chapter tells how that piece came to exist, who made it, what problem they were
trying to solve (usually not *this* problem), and how it ended up locking into
the others.

Before we open the box and spill the pieces on the table, let's look at the
picture on the lid. Let's follow that one request, "Explain RoPE like I'm five,"
all the way through the machine.

## The journey of a request

### The front door

The request arrives at an **API server** as a little bundle of JSON: a list of
messages, a model name, and some settings like `temperature: 0.7` and
`max_tokens: 512`. The server speaks the same API format that OpenAI made
standard, so the same client code can talk to almost any engine.

### Words become numbers

The model can't read text. The first thing the engine does is wrap the
conversation in the model's **chat template** (special markers saying who is
speaking) and run it through a **tokenizer**, which chops it into pieces from a
fixed vocabulary of maybe 128,000 subword **tokens**:

```
"Explain RoPE like I'm five."
  → ["Explain", " Ro", "PE", " like", " I", "'m", " five", "."]
  → [849, 11094, 1777, 1093, 358, 2846, 4330, 13]
```

These integers are all the model will ever see.

### Waiting in line

The request now joins a queue. It's not alone. On this GPU there might be
**two hundred** other conversations in progress at this exact moment, all at
different stages: some just arriving, some halfway through a long answer, some
about to finish.

A **scheduler** wakes up every few milliseconds. Each time, it decides which
requests get to run in the next step, how many of their tokens to process, and
whether there's enough memory to let a new request in. Our request gets admitted
into the running batch.

### Has anyone said this before?

Before doing any work, the engine checks a **prefix cache**. Thousands of
conversations start with the same system prompt ("You are a helpful
assistant..."). If someone recently sent a request beginning with the same
tokens, the engine may already have done the expensive work for that part and
kept the results. It reuses them.

### Finding memory

The engine needs memory to hold the model's working notes about this
conversation: the **KV cache**. Instead of reserving one big contiguous chunk,
the engine's **block manager** hands out small, fixed-size **blocks** from a
pool, and records in a **block table** which blocks belong to this request. The
blocks can be scattered anywhere in GPU memory. Nothing is wasted reserving space
for an answer that hasn't been written yet.

### Prefill: reading the question

Now the real computation begins. All the prompt's tokens go through the model at
once, in parallel. This is **prefill**.

Each token ID is looked up in an **embedding table** and turned into a vector of
a few thousand numbers. Those vectors then pass through a stack of dozens of
identical **transformer blocks**. In each block:

- the vectors are normalized (**RMSNorm**),
- each token produces a **query**, a **key**, and a **value**,
- the queries and keys are **rotated** according to their positions (**RoPE**),
- every token **attends** to all the tokens before it, pulling in information
  from the ones that matter to it (**attention**), computed by a kernel
  carefully designed to minimize memory traffic (**FlashAttention**),
- the keys and values are written into the request's KV cache blocks,
- the result is **added** back onto the running vector (the **residual
  connection**),
- and the vector goes through a small neural network (**MLP**) that holds much of
  the model's stored knowledge, and is added back again.

The weights used in every one of these steps, billions of numbers, were learned
months earlier by **gradient descent** and **backpropagation** on trillions of
tokens of text, and then tuned with **reinforcement learning from human
feedback** to be helpful.

All this runs on a **GPU**, a chip originally designed to draw video game
graphics, doing trillions of multiplications per second.

### The first token

At the end of the stack, the last token's vector is multiplied by an output
matrix to produce a score for every token in the vocabulary. A **softmax** turns
the scores into probabilities. The **sampler** picks one, influenced by the
temperature setting:

```
" Imagine"   0.41   ← picked
" Okay"      0.18
" RoPE"      0.11
...
```

That token is turned back into text by a **detokenizer** and **streamed** to the
user. The first word appears on their screen.

### Decode: one token at a time

Now the request switches to **decode**. The new token " Imagine" goes back into
the model, alone this time. It runs through every layer, attends to all the keys
and values already in the cache, adds its own, and produces the next token. Then
that token goes in. Then the next. One at a time, each depending on all the ones
before.

This is the slow part. For every single token, the GPU has to read essentially
**all the model's weights** from memory. The arithmetic is quick. The reading is
not. To make the most of each read, the scheduler packs our request's decode step
together with those of a hundred other requests, so each weight loaded from
memory gets used a hundred times.

Maybe a small **draft model** guesses the next few tokens and the big model checks
them all at once, saving time (**speculative decoding**). Maybe the model is a
**mixture of experts**, and each token only wakes up a few of its many expert
sub-networks.

### Done

Eventually the model produces a special **end-of-turn** token. The scheduler
removes our request from the batch. Its KV cache blocks go back into the pool,
or stay in the prefix cache in case someone asks something similar. On the very
next step, a waiting request takes its place.

The person reads:

> *Imagine every word in a sentence is holding a little clock hand...*

Total time: a few seconds. Time until the first word appeared: maybe a few
hundred milliseconds. Time per word: maybe twenty or forty milliseconds.

## The pieces on the table

That's the picture on the box. Now let's dump out the pieces. Here's the whole
set, in the order we'll fit them together:

```
 THE PUZZLE: a modern inference engine
 ───────────────────────────────────────────────────────────────────────
  1  The Loop .............. predict the next token, append, repeat
  2  The Weights ........... where the knowledge lives
  3  Learning .............. how the weights were found
  4  The Engine Room ....... the GPU and why it exists
  5  Words as Numbers ...... tokenizer, embeddings, detokenizer
  6  Memory in a Sequence .. recurrence, residuals, the road to attention
  7  Attention ............. queries, keys, values, the transformer block
  8  Position .............. RoPE, and stretching it
  9  Scale ................. data, scaling laws, why models are this size
 10  Manners ............... reinforcement learning, RLHF, the chat model
 11  The Wall .............. why decode is memory-bound; the KV cache
 12  Moving Fewer Bytes .... FlashAttention and IO-aware kernels
 13  Taking Turns .......... continuous batching and scheduling
 14  Paging ................ PagedAttention, vLLM, prefix caching
 15  Guessing Ahead ........ speculative decoding
 16  Experts and Thinkers .. mixture of experts, DeepSeek, reasoning
 17  The Picture on the Box  how it all fits; and where forge fits
 ───────────────────────────────────────────────────────────────────────
```

Pieces 1 through 10 make up the **model**, the thing being run. Pieces 11
through 16 make up the **engine**, the thing that runs it fast for many people at
once. Piece 4, the GPU, sits under all of it.

The model pieces took eighty years to come together, through two "AI winters,"
dozens of abandoned approaches, and a handful of people who refused to quit. The
engine pieces mostly came together in under three years, starting the moment
ChatGPT launched and the world suddenly needed to run giant language models for
hundreds of millions of people.

The stories won't always be in date order. Some pieces were invented decades
before anyone knew what they'd connect to. Gradient descent spent the 1960s
cancelling echoes on telephone lines. Virtual memory was invented in 1962 for a
computer in Manchester and waited sixty years to be used for a KV cache. The
attention mechanism was invented to help translation, and the Transformer was
invented to make translation *train faster*. None of these people were trying to
build a chatbot.

That's what makes it a puzzle rather than a timeline. The pieces were cut in
different places, at different times, by people who never saw the picture on the
lid. They fit together anyway.

## A note for builders

If you're building an inference engine yourself, as the author of this book's
companion project **forge** is, every chapter ends with a section called
**Forge Connection**. It shows where that piece lives in code: what it looks
like, what tends to go wrong, how to test it.

You'll see that the order of the pieces in this book is also, roughly, a good
order to build them in. The model pieces first, until your engine produces the
same tokens as a reference implementation. Then the engine pieces, one at a time,
each checked against the one before.

Let's start with the oldest piece, and the simplest: a loop.

---

*Next: Piece 1 — The Loop.*

# Piece 13 — Taking Turns

> *The fix for wasted GPU time in LLM serving is the same fix computing found for
> wasted mainframe time in 1961: stop waiting for everyone to finish, and let
> people take turns.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [■] 8 Position
 [■] 9 Scale      [■] 10 Manners  [■] 11 The Wall  [■] 12 Fewer Bytes
 [■] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

This piece is the **scheduler**: the part of the engine that wakes up before every
single forward pass and decides what goes into it.

```
every iteration:
    remove requests that just finished
    admit waiting requests if there's room
    decide how many tokens each running request processes this step
    build one batch, run one forward pass, sample, stream
```

Piece 11 showed that batching is the main way over the wall: each weight read from
memory should be used for as many requests as possible. The scheduler is what keeps
the batch full. It's also what decides who waits, who gets the first word quickly,
and who gets interrupted when memory runs out. It's the closest thing an inference
engine has to an operating system, and its history starts with one.

## Waiting for the computer

In the 1950s, using a computer meant **batch processing**. You punched your program
and data onto cards, handed the deck to an operator, and came back hours (or a day)
later for a printout. The computer ran one job at a time, start to finish. If your
job had a bug on line three, you found out tomorrow.

It was terribly wasteful, and not just of people's time. While a job waited on a slow
device (reading cards, printing, spinning a tape), the expensive processor sat idle.

In 1959 **John McCarthy**, the same McCarthy who named artificial intelligence and
invented LISP (Piece 2), wrote a memo at MIT proposing **time-sharing**: let many
users connect to one computer through terminals, and have the computer switch rapidly
among their programs, giving each a short slice of time. Each user would feel they had
the machine to themselves, and the processor would almost never be idle, because there
was always someone's work ready to run.

In 1961 **Fernando Corbató** and his team at MIT demonstrated the **Compatible
Time-Sharing System (CTSS)**, one of the first working time-sharing systems. Its
descendants, through Multics and then Unix, led to every operating system you've used.
Corbató received the Turing Award in 1990.

Hold onto that picture, because LLM serving reproduced it almost exactly. **Static
batching** (Piece 11) is batch processing: gather a group of requests, run them all to
completion, then start the next group. And it wastes the GPU in the same way: slots sit
idle while the last request in the batch finishes. The fix, sixty years later, was
time-sharing for tokens.

## One token at a time

In July 2022, at the OSDI systems conference, a team from **Seoul National University**
and the startup **FriendliAI**, led by **Gyeong-In Yu** and **Joo Seong Jeong** with
**Byung-Gon Chun**, presented ***"Orca: A Distributed Serving System for
Transformer-Based Generative Models."***

Orca's idea was **iteration-level scheduling**. Don't schedule whole requests. Schedule
**individual forward passes**. After every single iteration (one new token for each running
request), the scheduler can:

- remove requests that just finished, and return their results immediately,
- add new requests from the queue into the freed slots.

The batch is no longer a fixed group that starts and ends together. It's a **continuously
changing** set of in-flight requests. A request that finishes after 20 tokens leaves at once,
and someone else takes its slot on the very next step. The industry soon called this
**continuous batching** (NVIDIA calls it **in-flight batching**).

### Batching requests that don't match

There was a complication. Requests in the batch are at different points: one is processing a
500-token prompt (prefill), another is generating its 37th token, another its 200th. Their
attention computations have different shapes and can't simply be stacked into one matrix.

Orca's answer was **selective batching**. Notice which operations care about sequence position
and which don't. The big matrix multiplications (the QKV projections, the output projection, the
MLP) treat every token independently, with the same weights (weight sharing across positions,
Piece 3). So **concatenate all the tokens from all the requests into one flat list** and run
those layers on it as one big batch. Only attention, which needs each request's own history, is
run separately per request (or, later, by kernels that understand variable-length batches, Piece
12).

```
request A: 500 prompt tokens (prefill)    ┐
request B: 1 token (decode, position 37)  ├─► one flat batch of 502 tokens
request C: 1 token (decode, position 200) ┘     │
                                                ├─► QKV projection   (one matmul)
                                                ├─► attention         (per request)
                                                ├─► MLP              (one matmul)
                                                └─► ...
```

Orca reported throughput more than 30 times higher than FasterTransformer at the same latency,
for a GPT-3-sized model. Continuous batching became the foundation of every serious LLM serving
system, arguably the single biggest throughput improvement in the field. The next year, vLLM
(Piece 14) combined it with a new way of managing memory, and the two together defined the modern
engine.

## The stall

Continuous batching created a new problem.

When a long prompt arrives, say 10,000 tokens, its prefill is a big, compute-heavy operation. If
it runs in the same iteration as dozens of ongoing decodes, that iteration takes much longer, and
every user in the middle of receiving an answer sees a **stall**: their stream of words freezes
while someone else's giant prompt is read.

The scheduler faces a choice. Run prefills in their own iterations, separate from decodes, and the
decoding users still wait for each prefill to finish. Mix them in, and decode slows. Make new
requests wait until decodes finish, and their time-to-first-token explodes. Neither TTFT nor TPOT
(Piece 10) can be kept low.

### Chunked prefill

The fix, proposed in the **Sarathi** paper (2023, **Amey Agrawal** and colleagues at Microsoft
Research India and Georgia Tech) and similar to Microsoft **DeepSpeed-FastGen**'s **Dynamic
SplitFuse** (November 2023), was **chunked prefill**: split a long prompt's prefill into chunks of,
say, 512 tokens, and process one chunk per iteration **alongside** the ongoing decodes.

Each iteration gets a roughly fixed **token budget**. Decodes take one token each; prefill chunks
fill the rest. Long prompts get read over several iterations, every decoding request keeps moving
every iteration, and the GPU stays efficiently loaded, because the compute-heavy prefill chunks fill
in the arithmetic that memory-bound decodes leave idle (Piece 11).

It's an elegant fit. Decode is memory-bound; prefill is compute-bound. Running them together in the
right proportions uses both halves of the GPU at once. Chunked prefill became a default in vLLM and
other engines.

It also needs Piece 7's rectangular causal mask and Piece 8's careful positions: the second chunk of a
prompt must attend to the first chunk (already in the cache) plus itself, with the right offsets.

## When memory runs out

The scheduler also decides what happens when there isn't room. Running requests grow by one token every
step, so the KV cache keeps growing (Piece 11). If too many requests are admitted, memory can run out
mid-generation.

A scheduler can be conservative (admit a new request only if there's room for it to reach its maximum
length) or optimistic (admit freely, and deal with shortage when it happens). Optimism wins on throughput,
since most requests finish well short of their maximum. But then you need a way out when memory fills up:
**preemption**. Pick a request (often the most recently admitted), pause it, free its cache, and resume it
later. That's another operating-system idea, and it depends on how the cache is stored, so it belongs to the
next piece.

## Splitting the work across machines

By 2024 people asked a bigger question: if prefill and decode are so different (compute-bound versus
memory-bound, bursty versus steady), why run them on the same GPU at all?

**Disaggregated serving** puts them on **different** GPUs:

1. A request arrives at a **prefill** worker, which processes the prompt and produces its KV cache.
2. The cache is **transferred** over a fast network to a **decode** worker.
3. The decode worker generates the response.

Each pool can be sized and configured for its job: prefill machines for compute, decode machines for
memory bandwidth and capacity, each with its own parallelism settings. Prefill bursts never interrupt
decode.

Papers including **Splitwise** (Microsoft, 2024), **DistServe** (Peking University and UC San Diego, OSDI
2024), and **Mooncake** (Moonshot AI, which serves the Kimi chatbot, 2024) developed the idea. Mooncake built
its whole architecture around the KV cache as the central resource, with a distributed cache store spanning
GPU memory, CPU memory, and SSDs across a cluster. By 2025 this was production infrastructure: NVIDIA's
**Dynamo** (announced March 2025) and the open-source **llm-d** project (Red Hat, Google, IBM, and others,
2025) built orchestration layers for disaggregated, cache-aware serving on top of engines like vLLM and
SGLang.

The scheduler had grown from a loop in one process into a cluster-wide traffic controller, routing requests
to machines that already hold the right cache.

## Many models, one GPU

Scheduling got another dimension when companies started serving many fine-tuned variants of one model.

**LoRA** (low-rank adaptation, **Edward Hu** and colleagues at Microsoft, 2021) fine-tunes a model by adding
small low-rank matrices to its weights, leaving the base weights untouched. An adapter might be 0.1% of the
model's size. A company might have hundreds, one per customer or task. Serving each as a separate model would
be absurdly expensive.

**Punica** (2023) and **S-LoRA** (November 2023, from the same Berkeley community as vLLM) showed how to serve
**thousands** of adapters on one GPU: batch requests for different adapters together through the shared base
model (one big matmul, as in selective batching), apply each request's own small adapter with custom kernels,
and page adapters in and out of GPU memory as needed. **Multi-LoRA serving** became a standard feature of vLLM
and other engines, and one more thing for the scheduler to juggle.

## The cost of the bookkeeping

There's one last twist. A scheduler that runs before every forward pass is **CPU** code, usually Python, and
on fast GPUs the forward pass for a decode step may take only a few milliseconds. If the scheduler, the
batch construction, the sampling, and the detokenization take a few milliseconds of CPU time too, the GPU sits
idle between steps, waiting.

As GPUs got faster, this became a real bottleneck. vLLM rearchitected its core in early 2025 (a redesign it
called V1), partly to cut this CPU overhead: moving work like tokenization and detokenization into separate
processes, and overlapping CPU scheduling of the next step with GPU execution of the current one. It's the
same lesson as CUDA graphs (Piece 12): at these speeds, the time spent *deciding* what to compute matters as
much as the computing.

## Where this piece fits

The scheduler is the piece that holds the engine pieces together. It's where every other piece's constraints
meet:

- It fills batches to climb **the wall** (Piece 11).
- It needs **attention kernels** that handle mixed, variable-length batches (Piece 12).
- It needs **positions** for every token (Piece 8) and the right **masks** for chunked prefill (Piece 7).
- It decides when to admit, preempt, and free requests, and that only works if the **memory** can be
  allocated and freed in small pieces, independently per request. With one contiguous, max-length slab per
  request, continuous batching leaves most memory reserved and wasted.

That last point is the hole this piece leaves. Orca showed how to schedule one token at a time. It didn't
solve how to store a cache that grows and shrinks one token at a time, for hundreds of requests, without
waste. That's the next piece, and it's the one that gave vLLM its name.

---

## Forge Connection

**A continuous-batching scheduler, minimal.**

```python
TOKEN_BUDGET = 2048         # max tokens per forward pass
MAX_RUNNING  = 256

def schedule(waiting, running, kv):
    batch = []
    budget = TOKEN_BUDGET

    # 1. every running decode gets one token (keep streams moving)
    for req in running:
        if req.prefill_done:
            batch.append((req, 1)); budget -= 1

    # 2. continue any partially-prefilled requests, in chunks
    for req in running:
        if not req.prefill_done and budget > 0:
            n = min(req.remaining_prompt, budget)
            batch.append((req, n)); budget -= n

    # 3. admit new requests if there's room in tokens, slots, and KV memory
    while waiting and budget > 0 and len(running) < MAX_RUNNING:
        req = waiting[0]
        if not kv.can_allocate(req):
            break
        waiting.pop(0); running.append(req); kv.allocate(req)
        n = min(req.prompt_len, budget)
        batch.append((req, n)); budget -= n

    return batch    # flatten into one token list + per-token positions + per-request metadata
```

After the forward pass: sample one token for each request that finished its prefill or is decoding, append
it, stream it, and move any request that hit a stop token out of `running` and free its cache.

**Flatten the batch.** Build one tensor of token IDs and one of positions for all requests, plus per-request
start offsets and lengths (often called `cu_seqlens`, cumulative sequence lengths). The linear layers run on the
flat tensor; attention uses the offsets to find each request's slice.

**Free on finish, immediately.** The defining property of continuous batching is that a finished request's
slot and memory are reused on the very next step. If your engine waits for anything else to finish first,
you're still doing static batching.

**Test it under load.** Send many requests with random prompt lengths and random `max_tokens`, at random times.
Check that every request's output, under greedy decoding, is identical to running it alone. Any difference
means requests are leaking into each other (wrong offsets, wrong positions, wrong cache slots).

---

*Next: Piece 14 — Paging. A 1962 computer in Manchester, a Berkeley lab with a habit of building infrastructure,
a demo that couldn't afford its GPUs, and the idea that gave vLLM its name.*

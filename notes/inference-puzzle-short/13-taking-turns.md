# Piece 13 — Taking Turns

> *The fix for wasted GPU time in LLM serving is the fix computing found for wasted
> mainframe time in 1961: stop waiting for everyone to finish, and take turns.*

## The piece

The **scheduler** runs before every forward pass:

```
remove finished requests → admit waiting ones if there's room →
decide how many tokens each processes → one batch, one forward pass, sample, stream
```

It keeps the batch full (the main way over the wall), decides who waits, and handles running out of
memory. It's the closest thing an engine has to an operating system, and its story starts with one.

## Waiting for the computer

In the 1950s, using a computer meant **batch processing**: hand over a deck of punched cards, come back
hours later. One job ran at a time, start to finish, and the processor idled whenever the job waited on a
slow device.

In 1959 **John McCarthy** (who named AI and invented LISP) proposed **time-sharing** at MIT: many users at
terminals, with the computer switching rapidly among their programs so it was almost never idle. In 1961
**Fernando Corbató**'s team demonstrated **CTSS**, one of the first time-sharing systems, whose descendants
led through Multics and Unix to every OS you've used.

LLM serving replayed this. **Static batching** is batch processing: start a group, wait for all to finish.
The fix was time-sharing, with tokens as the time slices.

## One token at a time

In July 2022 a team from **Seoul National University** and **FriendliAI** (Gyeong-In Yu, Joo Seong Jeong, and
Byung-Gon Chun) presented ***Orca*** at OSDI. Its idea was **iteration-level scheduling**: schedule individual
forward passes, not whole requests. After every step, remove finished requests and admit new ones into the
freed slots. The batch becomes a continuously changing set. This became known as **continuous batching** (NVIDIA:
**in-flight batching**).

Requests in a batch are at different stages (one prefilling 500 tokens, others decoding at positions 37 and 200).
Orca's **selective batching** concatenates **all their tokens into one flat list** for the operations that don't
care about position (QKV projections, MLP: weight sharing, Piece 3) and runs attention per request.

```
A: 500 prompt tokens ┐
B: 1 token (pos 37)  ├─► one flat batch of 502 tokens → shared matmuls; attention per request
C: 1 token (pos 200) ┘
```

Orca reported more than 30× the throughput of FasterTransformer at equal latency. Continuous batching is arguably
the single biggest throughput gain in LLM serving, and vLLM paired it with paging the next year.

## The stall

A 10,000-token prompt's prefill is a heavy compute job. Run it in the same step as dozens of decodes and every user
mid-answer sees their stream **freeze**. Separate it, and decodes still wait. Defer it, and the newcomer's
time-to-first-token explodes.

**Chunked prefill** (the **Sarathi** paper, Amey Agrawal and colleagues, 2023; similar to DeepSpeed-FastGen's
**Dynamic SplitFuse**) splits long prefills into chunks of, say, 512 tokens and mixes one chunk per step with the
ongoing decodes, under a fixed **token budget**. Decodes keep moving every step, and the compute-heavy chunks fill the
arithmetic that memory-bound decodes leave idle. Prefill and decode use opposite halves of the GPU; mixing them uses
both. It needs the rectangular mask of Piece 7 and the careful positions of Piece 8.

## Running out of room

Running requests grow one token per step. A cautious scheduler reserves room for each request's maximum length; an
optimistic one admits freely and wins on throughput, since most requests stop early. Optimism needs an escape when
memory fills: **preemption**, pausing a request and freeing its cache to resume later. How cheaply that works depends on
how the cache is stored (Piece 14).

## Across machines and models

**Disaggregated serving** (2024) puts prefill and decode on **different GPUs**: a prefill worker builds the KV cache,
ships it over a fast network, and a decode worker generates. Each pool is tuned for its job, and prefill bursts never
interrupt decode. **Splitwise** (Microsoft), **DistServe** (Peking University and UCSD), and **Mooncake** (Moonshot AI,
serving Kimi, built around a cluster-wide KV store across GPU, CPU, and SSD) developed it; NVIDIA's **Dynamo** and the
open **llm-d** project (2025) brought it to production.

**Multi-LoRA serving** added another axis. **LoRA** (Edward Hu and colleagues, 2021) fine-tunes with tiny low-rank
adapters. **Punica** and **S-LoRA** (2023) served thousands of adapters on one GPU by batching all requests through the
shared base model and applying each adapter with custom kernels.

## The cost of bookkeeping

The scheduler is CPU code, usually Python. On fast GPUs a decode step takes only milliseconds, so scheduling, batch
building, sampling, and detokenizing can leave the GPU idle. vLLM's early-2025 redesign (**V1**) attacked this, moving
tokenization into separate processes and overlapping the next step's scheduling with the current step's GPU work.

## Where this piece fits

The scheduler is where the engine pieces meet: it fills batches to climb the wall (11), needs kernels for mixed batches
(12), positions (8), and masks (7). And it leaves a hole. Admitting and retiring requests one token at a time only works
if memory can be allocated and freed in small pieces per request. With one contiguous max-length slab each, most memory is
reserved and wasted. Filling that hole gave vLLM its name.

---

## Forge Connection

```python
def schedule(waiting, running, kv, budget=2048, max_running=256):
    batch = []
    for r in running:                                   # decodes: 1 token each
        if r.prefill_done: batch.append((r, 1)); budget -= 1
    for r in running:                                   # unfinished prefills, chunked
        if not r.prefill_done and budget > 0:
            n = min(r.remaining_prompt, budget); batch.append((r, n)); budget -= n
    while waiting and budget > 0 and len(running) < max_running and kv.can_allocate(waiting[0]):
        r = waiting.pop(0); running.append(r); kv.allocate(r)
        n = min(r.prompt_len, budget); batch.append((r, n)); budget -= n
    return batch
```

Flatten the batch into one token tensor, one positions tensor, and per-request offsets (`cu_seqlens`). Free a finished
request's memory **immediately**. Test under random load: every request's greedy output must match running it alone.

## Worked Example: static versus continuous batching

Four requests arrive at time 0, with batch capacity 4. They want 10, 50, 20, and 100 output tokens. Two more, wanting 30 and 40, arrive
at step 15. Count GPU steps, one token per running request per step, and ignore prefill.

**Static batching.**
- Batch 1 runs requests A (10), B (50), C (20), D (100) together until **all** finish: **100 steps**. Slots freed by A at step 10, C at
  step 20, and B at step 50 sit idle.
- E and F wait until step 100, then run as batch 2: **40 more steps**.
- Total: **140 steps**. Useful token-slots: 10+50+20+100+30+40 = 250, out of 140 × 4 = 560 available. Utilization **45%**. E waited 85
  steps for its first token.

**Continuous batching.**
- Steps 1–10: A, B, C, D run. A finishes at step 10; its slot frees.
- Step 15: E arrives and takes A's free slot at once. F waits.
- Step 20: C finishes; F takes its slot.
- E finishes at step 45 (started at 16, 30 tokens). B finishes at 50. F finishes at 60 (started 21, 40 tokens). D finishes at 100.
- Total: **100 steps**. E waited 0 steps; F waited 5.

Same work, 40% fewer steps, and the late arrivals get their first token almost immediately. With hundreds of slots and requests arriving
constantly, the gap is much larger.

**Chunked prefill.** Now a request G arrives with a 4,096-token prompt while 100 requests are decoding. Unchunked, one step must process
4,096 + 100 tokens; if a normal decode step takes 20 ms, this one might take several times longer, and all 100 users see a pause. With a
512-token budget per step, G's prompt is processed over 8 steps alongside the 100 decodes. Each of those steps is a bit slower than pure
decode, but nobody's stream stalls, and G's first token arrives after 8 steps rather than waiting for a gap.

**Preemption.** If memory runs out at step 70 because D's cache keeps growing, the scheduler can preempt the most recent arrival (say F),
free its blocks, finish others, and later readmit F, recomputing its cache from its prompt plus the tokens it had already generated. F's
user sees a brief delay; nobody sees a crash.

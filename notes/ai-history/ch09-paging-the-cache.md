# Chapter 9 — Paging the Cache: vLLM and Its Rivals (2023–2024)

> *The fix for the biggest waste in LLM serving was invented in the 1960s, for
> mainframes. It just took someone who knew both operating systems and neural
> networks to notice.*

---

## 1. The lab that builds infrastructure

UC Berkeley's computer science department has a particular habit: every five
years or so, it starts a new lab around a big systems problem, builds the
software that defines the field, and often spins out a company.

The AMPLab (2011–2016) produced **Apache Spark**, which became the dominant
engine for large-scale data processing and led to the company **Databricks**.
The RISELab (2017–2021) produced **Ray**, a framework for distributed Python and
machine learning, which led to **Anyscale**. Its successor, the **Sky Computing
Lab**, launched in 2022.

A common thread through all of them was **Ion Stoica**, a Romanian-born
professor who co-founded both Databricks and Anyscale. Stoica's lab had a
particular style: identify an infrastructure problem that's about to become
huge, build a system that solves it well, release it as open source, and make
it easy enough that everyone adopts it.

In spring 2023 the lab was in an interesting position. Some of its students,
together with colleagues at UCSD, CMU, and Stanford, were part of **LMSYS**, the
group that had released **Vicuna** and was running the **Chatbot Arena**, a
public website where anyone could chat with two anonymous models side by side
and vote on the better one. That meant serving several LLMs to thousands of real
users, on a university's limited budget of GPUs.

The serving systems available were wasteful, and the lab didn't have GPUs to
waste.

## 2. The diagnosis

**Woosuk Kwon**, a PhD student in Stoica's group, and **Zhuohan Li**, along with
**Siyuan Zhuang**, **Ying Sheng**, **Lianmin Zheng**, **Cody Hao Yu**, **Joseph
Gonzalez**, **Hao Zhang**, and Stoica, set out to understand where the memory
was going.

They profiled serving a 13-billion-parameter model on a 40 GB A100. About 65% of
memory went to the model's weights. Nearly all the rest went to the KV cache.
And the KV cache was a mess.

Their analysis found three kinds of waste in existing systems, which stored each
request's KV cache in one **contiguous** chunk of memory:

1. **Reserved slots.** A request's chunk has to be big enough for the maximum
   length it *might* reach, because you can't know in advance how many tokens it
   will generate. Until the request actually produces those tokens, that memory
   is reserved but unused.
2. **Internal fragmentation.** Most requests never reach the maximum. Whatever
   they don't use is wasted for their entire lifetime.
3. **External fragmentation.** As requests of different sizes come and go, the
   free memory gets broken into gaps between allocations. A new request might
   need a contiguous chunk bigger than any single gap, even if the total free
   memory is plenty.

They measured that in existing systems, only **20.4% to 38.2%** of the KV cache
memory actually held token states. The other 60–80% was waste.

Since batch size is limited by KV cache memory, and throughput is limited by
batch size, this meant serving systems were running at a fraction of what the
hardware could do.

## 3. The insight: virtual memory

If you've studied operating systems, the three problems above sound familiar,
because they're the exact problems that early computers had with **process
memory**.

In the 1950s and early 60s, a program had to be loaded into one contiguous region
of physical memory. Programs didn't know in advance how much memory they'd need.
Memory got fragmented as programs started and stopped. The solution, developed
for the **Atlas** computer at the University of Manchester around 1962 and
adopted by nearly every operating system since, was **virtual memory with
paging**:

- Divide physical memory into fixed-size **pages** (say, 4 KB).
- Give each process a **virtual address space** that looks contiguous to it.
- Keep a **page table** for each process mapping its virtual pages to physical
  pages, which can be anywhere in memory, in any order.
- Allocate physical pages **on demand**, only when the process actually touches
  them.

With paging, there's no external fragmentation (any free page can be used for
anything), internal fragmentation is limited to at most one partially-filled
page per region, and memory is only allocated when needed.

The Berkeley team's insight was to treat the KV cache exactly like this:

| Operating system | PagedAttention |
|---|---|
| Process | Request (sequence) |
| Page | **KV block** (KV for a fixed number of tokens, e.g. 16) |
| Byte | Token |
| Page table | **Block table** |
| Physical memory | GPU memory pool of KV blocks |

They called the technique **PagedAttention**.

## 4. How PagedAttention works

At startup, the engine looks at how much GPU memory is left after loading the
weights and carves nearly all of it into a pool of fixed-size **physical KV
blocks**. Each block holds the keys and values for, say, 16 tokens, for all
layers and heads.

Each request gets a **block table**: a list mapping its **logical** blocks
(tokens 0–15, tokens 16–31, and so on) to **physical** block numbers in the pool.

```
Request A: "The quick brown fox jumps over the lazy dog and ..."

logical block 0 (tokens 0–15)   →  physical block 7
logical block 1 (tokens 16–31)  →  physical block 1
logical block 2 (tokens 32–35)  →  physical block 3   (4 of 16 slots used)

Request B: "Once upon a time ..."

logical block 0 (tokens 0–15)   →  physical block 5
logical block 1 (tokens 16–20)  →  physical block 2   (5 of 16 slots used)
```

When a request generates a new token, the engine writes its K and V into the
next free slot of the request's last block. When that block fills up, the engine
grabs any free physical block from the pool and appends it to the block table.
When a request finishes, all of its blocks go back to the pool immediately.

The physical blocks for one request are scattered anywhere in GPU memory. That
means the attention kernel can no longer assume a request's keys and values sit
in one contiguous array. So the team wrote a custom **PagedAttention CUDA
kernel** that, for each query, walks the request's block table, fetches each
block of keys and values from wherever it lives, and computes attention over
them. The indirection costs a little, but the memory savings are enormous.

### The results

With paging, waste was limited to the unfilled part of each request's last
block. The team reported KV cache waste **under 4%**, down from 60–80%. That
meant two to three times as many requests could fit in the same memory, which
meant larger batches, which meant more throughput.

### Sharing: the second win

Paging gave another benefit for free: **sharing**. Because the block table is an
indirection, two requests can point at the **same physical block**.

- **Parallel sampling.** If a user asks for 4 different completions of the same
  prompt, the prompt's KV blocks are computed once and shared by all 4
  sequences. Each block has a **reference count**.
- **Copy-on-write.** When a sequence needs to write into a shared block (because
  its own continuation diverges), the engine copies that block first, exactly
  like an operating system's copy-on-write for forked processes.
- **Beam search**, where many candidate sequences share long common prefixes,
  benefits even more.

### Preemption

What happens when the pool runs out of free blocks because too many requests are
growing at once? PagedAttention borrowed the OS answer again: **evict** someone.
vLLM's scheduler could preempt a request and either **swap** its KV blocks out
to CPU memory (like an OS swapping pages to disk) or simply **drop** them and
**recompute** them later by rerunning prefill, which is often faster than copying.
The preempted request goes back in the queue and resumes when memory frees up.

## 5. vLLM

The team built a complete serving engine around PagedAttention and continuous
batching, and called it **vLLM** (the "v" for virtual). It had been quietly
serving the Vicuna demo and the Chatbot Arena since around April 2023, where
the team reported it let them cut the number of GPUs they used substantially
while handling more traffic.

On **June 20, 2023**, they announced vLLM publicly with a blog post titled
*"vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention,"* and released
the code on GitHub under the Apache 2.0 license. The blog reported up to **24×**
higher throughput than Hugging Face Transformers and up to **3.5×** higher than
Hugging Face's Text Generation Inference (TGI) at the time.

The full paper, ***"Efficient Memory Management for Large Language Model Serving
with PagedAttention,"*** appeared at **SOSP 2023**, one of the most prestigious
operating systems conferences, in October 2023. Its headline comparison was a
**2–4×** throughput improvement over the best prior systems (FasterTransformer
and Orca) at the same latency.

### Why it won

Several things made vLLM the default open-source LLM server within months:

- **It was fast**, measurably and reproducibly.
- **It was easy.** `pip install vllm`, then a few lines of Python, or a
  one-line command to start a server that spoke the **OpenAI API format**, so
  any application written for OpenAI could switch to a self-hosted model by
  changing a URL.
- **It supported many models.** Llama, Mistral, Falcon, MPT, GPT-NeoX, and
  dozens more, loaded directly from Hugging Face model names.
- **It was open and Python-first.** The scheduler and model code were readable
  Python, with performance-critical parts in CUDA. Researchers and companies
  could read it, modify it, and contribute back.

Contributions poured in from companies including Anyscale, IBM, Red Hat, AMD,
NVIDIA, Intel, Google, Meta, and many startups, plus hundreds of individuals.
vLLM became the engine behind many inference APIs and internal deployments. It
was adopted as the default serving backend by a number of cloud platforms. In
2025 it became a hosted project of the PyTorch Foundation.

vLLM wasn't the first to do continuous batching, and it wasn't always the
fastest engine on every benchmark. But it was the first to combine the best
memory management with ease of use and an open community, at exactly the moment
when thousands of companies suddenly needed to serve open LLMs.

## 6. The rivals

vLLM's success drew a crowd. Different engines made different tradeoffs.

### Text Generation Inference (TGI)

**Hugging Face** had been building **TGI** since 2022 to power its own hosted
inference, including the HuggingChat app. It was written in Rust and Python, had
continuous batching, tensor parallelism, and tight integration with the Hugging
Face model hub. TGI quickly adopted PagedAttention-style memory management after
vLLM's release. In July 2023 Hugging Face moved TGI to a more restrictive license
(HFOIL) for commercial use; after community pushback, it returned TGI to Apache
2.0 in April 2024.

### TensorRT-LLM

NVIDIA released **TensorRT-LLM** in October 2023, building on FasterTransformer
and its TensorRT compiler. It compiled models into highly optimized engines for
specific NVIDIA GPUs, with **in-flight batching** (NVIDIA's name for continuous
batching), **paged KV cache**, quantization to INT8, INT4, and **FP8** (supported
in hardware on H100), and kernels tuned by the people who designed the chips. It
was often the fastest option on NVIDIA hardware, at the cost of being harder to
use and only running on NVIDIA GPUs.

### DeepSpeed-FastGen, LMDeploy, LightLLM, and others

Microsoft's **DeepSpeed-FastGen** (November 2023) introduced **Dynamic
SplitFuse**, splitting long prompts and mixing them with decode steps. Shanghai
AI Lab's **LMDeploy** (with its TurboMind engine) and **LightLLM** offered strong
performance, especially popular in China. **MLC-LLM** compiled models to run on
phones, browsers, and many GPU types via the TVM compiler. llama.cpp kept
dominating local inference.

### SGLang and RadixAttention

The most important rival came from the same circle of people. In December 2023,
**Lianmin Zheng**, **Ying Sheng** (both co-authors of the vLLM paper), and
colleagues from Stanford and Berkeley released ***SGLang***.

SGLang started from an observation about how LLMs were actually being used. Many
applications weren't sending independent, one-off prompts. They were sending
**structured programs** of LLM calls: agents calling the model in a loop,
few-shot prompts with the same examples, multi-turn chats where each turn
resends the entire previous conversation, many questions about the same long
document. All of these share long **prefixes**.

vLLM could share KV blocks within a single request's samples. But **across**
requests, each new request recomputed its prefix from scratch, even if an
identical prefix had just been processed.

SGLang's answer was **RadixAttention**. It stores the KV caches of finished
requests in a **radix tree** (a compressed prefix tree) keyed by token sequences,
instead of throwing them away. When a new request arrives, the engine walks the
tree to find the longest prefix already cached, reuses those KV entries, and
only computes the rest. When memory runs low, it evicts the least recently used
leaves of the tree.

```
                       [system prompt: "You are a helpful assistant..."]
                                 /                   \
           ["User: What's RoPE?"]                ["User: Explain KV cache"]
              /             \                              |
   ["Assistant: RoPE is..."]  ["Assistant: Rotary..."]   ["Assistant: The KV..."]
```

For chat, agent, and few-shot workloads, the savings were large: the SGLang
paper reported throughput improvements of up to around 5× on some workloads.

SGLang also included a **frontend language** for writing LLM programs in Python,
and fast **constrained decoding**: forcing the model's output to match a regular
expression or JSON schema using a compressed finite-state machine that could
emit multiple forced tokens at once.

vLLM quickly added its own **automatic prefix caching**, hashing each full KV
block by its token contents (and all the tokens before it) so identical prefix
blocks could be found and reused across requests. Prefix caching became standard
in every serious engine.

SGLang grew into a major engine in its own right, used by large companies and
known for strong performance, particularly on large models, and the two projects
pushed each other forward through 2024 and beyond.

## 7. Chunked prefill

Continuous batching created a new problem. When a long prompt arrives (say,
8,000 tokens), its prefill is a big, compute-heavy operation. If it runs in the
same iteration as dozens of ongoing decode requests, that iteration takes much
longer, and every decoding user sees a **stall**: their stream of tokens pauses
while the big prompt is processed.

Separating prefill and decode into different iterations makes decode users wait
for prefills. Mixing them makes decode slow. Neither is good.

The fix, proposed in the **Sarathi** paper (2023, **Amey Agrawal** and colleagues
at Microsoft Research India and Georgia Tech) and similar to DeepSpeed's Dynamic
SplitFuse, was **chunked prefill**: split a long prompt's prefill into chunks of,
say, 512 tokens, and process one chunk per iteration alongside the ongoing
decodes. Each iteration has a roughly fixed token budget. Long prompts get
processed over several iterations, decode requests keep moving every iteration,
and the GPU stays efficiently loaded because the prefill chunks fill in the
compute that decode alone leaves idle.

Chunked prefill became a default in vLLM and other engines. It's an example of a
recurring pattern in this field: once you start scheduling at the level of
individual iterations, you can carefully pack each iteration with the right mix
of work.

## 8. Faster kernels for decode

FlashAttention was designed for training and prefill, where many queries attend
to many keys. Decode is different: **one** query per sequence attends to a
**long** KV cache. With a batch of few sequences and a long context, there isn't
enough parallel work across queries to keep the GPU busy.

**FlashDecoding** (October 2023, Tri Dao and colleagues) fixed this by also
splitting the work along the **key/value sequence**: different thread blocks
handle different chunks of the KV cache for the same query in parallel, then a
final step combines their partial results using the same online-softmax
rescaling trick. For long contexts, this gave big speedups in decode attention.

**FlashInfer** (2024, from the University of Washington and collaborators,
including **Zihao Ye**) became a library of attention kernels designed
specifically for serving: paged KV caches, variable-length batches, prefix
sharing, and many attention variants, with a flexible design that engines could
plug into. vLLM, SGLang, and others adopted it as a kernel backend.

**OpenAI's Triton** language (by **Philippe Tillet**, first released in 2021)
became a popular way to write custom GPU kernels in Python-like code without
writing raw CUDA, and many engine kernels were written in it.

## 9. Speculative decoding grows up

Speculative decoding (Chapter 8) needed a separate small draft model. Finding a
draft model with the same tokenizer that was fast enough and accurate enough
was often a hassle. A series of methods got rid of the separate model:

- **Lookahead decoding** (LMSYS, November 2023) generated candidate n-grams from
  the model's own previous iterations using a technique based on Jacobi iteration,
  and verified them in parallel.
- **Medusa** (January 2024, **Tianle Cai** and colleagues) added several extra
  **decoding heads** on top of the base model's last hidden state, each trained to
  predict a token further ahead (the next one, the one after, and so on). The
  candidates formed a **tree**, verified in one forward pass using a specially
  shaped attention mask.
- **EAGLE** (January 2024, **Yuhui Li** and colleagues) trained a small,
  one-layer draft head that predicted the base model's next **hidden features**
  rather than tokens directly, which turned out to be much more accurate. EAGLE
  and its successors became some of the most effective speculative methods.
- **Prompt lookup / n-gram speculation**: for tasks like code editing or
  summarization, where the output often copies from the input, just look for the
  last few tokens in the prompt and propose what followed them. It's almost free.

All major engines added speculative decoding support. Its value was greatest at
low batch sizes, where decode is most memory-bound and the GPU has the most idle
compute to spend on verifying guesses.

## 10. Serving many models at once

A company might fine-tune one base model into dozens or hundreds of variants for
different customers or tasks. Serving each as a separate model would be absurdly
expensive.

**LoRA** (low-rank adaptation, **Edward Hu** and colleagues at Microsoft, 2021)
fine-tunes a model by adding small low-rank matrices to its weights, leaving the
base weights untouched. A LoRA adapter might be 0.1% of the model's size.
**Punica** (2023) and **S-LoRA** (November 2023, from the same Berkeley
community) showed how to serve **thousands** of LoRA adapters on one GPU, batching
requests for different adapters together, using custom kernels to apply each
request's own adapter, with adapters paged in and out of GPU memory as needed.
**Multi-LoRA serving** became a standard feature in vLLM and other engines.

## 11. Mixtral and the MoE moment

In December 2023, **Mistral AI** released **Mixtral 8x7B** as open weights, by
posting a magnet link for a torrent on social media with no announcement text.
It was a **mixture-of-experts** model: each layer had 8 expert MLPs, and a router
sent each token to 2 of them. Its total parameter count was about **47 billion**,
but each token used only about **13 billion**. It matched or beat Llama 2 70B and
GPT-3.5 on many benchmarks while running at roughly the speed of a 13B model.

MoE created new problems for inference engines. All the experts' weights must sit
in memory (47B worth), even though each token only uses a fraction. Different
tokens in a batch go to different experts, so the MLP is no longer one big matrix
multiply but many smaller ones of varying sizes, requiring **grouped GEMM**
kernels. And when experts are spread across GPUs, tokens have to be shuffled
between GPUs (**expert parallelism**). These would become much bigger problems
with the giant MoE models of 2024–2025.

## 12. The modern serving stack, circa 2024

By 2024, a production LLM serving engine was a sophisticated system. Its main
parts, nearly all of which were invented between mid-2022 and early 2024:

```
               ┌─────────────────────────────────────────────┐
  HTTP/OpenAI  │  API server: tokenize, chat templates,      │
  requests ───►│  streaming detokenization                   │
               └───────────────┬─────────────────────────────┘
                               ▼
               ┌─────────────────────────────────────────────┐
               │  Scheduler (every iteration):               │
               │   • continuous batching (Orca)              │
               │   • chunked prefill (Sarathi)               │
               │   • preemption when out of blocks           │
               │   • prefix cache lookup (RadixAttention)    │
               └───────────────┬─────────────────────────────┘
                               ▼
               ┌─────────────────────────────────────────────┐
               │  KV cache manager:                          │
               │   • block pool + block tables (PagedAttn)   │
               │   • ref counts, copy-on-write, LRU eviction │
               └───────────────┬─────────────────────────────┘
                               ▼
               ┌─────────────────────────────────────────────┐
               │  Model executor (GPU):                      │
               │   • fused kernels, CUDA graphs              │
               │   • paged attention (FlashAttn/FlashInfer)  │
               │   • quantized weights (AWQ/GPTQ/FP8)        │
               │   • tensor / pipeline / expert parallelism  │
               │   • speculative decoding (EAGLE, Medusa)    │
               └───────────────┬─────────────────────────────┘
                               ▼
                     sampling → token → back to scheduler
```

Every box in that diagram is something forge could grow into.

---

## Forge Connection

**Build a paged KV cache.** Here's the essential data structure, stripped to
its core. This is a block allocator plus block tables, just like vLLM's:

```python
class BlockAllocator:
    def __init__(self, num_blocks):
        self.free = list(range(num_blocks))
        self.refcount = [0] * num_blocks

    def alloc(self):
        if not self.free:
            raise MemoryError("out of KV blocks: preempt someone")
        b = self.free.pop()
        self.refcount[b] = 1
        return b

    def incref(self, b): self.refcount[b] += 1

    def decref(self, b):
        self.refcount[b] -= 1
        if self.refcount[b] == 0:
            self.free.append(b)


class Sequence:
    def __init__(self, seq_id):
        self.seq_id = seq_id
        self.block_table = []   # logical block i -> physical block id
        self.num_tokens = 0


BLOCK_SIZE = 16

def slot_for_next_token(seq, alloc):
    """Return the flat cache slot where this token's K/V should be written."""
    if seq.num_tokens % BLOCK_SIZE == 0:          # last block full (or none yet)
        seq.block_table.append(alloc.alloc())
    block = seq.block_table[-1]
    offset = seq.num_tokens % BLOCK_SIZE
    seq.num_tokens += 1
    return block * BLOCK_SIZE + offset            # "slot mapping"

def free_sequence(seq, alloc):
    for b in seq.block_table:
        alloc.decref(b)
    seq.block_table.clear()
```

The physical cache is one big tensor per layer, shaped something like
`[num_blocks, block_size, n_kv_heads, head_dim]` for K and the same for V.
Each step, you:

1. compute a **slot mapping** (the flat slot index for every new token in the
   batch) and scatter the new K and V into those slots;
2. pass each sequence's **block table** and **length** to the attention kernel,
   which gathers K and V block by block.

You can write a slow but correct version of the gather in plain PyTorch first
(index the cache with the block table, reshape, run normal attention), confirm
it matches your contiguous-cache output exactly, and only then reach for a real
paged attention kernel.

**Your KV cache reset is the first step.** Today, forge likely allocates a cache
and resets it between requests. The path from there to vLLM's design:

1. **Contiguous cache, one request at a time** (reset between requests).
2. **Contiguous cache per slot, static batch** (several requests, wait for all).
3. **Continuous batching**: free one slot and admit a new request mid-flight.
4. **Paged cache**: block pool plus block tables, so slots don't need max-length
   reservations.
5. **Prefix caching**: hash full blocks, reuse them across requests.
6. **Chunked prefill**: cap tokens per iteration and mix prefill with decode.

Each step is a self-contained project, and each one is a real result in the
history above.

**Test against a reference.** Every one of these optimizations should produce
**identical tokens** under greedy decoding to your simplest implementation (up
to floating-point noise). Keep the slow, obviously-correct path around and diff
against it. Most serving bugs are silent: the engine runs, emits plausible text,
and is quietly wrong.

---

*Next: Chapter 10 — Thinking Out Loud (2024–2025). DeepSeek compresses the KV
cache with latent attention and trains a frontier MoE for a fraction of the
expected cost, models learn to reason for thousands of tokens, FlashAttention
meets Hopper, prefill and decode move to separate machines, and the story comes
back to forge.*

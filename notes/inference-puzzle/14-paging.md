# Piece 14 — Paging

> *The fix for the biggest waste in LLM serving was invented in 1962 for a
> computer in Manchester. It took sixty years, and someone who knew both
> operating systems and neural networks, to notice it fit here.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [■] 8 Position
 [■] 9 Scale      [■] 10 Manners  [■] 11 The Wall  [■] 12 Fewer Bytes
 [■] 13 Turns     [■] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

This is the piece in vLLM's name: **PagedAttention**. It's the **block manager** that
stores every request's KV cache in small fixed-size blocks, scattered anywhere in GPU
memory, tracked by a per-request **block table**:

```
Request A: "The quick brown fox jumps over the lazy dog and ..."

logical block 0 (tokens 0–15)   →  physical block 7
logical block 1 (tokens 16–31)  →  physical block 1
logical block 2 (tokens 32–35)  →  physical block 3   (4 of 16 slots used)
```

With it come its offspring: **copy-on-write** sharing, **preemption**, and **prefix
caching**, which lets one request reuse work another request already did.

Every piece before this one has been building toward the moment it clicks into place.
The KV cache (Pieces 6, 7, 11) is the thing that limits how many requests fit on a GPU.
The scheduler (Piece 13) wants to admit and evict requests one token at a time. And the
naive way of storing the cache, one contiguous max-length slab per request, wastes most
of the memory both of them depend on.

## A computer that pretended to have more memory

In the 1950s, a program had to be loaded into one contiguous region of physical memory.
Programmers had to know in advance how much memory they'd need, and when a program was
too big, they had to split it by hand into pieces ("overlays") and write code to shuffle
those pieces between main memory and a slower drum. When several programs ran on one
machine (as time-sharing, Piece 13, soon demanded), memory got fragmented as programs
started and stopped, leaving gaps too small to use.

At the University of Manchester, a team led by **Tom Kilburn** built the **Atlas**
computer, which became operational around 1962 and was among the most powerful computers
of its day. Atlas introduced what its designers called a "one-level store," and what we
now call **virtual memory with paging**:

- Divide physical memory into fixed-size **pages**.
- Give each program a **virtual address space** that looks contiguous to it.
- Keep a **page table** mapping the program's virtual pages to physical pages, which can be
  anywhere, in any order.
- Allocate physical pages **on demand**, only when the program actually touches them, and
  move pages to and from the drum automatically when memory runs short.

With paging there's no external fragmentation (any free page can be used for anything),
internal waste is limited to one partly-filled page per region, and memory is only allocated
when needed. Nearly every operating system since uses it. When your laptop runs more programs
than fit in RAM, it's Atlas's idea at work.

For sixty years it had nothing to do with neural networks.

## The lab that builds infrastructure

UC Berkeley's computer science department has a habit: every five years or so, it starts a lab
around a big systems problem, builds the software that defines the field, and often spins out a
company. The AMPLab (2011–2016) produced **Apache Spark**, which became the dominant engine for
large-scale data processing and led to **Databricks**. The RISELab (2017–2021) produced **Ray**,
a framework for distributed Python and machine learning, which led to **Anyscale**. Its successor,
the **Sky Computing Lab**, launched in 2022.

A common thread through all of them was **Ion Stoica**, a Romanian-born professor who co-founded
both Databricks and Anyscale. His lab had a style: find an infrastructure problem that's about to
become huge, build a system that solves it well, open-source it, and make it easy enough that
everyone adopts it.

In spring 2023 the lab was in an interesting spot. Some of its students, with colleagues at UCSD,
CMU, and Stanford, were part of **LMSYS**, the group that released **Vicuna** and ran the **Chatbot
Arena** (Piece 11). That meant serving several large models to thousands of real users, on a
university's limited GPU budget. The serving systems available were wasteful (Piece 11), and the lab
didn't have GPUs to waste.

## The diagnosis

**Woosuk Kwon**, a PhD student in Stoica's group, and **Zhuohan Li**, along with **Siyuan Zhuang**,
**Ying Sheng**, **Lianmin Zheng**, **Cody Hao Yu**, **Joseph Gonzalez**, **Hao Zhang**, and Stoica, set
out to find where the memory was going.

They profiled serving a 13-billion-parameter model on a 40 GB A100. About 65% of memory went to the
weights. Nearly all the rest went to the KV cache. And the KV cache was a mess. Existing systems stored
each request's cache in one **contiguous** chunk, which caused three kinds of waste:

1. **Reserved slots.** The chunk had to be big enough for the maximum length the request *might* reach,
   because you can't know in advance how many tokens it will generate. Until it produces them, that memory
   is reserved but unused.
2. **Internal fragmentation.** Most requests never reach the maximum. Whatever they don't use is wasted
   for their entire lifetime.
3. **External fragmentation.** As requests of different sizes come and go, free memory breaks into gaps. A
   new request might need a contiguous chunk bigger than any single gap, even when total free memory is
   plenty.

They measured that existing systems used only **20.4% to 38.2%** of their KV cache memory to actually hold
token states. Since the cache limits batch size, and batch size limits throughput (Piece 11), serving systems
were running at a fraction of what the hardware could do.

Anyone who'd taken an operating systems course would recognize those three problems. They're exactly the
problems Atlas solved for program memory in 1962.

## PagedAttention

The Berkeley team treated the KV cache exactly like virtual memory:

| Operating system | PagedAttention |
|---|---|
| Process | Request (sequence) |
| Page | **KV block** (keys and values for a fixed number of tokens, e.g. 16) |
| Byte | Token |
| Page table | **Block table** |
| Physical memory | GPU memory pool of KV blocks |
| Swapping to disk | Swapping blocks to CPU memory |

At startup, the engine looks at how much GPU memory is left after loading the weights and carves nearly
all of it into a pool of fixed-size **physical blocks**, each holding the keys and values for, say, 16
tokens.

Each request gets a **block table** mapping its **logical** blocks (tokens 0–15, 16–31, ...) to **physical**
block numbers. When it generates a token, the engine writes the token's K and V into the next free slot of
its last block. When that block fills, the engine grabs **any** free block from the pool and appends it to the
table. When the request finishes, all its blocks go straight back to the pool.

The blocks for one request can be anywhere in memory, in any order. So the attention kernel (Piece 12) can no
longer assume a request's keys and values sit in one array. The team wrote a **PagedAttention CUDA kernel**
that, for each query, walks the request's block table, fetches each block from wherever it lives, and computes
attention over them. The indirection costs a little. The memory savings are enormous.

Waste was now limited to the unfilled part of each request's last block. The team reported KV cache waste
**under 4%**, down from 60–80%. Two to three times as many requests fit in the same memory: bigger batches,
more throughput.

And it fit Orca's continuous batching (Piece 13) perfectly. A scheduler that admits and retires requests one
token at a time needs memory that can be allocated and freed one block at a time. Paging gave it exactly that.

### Sharing, for free

Paging brought another benefit: **sharing**. Because the block table is an indirection, two requests can point
at the **same physical block**.

- **Parallel sampling.** If a user asks for 4 different completions of the same prompt, the prompt's KV blocks
  are computed once and shared by all 4 sequences. Each block has a **reference count**.
- **Copy-on-write.** When a sequence needs to write into a shared block (because its continuation diverges),
  the engine copies that block first, exactly like an operating system's copy-on-write when a process forks.
- **Beam search** (Piece 1), with many candidates sharing long prefixes, benefits even more.

### Preemption

What happens when the pool runs out because too many requests are growing at once? The OS answer again: **evict**
someone. vLLM's scheduler could preempt a request and either **swap** its blocks out to CPU memory (like swapping
pages to disk) or simply **drop** them and **recompute** them later by rerunning prefill, which is often faster than
copying. The preempted request goes back in the queue and resumes when memory frees up. This is what makes the
scheduler's optimism (Piece 13) safe.

## vLLM

The team built a complete serving engine around PagedAttention and continuous batching and called it **vLLM** (the
"v" for virtual). It had been quietly serving the Vicuna demo and the Chatbot Arena since around April 2023, where the
team reported it let them substantially cut the GPUs they used while handling more traffic.

On **June 20, 2023**, they announced it publicly with a blog post, *"vLLM: Easy, Fast, and Cheap LLM Serving with
PagedAttention,"* and released the code under the Apache 2.0 license. The blog reported up to **24×** higher
throughput than Hugging Face Transformers and up to **3.5×** higher than Hugging Face's Text Generation Inference at
the time. The full paper, ***"Efficient Memory Management for Large Language Model Serving with PagedAttention,"***
appeared at **SOSP 2023**, one of the most prestigious operating-systems conferences, in October, reporting **2–4×**
higher throughput than the best prior systems (FasterTransformer and Orca) at the same latency.

It's fitting that the paper went to an operating-systems conference. It isn't really an AI paper. It's an OS paper
about a new kind of process.

### Why it won

vLLM became the default open-source LLM server within months, for reasons that were as much about design as speed:

- **It was fast**, measurably and reproducibly.
- **It was easy.** `pip install vllm`, a few lines of Python, or one command to start a server that spoke the
  **OpenAI API format**, so any app written for OpenAI could switch to a self-hosted model by changing a URL.
- **It supported many models**, loaded directly from Hugging Face names: Llama, Mistral, Falcon, MPT, GPT-NeoX, and
  dozens more.
- **It was open and Python-first.** The scheduler and model code were readable Python, with performance-critical parts
  in CUDA. Anyone could read it, change it, and contribute back.

Contributions poured in from companies including Anyscale, IBM, Red Hat, AMD, NVIDIA, Intel, Google, Meta, and many
startups, plus hundreds of individuals. vLLM became the engine behind many inference APIs and internal deployments,
and in 2025 it became a hosted project of the PyTorch Foundation.

It wasn't the first to do continuous batching, and it wasn't always the fastest on every benchmark. But it was the
first to combine the best memory management with ease of use and an open community, at exactly the moment thousands of
companies suddenly needed to serve open models (Piece 11).

## The rivals

Success drew a crowd, and the competition pushed everyone forward.

**Text Generation Inference (TGI).** Hugging Face had been building TGI since 2022 to power its own hosted inference
and the HuggingChat app: Rust and Python, continuous batching, tensor parallelism, tight hub integration. It adopted
PagedAttention-style memory management soon after vLLM's release. In July 2023 Hugging Face moved TGI to a more
restrictive license (HFOIL) for commercial use; after community pushback, it returned to Apache 2.0 in April 2024.

**TensorRT-LLM.** NVIDIA released it in October 2023, building on FasterTransformer and its TensorRT compiler. It
compiled models into engines optimized for specific NVIDIA GPUs, with in-flight batching, a paged KV cache,
quantization to INT8, INT4, and **FP8** (supported in hardware on H100), and kernels tuned by the people who designed
the chips. Often the fastest option on NVIDIA hardware, at the cost of being harder to use and NVIDIA-only.

**Others.** Microsoft's **DeepSpeed-FastGen** (Dynamic SplitFuse, Piece 13). Shanghai AI Lab's **LMDeploy** (with its
TurboMind engine) and **LightLLM**, popular in China. **MLC-LLM**, compiling models to phones, browsers, and many GPU
types via the TVM compiler. And llama.cpp (Piece 11) kept dominating local inference.

### SGLang and the radix tree

The most important rival came from the same circle of people. In December 2023 **Lianmin Zheng** and **Ying Sheng**,
both co-authors of the vLLM paper, with colleagues from Stanford and Berkeley, released ***SGLang***.

SGLang started from how LLMs were actually being used. Many applications weren't sending independent, one-off prompts.
They sent **structured programs** of LLM calls: agents calling the model in a loop, few-shot prompts with the same
examples (Piece 9), multi-turn chats that resend the whole conversation every turn, many questions about one long
document, and millions of requests that all begin with the same system prompt (Piece 10). All of these share long
**prefixes**.

vLLM shared blocks *within* a request's samples. But **across** requests, each new one recomputed its prefix from
scratch, even if an identical prefix had just been processed.

SGLang's answer was **RadixAttention**. Instead of throwing away a finished request's cache, keep it in a **radix
tree** (a compressed prefix tree) keyed by token sequences. When a new request arrives, walk the tree to find the
longest prefix already cached, reuse those KV entries, and compute only the rest. When memory runs low, evict the least
recently used leaves.

```
                       [system prompt: "You are a helpful assistant..."]
                                 /                   \
           ["User: What's RoPE?"]                ["User: Explain KV cache"]
              /             \                              |
   ["Assistant: RoPE is..."]  ["Assistant: Rotary..."]   ["Assistant: The KV..."]
```

For chat, agent, and few-shot workloads the savings were large; the SGLang paper reported up to around 5× throughput
on some workloads. SGLang also included a **frontend language** for writing LLM programs in Python, and fast
**constrained decoding**: forcing output to match a regular expression or JSON schema using a compressed finite-state
machine that could emit several forced tokens at once.

vLLM quickly added **automatic prefix caching**: hash each **full** block by its token contents *and all the tokens
before it*, so identical prefix blocks can be found and reused across requests. (Including the preceding tokens in the
hash is essential: the same 16 tokens at a different place in a conversation have different keys and values, because
of attention to earlier tokens and RoPE positions, Piece 8.) Prefix caching became standard in every serious engine.

Structured output got its own specialists too. Libraries like **Outlines** (2023) and **XGrammar** (2024, from CMU and the
MLC team) made grammar-constrained generation fast enough to be on by default, so models could reliably produce valid
JSON for tools and agents.

SGLang grew into a major engine in its own right, used by large companies and known for strong performance, particularly
on very large models, and vLLM and SGLang have pushed each other forward ever since.

## The modern serving stack

By 2024, the pieces had locked together into a recognizable shape:

```
               ┌─────────────────────────────────────────────┐
  HTTP/OpenAI  │  API server: chat template, tokenize,       │   Pieces 5, 10
  requests ───►│  streaming detokenization                   │
               └───────────────┬─────────────────────────────┘
                               ▼
               ┌─────────────────────────────────────────────┐
               │  Scheduler (every iteration):               │   Piece 13
               │   • continuous batching (Orca)              │
               │   • chunked prefill (Sarathi)               │
               │   • preemption when out of blocks           │
               │   • prefix cache lookup (RadixAttention)    │
               └───────────────┬─────────────────────────────┘
                               ▼
               ┌─────────────────────────────────────────────┐
               │  KV cache manager:                          │   Piece 14
               │   • block pool + block tables (PagedAttn)   │
               │   • ref counts, copy-on-write, LRU eviction │
               └───────────────┬─────────────────────────────┘
                               ▼
               ┌─────────────────────────────────────────────┐
               │  Model executor (GPU):                      │   Pieces 2–8, 4, 12
               │   • fused kernels, CUDA graphs              │
               │   • paged attention (FlashAttn/FlashInfer)  │
               │   • quantized weights (AWQ/GPTQ/FP8)        │   Piece 11
               │   • tensor / pipeline / expert parallelism  │   Pieces 4, 16
               │   • speculative decoding                    │   Piece 15
               └───────────────┬─────────────────────────────┘
                               ▼
                     sampling → token → back to scheduler          Piece 1
```

## Where this piece fits

Paging is the piece that made the engine half of the puzzle into a single picture. Before it, the scheduler (Piece 13)
and the memory were fighting: continuous batching wanted to admit and retire requests freely, and contiguous allocation
made that wasteful. After it, they fit perfectly. The block table is also the interface between the scheduler and the
attention kernel (Piece 12): the scheduler decides which blocks a request owns, and the kernel reads them.

And it turned the KV cache from a temporary buffer into a **shared, reusable resource**. That's what makes prefix
caching possible, and prefix caching is what made the next generation of workloads (agents, long system prompts,
multi-turn chat, and, in Piece 16, reasoning models sampling many attempts) affordable.

---

## Forge Connection

**A block allocator and block tables.**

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

The physical cache is one big tensor per layer, shaped like `[num_blocks, block_size, n_kv_heads, head_dim]` for K and
the same for V. Each step:

1. compute a **slot mapping** (the flat slot for every new token in the batch) and scatter the new K and V into those
   slots;
2. pass each sequence's **block table** and **length** to attention, which gathers K and V block by block.

**Start with a slow gather.** Before writing a paged attention kernel, gather each sequence's blocks into a contiguous
tensor in plain PyTorch, run your existing attention, and confirm the output exactly matches your old contiguous-cache
engine under greedy decoding. Only then optimize.

**Prefix caching, sketched.**

```python
def block_hash(prev_hash, block_token_ids):
    return hash((prev_hash, tuple(block_token_ids)))   # chained: depends on everything before

cache_index = {}   # hash -> physical block id (refcounted; evict LRU when refcount hits 0)
```

When a request arrives, hash its prompt block by block; for each **full** block whose hash is in `cache_index`, reuse
the physical block (incref) instead of computing it, and start prefill after the last reused block. Never reuse a
partially filled block.

**The ladder, again.** Your engine's path through this piece: contiguous cache with reset → per-slot caches with
continuous batching → block pool and block tables → prefix caching. Each rung should produce identical greedy outputs to
the one before.

---

*Next: Piece 15 — Guessing Ahead. If the big model has to read all its weights for every token anyway, why not have a
small model guess the next few and check them all at once?*

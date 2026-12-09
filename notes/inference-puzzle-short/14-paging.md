# Piece 14 — Paging

> *The fix for the biggest waste in LLM serving was invented in 1962 for a computer
> in Manchester. It took sixty years for someone to notice it fit here.*

## The piece

**PagedAttention**, the piece in vLLM's name: a **block manager** that stores each request's KV cache in
small fixed-size blocks, anywhere in GPU memory, tracked by a per-request **block table**:

```
Request A:  logical block 0 (tokens 0–15)  → physical block 7
            logical block 1 (tokens 16–31) → physical block 1
            logical block 2 (tokens 32–35) → physical block 3   (4 of 16 used)
```

With it come **copy-on-write** sharing, **preemption**, and **prefix caching**. Every earlier piece builds
toward this click: the KV cache limits batch size (11), the scheduler wants to allocate and free one token at a
time (13), and contiguous max-length slabs wasted most of the memory both depend on.

## A computer that pretended to have more memory

In the 1950s a program needed one contiguous block of memory, sized in advance; oversize programs were split by
hand into "overlays." With several programs sharing a machine, memory fragmented. At the University of Manchester,
**Tom Kilburn**'s team built the **Atlas** (operational around 1962), which introduced **virtual memory with
paging**: fixed-size **pages**, a **page table** mapping each program's contiguous-looking addresses to pages anywhere
in physical memory, allocation **on demand**, and automatic movement to and from a drum. No external fragmentation, at
most one partly filled page of waste per region. Nearly every OS since uses it. For sixty years it had nothing to do with
neural networks.

## The lab that builds infrastructure

Berkeley has a habit of starting labs around big systems problems: the **AMPLab** produced **Apache Spark** (and
Databricks); the **RISELab** produced **Ray** (and Anyscale); the **Sky Computing Lab** began in 2022. The common thread is
**Ion Stoica**, whose style is to find the infrastructure problem about to explode, solve it well, open-source it, and make it
easy.

In spring 2023 some of his students were part of **LMSYS**, serving **Vicuna** and the **Chatbot Arena** to thousands of
users on a university GPU budget (Piece 11), with wasteful serving software.

## The diagnosis

**Woosuk Kwon** and **Zhuohan Li**, with Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang,
and Stoica, profiled a 13B model on a 40 GB A100: about 65% weights, nearly all the rest KV cache. Contiguous per-request
allocation caused three wastes: **reserved slots** for tokens not yet generated, **internal fragmentation** from requests
that stop short of the maximum, and **external fragmentation** from gaps between allocations. Only **20.4–38.2%** of KV memory
held real token data.

Those are precisely the problems Atlas solved in 1962.

## PagedAttention

| Operating system | PagedAttention |
|---|---|
| Process | Request |
| Page | KV block (e.g. 16 tokens) |
| Page table | Block table |
| Physical memory | Pool of KV blocks |
| Swap to disk | Swap blocks to CPU memory |

At startup the engine carves free GPU memory into a pool of blocks. Each new token's K and V go into the next slot of the
request's last block; when it fills, grab **any** free block; when the request finishes, return them all. Because blocks are
scattered, the team wrote a **PagedAttention kernel** that walks the block table to gather keys and values. Waste fell
**below 4%**: two to three times as many requests per GPU. And it matched Orca's continuous batching perfectly, since a
scheduler working one token at a time needs memory managed one block at a time.

**Sharing came free.** Through the block table, requests can point at the same physical block. Parallel samples of one
prompt share its blocks via **reference counts**; a sequence that diverges **copies on write**, like a forked process;
**beam search** shares long prefixes.

**Preemption** became cheap: when the pool runs dry, evict a request by **swapping** its blocks to CPU memory or **dropping**
and later **recomputing** them (often faster). The scheduler's optimism (Piece 13) became safe.

## vLLM

The team built an engine around PagedAttention and continuous batching and named it **vLLM** ("v" for virtual). It had served
Vicuna and the Arena since around April 2023. On **June 20, 2023** they released it (Apache 2.0) with a blog reporting up to
**24×** the throughput of Hugging Face Transformers and up to **3.5×** that of TGI. The **SOSP 2023** paper, at a top
operating-systems conference (fittingly, since it's really an OS paper about a new kind of process), reported **2–4×** over
FasterTransformer and Orca.

It won because it was fast, **easy** (`pip install vllm`, an **OpenAI-compatible server**, models loaded straight from
Hugging Face), and **open and readable** (Python scheduler, CUDA kernels). Contributors poured in from Anyscale, IBM, Red Hat,
AMD, NVIDIA, Intel, Google, Meta, startups, and hundreds of individuals. In 2025 it became a PyTorch Foundation project.

## The rivals

- **TGI** (Hugging Face, Rust + Python), which adopted paged memory, briefly moved to a restrictive license in 2023, and
  returned to Apache 2.0 in 2024.
- **TensorRT-LLM** (NVIDIA, October 2023): compiled engines per GPU, in-flight batching, paged KV, FP8. Often fastest on
  NVIDIA hardware, harder to use.
- **DeepSpeed-FastGen**, **LMDeploy**, **LightLLM**, **MLC-LLM**, and llama.cpp for local use.

The most important rival came from the same circle. In December 2023 **Lianmin Zheng** and **Ying Sheng** (vLLM co-authors)
released ***SGLang***. Real workloads share long **prefixes** across requests: system prompts, few-shot examples, multi-turn
chats resent every turn, agents looping. SGLang's **RadixAttention** keeps finished requests' caches in a **radix tree**
keyed by tokens, reuses the longest cached prefix for each new request, and evicts least-recently-used leaves. It reported up
to about 5× on some workloads, plus a frontend language and fast **constrained decoding** for regexes and JSON.

vLLM added **automatic prefix caching**: hash each full block by its tokens **and everything before it** (the same tokens later
in a conversation have different keys because of attention and RoPE). Prefix caching became standard everywhere. Grammar
engines like **Outlines** and **XGrammar** made structured output fast enough to leave on.

## The modern stack

```
API server: template, tokenize, stream detok        Pieces 5, 10
Scheduler: continuous batching, chunked prefill,    Piece 13
           preemption, prefix lookup
KV manager: block pool, block tables, refcounts,    Piece 14
            copy-on-write, LRU eviction
Executor: fused kernels, CUDA graphs, paged         Pieces 2–8, 12
          attention, quantization, parallelism,     Pieces 4, 11, 16
          speculative decoding                      Piece 15
→ sampling → back to the scheduler                  Piece 1
```

## Where this piece fits

Paging made the engine half one picture. Before it, continuous batching and contiguous memory fought; after it, they fit. The
block table is the interface between scheduler and kernel. And it turned the KV cache into a **shared, reusable resource**,
which is what made agents, long system prompts, and (Piece 16) many-sample reasoning affordable.

---

## Forge Connection

```python
BLOCK = 16
class Alloc:
    def __init__(self, n): self.free, self.ref = list(range(n)), [0] * n
    def alloc(self):
        if not self.free: raise MemoryError("preempt someone")
        b = self.free.pop(); self.ref[b] = 1; return b
    def decref(self, b):
        self.ref[b] -= 1
        if self.ref[b] == 0: self.free.append(b)

def slot_for_next_token(seq, a):
    if seq.num_tokens % BLOCK == 0: seq.block_table.append(a.alloc())
    slot = seq.block_table[-1] * BLOCK + seq.num_tokens % BLOCK
    seq.num_tokens += 1
    return slot
```

Cache per layer: `[num_blocks, BLOCK, n_kv_heads, head_dim]` for K and V. Each step, scatter new K/V into their slots, and pass
block tables and lengths to attention. First gather blocks into contiguous tensors in plain PyTorch and confirm identical greedy
output to your old cache; only then write a paged kernel. For prefix caching, chain hashes (`hash((prev_hash, block_tokens))`)
and reuse only **full** blocks.

## Worked Example: blocks, sharing, and a prefix hit

Block size 16 tokens, pool of 10 physical blocks (0–9), all free.

**Request A arrives with a 40-token prompt.** It needs ⌈40/16⌉ = 3 blocks. The allocator hands out, say, 9, 8, 7. A's block table: [9, 8,
7]. Block 7 holds tokens 32–39, with 8 of its 16 slots used. As A generates, tokens 40–47 fill block 7; at token 48 A gets a new block,
say 6.

**Request B arrives with a 20-token prompt.** It gets blocks [5, 4]; block 4 holds 4 tokens. Blocks 3, 2, 1, 0 remain free.

**A finishes.** Blocks 9, 8, 7, 6 go back to the pool immediately. With contiguous allocation and a 2,048-token maximum, A would have held
2,048 slots the whole time, and B would have needed another 2,048, far more than this pool. Here, waste is just the unused slots in each
request's last block.

**Parallel sampling.** Request C asks for 3 completions of one 32-token prompt. The prompt fills exactly 2 blocks, say [3, 2], computed
once. All three sequences point to [3, 2], with reference count 3. Each gets its own new block for its first generated token. Memory for
the prompt: 2 blocks instead of 6.

**Copy-on-write.** If C's prompt had been 30 tokens, block 2 would be partly full (14 tokens) and shared. When sequence 1 writes its first
generated token into block 2's slot 14, the engine sees the reference count is 3, copies block 2 to a free block, points sequence 1's table
at the copy, and decrements block 2's count. The other two sequences keep sharing the original until they write too.

**Prefix caching.** Request D arrives with the same 32-token system prompt as C, then a different question. The engine hashes D's first
block (tokens 0–15, chained from an empty hash) and finds it in the index: block 3. Same for tokens 16–31: block 2. D's table starts as [3,
2] with both reference counts incremented, and prefill begins at token 32. D skips 32 tokens of prefill work and uses no new memory for
them.

**Why the hash is chained.** If D's tokens 16–31 matched C's tokens 16–31 but its tokens 0–15 were different, the keys and values for
16–31 would differ, because each token's keys depend on attention to all earlier tokens and on its RoPE position. Chaining each block's hash
with the previous block's hash ensures a hit only when the **entire prefix** matches.

**Preemption.** When the pool is empty and A needs a new block, the scheduler picks a victim, frees its blocks (or copies them to CPU memory),
and requeues it. The block table makes this cheap: the victim's blocks are just numbers to give back.

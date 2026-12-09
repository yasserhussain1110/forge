# The Inference Puzzle — Short Edition

*How eighty years of ideas fit together into a modern inference engine like vLLM, in about 100 pages.*

This is the condensed edition of [The Inference Puzzle](../inference-puzzle/README.md) (~190 pages). It keeps the same
structure: a prologue showing one request travelling through vLLM, then one chapter per **piece** of the engine, then a
finale that puts the puzzle together. The stories are tighter, and every chapter adds a **Worked Example** that walks
through that piece with real numbers.

Each chapter has three parts:
- **The story:** how the piece came to exist, usually built for some other problem.
- **Where this piece fits:** what it connects to in the rest of the puzzle.
- **Forge Connection** and **Worked Example:** the piece in code and in numbers.

| | Piece | In the engine | Worked example |
|---|---|---|---|
| 0 | [Prologue — One Request](00-prologue.md) | The picture on the box | The request's memory, time, and throughput |
| 1 | [The Loop](01-the-loop.md) | Generate loop, sampler | One sampling step with temperature and top-p |
| 2 | [The Weights](02-the-weights.md) | The checkpoint | A perceptron learns AND, fails at XOR |
| 3 | [Learning](03-learning.md) | Forward-only inference | Gradient descent and backprop by hand |
| 4 | [The Engine Room](04-the-engine-room.md) | The GPU | Compute-bound or memory-bound? |
| 5 | [Words as Numbers](05-words-as-numbers.md) | Tokenizer, embeddings, detokenizer | BPE merges; streaming "café 世界" |
| 6 | [Memory in a Sequence](06-memory-in-a-sequence.md) | Residual stream; why a KV cache | Vanishing gradients; RNN state vs KV cache |
| 7 | [Attention](07-attention.md) | The transformer block | Attention on three tokens by hand |
| 8 | [Position](08-position.md) | RoPE | Rotating one dimension pair; the classic bugs |
| 9 | [Scale](09-scale.md) | Model size | GPT-3 vs Chinchilla vs Llama-3-8B |
| 10 | [Manners](10-manners.md) | Chat template, stop tokens | What the model actually sees |
| 11 | [The Wall](11-the-wall.md) | Memory-bound decode | How many users fit, and how fast |
| 12 | [Moving Fewer Bytes](12-moving-fewer-bytes.md) | Attention kernels | Counting attention's bytes |
| 13 | [Taking Turns](13-taking-turns.md) | Scheduler | Static vs continuous batching, step by step |
| 14 | [Paging](14-paging.md) | Block manager, prefix cache | Blocks, sharing, and a prefix hit |
| 15 | [Guessing Ahead](15-guessing-ahead.md) | Speculative decoding | Is speculation worth it? |
| 16 | [Experts and Thinkers](16-experts-and-thinkers.md) | MoE, MLA, reasoning | Three ways to store a long thought |
| 17 | [The Picture on the Box](17-the-picture-on-the-box.md) | The whole engine | Your first three engine milestones |

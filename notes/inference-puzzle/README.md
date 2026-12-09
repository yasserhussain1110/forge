# The Inference Puzzle

*How eighty years of ideas fit together into a modern inference engine like vLLM.*

The book is built like a jigsaw puzzle. The prologue shows the picture on the box: one
chat request travelling through vLLM. Each chapter after that is one **piece** of that
picture. It tells how the piece came to exist, who made it, and what problem they were
actually trying to solve (usually not this one). Then it shows where the piece locks into
its neighbors. Every chapter ends with a **Forge Connection** that shows the piece in code.

Pieces 1–10 make up the **model**, the thing being run. Pieces 11–16 make up the
**engine**, which runs the model fast for many people at once. Piece 4, the GPU, sits
under all of it. Piece 17 puts the whole puzzle together.

| | Piece | What it is in the engine | Stories |
|---|---|---|---|
| 0 | [Prologue — One Request](00-prologue-one-request.md) | The picture on the box | A request through vLLM, end to end |
| 1 | [The Loop](01-the-loop.md) | Generate loop, sampler, stop tokens | Markov, Shannon, Turing, ELIZA, search, sampling, Elman → GPT-2 |
| 2 | [The Weights](02-the-weights.md) | The checkpoint; every linear layer | McCulloch & Pitts, Hebb, Rosenblatt, symbolic AI, *Perceptrons*, both winters, expert systems, Cyc |
| 3 | [Learning](03-learning.md) | Why inference is forward-only | Widrow & Hoff, backprop ×3, PDP, LeCun, SVMs, CIFAR, ReLU/Adam/norms, frameworks |
| 4 | [The Engine Room](04-the-engine-room.md) | The GPU | Lisp machines, Deep Blue, GeForce, CUDA, ImageNet, AlexNet, the auction, TPU, tensor parallelism |
| 5 | [Words as Numbers](05-words-as-numbers.md) | Tokenizer, embeddings, LM head, detokenizer | Bengio's neural LM, Netflix Prize, word2vec, BPE, byte-level tokens, half-characters |
| 6 | [Memory in a Sequence](06-memory-in-a-sequence.md) | Residual stream; why a KV cache | RNNs, vanishing gradients, LSTM, ResNet, translation from Georgetown to seq2seq |
| 7 | [Attention](07-attention.md) | The transformer block | Bahdanau, GNMT, the eight Transformer authors, GPT vs BERT, pre-norm, RMSNorm, SwiGLU, MQA |
| 8 | [Position](08-position.md) | RoPE | Sinusoids, learned and relative positions, Jianlin Su's blog, long-context scaling |
| 9 | [Scale](09-scale.md) | Model config; why this size | Jelinek, Candide, Google's data, the bitter lesson, GPT-2/3, scaling laws, EleutherAI, Chinchilla |
| 10 | [Manners](10-manners.md) | Chat template; the demand | Turing's child machine, TD-Gammon, AlphaGo, RLHF, InstructGPT, ChatGPT |
| 11 | [The Wall](11-the-wall.md) | Memory-bound decode; the KV cache | Arithmetic intensity, GQA, early servers, quantization, the LLaMA leak, llama.cpp |
| 12 | [Moving Fewer Bytes](12-moving-fewer-bytes.md) | Attention kernels, fusion | FlashAttention 1–3, online softmax, CUDA graphs, Triton, FlashDecoding, FlashInfer |
| 13 | [Taking Turns](13-taking-turns.md) | The scheduler | Time-sharing (1961), Orca, chunked prefill, disaggregation, multi-LoRA |
| 14 | [Paging](14-paging.md) | Block manager, prefix cache | Atlas (1962), Berkeley's labs, PagedAttention, vLLM, TGI, TensorRT-LLM, SGLang |
| 15 | [Guessing Ahead](15-guessing-ahead.md) | Speculative decoding | Branch prediction, draft-and-verify, Medusa, EAGLE, prompt lookup |
| 16 | [Experts and Thinkers](16-experts-and-thinkers.md) | MoE, MLA, reasoning workloads | Mixtral, DeepSeek V2/V3/R1, o1, GRPO, Mamba |
| 17 | [The Picture on the Box](17-the-picture-on-the-box.md) | The whole engine | The request again, with every piece named; where forge sits |

The first version of this history, told in date order, is in [../ai-history/](../ai-history/README.md).

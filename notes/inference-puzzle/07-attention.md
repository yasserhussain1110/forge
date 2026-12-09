# Piece 7 — Attention

> *The central piece of the puzzle was cut in two stages: first as a patch to
> help a translation model look back at its source sentence, and then, three
> years later, as the whole machine.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [ ] 8 Position
 [ ] 9 Scale      [ ] 10 Manners  [ ] 11 The Wall  [ ] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

This is the piece the rest of the puzzle is built around: the **transformer block**,
and inside it, **attention**.

```python
q, k, v = x @ Wq, x @ Wk, x @ Wv
scores  = (q @ k.T) / sqrt(head_dim)
weights = softmax(scores + causal_mask)
out     = weights @ v
```

Four lines. Every token produces a **query** (what am I looking for?), a **key** (what
do I contain?), and a **value** (what do I hand over if you look at me?). Each token's
query is compared with every earlier token's key; the scores become weights; the
output is a weighted blend of values.

It's the place in the model where tokens talk to each other. And it's the reason for
almost everything in the engine half of the puzzle: the keys and values have to be
kept around for every past token (the **KV cache**, Piece 11), and computing attention
efficiently over a long history is its own field (Piece 12).

## Looking back

Piece 6 left translation stuck behind a bottleneck: seq2seq crammed a whole source
sentence into one vector.

The fix came from **Yoshua Bengio**'s lab in Montreal. **Dzmitry Bahdanau**, a young
researcher visiting from Germany, with **Kyunghyun Cho** and Bengio, posted ***"Neural
Machine Translation by Jointly Learning to Align and Translate"*** in September 2014
(published at ICLR 2015).

The idea was to stop compressing. Keep the encoder's hidden state for **every** source
word. Then, at each step of decoding, let the decoder **look back** over all of them
and decide which matter right now. For each source position, compute a score for how
well it matches what the decoder currently needs; turn the scores into weights with a
softmax (positive, summing to 1); take the weighted average of the source states. That
**context vector** is fed into the decoder for this step.

```
for each decoder step t:
    scores_i  = score(decoder_state_t, encoder_state_i)   # for every source i
    weights_i = softmax(scores)_i
    context_t = Σ_i weights_i * encoder_state_i
    next word = decoder(decoder_state_t, context_t, previous word)
```

When translating "chat," the weights concentrate on "cat." When translating "assis,"
on "sat." The model learns these **alignments** by itself. You could draw the weights as
a heat map and watch the model align the two sentences, including reordering words for
languages with different word order.

Bahdanau later recalled getting the idea while thinking about how human translators
work. They don't memorize a whole sentence and then write the translation. They move
their eyes back and forth between the source and what they're writing.

Bahdanau's scoring function was a small neural network. In 2015 **Minh-Thang Luong** and
colleagues at Stanford tried simpler options, including the plain **dot product** of the
decoder and encoder states. Simple dot products worked well, and they're just matrix
multiplication, which is what GPUs want (Piece 4).

### Attention in production

Attention-based translation improved quickly. In September 2016 Google announced **Google
Neural Machine Translation (GNMT)**: an 8-layer LSTM encoder and 8-layer LSTM decoder with
attention, residual connections between layers, and a vocabulary of **wordpieces** (Piece
5). Google reported that it substantially reduced translation errors compared to its
phrase-based statistical system in human evaluations, and began switching languages over.
The decade-old statistical system was replaced. Machine translation, the problem that had
humiliated AI in the 1966 ALPAC report, was handled by neural networks for hundreds of
millions of users. GNMT was expensive to run, and Google served it on its new inference
chip, the TPU (Piece 4).

But GNMT was still built on LSTMs. Attention was an add-on: the decoder attended to the
encoder, and recurrence did the real work of processing each sentence, one word at a time.

## What if it's all you need?

In 2016 **Jakob Uszkoreit**, a researcher at Google, had an idea his colleagues mostly
found unpromising, including, reportedly, his own father, the computational linguist
**Hans Uszkoreit**. The idea was **self-attention**: instead of reading a sentence word by
word with an LSTM, let every word look directly at every other word in the same sentence,
all at once, and decide which ones matter to it. Use attention not to connect two
sentences but *within* one, as the main mechanism, and drop the LSTM entirely.

Why would that help? **Speed.** An LSTM processes position 50 only after positions 1
through 49 (Piece 6). On a GPU, which wants to do thousands of things at once, that
sequential chain is a terrible fit. Self-attention computes the relationships between all
pairs of positions in parallel, as matrix multiplications. The worry was that without
recurrence the model would lose word order and the ability to build up meaning step by
step. Few people thought it would match LSTMs.

## The eight

The paper that settled the question had eight authors, marked as equal contributors and
listed in randomized order:

- **Ashish Vaswani** and **Niki Parmar**, who designed and implemented the architecture and
  ran many of the experiments,
- **Jakob Uszkoreit**, who proposed replacing RNNs with self-attention,
- **Noam Shazeer**, a longtime Google engineer famous for making models work, who proposed
  scaled dot-product attention, multi-head attention, and the parameter-free position
  representation, and rewrote much of the code,
- **Llion Jones**, who worked on the codebase, efficient inference, and visualizations,
- **Aidan Gomez**, an undergraduate intern from the University of Toronto, and **Łukasz
  Kaiser**, who together built **Tensor2Tensor**, the library the work was done in,
- **Illia Polosukhin**, who worked on early versions of the model.

As later reconstructed by journalists, the project was a loose group that formed in the
hallways and on internal chat at Google Brain in late 2016 and early 2017, racing toward
the deadline for the NIPS conference in May 2017. Shazeer reportedly joined after
overhearing a conversation, decided the idea was worth his time, and then rewrote and tuned
the model until results got dramatically better.

Uszkoreit named the architecture the **Transformer** because he liked how it sounded. The
title came from Llion Jones, a play on the Beatles song "All You Need Is Love": ***"Attention
Is All You Need."*** It went up on arXiv in June 2017 and appeared at NIPS that December.

## Inside the block

The Transformer was an encoder-decoder for translation, like seq2seq. But both halves were
built from the same block, stacked six times, with no recurrence and no convolution.

### Scaled dot-product attention

The core operation, stated in the paper as one equation:

```
Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V
```

Each token's representation is multiplied by three learned matrices to get its query, key,
and value. The score between tokens *i* and *j* is the dot product of *i*'s query and *j*'s
key, divided by the square root of the key dimension, then softmaxed.

Why divide by √d_k? With many dimensions, dot products get large in magnitude. Large inputs
push the softmax into a region where nearly all the weight goes to one position and the
gradients become tiny. Dividing keeps the scores in a reasonable range. It's a small detail,
and if you forget it in an engine, attention gets far too sharp and the output degrades.

### Many heads

Rather than one attention over the full width, the Transformer splits the vectors into
several smaller **heads** (eight in the base model) and runs attention in each separately.
Each head can learn its own kind of relationship: one might track which noun a pronoun refers
to, another the previous word, another a verb's subject. The heads' outputs are concatenated
and mixed by one more matrix:

```
head_i       = Attention(X W_Qi, X W_Ki, X W_Vi)
MultiHead(X) = concat(head_1, ..., head_h) W_O
```

### The rest of the block

Each layer had two sublayers: multi-head attention, and a **position-wise feed-forward
network** (two linear layers with a ReLU between, applied to each position independently).
Each sublayer was wrapped in a **residual connection** (Piece 6) and followed by **layer
normalization** (Piece 3):

```
x = LayerNorm(x + MultiHeadAttention(x))
x = LayerNorm(x + FeedForward(x))
```

The base model: width (d_model) 512, feed-forward inner size 2,048, 8 heads, 6 layers each in
encoder and decoder.

### The causal mask

In the decoder, a token mustn't see the future, because at generation time the future
doesn't exist yet. Before the softmax, the scores for all later positions are set to −∞, so
they get zero weight. This let the decoder **train on whole sentences in parallel** while
behaving as if it generated one token at a time. It's the trick that makes transformer
training fast, and it's the reason the engine can **prefill** an entire prompt in one pass
(Piece 11).

### Position, left for later

Attention by itself doesn't care about order: shuffle the input tokens and each gets the
same outputs, shuffled. "Dog bites man" and "man bites dog" would look identical. The paper
fixed this by adding fixed sinusoidal **positional encodings** to the embeddings. That fix
has its own piece, and its own better replacement (Piece 8).

### The results

On the WMT 2014 English-to-German benchmark, the big Transformer scored **28.4 BLEU**,
beating the previous best results, ensembles included, by more than 2 points. On
English-to-French, a new single-model record. And it was **cheap to train**: the base model
in about **12 hours on 8 NVIDIA P100 GPUs**, the big one in **3.5 days**.

The paper ended by noting plans to apply attention to other tasks and modalities, and to
make generation less sequential. It didn't predict chatbots. It was a translation paper.

### Where the eight went

Every one of the eight eventually left Google. Gomez co-founded **Cohere**. Shazeer co-founded
**Character.AI** (and in 2024 returned to Google in a large licensing deal). Vaswani and Parmar
co-founded **Adept** and later **Essential AI**. Uszkoreit co-founded **Inceptive**, applying
neural networks to biology. Jones co-founded **Sakana AI** in Tokyo. Polosukhin co-founded
**NEAR Protocol**. Kaiser joined **OpenAI**. It's a fair summary of the era: the architecture
that powered a trillion-dollar industry was invented inside one company, and most of the value
was captured elsewhere.

## The fork in the road

The Transformer had two halves, and within about a year the field split along that line.

### Keep the decoder: GPT

At OpenAI, **Alec Radford** had found the sentiment neuron (Piece 1) and the idea it pointed
to: **pretrain** a big model on next-token prediction, then **fine-tune** it for specific tasks
with a little labeled data. (It's Hinton's 2006 pattern from Piece 3, transformed.)

In June 2018 Radford, **Karthik Narasimhan**, **Tim Salimans**, and **Ilya Sutskever**
published ***"Improving Language Understanding by Generative Pre-Training."*** The model,
later called **GPT**, threw away the encoder entirely. It was a **decoder-only** stack: 12
layers, width 768, 12 heads, about **117 million parameters**, causal mask everywhere, trained
to predict the next token on **BooksCorpus**, about 7,000 unpublished books. Fine-tuned with a
small added output layer, it set new state-of-the-art results on 9 of the 12 tasks studied.

The idea was in the air. **Jeremy Howard** and **Sebastian Ruder**'s **ULMFiT** (January 2018)
showed the pretrain-then-fine-tune pattern with LSTMs, and AllenAI's **ELMo** (February 2018)
showed pretrained contextual embeddings improved nearly every task. Transfer learning had come
to language.

GPT-1 is the direct ancestor of the model in your engine: decoder-only, causal mask,
next-token prediction. Everything since has been that architecture, refined and scaled.

### Keep the encoder: BERT

In October 2018 **Jacob Devlin**, **Ming-Wei Chang**, **Kenton Lee**, and **Kristina
Toutanova** at Google published ***BERT*** (Bidirectional Encoder Representations from
Transformers). BERT used only the **encoder**, with no causal mask: every token sees every
other, before and after. You can't train that with next-token prediction (the model would
see the answer), so BERT used a **masked language model** objective: hide 15% of the tokens
and train the model to fill them in, like a cloze test, plus a second objective predicting
whether two sentences were consecutive.

BERT-Large had about **340 million parameters**. It crushed the **GLUE** benchmark and many
others. Within a year Google was using BERT to understand search queries. For the next couple
of years BERT was arguably the most important model in NLP, with hundreds of variants
(RoBERTa, ALBERT, DistilBERT...). If you wanted to *understand* text, you used an encoder.
Decoders were seen as the somewhat less useful cousin that was good at generating text.

That judgment flipped completely once decoders got big enough to do everything with prompts
alone (Piece 9). And for an inference engine, the difference is fundamental: an encoder reads
a whole input at once and is done. A decoder runs the loop of Piece 1, one token at a time,
which is the source of every hard problem in the rest of this puzzle.

## Polishing the block

Between 2018 and 2020 nearly every remaining detail of the modern block appeared.

2019 was a year of exploration. **Transformer-XL** (January, CMU and Google) added
segment-level recurrence and relative position encodings for longer contexts. **XLNet** (June)
mixed autoregressive and bidirectional ideas. **RoBERTa** (July, Facebook) showed BERT had been
significantly undertrained: more data, longer training, bigger batches, and dropping the
next-sentence objective gave large gains (lesson: training choices matter as much as
architecture). **T5** (October, Google) framed every task as text-to-text and trained an
11-billion-parameter encoder-decoder on **C4**, a cleaned 750 GB web crawl, with a massive
systematic study of what mattered. **Sparse Transformers** (April, OpenAI) tried attention
patterns cheaper than full O(n²).

Four small changes from this period are in your engine:

**Pre-norm (GPT-2, 2019).** Move layer normalization from after the residual addition to the
**input** of each sublayer:

```
x = x + Attention(Norm(x))
x = x + MLP(Norm(x))
```

Deep models train much more stably this way, and the residual stream stays clean. Every major
LLM since uses pre-norm.

**RMSNorm (2019).** **Biao Zhang** and **Rico Sennrich** proposed layer normalization
without subtracting the mean: just divide by the root mean square and multiply by a learned
scale. Simpler, cheaper, works as well. It's the norm in Llama and its descendants.

**SwiGLU (2020).** Noam Shazeer tried replacing the feed-forward ReLU with **gated linear
units**, where one projection gates another. The version with a swish (SiLU) gate, **SwiGLU**,
worked noticeably better. His paper's conclusion famously declined to explain why, attributing
the success, tongue in cheek, to divine benevolence. SwiGLU is the MLP in Llama, Mistral, Qwen,
and most models you might load. It uses three matrices (gate, up, down) instead of two.

**Multi-query attention (2019).** This one is so important to inference it gets a fuller
treatment in Piece 11, but it was born here. In November 2019 Shazeer published ***"Fast
Transformer Decoding: One Write-Head is All You Need."*** He'd noticed that when generating one
token at a time, the bottleneck wasn't arithmetic. It was **memory bandwidth**: every step, the
model had to load the keys and values of every previous token for every head. His fix was to
keep many query heads but have them all share a **single** key head and value head. The cache
shrinks by a factor of the number of heads, and decoding gets much faster, with a small quality
cost. Hardly anyone noticed at the time. Four years later its compromise version, **grouped-query
attention**, would be in nearly every major open model.

Notice what Shazeer did there. He looked at attention from the **engine's** point of view, not
the trainer's. It's the first sign, in 2019, of a pattern that would become central by 2024:
model architecture being shaped by the cost of inference.

## Where this piece fits

Attention is the piece at the center of the board, and almost every other piece touches it.

- It consumes the **vectors** from Piece 5 and adds into the **residual stream** from Piece 6.
- It needs **position** information it can't produce itself (Piece 8).
- It replaced the RNN's fixed-size memory with **per-token keys and values**, which must be
  kept for every past token. That's the **KV cache**, and it's why the engine half of the
  puzzle exists: Piece 11 (why it fills the GPU), Piece 12 (how to compute attention over it
  without drowning in memory traffic), Piece 14 (how to store it without waste).
- And its causal mask is what lets the engine process a whole prompt at once in **prefill**,
  while generation proceeds one token at a time in **decode**, two modes the scheduler in
  Piece 13 has to juggle.

---

## Forge Connection

**A modern block, every line dated.**

```python
def block(h, pos, cache):
    x = rms_norm(h, w_attn_norm)                      # pre-norm (2019), RMSNorm (2019)
    q, k, v = x @ Wq, x @ Wk, x @ Wv                  # Q, K, V (2017)
    q, k = rope(q, pos), rope(k, pos)                 # RoPE (2021, Piece 8)
    cache.append(k, v)                                # KV cache (Piece 11)
    K, V = cache.keys(), cache.values()
    K, V = repeat_kv(K, n_rep), repeat_kv(V, n_rep)   # GQA (2019 MQA → 2023 GQA)
    attn = softmax(q @ K.T / sqrt(head_dim) + mask) @ V   # scaled dot-product (2017)
    h = h + attn @ Wo                                 # residual (2015)
    x = rms_norm(h, w_mlp_norm)
    h = h + (silu(x @ W_gate) * (x @ W_up)) @ W_down  # SwiGLU (2020)
    return h
```

**The √d_k is easy to get wrong.** Divide by `sqrt(head_dim)`, not `sqrt(d_model)`, and do it
before the softmax. Compute the softmax in float32.

**The mask matters at prefill, not decode.** Prefilling N tokens at once needs the full N×N
causal mask. Decoding one token needs none: its query attends to the whole cache, which holds
only the past. The tricky case is prefilling *on top of* an existing cache (for example, a
second chunk of a long prompt, or a new turn in a conversation): then the mask is rectangular,
`[new_tokens, cached_tokens + new_tokens]`, and each new token may see all cached tokens plus
the new tokens up to and including itself. Getting the offset wrong is a classic bug.

**GQA changes the cache shape.** Check `num_key_value_heads` vs `num_attention_heads` in the
config. Llama-3-8B has 32 query heads and 8 KV heads, so each KV head serves a group of 4 query
heads. Store only the 8 in the cache, and expand (or index cleverly) at attention time. Storing
32 by mistake wastes 4× the memory.

**Look at the heat maps.** Printing the attention weights for a short prompt is one of the best
sanity checks. Many heads attend heavily to the first token (an "attention sink") or to the
previous token. If your weights are uniform everywhere, or all on one position, something is off.

---

*Next: Piece 8 — Position. Attention can't tell "dog bites man" from "man bites dog." A
researcher in Shenzhen writes a blog post about rotating vectors, and it becomes the way most
of the world's language models know where they are.*

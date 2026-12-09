# Chapter 6 — Attention Is All You Need (2017–2019)

> *The architecture you are running in forge was published in June 2017 as a
> faster way to translate German. Nobody involved knew what it would become.*

---

## 1. A hallway conversation

In 2016, **Jakob Uszkoreit** was a researcher at Google working on language
understanding. He had an idea that his colleagues mostly found unpromising,
including, reportedly, his own father, the computational linguist Hans
Uszkoreit. The idea was **self-attention**: instead of reading a sentence word
by word with an LSTM, let every word in the sentence look directly at every
other word, all at once, and decide which ones matter to it.

Attention was already in every serious translation system, but always as an
add-on to recurrent networks. The decoder attended to the encoder's outputs,
and LSTMs did the real work of processing the sequence. Uszkoreit's proposal was
to use attention *within* a sentence as the main mechanism, and drop the LSTM.

Why would that help? Speed. An LSTM processes position 50 only after
positions 1 through 49. On a GPU, which wants to do thousands of things at once,
that sequential chain is a terrible fit. Self-attention computes the
relationships between all pairs of positions in parallel, as matrix
multiplications. A GPU can chew through that in one go.

The worry was that without recurrence, the model would lose its sense of word
order and its ability to build up meaning step by step. Few people thought it
would match LSTMs.

## 2. The eight

The paper that settled the question had eight authors, listed with an asterisk
noting equal contribution and a randomized order:

- **Ashish Vaswani** and **Niki Parmar**, who worked on designing and
  implementing the model's architecture and ran many of the experiments,
- **Jakob Uszkoreit**, who proposed replacing RNNs with self-attention,
- **Noam Shazeer**, a longtime Google engineer famous for his skill at making
  models work, who proposed scaled dot-product attention, multi-head attention,
  and the parameter-free position representation, and who rewrote much of the
  code,
- **Llion Jones**, who worked on the codebase, efficient inference, and
  visualizations,
- **Aidan Gomez**, an undergraduate intern from the University of Toronto, and
- **Łukasz Kaiser**, who, with Gomez, built **Tensor2Tensor**, the library the
  work was developed in,
- **Illia Polosukhin**, who worked on early versions of the model.

The story of the project, as later reconstructed by journalists, is one of
a loose group that formed in the hallways and on internal chat at Google Brain
in late 2016 and early 2017, working toward the deadline for the NIPS
conference in May 2017. Shazeer reportedly joined after overhearing a
conversation and decided the idea was worth his time. He then rewrote and
tuned the model until the results got dramatically better.

Uszkoreit named the architecture the **Transformer** because he liked how it
sounded. The paper's title came from Llion Jones, as a play on the Beatles song
"All You Need Is Love": ***"Attention Is All You Need."***

The paper went up on arXiv in June 2017 and appeared at NIPS that December.

## 3. What the paper actually said

The Transformer was an **encoder-decoder** model for translation, like seq2seq.
But both the encoder and decoder were built from the same kind of block,
stacked six times, and neither contained any recurrence or convolution.

### Scaled dot-product attention

The core operation, stated in the paper as one equation:

```
Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V
```

Each token produces three vectors by multiplying its representation by three
learned weight matrices:

- a **query** (Q): what am I looking for?
- a **key** (K): what do I contain, as advertised to others?
- a **value** (V): what information do I hand over if someone attends to me?

The score between token *i* and token *j* is the dot product of *i*'s query with
*j*'s key. Scores are divided by the square root of the key dimension, then
softmaxed into weights, and the output for token *i* is the weighted sum of
everyone's values.

Why divide by √d_k? If the query and key vectors have many dimensions, their dot
products get large in magnitude. Large inputs push the softmax into regions
where nearly all the weight goes to one position and the gradients become tiny.
Dividing by √d_k keeps the scores in a reasonable range. It's a small detail,
and if you forget it in your engine, the model's attention gets far too sharp
and your output degrades.

### Multi-head attention

Rather than one attention operation over the full model width, the Transformer
splits the vectors into several smaller pieces, **heads** (eight in the base
model), and runs attention separately in each. Each head can learn to look for
different kinds of relationships: one might track which noun a pronoun refers
to, another the previous word, another a verb's subject. The heads' outputs are
concatenated and mixed by one more linear layer.

```
head_i = Attention(X W_Qi, X W_Ki, X W_Vi)
MultiHead(X) = concat(head_1, ..., head_h) W_O
```

### The rest of the block

Each Transformer layer had two sublayers: multi-head attention and a
**position-wise feed-forward network** (two linear layers with a ReLU in
between, applied to each position independently). Each sublayer was wrapped in a
**residual connection** and followed by **layer normalization**:

```
x = LayerNorm(x + MultiHeadAttention(x))
x = LayerNorm(x + FeedForward(x))
```

The base model had a width (d_model) of 512, a feed-forward inner size of
2048, 8 heads, and 6 layers each in the encoder and decoder.

### The causal mask

In the decoder, a token must not see the future, because at generation time the
future doesn't exist yet. The paper handled this with a **mask**: before the
softmax, the scores for all future positions are set to −∞, so they get zero
weight. This let the decoder train on whole target sentences in parallel while
behaving as if it were generating one token at a time.

### Positional encodings

Attention by itself doesn't care about order. If you shuffle the input tokens,
each token gets exactly the same attention outputs, just shuffled. "Dog bites
man" and "man bites dog" would look the same. The Transformer fixed this by
adding a **positional encoding** to each token's embedding before the first
layer. The paper used fixed **sinusoids** of different frequencies:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Each dimension pair oscillates at a different rate, so every position gets a
unique pattern, and the relationship between positions can, in principle, be
expressed with linear operations. Remember that `10000` base and those paired
sines and cosines. Four years later, they'll come back as RoPE.

### The results

On the WMT 2014 English-to-German translation benchmark, the big Transformer
scored **28.4 BLEU**, beating the previous best results, including ensembles,
by more than 2 points. On English-to-French, it set a new single-model record.
And the training cost was a fraction of the competitors': the base model trained
in about **12 hours on 8 NVIDIA P100 GPUs**, the big one in **3.5 days**.

The paper noted at the end that the authors planned to apply attention-based
models to other tasks and other modalities like images, audio, and video, and to
make generation less sequential. It did not predict chatbots. It was a
translation paper.

### Where the eight went

Over the following years, every one of the eight authors left Google. Gomez
co-founded **Cohere**. Shazeer co-founded **Character.AI** (and in 2024 returned
to Google in a large licensing deal). Vaswani and Parmar co-founded **Adept** and
later **Essential AI**. Uszkoreit co-founded **Inceptive**, applying neural
networks to biology. Jones co-founded **Sakana AI** in Tokyo. Polosukhin
co-founded **NEAR Protocol**. Kaiser joined **OpenAI**. It's a fair summary of
the era: the architecture that powered a trillion-dollar industry was invented
inside one company, and most of the value was captured elsewhere.

## 4. Two roads from the Transformer

The Transformer had two halves, encoder and decoder. Within about a year, the
field split along that line.

### OpenAI takes the decoder: GPT-1

At OpenAI, **Alec Radford** had been experimenting with language models. In
2017 he published work on a **"sentiment neuron"**: an LSTM trained only to
predict the next character of Amazon product reviews ended up with a single
neuron that tracked whether the review was positive or negative. No one had
told it about sentiment. Predicting text well had required it.

That result pointed toward an idea. If next-token prediction on lots of text
forces a model to learn useful features, maybe you could **pretrain** a big
model that way and then **fine-tune** it on specific tasks with a little labeled
data.

In June 2018, Radford, **Karthik Narasimhan**, **Tim Salimans**, and **Ilya
Sutskever** published ***"Improving Language Understanding by Generative
Pre-Training."*** The model, later called **GPT** (generative pre-trained
transformer), threw away the Transformer's encoder entirely. It was a
**decoder-only** stack: 12 layers, width 768, 12 heads, about **117 million
parameters**, with the causal mask everywhere, trained to predict the next
token on **BooksCorpus**, roughly 7,000 unpublished books.

Then it was fine-tuned, with a small added output layer, on various tasks:
question answering, textual entailment, semantic similarity, classification. It
set new state-of-the-art results on 9 of the 12 tasks studied.

Around the same time, **Jeremy Howard** and **Sebastian Ruder** published
**ULMFiT** (January 2018), which showed the same pretrain-then-fine-tune pattern
with LSTMs, and AllenAI's **ELMo** (February 2018) showed that contextual word
embeddings from a pretrained bidirectional LSTM language model improved nearly
every NLP task. The idea was in the air: **transfer learning had come to
language.**

GPT-1 is the direct ancestor of the model in your engine. Decoder-only. Causal
mask. Next-token prediction. Everything since has been the same architecture,
refined and scaled.

### Google takes the encoder: BERT

In October 2018, **Jacob Devlin**, **Ming-Wei Chang**, **Kenton Lee**, and
**Kristina Toutanova** at Google published ***BERT*** (Bidirectional Encoder
Representations from Transformers).

BERT used only the Transformer's **encoder**, with no causal mask. Every token
could see every other token, before and after it. You can't train that with
next-token prediction (the model could just look at the answer). So BERT used a
**masked language model** objective: randomly hide 15% of the tokens and train
the model to fill them in, like a cloze test. It also used a second objective of
predicting whether two sentences were consecutive.

BERT-Large had about **340 million parameters**. It crushed the **GLUE**
benchmark and many others, often by large margins. Within a year, Google was
using BERT to understand search queries, calling it one of the biggest leaps in
search in years.

For the next couple of years, BERT was arguably the most important model in NLP.
Hundreds of variants followed (RoBERTa, ALBERT, DistilBERT, and more). If you
wanted to *understand* text (classify it, extract things from it, search it), you
used a BERT-like encoder. GPT-style decoders were seen as the somewhat less
useful cousin that was good at generating text.

That judgment would flip completely once decoders got big enough to do
everything with prompts alone.

## 5. Tokens, not words

These models didn't work on words, or on characters. They worked on **subword
tokens**, and the method behind them is the one your tokenizer implements.

In 2016 **Rico Sennrich**, **Barry Haddow**, and **Alexandra Birch** adapted an
old data compression algorithm, **byte pair encoding** (BPE), described by
Philip Gage in 1994, for neural machine translation.

BPE builds a vocabulary bottom-up:

1. Start with individual characters as the vocabulary.
2. Count every adjacent pair of symbols in the training text.
3. Merge the most frequent pair into a new symbol, and add it to the vocabulary.
4. Repeat until the vocabulary reaches the desired size.

Common words end up as single tokens ("the," "and"). Rare words get split into
pieces ("unbelievably" might become "un" + "believ" + "ably"). Any word, even
one never seen in training, can be represented as some sequence of pieces. No
more "unknown word" tokens.

GPT-2 used **byte-level BPE**: it started from the 256 possible byte values
instead of characters, so it could represent any string of bytes, including
emoji, Chinese, code, and malformed text, with a vocabulary of **50,257** tokens.
Google's **WordPiece** (used by BERT) and **SentencePiece** (2018, by Taku Kudo
and John Richardson) were closely related approaches.

Tokenization explains a lot of odd LLM behavior. Models struggle to count the
letters in "strawberry" partly because they don't see letters, only tokens.
Arithmetic is awkward because numbers get chunked unpredictably. And tokens that
split a multi-byte UTF-8 character mean a single token can be an incomplete
character on its own, which is exactly the problem a streaming detokenizer has
to handle.

## 6. GPT-2: too dangerous to release

On February 14, 2019, OpenAI announced **GPT-2**.

Architecturally, it was GPT-1 scaled up: **1.5 billion parameters**, 48 layers,
width 1,600, and a context window of 1,024 tokens. It moved layer normalization
to the *input* of each sublayer (**pre-norm**) rather than after the residual
addition, which made deeper models train more stably. Every major LLM since uses
pre-norm.

The big change was the data. OpenAI built **WebText**: about 40 GB of text from
roughly 8 million web pages, chosen by following outbound links from Reddit
posts that had received at least 3 karma. The idea was to use human curation
(people upvoting links) as a cheap quality filter.

And the model was not fine-tuned for any task. The paper's title said what
OpenAI was testing: ***"Language Models are Unsupervised Multitask
Learners."*** The claim was that a big enough language model, trained only on
next-token prediction, would learn to perform tasks just from being prompted.
To get a summary, append "TL;DR:" to an article. To translate, write a few
lines of "English sentence = French sentence" and then an English sentence and
"=". The model wasn't great at these tasks. But it could do them at all,
**zero-shot**, without being trained for them.

### The unicorns

What made GPT-2 famous was its writing. OpenAI's announcement showcased a
sample. The human-written prompt described scientists discovering a herd of
unicorns living in a remote valley in the Andes, and remarked that the unicorns
spoke perfect English. GPT-2 continued with a multi-paragraph news story,
complete with a named scientist, quotes, and theories about the unicorns'
origins. It had some odd errors (the unicorns were described as four-horned at
one point), but it was coherent across paragraphs in a way no previous model
had been. (OpenAI noted the showcase sample was the best of ten tries.)

### The release controversy

OpenAI announced it would **not release** the full model, citing concerns that
it could be used to generate fake news, spam, and impersonation at scale.
Instead, it released a small 117M version and followed a **staged release**:
345M in May, 774M in August, and the full 1.5B in **November 2019**, after
saying it had seen no strong evidence of misuse so far.

The reaction was split. Some researchers called it responsible caution about a
real new capability. Others called it a publicity stunt, pointing out that the
model wasn't that good and that others could replicate it (and some did).
Whichever it was, it set off a debate about **responsible release** of AI
models that has never really ended.

### The business shift

In March 2019 OpenAI created a **"capped-profit"** company, OpenAI LP, under the
nonprofit, arguing that it needed billions of dollars in compute to pursue its
mission and couldn't raise that as a pure nonprofit. In July 2019 **Microsoft**
invested **$1 billion** and became OpenAI's exclusive cloud provider. The era of
AI labs needing enormous capital had begun.

## 7. The 2019 explosion of variants

2019 was a year of rapid exploration around the Transformer:

- **Transformer-XL** (January, CMU and Google) introduced segment-level
  recurrence and relative positional encodings for longer contexts.
- **XLNet** (June) combined autoregressive and bidirectional ideas.
- **RoBERTa** (July, Facebook) showed BERT had been significantly undertrained.
  More data, longer training, bigger batches, and dropping the next-sentence
  objective gave large gains. Lesson: training choices matter as much as
  architecture.
- **Megatron-LM** (September, NVIDIA) showed how to split transformer layers
  across GPUs (**tensor parallelism**) to train models with billions of
  parameters, scaling to 8.3 billion. The same technique is how inference engines
  today run models too big for one GPU.
- **T5** (October, Google) framed every NLP task as text-to-text and trained an
  11-billion-parameter encoder-decoder on **C4**, a cleaned 750 GB crawl of the
  web. Its paper was a massive systematic study of what mattered.
- **Sparse Transformers** (April, OpenAI) tried attention patterns cheaper than
  full O(n²).

### Two papers by Noam Shazeer that matter to you

Two short papers by Noam Shazeer from this period are directly relevant to
your engine.

**"Fast Transformer Decoding: One Write-Head is All You Need" (November 2019).**
Shazeer noticed that during autoregressive generation, the bottleneck wasn't
compute. It was **memory bandwidth**: every step, the model had to load the keys
and values of every previous token for every head from memory. His fix was
**multi-query attention (MQA)**: keep many query heads, but have them all share
a *single* key head and a single value head. The KV cache shrinks by a factor
equal to the number of heads, and decoding gets much faster, with only a small
quality loss. Hardly anyone noticed at the time. In 2023 its compromise version,
**grouped-query attention**, would be in nearly every major open model.

**"GLU Variants Improve Transformer" (February 2020).** Shazeer tried replacing
the feed-forward network's ReLU with gated linear units, where one linear
projection gates another. The variant with a swish/SiLU gate, **SwiGLU**,
worked noticeably better. The paper's conclusion famously declined to explain
why, attributing the success, tongue in cheek, to divine benevolence. SwiGLU is
the MLP in Llama, Mistral, Qwen, and most of the models you might load.

### And a normalization paper

In 2019 **Biao Zhang** and **Rico Sennrich** proposed **RMSNorm**: layer
normalization without subtracting the mean, just dividing by the root mean
square of the activations and multiplying by a learned scale. It's simpler,
cheaper, and works just as well. It's the normalization in Llama and its
descendants.

## 8. What changed in three years

From June 2017 to the end of 2019:

- The Transformer replaced the LSTM as the default architecture for language,
  and was starting to spread to images and other domains.
- **Pretraining** on large unlabeled text became the standard first step, with
  fine-tuning after.
- Two families formed: **encoders** (BERT) for understanding and **decoders**
  (GPT) for generation.
- Model sizes went from about 100 million parameters to over 10 billion.
- Subword tokenization became standard.
- Nearly every component of your engine's model architecture appeared:
  decoder-only, causal mask, pre-norm, RMSNorm, SwiGLU, multi-query attention.
  Only one big piece was missing: the position encoding you use.

And something else was becoming visible. GPT-2 was better than GPT-1 at tasks
it wasn't trained for, without any change in method, just by being bigger and
seeing more data. A few people at OpenAI began asking a precise question: *how
much better, exactly, does a model get as you scale it up?* The answer would
define the next era.

---

## Forge Connection

**Your model is GPT-1's architecture with 2019–2021 upgrades.** Here's the
lineage of a modern Llama-style block, piece by piece:

```python
def block(h, pos):
    # pre-norm (GPT-2, 2019) using RMSNorm (Zhang & Sennrich, 2019)
    x = rms_norm(h, w_attn_norm)

    # Q, K, V projections (Transformer, 2017)
    q, k, v = x @ Wq, x @ Wk, x @ Wv

    # position via rotation (RoPE, 2021 — Chapter 7)
    q, k = rope(q, pos), rope(k, pos)

    # grouped-query attention (MQA 2019 → GQA 2023): few K/V heads, many Q heads
    k_cache.append(k); v_cache.append(v)
    attn = softmax(q @ k_cache.T / sqrt(d_head) + causal_mask) @ v_cache

    # residual connection (ResNet, 2015)
    h = h + attn @ Wo

    # SwiGLU MLP (Shazeer, 2020)
    x = rms_norm(h, w_mlp_norm)
    h = h + (silu(x @ W_gate) * (x @ W_up)) @ W_down
    return h
```

Every line has a date and a name attached.

**The √d_k is easy to lose.** If attention outputs look reasonable but the
model's text is subtly worse than reference, check that you're dividing by
`sqrt(head_dim)` (not `sqrt(d_model)`), and that you're doing it before the
softmax, with the right dtype.

**The causal mask matters at prefill, not decode.** When you prefill a prompt of
N tokens at once, you need the full N×N causal mask. When you decode one token
at a time, the new token's query attends to the whole KV cache, which contains
only past tokens, so no mask is needed. Mixing these cases up (or applying an
N×N mask with the wrong offset when prefilling *on top of* an existing cache) is
a classic bug.

**MQA/GQA changes your KV cache shape.** In a GQA model, the number of KV heads
is smaller than the number of query heads (Llama-3-8B has 32 query heads and 8
KV heads). Your cache stores only the 8, and at attention time each KV head is
shared by a group of 4 query heads. That's a 4× smaller cache than full
multi-head attention, which is the difference between fitting a batch on your
GPU or not. Check `num_key_value_heads` in the model config.

**Your streaming detokenizer exists because of byte-level BPE.** Since tokens
are byte sequences, one token can contain half of a UTF-8 character. If you
decode each token to a string independently, you'll print garbage (`�`) for
multi-byte characters. That's why a streaming detokenizer keeps a buffer and only
emits text once the bytes form complete characters, and why decoding a token
can depend on the tokens before it.

---

*Next: Chapter 7 — The Scaling Hypothesis (2020–2022). OpenAI finds that model
quality follows predictable laws, bets everything on a 175-billion-parameter
model, a Chinese researcher's blog post becomes RoPE, DeepMind discovers that
everyone was training wrong, and a chatbot launched as a "research preview"
becomes the fastest-growing consumer product in history.*

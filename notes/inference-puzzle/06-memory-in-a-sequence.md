# Piece 6 — Memory in a Sequence

> *Language is a sequence, and a model that reads a sequence needs some way to
> remember what it's already read. The answers people tried before attention
> are the reason attention looks the way it does, and the reason your engine
> needs a KV cache.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [ ] 7 Attention  [ ] 8 Position
 [ ] 9 Scale      [ ] 10 Manners  [ ] 11 The Wall  [ ] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

This piece has two parts that look unrelated and turn out to be the same idea.

The first is the **residual connection**, the `h = h + ...` that wraps every
sublayer of every transformer block:

```python
h = h + attention(norm(h))
h = h + mlp(norm(h))
```

The second is an **empty slot** where the model's memory of the sequence should
go. Before 2017, that slot was filled by recurrence: a network that read one word at
a time and carried a summary forward. The transformer replaced recurrence with
attention and a **KV cache** (Pieces 7 and 11). To understand why that replacement
was made, and why it made inference so memory-hungry, you have to see what
recurrence could and couldn't do.

## A network with a loop in it

Images have a fixed size. Sentences don't. A sentence can be five words or fifty. How
do you feed something of variable length into a network?

The answer of the late 1980s was the **recurrent neural network** (RNN). It processes
a sequence one element at a time and carries a **hidden state** from step to step:

```
h_0 = zeros
for x_t in sequence:
    h_t = tanh(W_h @ h_{t-1} + W_x @ x_t)
    y_t = W_y @ h_t
```

The hidden state is the network's memory of everything it has seen. The same weights
are used at every step (weight sharing across time, as LeCun's convolutions shared
weights across space). **Michael Jordan** (the machine learning researcher, not the
basketball player) in 1986 and **Jeffrey Elman** in 1990 developed influential
versions. As Piece 1 told, Elman's network, trained to predict the next word,
discovered grammatical categories by itself. In 1990 a small recurrent network was
already playing Shannon's game, and already showing that prediction produces
something like understanding.

Notice how an RNN fits into the loop of Piece 1. To generate, you feed in the last
token and the previous hidden state, get a new hidden state and a prediction, sample,
and repeat. The **entire past** is squeezed into one fixed-size vector, `h`. That's
very memory-efficient: the state is the same size at step 10 or step 10,000. Hold that
thought.

## Forgetting

RNNs had a fatal flaw. To train them, you **unroll** the network through time and
backpropagate (Piece 3) through every step. In a sequence of 100 words, the gradient
for the first word passes back through 100 copies of the same weight matrix and the
same squashing activation.

Multiply a number by 0.9 a hundred times and you get about 0.00003. Multiply it by
1.1 a hundred times and you get about 13,780. Gradients flowing back through many
steps either **vanish** to nothing or **explode** to infinity.

In 1991 a German student named **Sepp Hochreiter** analyzed this in his diploma
thesis, supervised by **Jürgen Schmidhuber** in Munich. In 1994 **Yoshua Bengio**,
**Patrice Simard**, and **Paolo Frasconi** published an influential analysis of the
same problem. The upshot: simple RNNs effectively couldn't learn dependencies more than
ten or so steps back. They could see the last few words of a sentence but not the
beginning of the paragraph. The same disease afflicted deep feedforward networks, in
which gradients faded as they passed back through many *layers*. It was one of the
reasons neural networks fell out of favor in the 1990s (Piece 3).

## The conveyor belt

In 1997 Hochreiter and Schmidhuber published the fix, at least well enough to be
useful: ***Long Short-Term Memory***.

The LSTM gave the RNN a separate **cell state**, a kind of conveyor belt running
through time, protected from the repeated squashing that killed gradients. Information
gets on and off the belt through **gates**: small networks that output numbers between
0 and 1 and multiply the signal.

```
f_t = sigmoid(W_f @ [h_{t-1}, x_t])     # forget gate: how much old memory to keep
i_t = sigmoid(W_i @ [h_{t-1}, x_t])     # input gate:  how much new info to write
g_t = tanh(W_g @ [h_{t-1}, x_t])        # candidate new info
o_t = sigmoid(W_o @ [h_{t-1}, x_t])     # output gate: how much memory to expose

c_t = f_t * c_{t-1} + i_t * g_t          # update the cell state — by ADDITION
h_t = o_t * tanh(c_t)                    # hidden state output
```

(The forget gate was added in 1999–2000 by **Felix Gers**, Schmidhuber, and **Fred
Cummins**; the original 1997 LSTM didn't have it.)

The crucial line is the cell update. The cell state changes by **addition** rather
than being pushed through a squashing function at every step. When the forget gate is
near 1, gradients flow back through many steps almost unchanged. LSTMs could learn
dependencies hundreds of steps long.

Remember this shape: **keep a path where the signal is added to, not transformed.**
It's about to come back.

LSTMs didn't take over immediately. They were slow to train, and in the late 1990s
there wasn't the data or compute to show what they could do. But Schmidhuber's lab kept
improving them, and in the late 2000s LSTM systems began winning handwriting recognition
competitions. Starting around 2009, Hinton's students, including **Abdel-rahman
Mohamed**, **George Dahl**, and **Navdeep Jaitly**, applied deep networks to speech
recognition, working with Microsoft, Google, and IBM, and beat the hidden-Markov-model
systems that had ruled for decades. By 2012 Google shipped neural speech recognition on
Android phones, the first time deep learning beat the established method on a major
commercial product. By the mid-2010s LSTMs powered speech recognition on every major
smartphone. For about twenty years, if you were doing neural sequence modeling, you were
almost certainly using an LSTM.

## The same trick, sideways

The conveyor belt came back in 2015, turned ninety degrees: across **layers** instead of
across **time**.

After AlexNet (Piece 4), image networks got deeper fast. Oxford's **VGG** and Google's
**GoogLeNet** (both 2014) had 16 to 22 layers. But past a certain depth, something
strange happened: adding more layers made **training** error go up. The deeper networks
weren't overfitting. They were failing to optimize at all, for much the same reason
RNNs forgot.

In December 2015 **Kaiming He**, **Xiangyu Zhang**, **Shaoqing Ren**, and **Jian Sun**
at Microsoft Research Asia in Beijing published ***"Deep Residual Learning for Image
Recognition."*** The fix was almost embarrassingly simple. Instead of having each block
of layers compute a new output, have it compute a **residual**, something to *add* to
its input:

```
output = x + F(x)
```

If the best thing a block can do is nothing, it only has to learn F(x) = 0, which is
easy. And the identity path, the `x +`, gives gradients a direct highway back through
the network, however deep. It's the LSTM's additive cell update, applied across layers.

**ResNet** won ImageNet 2015 with a 152-layer network and a top-5 error of about
**3.6%**, below the estimated human error rate on that benchmark (around 5%, by one
careful estimate). Residual connections were adopted almost everywhere. The ResNet paper
is among the most cited scientific papers of the century.

In a transformer, every sublayer is wrapped in one. Interpretability researchers call
the running `h` the **residual stream**: a shared channel that flows from the embedding
to the LM head, and that each layer reads from and writes a little into. It's the
conveyor belt of the LSTM, laid vertically through the model.

## Translation's long road

To see why the memory slot needed refilling, follow one problem through the whole story:
machine translation.

### The first failure

In January 1954 IBM and Georgetown University demonstrated a system that translated more
than sixty Russian sentences into English. It had about 250 words of vocabulary and six
grammar rules, and the sentences had been carefully chosen to work. The press was
thrilled. The researchers predicted fully automatic translation might be solved in three
to five years. In the Cold War, with a pressing need to read Soviet science, the U.S.
government spent heavily.

A decade later, the systems still produced garbage on real text. Language was full of
ambiguity that dictionaries and simple rules couldn't handle. A famous (and probably
apocryphal) story has an English–Russian system turning "the spirit is willing but the
flesh is weak" into something like "the vodka is good but the meat is rotten." True or
not, it captured the problem.

In 1966 the **ALPAC report**, commissioned by the U.S. government, concluded that machine
translation was slower, less accurate, and more expensive than human translation, with no
prospect of useful general-purpose systems soon. U.S. funding for machine translation
collapsed almost overnight.

### Statistics takes over

Translation came back around 1990, when IBM researchers learned to translate from
millions of sentences of parallel text using statistics instead of rules (Piece 9 tells
that story). Statistical systems got steadily better and, by 2006, powered **Google
Translate**. But they were enormous pipelines of hand-engineered components: phrase
tables, reordering models, language models, all tuned separately.

### Sequence to sequence

In September 2014 **Ilya Sutskever**, **Oriol Vinyals**, and **Quoc Le** at Google
published ***"Sequence to Sequence Learning with Neural Networks."*** The idea was simple
and sweeping: replace the whole pipeline with two LSTMs. An **encoder** reads the source
sentence word by word and compresses it into a single vector. A **decoder** generates the
target sentence word by word from that vector, feeding each generated word back in as
input to the next step.

```
encoder: "the cat sat on the mat"  →  [ a single vector ]
decoder: [ vector ]  →  "le" → "chat" → "s'est" → "assis" → ... → <EOS>
```

On English-to-French, this purely neural system, with no linguistic rules and no phrase
tables, came close to the best statistical systems, and with an ensemble it slightly beat
a strong statistical baseline. **Kyunghyun Cho** and colleagues in Bengio's lab proposed a
similar encoder-decoder around the same time, introducing the **GRU**, a simplified LSTM.

Look at the decoder. It's **autoregressive**: each token is generated conditioned on all
the ones before, then fed back in. That's Shannon's loop (Piece 1), now with a learned
neural model inside. Seq2seq also popularized **beam search** decoding and the special
**end-of-sequence token** that tells the model to stop. Every generate loop in every
inference engine descends from this decoder.

Autoregression already had a cost that would come to dominate the whole field. In 2016
DeepMind released **WaveNet**, which generated speech audio one sample at a time,
autoregressively, producing far more natural voices than before. At 16,000 or more samples
per second of audio, each one requiring a pass through the network, it was at first
extremely slow to run. Generating one piece at a time, each depending on the last, is
inherently sequential, and sequential work is exactly what GPUs are bad at. Remember that
for Piece 11.

### The bottleneck

Seq2seq had an obvious problem. The entire source sentence, however long, had to be
squeezed into **one fixed-size vector**. For short sentences that was fine. For long ones,
quality fell off a cliff. The decoder was trying to translate a paragraph from a single
summary.

That's the RNN's original design choice coming back to bite. Squeezing the whole past into
a fixed-size state is memory-efficient, but it's a **lossy bottleneck**. Whatever didn't
fit in the vector is gone.

The fix, in Piece 7, was to stop squeezing: keep a vector for **every** source word, and
let the decoder **look back** at whichever ones it needs. That's attention. And once you
keep a vector for every word instead of one summary, you need memory that grows with the
length of the sequence.

## Two kinds of memory

Here's the tradeoff, side by side:

| | Recurrent state (RNN/LSTM) | Attention + KV cache (transformer) |
|---|---|---|
| What's stored | One summary vector | Key and value vectors for **every** past token |
| Memory per sequence | Fixed | Grows linearly with length |
| Can it recall an exact earlier detail? | Only if it survived compression | Yes, directly |
| Cost per generated token | Constant | Grows with length (attends to all past tokens) |
| Training parallelism | Sequential over time | Parallel over all positions |

The transformer won, decisively, on quality and on training speed (Piece 7). But it moved
the cost somewhere new: **memory that grows with every token**. That growing memory, the
KV cache, is the central resource that pieces 11 through 16 are built to manage.

The story doesn't end there, though. In 2023 a new family of models called **state space
models** (most famously **Mamba**, Piece 16) tried to bring back the fixed-size recurrent
state, with better training tricks, to escape the growing cache. The tradeoff in that table
is still being negotiated.

## Where this piece fits

The residual connection is the spine of the model: every block hangs off it, and it's why
a model can have 32, 80, or 120 layers and still train. The forgetting problem and the
seq2seq bottleneck are why attention exists. And the RNN's fixed-size state, given up for
attention's per-token memory, is why an inference engine spends most of its effort managing
a cache that grows with every token. When you look at vLLM's block manager in Piece 14, you're
looking at the bill for the decision this piece describes.

---

## Forge Connection

**The residual stream is your `h`.**

```python
def block(h, ...):
    h = h + self_attn(rms_norm(h, w_attn_norm), ...)   # read, compute, add back
    h = h + mlp(rms_norm(h, w_mlp_norm))
    return h
```

Two of the most common bugs in a hand-written transformer are both here:

- **Replacing instead of adding** (`h = self_attn(...)`): output is garbage from the first
  token.
- **Normalizing the residual instead of the sublayer input**: the norm must be applied to a
  *copy* that goes into the sublayer (pre-norm), while the un-normalized `h` is what gets
  added to. If you write `h = rms_norm(h)` and then `h = h + attn(h)`, you've changed the
  architecture.

**RNN state vs. KV cache, in numbers.** An LSTM language model with a 4,096-wide state keeps
a few thousand numbers per layer per sequence, forever. A transformer keeps, per token, per
layer, a key and value for each KV head. For Llama-3-8B (32 layers, 8 KV heads, head dim 128,
BF16):

```python
kv_bytes_per_token = 2 * 32 * 8 * 128 * 2     # = 131,072 bytes = 128 KB
```

At 8,000 tokens, that's about 1 GB per conversation. That's the price of being able to look
back exactly. Piece 11 is about paying it.

**Greedy decoding is seq2seq's decoder.** If you ever want to test your engine with beam
search for a translation-like task, note that every beam needs its own KV cache, but beams
share their prefix. That sharing is exactly what PagedAttention's copy-on-write handles
(Piece 14).

---

*Next: Piece 7 — Attention. A visiting student in Montreal watches human translators move
their eyes back and forth, eight Google researchers decide that attention is all you need,
and the field splits into two families, one of which you're running.*

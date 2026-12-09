# Piece 6 — Memory in a Sequence

> *A model that reads a sentence needs some way to remember what it has already
> read. The answers people tried before attention are why attention looks the way
> it does, and why your engine needs a KV cache.*

## The piece

Two parts that turn out to be one idea. The first is the **residual connection** that wraps every
sublayer:

```python
h = h + attention(norm(h))
h = h + mlp(norm(h))
```

The second is a slot for the model's **memory of the sequence**. Before 2017 recurrence filled it.
The transformer replaced recurrence with attention and a growing **KV cache**. To see why, you have to
see what recurrence could and couldn't do.

## A network with a loop in it

Sentences have no fixed length. The late-1980s answer was the **recurrent neural network** (RNN),
which reads one element at a time and carries a **hidden state** forward:

```
h_t = tanh(W_h @ h_{t-1} + W_x @ x_t)
```

**Michael Jordan** (1986) and **Jeffrey Elman** (1990) developed influential versions; Elman's
discovered grammatical categories from next-word prediction (Piece 1). Generation fits the loop
naturally: feed in the last token and the previous state, get a prediction. The **entire past** is
squeezed into one fixed-size vector. That's memory-efficient: the state is the same size at step 10 or
step 10,000. Remember that.

## Forgetting

Training an RNN means backpropagating through every time step. Gradients pass through the same weights
and squashing function again and again: 0.9 multiplied a hundred times is about 0.00003; 1.1 a hundred
times is about 13,780. They **vanish** or **explode**. **Sepp Hochreiter** analyzed this in his 1991
diploma thesis under **Jürgen Schmidhuber**, and Bengio, Simard, and Frasconi did so in 1994. Simple RNNs
couldn't learn dependencies more than about ten steps back. The same disease afflicted deep feedforward
networks across layers.

## The conveyor belt

In 1997 Hochreiter and Schmidhuber published **Long Short-Term Memory**. The LSTM adds a **cell state**, a
conveyor belt through time, with **gates** (small networks outputting 0–1) controlling what's forgotten,
written, and exposed:

```
c_t = f_t * c_{t-1} + i_t * g_t      # updated by ADDITION
h_t = o_t * tanh(c_t)
```

(The forget gate came in 1999–2000, from Gers, Schmidhuber, and Cummins.) Because the cell changes by
**addition** instead of repeated squashing, gradients survive hundreds of steps. Remember the shape: *a path
where the signal is added to, not transformed.*

LSTMs started winning handwriting contests in the late 2000s. From 2009, Hinton's students (Abdel-rahman
Mohamed, George Dahl, Navdeep Jaitly) brought deep networks to speech recognition with Microsoft, Google,
and IBM; by 2012 Android shipped neural speech recognition, and by the mid-2010s LSTMs powered speech on
every major phone. For twenty years, neural sequence modeling meant LSTMs.

## The same trick, sideways

After AlexNet, image networks got deeper, until adding layers made **training** error rise. In December 2015
**Kaiming He**, Xiangyu Zhang, Shaoqing Ren, and Jian Sun at Microsoft Research Asia made each block compute a
**residual** to add to its input:

```
output = x + F(x)
```

Doing nothing is easy (F = 0), and the identity path is a highway for gradients. It's the LSTM's additive trick
turned ninety degrees, across layers instead of time. **ResNet** won ImageNet 2015 with 152 layers and about
**3.6%** top-5 error, below an estimated human rate of ~5%. In a transformer the running `h` is called the
**residual stream**: each layer reads from it and writes a little into it.

## Translation's long road

Follow one problem through the story. In 1954 IBM and Georgetown translated sixty carefully chosen Russian
sentences with 250 words and six rules, and researchers predicted the problem would be solved in a few years.
In 1966 the **ALPAC report** concluded machine translation was slower, worse, and pricier than humans, and U.S.
funding collapsed. (A famous, probably apocryphal story has "the spirit is willing but the flesh is weak" come
back as "the vodka is good but the meat is rotten.") Statistical translation revived the field around 1990
(Piece 9) and ran Google Translate from 2006.

In September 2014 **Ilya Sutskever**, **Oriol Vinyals**, and **Quoc Le** at Google replaced the whole pipeline
with two LSTMs: **sequence to sequence**. An **encoder** read the source sentence into one vector; a **decoder**
generated the translation word by word, feeding each word back in. With no rules or phrase tables, it matched
strong statistical systems. Kyunghyun Cho's group did similar work and introduced the **GRU**.

The decoder is **autoregressive**, Shannon's loop with a neural model inside. Seq2seq popularized **beam
search** and the **end-of-sequence** token. Every generate loop in every engine descends from it. And
autoregression's cost was already visible: DeepMind's **WaveNet** (2016) generated audio one sample at a time,
beautifully and very slowly.

## The bottleneck

Seq2seq squeezed a whole sentence, however long, into **one vector**. Long sentences fell apart. That's the RNN's
fixed-size state biting back: memory-efficient, but a **lossy bottleneck**. The fix (Piece 7) was to stop squeezing:
keep a vector for **every** word and let the decoder look back at any of them. Once you do that, memory grows with
the sequence.

| | RNN / LSTM state | Attention + KV cache |
|---|---|---|
| Stored | One summary vector | Keys and values for **every** past token |
| Memory per sequence | Fixed | Grows with length |
| Exact recall of early details | Only if it survived compression | Yes |
| Cost per new token | Constant | Grows with length |
| Training | Sequential | Parallel over positions |

The transformer won on quality and training speed, and moved the cost into **memory that grows with every
token**. Managing that memory is what Pieces 11–16 are about. (In 2023, **Mamba** tried to bring back the
fixed-size state; Piece 16.)

## Where this piece fits

The residual connection is the model's spine; it's why 32 or 80 layers can be trained. Forgetting and the seq2seq
bottleneck are why attention exists. And giving up the RNN's fixed state for per-token memory is the bill that
vLLM's block manager (Piece 14) is designed to pay.

---

## Forge Connection

Two classic bugs live in the residual stream: **replacing instead of adding** (`h = attn(...)`), and
**normalizing `h` itself** instead of a copy fed to the sublayer. In pre-norm, the norm's output goes *into* the
sublayer; the un-normalized `h` is what gets added to.

KV cache per token for Llama-3-8B (32 layers, 8 KV heads, head dim 128, BF16):
`2 × 32 × 8 × 128 × 2 = 128 KB`. At 8,000 tokens that's about 1 GB per conversation: the price of looking back
exactly.

## Worked Example: forgetting, and why addition helps

**Vanishing in numbers.** In a simple RNN, the gradient flowing back one step gets multiplied by roughly the recurrent weight
times the derivative of tanh. Suppose that product is about 0.8 per step. Then the signal from a word 10 steps back arrives with
strength 0.8¹⁰ ≈ 0.11, from 30 steps back 0.8³⁰ ≈ 0.001, and from 100 steps back 0.8¹⁰⁰ ≈ 0.0000000002. The network effectively
can't learn that word 100 influenced word 101. If the product is 1.2 instead, the signal from 100 steps back is about 83 million
times too big, and training blows up.

**The LSTM's way out.** In an LSTM, the cell state's update is `c_t = f_t * c_{t-1} + ...`. Following the cell path, the gradient
gets multiplied by the forget gate f_t at each step. If the network learns to set f ≈ 0.99 for information it wants to keep, the
signal after 100 steps is 0.99¹⁰⁰ ≈ 0.37. That's weakened but alive. The network gets to choose, per dimension, how long to remember.

**The residual way out.** A residual block computes `h_out = h_in + F(h_in)`. The gradient of h_out with respect to h_in is
`1 + F'(h_in)`. Even if F's own derivative is tiny, the "1" passes the gradient straight through. Stack 80 layers and the gradient
still has a clean path from the top to the bottom. That's why a 2015 network could have 152 layers and a modern LLM can have 80 or
more.

**Seq2seq's bottleneck in numbers.** Suppose a seq2seq encoder has a 1,000-dimensional state, and it reads a 50-word sentence. All
50 words must be packed into 1,000 numbers, about 20 numbers per word, with no way to look back. Attention instead keeps a
1,000-dimensional vector **per word**: 50,000 numbers, each available on demand.

**The transformer's version, in memory.** For Llama-3-8B, the "look back at everything" memory is the KV cache: 128 KB per token. An
LSTM language model with a 4,096-dimensional state would keep about 4,096 × 2 (cell and hidden) × 2 bytes ≈ 16 KB per layer, the same
at token 10 as at token 100,000. At 100,000 tokens, Llama-3-8B's cache is about **12.8 GB**, while the LSTM's state would still be a few
hundred KB in total. That single comparison explains Mamba (Piece 16) and most of the engine half of this book.

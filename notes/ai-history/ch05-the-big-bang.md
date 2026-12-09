# Chapter 5 — The Big Bang (2012–2016)

> *In four years, deep learning went from an unfashionable niche to the center
> of the technology industry. It started with two graphics cards.*

---

## 1. Two GPUs in a bedroom

In 2012, **Alex Krizhevsky** was a graduate student in Geoffrey Hinton's lab at
the University of Toronto. He was quiet, meticulous, and very good at writing
fast GPU code. A fellow student, **Ilya Sutskever**, was convinced that a large
convolutional network trained on ImageNet would crush the competition. He kept
pushing Krizhevsky to try it.

Krizhevsky had already written a highly optimized library for running
convolutional networks on GPUs, called cuda-convnet. He took two **NVIDIA
GeForce GTX 580** cards (consumer gaming hardware, about $500 each, with 3 GB
of memory apiece) and trained a network on the 1.2 million ImageNet training
images. The training ran for about a week, reportedly on a machine in his
bedroom at his parents' house.

The network had about 60 million parameters, eight learned layers (five
convolutional, three fully connected), and it was too big to fit on one card. So
Krizhevsky split it in half, with each GPU holding half of each layer's neurons
and communicating only at certain layers. This was **model parallelism** born
of necessity, a technique that would become central to training and serving
giant language models a decade later.

The results were announced in the fall of 2012 at the ImageNet workshop held
with the European Conference on Computer Vision in Florence. The network, soon
known as **AlexNet**, achieved a top-5 error of **15.3%**. The second-place
entry, using the best hand-engineered features and classical methods, got
**26.2%**.

In a field used to gaining a percentage point or two each year, this was an
earthquake. The gap was so big that some people assumed there must be a
mistake.

### What made AlexNet work

The paper (*"ImageNet Classification with Deep Convolutional Neural Networks,"*
Krizhevsky, Sutskever, and Hinton, NIPS 2012) combined several ideas, none of
them individually radical:

- **Scale**: a much bigger network and a much bigger dataset than CNNs had used
  before.
- **GPUs**: training that would have taken months on CPUs took days.
- **ReLU activations**: instead of the sigmoid or tanh, AlexNet used the
  **rectified linear unit**, `max(0, x)`. Its gradient is 1 for any positive
  input, so it doesn't squash gradients the way sigmoids do. Networks trained
  several times faster.
- **Dropout**: during training, each neuron in certain layers was randomly
  switched off with probability 0.5. This forced the network not to rely on any
  single neuron and reduced overfitting. Hinton's group had introduced it in
  2012, and a fuller paper by **Nitish Srivastava** and colleagues followed in 2014.
- **Data augmentation**: random crops, flips, and color shifts of the training
  images, effectively multiplying the dataset.

The lesson the field took away was simple: **neural networks + big data + GPUs
wins**. Within two years, almost every top ImageNet entry was a deep CNN. Within
three, hand-designed features had nearly disappeared from computer vision.

LeCun had been saying this since 1989. He'd finally been proven right, by
someone else's students.

## 2. The auction

Shortly after the ImageNet results, Hinton, Krizhevsky, and Sutskever formed a
company called **DNNresearch**. It had no products and three employees. Its only
asset was the people.

In December 2012, at the NIPS conference at Lake Tahoe, Hinton ran an auction.
According to the account in Cade Metz's book *Genius Makers*, the bidders
included **Google**, **Microsoft**, **Baidu**, and a small London startup called
**DeepMind**. Bids were submitted by email from Hinton's hotel room. The price
climbed into the tens of millions of dollars. Hinton eventually stopped the
auction and accepted Google's offer, reportedly $44 million, choosing Google
partly because he wanted the team to land there.

Three academics who'd been working on an unfashionable idea were suddenly worth
more than many startups. The message to every tech company in the world was
clear: deep learning talent was the most valuable resource in computing.

The race for AI researchers began. Facebook hired **Yann LeCun** in 2013 to
start its AI research lab, **FAIR**. Baidu hired **Andrew Ng**. Google bought
DeepMind in early 2014, reportedly for more than $500 million. Salaries for
top researchers climbed to levels normally seen only by star athletes.

## 3. Words become vectors

In 2013, **Tomáš Mikolov**, now at Google, published a pair of papers with
colleagues including **Kai Chen**, **Greg Corrado**, **Jeff Dean**, and **Ilya
Sutskever**, introducing **word2vec**.

Bengio's neural language model had learned word embeddings, but slowly, as a
side effect of a big expensive network. Word2vec stripped the idea down to its
essence. It trained a very shallow model to do one simple thing: predict a word
from its neighbors (**CBOW**), or predict the neighbors from a word
(**skip-gram**). With tricks like **negative sampling** to avoid computing a full
softmax, it could train on billions of words in hours on ordinary machines.

The resulting vectors were astonishing. Words with similar meanings had similar
vectors. Even better, **directions** in the vector space corresponded to
relationships:

```
vector("king") - vector("man") + vector("woman")  ≈  vector("queen")
vector("Paris") - vector("France") + vector("Italy") ≈ vector("Rome")
vector("walking") - vector("walk") + vector("swim") ≈ vector("swimming")
```

Nobody had told the model about gender, capitals, or verb tenses. The structure
had emerged from predicting which words appear near which other words. This was
the clearest demonstration yet of a claim that the linguist **J. R. Firth** had
made in 1957: *you shall know a word by the company it keeps.*

Word2vec was released as open-source code with pretrained vectors, and it
spread everywhere. Stanford's **GloVe** (2014) offered a similar method based on
co-occurrence statistics. For several years, the first step of almost every NLP
system was "load pretrained word vectors."

### The limitation

Word2vec gave every word *one* vector. But words have different meanings in
different contexts: "bank" in "river bank" and "bank account," or "it" in two
different sentences. A fixed vector per word couldn't capture that. The fix,
**contextual embeddings** that depend on the surrounding sentence, is exactly
what a transformer computes. Every layer of your model produces a new, context-
dependent vector for every token. Word2vec was the first floor of a building
that would grow dozens of floors high.

## 4. Sequence to sequence

In 2014 the neural network revolution reached the problem that had haunted AI
since the 1950s: machine translation.

In September 2014, **Ilya Sutskever**, **Oriol Vinyals**, and **Quoc Le** at
Google published ***"Sequence to Sequence Learning with Neural Networks."*** The
idea was simple. Use one deep LSTM, the **encoder**, to read the source sentence
word by word and compress it into a single fixed-size vector. Then use a second
LSTM, the **decoder**, to generate the target sentence word by word from that
vector, feeding each generated word back in as input for the next step.

```
encoder: "the cat sat on the mat"  →  [ a single vector ]
decoder: [ vector ]  →  "le" → "chat" → "s'est" → "assis" → ... → <EOS>
```

On English-to-French translation, this purely neural system, with no linguistic
rules and no phrase tables, got close to the best statistical systems. With an
ensemble, it slightly beat a strong statistical baseline. A paper from
**Kyunghyun Cho** and colleagues in Bengio's lab around the same time proposed a
similar encoder-decoder (and introduced the **GRU**, a simplified LSTM).

The decoder in seq2seq is **autoregressive**: it generates one token at a time,
each conditioned on all the ones before. That's exactly how your engine
generates. Seq2seq also popularized **beam search** decoding and the special
**end-of-sequence token** that tells the model when to stop.

### The bottleneck

But there was an obvious problem. The entire source sentence, no matter how
long, had to be squeezed into one fixed-size vector. For short sentences this
was fine. For long ones, quality dropped sharply. The decoder was trying to
translate a paragraph from a single summary vector.

## 5. Attention

The fix came from Bengio's lab in Montreal. **Dzmitry Bahdanau**, a young
researcher visiting from Germany, along with **Kyunghyun Cho** and **Yoshua
Bengio**, published ***"Neural Machine Translation by Jointly Learning to Align
and Translate"*** (arXiv, September 2014; ICLR 2015).

The idea was to stop compressing the source sentence into one vector. Instead,
keep the encoder's hidden state for *every* source word. Then, at each step of
decoding, let the decoder **look back** at all of them and decide which ones are
relevant right now.

How does it decide? For each source position, compute a score of how well that
position matches what the decoder currently needs. Turn the scores into weights
with a softmax, so they're positive and sum to 1. Take a weighted average of the
source hidden states. That weighted average, the **context vector**, is fed into
the decoder for this step.

```
for each decoder step t:
    scores_i  = score(decoder_state_t, encoder_state_i)   # for every source i
    weights_i = softmax(scores)_i
    context_t = Σ_i weights_i * encoder_state_i
    next word = decoder(decoder_state_t, context_t, previous word)
```

When translating "chat," the attention weights concentrate on "cat." When
translating "assis," they concentrate on "sat." The model learns these
**alignments** by itself, with no one telling it which words correspond. You
could visualize the attention weights as a heat map and watch the model align
the two sentences, including reordering for languages with different word order.

Bahdanau later recalled that he came up with the idea while thinking about how
human translators work. They don't memorize the whole sentence and then write
the translation. They move their eyes back and forth between source and target.

This is the most important paper in this chapter for your engine. Bahdanau's
attention used a small neural network to compute the scores. In 2015 **Minh-Thang
Luong** and colleagues at Stanford tried simpler scoring functions, including
the plain **dot product** between decoder and encoder states. Three years later,
eight researchers at Google would ask: *what if attention is the only thing you
need?*

## 6. The training toolkit

The years 2014 and 2015 also produced most of the tools that made deep
networks reliably trainable. Each of them shows up, directly or in descendant
form, in the models you load.

### Adam

In December 2014 **Diederik Kingma** and **Jimmy Ba** published ***Adam***,
an optimizer that adapts the learning rate for each weight separately, based on
running averages of its recent gradients and their squares. Plain gradient
descent uses one step size for every weight. Adam lets weights with small,
consistent gradients take bigger steps and weights with noisy gradients take
smaller ones. It was robust, needed little tuning, and became the default.
Almost every LLM you can download was trained with Adam or its variant **AdamW**.

### Batch normalization

In 2015 **Sergey Ioffe** and **Christian Szegedy** at Google introduced **batch
normalization**: normalize each layer's activations to have zero mean and unit
variance across the training batch, then let the network learn a scale and
shift. It made deep networks train much faster and more stably. For sequences
of varying length, it didn't fit well, so language models adopted **layer
normalization** (Ba, Kiros, and Hinton, 2016), which normalizes across the
features of each individual example instead. Your engine uses a further
simplification of that, **RMSNorm**.

### GANs and VAEs

In 2014 **Ian Goodfellow**, then a PhD student in Montreal, came up with
**generative adversarial networks** (GANs), reportedly after an argument in a
bar about how to make networks generate realistic images. A GAN pits two
networks against each other: a generator trying to produce realistic fakes and a
discriminator trying to tell fakes from real data. In late 2013 **Kingma** and
**Max Welling** had introduced **variational autoencoders** (VAEs). These kicked
off the era of neural networks that **create**, the path that leads to image
generation models, while language generation would take its own route.

### Going deeper: ResNet

Even with ReLU and batch norm, very deep networks were hard to train. Strangely,
adding more layers past a certain point made *training* error go up, not just
test error. The deeper networks weren't overfitting. They were failing to
optimize.

In December 2015, **Kaiming He**, **Xiangyu Zhang**, **Shaoqing Ren**, and
**Jian Sun** at Microsoft Research Asia in Beijing published ***"Deep Residual
Learning for Image Recognition."*** The fix was almost embarrassingly simple.
Instead of having each block of layers compute a new output, have it compute a
**residual**, something to add to its input:

```
output = x + F(x)
```

If the best thing a block can do is nothing, it just needs to learn F(x) = 0,
which is easy. And the identity path, the `x +`, gives gradients a direct
highway back through the network, no matter how deep. It's the LSTM's additive
trick from Chapter 4, applied across layers instead of time steps.

**ResNet** won ImageNet 2015 with a 152-layer network and a top-5 error of
about **3.6%**, better than the estimated human error rate on that benchmark
(around 5%, by one careful estimate). Residual connections were adopted almost
everywhere. The ResNet paper is one of the most cited scientific papers of the
century. Every block in your transformer is wrapped in two of these
connections.

## 7. The frameworks

Writing GPU code by hand, as Krizhevsky had, was a rare skill. For deep learning
to spread, it had to become easy. In these years, it did.

- **Caffe** (2013), from **Yangqing Jia** at Berkeley, made it easy to define and
  train CNNs from configuration files.
- **cuDNN** (2014) was NVIDIA's library of highly optimized GPU kernels for
  neural network operations. Frameworks called it instead of writing their own.
- **Keras** (2015), from **François Chollet**, offered a simple high-level API.
- **TensorFlow** (November 2015), from Google Brain, was a production-grade
  framework that defined computations as a static graph, then executed it. It
  became the most widely used framework for several years.
- **PyTorch** (January 2017), from Facebook's AI lab, built on the older Lua
  Torch. It ran computations **eagerly**, line by line, as ordinary Python, which
  made it far easier to debug and experiment with. Researchers loved it. By the
  early 2020s it dominated research, and nearly every open model you can
  download ships in a format designed around it.

These frameworks used **automatic differentiation**, Linnainmaa's reverse-mode
autodiff from 1970, so researchers only had to write the forward pass. The
framework derived the backward pass automatically. A new architecture went from
a month of careful derivation and debugging to an afternoon of Python.

The pace of research exploded. So did the number of researchers: attendance at
NIPS (renamed **NeurIPS** in 2018) went from about 1,000 in the early 2000s to
over 8,000 by 2017, and conference registrations would sell out in minutes.

## 8. DeepMind and the machines that play

**DeepMind** was founded in London in 2010 by **Demis Hassabis** (a former
chess prodigy, video game designer, and neuroscientist), **Shane Legg**, and
**Mustafa Suleyman**, with the explicit mission of building general
intelligence. Its first breakthrough was in video games.

In 2013 DeepMind posted a paper showing a single network, the **Deep Q-Network
(DQN)**, that learned to play several classic Atari games directly from screen
pixels and the score, with no game-specific knowledge. The full version,
published in *Nature* in 2015, played 49 Atari games, reaching human-level play
on many. It combined Watkins's Q-learning from 1989 with a deep CNN and a few
stabilizing tricks. Google bought DeepMind shortly after the first version
appeared.

### AlphaGo

Go had long been considered the grand challenge of game-playing AI. The board is
19×19, the number of possible positions is around 10¹⁷⁰ (far more than atoms in
the observable universe), and it's notoriously hard to evaluate who's winning
from a position. Deep Blue's brute-force approach was hopeless. As late as 2014,
many experts predicted a computer wouldn't beat a top professional for another
decade.

DeepMind's **AlphaGo**, led by **David Silver** and **Aja Huang**, combined:

- a **policy network** (a deep CNN) trained first on millions of moves from
  human expert games, then improved through **self-play** reinforcement learning,
  to suggest promising moves,
- a **value network** trained to estimate who would win from any position, and
- **Monte Carlo tree search** to look ahead, guided by both networks.

In October 2015 it beat the European champion **Fan Hui** 5–0, the first time a
program had beaten a professional at full-board Go without a handicap. In March
2016 it played **Lee Sedol**, one of the strongest players of the previous
decade, in Seoul. The match was broadcast live and watched by an estimated 200
million people.

AlphaGo won 4–1.

The most famous moment came in Game 2. On **move 37**, AlphaGo placed a stone on
the fifth line in a position where conventional wisdom said no strong player
would. Commentators thought it was a mistake. AlphaGo's own policy network,
trained on human games, had estimated that a human would play the move about one
time in ten thousand. It turned out to be brilliant, and it helped win the game.
Lee Sedol left the room for some time after it was played.

In Game 4, Lee Sedol found his own extraordinary move, **move 78**, which
confused AlphaGo and won him the game. It would be the only game a human ever
won against the AlphaGo line.

AlphaGo mattered beyond Go for two reasons. First, it showed a learned system
coming up with genuinely **novel**, creative-looking strategies that humans
hadn't found. Second, its successors (**AlphaGo Zero** in 2017 and
**AlphaZero**) learned from **self-play alone**, with no human games at all,
and became even stronger. In Asia especially, AlphaGo's victory had a public
impact something like Sputnik's, setting off waves of government and corporate
investment in AI.

## 9. Neural translation goes live

The seq2seq-plus-attention approach kept improving. In September 2016, Google
announced **Google Neural Machine Translation (GNMT)**: an 8-layer LSTM encoder
and 8-layer LSTM decoder with attention, residual connections between layers,
and a vocabulary of **wordpieces** (subword units, so rare words could be built
from smaller pieces). Google reported that it reduced translation errors
substantially compared to the phrase-based statistical system, in human
evaluations, and began switching languages over to it.

The statistical MT system that Google had spent a decade building was replaced.
Machine translation, the problem that had humiliated AI in the 1966 ALPAC report,
was now handled by neural networks in production for hundreds of millions of
users.

GNMT was expensive to run. To serve it, Google used its new custom chip, the
**Tensor Processing Unit (TPU)**, announced in May 2016. The first TPU was
built specifically for neural network **inference**, running trained models
efficiently in production, because Google had calculated that if every user
used voice search for just a few minutes a day, it would need to double its
data centers. Inference cost, the problem your engine is built around, was
already shaping the hardware of the biggest tech companies in 2016.

## 10. The rise of the rest

A few other events from these years matter to the story ahead.

**OpenAI** was founded in December 2015 as a nonprofit AI research lab, with
initial backers including **Sam Altman**, **Elon Musk**, **Greg Brockman**,
**Ilya Sutskever** (who left Google to be its research director), and others.
Its stated mission was to ensure that artificial general intelligence benefits
all of humanity. In its early years it worked on reinforcement learning,
robotics, and games, including a bot that played the video game *Dota 2*.

**Andrej Karpathy**, then a Stanford PhD student, published a blog post in May
2015 called *"The Unreasonable Effectiveness of Recurrent Neural Networks."* He
trained small character-level LSTMs on Shakespeare, Wikipedia, LaTeX papers, and
the Linux source code, and showed the samples. The Shakespeare looked like
Shakespeare. The C code looked like C code, with matching braces and plausible
comments. The model had learned syntax from nothing but next-character
prediction. His code, **char-rnn**, was something many people downloaded and
played with, and for many, it was their first experience of a neural network
generating text.

In 2016 NVIDIA released the **DGX-1**, a box with eight GPUs designed for deep
learning. Jensen Huang personally delivered the first one to OpenAI's office in
San Francisco. NVIDIA had pivoted, and its stock began a climb that would make
it, within a decade, one of the most valuable companies in the world.

In 2016 DeepMind also released **WaveNet**, a model that generated speech
audio one sample at a time, autoregressively, producing far more natural voices
than previous methods. It was extremely slow to run at first, another early
example of how autoregressive generation makes inference expensive.

## 11. Where things stood at the end of 2016

In just four years:

- Deep learning had taken over computer vision, speech recognition, and machine
  translation.
- Every major tech company had a large AI research lab and was hiring as fast as
  it could.
- GPUs had become the core hardware of AI, and NVIDIA was building for it
  explicitly.
- Frameworks with automatic differentiation made experimenting fast and cheap.
- The **attention** mechanism had been invented and was spreading.
- Learned systems had beaten humans at Go, which experts had expected to take
  another decade.

But language was still handled by LSTMs, which processed text **one token at a
time**. That sequential processing meant training couldn't fully use the
massive parallelism of GPUs. A sentence of 50 words required 50 sequential steps.
Training on more data was slow. Building bigger models was slow.

The fix would come from a small team at Google that asked whether recurrence was
necessary at all.

---

## Forge Connection

**Attention is Bahdanau's idea with the extras removed.** Your attention kernel
does exactly what the 2014 paper did, just with matrices instead of loops and
with every position attending to every earlier position:

```python
scores  = (Q @ K.T) / sqrt(head_dim)     # how well each query matches each key
weights = softmax(scores + causal_mask)   # positive, sum to 1 per row
out     = weights @ V                      # weighted average of values
```

Bahdanau's decoder state is your **query**. The encoder states he attended over
are your **keys** and **values**. His alignment heat maps are your `weights`
matrix. If you ever print attention weights from your engine, you'll be looking
at the same kind of picture Bahdanau looked at in 2014.

**Every block has two ResNet connections.** `h = h + attn(...)` and
`h = h + mlp(...)` are ResNet's `x + F(x)`. If you ever get a bug where output is
garbage from the very first token, one of the first things to check is whether
the residual addition is happening, and happening *after* the sublayer, not
replacing `h`.

**Your activations are ReLU's descendants.** AlexNet's `max(0, x)` became
**GELU** in BERT and GPT-2, then **SiLU** in the gated MLPs of Llama and most
modern models. Use the exact function the checkpoint was trained with. Even
GELU has two variants (exact and tanh-approximated) that differ in small but
real ways.

**Model parallelism started with AlexNet's 3 GB cards.** Krizhevsky split his
network across two GPUs because it didn't fit on one. When a model is too big
for one GPU, inference engines do the same: **tensor parallelism** splits each
layer's weight matrices across GPUs, and **pipeline parallelism** puts different
layers on different GPUs. It's the 2012 problem at a thousand times the scale.

**The TPU was built for your problem.** Google's first TPU was an inference chip.
The same pressure that drives your engine (serve a trained model to many users,
fast and cheap) was already driving custom silicon in 2016. Everything about
inference engineering is about cost per token.

---

*Next: Chapter 6 — Attention Is All You Need (2017–2019). Eight researchers
remove recurrence entirely, OpenAI and Google take the Transformer in two
directions, and a model deemed too dangerous to release writes a news story
about unicorns.*

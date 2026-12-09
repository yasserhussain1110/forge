# Chapter 4 — The Long Quiet (1995–2011)

> *For fifteen years, neural networks were the thing serious researchers didn't
> work on. During those same fifteen years, every ingredient they needed was
> being assembled by people who had no idea what they were building.*

---

## 1. The unfashionable years

If you were a graduate student in machine learning around 2000 and told your
advisor you wanted to work on neural networks, you'd probably have gotten a
patient look. Neural nets were the thing people had tried in the 80s. They were
finicky. They had too many knobs to tune. They got stuck in bad local minima.
There was no good theory for why they worked when they did. Papers with "neural
network" in the title had trouble getting into top conferences.

Yann LeCun later recalled that for a period, reviewers would reject papers
simply because they used neural networks. Geoffrey Hinton said he sometimes
avoided the phrase in his own papers. Yoshua Bengio, in Montreal, had trouble
attracting students.

The field had moved on to methods that were cleaner, better understood, and,
on most benchmarks of the time, simply better.

## 2. The elegant competitors

### Support vector machines

In 1995 **Corinna Cortes** and **Vladimir Vapnik**, both at AT&T Bell Labs (in
the same building as LeCun), published the modern form of the **support
vector machine (SVM)**.

The SVM goes back to the perceptron's question: how do you draw a line
separating two classes? But it asks for the *best* line, the one with the
widest possible margin between the classes. Finding it is a convex
optimization problem, which means there's exactly one best answer and you're
guaranteed to find it. No local minima. No fiddling with learning rates. No
mystery.

The SVM's secret weapon was the **kernel trick**. Data that can't be separated
by a straight line (like XOR) can often be separated after it's mapped into a
higher-dimensional space. Computing that mapping explicitly might be expensive
or even infinite-dimensional. But the SVM only ever needs **dot products**
between data points, and a kernel function computes the dot product in the
high-dimensional space without ever going there.

SVMs came with **Vapnik–Chervonenkis (VC) theory**, a mathematical framework
for when a learning machine will generalize from training data to new data.
They had something neural networks badly lacked: a proof-backed story about why
they worked.

There's a famous anecdote about the culture at Bell Labs in this era. In 1995,
Vapnik and Larry Jackel (LeCun's boss) reportedly made two bets, witnessed and
signed by LeCun. Jackel bet that by 2000 there would be a theoretical
explanation of why big neural nets work well. Vapnik bet that by 2005 nobody
would use neural nets anymore. Both lost. People kept using neural nets, and
nobody fully explained them. (We still can't.)

### Boosting and forests

Two other families of methods flourished:

- **Boosting**: **Yoav Freund** and **Robert Schapire**'s **AdaBoost** (1995)
  combined many weak, simple classifiers into a strong one by training each new
  classifier to focus on the examples the previous ones got wrong.
- **Random forests**: **Leo Breiman** (2001) trained many decision trees on
  random subsets of data and features and averaged their votes.

These were fast, robust, and needed little tuning. For tabular data (rows and
columns of numbers, like a spreadsheet), tree-based methods are still often the
best choice today.

### The probabilistic revolution

At the same time, AI as a whole was being rebuilt on probability. **Judea
Pearl**'s **Bayesian networks** (developed through the 1980s and laid out in his
1988 book) gave a rigorous way to reason under uncertainty. **Graphical
models**, **conditional random fields**, and other statistical tools became the
backbone of machine learning research. Pearl received the Turing Award in 2011.

The mood of the time was: AI isn't about mimicking the brain, it's about
statistics and optimization done carefully. That mood was right about the
statistics and optimization. It turned out to be wrong about the brain-inspired
networks being a dead end.

## 3. The machine that beat Kasparov

On May 11, 1997, in a New York hotel conference room, IBM's **Deep Blue**
defeated world chess champion **Garry Kasparov** in the final game of a
six-game match, winning the match 3½–2½. It was the first time a computer had
beaten a reigning world champion in a match under standard tournament
conditions.

It was front-page news around the world. Newsweek had called it "The Brain's
Last Stand." Kasparov, shaken, accused IBM of cheating (there's no evidence they
did) and demanded a rematch. IBM declined and retired the machine.

Deep Blue was a triumph of the symbolic approach, sort of. It was custom
hardware with 480 special chess chips that together could evaluate around 200
million positions per second. It searched the game tree using classic
**alpha-beta search**, a descendant of 1950s ideas. Its evaluation function was
hand-tuned with input from grandmasters, and it had a huge database of openings
and endgames.

It didn't learn, in any modern sense. It was brute force, guided by expert
knowledge, at a scale that 1950s researchers couldn't have imagined. Herbert
Simon had predicted a computer chess champion within ten years in 1957. It took
forty.

What Deep Blue proved was that for a well-defined game, enough compute and
search could beat human intuition. What it didn't prove was that this approach
could do anything else. It couldn't play checkers, let alone hold a conversation.
Two decades later, AlphaGo would show that a different approach, built on
learned neural networks, could master a game where brute-force search was
hopeless.

## 4. Long short-term memory

In 1997, the same year as Deep Blue, Sepp Hochreiter and Jürgen Schmidhuber
published the paper that solved the vanishing gradient problem for recurrent
networks, at least well enough to be useful: ***Long Short-Term Memory***.

The LSTM's idea was to give the RNN a separate **cell state**, a kind of
conveyor belt running through time, protected from the repeated squashing that
killed gradients. Information gets onto and off the belt through **gates**,
small neural networks that output numbers between 0 and 1 and multiply the
signal:

```
f_t = sigmoid(W_f @ [h_{t-1}, x_t])     # forget gate: how much old memory to keep
i_t = sigmoid(W_i @ [h_{t-1}, x_t])     # input gate:  how much new info to write
g_t = tanh(W_g @ [h_{t-1}, x_t])        # candidate new info
o_t = sigmoid(W_o @ [h_{t-1}, x_t])     # output gate: how much memory to expose

c_t = f_t * c_{t-1} + i_t * g_t          # update the cell state (additive!)
h_t = o_t * tanh(c_t)                    # hidden state output
```

(The forget gate was actually added in 1999–2000 by Felix Gers, Schmidhuber, and
Fred Cummins. The original 1997 LSTM didn't have it.)

The crucial line is the cell update. The cell state is updated by **addition**
rather than by repeated multiplication through a squashing function. When the
forget gate is near 1, gradients can flow back through many time steps almost
unchanged. LSTMs could learn dependencies hundreds of steps long.

Notice that pattern, *keep a path where the signal is added rather than
squashed*. It will reappear in 2015 as the **residual connection**, which is how
your transformer layers are wired.

LSTMs didn't immediately take over. They were slow to train, and in the late
1990s there wasn't the data or compute to show off what they could do. But
Schmidhuber's lab kept improving them, and in the late 2000s LSTM-based systems
started winning handwriting recognition competitions. By the mid-2010s they
would power speech recognition on every major smartphone and Google Translate.
For about twenty years, if you were doing neural sequence modeling, you were
almost certainly using an LSTM.

## 5. LeNet-5 and the paper nobody read (yet)

In 1998 LeCun, **Léon Bottou**, Bengio, and **Patrick Haffner** published
*"Gradient-Based Learning Applied to Document Recognition."* It described
**LeNet-5**, the convolutional network reading checks for banks, and the
**MNIST** dataset: 70,000 small grayscale images of handwritten digits.

MNIST became the "hello world" of machine learning. For two decades, nearly
every new method was tested on it. LeNet-5 got error rates under 1%.

But for most of the field, the lesson didn't transfer. CNNs were seen as a
specialized tool for digits and characters. On harder image problems, natural
photos of objects, other methods built on hand-designed features (like **SIFT**,
1999, and **HOG**, 2005) combined with SVMs did better. Computer vision
researchers spent the 2000s designing better features by hand. The idea of
learning the features directly from pixels, which LeCun had been pushing since
1989, would have to wait until 2012.

## 6. The neural language model

In 2000 Yoshua Bengio and colleagues presented a paper at the NIPS conference,
published in fuller form in 2003 in the *Journal of Machine Learning Research*:
***"A Neural Probabilistic Language Model."***

This paper is a direct ancestor of every LLM.

The standard language model of the time was the **n-gram**: count how often each
word follows each sequence of n−1 words in a huge corpus, and use those counts
as probabilities. N-grams had a fundamental problem, which Bengio called the
**curse of dimensionality**. With a vocabulary of 100,000 words, there are 10¹⁵
possible three-word sequences. Most never appear in any training data. If the
model has seen "the cat sat on the mat" but never "the dog sat on the rug," it
has no idea that the second sentence is just as plausible. To an n-gram model,
"cat" and "dog" are as different as "cat" and "carburetor."

Bengio's solution:

1. Give every word a learned vector of real numbers, an **embedding**, of maybe
   60 to 100 dimensions.
2. To predict the next word, concatenate the embeddings of the previous few
   words and feed them through a neural network.
3. The network outputs a **softmax** over the whole vocabulary, a probability
   for every possible next word.
4. Train everything, embeddings included, end to end with backprop to maximize
   the probability of the actual next word.

Because "cat" and "dog" appear in similar contexts, the network learns similar
embeddings for them. What it learns about one automatically transfers to the
other. The model **generalizes across meaning**.

That's the architecture of your engine's first and last steps. Forge looks up
each token ID in an **embedding table** (`[vocab_size, d_model]`), and at the
end it multiplies the final hidden vector by an output matrix and takes a
softmax over the vocabulary. Between those two steps, Bengio had a small
feedforward network. You have a stack of dozens of transformer layers. The
bookends are the same.

The model was slow. Computing a softmax over the full vocabulary for every
training example was expensive, and Bengio's experiments trained for weeks on
a cluster of CPUs. It beat the best n-gram models, but not by enough, or cheaply
enough, to replace them in practice. The idea sat there, waiting.

## 7. The unreasonable effectiveness of data

Meanwhile, a new kind of company was discovering what you could do with
staggering amounts of data.

Google was founded in 1998. By the mid-2000s it had crawled much of the web
and was processing billions of searches. It built infrastructure to match:
**MapReduce** (2004) for processing huge datasets across thousands of cheap
machines, the **Google File System**, and **Bigtable**. Open-source clones
(Hadoop) spread these ideas everywhere.

In 2006 Google launched **Google Translate**, built on **statistical machine
translation** in the tradition of IBM's Candide. It learned from enormous
amounts of parallel text: UN documents, EU proceedings, and bilingual web pages.

In 2007 a team at Google published a paper with a title that reads differently
today: ***"Large Language Models in Machine Translation"*** (Brants et al.).
The "large language models" were n-gram models trained on up to **two trillion
tokens** of web text, with hundreds of billions of n-grams. The paper's key
finding was that with enough data, a crude smoothing method they jokingly named
**"Stupid Backoff"** worked about as well as sophisticated ones. More data beat
better math.

In 2009 three Google researchers, **Alon Halevy**, **Peter Norvig**, and
**Fernando Pereira**, wrote an essay called ***"The Unreasonable Effectiveness
of Data"*** (echoing a famous 1960 essay by the physicist Eugene Wigner on "the
unreasonable effectiveness of mathematics"). Its argument was that for
problems involving human language and behavior, simple models trained on
massive data beat elaborate models built on careful theory. Their advice,
roughly: follow the data.

The essay was written about n-grams and statistical models. It turned out to be
even more true for neural networks, which, unlike n-gram counts, could keep
getting better as both data and model size grew. But that wouldn't be clear for
another decade.

### The Netflix Prize

In 2006 Netflix offered a million dollars to anyone who could improve its movie
recommendation accuracy by 10%. Thousands of teams competed. The prize was won
in 2009 by a team that blended together hundreds of models. Two lessons stuck
with the field: **open competitions with clear metrics drive rapid progress**,
and **learned embeddings** (the "matrix factorization" methods that represented
every user and every movie as a vector) were extraordinarily powerful.

## 8. The conspiracy

In 2004 Geoffrey Hinton, by then at the University of Toronto, got funding from
the **Canadian Institute for Advanced Research (CIFAR)** for a program called
**Neural Computation and Adaptive Perception**. It was small, perhaps half a
million Canadian dollars a year, but it gave Hinton, LeCun (now at NYU), Bengio
(in Montreal), and a small community of like-minded researchers a place to meet,
share ideas, and keep each other going.

They half-jokingly called themselves a conspiracy. Their plan was to rebrand
neural networks as **"deep learning"** and to show that deep networks, with
many layers, could learn things shallow methods couldn't.

### The 2006 breakthrough

In 2006 Hinton, **Simon Osindero**, and **Yee-Whye Teh** published *"A Fast
Learning Algorithm for Deep Belief Nets."* Hinton also published a paper with
**Ruslan Salakhutdinov** in *Science* on reducing the dimensionality of data
with neural networks.

The trick was **greedy layer-wise pretraining**. Deep networks were hard to train
directly with backprop, because gradients vanished and they got stuck. So instead,
train the network one layer at a time, each layer as a **restricted Boltzmann
machine** (a simplified version of Hinton's 1985 Boltzmann machine) learning to
model the outputs of the layer below without any labels. Once all the layers
have been pretrained this way, they're in a good starting position, and you can
**fine-tune** the whole stack with backprop.

It worked. Deep networks trained this way beat shallow methods on several tasks.
More than the specific technique, what mattered was the message: **deep networks
can be trained, and depth helps.** The paper restarted the field's interest.

Here's the twist: within a few years, the specific technique became unnecessary.
Better activation functions, better initialization, more data, and GPUs made it
possible to train deep networks directly. Layer-wise RBM pretraining is barely
used today. But the *pattern* of unsupervised **pretraining** followed by
**fine-tuning** would come back, transformed, as the entire strategy behind GPT:
pretrain on raw text with no labels, then fine-tune for the task you want.

## 9. The graphics card

Now for the most important hardware story in this book.

In 1999 NVIDIA released the **GeForce 256** and marketed it as the world's first
**GPU**, a graphics processing unit. GPUs existed to make video games look good.
Rendering a 3D scene means doing the same small calculation (transform this
vertex, shade this pixel) millions of times per frame, independently. So GPUs
were built very differently from CPUs:

- A **CPU** has a few powerful cores, each able to run complex, branching code
  very fast, with big caches to hide memory latency.
- A **GPU** has hundreds (now thousands) of simpler cores, all doing the same
  operation on different data at once, with very high memory bandwidth.

Through the early 2000s, a few researchers noticed that GPUs could be used for
non-graphics math, if you disguised your problem as a graphics problem: store
your numbers in textures and write your computation as a pixel shader. This
**GPGPU** (general-purpose GPU) hacking was painful but sometimes very fast.

In 2007 NVIDIA released **CUDA**, a programming platform that let developers
write C-like code that ran directly on the GPU, no graphics disguise required.
NVIDIA's CEO **Jensen Huang** made an expensive bet that general-purpose GPU
computing would matter, building CUDA support into every chip, even consumer
gaming cards, for years before there was a clear market for it. Scientists used
it for physics simulations, molecular dynamics, and medical imaging.

### Neural networks discover the GPU

The core computation of a neural network is matrix multiplication, and matrix
multiplication is exactly the kind of massively parallel, regular arithmetic
GPUs were built for.

In 2009 **Rajat Raina**, **Anand Madhavan**, and **Andrew Ng** at Stanford
published *"Large-scale Deep Unsupervised Learning using Graphics Processors,"*
reporting speedups of up to roughly 70 times over CPUs for training deep belief
networks. In 2010 **Dan Cireșan** and colleagues in Schmidhuber's lab trained a
plain, deep, old-fashioned neural network on GPUs and set a record on MNIST, no
pretraining tricks required. The message was getting clearer: much of what had
held neural networks back was simply that they had never been trained with
enough compute.

At Montreal, Bengio's group built **Theano** (around 2007–2008), a Python library
that compiled math expressions to run on GPUs and computed gradients
automatically. It was the ancestor of every modern deep learning framework.
**Torch7** followed in 2011.

Everything in forge that runs fast runs on the platform Jensen Huang bet the
company on in 2007.

## 10. ImageNet

In 2006 a young computer vision professor named **Fei-Fei Li** began thinking
about what was really holding the field back. Everyone was focused on better
algorithms. She suspected the problem was **data**. The standard datasets had a
few thousand images in a few dozen categories. Children see vastly more than
that before they can talk.

Li set out to build a dataset of images for every noun in **WordNet**, a large
lexical database of English. Starting in 2007 at Princeton (and later Stanford),
her team scraped hundreds of millions of candidate images from the web and then
faced the problem of labeling them. At the speeds of student annotators, it
would have taken decades.

The answer was **Amazon Mechanical Turk**, a crowdsourcing platform launched in
2005 where workers around the world completed small tasks for small payments.
Over a couple of years, tens of thousands of workers labeled images.

**ImageNet**, presented at the CVPR conference in 2009, eventually held over 14
million labeled images in more than 20,000 categories. Many colleagues thought
it was a waste of time. It was a dataset, not a method, and the prevailing view
was that methods mattered more.

In 2010 Li and colleagues launched the **ImageNet Large Scale Visual Recognition
Challenge (ILSVRC)**: 1.2 million training images in 1,000 categories, from
"tabby cat" to "container ship" to "mushroom." Teams would compete each year,
measured on **top-5 error**, the percentage of test images where the correct
label wasn't among the model's five top guesses.

In 2010 and 2011, the winners used hand-designed features and SVMs. Top-5
errors were around 28% and 26%. Progress was steady and incremental.

In 2012, that changed. That's Chapter 5.

## 11. The other signs

Several other things were happening in the late 2000s and early 2010s that
pointed toward the explosion.

**Speech recognition went neural.** Starting around 2009, Hinton's students,
including **Abdel-rahman Mohamed** and **George Dahl**, along with **Navdeep
Jaitly**, applied deep networks to the acoustic part of speech recognition.
Working with Microsoft, Google, and IBM, they showed large improvements over the
HMM-based systems that had dominated for decades. By 2012 Google was shipping
neural speech recognition on Android phones. This was the first time deep
learning had beaten the established method on a major commercial problem.

**Recurrent language models got good.** In 2010 **Tomáš Mikolov**, a Czech PhD
student, showed that RNN language models could beat n-grams significantly in
speech recognition. He released a toolkit, RNNLM. Mikolov would soon go to Google
and write word2vec.

**Watson won Jeopardy.** In February 2011, IBM's **Watson** defeated champions
Ken Jennings and Brad Rutter on *Jeopardy!* Like Deep Blue, it was an impressive
piece of engineering: a pipeline of hundreds of components combining search,
statistical NLP, and hand-built rules. And like Deep Blue, it turned out to be
hard to generalize. IBM's efforts to turn Watson into a commercial product,
especially in healthcare, largely disappointed. Watson was perhaps the last great
showcase of the pre-deep-learning approach to language.

**Google Brain.** In 2011 **Andrew Ng**, **Jeff Dean**, and **Greg Corrado**
started a deep learning project inside Google that became **Google Brain**. In
2012 they trained a huge network on 16,000 CPU cores using millions of frames
from YouTube videos, with no labels. One neuron learned to respond strongly to
cat faces. The "cat neuron" made the *New York Times*. It also made Google's
leadership take deep learning seriously, which would matter a great deal when,
a few months later, they had a chance to buy Hinton's lab.

## 12. All the pieces on the table

By the end of 2011, every ingredient for the deep learning explosion existed,
mostly unnoticed by the mainstream:

| Ingredient | Where it came from |
|---|---|
| Backprop | 1970s–1986 |
| Convolutional networks | Fukushima 1980, LeCun 1989 |
| LSTMs | 1997 |
| Learned word embeddings, neural LM | Bengio 2003 |
| Deep nets can be trained | Hinton 2006 |
| GPUs + CUDA | NVIDIA 1999, 2007 |
| GPU training libraries | Theano, Torch |
| Massive labeled dataset | ImageNet 2009 |
| Massive unlabeled text | The web, crawled by Google and others |
| A benchmark everyone watched | ILSVRC 2010 |

It's like the moment before a chemical reaction, with all the reagents in the
flask. All it needed was someone to put them together in the right way, on the
right problem, in front of the right audience.

---

## Forge Connection

**Your first and last layers are Bengio's.** Forge starts every forward pass
with an embedding lookup:

```python
x = embed_tokens[token_ids]          # [seq_len] -> [seq_len, d_model]
```

and ends with a projection to vocabulary logits:

```python
logits = final_norm(h) @ lm_head.T   # [d_model] -> [vocab_size]
probs  = softmax(logits / temperature)
```

That's the 2003 neural language model's architecture, minus the small hidden
layer in the middle, which has been replaced by a deep stack of transformer
blocks. Some models even **tie** the embedding and output matrices (using the
same weights for both), an idea explored in this era too. When you load a
checkpoint, check whether `lm_head` exists or whether you're meant to reuse
`embed_tokens`.

**The softmax over the vocabulary is still expensive.** Bengio struggled with
the cost of a softmax over 17,000 words. Llama 3 has a vocabulary of 128,256
tokens. For a small model, the final `lm_head` matmul can be a noticeable chunk
of per-token compute, and during prefill you only need logits for the *last*
position. Computing them for every prompt position is a classic waste to check
for in your engine.

**CUDA is the floor you stand on.** Every kernel your engine launches, whether
through PyTorch, Triton, or hand-written CUDA, runs on the platform NVIDIA
released in 2007. The GPU's design (thousands of simple cores, high memory
bandwidth, small fast on-chip memory) shapes every performance decision you'll
make. Chapters 8 and 9 are, in a sense, the story of people learning to respect
that design.

**The LSTM's additive path became the residual stream.** The LSTM cell state
survives long sequences because it's updated by addition. Your transformer block
does the same thing across depth:

```python
h = h + attention(rms_norm(h))
h = h + mlp(rms_norm(h))
```

The `h = h + ...` is the residual connection. Each layer *adds* its
contribution to a running stream rather than replacing it, so information and
gradients flow through dozens of layers. Interpretability researchers call this
the **residual stream** and think of every layer as reading from and writing to
it.

---

*Next: Chapter 5 — The Big Bang (2012–2016). Two gaming GPUs in a bedroom in
Toronto blow away the ImageNet competition, a bidding war breaks out over a
three-person company, words become vectors you can do arithmetic on, and a
machine plays a move in Go that no human would have played.*

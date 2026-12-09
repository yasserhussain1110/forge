# Piece 4 — The Engine Room

> *Every idea in this book was waiting on one thing: a machine fast enough to
> try it. When that machine finally arrived, it had been designed to draw
> dragons in video games.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [ ] 5 Words      [ ] 6 Memory    [ ] 7 Attention  [ ] 8 Position
 [ ] 9 Scale      [ ] 10 Manners  [ ] 11 The Wall  [ ] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

This piece is the board the whole puzzle sits on: the **GPU**.

An inference engine is, in the end, a program for keeping a GPU busy. Every design
decision in the engine pieces (11 through 16) is a response to how GPUs work:
what they're fast at, what they're slow at, and how much memory they have. To
understand why vLLM looks the way it does, you have to understand the chip.

And to understand the chip, it helps to know that almost nobody designed it for AI.

## A billion times too slow

Start with a number. Training GPT-3 in 2020 took roughly **3 × 10²³**
floating-point operations.

A 1950s computer did around a thousand operations per second. At that rate,
GPT-3's training would take vastly longer than the age of the universe. A top
research computer of the early 1970s, like the PDP-10 that ran much of the AI work
in Piece 2, had about a megabyte of memory and ran around a million instructions
per second. A modern H100 GPU does roughly a **billion** times more floating-point
work per second than that.

Look back at the stories of Pieces 2 and 3 with that in mind. The perceptron, the
backprop revival, the multi-layer networks of the 1980s: none of them could have
shown what they were capable of, because there was no machine on which to run them
at scale. Many of the "failures" of early AI were really failures of hardware. The
ideas were waiting for an engine room.

## The specialized-hardware trap

The first time AI tried to build its own engine room, it went badly.

Symbolic AI programs were written in LISP (Piece 2), and LISP ran slowly on the
ordinary computers of the 1970s. So companies built **LISP machines**, workstations
designed specifically to run LISP fast. **Symbolics**, spun out of the MIT AI Lab in
1980, was the most famous. Its machines had beautiful development environments,
years ahead of their time, and cost tens of thousands of dollars. (In 1985 Symbolics
registered symbolics.com, the first `.com` domain ever registered.) **Lisp Machines
Inc. (LMI)**, Texas Instruments, and Xerox built them too. For a few years they were
the dream machines of AI.

In 1987 their market collapsed. General-purpose workstations from Sun Microsystems
and others, and soon ordinary PCs, had become fast enough to run LISP well. They were
much cheaper and could do everything else too. Nobody needed a $70,000 specialized
machine. Symbolics, LMI, and the rest declined or went under within a few years,
taking a chunk of the expert-system industry's credibility with them into the second
AI winter.

The lesson recurs throughout computing: **specialized hardware wins only until
general-purpose hardware catches up.** Keep it in mind. The hardware that eventually
won AI started as specialized hardware for something else, became general, and then
became specialized again, for AI. The cycle may not be over.

## Brute force at chess

The most famous AI hardware of the 1990s was also specialized, and it won.

On May 11, 1997, in a New York hotel conference room, IBM's **Deep Blue** defeated
world chess champion **Garry Kasparov** in the final game of a six-game match,
winning 3½–2½. It was the first time a computer had beaten a reigning world champion
in a match under standard tournament conditions. It was front-page news around the
world; *Newsweek* had called the match "The Brain's Last Stand." Kasparov, shaken,
accused IBM of cheating (there's no evidence they did) and demanded a rematch. IBM
declined and retired the machine.

Deep Blue was custom hardware: a supercomputer with **480 special chess chips** that
together could evaluate around 200 million positions per second, running classic
**alpha-beta search** (a descendant of the 1950s search ideas from Piece 1) guided by
an evaluation function hand-tuned with grandmasters' input, plus huge opening and
endgame databases.

It didn't learn. It was brute force plus expert knowledge, at a scale 1950s
researchers couldn't have imagined. Herbert Simon had predicted a computer chess
champion within ten years in 1957. It took forty. And Deep Blue proved something
important while proving its limit: for a well-defined problem, **enough compute
beats cleverness**. But its compute was useless for anything but chess. It couldn't
play checkers, let alone hold a conversation.

What AI needed was compute that was massive *and* general.

## Built to draw triangles

In 1999 NVIDIA released the **GeForce 256** and marketed it as the world's first
**GPU**, a graphics processing unit. GPUs existed to make video games look good.
Rendering a 3D scene means doing the same small calculation (transform this
vertex, shade this pixel) millions of times per frame, independently. So GPUs were
built very differently from CPUs:

- A **CPU** has a few powerful cores, each able to run complex, branching code very
  fast, with big caches to hide memory latency.
- A **GPU** has hundreds (now thousands) of simpler cores, all doing the same
  operation on different data at once, with very high memory bandwidth.

Through the early 2000s, a few researchers noticed that GPUs could do non-graphics
math, if you disguised your problem as a graphics problem: store your numbers in
textures and write your computation as a pixel shader. This **GPGPU**
(general-purpose GPU) hacking was painful but sometimes very fast.

In 2007 NVIDIA released **CUDA**, a platform that let developers write C-like code
that ran directly on the GPU, with no graphics disguise. NVIDIA's CEO, **Jensen
Huang**, made an expensive bet that general-purpose GPU computing would matter,
building CUDA support into every chip, even consumer gaming cards, for years before
there was a clear market. Scientists used it for physics simulations, molecular
dynamics, and medical imaging.

### The match

The core computation of a neural network is **matrix multiplication**: lots of
independent multiply-adds, in a perfectly regular pattern. That's exactly what GPUs
were built for. It was only a matter of time before someone noticed.

In 2009 **Rajat Raina**, **Anand Madhavan**, and **Andrew Ng** at Stanford published
*"Large-scale Deep Unsupervised Learning using Graphics Processors,"* reporting
speedups up to about **70×** over CPUs. In 2010 **Dan Cireșan** and colleagues in
**Jürgen Schmidhuber**'s lab in Switzerland trained a plain, deep, old-fashioned
neural network on GPUs and set a record on MNIST, with no pretraining tricks. Much
of what had held neural networks back, it turned out, was simply that they'd never
been trained with enough compute.

Not everyone had made the jump yet. In 2011 **Andrew Ng**, **Jeff Dean**, and
**Greg Corrado** started a deep learning project inside Google that became **Google
Brain**. In 2012 they trained a huge network on **16,000 CPU cores**, using millions
of frames from YouTube videos, with no labels. One neuron learned to respond
strongly to cat faces. The "cat neuron" made the *New York Times*, and it made
Google's leadership take deep learning seriously. It also showed how expensive the
CPU route was. A few months later, a graduate student would do something more
impressive with two graphics cards.

## The dataset that set the stage

That student needed a contest, and the contest needed a dataset.

In 2006 a young computer vision professor named **Fei-Fei Li** began thinking about
what was really holding the field back. Everyone was focused on better algorithms.
She suspected the problem was **data**. The standard datasets had a few thousand
images in a few dozen categories. Children see vastly more before they can talk.

Li set out to collect images for every noun in **WordNet**, a large lexical database
of English. Starting in 2007 at Princeton (and later Stanford), her team scraped
hundreds of millions of candidate images and faced the problem of labeling them. At
the speed of student annotators, it would have taken decades. The answer was
**Amazon Mechanical Turk**, a crowdsourcing platform launched in 2005 where workers
around the world did small tasks for small payments. Over a couple of years, tens of
thousands of workers labeled images.

**ImageNet**, presented at the CVPR conference in 2009, eventually held over 14
million labeled images in more than 20,000 categories. Many colleagues thought it
was a waste of time: a dataset, not a method. In 2010 Li and colleagues launched the
**ImageNet Large Scale Visual Recognition Challenge (ILSVRC)**: 1.2 million training
images, 1,000 categories from "tabby cat" to "container ship," measured by **top-5
error** (how often the right label isn't among the model's five top guesses). In
2010 and 2011 the winners used hand-designed features (like **SIFT**, 1999, and
**HOG**, 2005) fed into SVMs. Top-5 errors were around 28% and 26%. Progress was
steady and small.

## Two GPUs in a bedroom

In 2012 **Alex Krizhevsky** was a graduate student in Hinton's lab in Toronto,
quiet, meticulous, and very good at writing fast GPU code. A fellow student, **Ilya
Sutskever**, was convinced that a large convolutional network trained on ImageNet
would crush the competition and kept pushing Krizhevsky to try.

Krizhevsky had already written a highly optimized library for running convolutional
networks on GPUs, called cuda-convnet. He took two **NVIDIA GeForce GTX 580** cards
(consumer gaming hardware, about $500 each, with 3 GB of memory apiece) and trained a
network on ImageNet. Training ran for about a week, reportedly on a machine in his
bedroom at his parents' house.

The network had about 60 million parameters and eight learned layers (five
convolutional, three fully connected), and it was **too big to fit on one card**. So
Krizhevsky split it in half: each GPU held half of each layer's neurons, and the two
communicated only at certain layers. This was **model parallelism** born of
necessity. A decade later, splitting a model across GPUs because it doesn't fit on
one would become a routine part of serving every large language model.

The results were announced in the fall of 2012 at the ImageNet workshop in Florence.
The network, soon known as **AlexNet**, had a top-5 error of **15.3%**. Second place,
with the best hand-engineered features, got **26.2%**. In a field used to gaining a
point or two a year, it was an earthquake. Some people assumed there must be a
mistake.

The paper (*"ImageNet Classification with Deep Convolutional Neural Networks,"*
Krizhevsky, Sutskever, and Hinton, NIPS 2012) combined pieces already on our table:
**scale**, **GPUs**, **ReLU** activations (training several times faster than
sigmoid), **dropout**, and **data augmentation** (random crops, flips, and color
shifts). None individually radical. Together, decisive. Within two years almost
every top ImageNet entry was a deep CNN; within three, hand-designed features had
nearly vanished from computer vision. LeCun had been saying this since 1989. He'd
finally been proven right, by someone else's students.

### The auction

Shortly after, Hinton, Krizhevsky, and Sutskever formed a company called
**DNNresearch**. It had no products and three employees. In December 2012, at the
NIPS conference at Lake Tahoe, Hinton ran an auction. According to Cade Metz's book
*Genius Makers*, the bidders included **Google**, **Microsoft**, **Baidu**, and a
small London startup called **DeepMind**, with bids submitted by email from Hinton's
hotel room. The price climbed into the tens of millions. Hinton eventually stopped
it and accepted Google's offer, reportedly **$44 million**.

The message to the tech industry was unmistakable. Facebook hired **Yann LeCun** in
2013 to start its AI lab, **FAIR**. Baidu hired **Andrew Ng**. Google bought DeepMind
in early 2014, reportedly for more than $500 million. Salaries for top researchers
climbed to levels normally seen only by star athletes.

And everyone needed GPUs.

## NVIDIA becomes an AI company

NVIDIA moved fast. In 2014 it released **cuDNN**, a library of highly optimized GPU
kernels for neural network operations, so frameworks (Piece 3) could call NVIDIA's
code instead of writing their own. Each new generation of chips added features aimed
at deep learning, most importantly **tensor cores** (starting with the Volta
generation in 2017): specialized units that multiply small matrices in one step, in
lower precision, many times faster than ordinary cores.

In 2016 NVIDIA released the **DGX-1**, a box with eight GPUs designed for deep
learning. Jensen Huang personally delivered the first one to a young nonprofit in
San Francisco called **OpenAI**. NVIDIA's stock began a climb that would make it,
within a decade, one of the most valuable companies in the world.

### Google builds a chip for inference

Google took a different route. In May 2016 it announced the **Tensor Processing
Unit (TPU)**, its own custom chip for neural networks. Here's the detail that
matters for our puzzle: the **first TPU was built for inference**, not training.
Google had calculated that if every user used voice search for just a few minutes a
day, running the neural speech models would require doubling its data centers. So it
built a chip to run trained models cheaply. Later TPU generations handled training
too, and Google would later train enormous models like **PaLM** on thousands of them.

In 2016, before anyone had heard of ChatGPT, the cost of running neural networks for
millions of users was already reshaping the hardware of the largest tech companies.
That's the problem every engine piece in this puzzle is about.

## Splitting models across chips

As models grew, they outgrew single GPUs entirely, and AlexNet's improvised split
became a discipline.

In 2019 NVIDIA researchers published **Megatron-LM**, showing how to split each
transformer layer's weight matrices across several GPUs, so each GPU computes part
of every matrix multiplication and they combine results with fast communication.
This is **tensor parallelism**. It scaled training to 8.3 billion parameters, and
it's exactly how inference engines today run models too big for one GPU. Its
cousins are **pipeline parallelism** (different layers on different GPUs) and,
later, **expert parallelism** for mixture-of-experts models (Piece 16).

Tensor parallelism only works if GPUs can talk to each other very fast, so the chip
interconnect, NVIDIA's **NVLink**, became as important as the chips themselves.

## The modern engine room

Here are the chips this book's engine pieces mostly run on:

| | NVIDIA A100 (2020) | NVIDIA H100 SXM (2022) |
|---|---|---|
| Dense FP16/BF16 math | ~312 TFLOP/s | ~990 TFLOP/s |
| Memory bandwidth (HBM) | ~2.0 TB/s | ~3.35 TB/s |
| Memory capacity | 40 or 80 GB | 80 GB |

Look closely at the two middle rows. A GPU has two speeds: how fast it can
**compute**, and how fast it can **read memory**. On an H100, it can do about 300
floating-point operations in the time it takes to read one byte from its main
memory. That ratio turns out to be the most important number in this whole book.
Piece 11 is about what happens when a workload can't use all that compute because
it's stuck waiting on memory, which is exactly the situation a language model is in
when it generates one token at a time.

There's another detail: GPU memory has layers. The main memory, **HBM**
(high-bandwidth memory), is large (tens of gigabytes) and fast by ordinary
standards. But inside the chip there's a tiny amount of much faster **on-chip
SRAM**, a few hundred kilobytes per compute unit. Piece 12 is about the people who
redesigned attention around that difference.

The hardware has kept moving. NVIDIA's **H200** (2024) added more, faster memory
(141 GB of HBM3e at about 4.8 TB/s), which directly helps memory-bound generation.
The **Blackwell** generation (B200, GB200, from late 2024 into 2025) added **FP4**
tensor cores, more memory, and **NVL72** racks connecting 72 GPUs with NVLink into
what behaves like one giant GPU, aimed squarely at serving huge models. **AMD**'s
**MI300X** (late 2023), with 192 GB of memory, became a credible alternative.
Specialized inference chips from companies like **Groq** and **Cerebras** compete on
extreme generation speed. And so the old question from the Lisp machine era is back:
will specialized AI chips beat general GPUs, or will general hardware keep catching
up? It's very much open.

## Where this piece fits

The GPU is the board. Every other piece is laid on it.

It explains why the **model** pieces look the way they do: the transformer (Piece 7)
won partly because it turned language processing into big, parallel matrix
multiplications, which is what GPUs want. It explains the **scale** of models (Piece
9): their size is set by how many GPUs labs could afford and how much memory those
GPUs had.

And it sets up the whole second half of the puzzle. GPUs are enormously fast at math
and comparatively slow at reading memory. Language model generation, one token at a
time, does very little math per byte of memory it reads. That mismatch is the
central problem of inference, and pieces 11 through 16 are the history of the people
who learned to work around it.

---

## Forge Connection

**CUDA is the floor you stand on.** Every kernel your engine launches, through
PyTorch, Triton, or hand-written CUDA, runs on the platform NVIDIA released in 2007.

**Know your chip's two speeds.** Before optimizing anything, write down your GPU's
peak math throughput and memory bandwidth, and compute their ratio:

```python
peak_flops = 990e12      # H100 BF16 dense
bandwidth  = 3.35e12     # bytes/sec
ridge      = peak_flops / bandwidth    # ≈ 295 FLOPs per byte
```

Any operation doing fewer FLOPs per byte than that is **memory-bound** on that chip.
(Piece 11 shows that single-token decode does about 1.)

**Use the tensor cores.** Tensor cores only kick in for supported dtypes (FP16,
BF16, and on newer chips FP8 and FP4) and favor dimensions that are multiples of 8
or 16. Running in FP32 leaves most of the chip idle. Most engines run weights and
activations in BF16 and accumulate in FP32 internally.

**Tensor parallelism, the AlexNet split grown up.** When a model doesn't fit on one
GPU, the standard split for a transformer layer is:

- **column-parallel** for the Q/K/V and MLP up/gate projections (each GPU computes a
  slice of the output features; for attention, that's a subset of heads),
- **row-parallel** for the attention output and MLP down projections (each GPU
  computes a partial sum),
- one **all-reduce** after each row-parallel layer to add the partial sums.

Two all-reduces per layer is the communication cost of tensor parallelism. That's
why it's normally used only within a machine connected by NVLink.

**Measure with synchronization.** GPU kernels run asynchronously. Time them with
`torch.cuda.synchronize()` before reading the clock, or with CUDA events, or your
measurements will mostly be of how fast Python can enqueue work.

---

*Next: Piece 5 — Words as Numbers. How text gets into the model and out again:
learned word vectors you can do arithmetic on, a 1994 compression trick, and why
a streaming detokenizer has to wait for half a character.*

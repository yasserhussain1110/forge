# Chapter 3 — Rules and Gradients (1980–1995)

> *In the 1980s, AI split into two very different stories. In one, the field
> became a business and crashed. In the other, a handful of researchers found the
> algorithm that would eventually change everything, and almost nobody cared.*

---

## 1. AI gets a job

In 1978 the Digital Equipment Corporation (DEC) had a problem. Its VAX
minicomputers were sold in a huge number of configurations: different
processors, memory boards, disk drives, cables, cabinets, and power supplies.
Every customer order had to be checked by a human expert to make sure all the
parts would actually fit and work together. Mistakes were common and expensive.

**John McDermott**, a researcher at Carnegie Mellon, built DEC a program called
**R1**, later renamed **XCON** (eXpert CONfigurer). XCON was a set of rules
written in a language called OPS5:

```
IF   the current context is assigning devices to Unibus modules
AND  there is an unassigned dual-port disk drive
AND  the type of controller it requires is known
AND  there are two such controllers, neither of which has any devices assigned
THEN assign the disk drive to each of the controllers
```

It started with a few hundred rules and grew to thousands. By the
mid-1980s it was processing the large majority of DEC's orders, and DEC
reported savings in the tens of millions of dollars a year.

For the first time, AI was making serious money.

### The expert system boom

XCON kicked off a gold rush. The recipe was straightforward:

1. Find a domain where human experts make valuable decisions.
2. Send a **knowledge engineer** to interview the experts.
3. Turn their know-how into hundreds or thousands of if-then rules.
4. Run the rules with an **inference engine** that chains them together.

(Yes, *inference engine*. The phrase meant something different in 1985: the
part of an expert system that applied rules to facts to draw conclusions. It's
an odd bit of history that the term came back forty years later for the software
that runs neural networks.)

**MYCIN**, built at Stanford in the 1970s by **Edward Shortliffe**, diagnosed
bacterial blood infections and recommended antibiotics. In one evaluation its
recommendations were rated as good as or better than those of infectious
disease experts. It introduced **certainty factors**, a way of attaching
confidence numbers to rules. It was never used clinically, partly because of
legal and ethical questions about who was responsible if a computer was wrong,
questions we are still arguing about.

By the mid-1980s, hundreds of companies were building expert systems for credit
approval, oil exploration, equipment diagnosis, tax advice, and more. Companies
like Teknowledge and IntelliCorp sold expert system "shells" so you could build
your own. Corporate AI departments sprang up. The AI industry grew to a reported
billion dollars a year.

## 2. Japan's moonshot

In 1982 Japan's Ministry of International Trade and Industry (MITI) launched
the **Fifth Generation Computer Systems** project. The plan was to leapfrog the
West by building massively parallel computers designed to run logic programs
(specifically Prolog) at enormous speed. These machines would carry on
conversations, translate languages, interpret pictures, and reason like
humans.

Japan was at the height of its economic power. Its companies had beaten
American and European manufacturers in cars, steel, and consumer electronics.
The idea that it might do the same in computing caused real alarm in the West.

The responses came quickly:

- In the U.S., a consortium of companies formed the **Microelectronics and
  Computer Technology Corporation (MCC)** in 1982.
- DARPA launched the **Strategic Computing Initiative** in 1983, putting about
  a billion dollars over a decade into AI, chips, and autonomous systems,
  including an autonomous land vehicle and a "pilot's associate."
- Britain launched the **Alvey Programme**, partly reversing the Lighthill cuts.
- Europe launched **ESPRIT**.

The first AI winter was officially over. Money was flowing again.

### Cyc

At MCC, a researcher named **Doug Lenat** launched the most ambitious knowledge
project ever attempted. **Cyc** (from en*cyc*lopedia), started in 1984, would
hand-encode common sense, the millions of everyday facts that symbolic AI kept
running into. Teams of people would write them down in a formal logic language:
that every tree is a plant, that plants die, that a person who is dead can't
buy anything.

Lenat estimated it would take about a decade. Cyc was still being developed in
the 2020s, after Lenat's death in 2023, having accumulated millions of
assertions. It never became the foundation of general intelligence that Lenat
hoped for. In a sense, Cyc is the most heroic test of the symbolic hypothesis:
if you write down enough common sense by hand, will intelligence follow? The
answer, after forty years, appears to be no, or at least not that way.

## 3. The machines built for AI

The symbolic AI boom had a hardware side. AI programs were written in LISP,
and LISP ran slowly on ordinary computers of the day. So companies built
**LISP machines**, workstations designed specifically to run LISP fast.

**Symbolics**, spun out of the MIT AI Lab in 1980, was the most famous. Its
machines had beautiful development environments, years ahead of their time,
and cost tens of thousands of dollars. (In 1985, Symbolics registered
symbolics.com, the first `.com` domain ever registered.) **Lisp Machines Inc.
(LMI)**, Texas Instruments, and Xerox also built them.

For a few years they were the dream machines of AI.

## 4. The connectionists regroup

While the expert system industry boomed, the neural network researchers were
coming back from the cold.

### Hopfield's physics

In 1982 **John Hopfield**, a physicist at Caltech, published a paper showing
that a network of simple binary neurons, with symmetric connections, behaved
like a physical system with an **energy**. As the neurons updated, the energy
always went down until the network settled into a stable state. If you stored
memories as low-energy states, the network could recall a whole memory from a
partial or noisy cue. It was content-addressable memory: give it half a face
and it fills in the rest.

**Hopfield networks** made neural networks respectable again among physicists
and mathematicians, because they connected them to well-understood physics.
(In 2024 Hopfield shared the Nobel Prize in Physics with Geoffrey Hinton for
foundational work on machine learning with neural networks.) There's also a
neat modern twist: in 2020 researchers showed that a modernized form of
Hopfield network's update rule is mathematically equivalent to the attention
mechanism in transformers.

### Boltzmann machines

In 1985 **Geoffrey Hinton** and **Terry Sejnowski** introduced the **Boltzmann
machine**, a stochastic network that learned probability distributions using
ideas from statistical mechanics. It had hidden units, and it had a learning
rule for them, which was the important part: here was a multi-layer network that
could learn internal representations. In practice Boltzmann machines were
painfully slow to train. But Hinton would come back to a restricted version of
them twenty years later, and it would set off the deep learning revolution.

## 5. Backpropagation's moment

In 1986 **David Rumelhart**, **Geoffrey Hinton**, and **Ronald Williams**
published a short paper in *Nature* titled *"Learning representations by
back-propagating errors."*

They hadn't invented the underlying math. As Chapter 2 showed, Linnainmaa and
Werbos (and others) had gotten there first. What they did was make it
*work* and make it *matter*. They showed, with clear experiments, that a
multi-layer network trained with backpropagation would discover useful
**internal representations** on its own. The hidden units learned features that
no one had designed.

### How backprop works

Recall the credit assignment problem: when a multi-layer network is wrong, how
much should each hidden weight change? Backprop answers it in two passes.

**Forward pass.** Feed the input through the network layer by layer,
computing and saving each layer's output, and finally the loss.

**Backward pass.** Starting from the loss, work backward. At each layer, use the
chain rule to compute:

- how much the loss changes with respect to this layer's **weights** (so you
  can update them), and
- how much it changes with respect to this layer's **inputs** (so you can pass
  the blame further back to the previous layer).

```
# forward
h      = activation(W1 @ x)
y_hat  = W2 @ h
loss   = (y_hat - y)²

# backward (chain rule)
d_yhat = 2 * (y_hat - y)
d_W2   = d_yhat ⊗ h            # gradient for W2
d_h    = W2.T @ d_yhat         # blame passed back to hidden layer
d_pre  = d_h * activation'(W1 @ x)
d_W1   = d_pre ⊗ x             # gradient for W1

# update
W1 -= lr * d_W1
W2 -= lr * d_W2
```

The backward pass costs about the same as the forward pass, maybe two or three
times as much. That's what makes backprop practical: you get gradients for
every weight in the network for roughly the price of running it a few times.

To make backprop work, the 1986 paper used smooth activation functions (the
**sigmoid**, an S-shaped curve) instead of Rosenblatt's hard step. A step has
zero derivative almost everywhere, so no blame can flow through it. Smoothness
was what let gradients pass backward.

With backprop, XOR was trivial. So were many problems *Perceptrons* had
described as hard. The limitation that had frozen the field for fifteen years
was gone.

### The PDP books

The same year, Rumelhart, McClelland, and the PDP group published a two-volume
work, ***Parallel Distributed Processing: Explorations in the Microstructure of
Cognition***. It laid out the connectionist vision: intelligence emerges from
many simple units interacting in parallel, knowledge is distributed across
connection weights, and learning is gradual adjustment of those weights.

The PDP books were unexpected bestsellers for academic texts. A generation of
students read them. The word "connectionism" came back into fashion.

### NETtalk

In 1987 Terry Sejnowski and **Charles Rosenberg** built **NETtalk**, a network
that learned to pronounce English text, converting letters to phonemes which
were fed into a speech synthesizer. Recordings of its training became famous:
at first the network babbles, then it produces something like syllables, then
increasingly clear speech, like a child learning to talk. Sejnowski played the
recording on the *Today* show. It was a public demonstration that a network could
learn a messy, rule-riddled skill like English pronunciation from examples
alone.

### Universal approximation

In 1989 **George Cybenko**, and separately **Kurt Hornik**, **Maxwell
Stinchcombe**, and **Halbert White**, proved the **universal approximation
theorem**: a neural network with a single hidden layer, given enough hidden
units, can approximate any continuous function as closely as you like.

This is often misunderstood. It doesn't say such a network is *easy to train*,
or that it needs a *reasonable* number of units, or that it will *generalize*
to new examples. It only says the right weights exist. But it gave connectionists
a theoretical guarantee that their machines were, in principle, powerful enough.

## 6. LeCun reads the mail

In 1987 a young French researcher named **Yann LeCun** finished his PhD in
Paris, having independently worked out a form of backpropagation, and went to
Toronto to work with Hinton as a postdoc. In 1988 he joined **AT&T Bell Labs**
in New Jersey, the same lab where Shannon had invented information theory.

At Bell Labs, LeCun took Fukushima's Neocognitron idea and trained it with
backpropagation. The result was the **convolutional neural network (CNN)**.

The key insight was **weight sharing**. In an image, a useful feature (say, a
vertical edge) can appear anywhere. Instead of learning a separate edge detector
for every position, a convolutional layer learns *one* small filter and slides
it across the whole image. This drastically reduces the number of weights,
makes the network robust to where things appear, and builds in the structure of
images.

In 1989 LeCun and colleagues published results on reading handwritten ZIP codes
from U.S. Postal Service mail. The networks worked well enough to deploy. Over
the 1990s, a later design called **LeNet-5** was used commercially to read
handwritten checks. By the late 1990s, by LeCun's account, systems based on it
were reading a significant fraction of all checks written in the United States.

Neural networks had a real job too. It was a narrow one, but real.

## 7. Recurrent networks and a fatal flaw

Images have a fixed size. Language doesn't. A sentence can be five words or
fifty. How do you feed variable-length sequences into a network?

The answer of this era was the **recurrent neural network (RNN)**. An RNN
processes a sequence one element at a time and carries a **hidden state**
forward from step to step:

```
h_0 = zeros
for x_t in sequence:
    h_t = tanh(W_h @ h_{t-1} + W_x @ x_t)
    y_t = W_y @ h_t
```

The hidden state is the network's memory of everything it has seen so far.
**Michael Jordan** (the machine learning researcher, not the basketball player)
in 1986 and **Jeffrey Elman** in 1990 developed influential versions. Elman
showed that a simple RNN trained to predict the next word in sentences learned
internal representations that grouped words into categories like nouns and
verbs, and animate and inanimate things, without being told what any of those
categories were.

Pause on that. In 1990 a small network trained on **next-word prediction**
discovered grammatical categories by itself. It's Shannon's game again, now
played by a learning machine, and it's already producing hints of understanding.

### Vanishing gradients

But RNNs had a fatal flaw. To train them, you **unroll** the network through
time and backpropagate through every step. In a sequence of 100 words, the
gradient for the first word passes back through 100 copies of the same weight
matrix and the same squashing activation.

Multiply a number by 0.9 a hundred times and you get about 0.00003. Multiply it
by 1.1 a hundred times and you get about 13,780. Gradients flowing back through
many steps either **vanish** to nothing or **explode** to infinity.

In 1991 a German student named **Sepp Hochreiter** analyzed this problem in his
diploma thesis, supervised by **Jürgen Schmidhuber** in Munich. In 1994 **Yoshua
Bengio**, Patrice Simard, and Paolo Frasconi published an influential analysis
of the same problem. The upshot: simple RNNs effectively couldn't learn
dependencies more than ten or so steps back. They could see the last few words
of a sentence but not the beginning of the paragraph.

Hochreiter and Schmidhuber's fix, the LSTM, would arrive in 1997 (Chapter 4).
The real fix, getting rid of recurrence altogether, would wait until 2017.

## 8. The statisticians quietly win

While connectionists and symbolists argued, a third approach was taking over
real-world speech and language systems: **statistics**.

At IBM, a team led by **Fred Jelinek** attacked speech recognition with
probability models rather than linguistic rules. They used **hidden Markov
models (HMMs)** for acoustics and **n-gram language models**, Shannon's idea
from 1948 now powered by large text collections and real computers, to predict
which word sequences were likely.

The results beat rule-based systems decisively. Jelinek is credited with a
famous line, roughly: *every time I fire a linguist, the performance of the
speech recognizer goes up.* (He reportedly said it was a joke. Linguists did not
uniformly find it funny.)

Around 1990, another IBM team (**Peter Brown**, **Stephen Della Pietra**,
**Vincent Della Pietra**, **Robert Mercer**, and others) applied the same
thinking to machine translation. Their **Candide** system learned to translate
French to English from millions of sentences of Canadian parliamentary records,
which were published in both languages. No grammar rules. No dictionary written
by linguists. Just statistics over parallel text.

This was the first strong evidence for a lesson that would define the next
thirty years: **data beats cleverness**. Given enough examples, simple models
with learned parameters outperformed carefully engineered expert knowledge. It
would take neural networks another two decades to inherit this insight, and when
they did, they would take it further than anyone imagined.

(A small footnote of history: Brown and Mercer soon left IBM to join a hedge fund
called Renaissance Technologies, applying the same statistical modeling to
financial markets with enormous success.)

## 9. Learning to play

Two more threads from this era will matter later.

**Reinforcement learning.** **Richard Sutton** and **Andrew Barto** developed
the modern theory of learning from reward: an agent takes actions, receives
rewards, and learns to choose actions that maximize future reward. Sutton's
**temporal-difference (TD) learning** (1988) and **Chris Watkins's
Q-learning** (1989) became its foundations. Sutton and Barto's textbook,
*Reinforcement Learning: An Introduction* (1998), became the field's bible.
(They received the 2024 Turing Award for this work.)

**TD-Gammon.** In 1992 **Gerald Tesauro** at IBM combined a neural network with
TD learning and had it play backgammon against itself. With no expert
knowledge beyond the rules, **TD-Gammon** reached the level of top human
players and even changed how experts played certain opening moves. It was the
first great self-play success for a neural network, the direct ancestor of
AlphaGo, and a preview of the reinforcement learning techniques that would
later turn raw language models into chat assistants.

## 10. The second winter

Then the bottom fell out of the AI business.

### The LISP machine crash

In 1987 the market for LISP machines collapsed. General-purpose workstations
from Sun Microsystems and others, and soon ordinary PCs, had become fast enough
to run LISP well. They were much cheaper and could do everything else too.
There was no reason to buy a $70,000 specialized machine. Symbolics, LMI, and
the rest declined or went under within a few years.

This would become a recurring lesson in computing: specialized hardware wins only
until general-purpose hardware catches up. (The same pressure applies to today's
AI chips. GPUs started as specialized graphics hardware and became general
enough for AI. Will the next generation of specialized AI chips beat them? The
question is very much open.)

### The expert systems fade

Expert systems turned out to be:

- **Brittle.** Outside their narrow domain, or when faced with an unexpected
  case, they failed badly and without warning.
- **Expensive to build.** Getting knowledge out of experts was slow and painful.
  Experts often couldn't explain what they knew. This was called the **knowledge
  acquisition bottleneck**.
- **Expensive to maintain.** As XCON grew to thousands of rules, keeping it
  correct became a full-time job for a team. Rules interacted in ways nobody
  could predict.
- **Unable to learn.** They didn't get better with experience. Every
  improvement had to be written by hand.

Companies quietly stopped calling things "AI." The useful parts of expert
systems survived as "business rules engines" and similar tools, deliberately
avoiding the term.

### The big programs end

Japan's Fifth Generation project ended in the early 1990s. It produced real
research and trained many engineers, but its parallel logic machines were
outpaced by ordinary computers, and its grand goals of conversation and
reasoning were nowhere near met. DARPA's Strategic Computing Initiative was
scaled back as well. The autonomous land vehicle, for one, crawled along at a
few miles per hour.

From about 1987 to the mid-1990s, AI went through its **second winter**. The
word itself became something of a liability. Researchers rebranded their work as
"machine learning," "informatics," "knowledge-based systems," or "computational
intelligence."

### And the neural networks?

The connectionist revival also slowed in the early 1990s. Backprop worked on
small networks, but deeper networks were hard to train (vanishing gradients
again), computers were still slow, and datasets were small. Other methods,
which you'll meet in Chapter 4, started beating neural networks on standard
benchmarks with stronger theory and less fiddling. Hinton, LeCun, and Bengio
kept going. Most of the field moved on.

## 11. What the 1980s and early 90s taught

**Hand-written knowledge doesn't scale.** Expert systems and Cyc were the
largest experiments ever run on encoding intelligence by hand. They worked in
narrow niches and failed to generalize.

**Learned representations are powerful.** Backprop showed that hidden units
discover their own features. Elman's network discovered grammar from next-word
prediction. LeCun's CNNs learned edge and stroke detectors.

**Statistics plus data beats rules.** IBM's speech and translation work
showed it in production.

**Depth and sequence length were still unsolved.** Vanishing gradients limited
how deep networks could be and how far back RNNs could remember.

**Hardware decides.** LISP machines died because general hardware caught up.
Neural networks stalled partly because hardware was too slow. When the right
hardware finally arrived, in the form of graphics cards for video games, it
would change everything.

---

## Forge Connection

**Your engine is the forward pass, nothing more.** Backprop has two halves.
Training needs both. Inference needs only the first. Every layer in forge
computes outputs from inputs and throws away everything it doesn't need for the
next token. A training framework has to save activations for the backward pass,
which can take more memory than the weights themselves. An inference engine can
free them immediately. The memory you would have spent on activations goes to
the KV cache and to bigger batches instead.

**Smooth activations, still.** The sigmoid of 1986 gave way to ReLU, then GELU,
then SiLU (also called swish: `x * sigmoid(x)`). Your MLP's `silu` is a direct
descendant of the smooth activations that made backprop possible. During
inference the smoothness doesn't matter, since no gradient flows, but the model
was trained with it, so you must compute exactly the same function or you'll
shift every activation the model learned to expect.

**Weight sharing, everywhere.** LeCun's convolutions share one filter across
every image position. Your transformer shares its weights across every
**token position**: the same `W_q`, `W_k`, `W_v`, and MLP weights apply to
token 1 and token 4,000. That's why prefill can process a whole prompt as one
big matrix multiply, `[seq_len, d_model] @ [d_model, d_out]`, and why the
cost of each layer grows with sequence length while the number of weights
doesn't.

**RNN hidden state vs. KV cache.** An RNN squeezes the whole past into a single
fixed-size hidden vector. That's memory-efficient, since it's the same size at
step 10 or step 10,000, but it's a lossy bottleneck, and training it suffered
from vanishing gradients. A transformer keeps the key and value vectors for
*every* past token in the KV cache. Nothing is squeezed out, and attention can
reach any earlier token directly. The price is memory that grows linearly with
sequence length, and managing that growing memory is most of what Chapters 8
and 9 are about. (Some newer architectures, like Mamba in Chapter 10, try to get
the best of both.)

**"Inference engine" is a recycled name.** In 1985 it meant the rule-chaining
core of an expert system. Today it means the software that runs neural network
forward passes efficiently. You're building the second kind, but it's worth
knowing the name has history.

---

*Next: Chapter 4 — The Long Quiet (1995–2011). Neural networks fall out of
fashion, statistics rules, Deep Blue wins at chess, and in the background three
stubborn researchers, a graphics chip company, and a giant pile of labeled
images set up the explosion to come.*

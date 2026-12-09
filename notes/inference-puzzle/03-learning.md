# Piece 3 — Learning

> *An inference engine never trains anything. But every number it loads was put
> there by an algorithm that took forty years to be taken seriously.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [ ] 4 Engine Room
 [ ] 5 Words      [ ] 6 Memory    [ ] 7 Attention  [ ] 8 Position
 [ ] 9 Scale      [ ] 10 Manners  [ ] 11 The Wall  [ ] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

Piece 2 left us with a model made of weights, and a problem: a single layer of
weights can't learn much (it can't even learn XOR), and nobody knew how to train
more than one layer. This piece is the solution: **gradient descent** and
**backpropagation**, the pair of ideas that turns a pile of random numbers into a
model that can explain RoPE to a five-year-old.

This piece sits in an odd place in an *inference* puzzle. Your engine doesn't
contain it. It runs the model **forward** only: no loss, no gradients, no
updates. But it's shaped by learning everywhere you look. Every activation
function, every normalization layer, every residual connection is there because it
made training work. And the fact that inference needs only the forward half of
the algorithm is a big reason engines can be so much leaner than training
frameworks.

## An algorithm for telephone lines

The first half of the piece was invented by people who weren't trying to build
minds at all.

In 1960 at Stanford's electrical engineering department, **Bernard Widrow** and
his graduate student **Ted Hoff** built **ADALINE**, the Adaptive Linear Neuron.
It looked a lot like Rosenblatt's perceptron: a weighted sum of inputs. The
difference was in how it learned. Rosenblatt's rule only reacted to whether the
final yes/no answer was right. Widrow and Hoff instead measured *how far off* the
weighted sum was from the target, and tried to minimize the **squared error**:

```
error = target - (w · x)
loss  = error²
w     = w + learning_rate * error * x
```

That update, the **LMS** (least mean squares) or **delta rule**, is **gradient
descent**. Picture the loss as a landscape of hills and valleys over every
possible setting of the weights. The rule says: look at which way is downhill from
where you're standing, take a small step that way, repeat until you're at the
bottom.

Widrow and Hoff were thinking about signal processing, and ADALINE's descendants
ended up in adaptive filters, echo cancellers on telephone lines, and modems. Ted
Hoff went on to Intel, where he was one of the designers of the 4004, the first
commercial microprocessor.

So the learning rule that would train every large language model spent the 1960s
cancelling echoes on phone calls. It was waiting for neural networks to come back
for it, and for someone to figure out how to use it on more than one layer.

## The chain rule, discovered three times

The second half of the piece is how to push the gradient **backward** through many
layers, so that every weight, even ones buried deep in a hidden layer, learns how
it contributed to the error. The math is the **chain rule** from calculus: if the
output depends on layer 3, which depends on layer 2, which depends on layer 1, you
can find how the error changes with respect to each layer by multiplying local
derivatives together, working backward from the output.

The tragedy is that this was being discovered just as neural networks were being
abandoned (Piece 2), and so it was discovered, and ignored, repeatedly.

- In the early 1960s, control theorists including **Henry Kelley** and **Arthur
  Bryson** used similar backward calculations to optimize rocket and aircraft
  trajectories.
- In 1970 a Finnish master's student, **Seppo Linnainmaa**, described
  **reverse-mode automatic differentiation**: a general method for computing the
  derivatives of any program made of elementary operations, by recording the
  operations and sweeping backward through them. It costs about as much as running
  the program forward once. This is, essentially, the engine inside PyTorch's
  `loss.backward()`.
- In 1974 **Paul Werbos**, a Harvard PhD student, proposed in his thesis using this
  backward calculation to train multi-layer neural networks.

Linnainmaa had the general method. Werbos had the application. Almost nobody
noticed. The neural network community barely existed anymore.

## 1986: the comeback paper

The people who finally made it matter were a scattered group in psychology and
cognitive science who'd kept thinking about networks through the winter. In San
Diego in the late 1970s and early 80s, **David Rumelhart**, **James McClelland**,
and others formed a group that called itself the **PDP group**, for Parallel
Distributed Processing. Among them was a young British researcher named **Geoffrey
Hinton**, who'd finished his PhD in Edinburgh in 1978 working on neural networks
against his advisor's skepticism.

In 1986 Rumelhart, Hinton, and **Ronald Williams** published a short paper in
*Nature*: ***"Learning representations by back-propagating errors."*** They didn't
invent the math. What they did was make it **work** and make it **matter**. With
clear experiments, they showed that a multi-layer network trained this way would
discover useful **internal representations** on its own. The hidden units learned
features nobody had designed.

Here's backpropagation on a two-layer network:

**Forward pass.** Push the input through, layer by layer, *saving* each layer's
output, and compute the loss.

**Backward pass.** Starting from the loss, work backward. At each layer, use the
chain rule to find how much the loss changes with respect to this layer's
**weights** (so you can update them) and its **inputs** (so you can pass the blame
further back).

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

# update (gradient descent, Widrow and Hoff's step)
W1 -= lr * d_W1
W2 -= lr * d_W2
```

The backward pass costs only two or three times as much as the forward pass. You
get gradients for every weight in the network for the price of running it a few
times. That's what makes it practical.

To make it work, the paper used smooth activation functions (the **sigmoid**, an
S-shaped curve) instead of Rosenblatt's hard step. A step has zero derivative almost
everywhere, so no blame can flow back through it. Smoothness is what lets gradients
pass.

With backprop, XOR was trivial. So were many problems *Perceptrons* had described
as hard. The limitation that froze the field for fifteen years was gone. The same
year, Rumelhart, McClelland, and the PDP group published two volumes, ***Parallel
Distributed Processing***, laying out the connectionist vision: intelligence
emerges from many simple units interacting in parallel, knowledge is distributed
across connection weights, learning is gradual adjustment. They became unexpected
bestsellers for academic texts, and a generation of students read them.

### Proof by demonstration

In 1987 **Terry Sejnowski** and **Charles Rosenberg** built **NETtalk**, a network
that learned to pronounce English text, converting letters to phonemes fed into a
speech synthesizer. Recordings of its training became famous: at first it babbles,
then it produces something like syllables, then increasingly clear speech, like a
child learning to talk. Sejnowski played the recording on the *Today* show.

In 1989 **George Cybenko**, and separately **Kurt Hornik**, **Maxwell
Stinchcombe**, and **Halbert White**, proved the **universal approximation
theorem**: a network with one hidden layer, given enough hidden units, can
approximate any continuous function as closely as you like. It's often
misunderstood. It doesn't say such a network is easy to train, or that it needs a
reasonable number of units, or that it'll generalize. It only says the right
weights *exist*. But it gave connectionists a guarantee that their machines were, in
principle, powerful enough.

### Physicists join in

The revival had other threads. In 1982 **John Hopfield**, a physicist at Caltech,
showed that a network of binary neurons with symmetric connections behaves like a
physical system with an **energy** that always decreases as the neurons update,
settling into stable states. Store memories as low-energy states, and the network
recalls a whole memory from a partial cue: give it half a face and it fills in the
rest. **Hopfield networks** made neural networks respectable again among physicists.
(In 2024 Hopfield shared the Nobel Prize in Physics with Geoffrey Hinton for
foundational work on machine learning with neural networks. And in 2020,
researchers showed that a modernized Hopfield network's update rule is
mathematically equivalent to the **attention** mechanism of Piece 7. Some pieces
of this puzzle were the same shape all along.)

In 1985 Hinton and Sejnowski introduced the **Boltzmann machine**, a stochastic
network that learned probability distributions using ideas from statistical
mechanics, and, crucially, had a learning rule for its hidden units. It was
painfully slow to train. But Hinton would come back to a restricted version twenty
years later, and it would restart the field.

## Backprop gets a job

In 1987 a young French researcher named **Yann LeCun**, who'd independently worked
out a form of backpropagation in his Paris PhD, went to Toronto as Hinton's postdoc.
In 1988 he joined **AT&T Bell Labs** in New Jersey, the same lab where Shannon had
invented information theory.

LeCun took an idea from Japan. In 1980 **Kunihiko Fukushima** had published the
**Neocognitron**, a multi-layer network for recognizing handwritten characters,
inspired by Hubel and Wiesel's Nobel-winning discoveries about the visual cortex: it
had local receptive fields and repeated feature detectors across the image. It was
essentially the architecture of the **convolutional neural network**, minus a good
way to train it. LeCun trained it with backprop.

The key idea was **weight sharing**. A useful feature, like a vertical edge, can
appear anywhere in an image. Instead of learning a separate edge detector for every
position, a convolutional layer learns *one* small filter and slides it across the
image. Far fewer weights, robustness to where things appear, and the structure of
images built in.

In 1989 LeCun and colleagues published results reading handwritten ZIP codes from
U.S. mail, good enough to deploy. A later design, **LeNet-5**, described in a 1998
paper with **Léon Bottou**, **Yoshua Bengio**, and **Patrick Haffner**, was used
commercially to read handwritten checks; by the late 1990s, by LeCun's account,
systems based on it read a significant fraction of all checks written in the U.S.
That paper also introduced **MNIST**, 70,000 small images of handwritten digits,
which became the "hello world" of machine learning for two decades.

Weight sharing will come back in a different form. A transformer shares its
weights across every **token position**: the same matrices apply to token 1 and
token 4,000. That's why an engine can process a whole prompt as one big matrix
multiplication.

## The long quiet

And then, despite all that, neural networks fell out of fashion again.

Backprop worked on small networks, but deeper ones were hard to train (gradients
faded to nothing as they passed back through many layers, a problem we'll meet
properly in Piece 6), computers were slow, and datasets were small. Through the
mid-1990s and 2000s, other methods beat neural networks on most benchmarks, with
stronger theory and less fiddling.

The most elegant was the **support vector machine**. In 1995 **Corinna Cortes** and
**Vladimir Vapnik**, both at Bell Labs (in the same building as LeCun), published its
modern form. It asks the perceptron's question (where to draw the line between two
classes?) but demands the *best* line, the one with the widest margin. Finding it is
a **convex** optimization problem: one best answer, guaranteed found, no local
minima, no fiddling with learning rates. Its secret weapon was the **kernel
trick**: data that can't be separated by a line (like XOR) often can be after
mapping it into a higher-dimensional space, and an SVM only ever needs **dot
products** between points, which a kernel function computes in the high-dimensional
space without going there. SVMs came with **Vapnik–Chervonenkis theory**, a
mathematical account of when a learner generalizes. Neural networks had nothing
like it.

There's a famous anecdote about the mood at Bell Labs. In 1995 Vapnik and **Larry
Jackel** (LeCun's boss) reportedly made two bets, witnessed and signed by LeCun.
Jackel bet that by 2000 there'd be a theoretical explanation of why big neural nets
work well. Vapnik bet that by 2005 nobody would use neural nets anymore. Both lost.
People kept using neural nets, and nobody fully explained them. Nobody has yet.

Other methods flourished. **Yoav Freund** and **Robert Schapire**'s **AdaBoost**
(1995) combined many weak classifiers into a strong one. **Leo Breiman**'s **random
forests** (2001) averaged the votes of many decision trees. For tabular data,
tree-based methods are still often the best choice today. And AI as a whole was
rebuilt on probability: **Judea Pearl**'s **Bayesian networks** (laid out in his
1988 book) gave a rigorous way to reason under uncertainty, and graphical models
became the backbone of machine learning research. Pearl received the Turing Award
in 2011.

If you were a graduate student around 2000 and told your advisor you wanted to
work on neural networks, you'd probably have gotten a patient look. LeCun later
recalled reviewers rejecting papers simply because they used neural networks.
Hinton said he sometimes avoided the phrase in his own papers. Bengio, in Montreal,
had trouble attracting students.

## The conspiracy

In 2004 Hinton, by then at the University of Toronto, got funding from the
**Canadian Institute for Advanced Research (CIFAR)** for a program called **Neural
Computation and Adaptive Perception**. It was small, perhaps half a million
Canadian dollars a year, but it gave Hinton, LeCun (now at NYU), Bengio, and a
small community a place to meet, share ideas, and keep each other going. They
half-jokingly called themselves a conspiracy. The plan was to rebrand neural
networks as **"deep learning"** and to show that networks with many layers could
learn things shallow methods couldn't.

In 2006 Hinton, **Simon Osindero**, and **Yee-Whye Teh** published *"A Fast Learning
Algorithm for Deep Belief Nets,"* and Hinton published a paper with **Ruslan
Salakhutdinov** in *Science*. The trick was **greedy layer-wise pretraining**: train
the deep network one layer at a time, each layer a **restricted Boltzmann machine**
(the simplified version of the 1985 Boltzmann machine) learning to model the layer
below without any labels. Then **fine-tune** the whole stack with backprop.

It worked, and the message mattered more than the method: **deep networks can be
trained, and depth helps.** Within a few years the specific technique became
unnecessary. But the *pattern*, unsupervised **pretraining** followed by
**fine-tuning**, came back transformed as the entire strategy behind GPT: pretrain
on raw text with no labels, then fine-tune for what you want. It's a piece that
changed shape before it found its slot.

## The toolkit that made depth work

Between 2010 and 2016, a series of small, unglamorous fixes made deep networks
reliably trainable. Each one is visible in the model your engine loads.

**ReLU (around 2010–2012).** The **rectified linear unit**, `max(0, x)`, replaced
the sigmoid. Its gradient is 1 for any positive input, so it doesn't squash
gradients the way sigmoids do, and networks trained several times faster. ReLU
became **GELU** in BERT and GPT-2, then **SiLU** (`x * sigmoid(x)`, also called
swish) in the gated MLPs of Llama and most modern models.

**Dropout (2012).** During training, randomly switch off neurons, forcing the
network not to rely on any single one. Introduced by Hinton's group, with a fuller
2014 paper by **Nitish Srivastava** and colleagues. (At inference, dropout is simply
off.)

**Adam (2014).** **Diederik Kingma** and **Jimmy Ba**'s optimizer adapts the step
size for each weight separately, based on running averages of its gradients and
their squares. It was robust, needed little tuning, and became the default. Almost
every LLM you can download was trained with Adam or its variant **AdamW**.

**Normalization (2015–2016).** **Sergey Ioffe** and **Christian Szegedy**'s **batch
normalization** (2015) normalized each layer's activations across the training
batch, making deep networks train faster and more stably. For variable-length
sequences it fit badly, so language models adopted **layer normalization** (Ba,
Kiros, and Hinton, 2016), which normalizes across the features of each example
instead. A further simplification, **RMSNorm**, is in your engine (Piece 7).

**Residual connections (2015)** are so important they get their own place in Piece
6.

There was also the creative branch of the family. In 2014 **Ian Goodfellow**, then a
PhD student in Montreal, came up with **generative adversarial networks** (GANs),
reportedly after an argument in a bar: a generator tries to produce realistic fakes
and a discriminator tries to catch them. In late 2013 **Kingma** and **Max Welling**
had introduced **variational autoencoders**. These started the era of networks that
**create**, the line that leads to image generation, while language generation would
take its own route through the loop of Piece 1.

## Frameworks: backprop for free

Writing backprop by hand for each new architecture was slow and error-prone. The
frameworks changed that.

In Montreal, Bengio's group built **Theano** (around 2007–2008), a Python library that
compiled math expressions to run on GPUs and computed gradients automatically, the
ancestor of every modern deep learning framework. **Torch7** followed in 2011.
**Caffe** (2013, **Yangqing Jia** at Berkeley) made it easy to define and train CNNs
from configuration files. **Keras** (2015, **François Chollet**) offered a simple
high-level API. Google's **TensorFlow** (November 2015) defined computations as a
static graph, then executed it, and dominated for a few years. Facebook's **PyTorch**
(January 2017), built on Lua Torch, ran computations **eagerly**, as ordinary
Python, line by line. Researchers loved it, and by the early 2020s it dominated
research. Nearly every open model you can download ships in a format designed around
it.

All of them used **automatic differentiation**, Linnainmaa's 1970 reverse-mode
autodiff, so researchers only wrote the forward pass and got the backward pass for
free. A new architecture went from a month of derivation and debugging to an
afternoon of Python. The pace of research exploded. Attendance at the NIPS
conference (renamed **NeurIPS** in 2018) went from about 1,000 in the early 2000s to
over 8,000 by 2017, with registrations selling out in minutes.

## Where this piece fits

Learning is the piece that fills in Piece 2. The weights are the contents; learning
is how the contents got there.

For an inference engine, the most important thing about this piece is which **half**
of it you use. Backpropagation has a forward pass and a backward pass. Training
needs both, and to do the backward pass it must **save** every layer's intermediate
activations, which can take more memory than the weights themselves, plus optimizer
state (Adam keeps two extra numbers for every weight). Inference needs only the
forward pass, and it can throw away each layer's activations as soon as the next
layer has used them.

That freed memory goes somewhere important. In Piece 11 we'll see that the thing
that actually fills an inference GPU isn't weights or activations. It's the **KV
cache**, the model's memory of the conversation so far. An inference engine is, in a
sense, what you get when you take a training framework, rip out the backward half,
and spend everything you saved on remembering more conversations at once.

---

## Forge Connection

**Turn the machinery off.** If your engine uses PyTorch, wrap inference in
`torch.inference_mode()` (or at least `torch.no_grad()`). Otherwise PyTorch builds
an autograd graph for every operation and keeps activations alive in case you call
`.backward()`, wasting memory and time.

```python
with torch.inference_mode():
    logits = model(input_ids)
```

**Match the activation exactly.** Your model was trained with a specific
activation, and every weight downstream learned to expect its outputs. Use exactly
that function. Even GELU has two variants (exact `erf`-based and a tanh
approximation) that differ slightly. Read `hidden_act` from the config: `"silu"` for
Llama-family models, `"gelu_pytorch_tanh"` for some others.

**Normalization is the first place precision bites.** RMSNorm divides by the root
mean square of the activations. Compute that in **float32** even if the rest of the
model runs in BF16, as reference implementations do. In low precision the sum of
squares can overflow or lose accuracy, and the error then propagates through every
later layer.

**Weight sharing across positions = batching for free.** Because every position
uses the same weights, prefill is one matrix multiply over all the prompt's tokens:

```python
h = x @ W   # x: [num_tokens, d_model]  — 1 token or 4,000, same weights
```

This is also why, in Piece 13, an engine can lump together tokens from *different*
requests into one big matrix multiply: as far as the linear layers are concerned, a
token is a token.

**Activations are temporary.** In your forward pass, don't keep per-layer outputs
around once the next layer has consumed them. The only things that must persist
between steps are the KV cache and the sampled tokens.

---

*Next: Piece 4 — The Engine Room. Graphics cards built for video games, a
chess machine made of custom chips, a hardware company that bet everything on
scientists, and two GPUs in a Toronto bedroom.*

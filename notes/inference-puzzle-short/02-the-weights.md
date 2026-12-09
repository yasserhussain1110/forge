# Piece 2 — The Weights

> *When an engine loads a model, it loads a few billion numbers and nothing else.
> For most of AI's history, the field bet that intelligence couldn't live that way.*

## The piece

A model's folder holds a config, a tokenizer, and huge `.safetensors` files of **weights**:
matrices with names like `layers.17.mlp.down_proj.weight`. There's no database of facts and no
rules. Everything the model knows is smeared across those numbers. The engine's first job is to
load them onto a GPU and multiply vectors by them, over and over.

## A runaway and a neurologist

**Walter Pitts** grew up poor in Detroit. As the story goes, he hid from bullies in a library,
read Russell and Whitehead's *Principia Mathematica*, and at about twelve wrote to Bertrand Russell
pointing out errors. He later ran away to Chicago, never enrolled anywhere, and haunted the
university. **Warren McCulloch**, a bearded, poetry-writing neurophysiologist, took him into his
home. In McCulloch's kitchen they wrote the 1943 paper *"A Logical Calculus of the Ideas Immanent
in Nervous Activity."*

Their idealized neuron summed binary inputs and fired if the sum crossed a threshold. With the right
threshold it acted as AND, OR, or NOT, so networks of them could compute anything. **John von
Neumann** borrowed these neurons to describe the components of the 1945 EDVAC design, the template
for nearly every computer since. The computer and the neural network were born from the same paper.

But the wiring was fixed. Nothing learned.

## Memory lives in the connections

In 1949 the psychologist **Donald Hebb** proposed that when one neuron repeatedly helps fire another,
the connection between them strengthens ("cells that fire together wire together," in Carla Shatz's
later phrase). Knowledge lives in **connection strengths**, the weights. That's the most important
idea in this book: a psychologist thinking about rats in 1949 described the file format you load.

## The machine with motors in its brain

In 1957 **Frank Rosenblatt** at Cornell Aeronautical Lab described the **perceptron**, a neuron whose
weights learned:

```
output = 1 if (w · x + b) > 0 else 0
on a mistake:  w += lr * (target - output) * x
```

He proved it would find a perfect set of weights whenever one existed. His **Mark I Perceptron** had a
20×20 grid of photocells, with weights stored in potentiometers turned by electric motors as it learned.
A 1958 Navy press event led the *New York Times* to report the Navy expected it eventually to walk,
talk, see, and be conscious of its existence.

Others were building learning machines too. **Marvin Minsky** built **SNARC** (1951), forty simulated
neurons from vacuum tubes and bomber autopilot parts. At IBM, **Arthur Samuel**'s checkers program
learned weights for a weighted sum of board features, partly by playing itself, and in 1959 Samuel coined
the phrase **machine learning**.

Every linear layer in a modern model is a grid of Rosenblatt's perceptrons.

## The other bet: write it down

In 1956 **John McCarthy**, Minsky, Shannon, and Nathaniel Rochester held a summer workshop at Dartmouth
and named the field **artificial intelligence**. The star was **Newell** and **Simon**'s **Logic
Theorist**, which proved theorems from *Principia* by **search** and rules of thumb, and even found a more
elegant proof than Russell's. McCarthy invented **LISP**. This was **symbolic AI**: intelligence as
explicit symbols and rules you could read, not weights you couldn't. Minsky became its leading figure; he
and Rosenblatt, who'd both attended the Bronx High School of Science, became rivals.

After Sputnik, ARPA's **J. C. R. Licklider** poured money into MIT, Stanford, and Carnegie. **SHRDLU**
(1970) conversed fluently about a tabletop of blocks, but only because its tiny world was hand-coded.
**DENDRAL** worked out molecular structures using chemists' rules, launching **expert systems**. But
knowledge turned out to be bottomless: the **frame problem**, and **common sense**, millions of mundane
facts nobody had written down. And the easy-for-humans things were hardest for machines (**Moravec's
paradox**).

Here's the punchline of the whole era: language models eventually acquired a great deal of common sense,
and **nobody wrote it down**. It came from reading text and compressing it into weights.

## The book that froze the weights, and two winters

A single perceptron draws one straight line, so it can't learn **XOR** (1 when exactly one input is on).
Stacking layers fixes that, but nobody knew how to train hidden layers. In 1969 Minsky and **Seymour
Papert**'s book ***Perceptrons*** rigorously proved the limits of single layers. Fairly or not, it was
taken as proof that neural networks were a dead end, and funding dried up. Rosenblatt died in a boating
accident in 1971, on his forty-third birthday, at his field's lowest point.

The symbolists didn't win for long. Britain's 1973 **Lighthill Report** and U.S. funding shifts brought
the **first AI winter**. In the 1980s rules briefly made money: DEC's **XCON** configured computer orders
with thousands of if-then rules; **MYCIN** recommended antibiotics; companies sold **expert systems**,
whose rule-chaining core was called an **inference engine** (the name came back forty years later for a
very different kind of engine). Japan's **Fifth Generation** project bet on logic machines. **Doug Lenat**
began **Cyc** (1984) to hand-encode all of common sense; it was still unfinished forty years later.

Expert systems proved brittle, expensive, and unable to learn. By 1987 came the **second AI winter**.

## Why the numbers won

The symbolic bet said knowledge is explicit and written by people. The weight bet said it's implicit and
learned. In 1970 the weights looked dead. They were missing a way to train hidden layers (Piece 3),
hardware a billion times faster (Piece 4), and oceans of data (Piece 9). When those arrived, learned
weights absorbed the symbolists' goals: parsing like SHRDLU, answering like MYCIN, knowing what Cyc tried
to write down. The symbolists were right that *knowledge is power*. They were wrong about where to keep it.

## Where this piece fits

The weights are the puzzle's contents; the other model pieces are the shape they're arranged in. And, as
Piece 11 shows, they're also the bottleneck: generating one token means reading every one of them.

---

## Forge Connection

```python
z = x @ W.T     # thousands of perceptrons, for every token at once
mlp = W_down @ (silu(W_gate @ x) * (W_up @ x))   # stacked perceptrons: XOR is trivial now
```

When loading safetensors, check the **dtype** (BF16 vs FP16), that every expected tensor name is
present (a missing tensor left at zeros produces fluent nonsense), and whether embeddings are **tied**
(Piece 5). The weights are the model's only memory; if identical greedy requests give different outputs,
something else is leaking state, most often a KV cache that wasn't reset.

## Worked Example: a perceptron learns AND, and fails at XOR

Take a perceptron with two inputs, weights w₁ = w₂ = 0, bias b = 0, and learning rate 1. It outputs 1 if
w₁x₁ + w₂x₂ + b > 0, else 0. We want it to learn **AND**: output 1 only for input (1, 1).

**Round 1.**
- (0,0) → sum 0 → output 0. Target 0. Correct; no change.
- (0,1) → 0 → output 0. Target 0. Correct.
- (1,0) → 0 → output 0. Target 0. Correct.
- (1,1) → 0 → output 0. Target **1**. Wrong by +1: add the input to the weights and 1 to the bias.
  Now w₁ = 1, w₂ = 1, b = 1.

**Round 2.**
- (0,0) → 0 + 0 + 1 = 1 → output 1. Target 0. Wrong by −1: subtract the input (zeros) and 1 from the bias.
  Now b = 0.
- (0,1) → 1 → output 1. Target 0. Wrong: w₂ = 0, b = −1.
- (1,0) → 1 + 0 − 1 = 0 → output 0. Correct.
- (1,1) → 1 + 0 − 1 = 0 → output 0. Target 1. Wrong: w₁ = 2, w₂ = 1, b = 0.

Keep going and within a few more rounds it settles on weights like w₁ = 2, w₂ = 1, b = −2: the sum exceeds 0 only when both
inputs are on. The motors would have stopped whirring. That's Rosenblatt's convergence theorem in action: a separating line
existed, so the rule found one.

**Now try XOR** (1 for (0,1) and (1,0), 0 for (0,0) and (1,1)). Run the same rule and the weights cycle forever. Every fix
for one example breaks another, because no single line puts (0,1) and (1,0) on one side and (0,0) and (1,1) on the other.
This is exactly what *Perceptrons* proved.

**The fix is one hidden layer.** Use two hidden units: h₁ = OR(x₁, x₂) and h₂ = AND(x₁, x₂), each a perceptron like the one
above. Then output = h₁ AND NOT h₂, which is 1 when at least one input is on but not both. Three perceptrons, two layers,
XOR solved.

The catch in 1969 was that we chose h₁ and h₂ by hand. Nobody knew how to make a network **discover** useful hidden units on
its own. That's the problem Piece 3 solves, and it's why a modern MLP with 14,336 hidden units can learn features nobody
designed.

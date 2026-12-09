# Chapter 1 — The Thinking Machine Dream (1943–1959)

> *Every matrix multiply in your inference engine is a descendant of an idea
> scribbled down in Chicago during the Second World War.*

---

## 1. A runaway and a neurologist

The story of artificial intelligence begins, as many good stories do, with a
teenager who did not belong anywhere.

Walter Pitts grew up in a rough part of Detroit in the 1920s and 30s. His family
had little patience for books, and the neighborhood had less. According to the
story that has followed him ever since, he once hid from bullies in a public
library and stayed there for days, working through Whitehead and Russell's
*Principia Mathematica*, the giant three-volume attempt to build all of
mathematics from pure logic. He found what he believed were errors and wrote to
Bertrand Russell about them. Russell, the story goes, wrote back kindly and
invited him to study in England. Pitts was about twelve.

He didn't go to England. A few years later he ran away from home to Chicago,
where Russell was lecturing, and began haunting the University of Chicago. He
never enrolled as a regular student and never earned a degree. He did odd jobs,
slept wherever he could, and talked logic with anyone who would listen. The
people who listened were impressed. Rudolf Carnap, one of the most important
philosophers of logic alive, reportedly found the anonymous young man who had
marched into his office to discuss his book, and helped him get a menial job at
the university so he would not starve.

Warren McCulloch was everything Pitts was not. He was older, established, and
trained as a physician, a neurophysiologist with a big beard and a bigger
personality who wrote poetry and drank whiskey and argued philosophy late into
the night. For years he had been chasing a question that sounded almost
mystical: *how does the meat of the brain produce the logic of the mind?* He
knew a lot about neurons. He did not have the mathematics to say what they
*computed*.

When the two met in Chicago around 1941, McCulloch did something remarkable: he
took Pitts (and, by most accounts, Pitts's friend Jerome Lettvin) into his own
home. In McCulloch's kitchen, after the family had gone to bed, the
neurophysiologist and the runaway logician worked out the paper that would
start everything.

## 2. The neuron as a logic gate

The paper appeared in 1943 under the forbidding title *"A Logical Calculus of
the Ideas Immanent in Nervous Activity."* Strip away the notation and its idea
is simple enough to fit on a napkin.

A real neuron receives signals from other neurons through connections called
synapses. Some inputs excite it and others inhibit it. If the total excitation
crosses a threshold, the neuron *fires*, sending its own pulse onward. If not,
it stays quiet.

McCulloch and Pitts idealized this:

- Each input is either 0 (silent) or 1 (firing).
- The neuron adds up its excitatory inputs.
- If any inhibitory input fires, the neuron is blocked.
- If the sum reaches a threshold, the output is 1. Otherwise, 0.

That's all. In modern notation:

```
output = 1  if  Σ inputs ≥ threshold
         0  otherwise
```

The magic was in what followed. With the right threshold, one of these
artificial neurons behaves exactly like a logic gate:

| Gate | Inputs | Threshold |
|------|--------|-----------|
| AND  | 2      | 2 (both must fire) |
| OR   | 2      | 1 (either is enough) |
| NOT  | 1 inhibitory | fires unless inhibited |

And from AND, OR, and NOT you can build *any* logical function at all.
McCulloch and Pitts argued that a network of such neurons, given loops and some
memory, could compute anything a Turing machine could compute. The brain, in
principle, was a computer. And a computer, in principle, could be built out of
neurons.

The paper was not good biology. Real neurons are messier, more analog, more
chemical, and stranger than binary threshold switches. But it was brilliant
*abstraction*. For the first time, someone had written down a bridge between
biology and computation, and engineers could walk across it.

One young mathematician who read it closely was John von Neumann. When he wrote
his famous 1945 report describing the architecture of the EDVAC (the design
that every computer since, including the one you're reading this on, broadly
follows), he described its components using McCulloch–Pitts neurons as the
building blocks. The modern computer and the artificial neural network were
born from the same paper. They would spend the next seventy years drifting
apart and then, inside a GPU, come back together.

### What was missing

There was one glaring hole in the McCulloch–Pitts neuron. Its thresholds and
connections were fixed, chosen by a human designer, like wiring a circuit by
hand. Nothing in the model *learned*. A brain that could only do what it was
wired to do at birth would not be much of a brain.

Someone had to explain learning.

## 3. Hebb: learning lives in the wiring

In 1949 a Canadian psychologist named Donald Hebb published *The Organization of
Behavior*. Hebb wasn't a mathematician. He was trying to explain how memories
and habits could form in real brains. His central proposal, slightly
paraphrased, was this:

> When one neuron repeatedly helps to make another neuron fire, the connection
> between them gets stronger.

Decades later the neuroscientist Carla Shatz compressed this into the slogan
everyone remembers: **"cells that fire together, wire together."**

Hebb's idea moved the seat of learning. Knowledge wasn't stored *in* the
neurons. It was stored in the *strengths of the connections between them*. In
modern language, knowledge lives in the **weights**.

Pause on that, because it is the single most important idea in this entire
book. When you load a model into forge, you are loading billions of numbers.
Those numbers are connection strengths. Everything the model "knows" (that
Paris is the capital of France, how to write a for-loop, how to be polite) is
smeared across those weights in a form no human can read directly. Hebb, a
psychologist thinking about rats and memory in 1949, had described the file
format.

Hebb's rule had a problem too: it only ever strengthened connections. Left to
itself, a Hebbian network would grow its weights forever. But the basic shape
(learning = adjusting weights based on activity) would survive every revolution
to come.

## 4. Shannon plays a guessing game

While neuroscientists and psychologists were thinking about brains, an engineer
at Bell Labs was thinking about telephone lines.

Claude Shannon was quiet, playful, and frighteningly smart. He rode a unicycle
through the halls of Bell Labs while juggling. He built a mechanical mouse that
could learn its way through a maze. His 1937 master's thesis had already
changed the world by showing that Boolean logic could be implemented with
electrical relays, which is essentially the founding document of digital
circuit design. In 1948 he published something even bigger: *"A Mathematical
Theory of Communication."*

That paper invented information theory. It defined the **bit** as a unit of
information and showed how to measure the information content of any message.
It told engineers exactly how much data a noisy channel could carry. Every
compression algorithm, every modem, every Wi-Fi chip owes it something.

But tucked inside the paper was a small experiment that, looking back, is one
of the most prophetic things ever written about language.

### Approximations to English

Shannon wanted to measure how *predictable* English is. If text were completely
random, every letter would carry maximum information. But English isn't
random: after "Q" you almost always get "U", and after "THE" you rarely get
"XQZ". The more predictable language is, the less information each new symbol
carries, and the more it can be compressed.

So Shannon built a series of fake English texts, each generated by a better
statistical model:

- **Zero-order:** letters chosen uniformly at random. Pure gibberish.
- **First-order:** letters chosen with their real English frequencies (lots of
  E's and T's, few Z's). Still gibberish, but gibberish with the right "texture."
- **Second-order:** each letter chosen based on the *previous* letter. Now
  pronounceable fragments appear.
- **Third-order:** each letter based on the previous *two*. Word-like chunks
  emerge.

Then he did the same with whole *words*. A first-order word model picked words
by frequency. A second-order model picked each word based on the one before it.
The second-order word text he produced reads like a fever dream of a business
memo, made of real English phrases chained together, locally sensible and
globally meaningless.

Here's what Shannon had actually done. He had built **n-gram language models**,
and he had used them to **generate text by repeatedly predicting the next
token** from the ones before it and appending it.

That is exactly the loop at the heart of forge:

```
tokens = prompt
while not done:
    next = sample(P(next | previous tokens))
    tokens.append(next)
```

Shannon's "model" was a table of counts. Yours is a transformer with billions
of parameters. Shannon looked back one or two words. Your model looks back
thousands of tokens through its KV cache. But the loop is the same loop, and it
was first run by hand in 1948.

### The guessing game

A few years later, in a 1951 paper called *"Prediction and Entropy of Printed
English,"* Shannon went further. He wanted to know how predictable English is
*to a human who actually understands it*. So he ran an experiment: show a
person some text one letter at a time, and ask them to guess the next letter.
Count how many guesses it takes.

People turned out to be very good at this. Native speakers often guessed right
on the first try, especially in the middle of words. From the guessing data,
Shannon estimated that English carries only around one bit of information per
letter, far less than the roughly 4.7 bits you'd need if all 26 letters were
equally likely. Most of what we write is, in an information-theoretic sense,
redundant. It can be predicted from context.

And here's the deep point, the one that took the world seventy years to
cash in: **the humans were good at the guessing game because they understood
what they were reading.** To guess the next letter of a sentence about
chemistry, it helps to know chemistry. To guess the next word of a joke, it
helps to get the joke. Prediction and understanding are entangled.

Shannon didn't claim that a good enough predictor would *be* intelligent. But
he had set up the game that large language models would eventually win. The
"loss" that GPT-style models minimize during training, cross-entropy, is a
direct descendant of Shannon's entropy. When a researcher today says a model
reached "1.8 bits per byte," they are speaking Shannon's language.

## 5. Turing's question

Across the Atlantic, Alan Turing had already done enough for one lifetime.
His 1936 paper on computable numbers had defined the theoretical computer
(the Turing machine) and proved that some problems can never be solved by any
algorithm. During the war, at Bletchley Park, he had been central to breaking
the German Enigma cipher. After the war he designed one of the first
stored-program computers in Britain and then moved to Manchester, where one of
the earliest working computers was running.

In 1950 he published a paper in the philosophy journal *Mind* titled
*"Computing Machinery and Intelligence."* It opens with the question, "Can
machines think?" Then it immediately throws that question away as too vague to
answer.

In its place Turing proposed a game. He called it the **imitation game**; we
call it the **Turing test**. A human judge chats by text with two hidden
partners, one human and one machine. If the judge can't reliably tell which is
which, Turing argued, we have no better grounds for denying the machine
intelligence than we have for granting it to other people.

The test has been argued about ever since, and it's a flawed measure in many
ways. But the paper is worth reading today for three other reasons.

**First, Turing made a prediction.** He guessed that by around the year 2000,
computers with about 10⁹ bits of storage (roughly 125 megabytes) would be able
to play the imitation game well enough that an average interrogator would have
no more than a 70% chance of making the right identification after five
minutes of questioning. He was early, and he badly underestimated how much
storage it would take. A modern LLM's weights are hundreds of times larger
than his estimate, even in compressed form. But his instinct that machines
would one day hold convincing conversations, and that this would happen in
roughly a human lifetime, was not crazy.

**Second, he went through the objections.** Theological objections,
mathematical objections from Gödel's theorem, "machines can only do what they're
told," "machines can't be creative," "consciousness can't be faked." Most of
the arguments people make about AI today appear in that paper in some form, with
Turing's replies.

**Third, and most importantly, he proposed learning.** Near the end of the
paper Turing suggested that instead of trying to program an adult mind
directly, we should build something like a *child's* mind and then *educate*
it. A machine that learns from experience, guided by reward and punishment,
might reach intelligence more easily than one whose every rule was written by
hand.

This was the road not taken, at least not for a long time. For the next few
decades, most AI researchers would try to write the adult mind directly, as
rules and logic. Turing's "child machine" idea would have to wait for data,
compute, and the right learning algorithms. When it finally arrived, it looked
a lot like a giant network trained to predict text, with reinforcement learning
from human feedback bolted on at the end as the "education."

Turing didn't live to see any of it. In 1952 he was prosecuted for
homosexuality, then a crime in Britain, and subjected to chemical castration as
an alternative to prison. He died in 1954, at forty-one, from cyanide
poisoning. The inquest ruled it suicide. The British government formally
apologized in 2009, and he received a posthumous royal pardon in 2013.

## 6. The SNARC and the checkers player

The early 1950s were full of people building strange machines to see what
"thinking" might look like in hardware.

In 1951 a young Harvard graduate student named **Marvin Minsky**, with fellow
student Dean Edmonds, built a machine called **SNARC**, the Stochastic Neural
Analog Reinforcement Calculator. It was a tangle of about three thousand vacuum
tubes, motors, and clutches implementing roughly forty artificial neurons. Its
job was to simulate a rat learning a maze. When the simulated rat reached the
goal, the machine reinforced the connections that had just been used, a crude
form of Hebbian learning powered by surplus parts from a B-24 bomber's
autopilot.

SNARC sort of worked. And then Minsky, the man who had built one of the very
first neural network machines, became increasingly convinced that neural
networks were not the way to intelligence. That turn will matter enormously in
Chapter 2.

Meanwhile, at IBM, an engineer named **Arthur Samuel** was teaching a computer
to play checkers. Starting in the early 1950s on IBM's first commercial
machines, Samuel wrote a program that evaluated board positions using a
weighted sum of features (piece advantage, mobility, control of the center,
and so on). Crucially, the program *adjusted those weights* based on its
experience, including by playing against copies of itself.

Samuel's program eventually played better than Samuel did. When it was
demonstrated on television in 1956, IBM's stock reportedly jumped. And in a
1959 paper describing the work, Samuel used a phrase that would outlive almost
everything else from the decade: **machine learning**.

Notice the shape of Samuel's system: a weighted sum of input features, with
weights tuned from data. That's a linear model, the same `w · x` that sits
inside every layer of a transformer. And learning by playing against itself is
the same idea that would give us AlphaGo sixty years later.

## 7. A summer in Hanover

In 1955 a young Dartmouth mathematics professor named **John McCarthy** decided
the field needed a name and a meeting. Together with Minsky, Shannon, and
Nathaniel Rochester of IBM, he wrote a funding proposal to the Rockefeller
Foundation for a "summer research project on artificial intelligence."

This is the first known use of the phrase *artificial intelligence*. McCarthy
later said he chose it partly to avoid the term "cybernetics," which was tied
to Norbert Wiener, and partly to plant a flag. The proposal's core conjecture
was breathtakingly bold: that every aspect of learning and intelligence could,
in principle, be described precisely enough for a machine to simulate it. It
also suggested that a carefully selected group of researchers, working together
for a single summer, could make a significant advance on the problem.

The workshop ran through the summer of 1956 at Dartmouth College in Hanover,
New Hampshire. It wasn't really a conference. People drifted in and out for a
few days or weeks, and there was no single breakthrough. But the people who
came read like a list of founders: McCarthy, Minsky, Shannon, Rochester, Ray
Solomonoff, Oliver Selfridge, Trenchard More, Arthur Samuel, and two
researchers from the RAND Corporation and Carnegie Tech who arrived with
something no one else had: a working program.

## 8. The Logic Theorist and the symbolic road

**Allen Newell** and **Herbert Simon**, working with the programmer **Cliff
Shaw**, had built a program called the **Logic Theorist**. It proved theorems
in symbolic logic, specifically theorems from chapter two of the very same
*Principia Mathematica* that young Walter Pitts had read in the library.

The Logic Theorist didn't learn. It *searched*. It started from axioms and
applied rules of inference, exploring a tree of possible derivations and using
rules of thumb (*heuristics*) to decide which branches looked promising. It
eventually proved 38 of the first 52 theorems in that chapter, and for one of
them it found a proof shorter and more elegant than the one Russell and
Whitehead had published. (Simon reportedly wrote to Russell about it. Russell
was delighted. The *Journal of Symbolic Logic* declined a paper listing the
program as a co-author.)

Simon was not modest about what they'd done. He later recalled telling his
students that he and Newell had, over the Christmas break, invented a thinking
machine. In 1957 he predicted that within ten years a computer would be the
world chess champion and would discover and prove an important new
mathematical theorem. (A computer did beat the world chess champion, but in
1997, not 1967. Computers have been involved in important proofs, but the
prediction was wildly early.)

Newell and Simon followed up with the **General Problem Solver** (1957–59),
which tried to capture a universal method for solving problems: compare where
you are with where you want to be, find an operator that reduces the
difference, apply it, and repeat. Meanwhile, in 1958, McCarthy invented
**LISP**, a programming language built around manipulating symbols and lists,
which would be the language of AI research for the next thirty years.

These systems defined what's now called **symbolic AI**, or sometimes "Good
Old-Fashioned AI" (GOFAI). Its creed:

- Intelligence is the manipulation of symbols according to rules.
- Knowledge should be written down explicitly as facts and rules.
- Reasoning is search through a space of possibilities, guided by heuristics.

It was a reasonable bet. Computers *are* symbol manipulators. Logic *is*
precise. And the early results were dazzling. Programs that proved theorems and
solved puzzles looked like they were doing the hardest parts of intelligence.
Surely the "easy" parts, like seeing, hearing, and understanding a sentence,
would follow.

They did not. It turned out that the things humans find hard (formal logic,
chess) were relatively easy for machines, and the things humans find effortless
(recognizing a face, understanding "the trophy didn't fit in the suitcase
because it was too big") were monstrously hard. This observation would later be
called **Moravec's paradox**, and it would haunt symbolic AI for decades.

## 9. Rosenblatt's machine

While the symbolic school was building theorem provers, a psychologist at the
Cornell Aeronautical Laboratory in Buffalo, New York, was building something
very different.

**Frank Rosenblatt** was charismatic, wide-ranging (he also did astronomy and
studied the transfer of learned behavior between rats), and utterly convinced
that the way to intelligence was to imitate the brain. In 1957 he described the
**perceptron**: a McCulloch–Pitts-style neuron with one crucial upgrade. Its
weights could *learn*.

### How a perceptron works

A perceptron takes a list of inputs `x₁, x₂, …, xₙ`. Each input has a weight
`wᵢ`. It computes the weighted sum, adds a bias, and fires if the result is
positive:

```
z      = w₁x₁ + w₂x₂ + … + wₙxₙ + b      # a dot product: w · x + b
output = 1 if z > 0 else 0
```

Unlike McCulloch and Pitts's neurons, the weights here are real numbers, not
fixed wiring, and they're adjusted by a learning rule:

```
for each training example (x, target):
    prediction = 1 if (w · x + b) > 0 else 0
    error      = target - prediction        # -1, 0, or +1
    w = w + learning_rate * error * x
    b = b + learning_rate * error
```

If the perceptron is right, nothing changes. If it says 0 when it should say 1,
the weights are nudged *toward* the input, making it more likely to fire next
time. If it says 1 when it should say 0, they're nudged *away*. Repeat over
many examples.

Rosenblatt proved something remarkable about this rule, the **perceptron
convergence theorem**: if there exists *any* set of weights that classifies
the training data perfectly, this simple procedure is guaranteed to find one in
a finite number of steps. You don't have to know the answer. You just have to
show the machine examples and correct its mistakes.

### The Mark I

Rosenblatt first simulated the perceptron on an IBM 704 in 1958. Then he built
it in hardware. The **Mark I Perceptron** had a 20×20 grid of photocells (a
400-pixel "retina") wired to a layer of association units and then to output
units. The weights were physical potentiometers, adjusted during learning by
electric motors. You could watch the machine learn: show it a card, it guesses,
it's wrong, and the little motors whir as the weights turn.

It could learn to distinguish simple shapes and letters. In 1958 that was a
sensation.

### The hype

In July 1958 the U.S. Navy, which funded the work, held a press event. The
reporting that followed is one of the founding documents of AI hype. The *New
York Times* ran a story saying the Navy expected the perceptron to eventually
be able to walk, talk, see, write, reproduce itself, and be conscious of its
existence. Other outlets went further.

Rosenblatt himself was more careful in his technical writing than the press
was, but he was also a believer, and he did not always hold back in public.
His 1962 book *Principles of Neurodynamics* laid out a sweeping vision of
brain-like machines.

The hype would come back to bite him. But notice what he got right. A machine
made of simple units, each computing a weighted sum, with weights learned from
examples by correcting errors: that is, at its core, what a modern neural
network is. Your transformer's linear layers are huge grids of perceptrons
without the step function. Your MLP block is two or three of those layers with
a smooth nonlinearity in between. Rosenblatt's error-correction rule is a
special case of the gradient descent that trained every weight you load.

### The limits hiding in plain sight

There was a catch, and some people saw it early. A single perceptron draws a
single straight line (or, in higher dimensions, a flat plane) through its input
space. Everything on one side gets a 1, everything on the other gets a 0. That
means it can only learn problems that are **linearly separable**.

Consider XOR: output 1 if exactly one input is on.

| x₁ | x₂ | XOR |
|----|----|-----|
| 0  | 0  | 0   |
| 0  | 1  | 1   |
| 1  | 0  | 1   |
| 1  | 1  | 0   |

Plot the four points on a square. The 1s are at opposite corners and so are the
0s. No single straight line can separate them. A single perceptron *cannot
learn XOR*, no matter how long you train it.

The fix is obvious in hindsight: stack perceptrons in layers. A hidden layer can
carve the space into regions that the next layer combines. Rosenblatt knew
multi-layer networks would be more powerful, and he experimented with them.
But nobody yet knew how to *train* the hidden layers. The perceptron rule needs
to know each unit's correct output, and for a hidden unit, nobody tells you
what that is. This is called the **credit assignment problem**: when the
network gets an answer wrong, which of the hidden units deserves the blame?

The answer, backpropagation, was decades away from being widely known. Until
it arrived, neural networks were stuck at one layer of learning. In the next
chapter, a book would use exactly this limitation to nearly kill the field.

## 10. Two roads diverge

By the end of the 1950s, AI had split into two camps, and the split would
define the next half-century.

**The symbolic camp** (McCarthy, Newell, Simon, and increasingly Minsky)
believed intelligence was logic and search. Build the right rules and
representations, and intelligence follows. Their programs did impressive things
right away, they had the prestige of mathematics behind them, and they would
soon have most of the funding.

**The connectionist camp** (Rosenblatt, and later a scattered group of
psychologists, physicists, and engineers) believed intelligence would emerge
from large networks of simple units that learn from data. Their machines were
crude and their theory was incomplete, and they couldn't yet train anything
deeper than a single layer.

There's a nice coincidence here. Minsky and Rosenblatt, the leading figures of
the two camps, had both attended the Bronx High School of Science in New York.
Their rivalry was intellectual, personal, and occasionally public. They debated
at conferences. Minsky thought Rosenblatt's claims were reckless. Rosenblatt
thought Minsky was dismissing an approach before it had a chance.

If you had to bet in 1959, you would have bet on the symbolists. They had the
results, the logic, and the institutions. And for a long time you would have
looked right.

But look at the list of ingredients the connectionists were betting on:

1. Simple units computing weighted sums (McCulloch–Pitts, 1943)
2. Knowledge stored in connection weights (Hebb, 1949)
3. Weights learned from examples by correcting errors (Rosenblatt, 1957)
4. Language treated as a next-symbol prediction problem (Shannon, 1948–51)
5. A machine that learns like a child, not one programmed like an adult (Turing, 1950)

Every single one of those is in a modern LLM. What was missing was multi-layer
training, enormous amounts of data, and something like a billion times more
compute. Collecting them would take sixty years.

## 11. What the 1950s got right and wrong

**Right:**

- The neuron-as-computation abstraction. It's crude biology and it's the
  foundation of everything.
- Knowledge lives in weights.
- Learning means adjusting weights to reduce error.
- Language can be modeled by predicting what comes next.
- Machines should learn rather than be fully programmed.

**Wrong:**

- **The timelines.** "A summer." "Ten years." Nearly every prediction was off by
  decades.
- **What's hard.** Logic and chess turned out to be easier than seeing and
  talking.
- **The resources.** Nobody imagined that intelligence might need trillions of
  words of training data and computers a billion times faster than an IBM 704.
- **The hype.** The perceptron press coverage set up expectations that no 1950s
  technology could meet. When those expectations collapsed, they took funding
  and reputations down with them.

That collapse is where the next chapter begins.

---

## Forge Connection

Everything in this chapter is still running inside your engine.

**The dot product is the perceptron.** Every row of every weight matrix in a
linear layer is one perceptron's weights. When forge computes `x @ W` for a
hidden size of 4096 and an output of 4096, it's evaluating 4096 perceptrons on
the same input at once:

```python
# Rosenblatt, 1958: one neuron
z = sum(w_i * x_i for w_i, x_i in zip(w, x)) + b

# Forge, today: thousands of neurons at once
z = x @ W.T + b          # [seq, d_in] @ [d_in, d_out] -> [seq, d_out]
```

**The step function became smooth.** Rosenblatt's neuron jumps from 0 to 1.
Modern networks use smooth activations so that gradients can flow during
training. A Llama-style MLP block, for example, looks like this:

```python
mlp_out = W_down @ (silu(W_gate @ x) * (W_up @ x))
```

That's three layers of perceptrons with a smooth nonlinearity (SiLU) in the
middle. Stacking layers is exactly what Rosenblatt couldn't train, and it's why
your model can represent far more than XOR.

**The weights are Hebb's memory.** When forge loads a checkpoint, the safetensors
files hold billions of connection strengths. The model has no other memory of
its training. Every fact it "knows" is in those numbers.

**The generation loop is Shannon's.** Shannon generated text by sampling the
next word from statistics of the previous ones. Forge does the same thing:
sample from `P(next token | previous tokens)`, append, and repeat. The KV cache
exists because Shannon's model looked back two words and yours looks back
thousands. Storing the past so you don't recompute it is the price of a long
memory.

**The training loss is Shannon's entropy.** The model you load was trained by
minimizing cross-entropy, which measures in bits how surprised the model is by
each real next token. Lower surprise means better prediction. Shannon's human
guessing game is the benchmark the model was trained to win.

---

*Next: Chapter 2 — Winter Is Coming (1960–1980). ELIZA fools people with a
handful of rules, symbolic AI enjoys a golden age, and a slim book by Minsky
and Papert nearly erases neural networks from the map.*

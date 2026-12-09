# Piece 2 — The Weights

> *When an engine loads a model, it loads a few billion numbers and nothing
> else. This chapter is about the eighty-year argument over whether intelligence
> could live in numbers like that, or had to be written down as rules.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [ ] 3 Learning   [ ] 4 Engine Room
 [ ] 5 Words      [ ] 6 Memory    [ ] 7 Attention  [ ] 8 Position
 [ ] 9 Scale      [ ] 10 Manners  [ ] 11 The Wall  [ ] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

Open the folder of any downloadable language model and you'll find a few
configuration files, a tokenizer, and some very large files with names like
`model-00001-of-00004.safetensors`. Those large files are the **weights**:
billions of floating-point numbers organized into matrices with names like
`layers.17.mlp.down_proj.weight`.

That's it. There's no database of facts. No list of grammar rules. No code that
says "Paris is the capital of France." Everything the model knows, every fact,
skill, and habit, is smeared across those numbers in a form no human can read
directly.

An inference engine's first job is to load those numbers onto a GPU and multiply
vectors by them, over and over. The loop from Piece 1 asks "what comes next?";
the weights are where the answer comes from.

It wasn't obvious that knowledge *could* live this way. For most of AI's history,
the dominant view was that it couldn't, that intelligence had to be written down
explicitly, as symbols and rules. This piece is the story of both bets, and of
why the numbers won.

## A runaway and a neurologist

The story of the weights begins, as many good stories do, with a teenager who
didn't belong anywhere.

**Walter Pitts** grew up in a rough part of Detroit in the 1920s and 30s. His
family had little patience for books, and the neighborhood had less. According to
the story that has followed him ever since, he once hid from bullies in a public
library and stayed there for days, working through Whitehead and Russell's
*Principia Mathematica*, the giant three-volume attempt to build all of
mathematics from pure logic. He found what he believed were errors and wrote to
Bertrand Russell about them. Russell, the story goes, wrote back kindly and
invited him to study in England. Pitts was about twelve.

He didn't go to England. A few years later he ran away from home to Chicago,
where Russell was lecturing, and began haunting the University of Chicago. He
never enrolled as a regular student and never earned a degree. He did odd jobs,
slept wherever he could, and talked logic with anyone who'd listen. The people who
listened were impressed. **Rudolf Carnap**, one of the most important
philosophers of logic alive, reportedly found the anonymous young man who'd
marched into his office to discuss his book, and helped him get a menial job at
the university so he wouldn't starve.

**Warren McCulloch** was everything Pitts was not. He was older, established,
and trained as a physician, a neurophysiologist with a big beard and a bigger
personality who wrote poetry and drank whiskey and argued philosophy late into
the night. For years he'd been chasing a question that sounded almost mystical:
*how does the meat of the brain produce the logic of the mind?* He knew a lot
about neurons. He didn't have the mathematics to say what they *computed*.

When the two met in Chicago around 1941, McCulloch did something remarkable: he
took Pitts (and, by most accounts, Pitts's friend **Jerome Lettvin**) into his own
home. In McCulloch's kitchen, after the family had gone to bed, the
neurophysiologist and the runaway logician worked out the paper that would start
everything.

## The neuron as a logic gate

The paper appeared in 1943 under the forbidding title *"A Logical Calculus of
the Ideas Immanent in Nervous Activity."* Strip away the notation and its idea is
simple enough to fit on a napkin.

A real neuron receives signals from other neurons through connections called
synapses. Some inputs excite it and others inhibit it. If the total excitation
crosses a threshold, the neuron **fires**, sending its own pulse onward. If not,
it stays quiet.

McCulloch and Pitts idealized this:

- Each input is either 0 (silent) or 1 (firing).
- The neuron adds up its excitatory inputs.
- If any inhibitory input fires, the neuron is blocked.
- If the sum reaches a threshold, the output is 1. Otherwise, 0.

```
output = 1  if  Σ inputs ≥ threshold
         0  otherwise
```

The magic was in what followed. With the right threshold, one of these artificial
neurons behaves exactly like a logic gate:

| Gate | Inputs | Threshold |
|------|--------|-----------|
| AND  | 2      | 2 (both must fire) |
| OR   | 2      | 1 (either is enough) |
| NOT  | 1 inhibitory | fires unless inhibited |

From AND, OR, and NOT you can build **any** logical function. McCulloch and Pitts
argued that a network of such neurons, given loops and some memory, could compute
anything a Turing machine could compute. The brain, in principle, was a computer.
And a computer, in principle, could be built out of neurons.

It wasn't good biology. Real neurons are messier, more analog, more chemical, and
stranger than binary threshold switches. But it was brilliant **abstraction**: the
first written bridge between biology and computation.

One young mathematician who read it closely was **John von Neumann**. When he wrote
his famous 1945 report describing the architecture of the EDVAC (the design that
nearly every computer since broadly follows), he described its components using
McCulloch–Pitts neurons as the building blocks. The modern computer and the
artificial neural network were born from the same paper. They'd spend the next
seventy years drifting apart and then, inside a GPU, come back together.

There was one glaring hole. The McCulloch–Pitts neuron's thresholds and
connections were **fixed**, chosen by a designer, like wiring a circuit by hand.
Nothing learned. Someone had to explain where the wiring came from.

## Memory lives in the connections

In 1949 a Canadian psychologist named **Donald Hebb** published *The Organization
of Behavior*. Hebb wasn't a mathematician. He was trying to explain how memories
and habits could form in real brains. His central proposal, slightly
paraphrased:

> When one neuron repeatedly helps to make another neuron fire, the connection
> between them gets stronger.

Decades later the neuroscientist **Carla Shatz** compressed it into the slogan
everyone remembers: **"cells that fire together, wire together."**

Hebb's idea moved the seat of knowledge. It wasn't stored *in* the neurons. It
was stored in the **strengths of the connections between them**. In modern
language: in the **weights**.

Pause on that, because it is the single most important idea in this book. When an
inference engine loads a checkpoint, the safetensors files hold billions of
connection strengths. The model has no other memory of its training. A
psychologist thinking about rats and memory in 1949 had described the file format.

Hebb's rule had a problem: it only ever strengthened connections. Left to itself,
a Hebbian network would grow its weights forever. But its basic shape (learning
means adjusting weights based on activity) would survive every revolution to
come. The precise rule for *how* to adjust them is Piece 3.

## The machine with motors in its brain

The first person to build a machine whose weights actually learned was a
psychologist at the Cornell Aeronautical Laboratory in Buffalo, New York.

**Frank Rosenblatt** was charismatic and wide-ranging (he also did astronomy and
studied the transfer of learned behavior between rats), and utterly convinced that
the way to intelligence was to imitate the brain. In 1957 he described the
**perceptron**: a McCulloch–Pitts-style neuron whose weights were real numbers,
adjusted by experience.

```
z      = w₁x₁ + w₂x₂ + … + wₙxₙ + b      # a dot product: w · x + b
output = 1 if z > 0 else 0
```

and a learning rule:

```
for each training example (x, target):
    prediction = 1 if (w · x + b) > 0 else 0
    error      = target - prediction        # -1, 0, or +1
    w = w + learning_rate * error * x
    b = b + learning_rate * error
```

If the perceptron is right, nothing changes. If it says 0 when it should say 1,
the weights are nudged *toward* the input. If it says 1 when it should say 0,
they're nudged *away*. Repeat over many examples.

Rosenblatt proved the **perceptron convergence theorem**: if any set of weights
exists that classifies the training data perfectly, this simple procedure is
guaranteed to find one in a finite number of steps. You don't have to know the
answer. You only have to show the machine examples and correct its mistakes.

He first simulated it on an IBM 704 in 1958. Then he built it in hardware. The
**Mark I Perceptron** had a 20×20 grid of photocells (a 400-pixel "retina") wired
to a layer of association units and then to output units. The weights were
physical **potentiometers**, turned by electric motors during learning. You could
watch it learn: show it a card, it guesses, it's wrong, and the little motors whir
as the weights turn. It learned to distinguish simple shapes and letters.

In July 1958 the U.S. Navy, which funded the work, held a press event. The
reporting that followed is one of the founding documents of AI hype. The *New York
Times* reported that the Navy expected the perceptron eventually to walk, talk,
see, write, reproduce itself, and be conscious of its existence.

Here's what Rosenblatt got right: a machine made of simple units, each computing
a weighted sum, with weights learned from examples by correcting errors, is, at
its core, what a neural network is. Every linear layer in a modern model is a
giant grid of perceptrons without the step function. When an engine computes
`x @ W` for a 4096-wide input and 4096-wide output, it's evaluating 4,096
perceptrons on the same input at once.

### The machines of the early fifties

Rosenblatt wasn't alone. In 1951 a young Harvard graduate student named **Marvin
Minsky**, with fellow student **Dean Edmonds**, built **SNARC**, the Stochastic
Neural Analog Reinforcement Calculator: a tangle of about three thousand vacuum
tubes, motors, and clutches implementing roughly forty artificial neurons,
partly built from surplus parts of a B-24 bomber's autopilot. Its job was to
simulate a rat learning a maze, reinforcing whichever connections had just been
used when the "rat" reached the goal.

At IBM, an engineer named **Arthur Samuel** was teaching a computer to play
checkers. His program evaluated board positions with a **weighted sum** of
features (piece advantage, mobility, center control), and it **adjusted those
weights** from experience, including by playing against copies of itself. It
eventually played better than Samuel did. When it was shown on television in
1956, IBM's stock reportedly jumped. In a 1959 paper describing the work, Samuel
used a phrase that would outlive almost everything else from the decade: **machine
learning**.

Look at Samuel's design: features, weights, a weighted sum, weights tuned from
data, self-play. It's a linear model and a training loop, and its self-play idea
returns sixty years later in AlphaGo (Piece 10).

## The other bet: write it down

While the weight-learners built their machines, a different group was building a
different idea of intelligence, and it was winning.

In 1955 a young Dartmouth mathematics professor named **John McCarthy** decided
the field needed a name and a meeting. Together with Minsky, Shannon, and
**Nathaniel Rochester** of IBM, he wrote a funding proposal to the Rockefeller
Foundation for a "summer research project on **artificial intelligence**." It's
the first known use of the phrase. The proposal's core conjecture was
breathtaking: that every aspect of learning and intelligence could, in principle,
be described precisely enough for a machine to simulate it. It also suggested that
a carefully selected group, working together for one summer, could make a
significant advance.

The workshop ran through the summer of 1956 at Dartmouth College. People drifted
in and out, and there was no single breakthrough. But the attendees read like a
list of founders: McCarthy, Minsky, Shannon, Rochester, **Ray Solomonoff**,
**Oliver Selfridge**, **Trenchard More**, Arthur Samuel, and two researchers from
RAND and Carnegie Tech who arrived with something nobody else had: a working
program.

**Allen Newell** and **Herbert Simon**, with programmer **Cliff Shaw**, had built
the **Logic Theorist**. It proved theorems from chapter two of the very same
*Principia Mathematica* young Walter Pitts had read in the library. It didn't
learn. It **searched**, applying rules of inference and using rules of thumb
(**heuristics**) to decide which branches looked promising. It proved 38 of the
first 52 theorems in that chapter, and for one of them found a proof more elegant
than Russell and Whitehead's. (Simon reportedly wrote to Russell about it; Russell
was delighted. The *Journal of Symbolic Logic* declined a paper listing the
program as a co-author.)

Simon wasn't modest. He later recalled telling his students that he and Newell
had, over Christmas break, invented a thinking machine. In 1957 he predicted that
within ten years a computer would be world chess champion and would discover and
prove an important new mathematical theorem. Newell and Simon followed up with the
**General Problem Solver** (1957–59), which tried to capture a universal method for
solving problems. In 1958 McCarthy invented **LISP**, a language for manipulating
symbols and lists that would be the language of AI for thirty years.

This was **symbolic AI**, later nicknamed "Good Old-Fashioned AI." Its creed:

- Intelligence is the manipulation of symbols according to rules.
- Knowledge should be written down explicitly as facts and rules.
- Reasoning is search through possibilities, guided by heuristics.

Note the contrast with Hebb. In symbolic AI, knowledge is something you can
**read**: a rule, a fact, a line of LISP. In a neural network, knowledge is
**smeared** across weights, unreadable. The symbolic bet was reasonable.
Computers *are* symbol manipulators, logic *is* precise, and the early results were
dazzling. There's a nice coincidence in the rivalry, too: Minsky, who soon
became the symbolic camp's most prominent figure, and Rosenblatt, the champion of
learned weights, had both attended the Bronx High School of Science in New York.
They debated at conferences. Minsky thought Rosenblatt's claims reckless.
Rosenblatt thought Minsky was dismissing an approach before it had a chance.

If you'd had to bet in 1959, you'd have bet on the symbols.

## The golden age of rules

Then the money arrived. On October 4, 1957, the Soviet Union launched Sputnik. In
response, the U.S. created the **Advanced Research Projects Agency**, ARPA (later
DARPA). In 1962 ARPA hired a psychologist named **J. C. R. Licklider** to run its
Information Processing Techniques Office. Licklider had written a paper called
*"Man-Computer Symbiosis"* imagining computers as partners in thought, and he
funded people rather than projects, handing large, flexible grants to MIT, Carnegie
Tech (soon Carnegie Mellon), Stanford, and a few others. At MIT the money built
the legendary **MIT AI Lab** under Minsky and McCarthy. McCarthy moved to Stanford in
1962 and founded the **Stanford AI Lab (SAIL)**. Newell and Simon built up
Carnegie. For about a decade these labs had years of funding with almost no
questions asked.

They produced programs that looked like the early stages of real intelligence.

Around 1968–70, MIT student **Terry Winograd** built **SHRDLU** (named after the
second column of keys on Linotype machines, "ETAOIN SHRDLU"), which lived in a
simulated **blocks world**: a tabletop of colored blocks, pyramids, a box, and a
robot arm. You could talk to it in plain English:

```
> Pick up a big red block.
OK.
> Find a block which is taller than the one you are holding and put it into the box.
BY "IT", I ASSUME YOU MEAN THE BLOCK WHICH IS TALLER THAN THE ONE I AM HOLDING.
OK.
> What does the box contain?
THE BLUE PYRAMID AND THE BLUE BLOCK.
> Why did you pick up the green pyramid?
TO GET RID OF IT.
> Why did you do that?
TO CLEAN OFF THE RED CUBE.
```

SHRDLU parsed sentences, resolved pronouns, planned actions, remembered what it
had done, and explained its reasons. It seemed only a matter of scaling up, from
blocks to kitchens, from kitchens to the world.

That never happened. SHRDLU worked because its world was tiny and perfectly
defined. Every object, property, and action had been hand-coded. Scaling to the
real world meant hand-coding **everything**. Winograd himself later became one of
the sharpest critics of the symbolic approach to language.

Elsewhere, at Stanford, a team led by **Edward Feigenbaum**, the geneticist
**Joshua Lederberg**, and **Bruce Buchanan** built **DENDRAL** (from 1965), which
worked out the molecular structure of chemicals from mass spectrometry data. It
wasn't general at all. It was packed with the specialized rules expert chemists
used. And it worked, sometimes as well as the experts. Feigenbaum drew the lesson
that would define the next era: *in the knowledge lies the power*. DENDRAL is
usually counted as the first **expert system**.

## Common sense, the bottomless pit

But knowledge raised its own problem. In 1969 McCarthy and **Patrick Hayes**
described the **frame problem**: when a robot acts, how does it know what
*doesn't* change? If the robot pushes a block, the block moves, but the walls
don't, the lights stay on, and gravity still works. Humans never consciously think
about this. A logical system has to be told, or has to derive it, for every action
and every fact.

Underneath was a bigger problem: **common sense**. People know millions of
mundane things (water is wet, people don't like being insulted, strings can pull
but not push, a dropped glass may break) and use them effortlessly. Nobody had
written them down, or knew how many there were, or how to represent them.
Researchers proposed structures: Minsky's **frames** (1974), bundles of slots and
default values for stereotyped situations; **Roger Schank**'s **scripts**,
templates for event sequences like eating at a restaurant. In 1972 **Alain
Colmerauer** and **Philippe Roussel** in Marseille created **Prolog**, a language
for programming by stating logical facts and rules. These were genuine
achievements. None of them got the world's common sense into a machine.

There's also a lesson the field later called **Moravec's paradox** (after the
roboticist **Hans Moravec**, who articulated it in the 1980s): the things humans
find hard, like formal logic and chess, turned out to be relatively easy for
machines, and the things humans find effortless, like recognizing a face or
understanding "the trophy didn't fit in the suitcase because it was too big,"
were monstrously hard.

Keep this in your pocket, because it's the punchline of the whole symbolic era.
Large language models ended up acquiring a great deal of common sense. **Nobody
wrote it down.** It came from reading enormous amounts of text written by people
who already had it, and compressing the patterns into weights. The knowledge
bottleneck the symbolists fought for forty years was solved by not trying to solve
it directly.

## The book that froze the weights

Meanwhile, the weight-learners hit a wall of their own, and a book made it look
permanent.

A single perceptron draws a single straight line (or flat plane) through its input
space: 1 on one side, 0 on the other. It can only learn problems that are
**linearly separable**. Consider **XOR**: output 1 if exactly one input is on.

| x₁ | x₂ | XOR |
|----|----|-----|
| 0  | 0  | 0   |
| 0  | 1  | 1   |
| 1  | 0  | 1   |
| 1  | 1  | 0   |

Plot the four points on a square. The 1s are at opposite corners, and so are the
0s. No single straight line separates them. A single perceptron *cannot learn
XOR*, however long you train it.

The fix is obvious in hindsight: stack perceptrons in layers. A hidden layer can
carve the space into regions the next layer combines. Rosenblatt knew multi-layer
networks would be more powerful and experimented with them. But nobody knew how
to *train* the hidden layers. The perceptron rule needs each unit's correct
output, and for a hidden unit, nobody tells you what that is. This is the
**credit assignment problem**: when the network is wrong, which hidden units are
to blame? (Its answer is Piece 3.)

In 1969 Minsky and his MIT colleague **Seymour Papert** published a book called
simply ***Perceptrons***: a rigorous, elegant mathematical analysis of what
single-layer perceptrons could and couldn't compute. They couldn't compute XOR.
They couldn't determine whether a figure was **connected** (one piece versus
several) without units that saw the whole image at once. Some functions needed
impractically large weights. All of this was correct. The authors focused on
single-layer machines and said so, while expressing doubt that multi-layer
networks would prove fruitful.

The book's impact went far beyond its mathematics. To many readers and many
funders, it was taken as proof that neural networks were a dead end. Minsky was
the most prominent figure in AI, MIT was its most prestigious lab, and the book
was rigorous where the perceptron's promoters had been hype-prone. Funding for
neural network research dried up. Students steered away from it. For more than a
decade, the field was close to dead in the United States.

Was it fair? Defenders point out that the book said nothing false, acknowledged
its scope, and that the perceptron hype had been out of control. Critics argue
that its rhetoric and its authors' prestige discouraged exactly the multi-layer
work that later succeeded. Both are probably true. When an expanded edition
appeared in 1988, after the weight-learners had made their comeback, Minsky and
Papert added a prologue and epilogue defending their analysis and remaining
skeptical of the new enthusiasm.

There were quiet exceptions. In the Soviet Union, **Alexey Ivakhnenko** developed
a method (1965) that trained multi-layer networks one layer at a time, arguably
among the first deep learning systems, though it got little attention in the West.
At Stanford, **Bernard Widrow**'s multi-layer MADALINEs were used in engineering.
But the mainstream had decided.

On July 11, 1971, his forty-third birthday, Frank Rosenblatt died in a boating
accident on Chesapeake Bay. He never saw his ideas vindicated. The man who built a
machine that learned, and promised it would one day see and talk, died at the low
point of the field he started.

## Both bets go cold

The symbolists didn't get to enjoy their victory long.

In 1972 the British Science Research Council asked **Sir James Lighthill**, a
distinguished applied mathematician who wasn't an AI researcher, to evaluate the
field. His 1973 report was devastating. It concluded that general-purpose AI had
failed to deliver on its grand promises and that the combinatorial explosion made
it unlikely to succeed on real-world problems. Lighthill even debated AI
researchers, including McCarthy, on BBC television. Britain sharply cut AI
funding.

In the U.S., the **Mansfield Amendment** (1969, with related policy shifts in the
early 1970s) pushed defense funding toward research with direct military
applications. DARPA wanted results. A large DARPA speech understanding program
(1971–76) produced some working systems (Carnegie Mellon's **Harpy** could
recognize about a thousand words in constrained sentences) but fell short of
DARPA's hopes, and the follow-on funding was cut. The open-handed Licklider era
was over.

Roughly 1974 to 1980 became the **first AI winter**. The reasons, with hindsight:
computers had about a megabyte of memory and ran about a million instructions per
second, a billion times less than a modern GPU; there was almost no
machine-readable text; hand-written rules were brittle; common sense was a
bottomless pit; and every missed "ten years" prediction made the next grant harder
to win.

## Rules become a business, and crash

Then, briefly, the rules made money.

In 1978 the Digital Equipment Corporation had a problem. Its VAX minicomputers
came in a huge number of configurations, and every customer order needed an
expert to check that all the parts would actually work together. **John
McDermott** at Carnegie Mellon built DEC a program called **R1**, later renamed
**XCON**, made of if-then rules:

```
IF   the current context is assigning devices to Unibus modules
AND  there is an unassigned dual-port disk drive
AND  the type of controller it requires is known
AND  there are two such controllers, neither of which has any devices assigned
THEN assign the disk drive to each of the controllers
```

It grew to thousands of rules, processed the large majority of DEC's orders by the
mid-1980s, and DEC reported savings in the tens of millions of dollars a year. At
Stanford in the 1970s, **Edward Shortliffe**'s **MYCIN** had diagnosed bacterial
blood infections and recommended antibiotics; in one evaluation, its
recommendations were rated as good as or better than infectious-disease experts'.
It introduced **certainty factors**, confidence numbers attached to rules. It was
never used clinically, partly over who'd be responsible if a computer was wrong, a
question we're still arguing about.

The **expert system** boom followed. A **knowledge engineer** interviewed experts,
turned their know-how into rules, and ran them with an **inference engine**, the
part of the system that chained rules together to draw conclusions. (Yes,
*inference engine*. It's an odd bit of history that the term came back forty years
later for the software that runs neural networks, the kind of engine this book is
about.) Companies like Teknowledge and IntelliCorp sold expert system "shells." The
AI industry grew to a reported billion dollars a year.

In 1982 Japan's Ministry of International Trade and Industry launched the **Fifth
Generation Computer Systems** project: massively parallel machines running logic
programs (Prolog) at enormous speed, to converse, translate, and reason. Japan was
at the height of its economic power, and the West panicked. The U.S. formed the
**Microelectronics and Computer Technology Corporation (MCC)** in 1982; DARPA
launched the **Strategic Computing Initiative** in 1983, about a billion dollars
over a decade for AI, chips, an autonomous land vehicle, and a "pilot's associate";
Britain launched the **Alvey Programme**; Europe launched **ESPRIT**. The winter was
over.

At MCC, **Doug Lenat** launched the most heroic test of the symbolic hypothesis
ever attempted. **Cyc** (from en*cyc*lopedia), started in 1984, would hand-encode
common sense: that every tree is a plant, that plants die, that a dead person can't
buy anything. Lenat estimated about a decade. Cyc was still being developed in the
2020s, after Lenat's death in 2023, with millions of assertions. It never became the
foundation of general intelligence Lenat hoped for. Forty years of writing down
common sense by hand, and the answer appears to be: not that way.

The expert systems turned out to be **brittle** (outside their domain, or facing
an unexpected case, they failed badly and silently), **expensive to build** (experts
often couldn't explain what they knew; this was called the **knowledge acquisition
bottleneck**), **expensive to maintain** (XCON's thousands of rules interacted in
ways nobody could predict, and keeping it correct became a team's full-time job),
and **unable to learn**. Japan's Fifth Generation project ended in the early 1990s
without its grand goals. DARPA scaled back; the autonomous land vehicle crawled at a
few miles an hour. Around 1987 the specialized hardware built for symbolic AI
collapsed too (that story belongs to Piece 4). From about 1987 to the mid-1990s
came the **second AI winter**, and researchers rebranded their work as "machine
learning," "knowledge-based systems," anything but AI.

## Why the numbers won

Step back and look at the two bets.

The symbolic bet said: intelligence is explicit knowledge, written by people. It
produced brilliant demos in tiny worlds, working systems in narrow niches, and a
forty-year lesson that hand-written knowledge doesn't scale.

The weight bet said: intelligence is implicit knowledge, stored in connection
strengths and learned from examples. In 1970 it looked dead. It was missing three
things: a way to train hidden layers (Piece 3), hardware a billion times faster
(Piece 4), and an ocean of data (Piece 9). When those arrived, it didn't just
recover. It absorbed the symbolists' goals. A modern language model parses
sentences like SHRDLU, answers medical questions like MYCIN, and knows that a
dropped glass may break, as Cyc tried to, and none of it was written as a rule.

The irony is that the symbolists' instinct was right in one way: knowledge *is*
the power, as Feigenbaum said. They were wrong about where to put it.

## Where this piece fits

The weights are the **contents** of the puzzle. Every other model piece describes
the **shape** they're arranged in: the embedding table (Piece 5), the attention
projections (Piece 7), the MLP matrices. And every engine piece is, in the end,
about moving those numbers around efficiently. In Piece 11 we'll see the single
most important fact about serving them: generating one token requires reading
**every weight** from memory, and reading is slower than computing. The weights
aren't just the knowledge. They're also the bottleneck.

---

## Forge Connection

**The dot product is the perceptron.**

```python
# Rosenblatt, 1958: one neuron
z = sum(w_i * x_i for w_i, x_i in zip(w, x)) + b

# Your engine, today: thousands of neurons at once, for every token
z = x @ W.T            # [seq, d_in] @ [d_in, d_out] -> [seq, d_out]
```

Most modern LLMs don't even use the bias `b` in their linear layers.

**XOR is trivial now.** The problem *Perceptrons* used to show the limits of one
layer is solved by a hidden layer of two units. A Llama-style MLP block has a
hidden dimension in the thousands (11,008 in Llama-2-7B, 14,336 in Llama-3-8B):

```python
mlp_out = W_down @ (silu(W_gate @ x) * (W_up @ x))
```

Three layers of perceptrons with a smooth nonlinearity in the middle. That
nonlinearity is the difference between a model that can only draw straight lines
and one that can represent nearly anything.

**Loading the weights.** Checkpoints are usually **safetensors**: a small JSON
header listing every tensor's name, dtype, shape, and byte offset, followed by raw
bytes. That format lets you **memory-map** the file and copy tensors straight to the
GPU without unpickling Python objects. When you load, check:

- the **dtype** (BF16 vs FP16 matters; BF16 weights cast to FP16 can overflow),
- the **names** your code expects vs. the names in the file (each model family has
  its own naming),
- whether the model **ties** its input embedding and output head (Piece 5),
- that you've loaded **every** tensor. A missing tensor silently left as zeros or
  random values is a bug that produces fluent-looking nonsense.

**The weights are the only memory.** There's no hidden state carried between
requests. If two requests get different answers to the same prompt under greedy
decoding, the bug isn't in the weights. It's in something the engine is sharing
that it shouldn't, most often a KV cache that wasn't properly reset (Piece 11).

---

*Next: Piece 3 — Learning. How the weights were found: an echo-cancelling
algorithm from the telephone business, a calculus trick discovered and forgotten
three times, and a 1986 paper that brought the neural network back from the dead.*

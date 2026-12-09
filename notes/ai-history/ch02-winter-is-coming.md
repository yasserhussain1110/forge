# Chapter 2 — Winter Is Coming (1960–1980)

> *The first golden age of AI ran on optimism and government money. Both ran
> out at about the same time.*

---

## 1. The money arrives

On October 4, 1957, the Soviet Union launched Sputnik, a polished metal ball
the size of a beach ball that beeped as it circled the Earth. In the United
States the beeping sounded like an alarm. Within months Congress created the
Advanced Research Projects Agency, ARPA (later DARPA), with a mandate to make
sure America would never again be technologically surprised.

ARPA had money and very little bureaucracy. In 1962 it hired a psychologist
named **J. C. R. Licklider** to run its new Information Processing Techniques
Office. Licklider had written a paper called *"Man-Computer Symbiosis"*
imagining computers as partners in thought, and he funded people rather than
projects. He handed large, flexible grants to a handful of universities: MIT,
Carnegie Tech (soon Carnegie Mellon), Stanford, and a few others.

At MIT the money went to Minsky and McCarthy's AI group, which became the
legendary MIT AI Lab. At Carnegie it went to Newell and Simon. McCarthy moved to
Stanford in 1962 and founded the Stanford AI Lab, SAIL. For about a decade
these labs had something researchers rarely get: years of funding with almost
no questions asked.

The result was a burst of programs that looked, to anyone watching, like the
early stages of real machine intelligence.

## 2. Gradient descent, quietly

Before following the symbolists into their golden age, we need to take a detour
to Stanford's electrical engineering department, because the most important
algorithm of this chapter was invented by people who weren't trying to build
minds at all.

In 1960 **Bernard Widrow** and his graduate student **Ted Hoff** built
**ADALINE**, the Adaptive Linear Neuron. It looked a lot like Rosenblatt's
perceptron: a weighted sum of inputs. The difference was in how it learned.

Rosenblatt's rule only reacted to whether the final yes/no answer was right.
Widrow and Hoff instead measured *how far off* the weighted sum was from the
target, and tried to minimize the **squared error**:

```
error = target - (w · x)
loss  = error²
w     = w + learning_rate * error * x
```

That update rule, called the **LMS** (least mean squares) rule or the **delta
rule**, is gradient descent. If you picture the loss as a landscape of hills
and valleys over all possible weight settings, the rule says: look at which
direction is downhill from where you're standing, and take a small step that
way. Repeat until you're at the bottom.

Widrow and Hoff weren't thinking about intelligence. They were thinking about
signal processing, and ADALINE's descendants ended up in adaptive filters,
echo cancellers on telephone lines, and modems. Ted Hoff went on to Intel,
where he was one of the designers of the 4004, the first commercial
microprocessor.

But they had written down the learning rule that, generalized to many layers,
would train every large language model. Gradient descent spent the 1960s
cancelling echoes on phone calls, waiting for neural networks to come back for
it.

## 3. ELIZA and the illusion of understanding

In 1964 an MIT computer scientist named **Joseph Weizenbaum** began writing a
program that could carry on a typed conversation. He called it **ELIZA**, after
Eliza Doolittle in *Pygmalion*, the flower girl taught to speak like a lady.

ELIZA's most famous script, DOCTOR, imitated a Rogerian psychotherapist, a style
of therapy in which the therapist mostly reflects the patient's statements back
to them. This was a clever choice, because it let the program get away with
knowing nothing. A conversation went something like this:

```
> Men are all alike.
IN WHAT WAY?
> They're always bugging us about something or other.
CAN YOU THINK OF A SPECIFIC EXAMPLE?
> Well, my boyfriend made me come here.
YOUR BOYFRIEND MADE YOU COME HERE?
> He says I'm depressed much of the time.
I AM SORRY TO HEAR YOU ARE DEPRESSED.
```

Under the hood ELIZA was a few hundred lines of pattern matching. It looked for
keywords ("mother," "depressed," "always"), matched the input against
templates, and filled in canned replies, swapping "my" for "your" and "I" for
"you". If nothing matched, it said something neutral like "PLEASE GO ON."
There was no model of the world, no memory of meaning, no understanding of any
kind.

People loved it anyway. Weizenbaum later wrote that his own secretary, who had
watched him build the program and knew exactly what it was, asked him to leave
the room so she could talk to ELIZA privately. Some psychiatrists suggested
that programs like it could one day provide automated therapy at scale.

Weizenbaum was horrified. He had built ELIZA partly to show how *shallow*
machine conversation was, and instead people were pouring their hearts out to
it. He spent much of the rest of his career warning about the dangers of
attributing understanding to machines, culminating in his 1976 book *Computer
Power and Human Reason*.

The tendency he discovered now has a name: the **ELIZA effect**, our habit of
reading understanding and intention into any system that produces fluent,
responsive language. It's worth keeping in mind when you watch your own engine
produce text. ELIZA proved that fluency alone can fool people. The far harder
question, which this book keeps coming back to, is whether a system that
predicts language well enough must have something more than fluency inside.

## 4. Blocks, robots, and search

ELIZA was a trick. Other programs of the era were serious attempts at
understanding, and some were genuinely impressive.

### SHRDLU

Around 1968–1970, MIT graduate student **Terry Winograd** built **SHRDLU** (the
name came from the second column of keys on Linotype machines, "ETAOIN
SHRDLU"). SHRDLU lived in a simulated **blocks world**: a tabletop with colored
blocks, pyramids, and a box, and a simulated robot arm to move them.

You could talk to it in ordinary English:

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

SHRDLU parsed sentences, resolved pronouns, planned sequences of actions,
remembered what it had done, and explained its reasons. In 1970 it was dazzling.
It seemed only a matter of scaling up: from blocks to kitchens, from kitchens to
the world.

That scaling never happened. SHRDLU worked because its world was tiny and
perfectly defined. Every object, property, and action had been hand-coded.
Expanding to the real world would mean hand-coding *everything*, and nobody had
any idea how to do that. Winograd himself later became one of the sharpest
critics of the symbolic approach to language understanding.

### Shakey

At the Stanford Research Institute (SRI), from 1966 to 1972, a team built
**Shakey**, the first mobile robot that reasoned about its own actions. It was
a wobbling box on wheels with a TV camera, a range finder, and bump sensors,
connected by radio to a mainframe in the next room. Given a command like "push
the block off the platform," Shakey would perceive its surroundings, build a
plan, and carry it out, slowly. Sometimes very slowly.

Shakey's lasting contributions were not the robot but the algorithms invented
for it:

- **A\* search** (1968, Hart, Nilsson, and Raphael): a way to find the shortest
  path through a graph using a heuristic estimate of remaining distance. Every
  GPS navigation app and video game pathfinder descends from it.
- **STRIPS** (1971): a planning language that described actions in terms of
  preconditions and effects. Planning systems built on it for decades.
- The **Hough transform**, refined for detecting lines in images.

### The combinatorial explosion

Almost everything in symbolic AI came down to **search**: exploring a tree of
possible moves, proofs, or plans. The problem is that trees grow fast. If each
step has 10 options and a solution needs 20 steps, there are 10²⁰ paths to
consider, more than any computer could ever check. Heuristics prune the tree,
but in messy real-world problems, good heuristics are hard to find.

Researchers called this the **combinatorial explosion**. Toy problems were
small enough to search. Real problems weren't. Every time a program worked
beautifully on a "microworld" like the blocks world, the jump to reality blew it
up.

## 5. The translation disaster

One of the earliest promises of AI, and one of the earliest failures, was
machine translation.

In January 1954, IBM and Georgetown University had demonstrated a system that
translated more than sixty Russian sentences into English. The vocabulary was
about 250 words and the grammar rules numbered six, and the sentences had been
carefully selected to work. But the press was thrilled, and the researchers
predicted that fully automatic translation might be solved within three to five
years. In the Cold War, with a pressing need to read Soviet science, the U.S.
government spent heavily.

A decade later, the systems still produced garbage on real text. Language was
full of ambiguity that word-for-word dictionaries and simple rules couldn't
handle. A famous (and probably apocryphal) story has an English-to-Russian
system translating "the spirit is willing but the flesh is weak" and back into
English as "the vodka is good but the meat is rotten." Whether or not it
happened, it captured the problem.

In 1966 the **ALPAC report**, commissioned by the U.S. government, concluded
that machine translation was slower, less accurate, and more expensive than
human translation, and that there was no prospect of useful general-purpose MT
in the near future. Funding for MT in the U.S. collapsed almost overnight.

Hold onto this story. Machine translation will come back three more times in
this book: as statistical MT in the 1990s, as the problem neural seq2seq models
were built to solve in 2014, and as the task the Transformer was invented for
in 2017. The tool that finally cracked translation is the same one you're
running in forge.

## 6. The knowledge problem

By the late 1960s a sense was growing in the symbolic camp that the missing
ingredient wasn't cleverer search. It was **knowledge**.

The **General Problem Solver** had tried to be universal and had ended up good
at nothing in particular. Meanwhile, at Stanford, a team led by **Edward
Feigenbaum**, the geneticist **Joshua Lederberg**, and **Bruce Buchanan** had
built **DENDRAL** (from 1965), a program that figured out the molecular
structure of chemicals from mass spectrometry data. DENDRAL wasn't general at
all. It was packed with the specialized rules expert chemists used. And it
worked, sometimes as well as the experts.

Feigenbaum drew the lesson that would define the next era: *in the knowledge
lies the power.* A system's intelligence came less from its reasoning engine
than from the domain-specific facts and rules it had been given. DENDRAL is
usually counted as the first **expert system**, and expert systems would
dominate Chapter 3.

But knowledge raised its own problems.

### Common sense

In 1969 McCarthy and Patrick Hayes described the **frame problem**: when a
robot acts, how does it know what *doesn't* change? If Shakey pushes a block,
the block moves, but the walls don't, the lights stay on, the floor is still
there, and gravity still works. Humans never consciously think about any of
this. A logical system has to be told, or has to derive it, for every action
and every fact. The number of "nothing else changed" rules explodes.

Underneath the frame problem was a bigger one: **common sense**. Humans know
millions of mundane things (water is wet, people don't like being insulted,
strings can pull but not push, a dropped glass may break) and use them
effortlessly. Nobody had written them down, and nobody knew how many there were
or how to represent them.

Researchers proposed structures to organize knowledge: Minsky's **frames**
(1974), bundles of slots and default values for stereotyped situations, and
Roger Schank's **scripts**, templates for typical event sequences like eating at
a restaurant. In 1972 Alain Colmerauer and Philippe Roussel in Marseille created
**Prolog**, a language that let you program by stating logical facts and rules
and asking questions. These were genuine intellectual achievements. None of them
solved the problem of getting all the world's common sense into a machine.

Here is the irony you'll see clearly by Chapter 7. Large language models *did*
end up acquiring a lot of common sense. Nobody wrote it down. It came from
reading enormous amounts of text written by people who already had it, and
compressing the patterns into weights. The knowledge bottleneck the symbolists
fought for decades was solved by not trying to solve it directly.

## 7. Perceptrons, the book

While symbolic AI flourished, neural networks were still alive in the
1960s. Rosenblatt kept working and publishing. Widrow's ADALINEs and
multi-layer MADALINEs were being used in engineering. In the Soviet Union,
**Alexey Ivakhnenko** developed a method called GMDH (1965) that trained
multi-layer networks one layer at a time, arguably among the first deep
learning systems, though it got little attention in the West.

Then, in 1969, Marvin Minsky and his MIT colleague **Seymour Papert** published
a book called simply ***Perceptrons***.

It was a rigorous, elegant mathematical analysis of what single-layer
perceptrons could and couldn't compute. Some of its results:

- A single-layer perceptron can't compute XOR.
- It can't determine whether a figure is **connected** (one piece versus
  several), at least not without units that see the whole image at once.
- Some functions require the number or size of weights to grow impractically
  large.

All of this was correct, and the book's analysis was genuinely deep. The
authors focused on single-layer machines and were explicit about it. They
acknowledged that multi-layer networks might do more, but expressed doubt that
they would be fruitful, and there was no known way to train them anyway.

What happened next is still debated. The book's impact went far beyond its
mathematics. To many readers, and to many funders, it was taken as proof that
neural networks were a dead end. Minsky was the most prominent figure in AI, MIT
was its most prestigious lab, and the book was rigorous where the
perceptron's promoters had been hype-prone. Funding for neural network research
dried up. Students steered away from it. For more than a decade the field was
close to dead in the United States.

Was this fair? Defenders of the book point out that it said nothing false, that
the limits it proved were real, that it acknowledged its own scope, and that
the perceptron hype had been out of control. Critics argue that its rhetoric
and the prestige of its authors discouraged people from working on exactly the
multi-layer networks that would later succeed. Both are probably true. When an
expanded edition appeared in 1988, after backpropagation had revived the field,
Minsky and Papert added a prologue and epilogue defending their analysis and
remaining skeptical of the new enthusiasm.

### Rosenblatt's end

On July 11, 1971, his forty-third birthday, Frank Rosenblatt died in a boating
accident on Chesapeake Bay. He never saw his ideas vindicated. The man who had
built a machine that learned, and promised it would one day see and talk, died
at the low point of the field he started.

## 8. Backpropagation is invented, and ignored

The tragedy of this period is that the key to training multi-layer networks
was being discovered while neural networks were being abandoned.

The problem was credit assignment: when a multi-layer network gets an answer
wrong, how much should each hidden weight change? The answer is the **chain
rule** from calculus, applied systematically backward through the network. If
the output depends on layer 3, which depends on layer 2, which depends on layer
1, you can compute how the error changes with respect to each layer's weights
by multiplying local derivatives together, working backward from the output.

Pieces of this appeared in several places:

- In the early 1960s, control theorists including **Henry Kelley** and **Arthur
  Bryson** used similar backward-propagating calculations to optimize rocket and
  aircraft trajectories.
- In 1970 a Finnish master's student, **Seppo Linnainmaa**, described
  **reverse-mode automatic differentiation**: a general method for computing
  the derivatives of any computer program made of elementary operations, by
  recording the operations and then sweeping backward through them. It's
  efficient, costing about as much as running the program forward once.
- In 1974 **Paul Werbos**, a Harvard PhD student, proposed in his thesis using
  this kind of backward calculation to train multi-layer neural networks.

Linnainmaa's reverse-mode autodiff is, essentially, the engine inside PyTorch's
`loss.backward()`. Werbos had the application to neural networks. And almost
nobody noticed. The neural network community barely existed anymore, and the
idea wouldn't become widely known until Rumelhart, Hinton, and Williams's paper
in 1986, the turning point of Chapter 3.

## 9. The winter

The early 1970s brought a reckoning.

### In Britain

In 1972 the British Science Research Council asked **Sir James Lighthill**, a
distinguished applied mathematician who was not an AI researcher, to evaluate
the field. His report, published in 1973, was devastating. It divided AI into
three areas: advanced automation (robots and the like), computer studies of the
central nervous system, and a "bridge" category between them. It concluded that
the bridge (general-purpose AI) had failed to deliver on its grand promises, and
that the combinatorial explosion made it unlikely to succeed on real-world
problems.

Lighthill even debated AI researchers, including McCarthy, on BBC television in
1973. The report led the British government to sharply cut AI research funding,
leaving only a few centers alive.

### In America

In the U.S., the change came through politics. The **Mansfield Amendment**
(1969, with related policy shifts in the early 1970s) pushed defense funding
toward research with direct military applications. DARPA, under new leadership,
wanted results, not open-ended exploration. A large DARPA speech understanding
program running from 1971 to 1976 produced some working systems (Carnegie
Mellon's **Harpy** could recognize about a thousand words in constrained
sentences) but fell short of what DARPA had hoped for, and the follow-on funding
was cut.

The open-handed era of Licklider was over. The researchers who had promised
general intelligence in a generation were now asked what they had actually
built. The honest answer was: brilliant toys.

This period, roughly 1974 to 1980, is called the **first AI winter**.

## 10. Why the first golden age failed

With fifty years of hindsight, the reasons are fairly clear.

**Compute.** A top research computer in the early 1970s, like the PDP-10, had
on the order of a megabyte of memory and ran around a million instructions per
second. An H100 GPU does roughly a *billion* times more floating-point work
per second. No approach to intelligence, symbolic or neural, could have
succeeded on that hardware.

**Data.** There was almost no machine-readable text. The internet didn't
exist. A program couldn't learn about the world by reading, because there was
nothing digital to read.

**Brittleness.** Hand-written rules worked in microworlds and broke in the real
world. Every new situation needed new rules, and the rules interacted in
unpredictable ways.

**The common-sense gap.** The knowledge that humans use without noticing turned
out to be vast, implicit, and nearly impossible to write down.

**Overpromising.** "Ten years." "One summer." "Walk, talk, and be conscious."
Every missed prediction made the next funding request harder.

**Abandoning learning.** The field's mainstream turned away from machines that
learn from data, right when the key algorithm for training them was being
discovered. It would take another fifteen years to turn back.

## 11. Signs of life

Even in the winter, a few seeds were planted.

In Japan, **Kunihiko Fukushima** was designing the **Neocognitron** (published
1980), a multi-layer network for recognizing handwritten characters, inspired by
Hubel and Wiesel's Nobel-winning discoveries about the visual cortex. It had
layers of simple and complex cells, local receptive fields, and repeated
feature detectors across the image. It was essentially the architecture of the
convolutional neural network, minus a good way to train it.

In the U.S., a scattered group of researchers in psychology and cognitive
science (people like **David Rumelhart**, **James McClelland**, and a young
British researcher named **Geoffrey Hinton**, who had finished his PhD in
Edinburgh in 1978 working on neural networks against his advisor's
skepticism) kept thinking about how networks of simple units might model the
mind. In San Diego in the late 1970s they would start meeting as a group that
called itself the **PDP group**, for Parallel Distributed Processing.

And in industry, DENDRAL's lesson was spreading. If narrow expert knowledge was
what worked, perhaps it could be sold. The next era of AI would be a business.

---

## Forge Connection

**Gradient descent trained your weights. Forge doesn't need it.** Every weight
you load was produced by billions of tiny gradient descent steps, the
descendants of Widrow and Hoff's delta rule. But your engine only runs the
model *forward*. There's no loss, no backward pass, no optimizer. That's one
reason inference engines can be so much leaner than training frameworks: no
autograd graph, no saved activations, no optimizer state. When forge does a
matmul, it does exactly one, without remembering anything for a backward pass.
If you write inference code in PyTorch, `torch.inference_mode()` (or
`torch.no_grad()`) is how you tell it to turn Linnainmaa's machinery off.

**ELIZA vs. your chat template.** ELIZA turned input into output with templates
and keyword rules. Modern chat models also use templates, but only to format the
input. A chat template wraps the conversation in special tokens:

```
<|start_header_id|>user<|end_header_id|>

Men are all alike.<|eot_id|><|start_header_id|>assistant<|end_header_id|>
```

After that, everything is learned. If your engine gets the template slightly
wrong, the model is reading a format it never saw in training, and quality
drops in odd ways. It's a classic, silent inference bug.

**XOR is trivial now.** The problem *Perceptrons* used to show the limits of
one layer is solved by a hidden layer of two units. Your model's MLP block
has a hidden dimension in the thousands (11008 for Llama-2-7B, 14336 for
Llama-3-8B). Every MLP block can draw far more complicated boundaries than any
1960s researcher imagined.

**The combinatorial explosion is why we sample.** Symbolic AI tried to search
trees of possibilities. Your engine faces a tree too: with a vocabulary of
32,000 tokens, there are 32,000¹⁰⁰ possible 100-token continuations. Forge
doesn't search that tree. It walks one path, picking each token from the model's
distribution (greedy, top-k, top-p, temperature). Beam search, which keeps the
*k* best partial paths, is the closest thing in modern inference to 1960s-style
search, and it's rarely used for chat because sampling gives better,
less repetitive text.

---

*Next: Chapter 3 — Rules and Gradients (1980–1995). Expert systems make AI a
billion-dollar business, Japan bets big on logic, backpropagation finally gets
its moment, and the bottom falls out again.*

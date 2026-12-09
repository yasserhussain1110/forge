# Piece 9 — Scale

> *Why is the model in your engine 8 billion parameters and not 8 million, or 8
> trillion? Because of a thirty-year argument about whether data beats
> cleverness, settled by straight lines on a log plot.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [■] 8 Position
 [■] 9 Scale      [ ] 10 Manners  [ ] 11 The Wall  [ ] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

This piece isn't a line of code. It's a set of numbers in the model's config file:

```json
{
  "hidden_size": 4096,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "intermediate_size": 14336,
  "vocab_size": 128256
}
```

and a fact about the weights that isn't in any file: how many tokens of text they were
trained on. Those numbers decide nearly everything about how hard a model is to serve:
how much memory its weights need, how long each token takes, how big its KV cache gets,
how many GPUs you need.

This piece is the story of how those numbers got so big, why they stopped where they did,
and why the economics of **inference** ended up shaping them.

## Firing linguists

The idea that **data beats cleverness** is older than neural networks. It came from
speech recognition.

At IBM in the 1970s and 80s, a team led by **Fred Jelinek** attacked speech recognition
with probability instead of linguistic rules. They used **hidden Markov models** for the
sounds and **n-gram language models** (Shannon's idea from Piece 1, now with real computers
and big text collections) to predict which word sequences were likely. The results beat
rule-based systems decisively. Jelinek is credited with a famous line, roughly: *every time
I fire a linguist, the performance of the speech recognizer goes up.* (He reportedly said
it was a joke. Linguists didn't uniformly find it funny.)

Around 1990 another IBM team (**Peter Brown**, **Stephen Della Pietra**, **Vincent Della
Pietra**, **Robert Mercer**, and others) applied the same thinking to translation, the
problem ALPAC had declared hopeless in 1966 (Piece 6). Their **Candide** system learned to
translate French to English from millions of sentences of Canadian parliamentary records,
which are published in both languages. No grammar rules. No linguist-written dictionary.
Just statistics over parallel text.

(A footnote: Brown and Mercer soon left IBM for a hedge fund called **Renaissance
Technologies**, applying the same statistical modeling to markets, with enormous success.
Quantitative finance and AI kept trading people; in Piece 16, a hedge fund builds one of the
most important AI labs.)

## The web as a dataset

Then a company arrived that had more text than anyone had ever had.

Google was founded in 1998. By the mid-2000s it had crawled much of the web and was handling
billions of searches. It built infrastructure to match: **MapReduce** (2004) for processing
huge datasets across thousands of cheap machines, the **Google File System**, and
**Bigtable**. Open-source clones (Hadoop) spread these ideas everywhere. In 2006 Google
launched **Google Translate**, built on statistical machine translation in Candide's
tradition, learning from UN documents, EU proceedings, and bilingual web pages.

In 2007 a Google team published a paper whose title reads very differently today: ***"Large
Language Models in Machine Translation"*** (**Thorsten Brants** and colleagues). The "large
language models" were n-gram models trained on up to **two trillion tokens** of web text, with
hundreds of billions of n-grams. The key finding was that with enough data, a crude smoothing
method the authors jokingly named **"Stupid Backoff"** worked about as well as sophisticated
ones. More data beat better math.

In 2009 three Google researchers, **Alon Halevy**, **Peter Norvig**, and **Fernando Pereira**,
wrote an essay called ***"The Unreasonable Effectiveness of Data"*** (echoing the physicist
Eugene Wigner's 1960 essay on "the unreasonable effectiveness of mathematics"). Its argument:
for problems involving human language, simple models trained on massive data beat elaborate
models built on careful theory. Follow the data.

There was a limit hiding in that advice, though. N-gram counts get better with more data, but
slowly, and they can't get *smarter*: a table of counts can't generalize from "cat" to "dog"
(Piece 5). The essay was right about data. What it couldn't yet see was a kind of model that,
unlike a count table, could keep turning more data and more parameters into more capability.

### The last of the pipelines

In February 2011 IBM's **Watson** beat champions Ken Jennings and Brad Rutter on *Jeopardy!*
It was impressive engineering: a pipeline of hundreds of components combining search,
statistical NLP, and hand-built rules. Like Deep Blue (Piece 4), it proved hard to generalize.
IBM's efforts to turn Watson into products, especially in healthcare, largely disappointed.
Watson was perhaps the last great showcase of the pre-deep-learning approach to language.

### The bitter lesson

By 2019 the pattern was clear enough that the reinforcement learning pioneer **Richard
Sutton** (Piece 10) wrote a short essay called ***"The Bitter Lesson."*** Looking back over
seventy years, he argued that the methods that ultimately won in AI were general methods that
could exploit more computation, like search and learning, and that researchers' attempts to
build in their own knowledge of a domain helped in the short term and lost in the long term.
It was "bitter" because it meant much of the field's cleverness had been wasted. Deep Blue's
brute-force search beat chess knowledge; statistical speech beat linguistics; learned features
beat hand-designed ones (Piece 4). Language models were about to be the biggest example yet.

## Everything on the table

By the end of 2011, every ingredient for the explosion existed, mostly unnoticed by the
mainstream:

| Ingredient | Piece |
|---|---|
| A loop that predicts the next token | 1 (Shannon, 1948) |
| Knowledge stored in learned weights | 2 (Hebb, Rosenblatt) |
| Backprop and gradient descent | 3 (1970s–1986) |
| GPUs and CUDA | 4 (1999, 2007) |
| Learned word embeddings, neural LM | 5 (Bengio, 2003) |
| LSTMs; soon residual connections | 6 (1997; 2015) |
| A huge labeled image dataset | 4 (ImageNet, 2009) |
| Huge unlabeled text | The web, crawled by Google and others |

What was missing was the architecture that could soak up all that data in parallel (Piece 7,
2017) and the nerve to make it enormous. The nerve came from a young lab in San Francisco.

## A lab that bet on size

**OpenAI** was founded in December 2015 as a nonprofit AI research lab, with initial backers
including **Sam Altman**, **Elon Musk**, **Greg Brockman**, **Ilya Sutskever** (who left Google
to be research director), and others. Its stated mission was to ensure that artificial general
intelligence benefits all of humanity. In its early years it worked on reinforcement learning,
robotics, and a bot that played the video game *Dota 2*. After the sentiment neuron and GPT-1
(Pieces 1 and 7), it started betting on language models.

### GPT-2 and the unicorns

On February 14, 2019, OpenAI announced **GPT-2**: GPT-1 scaled up to **1.5 billion
parameters**, 48 layers, width 1,600, a context of 1,024 tokens, with pre-norm (Piece 7) and
byte-level BPE (Piece 5).

The big change was the data. OpenAI built **WebText**: about 40 GB of text from roughly 8
million web pages, chosen by following outbound links from Reddit posts with at least 3 karma,
using human upvotes as a cheap quality filter. And the model wasn't fine-tuned for anything.
The paper's title said what was being tested: ***"Language Models are Unsupervised Multitask
Learners."*** Prompt it with an article and "TL;DR:" and it would summarize. Give it a few
lines of "English sentence = French sentence" and it would translate. Badly, but **zero-shot**.

What made GPT-2 famous was its writing. OpenAI's announcement showcased a sample: the
human-written prompt described scientists discovering a herd of unicorns in a remote Andean
valley, and noted that the unicorns spoke perfect English. GPT-2 continued with a
multi-paragraph news story, with a named scientist, quotes, and theories about the unicorns'
origins. It had odd errors (at one point the unicorns were four-horned), but it stayed coherent
across paragraphs as no earlier model had. (OpenAI noted the sample was the best of ten tries.)

OpenAI announced it would **not release** the full model, citing concerns about fake news,
spam, and impersonation. It followed a **staged release**: 117M at first, 345M in May, 774M in
August, the full 1.5B in **November 2019**, saying it had seen no strong evidence of misuse.
Some called it responsible caution; others, a publicity stunt, noting that the model wasn't that
good and others could replicate it (and some did). Either way it started a debate about
**responsible release** that has never ended.

In March 2019 OpenAI created a **"capped-profit"** company under the nonprofit, arguing it
needed billions in compute. In July 2019 **Microsoft** invested **$1 billion** and became its
exclusive cloud provider. The era of AI labs needing enormous capital had begun.

## Straight lines

In January 2020 an OpenAI team led by **Jared Kaplan**, a theoretical physicist from Johns
Hopkins, and **Sam McCandlish** published ***"Scaling Laws for Neural Language Models."***

Physicists like finding simple laws in messy systems. The team trained hundreds of transformer
language models of different sizes, on different amounts of data, with different compute, and
measured each one's **loss** (Shannon's cross-entropy, Piece 1). Plotted against model size on
log-log axes, the points fell on a **straight line**. The same for data and for compute. Over
more than six orders of magnitude, loss followed a **power law**:

```
Loss(N) ≈ (N_c / N)^α        (N = number of parameters, α ≈ 0.076)
```

Each tenfold increase in size cut the loss by a predictable fraction. No wall in sight.

Other findings: **architecture details mattered surprisingly little** (for a fixed parameter
count, width, depth, and head count made only small differences over a wide range); **bigger
models were more sample-efficient**; and, for a fixed compute budget, it seemed better to train
a very large model and **stop early** than a smaller one to convergence. (That last conclusion
would turn out to be wrong in an important way.)

This changed the economics of AI. Before, spending $10 million on one training run was a
gamble. After, you could forecast roughly how good the model would be before spending the
money. Some at OpenAI had long believed in the **scaling hypothesis**, that current
architectures would keep improving with scale for a very long way. Now the belief had numbers.

## GPT-3

In May 2020 OpenAI published ***"Language Models are Few-Shot Learners,"*** with 31 authors led
by **Tom Brown** and including **Dario Amodei**, then OpenAI's VP of research. It described
**GPT-3**:

| | GPT-2 | GPT-3 |
|---|---|---|
| Parameters | 1.5 B | **175 B** |
| Layers | 48 | 96 |
| Width (d_model) | 1,600 | 12,288 |
| Heads | 25 | 96 |
| Context length | 1,024 | 2,048 |
| Training tokens | ~10 B (est.) | ~300 B |

It was trained on filtered **Common Crawl** web data, WebText2, two books corpora, and English
Wikipedia, on a supercomputer Microsoft built for OpenAI, using on the order of **3 × 10²³**
floating-point operations. Estimates put one training run in the millions of dollars.

The headline was **in-context learning**. Show GPT-3 a few examples in the prompt, with no
weight updates, and it would continue the pattern:

```
Translate English to French:
sea otter => loutre de mer
peppermint => menthe poivrée
plush giraffe => girafe peluche
cheese =>
```

It would output "fromage." Translation, arithmetic, unscrambling words, writing in a style,
trivia: **few-shot** with several examples, **one-shot** with one, **zero-shot** with just an
instruction. And the ability **grew with scale**. Small models barely did it. GPT-3 approached
fine-tuned models on some benchmarks. It had only ever been trained to predict the next token.
**Prompting** became a way to use a model, and "prompt engineering" was born.

GPT-3 wasn't released as weights. In June 2020 OpenAI launched an **API**: send text, get text
back, pay per token. For the first time, a frontier model was something you used as a
**service**, run on an inference stack you'd never see. Developers built startups on it. In
September 2020 Microsoft took an exclusive license. Demonstrations went viral; a college
student's GPT-3-written blog reached the top of Hacker News with few readers noticing. Critics
pointed out its failures: it confidently answered nonsense with nonsense, made up facts, and
fumbled simple reasoning. Both camps were right. GPT-3 was superhuman at some things and
baffling at others.

## Scale spreads

GPT-3's weights were closed. A group of volunteers decided that shouldn't be the end of it.
**EleutherAI** began in July 2020 as a Discord server; founders including **Connor Leahy**,
**Sid Black**, and **Leo Gao** set out to replicate GPT-3 in the open. They built **The Pile**
(December 2020), an 825 GB open dataset from 22 sources, and released **GPT-Neo** (2021),
**GPT-J-6B** (June 2021, mainly the work of **Ben Wang** and **Aran Komatsuzaki**, and the
first big model to use RoPE, Piece 8), and **GPT-NeoX-20B** (February 2022). Researchers
outside big labs finally had real models to study.

The scaling idea spread everywhere. **Codex** (mid-2021), a GPT-3 variant fine-tuned on public
GitHub code, powered **GitHub Copilot**, launched as a technical preview in June 2021 and the
first LLM product millions of professionals used daily; the Codex paper introduced the
**HumanEval** benchmark. In January 2021 OpenAI showed **DALL-E** (images from text) and **CLIP**
(matching images and text, trained on 400 million web pairs); by 2022, diffusion models took
over image generation with **DALL-E 2**, **Midjourney**, and the open **Stable Diffusion**
(August 2022), which ran on a gaming GPU. In 2021 a group of senior OpenAI researchers, including
**Dario Amodei**, **Daniela Amodei**, **Tom Brown**, **Jared Kaplan**, and **Sam McCandlish**, left
to found **Anthropic**, focused on AI safety and on building safe, steerable systems.

And the big labs raced. **Gopher** (DeepMind, December 2021): 280 billion parameters.
**Megatron-Turing NLG** (Microsoft and NVIDIA, October 2021): 530 billion. **PaLM** (Google,
April 2022): **540 billion**, trained on 6,144 TPU v4 chips, strong at reasoning and explaining
jokes, using SwiGLU, RoPE, and multi-query attention. **OPT-175B** (Meta, May 2022), a GPT-3-sized
model released to researchers with a candid logbook of the many failures and restarts it took to
train. **BLOOM** (BigScience, July 2022): 176 billion, trained by over a thousand researchers
coordinated by Hugging Face on a French public supercomputer, with an emphasis on many languages
and openness.

### Sparse giants

One family scaled differently. Google's **GShard** (2020) and **Switch Transformer** (January
2021) reached over a trillion parameters using **mixture of experts (MoE)**: instead of one MLP
per layer, many "expert" MLPs, with a small router sending each token to just one or two. Total
parameters huge; compute per token manageable. It was a training trick in 2021. In Piece 16 it
becomes one of the biggest inference problems of all.

### Emergence and step-by-step

Researchers started documenting **emergent abilities** (a 2022 paper by **Jason Wei** and
colleagues): skills near random in smaller models that appeared fairly suddenly above some
scale, like multi-step arithmetic. Whether they were truly "emergent," or the jumps were partly
an artifact of how they were measured, became a lively debate; a 2023 paper argued that with
smoother metrics many abilities improved gradually. Either way, bigger models reliably did things
smaller ones couldn't.

In January 2022 Wei and colleagues at Google published ***"Chain-of-Thought Prompting Elicits
Reasoning in Large Language Models."*** Show the model examples with **step-by-step reasoning**
before each answer, and large models produce their own reasoning steps for new questions, with
big jumps in accuracy on math and logic. A few months later **Takeshi Kojima** and colleagues
found that just adding **"Let's think step by step"** to the prompt helped substantially. The
model "thought" better if it could write its thinking down as tokens. More tokens, more
computation spent on the problem. Remember that: in Piece 16 it becomes a new way to scale, and a
new burden on inference engines.

## Everyone was training wrong

In March 2022 a DeepMind team led by **Jordan Hoffmann**, **Sebastian Borgeaud**, and **Arthur
Mensch** published ***"Training Compute-Optimal Large Language Models."*** They redid the scaling
experiments more carefully, over 400 models, adjusting each run's learning-rate schedule to its
length. Their conclusion contradicted Kaplan's: for a given compute budget, model size and data
should be scaled **in equal proportion**. The rule of thumb works out to about **20 training
tokens per parameter**.

By that rule GPT-3 (175B parameters, 300B tokens, under 2 tokens per parameter) and Gopher were
badly **undertrained**: too big for the data they'd seen. To prove it, DeepMind trained
**Chinchilla**: **70 billion** parameters on **1.4 trillion** tokens, with the same compute as
Gopher. At a quarter of the size, Chinchilla beat Gopher, GPT-3, and Megatron-Turing NLG across a
wide range of benchmarks.

### The inference twist

Here's why Chinchilla matters to this puzzle. A model with a quarter of the parameters costs
roughly a quarter as much to **run**, per token, forever. Chinchilla showed you could get a better
model that was cheaper to serve.

And then the industry went further. Chinchilla's rule minimizes **training** cost. But for a
popular model, training happens once and **inference** happens billions of times. If inference
dominates the lifetime cost, you should train a **smaller** model on **far more** data than
"compute-optimal." You pay more once, and save every day after. Meta's **LLaMA** (2023, Piece 11)
did exactly this, and modern small models are routinely trained on hundreds or thousands of tokens
per parameter. Llama 3's 8B model saw about 15 trillion tokens, nearly 2,000 per parameter. (Arthur
Mensch went on to co-found **Mistral AI** in Paris, which built its business on efficient models.)

That's the deepest way this piece connects to the engine half of the puzzle. The size of the model
in your engine wasn't chosen for training efficiency. It was chosen, at least partly, for
**inference** efficiency. The people who trained it were thinking about the same costs you are.

## Where this piece fits

Scale is the piece that sets the dimensions of every other piece. The config numbers decide how
many bytes of weights must be read per generated token (Piece 11), how big each token's KV cache
entry is, how many GPUs a model needs (Piece 4's tensor parallelism), and, through in-context
learning and chain-of-thought, how long prompts and answers get. Scaling laws explain why models
are big. Chinchilla, and the inference economics after it, explain why they aren't *bigger*. And
GPT-3's API is the moment serving became a business, waiting for the one product (Piece 10) that
would turn it into an emergency.

---

## Forge Connection

**Count parameters from the config.** For a Llama-style model with tied or untied embeddings:

```python
d, L, V, ff = 4096, 32, 128256, 14336
n_q, n_kv, hd = 32, 8, 128
attn  = d * (n_q * hd) + 2 * d * (n_kv * hd) + (n_q * hd) * d   # Wq, Wk, Wv, Wo
mlp   = 3 * d * ff                                              # gate, up, down
norms = 2 * d
per_layer = attn + mlp + norms
total = L * per_layer + V * d * (1 if tied else 2) + d          # + embeddings, final norm
# Llama-3-8B (untied) ≈ 8.0e9
```

Then `total * bytes_per_param` is what you read from memory for every decode step (Piece 11).

**Few-shot prompts are just long prefills.** In-context learning needs no special engine support:
the examples are tokens, processed in prefill and stored in the KV cache. But they make prompts
long and **repeated**: thousands of requests may share the same instructions and examples. That's
the motivation for prefix caching (Piece 14).

**Chinchilla made your model runnable.** An 8B model is useful because it was trained far past the
"compute-optimal" point. When you benchmark forge, compare models of the same size trained on
different amounts of data, and you'll see the quality difference is large while the inference cost
is identical. Inference cost depends on parameters and context length, not on how long the model was
trained.

---

*Next: Piece 10 — Manners. Turing's child machine, a backgammon program that taught itself, a
Go move no human would play, and the recipe that turned a text predictor into an assistant, and then
into the fastest-growing product in history, and then into an emergency for everyone trying to run it.*

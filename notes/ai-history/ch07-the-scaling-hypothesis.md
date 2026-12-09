# Chapter 7 — The Scaling Hypothesis (2020–2022)

> *For seventy years, AI researchers looked for the clever idea that would
> unlock intelligence. Between 2020 and 2022, a growing number of them came to
> believe the clever idea was: make it bigger.*

---

## 1. Straight lines on a log plot

In January 2020 a team at OpenAI led by **Jared Kaplan**, a theoretical
physicist from Johns Hopkins, and **Sam McCandlish** published a paper called
***"Scaling Laws for Neural Language Models."***

Physicists like to find simple laws hiding in messy systems, and that's what
this team did. They trained hundreds of transformer language models of
different sizes, on different amounts of data, with different amounts of
compute, and measured each model's **loss**, its average surprise at the next
token on held-out text.

When they plotted loss against model size on log-log axes, the points fell on a
**straight line**. The same thing happened for dataset size and for compute.
Over more than six orders of magnitude, loss followed a **power law**:

```
Loss(N) ≈ (N_c / N)^α        (N = number of parameters)
```

with a small exponent (around 0.076 for parameters). Each time you multiplied
the model size by ten, the loss dropped by a predictable fraction. There was no
sign of a wall.

Several other findings mattered:

- **Architecture details mattered surprisingly little.** For a fixed number of
  parameters, the model's width, depth, and number of heads made only small
  differences across a wide range of shapes.
- **Bigger models were more sample-efficient.** A large model reached a given
  loss with fewer training tokens than a small one.
- **For a fixed compute budget, it was better to train a very large model and
  stop early** than to train a smaller model to convergence. (This conclusion
  would turn out to be wrong in an important way, as you'll see in section 7.)

This paper changed the economics of AI. Before it, spending $10 million on a
single training run was a reckless gamble. After it, you could forecast roughly
how good the model would be before you spent the money. Scaling went from a
hunch to an engineering plan.

Some people at OpenAI already believed in what became known as the **scaling
hypothesis**: that intelligence would keep improving with scale, and that
current architectures might go a very long way if made big enough. Sutskever
had been saying something like this for years. The scaling laws paper gave the
belief numbers.

## 2. GPT-3

In May 2020, OpenAI published ***"Language Models are Few-Shot Learners,"*** a
paper with 31 authors, led by **Tom Brown** and including **Dario Amodei**,
then OpenAI's VP of research, and many others. It described **GPT-3**.

GPT-3 was the GPT-2 architecture scaled by more than 100×:

| | GPT-2 | GPT-3 |
|---|---|---|
| Parameters | 1.5 B | **175 B** |
| Layers | 48 | 96 |
| Width (d_model) | 1,600 | 12,288 |
| Heads | 25 | 96 |
| Context length | 1,024 | 2,048 |
| Training tokens | ~10 B (est.) | ~300 B |

It was trained on a mix of filtered **Common Crawl** web data, WebText2, two
books corpora, and English Wikipedia, on a supercomputer that Microsoft built
for OpenAI. The total training compute was on the order of **3 × 10²³
floating-point operations**. In 2020 prices, estimates of the cost of a single
training run were in the millions of dollars.

### In-context learning

The paper's main finding was in its title. GPT-3 could learn new tasks **from
examples given in the prompt**, with no weight updates at all:

```
Translate English to French:
sea otter => loutre de mer
peppermint => menthe poivrée
plush giraffe => girafe peluche
cheese =>
```

The model would output "fromage." Show it a few examples of almost any pattern
(translation, arithmetic, unscrambling words, writing in a style, answering
trivia), and it would continue the pattern. The paper called this **few-shot**
learning when given several examples, **one-shot** with one, and **zero-shot**
with only an instruction.

Crucially, this ability **grew with scale**. Small models barely did it. GPT-3
did it well enough to approach fine-tuned models on some benchmarks. The model
had never been trained to "learn from the prompt." It had only been trained to
predict the next token. Somewhere in becoming very good at predicting text, it
had acquired the ability to pick up patterns on the fly.

This was a different way to use a model. Instead of fine-tuning a separate
model for each task, you could have one giant model and **prompt** it. The idea
of **prompt engineering** was born.

### The API

GPT-3 wasn't released as weights. In June 2020, OpenAI launched an **API**: send
text to a server, and get the model's continuation back, paying per token. This
was a significant choice. OpenAI cited misuse concerns and the cost of running
the model, and it created a business. It also meant that, for the first time, a
frontier AI model was something you accessed as a **service**, served from an
inference stack you'd never see.

Developers built startups on the API: copywriting tools, chatbots, text
adventure games. In September 2020 Microsoft took an exclusive license to the
underlying model.

The reaction was intense. Demonstrations of GPT-3 writing essays, poetry, code,
and fake blog posts went viral. A college student's GPT-3-written blog reached
the top of Hacker News, and few readers noticed. Critics pointed out its
failures: it would confidently answer nonsense questions with nonsense, make up
facts, and fail at simple reasoning. Both camps were right. GPT-3 was strange:
superhuman at some things and baffling at others.

## 3. The open-source response

GPT-3's weights were closed. A group of independent researchers decided that
shouldn't be the end of it.

**EleutherAI** started in July 2020 as a Discord server. Its founders, including
**Connor Leahy**, **Sid Black**, and **Leo Gao**, set out to replicate GPT-3 in
the open. Their first major contribution was **The Pile** (December 2020), an
825 GB open dataset assembled from 22 sources, including academic papers, code,
books, and web text.

They released **GPT-Neo** (2021), then **GPT-J-6B** (June 2021, mainly the work
of **Ben Wang** and **Aran Komatsuzaki**), and then **GPT-NeoX-20B** (February
2022). These were smaller than GPT-3 but freely downloadable, and they gave
researchers outside the big labs real models to study. GPT-J's architecture
included something new that's directly relevant to you.

## 4. RoPE

In early 2021, a researcher named **Jianlin Su**, working at the Chinese company
Zhuiyi Technology in Shenzhen, was thinking about the position encoding problem.
He wrote up his ideas first on his Chinese-language blog, *Scientific Spaces*
(kexue.fm), and then, with co-authors **Yu Lu**, **Shengfeng Pan**, **Ahmed
Murtadha**, **Bo Wen**, and **Yunfeng Liu**, in an April 2021 arXiv paper:
***"RoFormer: Enhanced Transformer with Rotary Position Embedding."***

### The problem

The original Transformer **added** a sinusoidal position vector to each token's
embedding at the input. That worked, but it mixed position and content
information together in ways the model had to untangle, and it encoded
**absolute** positions ("I am token 57") while what usually matters in language
is **relative** position ("that word was 3 tokens before me"). Learned absolute
positions (used by GPT-2 and GPT-3) had the same problem, plus they couldn't
handle positions beyond the training context at all. Various relative position
schemes existed, but they were complicated and often incompatible with efficient
attention implementations.

Su asked a precise question: is there a way to encode position into the query
and key vectors such that their **dot product depends only on the content and
the relative distance** between them?

### The answer: rotation

Su's answer used rotation. Take a query vector and split its dimensions into
pairs. Treat each pair as a point in 2D (or, equivalently, as a complex number).
For a token at position *m*, **rotate** each pair by an angle *m·θᵢ*, where θᵢ is
a different frequency for each pair:

```
θᵢ = 10000^(-2i/d)        # i = 0, 1, ..., d/2 - 1

[q'₂ᵢ  ]   [cos(m·θᵢ)  -sin(m·θᵢ)] [q₂ᵢ  ]
[q'₂ᵢ₊₁] = [sin(m·θᵢ)   cos(m·θᵢ)] [q₂ᵢ₊₁]
```

Do the same to the key at position *n*, rotating by *n·θᵢ*.

Now here's the key property. When you take the dot product of a rotated query
and a rotated key, the rotations combine: rotating one by *m·θ* and the other by
*n·θ* has the same effect on their dot product as rotating by the **difference**,
*(m − n)·θ*. The absolute positions cancel out. The attention score depends only
on the content of the two vectors and **how far apart they are**.

```
⟨ R(mθ)q , R(nθ)k ⟩ = ⟨ q , R((n−m)θ) k ⟩
```

The frequencies come straight from the original Transformer's sinusoids, the
same `10000` base. The early dimension pairs rotate fast, so they're sensitive
to small position differences. The later pairs rotate slowly, so they
distinguish positions far apart. It's like the hands of a clock: the second
hand tells you about seconds, the hour hand about hours, and together they give
you a precise time.

RoPE had several nice properties:

- It's **relative** by construction.
- It touches **only Q and K**, not V and not the residual stream, so position
  information doesn't pollute the token's content representation.
- It's applied inside each attention layer, so every layer gets fresh position
  information.
- It has **no learned parameters**.
- It plays well with efficient attention kernels and with the KV cache.
- Attention between distant tokens tends to decay naturally.

GPT-J adopted it immediately. Then Google's **PaLM** (2022). Then Meta's
**LLaMA** (2023), and through LLaMA, nearly every open model that followed. A
blog post by a researcher at a mid-sized Chinese AI company became the position
encoding for most of the world's language models.

## 5. Code, images, and other signs

**Codex and Copilot.** In mid-2021, OpenAI released **Codex**, a GPT-3 variant
fine-tuned on public code from GitHub. With GitHub (owned by Microsoft), it
launched **GitHub Copilot** as a technical preview in June 2021: an editor
plugin that suggested whole lines and functions as you typed. It was the first
LLM product that millions of professionals used daily. The Codex paper also
introduced **HumanEval**, a benchmark of programming problems scored by whether
the generated code passed unit tests.

**DALL-E and CLIP.** In January 2021 OpenAI announced **DALL-E**, which generated
images from text descriptions using a transformer, and **CLIP**, which learned
to match images with text by training on 400 million image-caption pairs from
the web. A year later, diffusion models took over image generation: **DALL-E 2**
(April 2022), **Midjourney** (2022), and the open-source **Stable Diffusion**
(August 2022), which anyone could run on a gaming GPU.

**Anthropic.** In 2021, a group of senior OpenAI researchers, including **Dario
Amodei**, **Daniela Amodei**, **Tom Brown**, **Jared Kaplan**, and **Sam
McCandlish**, left to found **Anthropic**, focused on AI safety research and on
building safe, steerable AI systems.

**Mixture of experts.** Google's **GShard** (2020) and **Switch Transformer**
(January 2021) scaled to over a trillion parameters using **mixture of
experts** (MoE): instead of one MLP per layer, there are many "expert" MLPs, and
a small router sends each token to just one or two of them. The total number of
parameters is huge, but each token only uses a fraction of them, so compute per
token stays manageable. MoE would become very important for inference in
Chapter 10.

## 6. The scaling race

Through 2021 and early 2022, the large labs pushed scale:

- **Gopher** (DeepMind, December 2021): 280 billion parameters.
- **Megatron-Turing NLG** (Microsoft and NVIDIA, October 2021): 530 billion.
- **PaLM** (Google, April 2022): **540 billion** parameters, trained on 6,144
  TPU v4 chips. PaLM showed striking abilities in reasoning and explaining jokes,
  and used SwiGLU, RoPE, and multi-query attention.
- **OPT-175B** (Meta, May 2022): a GPT-3-sized model whose weights Meta released
  to researchers, along with a candid logbook of the many training failures and
  restarts it took to train it.
- **BLOOM** (BigScience, July 2022): 176 billion parameters, trained by an
  international collaboration of over a thousand researchers coordinated by
  Hugging Face, on a French public supercomputer, with an emphasis on
  multilinguality and openness.

Researchers also started documenting **emergent abilities** (a 2022 paper by
**Jason Wei** and colleagues): capabilities that were near random in smaller
models and then appeared fairly suddenly above some scale, like multi-step
arithmetic or certain reasoning tasks. Whether these abilities were truly
"emergent," or whether the sudden jumps were partly an artifact of how they were
measured, became a lively debate. A 2023 paper argued that with smoother
metrics, many abilities improved gradually. Either way, bigger models could
reliably do things smaller ones couldn't.

### Chain of thought

In January 2022, Jason Wei and colleagues at Google published ***"Chain-of-
Thought Prompting Elicits Reasoning in Large Language Models."*** Instead of
showing the model examples of question → answer, show it examples of question →
**step-by-step reasoning** → answer. Large models would then produce their own
reasoning steps for new questions, and their accuracy on math and logic problems
jumped.

A few months later, **Takeshi Kojima** and colleagues found you didn't even need
examples: just adding **"Let's think step by step"** to the prompt improved
reasoning substantially in large models.

The implication was strange and important. The model could "think" better if it
was allowed to write its thinking down as tokens. More generated tokens meant
more computation spent on the problem. That idea, spending more **inference
compute** to get better answers, would become a central theme of AI by 2024,
and a central challenge for inference engines.

## 7. Chinchilla: everyone was training wrong

In March 2022, a DeepMind team led by **Jordan Hoffmann**, **Sebastian
Borgeaud**, and **Arthur Mensch** published ***"Training Compute-Optimal Large
Language Models."***

They revisited Kaplan's scaling laws more carefully, training over 400 models
and, importantly, adjusting the learning rate schedule to match each training
run's length. Their conclusion contradicted the earlier paper: for a given
compute budget, model size and training data should be scaled **in equal
proportion**. Their rule of thumb works out to about **20 training tokens per
parameter**.

By that rule, GPT-3 (175B parameters, 300B tokens, under 2 tokens per parameter)
and Gopher (280B, 300B tokens) were badly **undertrained**. They were too big
for the amount of data they'd seen.

To prove it, DeepMind trained **Chinchilla**: **70 billion** parameters on **1.4
trillion** tokens, using the same compute as Gopher. Chinchilla, at a quarter of
the size, outperformed Gopher, GPT-3, and Megatron-Turing NLG across a wide range
of benchmarks.

This was a huge deal for inference. A model with a quarter of the parameters
costs roughly a quarter as much to run, per token, forever. Chinchilla
showed you could get a better model that was *cheaper to serve*.

The industry then went even further. If inference is the dominant long-term cost
(and for a popular model, the cost of serving it to millions of users dwarfs the
cost of training it), it makes sense to train a **smaller** model on **far more**
data than "compute-optimal." You spend more on training once, and save on
inference every day after. LLaMA (2023) took exactly this approach, and modern
small models are routinely trained on hundreds or thousands of tokens per
parameter. (Arthur Mensch went on to co-found **Mistral AI** in Paris, which
built its business on efficient models.)

## 8. Teaching the model to help: RLHF

A raw pretrained language model isn't an assistant. It continues text. Ask it
"What is the capital of France?" and it might answer, or it might continue with
"What is the capital of Germany? What is the capital of Spain?" as if writing a
quiz, because that's a plausible continuation. It can be rude, make things up,
or produce harmful content, because the internet contains all of those.

The fix had been developing for years. In 2017 **Paul Christiano** (then at
OpenAI), **Jan Leike** (at DeepMind), and colleagues published *"Deep
Reinforcement Learning from Human Preferences,"* showing that an agent could
learn complex behaviors (like a simulated robot doing a backflip) from humans
simply comparing pairs of video clips and saying which was better. In 2020
OpenAI applied the idea to language, using human comparisons to train models to
write better summaries.

In January 2022 OpenAI announced **InstructGPT** (paper by **Long Ouyang** and
colleagues, published that March). The recipe, now called **RLHF**
(reinforcement learning from human feedback), had three steps:

1. **Supervised fine-tuning (SFT):** Hire people to write good responses to
   prompts. Fine-tune the pretrained model on these demonstrations.
2. **Reward model:** Have the model generate several responses to each prompt,
   and have people rank them. Train a separate model to predict which response
   humans would prefer. This is the **reward model**.
3. **Reinforcement learning:** Fine-tune the language model with an RL algorithm
   (**PPO**) to produce responses the reward model scores highly, with a penalty
   to keep it from drifting too far from the original model.

The result was dramatic. Human evaluators preferred outputs from a **1.3 billion
parameter** InstructGPT model over outputs from the **175 billion parameter**
GPT-3. The bigger model knew more, but the smaller one actually tried to do what
you asked. InstructGPT models were also less likely to make up facts and less
toxic, though far from perfect.

This is Turing's "child machine" from 1950: rather than programming the behavior
directly, educate the machine with rewards and punishments. Pretraining gave the
model its knowledge. RLHF gave it its manners.

Anthropic, around the same time, published work on training helpful and harmless
assistants with RLHF, and in December 2022 introduced **Constitutional AI**,
which used a set of written principles and AI feedback to reduce the amount of
human labeling needed.

## 9. November 30, 2022

OpenAI had a model in the **GPT-3.5** series, fine-tuned with RLHF for dialogue.
There were internal debates about whether it was ready, and the team expected
modest interest. They decided to release it as a free **"research preview"** to
gather feedback.

On **November 30, 2022**, OpenAI launched **ChatGPT**.

It reached a reported **one million users in five days**. By January 2023,
analysts estimated it had reached **100 million monthly users**, which would
have made it the fastest-growing consumer application in history at that point.

The technology wasn't new to researchers. GPT-3 had been available through an
API for two and a half years, and InstructGPT for most of a year. What was new
was the **interface**: a simple chat box, free, that anyone could use, with a
model tuned to be helpful in conversation. People used it to write emails, debug
code, explain concepts, plan trips, write poems, and do homework. Teachers
panicked. Google declared an internal "code red." Microsoft invested about $10
billion more in OpenAI in January 2023.

### The inference problem arrives

And suddenly, there was an engineering problem that the world hadn't really had
before. ChatGPT ran on a model with tens or hundreds of billions of parameters.
Every user message required generating hundreds of tokens, one at a time, each
token requiring a full pass through the model. Millions of people were sending
messages simultaneously.

OpenAI's servers struggled. "ChatGPT is at capacity right now" became a familiar
message. GPU supplies ran short. The cost of serving the model was reportedly
enormous; Sam Altman tweeted in December 2022 that the compute costs were
"eye-watering."

Training a big model is a one-time cost, paid by a lab. **Serving** a big model
is an ongoing cost, paid for every token, for every user, every day. When a
model has a hundred million users, the inference bill dwarfs the training bill.

The race to make inference faster and cheaper, the race that inference engines
like vLLM and the one you're building are part of, had begun in earnest.

---

## Forge Connection

**Implementing RoPE, precisely.** Here's the core of rotary embedding as most
inference engines implement it, in the "split halves" convention used by
Hugging Face's Llama code:

```python
def rope_freqs(head_dim, max_pos, base=10000.0):
    # θ_i = base^(-2i/d) for i in [0, d/2)
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(max_pos).float()
    angles = torch.outer(pos, inv_freq)            # [max_pos, head_dim/2]
    return angles.cos(), angles.sin()

def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(x, cos, sin, positions):
    # x: [seq, n_heads, head_dim]; positions: absolute positions of these tokens
    c = torch.cat([cos[positions], cos[positions]], dim=-1)[:, None, :]
    s = torch.cat([sin[positions], sin[positions]], dim=-1)[:, None, :]
    return x * c + rotate_half(x) * s
```

Three things to get right:

1. **Positions during decode.** The new token's position is the number of tokens
   already in the cache, not 0. If you pass `positions=[0]` during every decode
   step, every token thinks it's the first one, and the output falls apart after
   the first generated token.
2. **Pairing convention.** The original RoFormer paper and some codebases pair
   adjacent dimensions (0,1), (2,3), and so on. Hugging Face Llama pairs dimension
   *i* with *i + d/2* (the `rotate_half` above). The checkpoint's Q and K
   weights are permuted to match whichever convention it was converted for. Use
   the wrong one and the model runs without errors but produces worse or broken
   text.
3. **`rope_theta`.** The base isn't always 10,000. Llama 3 uses **500,000**,
   which slows down every rotation to help with longer contexts, and some models
   add extra scaling (Chapter 10). Read it from the config.

**Few-shot prompting is just a long prefill.** In-context learning requires no
special engine support. The examples are tokens in the prompt, processed in
prefill and stored in the KV cache. But it makes prompts long, and long prompts
make **prefill** cost and **KV cache size** matter. It also means many requests
share the same long prefix (the same system prompt or the same examples), which
motivates prefix caching (Chapter 9).

**Chain of thought means more decode steps.** "Let's think step by step" trades
answer quality for output length. Every reasoning token is a full forward pass
in decode. When models started reasoning at length, the share of inference time
spent in decode grew, and decode speed became even more important.

**Chinchilla made your model small enough to run.** The reason a 7B or 8B model
in forge can be genuinely useful is that it was trained on trillions of tokens,
far past the "compute-optimal" point. Labs deliberately overtrained small models
because inference cost matters more than training cost. You're running a model
that was shaped by the same economics you're working on.

---

*Next: Chapter 8 — The Inference Problem (2022–2023). Why generating text is
bottlenecked by memory, not math. How FlashAttention rethought attention around
the GPU's memory hierarchy, how a Korean team invented continuous batching, and
how a leaked model and one programmer's C++ code put LLMs on laptops.*

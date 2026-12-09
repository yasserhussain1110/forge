# Piece 10 — Manners

> *A raw language model is a brilliant, unfocused text predictor. The piece that
> turned it into an assistant came from game-playing programs, and the moment it
> worked, the world ran out of GPUs.*

## The piece

Ask a raw pretrained model "What is the capital of France?" and it might answer, or it might
continue "What is the capital of Germany? What is the capital of Spain?" like a quiz, because
that's a plausible continuation of internet text. It might be rude or make things up, because the
internet contains that too. It has knowledge but not **manners**: it doesn't know its job is to
help the person in front of it.

This piece is the last stage of training: **instruction tuning** and **reinforcement learning from
human feedback (RLHF)**. In the engine it's nearly invisible, showing up only in the **chat
template** and the **end-of-turn token**. But it created the demand that the whole engine half of
the puzzle exists to meet.

## The child machine

Near the end of his 1950 paper, Alan Turing (Piece 1) suggested that instead of programming an adult
mind, we build a child's mind and **educate** it with rewards and punishments. For decades the
mainstream wrote rules instead (Piece 2). A smaller community spent forty years building the tools to
finish Turing's thought.

## Learning from reward

In the 1980s **Richard Sutton** and **Andrew Barto** developed modern **reinforcement learning**: an
agent acts, receives rewards, and learns to maximize future reward, with no labeled right answers.
Sutton's **temporal-difference learning** (1988) and **Chris Watkins**'s **Q-learning** (1989) became its
foundations, and their 1998 textbook became the field's bible. They received the 2024 Turing Award.

In 1992 **Gerald Tesauro** at IBM had a neural network play backgammon **against itself** with TD
learning, given nothing but the rules. **TD-Gammon** reached the level of top human players and even
changed how experts played certain openings. (Arthur Samuel's checkers program, Piece 2, had played
itself decades earlier.)

**DeepMind**, founded in London in 2010 by **Demis Hassabis**, **Shane Legg**, and **Mustafa Suleyman**,
combined Q-learning with deep networks: its **DQN** (2013, in *Nature* 2015) learned dozens of Atari games
from raw pixels and the score.

Then came Go, with around 10¹⁷⁰ possible positions and no easy way to judge who's winning. Experts
expected a computer champion to be a decade away. DeepMind's **AlphaGo**, led by **David Silver** and **Aja
Huang**, combined a **policy network** trained first on human expert games and then improved by **self-play**,
a **value network** that judged positions, and **Monte Carlo tree search**. In March 2016 it beat **Lee
Sedol** 4–1 in Seoul, watched by an estimated 200 million people. In Game 2, its **move 37** looked like a
mistake to commentators; AlphaGo's own policy network estimated a human would play it about one time in ten
thousand, and it helped win. In Game 4, Lee Sedol's **move 78** confused AlphaGo and won him the only human
victory against it. Its successors, **AlphaGo Zero** and **AlphaZero**, learned from self-play alone and grew
even stronger.

The lesson for our puzzle: **pretrain on human examples, then improve with reward**. It was exactly the
recipe language models needed.

## Learning what people prefer

Language has no score. What's the reward for being helpful?

In 2017 **Paul Christiano**, **Jan Leike**, and colleagues showed an agent could learn complex behavior,
like a simulated robot's backflip, from humans merely **comparing** pairs of clips. You don't have to write a
reward function; you can **learn** one from judgments. In 2020 OpenAI used human comparisons to train better
summarizers.

In early 2022 OpenAI published **InstructGPT** (Long Ouyang and colleagues), the recipe now called **RLHF**:

1. **Supervised fine-tuning:** people write good responses; fine-tune on them.
2. **Reward model:** people rank several model responses per prompt; train a model to predict their
   preferences.
3. **Reinforcement learning (PPO):** fine-tune the language model to score highly, with a penalty for drifting
   too far from the original.

Evaluators preferred a **1.3B** InstructGPT over the **175B** GPT-3. The bigger model knew more; the smaller
one tried to do what you asked. Pretraining gave the model its knowledge; RLHF gave it its manners. That's
Turing's child machine. Anthropic published related work on helpful and harmless assistants and, in December
2022, **Constitutional AI**, using written principles and AI feedback to reduce human labeling.

## November 30, 2022

OpenAI had a GPT-3.5 model tuned with RLHF for dialogue. Expecting modest interest, it released it as a free
"research preview" on **November 30, 2022**: **ChatGPT**. It reportedly reached **a million users in five
days** and an estimated **100 million monthly users** by January 2023, then the fastest growth of any consumer
app.

None of the technology was new to researchers. The **interface** was: a free chat box, a model tuned to help.
It was Turing's imitation game, played for real by a hundred million people. Google declared a "code red";
Microsoft invested about $10 billion more in OpenAI.

### The emergency

Every message meant generating hundreds of tokens, **one at a time**, each a full pass through a model with
tens or hundreds of billions of parameters, for millions of people at once. "ChatGPT is at capacity right now"
became a familiar sight. GPUs ran short. Sam Altman called the compute costs "eye-watering."

The shift, in one sentence: **training** is a one-time cost; **serving** is paid for every token, for every user,
every day. With a hundred million users, the inference bill dwarfs the training bill. Every piece so far built the
model. Every piece from here runs it.

## Where this piece fits

Manners is the hinge between the two halves of the puzzle: the last step of making the model and the first cause
of the engine. Inside the engine it appears as the **chat template**, the **stop tokens**, and the **system
prompt** that millions of requests share (a prime target for prefix caching, Piece 14). It also shapes the traffic:
many concurrent conversations, each wanting the first word fast and the rest smooth. That's the scheduler's job
(Piece 13).

---

## Forge Connection

```python
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
```

Forgetting `add_generation_prompt` makes the model continue the *user's* message. Use the defaults in
`generation_config.json`. Track **TTFT** (time to first token: queueing plus prefill), **TPOT** (time per output
token: decode), and total **tokens per second**; every engine piece trades among them. The reward model isn't in
your engine; RLHF only changed the weights.

## Worked Example: what the model actually sees

Here's our request as the model sees it, after a Llama-3-style chat template:

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

Explain RoPE like I'm five.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

Everything here is just tokens. `<|start_header_id|>`, `<|eot_id|>`, and the rest are special tokens, each a single ID, that the model
saw thousands of times during instruction tuning. The final assistant header, with nothing after it, is the cue: *now it's your turn*.

**Without the template.** Feed the raw text "Explain RoPE like I'm five." to the same model, and it doesn't know whose turn it is. It
might continue the user's sentence ("Explain RoPE like I'm five. Then explain ALiBi like I'm ten."), or produce an answer in an odd style,
because it's reading a format unlike anything in its fine-tuning.

**The base model, for contrast.** A pretrained model without RLHF, given the same templated text, has never seen these special tokens used
this way. It may treat them as noise and continue with something like a forum post. Instruction tuning is what taught the tokens their
meaning.

**How it stops.** The model answers, and when it's done, its highest-probability next token becomes `<|eot_id|>`. The engine sees a stop
token and ends the request. If the engine only knew about `<|end_of_text|>`, it would keep sampling, and the model would generate a new
`<|start_header_id|>user<|end_header_id|>` and start writing the *user's* next message. That bug is surprisingly common.

**Why the system prompt matters to the engine.** The first ~30 tokens here, the begin-of-text token and system prompt, are identical
for millions of requests. With prefix caching (Piece 14), their keys and values are computed once and reused. At 128 KB per token for an
8B model, that's about 4 MB of cache shared instead of duplicated per request, plus the prefill work saved. For long system prompts (some
are thousands of tokens), the savings dominate.

**The reward model, in one line.** During RLHF, a reward model scored candidate answers to prompts like this. One that began "Imagine
every word is holding a little clock..." scored higher than one that began "RoPE (Su et al., 2021) applies a rotation matrix R_θ,m...",
because human raters preferred it *for a five-year-old*. That preference is baked into the weights you load. Nothing else from RLHF
survives into the engine.

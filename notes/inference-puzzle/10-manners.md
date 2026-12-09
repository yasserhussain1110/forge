# Piece 10 — Manners

> *A raw language model is a brilliant, unfocused text predictor. The piece that
> turns it into an assistant came from game-playing programs, and the moment it
> worked, the world ran out of GPUs.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [■] 6 Memory    [■] 7 Attention  [■] 8 Position
 [■] 9 Scale      [■] 10 Manners  [ ] 11 The Wall  [ ] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

Ask a raw pretrained model "What is the capital of France?" and it might answer. Or it
might continue with "What is the capital of Germany? What is the capital of Spain?" as
if writing a quiz, because that's a plausible continuation of text on the internet. It
might be rude, or make things up, or produce something harmful, because the internet
contains all of those. It has knowledge (Pieces 2, 3, 9). It doesn't have **manners**:
it doesn't know that its job is to be helpful to the person in front of it.

This piece is the final stage of training: **instruction tuning** and **reinforcement
learning from human feedback (RLHF)**. In the engine, it's invisible except in two
places: the **chat template** that formats conversations, and the special tokens that
mark where the assistant's turn ends. But it's the piece that created the demand the rest
of the puzzle exists to meet.

## The child machine

In 1950 Alan Turing (Piece 1) proposed, near the end of his paper on the imitation game,
that instead of programming an adult mind directly, we should build something like a
child's mind and then **educate** it, with rewards and punishments. A machine that learns
from experience might reach intelligence more easily than one whose every rule is written
by hand.

For decades this was the road not taken. The symbolists wrote the adult mind directly
(Piece 2). The idea of a machine learning from reward lived on in a smaller community,
which spent forty years building the tools that would eventually finish Turing's thought.

## Learning from reward

In the 1980s **Richard Sutton** and **Andrew Barto** developed the modern theory of
**reinforcement learning**: an agent takes actions in an environment, receives rewards, and
learns to choose actions that maximize future reward. There are no labeled right answers,
just consequences. Sutton's **temporal-difference (TD) learning** (1988) let an agent learn
from the difference between successive predictions of future reward, without waiting for
the final outcome. **Chris Watkins**'s **Q-learning** (1989) learned the value of each action
in each situation. Sutton and Barto's textbook, *Reinforcement Learning: An Introduction*
(1998), became the field's bible. They received the 2024 Turing Award for this work.

### A backgammon program teaches itself

In 1992 **Gerald Tesauro** at IBM combined a neural network with TD learning and had it play
backgammon **against itself**. Beyond the rules, it was given no expert knowledge. **TD-Gammon**
reached the level of top human players, and even changed how experts played certain opening
moves. It was the first great self-play success for a neural network, and the direct ancestor
of the systems that follow. (Arthur Samuel's checkers program, Piece 2, had played itself
decades earlier; TD-Gammon showed what self-play could do with a neural network.)

### A London startup and a game of Go

**DeepMind** was founded in London in 2010 by **Demis Hassabis** (a former chess prodigy, video
game designer, and neuroscientist), **Shane Legg**, and **Mustafa Suleyman**, with the explicit
mission of building general intelligence. In 2013 it posted a paper showing a single network,
the **Deep Q-Network (DQN)**, that learned to play Atari games directly from screen pixels and
the score: Watkins's Q-learning plus a deep CNN plus a few stabilizing tricks. The full version,
in *Nature* in 2015, played 49 games, at human level on many. Google bought DeepMind shortly
after the first version appeared (Piece 4).

Go was the grand challenge. The board is 19×19, the number of possible positions is around
10¹⁷⁰, far more than atoms in the observable universe, and it's notoriously hard to judge who's
winning from a position. Deep Blue's brute force (Piece 4) was hopeless. As late as 2014, many
experts predicted a computer wouldn't beat a top professional for another decade.

DeepMind's **AlphaGo**, led by **David Silver** and **Aja Huang**, combined a **policy network**
(a deep CNN trained first on millions of moves from human expert games, then improved by
**self-play** reinforcement learning) to suggest moves, a **value network** to estimate who
would win from any position, and **Monte Carlo tree search** to look ahead, guided by both. It's
a beautiful synthesis of the puzzle so far: learned weights, deep networks, GPUs, search, and
reward.

In October 2015 it beat the European champion **Fan Hui** 5–0, the first program to beat a
professional at full-board Go without a handicap. In March 2016 it played **Lee Sedol**, one of
the strongest players of the previous decade, in Seoul. The match was broadcast live and watched
by an estimated 200 million people. AlphaGo won 4–1.

The most famous moment came in Game 2. On **move 37**, AlphaGo placed a stone on the fifth line
in a position where conventional wisdom said no strong player would. Commentators thought it was
a mistake. AlphaGo's own policy network, trained on human games, estimated that a human would
play it about one time in ten thousand. It turned out to be brilliant and helped win the game.
Lee Sedol left the room for some time after it was played. In Game 4, Lee Sedol found his own
extraordinary move, **move 78**, which confused AlphaGo and won him the game, the only game a
human ever won against the AlphaGo line.

AlphaGo showed a learned system producing genuinely **novel**, creative-looking strategies
humans hadn't found. Its successors, **AlphaGo Zero** (2017) and **AlphaZero**, learned from
**self-play alone**, with no human games at all, and became even stronger. In Asia especially,
AlphaGo's victory had a public impact something like Sputnik's, setting off waves of government
and corporate investment in AI.

The lesson for our puzzle: **pretraining on human examples, then improving with reward**,
worked better than either alone. It was exactly the recipe language models needed.

## Learning what people prefer

But language has no score. There's no rule that says one answer is correct and another wins the
game. What's the reward for being helpful?

In 2017 **Paul Christiano** (then at OpenAI), **Jan Leike** (at DeepMind), and colleagues
published *"Deep Reinforcement Learning from Human Preferences."* They showed that an agent
could learn complex behavior, like a simulated robot doing a backflip, from humans simply
**comparing** pairs of short video clips and saying which looked better. You don't need to
write down a reward function. You can **learn** one from human judgments, then optimize it. In
2020 OpenAI applied the idea to language, using human comparisons to train models to write
better summaries.

### InstructGPT

In January 2022 OpenAI announced **InstructGPT** (paper by **Long Ouyang** and colleagues,
published that March). The recipe, now called **RLHF**, had three steps:

1. **Supervised fine-tuning (SFT).** Hire people to write good responses to a range of prompts.
   Fine-tune the pretrained model on these demonstrations.
2. **Reward model.** Have the model generate several responses per prompt, and have people
   **rank** them. Train a separate model to predict which response humans would prefer.
3. **Reinforcement learning.** Fine-tune the language model with an RL algorithm (**PPO**) to
   produce responses the reward model scores highly, with a penalty for drifting too far from the
   original model.

The result was striking. Human evaluators preferred outputs from a **1.3 billion parameter**
InstructGPT model over outputs from the **175 billion parameter** GPT-3. The bigger model knew
more, but the smaller one actually tried to do what you asked. InstructGPT was also less likely
to make things up and less toxic, though far from perfect.

That's Turing's child machine. **Pretraining** gave the model its knowledge, the way a child
absorbs language and the world. **RLHF** gave it its manners, the way a child is taught what's
helpful and what isn't, by approval and disapproval.

Anthropic, around the same time, published work on training helpful and harmless assistants with
RLHF, and in December 2022 introduced **Constitutional AI**, using a written set of principles
and AI-generated feedback to reduce the amount of human labeling needed.

## November 30, 2022

OpenAI had a model in the **GPT-3.5** series, fine-tuned with RLHF for dialogue. There were
internal debates about whether it was ready, and the team expected modest interest. They
decided to release it as a free **"research preview"** to gather feedback.

On **November 30, 2022**, OpenAI launched **ChatGPT**.

It reached a reported **one million users in five days**. By January 2023 analysts estimated it
had **100 million monthly users**, which would have made it the fastest-growing consumer
application in history at that point.

None of the technology was new to researchers. GPT-3 had been available through an API for two
and a half years, InstructGPT for most of a year. What was new was the **interface**: a free chat
box anyone could use, with a model tuned to be helpful in conversation. It was Turing's imitation
game, played for real by a hundred million people. They used it to write emails, debug code,
explain concepts, plan trips, write poems, do homework. Teachers panicked. Google declared an
internal "code red." Microsoft invested about $10 billion more in OpenAI in January 2023.

### The emergency

And suddenly there was an engineering problem the world hadn't really had before.

ChatGPT ran on a model with tens or hundreds of billions of parameters. Every user message
required generating hundreds of tokens, **one at a time**, each a full pass through the model
(Piece 1's loop). Millions of people were sending messages at once.

OpenAI's servers struggled. "ChatGPT is at capacity right now" became a familiar message. GPUs
ran short. The cost of serving was reportedly enormous; Sam Altman tweeted in December 2022 that
the compute costs were "eye-watering."

Here's the shift, in one sentence: **training** a big model is a one-time cost, paid by a lab;
**serving** it is an ongoing cost, paid for every token, for every user, every day. With a hundred
million users, the inference bill dwarfs the training bill.

Every piece so far has been about building the model. Every piece from here on is about running
it. The second half of the puzzle, the engine, was mostly assembled in the three years after this
launch, by people racing to make Shannon's loop cheap enough for everyone.

## Where this piece fits

Manners is the piece that connects the model half of the puzzle to the engine half. It's the
last step of making the model and the first cause of the engine.

Inside the engine, it shows up in small, important places:

- the **chat template** (Piece 1), which must exactly match the format used in instruction tuning,
- the **stop tokens** that mark the end of the assistant's turn,
- the **system prompt** that every request starts with, which, because it's shared by millions
  of requests, becomes a prime target for prefix caching (Piece 14),
- and the shape of traffic itself: many concurrent, interactive conversations, each expecting the
  first word quickly and the rest smoothly. That's what the scheduler (Piece 13) has to deliver.

---

## Forge Connection

**Use the model's own chat template.** Instruction-tuned checkpoints ship a template (usually a
Jinja string in `tokenizer_config.json`). Render it exactly, including the trailing "assistant
header" that tells the model it's its turn:

```python
prompt = tokenizer.apply_chat_template(
    [{"role": "system", "content": "You are a helpful assistant."},
     {"role": "user", "content": "Explain RoPE like I'm five."}],
    tokenize=False,
    add_generation_prompt=True,   # appends the assistant header
)
```

Forgetting `add_generation_prompt` is a classic bug: the model may continue the *user's* message
instead of answering it.

**Respect the model's generation defaults.** `generation_config.json` often specifies the
temperature, top-p, and stop tokens the model was tuned to work well with. Use them as defaults.

**Measure what users feel.** Chat traffic made two latency numbers standard, and you should track
both from day one:

- **TTFT** (time to first token): how long until the first word appears. Dominated by queueing and
  prefill.
- **TPOT** (time per output token) or **ITL** (inter-token latency): how fast the rest streams.
  Dominated by decode.

And one throughput number: total generated **tokens per second** across all requests. Every engine
piece in the rest of this book trades among these three.

**The reward model isn't in your engine.** RLHF changed the weights; it left no extra component
behind. The model you serve is just a transformer. (Some systems do run reward or verifier models at
inference time, to choose among multiple samples, which matters in Piece 16.)

---

*Next: Piece 11 — The Wall. Why generating one token at a time wastes most of a GPU, why the KV
cache, not the weights, decides how many people you can serve, and how a leaked model and one
programmer's C++ put large language models on laptops.*

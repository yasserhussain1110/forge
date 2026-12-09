# Piece 1 — The Loop

> *The oldest piece is a loop with three steps: predict, append, repeat.
> Everything else in this book exists to run it better.*

## The piece

```python
tokens = tokenize(prompt)
while True:
    probs = model(tokens)        # a probability for every possible next token
    nxt = sample(probs)          # pick one
    if nxt == END: break
    tokens.append(nxt)
```

A language model doesn't plan an answer and write it out. It asks one question, over and
over: *given everything so far, what comes next?*

## Shannon's fake English

In 1913 the mathematician **Andrey Markov** counted vowels and consonants in Pushkin's
*Eugene Onegin* and showed that each letter's probability depended on the one before. That
was the seed: language is a sequence, and what comes next depends on what came before.

In 1948 **Claude Shannon** at Bell Labs (an engineer who rode a unicycle through the halls
and whose master's thesis had founded digital circuit design) published *"A Mathematical
Theory of Communication,"* inventing information theory and the **bit**. Inside it was a
small experiment. Shannon generated fake English with better and better statistical models:
random letters, then letters with English frequencies, then letters chosen based on the
previous one or two, then whole words chosen based on the previous word. The word-level text
read like a fever-dream business memo, locally sensible and globally meaningless.

He had built **n-gram language models** and used them to generate text by predicting the next
token and appending it. That's our loop, run by hand in 1948.

In 1951 he went further, asking people to guess the next letter of a text. They were very
good at it, and from their guesses Shannon estimated English carries only about **one bit per
letter**. The deep point: people guessed well because they **understood** what they were
reading. Prediction and understanding are entangled. The **cross-entropy** loss every modern
model is trained on is Shannon's measure of surprise. And every piece of this puzzle hangs from
one idea: a model trained only to predict, if it gets good enough, has to learn whatever helps it
predict.

## Turing's test, and ELIZA's trick

In 1950 **Alan Turing**, who had defined the theoretical computer and helped break Enigma,
proposed the **imitation game**: if a judge chatting by text can't tell a machine from a person,
on what grounds do we deny the machine intelligence? His test is almost exactly the interface of
a chat model. He predicted machines would play it convincingly by around 2000, and suggested
building a "child machine" and educating it (Piece 10). He died in 1954 at forty-one, after being
prosecuted for homosexuality; Britain apologized in 2009.

In 1964 **Joseph Weizenbaum** at MIT wrote **ELIZA**, a program imitating a psychotherapist with a
few hundred lines of keyword matching and canned templates. It understood nothing, yet people
confided in it; Weizenbaum's own secretary asked him to leave the room. Horrified, he spent his
career warning about the **ELIZA effect**: our habit of reading understanding into fluent text.
ELIZA didn't predict anything. It looked things up. The question this book circles is whether a
system that *predicts* well enough must have something more inside.

## Too many paths

The loop's quiet step is "pick one." With 32,000 tokens, there are 32,000¹⁰⁰ possible 100-token
answers. Early AI treated thinking as **search** through trees like this: the Logic Theorist
searched proofs; the robot **Shakey** (SRI, 1966–72) planned by search and gave us **A\*** and the
**STRIPS** planning language; Deep Blue later searched 200 million chess positions a second. They
kept hitting the **combinatorial explosion**.

A language model doesn't search the tree. It walks one path, and the cleverness lives in its
probabilities. Ways to walk it:

- **Greedy:** always the most likely token. Deterministic, good for testing, bland and loopy for
  writing.
- **Beam search:** keep the *k* best partial sequences. Good for translation, dull for chat.
- **Sampling** with **temperature** (sharpen or flatten the distribution), **top-k** (Fan, Lewis,
  and Dauphin, 2018), or **nucleus/top-p** (Holtzman and colleagues, 2019, who showed that human text
  is *not* the most probable text, so a good sampler must leave room for surprise).

The loop ends at a special **end-of-sequence** token, a length limit, or a stop string.

## What the loop can learn

Replace Shannon's counts with learning machines, and they begin to learn things on their own to
play the game better:

- **1990:** Jeffrey Elman's small recurrent network, predicting the next word, grouped nouns apart
  from verbs and animate from inanimate, untold.
- **2015:** Andrej Karpathy's char-rnn learned Shakespeare's format and C syntax from next-character
  prediction.
- **2017:** Alec Radford at OpenAI found a single **sentiment neuron** in a network trained only to
  predict Amazon reviews.
- **2019:** GPT-2 performed tasks it was never trained for, like summarizing after "TL;DR:".

Shannon showed understanding helps prediction. These showed the converse: **prediction, pushed hard
enough, produces something like understanding.**

## Where this piece fits

The loop is the frame. Pieces 2–10 improve the line `probs = model(tokens)`. Pieces 11–16 deal with
the loop's shape: each step depends on the last, so tokens come one at a time. That sequential
dependency, harmless for Shannon, is the main reason giant models are hard to serve.

---

## Forge Connection

```python
def sample(logits, temperature=1.0, top_p=1.0):
    if temperature == 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, dim=-1)
    p, idx = probs.sort(descending=True)
    keep = p.cumsum(-1) - p < top_p
    p = p * keep; p /= p.sum()
    return int(idx[torch.multinomial(p, 1)])
```

- **Test with greedy** (`temperature=0`) and compare token-for-token against a reference
  implementation. Sampling hides bugs.
- **Know all your stop tokens.** `eos_token_id` in `generation_config.json` is often a list (Llama 3
  Instruct uses both `<|end_of_text|>` and `<|eot_id|>`).
- **Perplexity is Shannon's entropy.** If your model's perplexity on ordinary text is much worse than
  the reference's, your forward pass is wrong.

## Worked Example: one step of the loop

Suppose the conversation so far ends with "...like I'm five.<assistant header>" and the model produces these scores
(logits) for a few candidate next tokens. The real vocabulary has 128,000 entries; we'll look at five.

| Token | Logit |
|---|---|
| " Imagine" | 6.0 |
| " Okay" | 5.2 |
| " Sure" | 5.0 |
| " RoPE" | 4.7 |
| " Banana" | 0.5 |

**Softmax.** Exponentiate each logit and divide by the sum. With these five alone, e⁶ ≈ 403, e⁵·² ≈ 181, e⁵ ≈ 148,
e⁴·⁷ ≈ 110, e⁰·⁵ ≈ 1.6. The sum is about 844, so the probabilities are roughly **0.48, 0.21, 0.18, 0.13, 0.002**.

**Greedy.** Pick " Imagine", the top token, every time. The same prompt always gives the same answer.

**Temperature 0.5.** Divide the logits by 0.5 first (12.0, 10.4, 10.0, 9.4, 1.0). The gaps double, so the distribution
sharpens: " Imagine" rises to about 0.71, and " Banana" all but disappears. Lower temperature means safer, more
predictable text.

**Temperature 1.5.** Divide by 1.5 (4.0, 3.47, 3.33, 3.13, 0.33). The gaps shrink and the distribution flattens:
" Imagine" falls to about 0.39, and the others rise. Higher temperature means more variety, and more risk.

**Top-p 0.9.** Sort by probability and keep tokens until their total reaches 0.9: " Imagine" (0.48), " Okay" (0.69),
" Sure" (0.87), " RoPE" (1.00). " RoPE" pushes the total past 0.9, so it's the last one kept. " Banana" is cut off
entirely, however unlucky the random draw. Then renormalize the kept four and sample.

**Append and repeat.** Suppose we sample " Imagine". The sequence grows by one token, and the model runs again to score
what follows " Imagine". The loop ends when the model's top choice is the end-of-turn token and the sampler picks it, or
when the answer reaches its length limit.

That's the whole loop, played out once. A 300-token answer is this table, recomputed 300 times, each time from a sequence
one token longer.

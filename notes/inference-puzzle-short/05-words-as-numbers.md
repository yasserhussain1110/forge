# Piece 5 — Words as Numbers

> *A model never sees a letter. Text goes in as integers, becomes vectors, and
> comes out as integers again. The doors at both ends of the engine hold some of
> the deepest ideas in the story.*

## The piece

```
text ──► [tokenizer] ──► token IDs ──► [embedding table] ──► vectors
                                                               │
                                                        (the transformer)
                                                               │
text ◄── [detokenizer] ◄── token ID ◄── [sampler] ◄── [LM head: vector → scores]
```

Four small pieces sit at the edges of the puzzle. A **tokenizer** chops text into pieces from a
fixed vocabulary. An **embedding table** turns each piece's ID into a vector. At the other end, the
**LM head** turns the final vector into a score for every vocabulary entry, and a **detokenizer**
turns the chosen ID back into text, streaming it to the user.

They look like plumbing. They're actually where the idea that meaning can be a point in space first
showed up.

## The curse of counting

For fifty years after Shannon, the standard way to predict the next word was the **n-gram**: count how
often each word follows each short sequence, and turn counts into probabilities. By the 2000s n-grams
ran on huge corpora and powered speech recognizers and translation systems (Piece 9).

They had a fatal flaw, which **Yoshua Bengio** called the **curse of dimensionality**. With 100,000
words there are 10¹⁵ possible three-word sequences; most never appear in any data. If the model saw "the
cat sat on the mat" but never "the dog sat on the rug," it had no idea the second was just as plausible.
To a count table, "cat" and "dog" are as different as "cat" and "carburetor." Every word is an island.

## Meaning as a location

In 2000 (published fully in 2003), Bengio and colleagues described ***"A Neural Probabilistic Language
Model,"*** a direct ancestor of every LLM:

1. Give every word a learned vector, an **embedding**, stored in a table.
2. To predict the next word, look up the previous words' embeddings and feed them to a small network.
3. Output a **softmax** over the whole vocabulary.
4. Train everything, the table included, with backprop.

Because "cat" and "dog" appear in similar contexts, they end up at nearby points. What the model learns
about one transfers to the other. Words stop being islands and become locations on a map.

That's the first and last step of your engine: look up each token in an embedding table; at the end,
multiply by an output matrix and take a softmax. Between them, Bengio had one small layer; a modern model
has dozens of transformer blocks. The bookends are the same.

The model was slow (a softmax over the whole vocabulary for every example took weeks on CPUs), and it beat
n-grams, but not by enough to replace them. The idea waited for GPUs.

Meanwhile, the 2006–2009 **Netflix Prize** showed the power of learned vectors in another field: many top
entries represented every user and movie as a vector and predicted ratings from their dot product. In 2010
**Tomáš Mikolov** showed recurrent neural language models could beat n-grams in speech recognition. Then he
went to Google.

## King − man + woman

In 2013 Mikolov and colleagues (including Kai Chen, Greg Corrado, Jeff Dean, and Ilya Sutskever) released
**word2vec**. It stripped Bengio's idea to the bone: a shallow model trained to predict a word from its
neighbors (**CBOW**) or the neighbors from a word (**skip-gram**), with **negative sampling** instead of a
full softmax. It trained on billions of words in hours.

The vectors were astonishing. Directions meant things:

```
king − man + woman      ≈ queen
Paris − France + Italy  ≈ Rome
walking − walk + swim   ≈ swimming
```

Nobody taught it gender, capitals, or tense. Structure emerged from predicting neighbors, just as the
linguist **J. R. Firth** had put it in 1957: *you shall know a word by the company it keeps.* It's the Piece
1 lesson in miniature. Stanford's **GloVe** (2014) followed, and "load pretrained word vectors" became step
one of nearly every NLP system.

But word2vec gave each word **one** vector, and "bank" in "river bank" isn't "bank" in "bank account." The
fix is **contextual** embeddings, which AllenAI's **ELMo** (2018) demonstrated and which a transformer
computes at every layer. In your engine, the embedding table only gives each token its starting point; each
layer moves it somewhere more specific.

## What is a word?

Early neural models used a fixed vocabulary of whole words and mapped everything else to an `<UNK>` token,
a disaster for names, typos, technical terms, and languages with many word forms. Characters handled
everything but made sequences several times longer, and length is expensive.

The answer came from data compression. In 1994 **Philip Gage** described **byte pair encoding** in *The C
Users Journal*: repeatedly replace the most common pair of adjacent bytes with a new symbol. In 2016 **Rico
Sennrich**, **Barry Haddow**, and **Alexandra Birch** used it to build vocabularies for neural translation:

1. Start with characters.
2. Merge the most frequent adjacent pair into a new token.
3. Repeat until the vocabulary reaches the size you want.

Common words become single tokens; rare words split into pieces ("un" + "believ" + "ably"). No more
`<UNK>`. Google's **wordpieces** (used in its 2016 neural translator and in BERT) and **SentencePiece**
(Kudo and Richardson, 2018) were close relatives.

**GPT-2** (2019) used **byte-level BPE**, starting from the 256 byte values so it could represent any string
at all, with a vocabulary of **50,257**. Llama 3 (2024) uses a tiktoken-based vocabulary of **128,256**,
which packs text into fewer tokens.

Tokenization explains odd behavior: models struggle to count letters in "strawberry" because they see
"str"+"aw"+"berry"; numbers chunk unpredictably; " hello" and "hello" differ. And, most important for an
engine: **one token can be part of a character.**

## Half a character

UTF-8 uses one byte for basic Latin letters and two to four for most others (é is 2, 世 is 3, 😀 is 4). A
byte-level tokenizer can split those bytes across tokens. Decode each token alone and stream it, and users
see `�` replacement characters even though the model did nothing wrong. Some tokenizers also decide leading
spaces based on context, so decoding a token in isolation can differ from decoding it in sequence.

So a **streaming detokenizer** decodes a small window of recent tokens together, compares it with the same
window minus the newest token, and emits only the **new, complete** text. If the result ends in an
incomplete character, it waits for the next token. Engines like TGI and vLLM do exactly this. When it's
right, nobody notices. When it's wrong, everyone sees `�`.

## The output end

After the last layer and a final norm, the engine multiplies the last token's vector by the **LM head**,
shape `[vocab_size, d_model]`, producing one **logit** per token. Bengio struggled with a softmax over
17,000 words; Llama 3 has 128,256, so for a small model the LM head is a noticeable share of each step.
Two consequences: during prefill compute logits only for the **last** position, and check whether the model
**ties** its LM head to the embedding table (then there may be no `lm_head.weight` in the checkpoint).

## Where this piece fits

These are the edge pieces, the straight-edged ones you find first. They fix the interface: inside, vectors of
size `d_model`; outside, text. The tokenizer decides the **length** of every sequence, and length drives cost
everywhere in the engine: the KV cache grows per token (Piece 11), attention grows with tokens (Piece 12), the
scheduler budgets in tokens (Piece 13). And Bengio's idea that meaning is a location is the key to the inside
of the model: a transformer moves each token's location, layer by layer, until the next token is easy to
predict.

---

## Forge Connection

```python
x = embed_tokens[token_ids]          # [seq] -> [seq, d_model]
logits = final_norm(h[-1]) @ lm_head.T

class StreamDetok:
    def __init__(self, tok): self.tok, self.ids, self.prefix, self.read = tok, [], 0, 0
    def push(self, t):
        self.ids.append(t)
        prev = self.tok.decode(self.ids[self.prefix:self.read])
        new  = self.tok.decode(self.ids[self.prefix:])
        if new.endswith("�"): return ""          # incomplete character: wait
        self.prefix, self.read = self.read, len(self.ids)
        return new[len(prev):]
```

Test the detokenizer on emoji and CJK text: the concatenation of everything it emits must equal
`tok.decode(all_ids)`. Watch for a **double BOS** token when both your code and the chat template add one.
And note the LM head's size: for an 8B model with a 128K vocabulary it's ~525M parameters, read on every
decode step.

## Worked Example: tokenizing, embedding, and streaming "café 世界"

**BPE in miniature.** Train BPE on a tiny corpus: "low low low lower lowest". Start with characters: l, o, w, e, r, s, t.
The most frequent adjacent pair is "l o" (in every word), so merge it into "lo". Now "lo w" is most frequent: merge it into
"low". Then "low e" appears in "lower" and "lowest": merge it into "lowe". After three merges the vocabulary has "low" as one
token, and "lowest" is ["lowe", "s", "t"]. A real tokenizer does this tens of thousands of times over terabytes of text, and
ends up with single tokens for common words and pieces for rare ones.

**Bytes.** Now the text "café 世界". In UTF-8:
- "c", "a", "f" are 1 byte each.
- "é" is 2 bytes: `C3 A9`.
- the space is 1 byte.
- "世" is 3 bytes: `E4 B8 96`, and "界" is 3 bytes: `E7 95 8C`.

That's 12 bytes. A byte-level tokenizer might produce something like ["caf", "é", " 世", "界"], or, if "世界" is rare in its
training data, split it into byte pieces like [" ", "E4 B8", "96 E7", "95 8C"]. Note that the second piece ends in the middle of
one character and starts the next.

**Embedding.** Each token ID indexes a row of the embedding table. With `d_model = 4096` in BF16, each row is 8 KB, and a
128,256-token vocabulary makes the table about **1 GB**. Looking up four tokens produces a [4, 4096] matrix: four points in a
4,096-dimensional space. Tokens with similar uses start out near each other, and the transformer layers then move each one
according to its context.

**Streaming the answer.** Suppose the model generates the byte pieces above, one per step:
1. " " (`20`) → decodes to " ". Emit " ".
2. "E4 B8" → decodes to an incomplete character, shown as `�`. **Emit nothing; wait.**
3. "96 E7" → the window now holds `E4 B8 96 E7`. "世" is complete, but `E7` starts an unfinished character, so the decode still
   ends in `�`. A simple detokenizer waits again; a smarter one emits "世" now.
4. "95 8C" → the window holds `E4 B8 96 E7 95 8C`, which decodes to "世界" with nothing incomplete. Emit whatever hasn't been sent
   yet: "世界", or "界" if step 3 already sent "世".

The user sees " 世界", never a `�`. An engine that decoded each token alone would have printed garbage at steps 2 and 3.

**The LM head.** On the way out, the final [4096] vector times the [128,256 × 4096] LM head gives 128,256 scores, one
per token. That's about 525 million multiply-adds per generated token, about 6% of an 8B model's work, which is why you compute
it only for the last position during prefill.

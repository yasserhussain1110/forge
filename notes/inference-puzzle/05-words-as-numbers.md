# Piece 5 — Words as Numbers

> *A model never sees a single letter. Text goes in as integers, becomes
> vectors, and comes out as integers again. The doors at both ends of the
> engine were built by people solving very different problems.*

```
 PIECES ON THE TABLE
 [■] 1 The Loop   [■] 2 Weights   [■] 3 Learning   [■] 4 Engine Room
 [■] 5 Words      [ ] 6 Memory    [ ] 7 Attention  [ ] 8 Position
 [ ] 9 Scale      [ ] 10 Manners  [ ] 11 The Wall  [ ] 12 Fewer Bytes
 [ ] 13 Turns     [ ] 14 Paging   [ ] 15 Guessing  [ ] 16 Experts
```

---

## The piece

This piece is actually four small pieces that sit at the two edges of the puzzle:

```
text ──► [tokenizer] ──► token IDs ──► [embedding table] ──► vectors
                                                               │
                                                       (the transformer)
                                                               │
text ◄── [detokenizer] ◄── token ID ◄── [sampler] ◄── [LM head: vector → scores]
```

On the way in, a **tokenizer** chops text into pieces from a fixed vocabulary, and an
**embedding table** turns each piece's ID into a vector. On the way out, an **output
projection** (the **LM head**) turns the final vector into a score for every piece in
the vocabulary, the sampler picks one (Piece 1), and a **detokenizer** turns it back
into text, ideally streaming it to the user as it goes.

These edges look like plumbing. They're actually where some of the deepest ideas in
the story first showed up: that meaning can be a point in space, and that a model
can learn where to put it.

## The curse of counting

Recall Shannon's loop (Piece 1). For fifty years after him, the standard way to
predict the next word was the **n-gram** model: count how often each word follows
each sequence of n−1 words in a big pile of text, and turn the counts into
probabilities. By the 2000s n-grams were trained on enormous corpora and powered
speech recognizers, translation systems, and spelling correctors (Piece 9 tells
that story).

N-grams had a fundamental problem, which **Yoshua Bengio** called the **curse of
dimensionality**. With a vocabulary of 100,000 words there are 10¹⁵ possible
three-word sequences, and most never appear in any training data. If the model has
seen "the cat sat on the mat" but never "the dog sat on the rug," it has no idea
that the second is just as plausible. To an n-gram model, "cat" and "dog" are as
different as "cat" and "carburetor." Every word is an island.

## Meaning as a location

In 2000 Bengio and colleagues presented a paper at the NIPS conference, published in
fuller form in 2003 in the *Journal of Machine Learning Research*: ***"A Neural
Probabilistic Language Model."*** It is a direct ancestor of every LLM, and of both
ends of this piece.

Bengio's idea:

1. Give every word a learned vector of real numbers, an **embedding**, of maybe 60 to
   100 dimensions. Store them all in a table.
2. To predict the next word, look up the embeddings of the previous few words,
   concatenate them, and feed them through a small neural network.
3. The network outputs a **softmax** over the whole vocabulary: a probability for
   every possible next word.
4. Train everything, the embedding table included, end to end with backprop (Piece
   3), to maximize the probability of the actual next word.

Because "cat" and "dog" show up in similar contexts, the network learns to put them
at similar points in the embedding space. Whatever it learns about one transfers to
the other. The model **generalizes across meaning**. Words stop being islands and
become locations on a map, and similar words are neighbors.

That is the architecture of your engine's first and last steps. The engine looks up
each token ID in an embedding table (`[vocab_size, d_model]`), and at the end it
multiplies the final hidden vector by an output matrix and takes a softmax over the
vocabulary. Between those two steps, Bengio had a small feedforward network. A
modern model has dozens of transformer layers. The bookends are the same.

The model was slow. Computing a softmax over the full vocabulary for every training
example was expensive, and Bengio's experiments trained for weeks on a cluster of
CPUs. It beat the best n-grams, but not by enough, or cheaply enough, to replace
them. The idea sat waiting for the engine room (Piece 4).

## Embeddings everywhere

While language researchers waited, a very different contest showed how powerful
learned vectors could be. In 2006 **Netflix** offered a million dollars to anyone who
could improve its movie recommendations by 10%. Thousands of teams competed, and the
prize was won in 2009 by a team that blended hundreds of models. The core of many of
them was **matrix factorization**: represent every user and every movie as a learned
vector, and predict a rating from their dot product. Two lessons stuck: **open
competitions with clear metrics drive rapid progress**, and **learned embeddings** are
extraordinarily powerful.

In 2010 **Tomáš Mikolov**, a Czech PhD student, showed that recurrent neural network
language models (Piece 6) could beat n-grams significantly in speech recognition, and
released a toolkit called RNNLM. Then he went to Google and wrote the paper that made
embeddings famous.

## King − man + woman

In 2013 Mikolov, with colleagues including **Kai Chen**, **Greg Corrado**, **Jeff
Dean**, and **Ilya Sutskever**, published a pair of papers introducing **word2vec**.

Word2vec stripped Bengio's idea to its essence. It trained a very shallow model on a
very simple task: predict a word from its neighbors (**CBOW**, continuous
bag-of-words), or predict the neighbors from a word (**skip-gram**). Instead of a
full softmax over the vocabulary, it used **negative sampling**: learn to tell real
neighbor pairs from random fake ones. It could train on billions of words in hours on
ordinary machines.

The vectors were astonishing. Similar words had similar vectors. Even better,
**directions** in the space meant things:

```
vector("king")    - vector("man")    + vector("woman") ≈ vector("queen")
vector("Paris")   - vector("France") + vector("Italy") ≈ vector("Rome")
vector("walking") - vector("walk")   + vector("swim")  ≈ vector("swimming")
```

Nobody told the model about gender, capitals, or verb tenses. The structure emerged
from predicting which words appear near which. It was the clearest demonstration yet
of a claim the linguist **J. R. Firth** made in 1957: *you shall know a word by the
company it keeps*. And notice it's the Piece 1 lesson again, in miniature: a model
trained to predict ends up encoding meaning, because meaning helps prediction.

Word2vec was released as open-source code with pretrained vectors and spread
everywhere. Stanford's **GloVe** (2014) offered a similar method based on global
co-occurrence counts. For several years the first step of nearly every NLP system was
"load pretrained word vectors."

### One vector isn't enough

Word2vec gave every word **one** vector. But words mean different things in
different contexts: "bank" in "river bank" versus "bank account"; "it" in two
different sentences. A fixed vector per word couldn't capture that.

The fix is **contextual embeddings**: vectors that depend on the surrounding words.
In February 2018 AllenAI's **ELMo** showed that embeddings taken from inside a
pretrained bidirectional language model improved nearly every NLP task. And that's
exactly what a transformer computes. In a modern model, the embedding table only
gives each token its starting point. Every layer then produces a new,
context-dependent vector for every token, so by the middle of the model, "bank" next
to "river" and "bank" next to "account" live in very different places. Word2vec was
the ground floor of a building that would grow dozens of floors high.

## The problem with words

Embeddings answer "how do we represent a word?" They leave open a more basic
question: **what is a word?**

Early neural models used a fixed vocabulary of whole words, maybe the 50,000 most
common. Anything else became a special `<UNK>` (unknown) token. That was a disaster
for names, technical terms, typos, new words, and morphologically rich languages
where a single root has dozens of forms. The alternative, modeling individual
characters (as Karpathy's char-rnn did, Piece 1), handled everything but made
sequences several times longer, which is expensive for models whose cost grows with
sequence length.

The answer came from data compression.

### A compression trick from 1994

In 1994 **Philip Gage** described a simple compression algorithm in *The C Users
Journal* called **byte pair encoding** (BPE): repeatedly find the most common pair of
adjacent bytes in the data and replace it with a new, unused byte, recording the
substitution. Repeat until no pair is common enough to bother.

In 2016 **Rico Sennrich**, **Barry Haddow**, and **Alexandra Birch** at the University
of Edinburgh adapted it to build vocabularies for neural machine translation:

1. Start with individual characters as the vocabulary.
2. Count every adjacent pair of symbols in the training text.
3. Merge the most frequent pair into a new symbol and add it to the vocabulary.
4. Repeat until the vocabulary reaches the size you want.

Common words become single tokens ("the," "and"). Rare words get split into pieces
("unbelievably" might become "un" + "believ" + "ably"). Any word, even one never seen
in training, can be built from pieces. No more `<UNK>`. And the vocabulary size is a
dial: bigger vocabularies mean shorter sequences but a bigger embedding table and
output layer.

Google's translation system used a similar scheme, **wordpieces**, when it switched to
neural networks in 2016 (Piece 6), and BERT used **WordPiece** too. **SentencePiece**
(2018, **Taku Kudo** and **John Richardson**) treated the input as a raw stream,
including spaces, so it worked the same for languages that don't put spaces between
words.

### Bytes all the way down

In 2019 **GPT-2** used **byte-level BPE**: start not from characters but from the 256
possible **byte** values. Then any string of bytes at all, including emoji, Chinese,
code, and malformed text, can be represented. GPT-2's vocabulary had **50,257**
tokens. OpenAI later released **tiktoken**, a fast BPE implementation, and Meta's
**Llama 3** (2024) adopted a tiktoken-based tokenizer with a vocabulary of **128,256**
tokens, meaning fewer tokens per sentence, especially for non-English text and code.

Tokenization explains a lot of odd model behavior:

- Models struggle to count the letters in "strawberry" partly because they never see
  letters, only tokens like "str" + "aw" + "berry."
- Arithmetic is awkward because numbers get chunked unpredictably ("1234" might be
  one token, "12345" two).
- A leading space matters: "hello" and " hello" are often different tokens.
- And, most important for an engine: **a single token can be part of a character.**

That last one deserves its own section.

## Half a character

UTF-8, the standard way to store text as bytes, uses one byte for basic Latin
letters but two to four bytes for most other characters: é is 2 bytes, 世 is 3, 😀 is
4. A byte-level tokenizer is free to put those bytes in different tokens. So the
token the model just generated might contain only the first two bytes of a
three-byte character.

If an engine decodes each token to text on its own and sends it to the user straight
away, those partial characters come out as garbage (the `�` replacement character).
The next token, carrying the missing byte, decodes to garbage too. The user sees
broken text even though the model did nothing wrong.

There's a second, subtler problem. Some tokenizers (especially SentencePiece-based
ones like Llama 2's) decide whether to show a leading space depending on what came
before. Decoding a token in isolation can give a different string from decoding it
as part of the sequence.

So a **streaming detokenizer** can't just decode tokens one at a time. The standard
trick, used by Hugging Face's TGI and by vLLM, is to decode a small window of recent
tokens together and emit only the **new** text, and only once it's complete:

1. Keep track of two offsets into the generated tokens: where the "already printed"
   text starts and ends.
2. When a new token arrives, decode the window from the earlier offset through the new
   token, and also decode the window without the new token.
3. If the longer decode ends in a replacement character, the character is incomplete.
   Emit nothing and wait for the next token.
4. Otherwise, emit only the difference between the two decodes, and advance the
   offsets.

It's a little piece of the puzzle that most people never notice. When it's right, you
see text flowing smoothly in any language. When it's wrong, you see `�`.

## The output end

The last part of this piece is the mirror image of the embedding table. After the
final transformer layer and a final normalization, the engine multiplies the last
token's vector by the **LM head**, a matrix of shape `[vocab_size, d_model]`, to get
one score (a **logit**) per token in the vocabulary. The softmax turns those into
probabilities.

Bengio struggled with the cost of a softmax over 17,000 words. Llama 3's vocabulary is
128,256. For a small model, that last matrix multiply is a real slice of the per-token
work. Two consequences for an engine:

- **During prefill, only compute logits for the last position.** The model produces a
  hidden vector for every prompt token, but you only need the next-token prediction
  after the last one. Running the LM head on all of them is a classic waste.
- **Check for tied weights.** Some models **tie** the embedding table and the LM head,
  reusing the same matrix in both directions (an idea explored in the mid-2010s). Their
  checkpoint may have no separate `lm_head.weight` at all. Others have two separate
  matrices. Your loader has to know which.

## Where this piece fits

These are the edge pieces of the puzzle, the straight-edged ones you're supposed to
find first. They define the interface: everything inside the model works on vectors
of size `d_model`, and everything outside works on text. The tokenizer decides the
**length** of every sequence the engine handles, and length is what drives cost
everywhere in the engine pieces: the KV cache grows per token (Piece 11), attention
grows with tokens (Piece 12), and the scheduler budgets in tokens (Piece 13). A
tokenizer that packs text into fewer tokens makes every other piece cheaper.

Bengio's insight, that meaning can be a location learned from prediction, is also the
key that opens the inside of the model. The transformer (Piece 7) is, in a sense, a
machine for moving each token's location around, layer by layer, until it lands
somewhere from which the next token is easy to predict.

---

## Forge Connection

**The two ends, in code.**

```python
x = embed_tokens[token_ids]           # [seq_len] -> [seq_len, d_model]
# ... transformer layers ...
h = final_norm(h[-1])                 # only the last position matters for sampling
logits = h @ lm_head.T                # [d_model] -> [vocab_size]
```

If `lm_head` isn't in the checkpoint, check `tie_word_embeddings` in the config and
reuse `embed_tokens`.

**A streaming detokenizer, simplified.**

```python
class StreamDetok:
    def __init__(self, tok):
        self.tok, self.ids, self.prefix, self.read = tok, [], 0, 0

    def push(self, token_id):
        self.ids.append(token_id)
        prev = self.tok.decode(self.ids[self.prefix:self.read])
        new  = self.tok.decode(self.ids[self.prefix:])
        if new.endswith("�"):          # incomplete UTF-8 sequence: wait
            return ""
        delta = new[len(prev):]
        self.prefix, self.read = self.read, len(self.ids)
        return delta
```

Test it on text with emoji, accented letters, and CJK characters, and compare the
concatenation of everything it emits against `tok.decode(all_ids)`. They must match
exactly.

**Beginning-of-sequence tokens.** Many models expect a BOS token (like
`<|begin_of_text|>`) at the start. Chat templates often already include it. If your
code adds BOS *and* the template does, the model sees two, and quality drops subtly.
Check the token IDs of your formatted prompt, not just the text.

**Tokenize once.** Tokenization is CPU work. In a busy engine it can become a real
bottleneck, which is one reason production engines move tokenization and
detokenization into separate processes from the GPU loop.

**Vocabulary size sets your LM head cost.** For an 8B model with `d_model=4096` and
a 128K vocabulary, the LM head is about 525 million parameters, around 6% of the
model. At decode time you read all of it for every generated token.

---

*Next: Piece 6 — Memory in a Sequence. How networks learned to remember what came
earlier in a sentence, why they kept forgetting, the trick that fixed it (twice), and
a translation system that hit a wall made of a single vector.*

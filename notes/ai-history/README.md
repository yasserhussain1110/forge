# From Neurons to vLLM: A Narrative History of Modern AI

A ~140-page (~40,000 word) history of artificial intelligence, told as a story,
from the first mathematical neuron in 1943 to the inference engines that serve
today's large language models. Each chapter ends with a **Forge Connection**:
how that era's ideas show up in the code of an inference engine.

## Chapters

| # | Title | Years | Status |
|---|-------|-------|--------|
| 1 | [The Thinking Machine Dream](ch01-the-thinking-machine-dream.md) | 1943–1959 | ✅ |
| 2 | [Winter Is Coming](ch02-winter-is-coming.md) | 1960–1980 | ✅ |
| 3 | [Rules and Gradients](ch03-rules-and-gradients.md) | 1980–1995 | ✅ |
| 4 | [The Long Quiet](ch04-the-long-quiet.md) | 1995–2011 | ✅ |
| 5 | [The Big Bang](ch05-the-big-bang.md) | 2012–2016 | ✅ |
| 6 | [Attention Is All You Need](ch06-attention-is-all-you-need.md) | 2017–2019 | ✅ |
| 7 | [The Scaling Hypothesis](ch07-the-scaling-hypothesis.md) | 2020–2022 | ✅ |
| 8 | [The Inference Problem](ch08-the-inference-problem.md) | 2022–2023 | ✅ |
| 9 | [Paging the Cache: vLLM and Its Rivals](ch09-paging-the-cache.md) | 2023–2024 | ✅ |
| 10 | [Thinking Out Loud: Efficiency, Reasoning, and Forge](ch10-thinking-out-loud.md) | 2024–2025 | ✅ |

## Chapter sketches

1. **The Thinking Machine Dream.** McCulloch and Pitts turn the neuron into logic.
   Hebb guesses how brains learn. Shannon measures language by predicting the next
   letter. Turing asks whether machines can think. Dartmouth names the field, and
   Rosenblatt builds a machine that learns.
2. **Winter Is Coming.** ELIZA, SHRDLU, and the golden age of symbolic AI. Minsky
   and Papert's *Perceptrons*. The Lighthill Report and the first AI winter.
3. **Rules and Gradients.** Expert systems become a business. Japan's Fifth
   Generation project. Backpropagation is rediscovered and popularized. LeCun reads
   zip codes. The Lisp machine market collapses into the second winter.
4. **The Long Quiet.** Statistics wins in practice. SVMs, n-grams, and LSTMs.
   Deep Blue. Bengio's neural language model. Hinton's 2006 comeback. CUDA. ImageNet.
5. **The Big Bang.** AlexNet on two gaming GPUs. word2vec. Seq2seq and attention.
   Adam, dropout, ResNet. PyTorch and TensorFlow. AlphaGo.
6. **Attention Is All You Need.** Eight Google researchers drop recurrence. GPT-1,
   BERT, GPT-2, and the "too dangerous to release" episode.
7. **The Scaling Hypothesis.** Scaling laws, GPT-3, and few-shot learning. RoPE.
   Codex. Chinchilla. RLHF and InstructGPT. ChatGPT.
8. **The Inference Problem.** Why serving is harder than training. Memory-bound
   decoding. FlashAttention. Orca's continuous batching. The LLaMA leak and llama.cpp.
9. **Paging the Cache.** The Berkeley team behind PagedAttention and vLLM. TGI,
   TensorRT-LLM, SGLang and RadixAttention. Speculative decoding. Quantization.
10. **Thinking Out Loud.** MoE and MLA (DeepSeek). FlashAttention-3. Disaggregated
    serving. Reasoning models and test-time compute. Where forge fits.

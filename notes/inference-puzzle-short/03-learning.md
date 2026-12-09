# Piece 3 — Learning

> *Your engine never trains anything. But every number it loads was put there by
> an algorithm that took forty years to be taken seriously.*

## The piece

**Gradient descent** and **backpropagation** turn random numbers into a model. An inference
engine contains only the **forward** half of this algorithm, and that's a big reason it can be
leaner than a training framework.

## An algorithm for telephone lines

In 1960 at Stanford, **Bernard Widrow** and **Ted Hoff** built **ADALINE**, a perceptron-like unit
that learned by minimizing squared error:

```
error = target - (w · x)
w     = w + lr * error * x
```

That's **gradient descent**: find which way is downhill on the error landscape and step that way.
It ended up in echo cancellers and modems; Hoff went on to help design Intel's first microprocessor.
The rule that trains every LLM spent the 1960s on phone lines.

## The chain rule, discovered three times

To train hidden layers, blame must flow backward through the network via the calculus **chain
rule**. Control theorists (Kelley, Bryson) used similar calculations for rocket trajectories in the
early 1960s. In 1970 Finnish student **Seppo Linnainmaa** described **reverse-mode automatic
differentiation**, essentially the engine inside PyTorch's `loss.backward()`. In 1974 **Paul Werbos**
proposed applying it to neural networks. Almost nobody noticed; the field was in its winter.

## 1986: the comeback

A group of cognitive scientists, the **PDP group** (David Rumelhart, James McClelland, and a young
**Geoffrey Hinton**, among others), kept faith. In 1986 Rumelhart, Hinton, and **Ronald Williams**
published *"Learning representations by back-propagating errors"* in *Nature*, showing clearly that
hidden units learn useful features on their own.

```
# forward (save each layer's output)
h = act(W1 @ x);  y_hat = W2 @ h;  loss = (y_hat - y)²
# backward (chain rule)
d_y = 2*(y_hat - y);  d_W2 = d_y ⊗ h
d_h = W2.T @ d_y;     d_W1 = (d_h * act'(W1 @ x)) ⊗ x
```

The backward pass costs only a few times the forward pass. Smooth activations (the sigmoid) replaced
Rosenblatt's step so blame could flow. XOR became trivial. The two-volume ***Parallel Distributed
Processing*** became a surprise bestseller.

Demonstrations followed: **NETtalk** (1987) learned to pronounce English, its training recordings
going from babble to speech. The **universal approximation theorem** (Cybenko; Hornik, Stinchcombe,
and White, 1989) proved one hidden layer could approximate any function, in principle. Physicist **John
Hopfield**'s energy-based networks (1982) and Hinton and Sejnowski's **Boltzmann machines** (1985)
brought physics in; Hopfield and Hinton shared the 2024 Nobel Prize in Physics.

At **Bell Labs**, **Yann LeCun** trained Fukushima's **Neocognitron**-style architecture with backprop:
the **convolutional network**, which shares one small filter across every position of an image. It read
ZIP codes (1989), and its descendant **LeNet-5** read a significant fraction of U.S. checks by the late
1990s. That 1998 paper also introduced **MNIST**.

## The long quiet

Then neural networks fell out of fashion again. Deep ones were hard to train, computers were slow,
data was small. **Support vector machines** (Cortes and Vapnik, 1995) offered convex optimization, the
**kernel trick**, and real theory. At Bell Labs, Vapnik reportedly bet that by 2005 nobody would use
neural nets; his colleague Larry Jackel bet there'd be a theory explaining them by 2000. Both lost.
**Boosting**, **random forests**, and Judea Pearl's **Bayesian networks** flourished. Papers were
rejected for using neural nets.

In 2004 Hinton got modest funding from **CIFAR** for a small community including LeCun and **Yoshua
Bengio**. They half-jokingly called themselves a conspiracy to rebrand the field as **deep learning**.
In 2006 Hinton showed deep networks could be trained by **pretraining** them layer by layer without
labels, then **fine-tuning**. The technique soon became unnecessary, but the pattern became GPT's
whole strategy.

## The toolkit that made depth work

- **ReLU** (`max(0, x)`, ~2010–12) didn't squash gradients; it became GELU, then **SiLU** in today's
  models.
- **Dropout** (2012), turned off at inference.
- **Adam** (Kingma and Ba, 2014), the optimizer behind nearly every LLM.
- **Batch norm** (2015), then **layer norm** (2016) for sequences, then **RMSNorm** (Piece 7).
- **Residual connections** (2015, Piece 6).
- **GANs** (Goodfellow, 2014) and **VAEs** (Kingma and Welling, 2013) started generative image models.

And frameworks with **automatic differentiation** (Theano, Torch, Caffe, TensorFlow in 2015, **PyTorch**
in 2017) meant researchers wrote only the forward pass. NeurIPS attendance went from ~1,000 to over
8,000 in about fifteen years.

## Where this piece fits

Training needs both halves of backprop and must **save every activation** for the backward pass, plus
optimizer state. Inference needs only the forward pass and can discard activations as soon as they're
used. An inference engine is what you get when you rip out the backward half and spend the memory you
saved on remembering more conversations: the **KV cache** (Piece 11).

---

## Forge Connection

- Wrap inference in `torch.inference_mode()` so PyTorch doesn't build an autograd graph.
- Use **exactly** the activation in `hidden_act` (`silu` for Llama); GELU has exact and tanh variants.
- Compute RMSNorm in **float32** even when the rest runs in BF16.
- Weight sharing across positions means prefill is one matmul over all prompt tokens, and (Piece 13)
  tokens from different requests can share one matmul too.

## Worked Example: one step of gradient descent

Take the smallest possible network: one weight w, no bias, predicting y = w·x. We want it to learn y = 3x from a single
example, x = 2, target 6. Start with w = 1 and learning rate 0.1. Loss is squared error.

**Forward pass.** Prediction = 1 × 2 = 2. Error = 2 − 6 = −4. Loss = 16.

**Backward pass.** The loss is (w·x − y)². Its derivative with respect to w is 2(w·x − y)·x = 2 × (−4) × 2 = **−16**. The
negative sign says increasing w will decrease the loss.

**Update.** w ← w − 0.1 × (−16) = 1 + 1.6 = **2.6**.

**Next step.** Prediction 5.2, error −0.8, gradient 2 × (−0.8) × 2 = −3.2, so w ← 2.6 + 0.32 = **2.92**. Then 2.984, then
2.9968... closing in on 3. Each step is smaller because the error is smaller. That's Widrow and Hoff's rule doing its job.

**Now add a layer.** Make the network y = w₂ · relu(w₁ · x), with w₁ = 1, w₂ = 1, same example. Forward: hidden h = relu(2) =
2, prediction 2, error −4. Backward, using the chain rule:

- ∂loss/∂w₂ = 2 × error × h = 2 × (−4) × 2 = −16
- the blame passed back to h is 2 × error × w₂ = −8
- relu passes blame through unchanged when its input was positive, so blame at w₁·x is −8
- ∂loss/∂w₁ = −8 × x = −16

Both weights get pushed up. Notice the second bullet: the hidden layer's gradient was computed from the layer **above** it.
That's backpropagation: blame flows backward, layer by layer, multiplied by each layer's local derivative. With a billion
weights and 32 layers, the computation is the same idea, organized as matrix multiplications.

**Why inference skips all of this.** Notice what the backward pass needed: h, the hidden value from the forward pass. Training
must keep every such value until the backward pass is done. Inference never runs a backward pass, so it can throw h away the
moment the next layer has used it. For a big model with long sequences, that's the difference between activations taking more
memory than the weights and taking almost none.

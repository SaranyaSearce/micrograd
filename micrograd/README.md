# micrograd (TypeScript)

A tiny autograd engine and neural network library, built from scratch with **zero dependencies** — no PyTorch, no TensorFlow, nothing. Just plain TypeScript classes.

This is a TypeScript port of [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd), created as a learning project to understand exactly what's happening inside modern deep learning frameworks when you call `.backward()`.

---

## Why does this exist?

Every deep learning framework (PyTorch, TensorFlow, JAX) does the same core trick:

1. Remember every math operation as it happens, building a graph
2. Walk that graph backward, applying the chain rule at each step
3. Use the resulting gradients to nudge your model's parameters toward a better answer

That's it. That's the whole idea behind "training" a neural network. Frameworks like PyTorch just do this at massive scale, with GPU acceleration and n-dimensional tensors.

This project strips all of that performance engineering away and implements **only the core idea**, on plain single numbers, so you can read every line and understand it.

---

## The big idea in one sentence

> **Every number remembers how it was made, so we can walk backward through the math and figure out exactly how much each input mattered to the final answer.**

---

## How it works — the mental model

Think of a neural network as a big math expression:

```
output = tanh(w1*x1 + w2*x2 + b)
```

Normally in code, once you compute `w1*x1`, the result is just a number — you lose all information about how it was made.

micrograd fixes this by wrapping every number in a `Value` object. A `Value` doesn't just hold a number — it also remembers:
- What operation created it (`+`, `*`, `tanh`, etc.)
- Which other `Value`s were its inputs ("parents")

This turns your calculation into a **computational graph** — a map of how every number flows into the next.

```
x1 ─┐
    ├─ * ──┐
w1 ─┘      │
           ├─ + ──┐
x2 ─┐      │       │
    ├─ * ──┘       ├─ + ──> tanh ──> output
w2 ─┘              │
                    │
b ──────────────────┘
```

Once this graph exists, we can ask: *"if I nudge `w1` slightly, how much does the final output change?"* Answering that question for every input, automatically, is called **backpropagation** — and it's powered by one rule from calculus: **the chain rule**.

---

## The building blocks

### 1. `Value` — a number with a memory

```ts
class Value {
  data: number;   // the actual number
  grad: number;   // how much this number affects the final output (filled in later)
  _prev: Set<Value>;  // which Values created this one
  _op: string;        // what operation created it
}
```

Every math operation (`.add()`, `.mul()`, `.tanh()`, `.pow()`) does two things:
1. Computes the result, like normal
2. Attaches a tiny "backward recipe" — a function that knows how to pass a gradient back to its inputs, using the chain rule

Nothing is computed until you ask for it. Building the graph and computing gradients are two separate steps.

### 2. `.backward()` — running the chain rule automatically

Calling `.backward()` on the final output does three things:
1. **Sorts** the graph so every node is processed only after everything that depends on it (a *topological sort*)
2. **Seeds** the output's own gradient to `1.0` (a number's sensitivity to itself is always 1)
3. **Walks backward** through the sorted graph, calling each node's "backward recipe," which pushes gradient values into its parents

By the end, every single `Value` involved in the calculation has its `.grad` filled in — telling you exactly how much it influenced the final result.

### 3. `Neuron`, `Layer`, `MLP` — stacking `Value`s into a network

- **`Neuron`** — one unit: takes several inputs, multiplies each by a weight, adds a bias, and squashes the result with `tanh`. This is literally `tanh(w1*x1 + w2*x2 + ... + b)`.
- **`Layer`** — a group of neurons that all see the same input.
- **`MLP`** (Multi-Layer Perceptron) — a stack of layers, where each layer's output feeds into the next.

Since everything here is built from `Value` objects, gradients flow through the *entire* network automatically — no extra code needed.

### 4. The training loop — how the network actually learns

```ts
for (let step = 0; step < 100; step++) {
  // 1. Forward pass: run the network, see how wrong it is
  const ypred = xs.map(x => mlp.call(x)[0]);
  const loss = computeError(ypred, ys);

  // 2. Reset old gradients (important! they add up otherwise)
  for (const p of mlp.parameters()) p.grad = 0;

  // 3. Backward pass: figure out how much each weight contributed to the error
  loss.backward();

  // 4. Update: nudge every weight a little, opposite to its gradient
  for (const p of mlp.parameters()) p.data -= learningRate * p.grad;
}
```

Repeat this loop enough times, and the network's predictions get closer and closer to the correct answers. That's the entirety of "training" — no more, no less.

---

## Project structure

```
micrograd.ts
├── Value class        → the autograd engine (add, mul, pow, tanh, backward)
├── Neuron class        → one computational unit
├── Layer class          → a group of neurons
├── MLP class             → a stack of layers
└── train()                → example training loop on a toy dataset
```

---

## Getting started

### Requirements
- [Node.js](https://nodejs.org) installed

### Run it

The easiest way, no setup required:

```bash
npx tsx micrograd.ts
```

You'll see the loss decrease step by step as the tiny network learns, followed by its final predictions compared to the target values.

---

## Example output

```
step 0, loss = 4.1023
step 10, loss = 1.2847
step 20, loss = 0.5931
...
step 90, loss = 0.0412
final predictions: [ '0.981', '-0.964', '-0.947', '0.972' ]
target: [ 1, -1, -1, 1 ]
```

The predictions gradually converge toward the targets — proof the tiny hand-built engine is really learning.

---

## What this project is *not*

- Not fast — it operates on one number at a time, with no vectorization or GPU support
- Not meant for real-world use — for actual projects, use PyTorch, TensorFlow, or a proper JS ML library
- Not a complete framework — no convolutions, no attention, no advanced optimizers

## What this project *is*

A magnifying glass over the single most important idea in modern AI: **gradient-based learning through automatic differentiation.** Once this makes sense at this tiny scale, the same idea — just scaled up with tensors, GPUs, and millions of parameters — is exactly what powers PyTorch, TensorFlow, and every large language model in production today.

---

## Credit

Based on [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd) and his [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) video series — the best starting point for understanding neural networks from first principles.
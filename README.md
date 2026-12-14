# How Models Learn

Training machine learning models from first principles, then with the tools people actually use, written down well enough to teach.

**[▶ Interactive explainer](https://yanthefawn.github.io/how-models-learn/)**: how a model learns, step by step, built around one tiny model.

## Why

Most product engineering with AI today sends every task to a frontier model (Claude, GPT, Gemini). That's the right way to start: fast to ship, no training data needed. But every call costs money and time, and the bill grows with usage.

The alternative is to carve off narrow, well-defined pieces of a pipeline and hand them to **small local models** that are good enough at that one job. Each piece you move cuts the cost per item, and an eval tells you whether "good enough" is actually true.

Doing that well means understanding what training is, rather than treating it as a black box. This repo is that understanding, built one piece at a time:

1. Write the training loop by hand, with no libraries, until every line makes sense.
2. Rewrite it with PyTorch and see which lines the framework replaces.
3. Measure models honestly with held-out evals.
4. Fine-tune and distill: teach a small open model to do one job a large model does, then prove where it holds up and where it doesn't.

## Path

| | Step | Status |
|---|---|---|
| 01 | [**Celsius → Fahrenheit, from scratch.**](01-celsius/) A one-neuron model trained in plain Python: loss, loss slopes via the chain rule, gradient descent, saved weights, inference | ✅ |
| 02 | **The same model in PyTorch.** `nn.Linear`, `MSELoss`, autograd, an optimizer | next |
| 03 | **Evals.** Held-out data, overfitting, and defining "as good as" before measuring it | |
| 04 | **A small neural network.** Layers, ReLU, and why bends let a model express "it depends" | |
| 05 | **Fine-tuning and distillation.** A small open model trained on a large model's labels, with quality vs. cost per item | |

## Step 01 in one screen

The model is `guess = w · input °C + b`. It starts with the wrong knobs (`w = 0.3`, `b = −1.2`) and only sees five examples. Each round, it scores its guesses, works out which way to turn each knob, and turns them a little:

```python
for temp, right in zip(inputs_c, right_f):
    guess = w * temp + b
    miss = guess - right
    total_squared += miss * miss            # the loss
    total_slope_w += 2 * miss * temp        # loss slope for w (chain rule)
    total_slope_b += 2 * miss               # loss slope for b

w = w - learning_rate * total_slope_w / len(inputs_c)
b = b - learning_rate * total_slope_b / len(inputs_c)
```

```
round     0   w   0.300   b  -1.200   loss   4444.24
round     1   w   1.864   b  -1.137   loss   1015.67
round  1000   w   2.592   b   8.266   loss    187.77
round 10000   w   1.840   b  30.815   loss      0.47
round 19999   w   1.801   b  31.958   loss      0.00

learned:  w = 1.801  (real: 1.8)   b = 31.958  (real: 32)
```

It found the conversion formula from the examples alone, then answered inputs it never saw:

```
$ uv run python 01-celsius/predict.py 100
100.0°C → 212.1°F
```

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python 01-celsius/train.py     # trains, saves 01-celsius/weights.json
uv run python 01-celsius/predict.py 37
```

## Layout

```
01-celsius/   train.py (training loop), predict.py (inference), weights.json (the trained model)
docs/         the interactive explainer (served by GitHub Pages)
```

## License

[MIT](LICENSE)

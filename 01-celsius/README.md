# 01 · Celsius → Fahrenheit, from scratch

The smallest possible model, trained with no libraries, so every step of training is visible.

| Piece | Here |
|---|---|
| Training data | 5 rows: 0, 10, 20, 30, 40 °C with their °F answers |
| Architecture | `guess = w · input °C + b` (one neuron, no activation) |
| Weights | `w` and `b`, starting at 0.3 and −1.2 |
| Loss | the average of squared misses |
| Loss slopes | per row, `2 · miss · input °C` for `w` and `2 · miss` for `b`, averaged over the rows (the chain rule, worked out by hand) |
| Optimizer | `knob = knob − learning_rate · loss slope` (plain gradient descent) |
| Output | `weights.json`, the trained model |

```bash
uv run python 01-celsius/train.py       # 20,000 rounds in ~0.1 s → w ≈ 1.801, b ≈ 31.958
uv run python 01-celsius/predict.py 37  # 37.0°C → 98.6°F
```

## Things worth noticing

- **It never sees the formula.** It finds `w ≈ 1.8` and `b ≈ 32` from five examples, then gets 37 °C and 100 °C right, though neither was in the training data.
- **Why 20,000 rounds?** `w` multiplies inputs up to 40, so its loss slope is huge and it races ahead (overshooting to about 2.9). `b` multiplies 1, so it crawls. One learning rate has to stay safe for the most sensitive knob. Scaling the inputs to 0–1 (normalizing) makes the knobs equally sensitive, and training then takes about 50 rounds.
- **Why it can't go wrong here:** a straight-line model with squared loss has a loss surface shaped like a perfect bowl with one bottom, so going downhill always reaches the best answer. Networks with layers and bends don't get that guarantee.
- **This is least-squares regression** (OLS), trained step by step instead of solved with a formula. Step-by-step is what scales to models where no formula exists.

# Inference: load the saved weights and make guesses. No training data, no training loop.
import json
import sys

with open("01-celsius/weights.json") as f:
    weights = json.load(f)
w = weights["w"]
b = weights["b"]

input_c = float(sys.argv[1])          # the Celsius temperature you type on the command line
guess = w * input_c + b               # the architecture: same formula as in training
print(f"{input_c}°C → {guess:.1f}°F")

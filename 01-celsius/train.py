# Training data: input °C, and the right answer in °F
inputs_c = [0, 10, 20, 30, 40]
right_f  = [32, 50, 68, 86, 104]

# The two knobs, starting at our "random" values
w = 0.3
b = -1.2

learning_rate = 0.0005     # hyperparameter: what fraction of the loss slope to move each round
rounds = 20000             # hyperparameter: how many rounds to train

# Which rounds to print (printing all 20,000 would flood the screen)
show = {0, 1, 2, 3, 5, 10, 100, 1000, 5000, 10000, rounds - 1}

# Step 6: repeat steps 2-5 many times
for round_number in range(rounds):

    # Steps 2-4: one pass over the rows gives the loss and both loss slopes
    total_squared = 0
    total_slope_w = 0
    total_slope_b = 0
    for temp, right in zip(inputs_c, right_f):
        guess = w * temp + b                              # step 2: guess
        miss = guess - right                              #         and miss
        total_squared = total_squared + miss * miss       # step 3: for the loss
        total_slope_w = total_slope_w + 2 * miss * temp   # step 4: chain (2 · miss) · input °C
        total_slope_b = total_slope_b + 2 * miss          #         chain (2 · miss) · 1

    loss = total_squared / len(inputs_c)
    loss_slope_w = total_slope_w / len(inputs_c)
    loss_slope_b = total_slope_b / len(inputs_c)

    if round_number in show:
        print(f"round {round_number:>5}   w {w:7.3f}   b {b:7.3f}   loss {loss:9.2f}")

    # Step 5: turn the knobs
    w = w - learning_rate * loss_slope_w
    b = b - learning_rate * loss_slope_b

print(f"\nlearned:  w = {w:.3f}  (real: 1.8)   b = {b:.3f}  (real: 32)")

# Save the weights file: the whole point of training
import json
with open("01-celsius/weights.json", "w") as f:
    json.dump({"w": w, "b": b}, f)
print("saved weights to 01-celsius/weights.json")

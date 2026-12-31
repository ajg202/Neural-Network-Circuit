"""Milestone 2: train a ternary network and export it to models/lines.qnet.json.

The task: given a 3x3 grid of bits (row by row, so x[4] is the center), output 1
if any row, column, or diagonal is all 1s. There are only 512 possible grids, so
you train on all of them and there is no test set: the goal is a perfect circuit.

Suggested steps (docs/GAMEPLAN.md explains the ideas):

  1. Generate all 512 grids and their labels.
  2. Write a ternary linear layer: float weights stored for training, rounded to
     {-1, 0, 1} in the forward pass, with a straight-through gradient.
  3. Write a threshold activation: a hard step forward, a smooth gradient backward.
  4. Train a 9 -> hidden -> 1 network until all 512 answers are right. Around 100
     hidden neurons is a good start. If it stalls, read the Milestone 2 hints.
  5. Round the weights and biases to integers and save them with QNet.save.
  6. Reload the file and check it with `evaluate`, not with PyTorch.
"""

"""Milestone 2: train a network to find three in a row."""

import numpy as np
import torch
from nncircuit.evaluate import evaluate
from nncircuit.qnet import Layer, QNet

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
HIDDEN = 128

# all 512 grids, one per row, and the right answer for each
grids = (np.arange(512)[:, None] >> np.arange(9)) & 1
labels = np.zeros(512, dtype=int)
for line in LINES:
    labels[np.all(grids[:, list(line)] == 1, axis=1)] = 1
print("grids with a line:", labels.sum())

X = torch.tensor(grids).float()
Y = torch.tensor(labels).float()

# random starting weights between -1 and 1
torch.manual_seed(0)
w1 = (torch.rand(HIDDEN, 9) * 2 - 1).requires_grad_()
b1 = (torch.rand(HIDDEN) * -3).requires_grad_()
w2 = (torch.rand(1, HIDDEN) * 2 - 1).requires_grad_()
b2 = torch.zeros(1, requires_grad=True)
optimizer = torch.optim.Adam([w1, b1, w2, b2], lr=0.01)

def harden(soft, hard, amount):
    return soft + amount * (hard - soft).detach()


def to_int(tensor):
    return tensor.detach().round().numpy().astype(int)


for step in range(8000):
    amount = min(1, max(0, (step - 1600) / 4000))   # 0 at first, then climbs to 1

    s1 = X @ harden(w1, w1.round(), amount).T + harden(b1, b1.round(), amount)
    hidden = harden(torch.sigmoid(4 * (s1 + 0.5)), (s1 >= 0).float(), amount)
    score = (hidden @ harden(w2, w2.round(), amount).T + harden(b2, b2.round(), amount))[:, 0]

    loss = torch.nn.functional.binary_cross_entropy_with_logits(score + 0.5, Y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    with torch.no_grad():       # keep weights between -1 and 1
        w1.clamp_(-1, 1)
        w2.clamp_(-1, 1)

    if step % 10 == 0:          # round everything and test the real thing
        net = QNet("lines", 9, [
            Layer("threshold", to_int(w1), to_int(b1)),
            Layer("threshold", to_int(w2), to_int(b2)),
        ])
        wrong = (evaluate(net, grids)[:, 0] != labels).sum()
        if step % 500 == 0 or wrong == 0:
            print(step, f"amount {amount:.2f}", f"loss {loss.item():.3f}", "wrong", wrong)
        if wrong == 0:
            net.save("models/lines.qnet.json")
            print("saved a perfect network")
            break
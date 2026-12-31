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

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
HIDDEN = 96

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

for step in range(2001):
    hidden = torch.sigmoid(X @ w1.T + b1)
    score = (hidden @ w2.T + b2)[:, 0]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(score, Y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 200 == 0:
        wrong = ((score >= 0) != (Y == 1)).sum().item()
        print(step, f"loss {loss.item():.3f}", "wrong", wrong)
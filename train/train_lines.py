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

raise NotImplementedError("M2: write the training script")

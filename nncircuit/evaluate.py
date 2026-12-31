"""Milestone 1: run a QNet with ordinary integer math.

This is the reference your circuits are checked against, so make it obviously
correct rather than clever.
"""

import numpy as np

from nncircuit.qnet import QNet


def evaluate(qnet: QNet, x: np.ndarray) -> np.ndarray:
    """Map input bits of shape (batch, n_inputs) to output bits (batch, n_out_bits).

    For an argmax layer, the output bits are the winning index, least
    significant bit first.
    """
    for layer in qnet.layers:
        scores = np.dot(x, layer.weights.T) + layer.bias
        if layer.type == "threshold":
            x = (scores >= 0).astype(int)
        else:
            winner = np.argmax(scores, axis=1)
            x = (winner[:, None] >> np.arange(layer.n_out_bits)) & 1
    return x

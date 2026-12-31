"""Milestones 1 and 3: turn a QNet into gates."""

import numpy as np

from nncircuit.netlist import Netlist
from nncircuit.qnet import QNet
from nncircuit.blocks import ge_const, popcount


def threshold_neuron(nl: Netlist, x: list[str], weights: np.ndarray, bias: int) -> str:
    """One wire that is 1 when sum(weights * x) + bias >= 0.

    Start with weights in {-1, 0, 1}, then support any integer.
    """
    wires = []      # the wires to count
    n_neg = 0
    for wire, w in zip(x, weights):
        if w > 0:
            for _ in range(w):
                wires.append(wire)
        elif w < 0:
            for _ in range(-w):
                wires.append(nl.gate("NOT", wire))
                n_neg += 1
    k = -bias + n_neg
    return ge_const(nl, popcount(nl, wires), k)


def argmax(nl: Netlist, x: list[str], weights: np.ndarray, bias: np.ndarray) -> list[str]:
    """The index of the largest score, as a bus. Ties go to the lowest index."""
    raise NotImplementedError("M3: argmax")


def compile_qnet(qnet: QNet) -> Netlist:
    """Build the whole network, with inputs x[0], x[1], ... and outputs y[0], y[1], ..."""
    nl = Netlist()
    x = [nl.input(f"x[{i}]") for i in range(qnet.n_inputs)]

    for layer in qnet.layers:
        if layer.type == "threshold":
            x = [threshold_neuron(nl, x, row, b) for row, b in zip(layer.weights, layer.bias)]
        else:
            x = argmax(nl, x, layer.weights, layer.bias)

    for i, wire in enumerate(x):
        nl.output(f"y[{i}]", wire)
    return nl

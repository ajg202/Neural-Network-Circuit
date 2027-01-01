"""Milestones 1 and 3: turn a QNet into gates."""

import numpy as np

from nncircuit.netlist import Netlist
from nncircuit.qnet import QNet
from nncircuit.blocks import add, ge_const, greater, mux, popcount


def threshold_neuron(nl: Netlist, x: list[str], weights: np.ndarray, bias: int) -> str:
    """One wire that is 1 when sum(weights * x) + bias >= 0.

    Start with weights in {-1, 0, 1}, then support any integer.
    """
    wires, n_neg = weighted_wires(nl, x, weights)
    k = -bias + n_neg
    return ge_const(nl, popcount(nl, wires), k)


def argmax(nl: Netlist, x: list[str], weights: np.ndarray, bias: np.ndarray) -> list[str]:
    """The index of the largest score, as a bus. Ties go to the lowest index."""
    counts = []
    extras = []
    for row, b in zip(weights, bias):
        wires, n_neg = weighted_wires(nl, x, row)
        counts.append(popcount(nl, wires))
        extras.append(int(b) - n_neg)

    lowest = min(extras)
    scores = []
    for count, extra in zip(counts, extras):
        extra = extra - lowest                # now never negative
        scores.append(add(nl, count, constant(nl, extra, extra.bit_length())))

    # pad with zeros so every score has the same number of wires
    width = max(len(s) for s in scores)
    scores = [s + constant(nl, 0, width - len(s)) for s in scores]
    n_bits = max(1, (len(scores) - 1).bit_length())
    best = scores[0]
    best_index = constant(nl, 0, n_bits)
    for i in range(1, len(scores)):
        wins = greater(nl, scores[i], best)
        best = [mux(nl, wins, old, new) for old, new in zip(best, scores[i])]
        best_index = [mux(nl, wins, old, new) for old, new in zip(best_index, constant(nl, i, n_bits))]
    return best_index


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

def weighted_wires(nl, x, weights):
    """The wires to count, and how much to subtract from the count afterwards."""
    # move your wires = [], n_neg = 0 and the whole for loop here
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
    return wires, n_neg

def constant(nl, value, width):
    """A fixed number as a bus."""
    return [nl.gate("CONST1") if (value >> i) & 1 else nl.gate("CONST0") for i in range(width)]
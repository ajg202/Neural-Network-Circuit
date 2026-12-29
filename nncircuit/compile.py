"""Milestones 1 and 3: turn a QNet into gates."""

import numpy as np

from nncircuit.netlist import Netlist
from nncircuit.qnet import QNet


def threshold_neuron(nl: Netlist, x: list[str], weights: np.ndarray, bias: int) -> str:
    """One wire that is 1 when sum(weights * x) + bias >= 0.

    Start with weights in {-1, 0, 1}, then support any integer.
    """
    raise NotImplementedError("M1: threshold_neuron")


def argmax(nl: Netlist, x: list[str], weights: np.ndarray, bias: np.ndarray) -> list[str]:
    """The index of the largest score, as a bus. Ties go to the lowest index."""
    raise NotImplementedError("M3: argmax")


def compile_qnet(qnet: QNet) -> Netlist:
    """Build the whole network, with inputs x[0], x[1], ... and outputs y[0], y[1], ..."""
    raise NotImplementedError("M1: compile_qnet")

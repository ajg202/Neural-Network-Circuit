"""Milestone 0: run a circuit."""

from nncircuit.netlist import Netlist


def simulate(netlist: Netlist, inputs: dict) -> dict:
    """Return the value of every output, given a value for every input.

    `inputs` maps input name -> value, and the result maps output name -> value.
    A value is 0 or 1, or a NumPy integer array of 0s and 1s. If you stick to
    operators that work on both, the same code can test thousands of input
    combinations in one pass.
    """
    raise NotImplementedError("M0: simulate")

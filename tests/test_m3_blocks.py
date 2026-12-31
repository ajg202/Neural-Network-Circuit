"""Milestone 3: the two extra blocks that argmax is built from."""

import numpy as np
import pytest

from helpers import all_inputs, run
from nncircuit import blocks
from nncircuit.netlist import Netlist


def block(name):
    if not hasattr(blocks, name):
        raise NotImplementedError(f"M3: {name}")
    return getattr(blocks, name)


def make_inputs(n):
    nl = Netlist()
    return nl, [nl.input(f"x[{i}]") for i in range(n)]


def test_mux():
    nl, (sel, a, b) = make_inputs(3)
    nl.output("y", block("mux")(nl, sel, a, b))
    x = all_inputs(3)
    assert np.array_equal(run(nl, x)["y"], np.where(x[:, 0] == 0, x[:, 1], x[:, 2]))


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_greater(n):
    nl, wires = make_inputs(2 * n)
    nl.output("y", block("greater")(nl, wires[:n], wires[n:]))
    x = all_inputs(2 * n)
    a, b = x[:, :n] @ (1 << np.arange(n)), x[:, n:] @ (1 << np.arange(n))
    assert np.array_equal(run(nl, x)["y"], (a > b).astype(int))

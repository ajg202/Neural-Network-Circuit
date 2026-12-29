"""Milestone 0: every block is checked against every possible input."""

from pathlib import Path

import numpy as np
import pytest

from helpers import all_inputs, run
from nncircuit import blocks
from nncircuit.netlist import Netlist
from nncircuit.simulate import simulate

EXAMPLES = Path(__file__).parent.parent / "examples"


def make_inputs(n):
    nl = Netlist()
    return nl, [nl.input(f"x[{i}]") for i in range(n)]


def bus_value(nl, bus, x):
    """The number on `bus` for each row of x."""
    for i, wire in enumerate(bus):
        nl.output(f"y[{i}]", wire)
    out = run(nl, x)
    return sum(np.asarray(out[f"y[{i}]"], dtype=int) << i for i in range(len(bus)))


@pytest.mark.parametrize("a, b, sel, y", [(0, 1, 0, 0), (0, 1, 1, 1), (1, 0, 0, 1), (1, 0, 1, 0)])
def test_simulate_single_values(a, b, sel, y):
    nl = Netlist.load(EXAMPLES / "mux2.gates")
    assert simulate(nl, {"a": a, "b": b, "sel": sel}) == {"y": y}


def test_simulate_every_gate_on_arrays():
    nl, (a, b) = make_inputs(2)
    for op in ("AND", "OR", "XOR"):
        nl.output(op, nl.gate(op, a, b))
    nl.output("NOT", nl.gate("NOT", a))
    for op in ("CONST0", "CONST1"):
        nl.output(op, nl.gate(op))
    out = run(nl, all_inputs(2))  # rows are (a, b) = 00, 10, 01, 11
    expected = {
        "AND": [0, 0, 0, 1],
        "OR": [0, 1, 1, 1],
        "XOR": [0, 1, 1, 0],
        "NOT": [1, 0, 1, 0],
        "CONST0": 0,
        "CONST1": 1,
    }
    for op, values in expected.items():
        assert np.all(out[op] == np.array(values)), op


def test_half_adder():
    nl, (a, b) = make_inputs(2)
    x = all_inputs(2)
    assert np.array_equal(bus_value(nl, blocks.half_adder(nl, a, b), x), x.sum(axis=1))


def test_full_adder():
    nl, (a, b, c) = make_inputs(3)
    x = all_inputs(3)
    assert np.array_equal(bus_value(nl, blocks.full_adder(nl, a, b, c), x), x.sum(axis=1))


@pytest.mark.parametrize("n, m", [(1, 1), (3, 3), (4, 2), (2, 5)])
def test_add(n, m):
    nl, wires = make_inputs(n + m)
    total = blocks.add(nl, wires[:n], wires[n:])
    x = all_inputs(n + m)
    a, b = x[:, :n] @ (1 << np.arange(n)), x[:, n:] @ (1 << np.arange(m))
    assert np.array_equal(bus_value(nl, total, x), a + b)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 9])
def test_popcount(n):
    nl, wires = make_inputs(n)
    x = all_inputs(n)
    assert np.array_equal(bus_value(nl, blocks.popcount(nl, wires), x), x.sum(axis=1))


@pytest.mark.parametrize("k", range(-2, 11))
def test_ge_const(k):
    nl, wires = make_inputs(3)
    result = blocks.ge_const(nl, wires, k)
    assert np.all(bus_value(nl, [result], all_inputs(3)) == (np.arange(8) >= k))

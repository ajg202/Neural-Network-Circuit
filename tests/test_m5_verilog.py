"""Milestone 5: the exported Verilog must compute the same thing as the netlist.

No Verilog tools needed: this reads the simple Verilog we write (one `assign`
or `wire x = ...;` per gate) and evaluates it in Python.
"""

import re
from pathlib import Path

import numpy as np
import pytest

from helpers import run
from nncircuit.compile import compile_qnet
from nncircuit.netlist import Netlist
from nncircuit.qnet import QNet
from nncircuit.verilog import to_verilog

ROOT = Path(__file__).parent.parent
NAME = r"[A-Za-z_]\w*"


def clean(name):
    return name.replace("[", "_").replace("]", "")


def run_verilog(text, values):
    """Evaluate a module. `values` maps input names to arrays of 0s and 1s."""
    module = re.fullmatch(rf"\s*module\s+({NAME})\s*\((.*?)\)\s*;(.*)endmodule\s*", text, re.DOTALL)
    assert module, "expected: module name(ports); ... endmodule"
    name, ports, body = module.groups()

    inputs, outputs = [], []
    for port in ports.split(","):
        match = re.fullmatch(rf"\s*(input|output)\s+(?:wire\s+)?({NAME})\s*", port)
        assert match, f"cannot read the port {port.strip()!r}"
        (inputs if match[1] == "input" else outputs).append(match[2])
    assert inputs == list(values)

    wires = {k: np.asarray(v, dtype=bool) for k, v in values.items()}
    wires |= {"1'b0": np.False_, "1'b1": np.True_}
    for line in filter(None, (s.strip() for s in body.split(";"))):
        match = re.fullmatch(rf"(wire|assign)\s+({NAME})\s*=\s*(.+)", line)
        assert match, f"cannot read the line {line!r}"
        kind, out, right = match.groups()
        assert out not in wires, f"{out} is defined twice"
        assert (kind == "assign") == (out in outputs), f"use wire for gates, assign for outputs: {line!r}"
        value = rf"({NAME}|1'b[01])"
        if two := re.fullmatch(rf"{value}\s*([&|^])\s*{value}", right):
            a, b = wires[two[1]], wires[two[3]]
            wires[out] = {"&": a & b, "|": a | b, "^": a ^ b}[two[2]]
        elif one := re.fullmatch(rf"(~?)\s*{value}", right):
            wires[out] = ~wires[one[2]] if one[1] else wires[one[2]]
        else:
            pytest.fail(f"cannot read the line {line!r}")
    return name, {out: wires[out] for out in outputs}


def assert_same(netlist, batch):
    x = np.random.default_rng(0).integers(0, 2, (batch, len(netlist.inputs)))
    expected = run(netlist, x)
    name, got = run_verilog(
        to_verilog(netlist, "my_circuit"),
        {clean(wire): x[:, i] for i, wire in enumerate(netlist.inputs)},
    )
    assert name == "my_circuit"
    assert list(got) == [clean(out) for out in netlist.outputs]
    for out in netlist.outputs:
        assert np.all(got[clean(out)] == expected[out]), out


@pytest.mark.parametrize("op", ["CONST0", "CONST1", "NOT", "AND", "OR", "XOR"])
def test_each_gate(op):
    nl = Netlist()
    x = [nl.input("x[0]"), nl.input("x[1]")]
    args = {"CONST0": [], "CONST1": [], "NOT": x[:1]}.get(op, x)
    nl.output("y[0]", nl.gate(op, *args))
    assert_same(nl, 20)


@pytest.mark.parametrize("path", [pytest.param(p, id=p.name) for p in sorted((ROOT / "models").glob("*.json"))])
def test_your_models(path):
    assert_same(compile_qnet(QNet.load(path)), 300)

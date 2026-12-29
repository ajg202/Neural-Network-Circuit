"""The finished plumbing. These pass from the start."""

from pathlib import Path

import numpy as np
import pytest

from nncircuit.netlist import Netlist
from nncircuit.qnet import Layer, QNet

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_gates_example_round_trips(tmp_path):
    nl = Netlist.load(EXAMPLES / "mux2.gates")
    nl.save(tmp_path / "copy.gates")
    copy = Netlist.load(tmp_path / "copy.gates")
    assert nl.inputs == ["a", "b", "sel"]
    assert nl.outputs == {"y": "result"}
    assert nl.counts() == {"AND": 2, "NOT": 1, "OR": 1}
    assert (copy.inputs, copy.gates, copy.outputs) == (nl.inputs, nl.gates, nl.outputs)


def test_generated_names_avoid_existing_wires():
    nl = Netlist()
    a = nl.input("n0")
    assert nl.gate("NOT", a) == "n1"


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty file"),
        ("input a", "must start with"),
        ("gates 1\ny = NOT a", "used before"),
        ("gates 1\ninput a\ninput a", "already defined"),
        ("gates 1\ninput a\ny = AND a", "takes 2"),
        ("gates 1\ninput a\ny = NAND a a", "unknown gate"),
        ("gates 1\ninput a\nwhat is this", "cannot parse"),
        ("gates 1\ninput 2bad", "invalid wire name"),
    ],
)
def test_bad_gates_files_are_rejected(text, message):
    with pytest.raises(ValueError, match=message):
        Netlist.loads(text)


def test_qnet_example_round_trips(tmp_path):
    net = QNet.load(EXAMPLES / "xor.qnet.json")
    net.save(tmp_path / "copy.qnet.json")
    copy = QNet.load(tmp_path / "copy.qnet.json")
    assert (copy.name, copy.n_inputs, copy.n_params) == ("xor", 2, 9)
    for a, b in zip(net.layers, copy.layers, strict=True):
        assert a.type == b.type
        assert np.array_equal(a.weights, b.weights)
        assert np.array_equal(a.bias, b.bias)


def test_qnet_rejects_floats_and_mismatched_layers():
    with pytest.raises(ValueError, match="integers"):
        Layer("threshold", [[0.5, 1.0]], [0])
    with pytest.raises(ValueError, match="expects 3 inputs"):
        QNet("bad", 2, [Layer("threshold", [[1, 1, 1]], [0])])


@pytest.mark.parametrize("rows, bits", [(1, 1), (2, 1), (3, 2), (8, 3), (9, 4), (27, 5)])
def test_argmax_output_width(rows, bits):
    assert Layer("argmax", np.ones((rows, 2), int), np.zeros(rows, int)).n_out_bits == bits

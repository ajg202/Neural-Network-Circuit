"""Milestone 1 (and argmax from Milestone 3): the circuit must equal the integer math."""

from pathlib import Path

import numpy as np
import pytest

from helpers import all_inputs, output_bits, run
from nncircuit.compile import compile_qnet
from nncircuit.evaluate import evaluate
from nncircuit.qnet import Layer, QNet

EXAMPLES = Path(__file__).parent.parent / "examples"


def random_layer(rng, kind, n_out, n_in, limit):
    weights = rng.integers(-limit, limit + 1, (n_out, n_in))
    return Layer(kind, weights, rng.integers(-3, 4, n_out))


def assert_circuit_matches(net):
    x = all_inputs(net.n_inputs)
    expected = evaluate(net, x)
    out = run(compile_qnet(net), x)
    assert np.array_equal(output_bits(out, expected.shape[1], len(x)), expected)


def test_evaluate_xor():
    net = QNet.load(EXAMPLES / "xor.qnet.json")
    assert evaluate(net, all_inputs(2)).tolist() == [[0], [1], [1], [0]]


def test_evaluate_argmax():
    # scores are (0, x0, 2*x1), so the winners are 0, 1, 2, 2; the first is a tie
    net = QNet("argmax", 2, [Layer("argmax", [[0, 0], [1, 0], [0, 2]], [0, 0, 0])])
    assert evaluate(net, all_inputs(2)).tolist() == [[0, 0], [1, 0], [0, 1], [0, 1]]


def test_compile_xor():
    assert_circuit_matches(QNet.load(EXAMPLES / "xor.qnet.json"))


@pytest.mark.parametrize("seed", range(5))
def test_compile_ternary_network(seed):
    rng = np.random.default_rng(seed)
    layers = [random_layer(rng, "threshold", 6, 8, 1), random_layer(rng, "threshold", 3, 6, 1)]
    assert_circuit_matches(QNet("random", 8, layers))


@pytest.mark.parametrize("seed", range(5))
def test_compile_larger_weights(seed):
    rng = np.random.default_rng(seed)
    assert_circuit_matches(QNet("random", 6, [random_layer(rng, "threshold", 5, 6, 7)]))


@pytest.mark.parametrize("bias", [-100, 0, 100])
def test_compile_neuron_with_no_connections(bias):
    assert_circuit_matches(QNet("constant", 2, [Layer("threshold", [[0, 0]], [bias])]))


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 8])
def test_compile_argmax(rows):
    rng = np.random.default_rng(rows)
    layers = [random_layer(rng, "threshold", 5, 6, 1), random_layer(rng, "argmax", rows, 5, 2)]
    assert_circuit_matches(QNet("random", 6, layers))

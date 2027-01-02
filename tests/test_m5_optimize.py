"""Milestone 5: a smaller circuit must still give exactly the same answers."""

from pathlib import Path

import numpy as np
import pytest

from helpers import all_inputs, run
from nncircuit import optimize
from nncircuit.compile import compile_qnet
from nncircuit.netlist import Netlist
from nncircuit.qnet import Layer, QNet

PASSES = ["fold_constants", "share_gates", "remove_dead"]
MODELS = Path(__file__).parent.parent / "models"


def assert_same_behavior(old, new, x):
    assert new.inputs == old.inputs
    assert list(new.outputs) == list(old.outputs)
    before, after = run(old, x), run(new, x)
    for name in old.outputs:
        assert np.all(before[name] == after[name]), name


def random_circuit(seed):
    rng = np.random.default_rng(seed)
    hidden = Layer("threshold", rng.integers(-2, 3, (6, 7)), rng.integers(-3, 4, 6))
    output = Layer("argmax", rng.integers(-1, 2, (5, 6)), rng.integers(-3, 4, 5))
    return compile_qnet(QNet("random", 7, [hidden, output]))


@pytest.mark.parametrize("name", PASSES)
@pytest.mark.parametrize("seed", range(3))
def test_random_networks(name, seed):
    old = random_circuit(seed)
    new = getattr(optimize, name)(old)
    assert_same_behavior(old, new, all_inputs(7))
    assert new.counts().total() <= old.counts().total()


@pytest.mark.parametrize("name", PASSES)
@pytest.mark.parametrize("path", [pytest.param(p, id=p.name) for p in sorted(MODELS.glob("*.json"))])
def test_your_models(name, path):
    old = compile_qnet(QNet.load(path))
    x = np.random.default_rng(0).integers(0, 2, (300, len(old.inputs)))
    assert_same_behavior(old, getattr(optimize, name)(old), x)


@pytest.mark.parametrize("op", ["AND", "OR", "XOR"])
@pytest.mark.parametrize("constant", ["CONST0", "CONST1"])
@pytest.mark.parametrize("constant_first", [False, True])
def test_fold_each_rule(op, constant, constant_first):
    old = Netlist()
    a, c = old.input("x[0]"), old.gate(constant)
    old.output("y", old.gate(op, *((c, a) if constant_first else (a, c))))
    new = optimize.fold_constants(old)
    assert_same_behavior(old, new, all_inputs(1))
    assert new.counts()[op] == 0


@pytest.mark.parametrize("constant", ["CONST0", "CONST1"])
def test_fold_not(constant):
    old = Netlist()
    old.input("x[0]")
    old.output("y", old.gate("NOT", old.gate(constant)))
    new = optimize.fold_constants(old)
    assert_same_behavior(old, new, all_inputs(1))
    assert new.counts()["NOT"] == 0


def test_fold_leaves_no_gate_reading_a_constant():
    new = optimize.fold_constants(random_circuit(0))
    constants = {g.out for g in new.gates if g.op.startswith("CONST")}
    assert not [g for g in new.gates if constants & set(g.args)]


def test_share_leaves_no_duplicates():
    new = optimize.share_gates(random_circuit(0))
    keys = [(g.op, tuple(sorted(g.args))) for g in new.gates]
    assert len(keys) == len(set(keys))


def test_remove_dead_leaves_only_used_gates():
    new = optimize.remove_dead(random_circuit(0))
    used = set(new.outputs.values()) | {w for g in new.gates for w in g.args}
    assert all(g.out in used for g in new.gates)

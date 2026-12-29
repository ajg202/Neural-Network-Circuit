"""Milestones 2 and 3: checks every network you save in models/.

Any models/*.qnet.json must compile to a circuit that matches its integer math.
Any models/lines*.qnet.json must also solve the 3x3 line task perfectly.
"""

from pathlib import Path

import numpy as np
import pytest

from helpers import all_inputs, output_bits, run
from nncircuit.compile import compile_qnet
from nncircuit.evaluate import evaluate
from nncircuit.qnet import QNet

MODELS = Path(__file__).parent.parent / "models"
LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
]  # fmt: skip


def models(pattern):
    return [pytest.param(p, id=p.name) for p in sorted(MODELS.glob(pattern))]


@pytest.mark.parametrize("path", models("*.qnet.json"))
def test_circuit_matches_model(path):
    net = QNet.load(path)
    if net.n_inputs <= 12:
        x = all_inputs(net.n_inputs)
    else:
        x = np.random.default_rng(0).integers(0, 2, (2000, net.n_inputs))
    expected = evaluate(net, x)
    out = run(compile_qnet(net), x)
    assert np.array_equal(output_bits(out, expected.shape[1], len(x)), expected)


@pytest.mark.parametrize("path", models("lines*.qnet.json"))
def test_lines_model_is_perfect(path):
    x = all_inputs(9)
    expected = np.any([x[:, line].all(axis=1) for line in LINES], axis=0)
    wrong = int((evaluate(QNet.load(path), x)[:, 0] != expected).sum())
    assert wrong == 0, f"{wrong} of 512 grids are wrong"

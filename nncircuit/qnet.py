"""The QNet data structure and the .qnet.json file format (docs/FORMATS.md).

This file is finished plumbing: you should not need to change it until
Milestone 4, when you extend the format for a transformer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LAYER_TYPES = ("threshold", "argmax")


@dataclass
class Layer:
    """scores = weights @ x + bias, followed by the operation named in `type`."""

    type: str
    weights: np.ndarray  # integers, shape (n_out, n_in)
    bias: np.ndarray  # integers, shape (n_out,)

    def __post_init__(self) -> None:
        if self.type not in LAYER_TYPES:
            raise ValueError(f"unknown layer type {self.type!r}")
        self.weights = _as_integers(self.weights, "weights")
        self.bias = _as_integers(self.bias, "bias")
        if self.weights.ndim != 2 or 0 in self.weights.shape:
            raise ValueError("weights must be a non-empty 2-D matrix")
        if self.bias.shape != (self.weights.shape[0],):
            raise ValueError("bias needs exactly one entry per row of weights")

    @property
    def n_in(self) -> int:
        return self.weights.shape[1]

    @property
    def n_out_bits(self) -> int:
        """Bits this layer outputs: one per neuron, or a binary index for argmax."""
        rows = self.weights.shape[0]
        return rows if self.type == "threshold" else max(1, (rows - 1).bit_length())


@dataclass
class QNet:
    name: str
    n_inputs: int
    layers: list[Layer]

    def __post_init__(self) -> None:
        if not self.layers:
            raise ValueError("a qnet needs at least one layer")
        width = self.n_inputs
        for i, layer in enumerate(self.layers):
            if layer.n_in != width:
                raise ValueError(f"layer {i} expects {layer.n_in} inputs but gets {width}")
            if layer.type == "argmax" and i != len(self.layers) - 1:
                raise ValueError("argmax is only allowed as the last layer")
            width = layer.n_out_bits

    @property
    def n_params(self) -> int:
        return sum(layer.weights.size + layer.bias.size for layer in self.layers)

    def save(self, path: str | Path) -> None:
        # One matrix row per line, so files stay readable and diff well on GitHub.
        layers = []
        for layer in self.layers:
            rows = ",\n        ".join(json.dumps(row) for row in layer.weights.tolist())
            layers.append(
                "    {\n"
                f'      "type": {json.dumps(layer.type)},\n'
                f'      "weights": [\n        {rows}\n      ],\n'
                f'      "bias": {json.dumps(layer.bias.tolist())}\n'
                "    }"
            )
        text = (
            "{\n"
            '  "format": "qnet",\n'
            '  "version": 1,\n'
            f'  "name": {json.dumps(self.name)},\n'
            f'  "n_inputs": {self.n_inputs},\n'
            '  "layers": [\n' + ",\n".join(layers) + "\n  ]\n}\n"
        )
        Path(path).write_text(text, encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: str | Path) -> QNet:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "qnet" or data.get("version") != 1:
            raise ValueError("not a version 1 qnet file")
        layers = [Layer(d["type"], d["weights"], d["bias"]) for d in data["layers"]]
        return cls(data["name"], data["n_inputs"], layers)


def _as_integers(values, what: str) -> np.ndarray:
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{what} must be integers; quantize before exporting")
    return array.astype(np.int64)

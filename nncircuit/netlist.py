"""The Netlist data structure and the .gates file format (docs/FORMATS.md).

This file is finished plumbing: you should not need to change it.

    nl = Netlist()
    a, b = nl.input("a"), nl.input("b")
    nl.output("y", nl.gate("XOR", a, b))
    nl.save("xor.gates")

Every wire is just a string name. `input` and `gate` return that name so you
can pass it to the next gate.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ARITY = {"CONST0": 0, "CONST1": 0, "NOT": 1, "AND": 2, "OR": 2, "XOR": 2}

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\[\d+\])?")


@dataclass(frozen=True)
class Gate:
    out: str
    op: str
    args: tuple[str, ...]


class Netlist:
    """Gates in topological order: a gate may only read wires that already exist."""

    def __init__(self) -> None:
        self.inputs: list[str] = []
        self.gates: list[Gate] = []
        self.outputs: dict[str, str] = {}  # output name -> wire that drives it
        self._wires: set[str] = set()
        self._next_id = 0

    def input(self, name: str) -> str:
        self._define(name)
        self.inputs.append(name)
        return name

    def gate(self, op: str, *args: str, name: str | None = None) -> str:
        if op not in ARITY:
            raise ValueError(f"unknown gate {op!r}, expected one of {sorted(ARITY)}")
        if len(args) != ARITY[op]:
            raise ValueError(f"{op} takes {ARITY[op]} input(s), got {len(args)}")
        for wire in args:
            self._require(wire)
        if name is None:
            name = self._fresh_name()
        self._define(name)
        self.gates.append(Gate(name, op, args))
        return name

    def output(self, name: str, wire: str) -> None:
        _check_name(name)
        if name in self.outputs:
            raise ValueError(f"output {name!r} is already defined")
        self._require(wire)
        self.outputs[name] = wire

    def counts(self) -> Counter[str]:
        """How many gates of each type the circuit uses."""
        return Counter(g.op for g in self.gates)

    def dumps(self) -> str:
        lines = ["gates 1"]
        lines += [f"input {name}" for name in self.inputs]
        lines += [" ".join([g.out, "=", g.op, *g.args]) for g in self.gates]
        lines += [f"output {name} = {wire}" for name, wire in self.outputs.items()]
        return "\n".join(lines) + "\n"

    @classmethod
    def loads(cls, text: str) -> Netlist:
        nl = cls()
        seen_header = False
        for number, raw in enumerate(text.splitlines(), start=1):
            tokens = raw.split("#", 1)[0].split()
            if not tokens:
                continue
            try:
                if not seen_header:
                    if tokens != ["gates", "1"]:
                        raise ValueError("file must start with 'gates 1'")
                    seen_header = True
                elif tokens[0] == "input" and len(tokens) == 2:
                    nl.input(tokens[1])
                elif tokens[0] == "output" and len(tokens) == 4 and tokens[2] == "=":
                    nl.output(tokens[1], tokens[3])
                elif len(tokens) >= 3 and tokens[1] == "=":
                    nl.gate(tokens[2], *tokens[3:], name=tokens[0])
                else:
                    raise ValueError(f"cannot parse {raw.strip()!r}")
            except ValueError as error:
                raise ValueError(f"line {number}: {error}") from None
        if not seen_header:
            raise ValueError("empty file: expected 'gates 1'")
        return nl

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.dumps(), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: str | Path) -> Netlist:
        return cls.loads(Path(path).read_text(encoding="utf-8"))

    def _define(self, name: str) -> None:
        _check_name(name)
        if name in self._wires:
            raise ValueError(f"wire {name!r} is already defined")
        self._wires.add(name)

    def _require(self, wire: str) -> None:
        if wire not in self._wires:
            raise ValueError(f"wire {wire!r} is used before it is defined")

    def _fresh_name(self) -> str:
        while True:
            name = f"n{self._next_id}"
            self._next_id += 1
            if name not in self._wires:
                return name


def _check_name(name: str) -> None:
    if name in ("input", "output") or not _NAME.fullmatch(name):
        raise ValueError(f"invalid wire name {name!r}")

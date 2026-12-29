"""Milestone 0: arithmetic built from gates.

Each function adds gates to `nl` and returns the resulting wire names. A bus is
a list of wires, least significant bit first, representing an unsigned number.
"""

from nncircuit.netlist import Netlist


def half_adder(nl: Netlist, a: str, b: str) -> tuple[str, str]:
    """Add two bits. Returns (sum, carry)."""
    raise NotImplementedError("M0: half_adder")


def full_adder(nl: Netlist, a: str, b: str, c: str) -> tuple[str, str]:
    """Add three bits. Returns (sum, carry)."""
    raise NotImplementedError("M0: full_adder")


def add(nl: Netlist, a: list[str], b: list[str]) -> list[str]:
    """Add two buses, which may differ in length, without ever overflowing."""
    raise NotImplementedError("M0: add")


def popcount(nl: Netlist, bits: list[str]) -> list[str]:
    """Count how many of `bits` are 1. Returns the count as a bus."""
    raise NotImplementedError("M0: popcount")


def ge_const(nl: Netlist, bus: list[str], k: int) -> str:
    """One wire that is 1 when bus >= k.

    `k` is known while you build the circuit, so it should cost no gates of its
    own. It may be negative, or larger than the bus can represent.
    """
    raise NotImplementedError("M0: ge_const")

"""Milestone 0: arithmetic built from gates.

Each function adds gates to `nl` and returns the resulting wire names. A bus is
a list of wires, least significant bit first, representing an unsigned number.
"""

from nncircuit.netlist import Netlist


def half_adder(nl: Netlist, a: str, b: str) -> tuple[str, str]:
    """Add two bits. Returns (sum, carry)."""
    sum_wire = nl.gate("XOR", a, b)
    carry_wire = nl.gate("AND", a, b)
    return sum_wire, carry_wire


def full_adder(nl: Netlist, a: str, b: str, c: str) -> tuple[str, str]:
    """Add three bits. Returns (sum, carry)."""
    a_xor_b = nl.gate("XOR", a, b)
    sum_wire = nl.gate("XOR", a_xor_b, c)
    carry_wire = nl.gate("OR", nl.gate("AND", a_xor_b, c), nl.gate("AND", a, b))
    return sum_wire, carry_wire


def add(nl: Netlist, a: list[str], b: list[str]) -> list[str]:
    """Add two buses, which may differ in length, without ever overflowing."""
    result = []
    max_len = max(len(a), len(b))
    padded_a = a + [nl.gate("CONST0")] * (max_len - len(a))
    padded_b = b + [nl.gate("CONST0")] * (max_len - len(b))
    carry = nl.gate("CONST0")

    for bit_a, bit_b in zip(padded_a, padded_b):
        sum_bit, carry = full_adder(nl, bit_a, bit_b, carry)
        result.append(sum_bit)

    result.append(carry)
    return result


def popcount(nl: Netlist, bits: list[str]) -> list[str]:
    """Count how many of `bits` are 1. Returns the count as a bus."""
    if len(bits) == 0:
        return [nl.gate("CONST0")]      # a bus holding zero
    if len(bits) == 1:
        return [bits[0]]      # the count of one bit is...?
    middle = len(bits) // 2
    left = popcount(nl, bits[:middle])
    right = popcount(nl, bits[middle:])
    return add(nl, left, right)


def ge_const(nl: Netlist, bus: list[str], k: int) -> str:
    """One wire that is 1 when bus >= k.

    `k` is known while you build the circuit, so it should cost no gates of its
    own. It may be negative, or larger than the bus can represent.
    """

    if k <= 0:
        return nl.gate("CONST1")    # every bus is >= 0, so always true

    if k >= 1 << len(bus):
        return nl.gate("CONST0")    # bus can't represent k, so always false

    ge = nl.gate("CONST1")  # start with True, and AND it with every bit check
    for i, bit in enumerate(bus):
        if k & (1 << i):
            ge = nl.gate("AND", ge, bit)
        else:
            ge = nl.gate("OR", ge, bit)
    return ge

def mux(nl: Netlist, sel: str, a: str, b: str) -> str:
    """One wire that equals a when sel is 0, and b when sel is 1."""
    not_sel = nl.gate("NOT", sel)
    a_and_not_sel = nl.gate("AND", a, not_sel)
    b_and_sel = nl.gate("AND", b, sel)
    return nl.gate("OR", a_and_not_sel, b_and_sel)


def greater(nl: Netlist, a: list[str], b: list[str]) -> str:
    """One wire that is 1 when bus a > bus b. Both have the same length."""
    gt = nl.gate("CONST0")
    for bit_a, bit_b in zip(a, b):
        different = nl.gate("XOR", bit_a, bit_b)          # one gate: 1 when the bits differ
        gt = mux(nl, different, gt, bit_a)
    return gt
"""Milestone 0: run a circuit."""

from nncircuit.netlist import Netlist


def simulate(netlist: Netlist, inputs: dict) -> dict:
    """Return the value of every output, given a value for every input.

    `inputs` maps input name -> value, and the result maps output name -> value.
    A value is 0 or 1, or a NumPy integer array of 0s and 1s. If you stick to
    operators that work on both, the same code can test thousands of input
    combinations in one pass.
    """
    values = dict(inputs)

    for gate in netlist.gates:
        if gate.op == "AND":
            a = values[gate.args[0]]
            b = values[gate.args[1]]
            values[gate.out] = a & b
        elif gate.op == "OR":
            a = values[gate.args[0]]
            b = values[gate.args[1]]
            values[gate.out] = a | b
        elif gate.op == "XOR":
            a = values[gate.args[0]]
            b = values[gate.args[1]]
            values[gate.out] = a ^ b
        elif gate.op == "NOT":
            a = values[gate.args[0]]
            values[gate.out] = 1 - a
        elif gate.op == "CONST0":
            values[gate.out] = 0
        elif gate.op == "CONST1":
            values[gate.out] = 1

    results = {name: values[wire] for name, wire in netlist.outputs.items()}
    return results

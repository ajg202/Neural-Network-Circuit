"""Milestone 5: make circuits smaller without changing what they compute.

Each pass reads one netlist and builds a new, smaller one. Inputs and output
names must stay the same.
"""

from nncircuit.netlist import Netlist


def simplify(new, op, args, zero, one):
    """Return a wire for this gate's answer, adding a gate only if needed."""
    if op == "CONST0":
        return zero
    if op == "CONST1":
        return one
    if op == "NOT":
        if args[0] == zero:
            return one
        if args[0] == one:
            return zero
        return new.gate("NOT", args[0])

    x, other = args
    if x in (zero, one):            # if there's a constant, make it `other`
        x, other = other, x

    if op == "AND":
        if other == zero:
            return other
        if other == one:
            return x

    if op == "OR":
        if other == zero:
            return x
        if other == one:
            return one

    if op == "XOR":
        if other == zero:
            return x
        if other == one:
            return simplify(new, "NOT", [x], zero, one)

    return new.gate(op, x, other)   # no constant involved, so keep the gate


def fold_constants(old: Netlist) -> Netlist:
    """Remove gates whose answer is known because an input is constant."""
    new = Netlist()
    wire = {}                       # old wire name -> new wire name
    for name in old.inputs:
        wire[name] = new.input(name)
    zero = new.gate("CONST0")
    one = new.gate("CONST1")

    for gate in old.gates:
        args = [wire[a] for a in gate.args]
        wire[gate.out] = simplify(new, gate.op, args, zero, one)

    for name, w in old.outputs.items():
        new.output(name, wire[w])
    return new


def share_gates(old: Netlist) -> Netlist:
    """Where several gates have the same type and inputs, keep only one."""
    new = Netlist()
    wire = {}                       # old wire name -> new wire name
    seen = {}                       # key -> wire of the gate already built
    for name in old.inputs:
        wire[name] = new.input(name)

    for gate in old.gates:
        args = [wire[a] for a in gate.args]
        key = (gate.op, tuple(args))
        if key not in seen:
            seen[key] = new.gate(gate.op, *args)      # build the gate
        wire[gate.out] = seen[key]     # the wire to use from now on

    for name, w in old.outputs.items():
        new.output(name, wire[w])
    return new


def remove_dead(old: Netlist) -> Netlist:
    """Remove gates that no output depends on."""
    needed = set(old.outputs.values())  # wires the outputs use
    for gate in reversed(old.gates):
        if gate.out in needed:
            needed.update(gate.args)   # adds several items to the set

    new = Netlist()
    for name in old.inputs:
        new.input(name)                     # keep every input, even unused ones
    for gate in old.gates:
        if gate.out in needed:
            new.gate(gate.op, *gate.args, name=gate.out)
    for name, w in old.outputs.items():
        new.output(name, w)
    return new

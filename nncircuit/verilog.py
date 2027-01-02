"""Milestone 5: export to Verilog, so real hardware tools can read the circuit."""

from nncircuit.netlist import Netlist


SYMBOLS = {"AND": "&", "OR": "|", "XOR": "^"}


def clean(name):
    """Turn x[0] into x_0."""
    return name.replace("[", "_").replace("]", "")


def expression(gate):
    """The right-hand side for one gate, like 'a & b'."""
    args = [clean(a) for a in gate.args]
    if gate.op == "CONST0":
        return "1'b0"
    if gate.op == "CONST1":
        return "1'b1"
    if gate.op == "NOT":
        return f"~{args[0]}"                                         # one input with a ~ in front
    return f"{args[0]} {SYMBOLS[gate.op]} {args[1]}"           # two inputs with a symbol between them


def to_verilog(netlist: Netlist, module_name: str) -> str:
    """Return a combinational Verilog module equivalent to `netlist`."""
    ports = [f"input {clean(name)}" for name in netlist.inputs]
    ports += [f"output {clean(name)}" for name in netlist.outputs]

    lines = [f"module {module_name}({', '.join(ports)});"]
    for gate in netlist.gates:
        lines.append(f"  wire {clean(gate.out)} = {expression(gate)};")        # "  wire ... = ...;"
    for name, wire in netlist.outputs.items():
        lines.append(f"  assign {clean(name)} = {clean(wire)};")        # "  assign ... = ...;"
    lines.append("endmodule")
    return "\n".join(lines) + "\n"

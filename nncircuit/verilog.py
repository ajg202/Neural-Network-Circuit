"""Milestone 5: export to Verilog, so real hardware tools can read the circuit."""

from nncircuit.netlist import Netlist


def to_verilog(netlist: Netlist, module_name: str) -> str:
    """Return a combinational Verilog module equivalent to `netlist`."""
    raise NotImplementedError("M5: to_verilog")

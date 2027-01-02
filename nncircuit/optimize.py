"""Milestone 5: make circuits smaller without changing what they compute.

Each pass reads one netlist and builds a new, smaller one. Inputs and output
names must stay the same.
"""

from nncircuit.netlist import Netlist


def fold_constants(old: Netlist) -> Netlist:
    """Remove gates whose answer is known because an input is constant."""
    raise NotImplementedError("M5: fold_constants")


def share_gates(old: Netlist) -> Netlist:
    """Where several gates have the same type and inputs, keep only one."""
    raise NotImplementedError("M5: share_gates")


def remove_dead(old: Netlist) -> Netlist:
    """Remove gates that no output depends on."""
    raise NotImplementedError("M5: remove_dead")

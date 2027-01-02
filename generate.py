"""Write names using only a logic circuit: no weights, no arithmetic, just gates."""

from pathlib import Path

from nncircuit.compile import compile_qnet
from nncircuit.netlist import Netlist
from nncircuit.optimize import share_gates, fold_constants, remove_dead
from nncircuit.qnet import QNet
from nncircuit.simulate import simulate
from nncircuit.verilog import to_verilog

CHARS = ".abcdefghijklmnopqrstuvwxyz"

# compile the network once and save the circuit
Path("build").mkdir(exist_ok=True)
circuit = compile_qnet(QNet.load("models/names.qnet.json"))
circuit = remove_dead(share_gates(fold_constants(circuit)))
circuit.save("build/names.gates")
Path("build/names.v").write_text(to_verilog(circuit, "names"))

# from here on, only the circuit is used
circuit = Netlist.load("build/names.gates")
print("gates:", circuit.counts().total())


def next_char(context):
    """Ask the circuit which character comes after these three."""
    inputs = {f"x[{i}]": 0 for i in range(81)}
    for position, char in enumerate(context):
        inputs[f"x[{position * 27 + char}]"] = 1
    outputs = simulate(circuit, inputs)
    return sum(outputs[f"y[{i}]"] << i for i in range(5))


for first in range(1, 27):
    context = [0, 0, first]
    name = CHARS[first]
    while len(name) < 12:
        char = next_char(context)
        if char == 0:
            break
        name += CHARS[char]
        context = context[1:] + [char]
    print(name)
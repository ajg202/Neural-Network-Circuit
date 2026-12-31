from nncircuit.compile import threshold_neuron
from nncircuit.netlist import Netlist
from nncircuit.simulate import simulate
from nncircuit.compile import compile_qnet
from nncircuit.qnet import QNet

nl = Netlist.loads("""
gates 1
input a
input b
t = AND a b
output y = t
""")

print(simulate(nl, {"a": 1, "b": 1}))

nl = Netlist()
a = nl.input("a")
b = nl.input("b")
nl.output("y", threshold_neuron(nl, [a, b], [1, -1], -1))

for va in (0, 1):
    for vb in (0, 1):
        print(va, vb, simulate(nl, {"a": va, "b": vb}))

circuit = compile_qnet(QNet.load("models/lines_by_hand.qnet.json"))
print(circuit.counts(), circuit.counts().total())
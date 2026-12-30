from netlist import Netlist
from simulate import simulate

nl = Netlist.loads("""
gates 1
input a
input b
t = AND a b
output y = t
""")

print(simulate(nl, {"a": 1, "b": 1}))
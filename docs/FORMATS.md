# File formats

The project is a compiler, and like any compiler it has an input language and an output language:

```
PyTorch model ──export──▶ .qnet.json ──compile──▶ .gates ──export──▶ .v (Verilog)
  (floats)                (integers)            (logic only)        (real hardware tools)
```

Keeping the stages in separate files means you can test each one alone, and write a file by hand before you have the code that generates it.

## Conventions used everywhere

- A **bit** is `0` or `1`, including activations. Not `-1`/`+1`, which many papers use.
- A **bus** is a list of wires representing an unsigned number, **least significant bit first**. The bus `[1, 1, 0]` is 3.
- Bus wires are named `x[0]`, `x[1]`, and so on. `x[0]` is the least significant bit.

## `.qnet.json`: a quantized network

All weights and biases are integers. Example: [`examples/xor.qnet.json`](../examples/xor.qnet.json).

| Field | Meaning |
|---|---|
| `format`, `version` | Always `"qnet"` and `1` |
| `name` | Any label |
| `n_inputs` | Number of input bits |
| `layers` | List of layers, applied in order |

Each layer has a `type`, a `weights` matrix with one row per neuron, and a `bias` with one entry per neuron. Every layer computes `scores = weights @ x + bias`, then:

| `type` | Output |
|---|---|
| `threshold` | One bit per neuron: `1` if `score >= 0`, else `0` |
| `argmax` | The index of the largest score, as a bus. Ties go to the lowest index. Last layer only. |

Eight scores produce a 3-bit index; 27 scores produce a 5-bit index.

There is no embedding layer because you don't need one: a one-hot input times a weight matrix is an embedding lookup.

Version 1 covers Milestones 1 to 3. A transformer needs more (attention, multi-bit activations), and designing version 2 is part of Milestone 4.

## `.gates`: a logic circuit

Plain text, one item per line. `#` starts a comment. Example: [`examples/mux2.gates`](../examples/mux2.gates).

```
gates 1                  first line: format name and version
input a                  declare an input wire
input b
t = AND a b              wire = GATE inputs...
output y = t             name an output and the wire that drives it
```

| Gate | Inputs |
|---|---|
| `CONST0`, `CONST1` | 0 |
| `NOT` | 1 |
| `AND`, `OR`, `XOR` | 2 |

Two rules make the format easy to work with:

1. **Every wire is defined exactly once.**
2. **A wire must be defined before it is used.** So there are no loops, the circuit has no memory, and you can simulate it by walking the file from top to bottom.

Compiled networks name their inputs `x[0]`, `x[1]`, ... and their outputs `y[0]`, `y[1]`, ...

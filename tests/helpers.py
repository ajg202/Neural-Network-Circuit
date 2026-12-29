import numpy as np

from nncircuit.simulate import simulate


def all_inputs(n: int) -> np.ndarray:
    """Every n-bit input, one per row. Column 0 is the least significant bit."""
    return (np.arange(2**n)[:, None] >> np.arange(n)) & 1


def run(netlist, x: np.ndarray, prefix: str = "x") -> dict:
    """Simulate a batch of inputs, feeding column i to the wire prefix[i]."""
    return simulate(netlist, {f"{prefix}[{i}]": x[:, i] for i in range(x.shape[1])})


def output_bits(outputs: dict, n: int, batch: int) -> np.ndarray:
    """Collect y[0]..y[n-1] into an array of shape (batch, n)."""
    # broadcast_to handles outputs that are constant, whose value may be a plain int
    return np.stack([np.broadcast_to(outputs[f"y[{i}]"], batch) for i in range(n)], axis=1)

# Gameplan

## Train your own, or use an open-source model?

**Train your own.** For this project the training is part of the circuit design:

- **You choose what the circuit has to do.** Most open models use float weights, softmax and layer normalization, all of which are expensive in gates. If you train the network, you can leave those out from the start.
- **Quantizing afterwards loses accuracy**, especially down to 1 or 2 bits in a tiny model. Training with quantization in the loop avoids most of that.
- **It's cheap.** At thousands of parameters, training takes seconds to minutes on a laptop.
- **You can pick tasks small enough to check completely**, which you can never do with a borrowed model.

Open source is still useful here for data and ideas. Use the `names.txt` dataset from Karpathy's [makemore](https://github.com/karpathy/makemore) in Milestone 3, and read [nanoGPT](https://github.com/karpathy/nanoGPT) before Milestone 4. Once your compiler works, converting someone else's small model is a good stretch goal.

## The central idea

A neuron computes `w1*x1 + w2*x2 + ... + bias >= 0`. Suppose every `x` is a bit and every weight is -1, 0 or 1. Then:

| Neural network | Circuit |
|---|---|
| Multiply by a weight | A wire, no wire, or a NOT gate |
| Sum | Counting how many wires are 1 |
| Bias and activation | Comparing that count to a constant |

That is the whole trick. Every milestone either builds one of those pieces or deals with something that doesn't fit the table.

## How to work

The file loading and tests are written for you. The functions that raise `NotImplementedError` are yours. For each one: read its docstring, work out a small case on paper, write it, then run that milestone's tests:

```
python -m pytest tests/test_m0_blocks.py
```

Hints are folded up. Try the problem before opening them.

---

## Milestone 0: Gates

**Learn:** boolean logic, binary addition, how circuits are simulated.
**Write:** `simulate.py`, then `blocks.py` from top to bottom.
**Done when:** `test_m0_blocks.py` passes.

1. Open [`examples/mux2.gates`](../examples/mux2.gates) and trace it by hand for one input.
2. Write `simulate`. The file order guarantees a gate's inputs are ready when you reach it.
3. Write the truth table for adding two bits. Which gate is the sum column? Which is the carry?
4. Build each block from the one before: half adder, full adder, multi-bit add, popcount.
5. Write `ge_const`. This is the hardest one.

<details><summary>Hint: popcount</summary>

A full adder is already a popcount of three bits. For more bits, split the list in half, count each half, and add the two results. Later, look up "Wallace tree" for a smaller version.
</details>

<details><summary>Hint: ge_const</summary>

Walk from the least significant bit to the most significant, keeping one wire that means "the bits so far are >= the same bits of k". At each step, what does the new bit do to that answer if k's bit is 0? If it's 1? You need just one gate per bit.
</details>

## Milestone 1: The compiler

**Learn:** how a neuron becomes gates, and how to test a compiler.
**Write:** `evaluate.py`, then `threshold_neuron` and `compile_qnet` in `compile.py`.
**Done when:** `test_m1_compile.py` passes, except for `test_compile_argmax`, which belongs to Milestone 3.

1. Work through [`examples/xor.qnet.json`](../examples/xor.qnet.json) on paper. Why does XOR need two layers?
2. Write `evaluate` with plain NumPy. It is your definition of the right answer.
3. Write `threshold_neuron` for weights of -1, 0 and 1, then for any integer.
4. Write `compile_qnet`.
5. **Design a network by hand.** The task is to output 1 if a 3x3 grid has three in a row. Work out weights for a 9 → 8 → 1 network, save it as `models/lines_by_hand.qnet.json`, and run `test_models.py`. It checks all 512 grids.

Write down the gate count of your hand-made circuit (`netlist.counts()`). You'll want it in the next milestone.

<details><summary>Hint: negative weights without negative numbers</summary>

For a bit, `-x = NOT(x) - 1`. So you can replace every negative weight with a NOT gate and a correction to the constant. Everything left is an unsigned count.
</details>

<details><summary>Hint: weights bigger than 1</summary>

Multiplying by 2 shifts a number by one position, which costs no gates. So `5*x` is `x` in the ones place plus `x` in the fours place.
</details>

## Milestone 2: Your first trained network

**Learn:** training with quantized weights.
**Write:** `train/train_lines.py`.
**Done when:** `models/lines.qnet.json` passes `test_models.py`: 512 out of 512.

The difficulty is that rounding has a gradient of zero, so ordinary training can't learn through it. The standard fix is the **straight-through estimator**: use the rounded value going forward, but pretend the rounding wasn't there going backward.

```python
w_used = w + (w.round() - w).detach()
```

Work out why that line does what it claims before you use it. The step activation needs the same treatment.

Then compare gate counts with your hand-made circuit. In a trial run while planning this project, a hand-designed circuit took 77 gates, and trained networks that were just as perfect took 2,600 or more. Why would training find something so much bigger? That question drives Milestone 5.

<details><summary>Hint: training gets stuck with dozens of grids wrong</summary>

That is what happened in the trial run too. Four changes fixed it together:

- **Go wider.** Networks with 16 or 32 hidden neurons stalled. 96 or more worked.
- **Harden gradually.** Start with float weights and sigmoid activations. Once that learns the task, blend slowly from the float values to the rounded ones, then finish training fully quantized.
- **Start the hidden biases between -3 and 0**, chosen at random, instead of at 0. Then neurons begin by looking for several cells at once.

- **Check the rounded network often**, about every 10 steps, and stop as soon as it is perfect. The number wrong jumps around, so rare checks miss the good moments.

With 128 hidden neurons and all four changes, all 8 trial runs reached 512 out of 512 in under a minute.
</details>

<details><summary>Hint: off-by-one at the threshold</summary>

Scores are integers, so a score of 0 means "yes" and -1 means "no". Put the center of your sigmoid halfway between, at -0.5.
</details>

## Milestone 3: A character-level language model

**Learn:** language modeling, and handling an output with more than two choices.
**Write:** `argmax` in `compile.py`, then a new `train/train_names.py`.
**Done when:** a pure logic circuit generates names one character at a time.

The model reads the last 3 characters and predicts the next one:

| Piece | Size |
|---|---|
| Alphabet | 27 (a to z, plus one symbol for start and end) |
| Input | 3 characters, one-hot: 81 bits |
| Hidden layer | 64 threshold neurons |
| Output | argmax over 27 scores: a 5-bit character code |
| Parameters | 81×64 + 64 + 64×27 + 27 = **7,003** |

Expect tens of thousands of gates. A random ternary network of this shape came to about 25,000 in the trial run.

1. Train a float version first and write down its loss.
2. Quantize it using what worked in Milestone 2, and see how much loss that costs.
3. Write `argmax`: a tournament of "compare two numbers, keep the larger and its index".
4. Write a loop that feeds each output character back in as input.

Argmax always picks the same next character, so each starting text gives exactly one name. Start from different letters to get different names. For real randomness, design a circuit that takes random bits as an extra input.

<details><summary>Hint: comparing scores that can be negative</summary>

Adding the same constant to every score doesn't change which is largest. Pick one that makes them all non-negative and you never need signed numbers.
</details>

## Milestone 4: A character-level transformer

**Learn:** what attention really needs, and what can be replaced.
**Write:** version 2 of the `.qnet.json` format, compiler support for it, and a training script.
**Done when:** a one-layer transformer runs as gates and matches its integer math on thousands of random inputs.

A sensible first size is a context of 8 characters, width 32, one layer and one head. That is about 10,000 parameters.

This is the open-ended part of the project. Several transformer pieces don't fit the table at the top:

| Piece | Problem | Try first |
|---|---|---|
| Query × key | Both sides change at run time, so weights-as-wires doesn't work | Make both 1-bit: the product is an AND, or an XNOR if you think in ±1 |
| Softmax | Exponentials and division | Hard attention: each position picks its single best match |
| Attention output | Weighted average of values | With hard attention, this is just a multiplexer |
| Layer norm | Square root and division | Drop it. Batch norm during training can fold into the threshold constants |
| Residual connection | Values grow past one bit | Keep a small integer bus, or threshold after each addition |

Change one piece at a time in PyTorch and record the loss after each change. That table of results is worth publishing in the README.

Do the format last. Once the PyTorch model works with only integers, the layer types you need will be obvious.

## Milestone 5: Shrink it and make it real

You can start this any time after Milestone 1.

**Learn:** logic optimization and hardware tools.
**Write:** `verilog.py`, and an `optimize.py` of your own.

Optimizations to try, easiest first. After each one, check that the circuit still gives the same answers, and record the gate count:

1. **Constant folding:** `AND a CONST0` is always 0.
2. **Sharing:** if two gates have the same type and inputs, keep one.
3. **Dead gates:** remove anything no output depends on.
4. **Impossible inputs:** in Milestone 3, exactly one of each group of 27 input bits is on. How much of the circuit does that make unnecessary?
5. **Train for size:** penalize nonzero weights, so the network learns to be small.

Also measure **depth**, the longest path from input to output. Depth limits how fast a circuit can run; gate count decides how big it is.

Then export Verilog. [Yosys](https://github.com/YosysHQ/yosys) will optimize the result, which gives you a professional baseline to compare with your own optimizer, and it can target a real FPGA board.

---

## Related work

People have built versions of this. Read each one when you reach its milestone:

- **Binarized Neural Networks** (Courbariaux et al., 2016): training with 1-bit weights and activations. Milestone 2.
- **BitNet b1.58** (Ma et al., 2024): large language models with -1, 0, 1 weights. Milestone 4.
- **FINN** (Umuroglu et al., 2017) and **LogicNets** (Umuroglu et al., 2020): quantized networks as FPGA logic. Milestone 5.
- **Deep Differentiable Logic Gate Networks** (Petersen et al., 2022): skips the conversion and trains the gates directly. A good comparison once yours works.

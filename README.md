# CSE3910_Project_D

Comparing feed-forward neural nets with GBT over various types and sizes of data.

planning to compare over tabular data, etc.

## Architecture

### Neural Net

- Topology: inputs -> hidden layers -> linear output
- Initialisation: He normal, weights ~ N(0, √(2 / in)), biases 0
- Hidden activation: leaky ReLU activation (slope 0.01 below 0, implemented to combat dying neurons)
- Output activation: none
- Loss function: mean squared error
- Optimiser: mini-batch SGD

### Gradient-boosted trees



## Hyperparameters

### Neural Net

- Batch size
- Epochs
- Learning rate
- Seed

## Implementation

### Neural Net memory layout
All raw network data is stored in one contiguous `std::vector<float>` (`buffer_`).
Each layer's data is stored back to back:

    [ W | b | out | d | gW | gb ]   per layer, size = out · (2·in + 4)

- `W`: weights, `in * out`, row-major (`W[i][j]` = weight for connection input `j` → neuron `i`)
- `b`: biases, `out`
- `out`: activations from the last forward pass, `out`
- `d`: deltas (loss w.r pre activation) from the last backward pass (for backpropagation) `out`
- `gW`, `gb`: gradients accumulated over the current batch, same size as weights and biases `in * out` and `out`, respectively

`layers_` holds only `{offset, in, out}` per layer; every block's position is computed from these. Offset describes the beginning of the layer, so that each layer's specifications do not overlap. In and out describe the inputs and outputs of the layer; for a 2-3-1 network, layers_[0] would have 2 inputs and 3 outputs. The very first layer of a 2-3-1 network (the 2 neurons) are raw inputs, as such they do not need weights, biases, etc.

`rng_` stores the random seed, which is passed from the `seed` parameter in the Network constructor before constructing. Seeding allows consistent results for comparisons. This seed is used for initialisation, and shuffling examples.

**Why:**
- One allocation at construction
- A layer's weights, activations and gradients are adjacent in memory,
  so each pass reads one contiguous region (more cache-friendly)
- `W, b` and `gW, gb` share the same internal order, so the SGD update is
  a single contiguous loop per layer, vectorised by the compiler

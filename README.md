# GBT vs FFN

Comparing feed-forward neural nets with GBT over various types and sizes of data. Will compare validation MSE, training wall time, and peak memory usage during inference and training.

## Build

Requirements: g++ with C++ 20, make
```sh
make          # optimised build (-O3) -> build/main
make run      # build and run
make dev      # fast compile, no optimisation -> build/main_dev
make debug    # debug symbols -> build/main_debug
make clean    # remove build/
```

> [!NOTE]
> Builds use `-march=native`, so binaries may not run on a different CPU.

## Architecture

#### Neural Net

- Topology: inputs -> hidden layers -> linear output
- Initialisation: He normal, weights ~ N(0, √(2 / in)), biases 0
- Hidden activation: leaky ReLU activation (slope 0.01 below 0, implemented to combat dying neurons)
- Output activation: none
- Loss function: mean squared error
- Optimiser: Adam

#### Gradient-boosted trees



### Hyperparameters

#### Neural Net

- Batch size
- Epochs
- Learning rate
- Seed

### Implementation

#### Neural Net memory layout
Network data is stored in two contiguous `std::vector<float>`s

`params_` holds the parameters and their gradients, allocated once at construction:

    [ W | b | gW | gb | mW | mb | vW | vb ]   per layer, size = 4 · out · (in + 1)

- `W`: weights, row-major (`W[i][j]` = weight for connection input `j` → neuron `i`) size `in * out`
- `b`: biases, size `out`
- `gW`, `gb`: gradients summed over the current batch, same size as weights and biases `in * out` and `out`, respectively
- `mW`, `mb`: first moment, same size as weights and biases `in * out` and `out`, respectively
- `vW`, `vb`: second moment, same size as weights and biases `in * out` and `out`, respectively

`results_` holds per-example values for the current batch, sized to fit the batch:

    [ out | d ]   per layer, size = 2 · out · batch

- `out`: activations from the last forward pass, `batch * out`, row `n` = example `n` size `batch * out`
- `d`: deltas (loss w.r.t. pre-activation) from the last backward pass, size `batch * out`

`layers_` holds just `{offset, result_offset, in, out}` per layer; every block's position is computed from these fields. `offset` is where the layer starts within `params_`, and `result_offset` is where it starts in `results_` per example (multiplied by the batch size). In and out describe the inputs and outputs of the layer; for a 2-3-1 network, layers_[0] would have 2 inputs and 3 outputs. The very first layer of a 2-3-1 network (the 2 neurons) are raw inputs, as such they do not need weights, biases, etc.

`rng_` stores the random seed, which is passed from the `seed` parameter in the Network constructor before constructing. Seeding allows consistent results for comparisons. This seed is used for initialisation, and shuffling examples.
`t_` is the adam step counter.

**Why:**
- One allocation for parameters at construction
- Parameters don't move when the batch size changes
- Processing a batch at once reuses each weight across examples instead of reloading it per example, so we are less throttled by memory reading
- `W, b` and `mW, mb, vW, vb` share the same internal order, so the optimiser update is a single contiguous loop per layer, vectorised by the compiler

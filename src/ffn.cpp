#include "ffn.h"
#include "dataset.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>

namespace {

constexpr size_t BLOCK = 4; // items handled per loaded value; each needs its own cpu register, so like 14 max probablys since tehre are 2 weightts stored in registers
constexpr size_t CHUNK = 1024; // keeps results_ around 1 MB
constexpr size_t BETA_ONE = 0.9; // keeps results_ around 1 MB
constexpr size_t BETA_TWO = 0.9999; // keeps results_ around 1 MB
constexpr size_t EPSILON = 0.00001;
constexpr size_t ALPHA = 0.0001;

float relu(float x) {
    return x > 0.0f ? x : x * 0.01f;
}

float relu_derivative(float x) {
    return x > 0.0f ? 1.0f : 0.01f;
}

float loss_derivative(float output, float target) {
    return (output - target) * 2;
}

// calls f<BLOCK>(n) for each full block of count items, then f<1>(n) for the leftovers. f param should be a function (once again, i still think its so cool you can ttake a function as a param [anonymous functions])
// the purpose of this function is to prevent redundant reads of L1 or L2 cache, instead reusing the cpu registers.
template <class F>
void blocked(size_t count, F f) {
    // index of the first item in the current block
    size_t n = 0;
    for (; n + BLOCK <= count; n += BLOCK) f.template operator()<BLOCK>(n); // block
    for (; n < count; ++n) f.template operator()<1>(n); // leftovers
}

}

namespace ffn {

Network::Network(std::span<const size_t> topology, uint32_t seed) : rng_ {seed} {
    if (topology.size() < 2) return; // need at least input + output layer

    layers_.reserve(topology.size() - 1);

    size_t offset = 0;
    for (size_t i = 0; i + 1 < topology.size(); ++i) {
        Layer layer{offset, results_size_, topology[i], topology[i + 1]};
        layers_.push_back(layer);
        offset += layer.size();
        results_size_ += 2 * layer.out; // out and d
    }

    params_.assign(offset, 0.0f); // offset is now the total size; gradients start at 0

    // initialise all the weights and biases randomly: without this backprop will break
    for (const Layer& layer : layers_) {
        // He initialisation: gaussian between 0 and root(2/inputs to layer)
        std::normal_distribution<float> dist{0.0f, std::sqrt(2.0f / layer.in)};
        for (size_t p = layer.weights(); p < layer.biases(); ++p) {
            params_[p] = dist(rng_);
        }
    }
}

std::span<const float> Network::infer(std::span<const float> x) {
    // calculate all the outputs for the whole network for every example in x
    const size_t n_examples = x.size() / layers_.front().in; // x is flat: n_examples * inputs floats
    forward(x.data(), n_examples);
    const Layer& last = layers_.back();
    return {results_.data() + last.outputs(n_examples), n_examples * last.out};
}

void Network::forward(const float* x, size_t batch) {
    // Y[example][neuron] = b[neuron] + sum over inputs of X[example][input] * W[neuron][input]
    results_.resize(results_size_ * batch);
    for (size_t l = 0; l < layers_.size(); ++l) {
        const Layer& layer = layers_[l];
        const float* __restrict W = params_.data() + layer.weights();
        const float* __restrict b = params_.data() + layer.biases();
        float* __restrict y = results_.data() + layer.outputs(batch);
        const bool is_output = l + 1 == layers_.size();

        for (size_t neuron = 0; neuron < layer.out; ++neuron) {
            // this neuron's row of W stays in cache while every example uses it
            const float* __restrict weights = W + neuron * layer.in;
            blocked(batch, [&]<size_t block_size>(size_t example) {
                // the block's examples share each load of a weight; sums[offset] belongs to example + offset
                float sums[block_size];
                // biases first
                for (size_t offset = 0; offset < block_size; ++offset) sums[offset] = b[neuron];
                // match weights to their respective inputs
                for (size_t input = 0; input < layer.in; ++input) {
                    for (size_t offset = 0; offset < block_size; ++offset) {
                        sums[offset] += x[(example + offset) * layer.in + input] * weights[input];
                    }
                }
                // write to y
                for (size_t offset = 0; offset < block_size; ++offset) {
                    y[(example + offset) * layer.out + neuron] = is_output ? sums[offset] : relu(sums[offset]);
                }
            });
        }
        // this layer's outputs are the next layer's inputs
        x = y;
    }
}

void Network::backpropagate(const float* x, const float* y, size_t batch) {
    forward(x, batch); // fills every layer's outputs

    const Layer& last = layers_.back();
    const float* __restrict out = results_.data() + last.outputs(batch);
    float* __restrict d_last = results_.data() + last.deltas(batch);
    for (size_t p = 0; p < batch * last.out; ++p) {
        // calculate deltas for the last layer
        d_last[p] = loss_derivative(out[p], y[p]);
    }

    for (size_t l = layers_.size() - 1; l > 0; --l) {
        const Layer& next = layers_[l];
        const Layer& cur = layers_[l - 1];
        const float* __restrict a_cur = results_.data() + cur.outputs(batch);
        accumulate(next, a_cur, batch); // next's input is cur's output

        // Dcur[example][cur_neuron] = relu'(A[example][cur_neuron]) * sum over next_neuron of Dnext[example][next_neuron] * nW[next_neuron][cur_neuron]
        const float* __restrict nW = params_.data() + next.weights();
        const float* __restrict d_next = results_.data() + next.deltas(batch);
        float* __restrict d_cur = results_.data() + cur.deltas(batch);
        std::fill(d_cur, d_cur + batch * cur.out, 0.0f); // reset before accumulating
        // anonymous function
        blocked(next.out, [&]<size_t block_size>(size_t next_neuron) {
            // the block's next-layer neurons share each load/store of d_cur
            for (size_t example = 0; example < batch; ++example) {
                // loop over each example
                // point at this ex. deltas
                const float* __restrict next_deltas = d_next + example * next.out + next_neuron;
                float* __restrict cur_deltas = d_cur + example * cur.out;
                for (size_t cur_neuron = 0; cur_neuron < cur.out; ++cur_neuron) {
                    // for each neuron in the current layer
                    float sum = 0.0f;
                    for (size_t offset = 0; offset < block_size; ++offset) {
                        // iterate over neurons in the next layer, until block size is hit
                        sum += next_deltas[offset] * nW[(next_neuron + offset) * next.in + cur_neuron];
                    }
                    cur_deltas[cur_neuron] += sum;
                }
            }
        });
        for (size_t p = 0; p < batch * cur.out; ++p) {
            // apply relu derivative on top of all the deltas after all the calculation
            d_cur[p] *= relu_derivative(a_cur[p]);
        }
    }
    accumulate(layers_.front(), x, batch); // the first layer's input is the raw input
}

void Network::accumulate(const Layer& layer, const float* input, size_t batch) {
    // gradients summed over the batch: gW[neuron][j] += sum over examples of D[example][neuron] * A[example][j]
    const float* __restrict deltas = results_.data() + layer.deltas(batch);
    float* __restrict gW = params_.data() + layer.grad_weights();
    float* __restrict gb = params_.data() + layer.grad_biases();
    float* __restrict mW = params_.data() + layer.mom_weights();
    float* __restrict mb = params_.data() + layer.mom_biases();
    float* __restrict vW = params_.data() + layer.var_weights();
    float* __restrict vb = params_.data() + layer.var_biases();
    for (size_t neuron = 0; neuron < layer.out; ++neuron) {
        // this neuron's row of gW stays in cache while every example adds to it
        float* __restrict gradients = gW + neuron * layer.in;
        blocked(batch, [&]<size_t block_size>(size_t example) {
            // the block's examples share each load/store of a gradient
            float example_deltas[block_size];
            for (size_t offset = 0; offset < block_size; ++offset) {
                example_deltas[offset] = deltas[(example + offset) * layer.out + neuron];
                // add to the bias gradient
                gb[neuron] += example_deltas[offset];
            }
            for (size_t j = 0; j < layer.in; ++j) {
                // reset sum for every input
                float sum = 0.0f;
                for (size_t offset = 0; offset < block_size; ++offset) {
                    // map deltas to their activations from prev layer accordingly
                    sum += example_deltas[offset] * input[(example + offset) * layer.in + j];
                }
                // add that sum to the weights gradient
                gradients[j] += sum;
            }
        });
        for (size_t offset = 0; offset < layer.out; ++offset) {
            mb[neuron] = mb[neuron] * BETA_ONE + (1 - BETA_ONE) * gb[neuron];
            vb[neuron] = vb[neuron] * BETA_TWO + (1 - BETA_TWO) * pow(gb[neuron], 2);
        }
        for (size_t offset = 0; offset < layer.in * layer.out; ++offset) {
            mW[neuron] = mW[neuron] * BETA_ONE + (1 - BETA_ONE) * gW[neuron];
            vW[neuron] = vW[neuron] * BETA_TWO + (1 - BETA_TWO) * pow(gW[neuron], 2);
        }
    }
}

void Network::optimise(float learning_rate) {
    // apply an optimiser to the weights and biases using the gradients: SGD for now
    for (const Layer& layer : layers_) {
        float* __restrict p = params_.data() + layer.weights(); // parameters: W then b
        float* __restrict g = params_.data() + layer.grad_weights(); // gradients: gW then gb
        float* __restrict m = params_.data() + layer.mom_weights(); // gradients: gW then gb
        float* __restrict v = params_.data() + layer.var_weights(); // gradients: gW then gb
        double mhat, vhat;
        const size_t n = layer.in * layer.out + layer.out; // the size of all the weights and biases in a layer
        for (size_t k = 0; k < n; ++k) {
            // p[k] -= learning_rate * g[k];
            mhat = m[k] / (1 - BETA_ONE);
            vhat = v[k] / (1 - BETA_TWO);
            p[k] -= ALPHA * (mhat/ (sqrtf(vhat) + EPSILON));
            g[k] = 0.0f;
        }
    }
}

void Network::fit(const dataset::Dataset& data, const TrainingConfig& cfg) {
    std::vector<uint32_t> order(data.n_examples);
    // make order 0 .. n_examples - 1
    iota(order.begin(), order.end(), 0);
    // all the batch input and targets
    std::vector<float> batch_inputs(cfg.batch_size * data.n_inputs);
    std::vector<float> batch_targets(cfg.batch_size * data.n_targets);

    for (size_t e = 0; e < cfg.epochs; ++e) {
        // loop for each epoch
        // shuffle the inputs
        shuffle(order.begin(), order.end(), rng_);
        for (size_t start = 0; start < order.size(); start += cfg.batch_size) {
            // for each batch
            // make sure that we dont use more examples than allowed: our max is the size of our examples
            const size_t batch = std::min(cfg.batch_size, order.size() - start);
            for (size_t n = 0; n < batch; ++n) {
                std::ranges::copy(data.get_inputs(order[start + n]), batch_inputs.begin() + n * data.n_inputs);
                std::ranges::copy(data.get_target(order[start + n]), batch_targets.begin() + n * data.n_targets);
                // copy overinputs and targets to batch inputs and batch targets, starting wherever theyre supposed to
            }
            backpropagate(batch_inputs.data(), batch_targets.data(), batch);
            optimise(cfg.learning_rate / batch);
        }
    }
}

// float Network::score(const dataset::Dataset& data) {
//     std::vector<float> outputs {};
//     outputs.reserve(data.n_targets);
//     float loss {0};
//     for (size_t e = 0; e < data.n_examples; ++e) {
//         outputs[0] = infer(data.get_inputs(e))[0];
//         loss += pow(data.get_target(e)[0] - outputs[0], 2);
//     }
//     return loss / data.n_examples;
// }

float Network::score(const dataset::Dataset& data) {
    double sum = 0.0;
    for (size_t start = 0; start < data.n_examples; start += CHUNK) {
        const size_t n = std::min(CHUNK, data.n_examples - start);
        const auto out = infer({data.inputs.data() + start * data.n_inputs, n * data.n_inputs});
        const float* y = data.y.data() + start * data.n_targets;
        for (size_t p = 0; p < out.size(); ++p) {
            const double d = out[p] - y[p];
            sum += d * d;
        }
    }
    return sum / (data.n_examples * data.n_targets);
}
}

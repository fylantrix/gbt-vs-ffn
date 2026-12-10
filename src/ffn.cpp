// #pragma GCC ivdep
#include "ffn.h"
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <random>
using namespace std;

namespace {

constexpr float INIT_RANGE = 1.0; // range that we initialise weights and biases in
constexpr std::size_t LAYER_EXT = 3; // per neuron: bias, output, delta

float relu(float x) {
    return max(0.0f, x);
}

float relu_derivative(float x) {
    return x > 0.0 ? 1.0 : 0.0;
}

float loss_derivative(float output, float target) {
    return (output - target) * 2;
}

}

namespace ffn {

void Layer::forward(vector<float>& buffer, const float* x, bool is_output) const {
    // using the weights, biases, and inputs, we calculate the outputs for each neuron.
    for (size_t i = 0; i < out; ++i) {
        float sum = buffer[biases() + i];
        for (size_t j = 0; j < in; ++j) {
            sum += x[j] * buffer[weights() + i * in + j];
        }
        buffer[outputs() + i] = is_output ? sum : relu(sum);
    }
}

Network::Network(span<const size_t> topology, uint32_t seed) : rng_ {seed} {
    if (topology.size() < 2) return; // need at least input + output layer

    layers_.reserve(topology.size() - 1);

    size_t offset = 0;
    for (size_t i = 0; i + 1 < topology.size(); ++i) {
        size_t in  = topology[i];
        size_t out = topology[i + 1];

        layers_.push_back(Layer{offset, in, out});
        offset += out * (in + LAYER_EXT); // weights + biases + outputs + deltas
    }

    buffer_.assign(offset, 0.0); // offset is now the total size
    grads_.assign(offset, 0.0f);

    // initialise all the weights and biases randomly: without this backprop will break
    uniform_real_distribution<float> dist{-INIT_RANGE, INIT_RANGE};

    for (const Layer& layer : layers_) {
        for (size_t p = layer.weights(); p < layer.outputs(); ++p) {
            buffer_[p] = dist(rng_);
        }
    }
}

span<float> Network::infer(span<const float> input) {
    // calculate all the outputs for the whole network
    const float* x = input.data();
    for (size_t l = 0; l < layers_.size(); ++l) {
        layers_[l].forward(buffer_, x, l+1 == layers_.size());
        x = buffer_.data() + layers_[l].outputs();
    }
    return {buffer_.data() + layers_.back().outputs(), layers_.back().out};
}

void Network::backpropagate(span<const float> input, span<const float> target) {
    infer(input);  // fills every layer's outputs

    const Layer& last = layers_.back(); // the final outputs
    for (size_t i = 0; i < last.out; ++i) {
        buffer_[last.deltas() + i] = loss_derivative(buffer_[last.outputs() + i], target[i]);
    }
    for (size_t l = layers_.size() - 1; l > 0; --l) {
        // layer l is next layer, layer l-1 is the layer we calculate deltas for. this is the loop for layers
        const Layer& next = layers_[l];
        const Layer& cur = layers_[l - 1];
        const float* __restrict weights_next = buffer_.data() + next.weights();
        const float* __restrict a_cur = buffer_.data() + cur.outputs();
        float* __restrict d_cur = buffer_.data() + cur.deltas();
        std::fill(d_cur, d_cur + cur.out, 0.0f); // reset before accumulating

        for (size_t k = 0; k < next.out; ++k) {
            // the loop for all neurons k in layer l
            for (size_t i = 0; i < cur.out; ++i) {
                // the loop for all neurons i in the l - 1 layer
                // accumulate: weight from i to k, times delta of k
                d_cur[i] += weights_next[k * next.in + i] * buffer_[next.deltas() + k];
            }
        }
        for (size_t i = 0; i < cur.out; ++i) {
            d_cur[i] *= relu_derivative(a_cur[i]);
        }
    }
}
void Network::accumulate(span<const float> input) {
    // accumulate grads for weights and biases
    const float* __restrict a = input.data();
    for (const Layer& layer : layers_) {
        for (size_t i = 0; i < layer.out; ++i) {
            const float d = buffer_[layer.deltas() + i];
            grads_[layer.biases() + i] += d;
            for (size_t j = 0; j < layer.in; ++j) {
                grads_[layer.weights() + i * layer.in + j] += d * a[j];
            }
        }
        a = buffer_.data() + layer.outputs();
    }
}

void Network::apply(float learning_rate) {
    // apply an optimiser to the weights and biases using the gradients
    for (const Layer& layer : layers_) {
        for (size_t p = layer.weights(); p < layer.outputs(); ++p) {
            buffer_[p] -= learning_rate * grads_[p];
            grads_[p] = 0.0f;
        }
    }
}

void Network::fit(span<const vector<float>> inputs, span<const vector<float>> targets, TrainingConfig cfg) {
    vector<size_t> order(inputs.size());
    iota(order.begin(), order.end(), 0);
    for (size_t e = 0; e < cfg.epochs; ++e) {
        // loop for each epoch
        // shuffle the inputs
        shuffle(order.begin(), order.end(), rng_);
        for (size_t start = 0; start < order.size(); start += cfg.batch_size) {
            // for each batch
            // make sure that we dont use more examples than allowed: our max is the size of our examples
            size_t end = min(start + cfg.batch_size, order.size());
            for (size_t k = start; k < end; ++k) {
                // for each example in each batch
                backpropagate(inputs[order[k]], targets[order[k]]);
                accumulate(inputs[order[k]]);
            }
            apply(cfg.learning_rate / (end - start));
        }
    }
}

vector<float> Network::predict(span<const float> input) {
    auto out = infer(input);
    return {out.begin(), out.end()};
}

}

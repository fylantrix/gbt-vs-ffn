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

void Network::backpropagate(span<const float> input, span<const float> target, float learning_rate) {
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

        for (size_t i = 0; i < cur.out; ++i) {
            // the loop for all neurons i in the l - 1 layer
            float sum = 0.0;
            for (size_t k = 0; k < next.out; ++k) {
                // the loop for all neurons k in layer l
                // accumulate: weight from i to k, times delta of k
                sum += weights_next[k * next.in + k] * buffer_[next.deltas() + k];
            }
            buffer_[cur.deltas() + i] = sum * relu_derivative(a_cur[i]);
            // delta of i = sum * relu_derivative(output of i)
        }
    }
    const float* __restrict activations = input.data();
    // activations, in the backprop formula delta * a is the update step.
    for (const Layer& layer : layers_) {
        // looping forward through each layer
        for (size_t i = 0; i < layer.out; ++i) {
            // looping over each neuron
            const float step = learning_rate * buffer_[layer.deltas() + i];
            buffer_[layer.biases() + i] -= step;
            for (size_t j = 0; j < layer.in; ++j) {
                // looping over each weight ij
                buffer_[layer.weights() + i * layer.in + j] -= step * activations[j];
            }
        }
        // new inputs for the next layer.
        activations = buffer_.data() + layer.outputs();
    }
}
void Network::fit(std::span<const std::vector<float>> inputs, std::span<const std::vector<float>> targets, TrainingConfig cfg) {
    vector<size_t> order(inputs.size());
    iota(order.begin(), order.end(), 0);
    for (size_t e = 0; e < cfg.epochs; ++e) {
        shuffle(order.begin(), order.end(), rng_);
        for (size_t i : order) {
            backpropagate(inputs[i], targets[i], cfg.learning_rate);
        }
    }
}

vector<float> Network::predict(span<const float> input) {
    auto out = infer(input);
    return {out.begin(), out.end()};
}

}

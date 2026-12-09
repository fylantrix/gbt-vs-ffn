#include "ffn.h"
#include <algorithm>
#include <random>
using namespace std;

namespace {

constexpr double INIT_RANGE = 1.0; // range that we initialise weights and biases in
constexpr std::size_t LAYER_EXT = 3; // per neuron: bias, output, delta

double relu(double x) {
    return max(0.0, x);
}

double relu_derivative(double x) {
    return x > 0.0 ? 1.0 : 0.0;
}

double loss_derivative(double output, double target) {
    return (output - target) * 2;
}

}

namespace ffn {

void Layer::forward(vector<double>& buffer, const double* x, bool is_output) const {
    // using the weights, biases, and inputs, we calculate the outputs for each neuron.
    for (size_t i = 0; i < out; ++i) {
        double sum = buffer[biases() + i];
        for (size_t j = 0; j < in; ++j) {
            sum += x[j] * buffer[weights() + i * in + j];
        }
        buffer[outputs() + i] = is_output ? sum : relu(sum);
    }
}

Network::Network(span<const size_t> topology) {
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
    mt19937 rng{random_device{}()};
    uniform_real_distribution<double> dist{-INIT_RANGE, INIT_RANGE};

    for (const Layer& layer : layers_) {
        for (size_t p = layer.weights(); p < layer.outputs(); ++p) {
            buffer_[p] = dist(rng);
        }
    }
}

span<double> Network::infer(span<const double> input) {
    // calculate all the outputs for the whole network
    const double* x = input.data();
    for (size_t l = 0; l < layers_.size(); ++l) {
        layers_[l].forward(buffer_, x, l+1 == layers_.size());
        x = buffer_.data() + layers_[l].outputs();
    }
    return {buffer_.data() + layers_.back().outputs(), layers_.back().out};
}

void Network::backpropagate(span<const double> input, span<const double> target, double learning_rate) {
    infer(input);  // fills every layer's outputs

    const Layer& last = layers_.back(); // the final outputs
    for (size_t i = 0; i < last.out; ++i) {
        buffer_[last.deltas() + i] = loss_derivative(buffer_[last.outputs() + i], target[i]);
    }
    for (size_t l = layers_.size() - 1; l > 0; --l) {
        // layer l is next layer, layer l-1 is the layer we calculate deltas for. this is the loop for layers
        const Layer& next = layers_[l];
        const Layer& cur  = layers_[l - 1];

        for (size_t i = 0; i < cur.out; ++i) {
            // the loop for all neurons i in the l - 1 layer
            double sum = 0.0;
            for (size_t k = 0; k < next.out; ++k) {
                // the loop for all neurons k in layer l
                // accumulate: weight from i to k, times delta of k
                sum += buffer_[next.weights() + k * next.in + i] * buffer_[next.deltas() + k];
            }
            buffer_[cur.deltas() + i] = sum * relu_derivative(buffer_[cur.outputs() + i]);
            // delta of i = sum * relu_derivative(output of i)
        }
    }
    const double* x = input.data();
    // x will be a, in the backprop formula delta * a is the update step.
    for (const Layer& layer : layers_) {
        // looping forward through each layer
        for (size_t i = 0; i < layer.out; ++i) {
            // looping over each neuron
            const double step = learning_rate * buffer_[layer.deltas() + i];
            buffer_[layer.biases() + i] -= step;
            for (size_t j = 0; j < layer.in; ++j) {
                // looping over each weight ij
                buffer_[layer.weights() + i * layer.in + j] -= step * x[j];
            }
        }
        x = buffer_.data() + layer.outputs();
        // new inputs for the next layer.
    }
}
void Network::fit(std::span<const std::vector<double>> inputs, std::span<const std::vector<double>> targets, TrainingConfig cfg) {
    for (size_t e = 0; e < cfg.epochs; ++e) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            backpropagate(inputs[i], targets[i], cfg.learning_rate);
        }
    }
}

vector<double> Network::predict(span<const double> input) {
    auto out = infer(input);
    return {out.begin(), out.end()};
}

}

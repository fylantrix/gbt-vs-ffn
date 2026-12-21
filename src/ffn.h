#pragma once
#include "dataset.h"
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace ffn {

struct TrainingConfig {
    float learning_rate; // learning rate
    size_t epochs; // training epochs
    std::size_t batch_size; // training examples per batch for SGD
};

struct Layer {
    std::size_t offset, result_offset, in, out; // where the layer starts in params_ and in results_ (per example)

    // each of these return what they say they return, so layer.weights() returns the first weight in a layer.
    // params_: [ W | b | gW | gb ]
    std::size_t weights() const { return offset; }
    std::size_t biases() const { return weights() + in * out; }
    std::size_t grad_weights() const { return biases() + out; }
    std::size_t grad_biases() const { return grad_weights() + in * out; }
    std::size_t mom_weights() const { return grad_biases() + out; }
    std::size_t mom_biases() const { return mom_weights() + in * out; }
    std::size_t var_weights() const { return mom_biases() + out; }
    std::size_t var_biases() const { return var_weights() + in * out; }
    std::size_t size() const { return 4 * out * (in + 1); } // W, b, gW, gb

    // results_: [ out | d ], each batch * out, row n = example n
    std::size_t outputs(std::size_t batch) const { return result_offset * batch; }
    std::size_t deltas(std::size_t batch) const { return outputs(batch) + out * batch; }
};

class Network {
public:
    // constructer
    explicit Network(std::span<const std::size_t> topology, std::uint32_t seed = std::random_device{}());
    std::span<const float> infer(std::span<const float> x); // x holds one or more rows; result is overwritten by the next call
    // fit the network. takes in data and a training cfg
    void fit(const dataset::Dataset& data, const TrainingConfig& cfg);
    float score(const dataset::Dataset& data);
private:
    void forward(const float* x, std::size_t batch);
    void backpropagate(const float* x, const float* y, std::size_t batch);
    void accumulate(const Layer& layer, const float* input, std::size_t batch);
    void optimise(float learning_rate);

    std::vector<float> params_;
    std::vector<float> results_;
    std::vector<Layer> layers_;
    std::size_t results_size_ {0}; // floats per example in results_
    std::size_t t_ {0}; // step of adam
    std::mt19937 rng_;
};

}

#pragma once
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace ffn {

struct TrainingConfig {
    float learning_rate {0.005}; // learning rate
    size_t epochs {10000}; // training epochs
    std::size_t batch_size {2}; // training examples per batch for SGD
};

struct Layer {
    std::size_t offset, in, out;

    std::size_t weights() const { return offset; }
    std::size_t biases() const { return offset + in * out; }
    std::size_t outputs() const { return biases() + out; }
    std::size_t deltas() const { return outputs() + out; }

    void forward(std::vector<float>& buffer, const float* x, bool is_output) const;
};

class Network {
public:
    explicit Network(std::span<const std::size_t> topology, std::uint32_t seed = std::random_device{}());
    std::span<float> infer(std::span<const float> input);
    void backpropagate(std::span<const float> input, std::span<const float> target);
    void accumulate(std::span<const float> input);
    void apply(float learning_rate);
    void fit(std::span<const std::vector<float>> inputs, std::span<const std::vector<float>> targets, TrainingConfig cfg = {});
    std::vector<float> predict(std::span<const float> input);
private:
    std::vector<float> buffer_;
    std::vector<float> grads_;
    std::vector<Layer> layers_;
    std::mt19937 rng_;
};

}

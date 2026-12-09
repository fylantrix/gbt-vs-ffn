#pragma once
#include <cstddef>
#include <span>
#include <vector>

namespace ffn {

struct TrainingConfig {
    double learning_rate {0.01}; // learning rate
    size_t epochs {1000}; // training epochs
};

struct Layer {
    std::size_t offset, in, out;

    std::size_t weights() const { return offset; }
    std::size_t biases() const { return offset + in * out; }
    std::size_t outputs() const { return biases() + out; }
    std::size_t deltas() const { return outputs() + out; }

    void forward(std::vector<double>& buffer, const double* x, bool is_output) const;
};

class Network {
public:
    explicit Network(std::span<const std::size_t> topology);
    std::span<double> infer(std::span<const double> input);
    void backpropagate(std::span<const double> input, std::span<const double> target, double learning_rate);
    void fit(std::span<const std::vector<double>> inputs, std::span<const std::vector<double>> targets, TrainingConfig opts = {});
    std::vector<double> predict(std::span<const double> input);
private:
    std::vector<double> buffer_;
    std::vector<Layer> layers_;
};

}

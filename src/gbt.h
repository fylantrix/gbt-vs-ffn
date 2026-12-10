#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gbt {

struct TrainingConfig {
	double learning_rate {0.1};
	std::uint32_t n_trees {100};
	std::uint32_t max_depth {3};
	std::uint32_t min_samples_leaf {1};
};

struct Node {
	std::uint32_t feature;
	std::uint32_t left, right;
	double threshold;
	double value;
	bool is_leaf;
};

class Ensemble {
public:
	// explicit Ensemble();
	std::vector<Node> build_tree(std::span<const std::vector<double>> inputs, std::span<const double> residuals, TrainingConfig cfg = {});
	void fit(std::span<const std::vector<double>> inputs, std::span<const double> targets, TrainingConfig cfg = {});
	double predict_tree(std::span<const double> input) const;
	double predict(std::span<const double> input) const;
private:
	std::vector<Node> nodes_;
	std::vector<size_t> trees_;
	double base_ {0.0};
	double learning_rate_ {0.1};
};

}

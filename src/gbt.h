#pragma once
#include <cstddef>
#include "dataset.h"
#include <cstdint>
#include <span>
#include <vector>

namespace gbt {

struct TrainingConfig {
	double learning_rate;
	std::uint32_t n_trees;
	std::uint32_t max_depth;
	std::uint32_t min_samples_leaf;
};

struct Node {
	std::uint32_t feature;
	std::uint32_t left;
	// value is a leafs value if left == 0, otherwise it serves as the threshold
	float value;
};

class Ensemble {
public:
	// explicit Ensemble();
	std::vector<Node> build_tree(const dataset::Dataset& data, std::span<const float> residuals, const TrainingConfig& cfg);
	void fit(const dataset::Dataset& data, const TrainingConfig& cfg);
	float predict(std::span<const float> input) const;
	float score(const dataset::Dataset& data) const;
private:
	float predict_tree(std::span<const float> input) const;
	size_t search(const dataset::Dataset& data, std::span<const float> target, std::span<size_t> examples, const TrainingConfig& cfg, Node& node);
	std::vector<Node> nodes_;
	std::vector<size_t> trees_;
	float base_ {0.0};
	float learning_rate_ {0.0};
};

}

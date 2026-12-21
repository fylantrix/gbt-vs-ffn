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
	std::uint32_t left, right;
	std::uint32_t parent, position;
	float threshold;
	std::span<size_t> l_examples;
	std::span<size_t> r_examples;
	bool is_leaf;
	float value;
};

// struct NodeStub {
// 	size_t feature;
// 	float threshold;
//
// 	bool found;
// 	float value;
// };

class Ensemble {
public:
	// explicit Ensemble();
	std::vector<Node> build_tree(const dataset::Dataset& data, std::span<const float> residuals, const TrainingConfig& cfg, size_t depth);
	void fit(const dataset::Dataset& data, std::span<const double> targets, const TrainingConfig& cfg = {});
	double predict_tree(std::span<const double> input) const;
	double predict(std::span<const double> input) const;
private:
	Node search(const dataset::Dataset& data, std::span<const float> target, std::span<size_t> examples, TrainingConfig cfg);
	std::vector<Node> nodes_;
	std::vector<size_t> trees_;
	double base_ {0.0};
	double learning_rate_ {0.1};
};

}

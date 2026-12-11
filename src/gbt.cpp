#include "gbt.h"
#include <cstddef>
#include <span>
#include <vector>

namespace gbt {

// struct TrainingConfig {
// 	double learning_rate {0.1};
// 	std::size_t n_trees {100};
// 	std::size_t max_depth {3};
// 	std::size_t min_samples_leaf {1};
// };
//
// struct Node {
// 	std::size_t feature;
// 	std::size_t left, right;
// 	double threshold;
// 	double value;
// 	bool is_leaf;
// };


	// explicit Ensemble();
std::vector<Node> Ensemble::build_tree(std::span<const std::vector<double>> inputs, std::span<const double> residuals, TrainingConfig cfg) {

};

void Ensemble::fit(std::span<const std::vector<double>> inputs, std::span<const double> targets, TrainingConfig cfg) {
	inputs

};

double Ensemble::predict_tree(std::span<const double> input) const {

};

double Ensemble::predict(std::span<const double> input) const {

}
// std::vector<std::vector<Node>> trees_;
	// double base_ {0.0};
	// double learning_rate_ {0.1};
}

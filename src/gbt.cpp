#include "gbt.h"
#include "dataset.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <cmath>
#include <ranges>
#include <span>
#include <vector>

namespace gbt {
// explicit Ensemble();

void fit(const dataset::Dataset& data, std::span<const double> targets, const TrainingConfig& cfg = {}) {
	// base_ = inputs;

};

double Ensemble::predict_tree(std::span<const double> input) const {

};

double Ensemble::predict(std::span<const double> input) const {

}

float loss_function(float output, float target) {
	return std::pow((output - target), 2);
}

float mean(const std::vector<float>& v) {
	if (v.empty()) return 0.0f;
	return std::reduce(v.begin(), v.end(), 0.0) / v.size();
}

float score(std::span<const float> target, const float prediction) {
	float sum {0};
	for (auto t : target) {
		sum += loss_function(prediction, t);
	}
	return sum;
}

// NodeStub search(const dataset::Dataset& dataset, std::span<const float> target, std::span<size_t> examples, TrainingConfig& cfg) {
// 	// this should return optifeaturesmal threshold for a feautres set and a targets set
// 	NodeStub nodestub {};
// 	size_t n_right {examples.size() - cfg.min_samples_leaf};
// 	float sn;
// 	float right_sum{0}, left_sum{0}, final_sn{0};
//
// 	for (auto e : examples) {
// 		final_sn += target[e];
// 	}
// 	right_sum = final_sn;
//
// 	for (size_t f = 0; f < dataset.n_inputs; ++f) {
// 		// loop over every feature
// 		// sort the examples array by feature size
// 		n_right = examples.size() - cfg.min_samples_leaf;
// 		left_sum = right_sum = 0;
// 		std::sort(examples.begin(), examples.end(), [&](const size_t a, const size_t b) {
// 			return dataset.get_inputs(a)[f] < dataset.get_inputs(b)[f]; });
// 		for (auto e : examples.first(cfg.min_samples_leaf)) {
// 			left_sum += target[e];
// 			right_sum -= target[e];
// 		}
// 		for (size_t n_left {cfg.min_samples_leaf}; n_left <= examples.size() - cfg.min_samples_leaf; ++n_left) {
// 			// loop over every example
// 			const float split_target {target[examples[n_left]]};
//
// 			sn = pow(left_sum, 2) / n_left + pow(right_sum, 2) / n_right;
// 			if (sn > final_sn) {
// 				nodestub.threshold = std::midpoint(dataset.get_inputs(examples[n_left - 1])[f], dataset.get_inputs(examples[n_left])[f]);
// 				nodestub.feature = f;
// 				nodestub.found = true;
// 				final_sn = sn;
//
// 			}
// 			left_sum += split_target;
// 			right_sum -= split_target;
// 			n_right -= 1;
// 			if (dataset.get_inputs(examples[n_left])[f] == dataset.get_inputs(examples[n_left + 1])[f]) ++n_left;
// 		}
// 	}
// 	return nodestub;
// }

Node Ensemble::search(const dataset::Dataset& dataset, std::span<const float> target, std::span<size_t> examples, TrainingConfig cfg) {
	// Node node {};
	Node node {};
	node.is_leaf = false;
	float sum {0};
	for (auto e : examples) {
		sum += target[e];
	}
	node.value = sum / examples.size();
	const size_t n = examples.size();
	const size_t msl = std::max<size_t>(cfg.min_samples_leaf, 1);
	if (n < 2 * msl) return node;

	double total = 0;
	for (auto e : examples) total += target[e];
	double final_sn = total * total / n; // no-split score

	for (size_t f = 0; f < dataset.n_inputs; ++f) {
		auto x = [&](size_t e) { return dataset.get_inputs(e)[f]; };
		std::sort(examples.begin(), examples.end(), [&](size_t a, size_t b) { return x(a) < x(b); });

		double left_sum = 0;
		for (size_t n_left = 1; n_left <= n - msl; ++n_left) {
			left_sum += target[examples[n_left - 1]]; // always update
			if (n_left < msl) continue;
			const float lo = x(examples[n_left - 1]), hi = x(examples[n_left]);
			if (lo == hi) continue; // only skip scoring
			const double right_sum = total - left_sum;
			const double sn = left_sum * left_sum / n_left + right_sum * right_sum / (n - n_left);
			if (sn > final_sn) {
				final_sn = sn;
				// node = {f, std::midpoint(lo, hi), true};
				node.feature = f;
				node.threshold = std::midpoint(lo, hi);
				node.is_leaf = false;
				node.l_examples = examples.first(n_left);
				node.r_examples = examples.last(n_left);
			}
		}
	}
	return node;
}

std::vector<Node> Ensemble::build_tree(const dataset::Dataset& data, std::span<const float> residuals, const TrainingConfig& cfg, size_t depth) {
	// NodeStub nodestub;
	Node node, left_node, right_node;
	std::vector<Node> tree;
	int premature_leaves {0};
	// ( depth + 1 ) ^ 2 reserves enough space for each node and leaf in a tree. so for a ddepth 3 tree, there are 7 nodes and 8 leaves, so 15 nodes (3+1)^2
	tree.reserve(pow(depth+1, 2) - 1);
	// trees start building with all examples
	std::vector<size_t> examples(data.n_examples);
	iota(examples.begin(), examples.end(), 0);

	node = search(data, residuals, examples, cfg);
	node.left = 1;
	node.right = 2;
	node.parent = 0;
	node.position = 0;
	tree.push_back(node);

	for (size_t d = 1; d < depth; ++d) {
		left_node.position = tree.size(); // appends to the end, as such its location is determines by the length of the tree thus far, which counts up from 1. convenient!
		left_node.parent = ( left_node.position ) / 2; // left node position will always be an odd number so this functionally floor divides perfectly into the index of its parent
		left_node = search(data, residuals, tree[left_node.parent].l_examples, cfg);
		if ( left_node.is_leaf == true ) {
			premature_leaves++;
			for (auto e : tree[left_node.parent].l_examples ) left_node.value += residuals[e];
			left_node.value /= tree[left_node.parent].l_examples.size();
			tree.push_back(left_node);
		} else {
			left_node.left = left_node.position * 2 + 1 - premature_leaves;
			left_node.right = left_node.position * 2 + 2 - premature_leaves;
		}
		right_node.position = tree.size(); // appends to the end, as such its location is determines by the length of the tree thus far, which counts up from 1. convenient!
		right_node.parent = ( right_node.position ) / 2; // right node position will always be an odd number so this functionally floor divides perfectly into the index of its parent
		right_node = search(data, residuals, tree[right_node.parent].r_examples, cfg);
		if ( right_node.is_leaf == true ) {
			premature_leaves++;
			for (auto e : tree[right_node.parent].r_examples ) right_node.value += residuals[e];
			right_node.value /= tree[right_node.parent].r_examples.size();
			tree.push_back(right_node);
		} else {
			right_node.left = right_node.position * 2 + 1 - premature_leaves;
			right_node.right = right_node.position * 2 + 2 - premature_leaves;
		}
	}
	int leaves = pow(depth, 2) - premature_leaves;
	for (int i = 0; i < leaves; ++i) {
		if ( i % 2 == 0 ) {
			left_node.position = tree.size(); // appends to the end, as such its location is determines by the length of the tree thus far, which counts up from 1. convenient!
			left_node.parent = ( left_node.position ) / 2; // left node position will always be an odd number so this functionally floor divides perfectly into the index of its parent
			premature_leaves++;
			for (auto e : tree[left_node.parent].l_examples ) left_node.value += residuals[e];
			left_node.value /= tree[left_node.parent].l_examples.size();
			left_node.is_leaf = true;
			tree.push_back(left_node);
		} else {
			left_node.position = tree.size(); // appends to the end, as such its location is determines by the length of the tree thus far, which counts up from 1. convenient!
			left_node.parent = ( left_node.position ) / 2; // left node position will always be an odd number so this functionally floor divides perfectly into the index of its parent
			premature_leaves++;
			for (auto e : tree[left_node.parent].l_examples ) left_node.value += residuals[e];
			left_node.value /= tree[left_node.parent].l_examples.size();
			tree.push_back(left_node);

		}

	}
	return tree;
};
}

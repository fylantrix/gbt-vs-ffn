#include "gbt.h"
#include "dataset.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <cmath>
#include <span>
#include <vector>

namespace gbt {
// explicit Ensemble();


float Ensemble::predict_tree(std::span<const float> input) const {
	// the very last tree
	const Node* tree = nodes_.data() + trees_.back();
	int i = 0;
	while ( tree[i].left != 0 ) {
		// this just works. dont think about it too much
		i = tree[i].left + (input[tree[i].feature] >= tree[i].value);
	}
	return tree[i].value;
}

float Ensemble::predict(std::span<const float> input) const {
	float prediction {base_};
	for (size_t start : trees_) {
		const Node* tree = nodes_.data() + start;
		size_t i = 0;
		while (tree[i].left != 0)
			i = tree[i].left + (input[tree[i].feature] >= tree[i].value);
		prediction += learning_rate_ * tree[i].value;
	}
	return prediction;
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

size_t Ensemble::search(const dataset::Dataset& data, std::span<const float> target, std::span<size_t> examples, const TrainingConfig& cfg, Node& node) {
	const size_t n = examples.size();
	const size_t msl = std::max<size_t>(cfg.min_samples_leaf, 1);
	if (n < 2 * msl) return 0;

	double total = 0;
	for (auto e : examples) total += target[e];
	double final_sn = total * total / n; // no-split score
	size_t best_left = 0;
	for (size_t f = 0; f < data.n_inputs; ++f) {
		// lambda for convenience
		auto x = [&](size_t e) { return data.get_inputs(e)[f]; };
		// sort per feature, such that we can split by index to find the best split instead of deriving some complex formula/etc
		std::sort(examples.begin(), examples.end(), [&](size_t a, size_t b) { return x(a) < x(b); });

		double left_sum = 0;
		// now scan over all the features
		for (size_t n_left = 1; n_left <= n - msl; ++n_left) {
			left_sum += target[examples[n_left - 1]]; // always update
			if (n_left < msl) continue; // sum up left sum up till msl
			const float lo = x(examples[n_left - 1]), hi = x(examples[n_left]);
			if (lo == hi) continue; // only skip scoring
			const double right_sum = total - left_sum;
			const double sn = left_sum * left_sum / n_left + right_sum * right_sum / (n - n_left);
			if (sn > final_sn) {
				final_sn = sn;
				best_left = n_left;
				node.feature = f;
				const float t = std::midpoint(lo, hi);
				node.value = t > lo ? t : hi;
			}
		}
	}
	if (best_left)
		std::partition(examples.begin(), examples.end(), [&](size_t e) { return data.get_inputs(e)[node.feature] < node.value; });
	return best_left;
}

std::vector<Node> Ensemble::build_tree(const dataset::Dataset& data, std::span<const float> residuals, const TrainingConfig& cfg) {
	std::vector<size_t> examples(data.n_examples);
	std::iota(examples.begin(), examples.end(), 0);
	std::vector<Node> tree(1);
	std::vector<std::span<size_t>> rows {examples}; // rows[i] = examples in tree[i]

	size_t d = 0, level_end = 1;
	for (size_t i = 0; i < tree.size(); ++i) {
		if (i == level_end) { ++d; level_end = tree.size(); }

		const auto r = rows[i];
		double sum = 0;
		for (auto e : r) sum += residuals[e];
		tree[i].value = sum / r.size();

		if (d == cfg.max_depth) continue;
		const size_t n_left = search(data, residuals, r, cfg, tree[i]);
		if (!n_left) continue;

		tree[i].left = tree.size(); // one past the last index
		tree.resize(tree.size() + 2); // adding the leaves into one past and 2 past the index
		rows.push_back(r.first(n_left));
		rows.push_back(r.subspan(n_left));
	}
	return tree;
};
void Ensemble::fit(const dataset::Dataset& data, const TrainingConfig& cfg) {
	float sum {0};
	// std::vector<int> targets(data.y.size());
	std::vector<float> targets = data.y;

	for (size_t i = 0; i < targets.size(); ++i) sum += targets[i];
	sum /= targets.size();
	// base tree
	base_ = sum;
	learning_rate_ = cfg.learning_rate;

	for (size_t i = 0; i < targets.size(); ++i) {
		// initialise base resiidual
		targets[i] -= base_;
	}
	for (size_t i = 0; i < cfg.n_trees; ++i) {
		// build all trees up till cfg n trees
		trees_.push_back(nodes_.size());
		std::vector<Node> tree = build_tree(data, targets, cfg);
		// push nodes
		for (auto n : tree) nodes_.push_back(n);
		for (size_t j = 0; j < data.n_examples; ++j) {
			// update residuals
			targets[j] -= learning_rate_ * predict_tree(data.get_inputs(j));
		}
	}
};

float Ensemble::score(const dataset::Dataset& data) const {
	double sum {0.0};
	for (size_t i = 0; i < data.n_examples; ++i) {
		const double d = data.get_target(i)[0] - predict(data.get_inputs(i));
		sum += d * d;
	}
	return sum / (data.n_examples * data.n_targets);
}

}


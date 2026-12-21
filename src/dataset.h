#pragma once
#include <cstddef>
#include <vector>
#include <span>
#include <string>

namespace dataset {
struct Dataset {
	std::vector<float> inputs;
	std::vector<float> y;
	std::size_t n_examples, n_inputs, n_targets;

	std::span<const float> get_inputs(std::size_t example) const { return {inputs.data() + example * n_inputs, n_inputs}; }
	std::span<const float> get_target(std::size_t i) const { return {y.data() + i * n_targets, n_targets}; }

	static void normalise(Dataset& data);
};

Dataset load_csv(const std::string& path, std::span<const std::size_t> target_cols, bool has_header = true);

}

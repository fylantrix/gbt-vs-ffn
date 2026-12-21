#include "dataset.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace dataset {

Dataset load_csv(const std::string& path, std::span<const std::size_t> target_cols, bool has_header) {
    std::ifstream file(path);
    // verify file exists
    if (!file) throw std::runtime_error("cannot open " + path);

    Dataset data {};
    data.n_targets = target_cols.size();

    std::string line, field;
    if (has_header) std::getline(file, line); // discard header

    while (std::getline(file, line)) {
        // while we can read the file
        if (line.empty()) continue;
        std::istringstream stream(line);
        std::size_t col = 0;
        for (; std::getline(stream, field, ','); ++col) {
            const bool is_target = std::ranges::find(target_cols, col) != target_cols.end();
            // push to respective vectors
            (is_target ? data.y : data.inputs).push_back(std::stof(field));
        }

        if (data.n_examples == 0) data.n_inputs = col - data.n_targets; // first row sets the width
        ++data.n_examples; // increment examples
        if (data.inputs.size() != data.n_examples * data.n_inputs || data.y.size() != data.n_examples * data.n_targets)
            // verify that data is uniform and correctly organised in CSV
            throw std::runtime_error("wrong number of columns in data row " + std::to_string(data.n_examples) + " of " + path);
    }
    return data;
}

void Dataset::normalise(Dataset& data) {
    std::vector<double> mean(data.n_inputs, 0.0), var(data.n_inputs, 0.0);
    for (size_t e = 0; e < data.n_examples; ++e) {
        for (size_t f = 0; f < data.n_inputs; ++f) {
            mean[f] += data.get_inputs(e)[f];
        }
    }
    for (size_t f = 0; f < mean.size(); ++f) {
        mean[f] /= data.n_examples;
    }
    for (size_t e = 0; e < data.n_examples; ++e) {
        for (size_t f = 0; f < data.n_inputs; ++f) {
            var[f] += std::pow(data.get_inputs(e)[f] - mean[f], 2);
        }
    }
    for (size_t f = 0; f < mean.size(); ++f) {
        var[f] /= data.n_examples;
    }
    for (size_t e = 0; e < data.n_examples; ++e) {
        for (size_t f = 0; f < data.n_inputs; ++f) {
            data.inputs[e*data.n_inputs+f] = (data.inputs[e*data.n_inputs+f] - mean[f]) / std::sqrt(var[f]);
        }
    }
}

}

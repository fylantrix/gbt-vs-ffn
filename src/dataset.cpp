#include "dataset.h"
#include <algorithm>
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

}

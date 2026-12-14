#include "ffn.h"
#include "dataset.h"
#include <array>
#include <cstddef>
#include <iostream>
#include <span>
using namespace std;

constexpr array<size_t, 4> TOPOLOGY {2, 256, 256, 1};
constexpr uint32_t SEED {15};
constexpr array<const size_t, 1> TARGET_COLS {{1}};
const ffn::TrainingConfig FFN {
    .learning_rate {0.001}, // learning rate
    .epochs {1000}, // training epochs
    .batch_size {10}, // training examples per batch for SGD
};
const dataset::Dataset XOR {
    .inputs {0,0, 1,0, 0,1, 1,1},
    .y {0, 1, 1, 0},
    .n_examples = 4, .n_inputs = 2, .n_targets = 1,
};
const dataset::Dataset X2 {
    .inputs {1, 2, 3, 4, 5, 6},
    .y {2, 4, 6, 8, 10, 12},
    .n_examples = 6, .n_inputs = 1, .n_targets = 1,
};
// const array<vector<float>, 4> targets{{{0},{1},{1},{0}}};

int main() {
    // dataset::Dataset XOR = dataset::load_csv("data/xor.csv", TARGET_COLS, true);
    // dataset::Dataset cal_housing = dataset::load_csv("data/california_housing.csv", TARGET_COLS, true);
    ffn::Network net{TOPOLOGY, SEED};
    net.fit(XOR, FFN);
    for (size_t i = 0; i < XOR.n_examples; ++i) {
        const auto x = XOR.get_inputs(i);
        cout << x[0] << " ^ " << x[1] << " = " << net.infer(x)[0] << '\n';
    }
}

#include "ffn.h"
// #include "gbt.h"
#include "dataset.h"
#include <array>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <span>
using namespace std;

constexpr array<size_t, 4> TOPOLOGY {8, 64, 64, 1};
constexpr uint32_t SEED {15};
constexpr array<const size_t, 1> TARGET_COLS {{8}};
const ffn::TrainingConfig FFN {
    .learning_rate {0.001}, // learning rate
    .epochs {1000}, // training epochs
    .batch_size {200}, // training examples per batch for SGD
};
// const gbt::TrainingConfig GBT {
// 	.learning_rate {0.1},
// 	.n_trees {100},
// 	.max_depth {3},
// 	.min_samples_leaf {1},
// };
// const dataset::Dataset XOR {
//     .inputs {0,0, 1,0, 0,1, 1,1},
//     .y {0, 1, 1, 0},
//     .n_examples = 4, .n_inputs = 2, .n_targets = 1,
// };
const dataset::Dataset X2 {
    .inputs {1, 2, 3, 4, 5, 6},
    .y {2, 4, 6, 8, 10, 12},
    .n_examples = 6, .n_inputs = 1, .n_targets = 1,
};
// const array<vector<float>, 4> targets{{{0},{1},{1},{0}}};

int main() {
    // gbt::Ensemble tr;
    // vector<gbt::Node> tree = tr.build_tree(X2, X2.y, GBT, 3);
    // for (auto node : tree) {
    //     cout << node.position << " ";
    // }
    //
    // dataset::Dataset XOR = dataset::load_csv("data/xor.csv", TARGET_COLS, true);
    cout <<"try load data" << "\n";
    dataset::Dataset cal_housing = dataset::load_csv("data/california_housing.csv", TARGET_COLS, true);

    dataset::Dataset::normalise(cal_housing);
    cout << "we load the data" << "\n";
    ffn::Network net{TOPOLOGY, SEED};
    cout << "we build tthe thingy" << "\n";
    net.fit(cal_housing, FFN);
    cout << "we fit the nw" << "\n";
    for (size_t i = 0; i < 20; ++i) {
        const auto x = cal_housing.get_inputs(i);
        cout <<  "our prediction: " << net.infer(x)[0] << " actual value: " << cal_housing.get_target(i)[0] << "\n";
    }
    cout << "loss over the whole training set: " << net.score(cal_housing) << "\n";
    cout << "epochs: " << FFN.epochs;
    // for (size_t i = 0; i < XOR.n_examples; ++i) {
    //     const auto x = XOR.get_inputs(i);
    //     cout << x[0] << " ^ " << x[1] << " = " << net.infer(x)[0] << '\n';
    // }
}

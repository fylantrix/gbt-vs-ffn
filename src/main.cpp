#include "ffn.h"
#include <array>
#include <cstddef>
#include <iostream>
#include <span>
using namespace std;

constexpr array<size_t, 3 > TOPOLOGY {2, 8, 1};
const array<vector<float>, 4> inputs{{{0,0},{1,0},{0,1},{1,1}}};
const array<vector<float>, 4> targets{{{0},{1},{1},{0}}};

int main() {
    ffn::Network net{TOPOLOGY, 15};
    net.fit(inputs, targets);
    for (const auto& x : inputs) {
        cout << x[0] << " ^ " << x[1] << " = " << net.predict(x)[0] << '\n';
    }
}

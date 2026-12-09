#include <vector>
#include <span>

namespace gbt {

struct TrainingConfig {
	double learning_rate {0.1};
	// size_t learning_rate {0.1};
};

struct Stump {
	// condition 
	// left
	// right
};

class Tree {
public:
	explicit Tree();
	std::span<double> infer(std::span<const double> input);
	void boost();
	void fit(std::span<const double> input, std::span<const double> target, double learning_rate);
	std::vector<double> predict(std::span<const double> input);
private:
	std::vector<Stump> stumps_;
};

}

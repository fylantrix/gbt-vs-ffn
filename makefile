CXX := g++
CXXFLAGS := -std=c++20 -Wall -Wextra -march=native -ffast-math
BUILD := build
SRCS := src/main.cpp src/ffn.cpp src/dataset.cpp
HDRS := src/ffn.h src/dataset.h
OBJS := $(SRCS:src/%.cpp=$(BUILD)/%.o)

$(BUILD)/main: $(OBJS)
	$(CXX) $(CXXFLAGS) $(OBJS) -o $@

$(BUILD)/%.o: src/%.cpp $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -O3 -c $< -o $@

$(BUILD)/main_dev: $(SRCS) $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -O0 -pipe $(SRCS) -o $@

$(BUILD)/main_debug: $(SRCS) $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -g -O0 -fsanitize=address,undefined $(SRCS) -o $@

$(BUILD):
	mkdir -p $@

main: $(BUILD)/main
dev: $(BUILD)/main_dev
debug: $(BUILD)/main_debug

run: $(BUILD)/main
	./$(BUILD)/main

clean:
	rm -rf $(BUILD)

.PHONY: main dev debug run clean

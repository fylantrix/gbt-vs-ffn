CXX := g++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra

main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: run debug clean

run: main
	./main

debug: main.cpp
	$(CXX) -std=c++20 -g -O0 -Wall -Wextra -fsanitize=address,undefined $< -o main_debug

clean:
	rm -f main main_debug

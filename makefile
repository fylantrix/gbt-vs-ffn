CXX := g++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra
SRCS := main.cpp ffn.cpp
OBJS := $(SRCS:.cpp=.o)
HDRS := ffn.h

main: $(OBJS)
	$(CXX) $(OBJS) -o $@

%.o: %.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

dev: $(SRCS) $(HDRS)
	$(CXX) -std=c++20 -O0 -Wall -Wextra -pipe $(SRCS) -o main_dev

debug: $(SRCS) $(HDRS)
	$(CXX) -std=c++20 -g -O0 -Wall -Wextra -fsanitize=address,undefined $(SRCS) -o main_debug

run: main
	./main

clean:
	rm -f main main_dev main_debug $(OBJS)

.PHONY: run dev debug clean

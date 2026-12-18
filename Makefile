CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
BUILD := build

.PHONY: all test clean
all: $(BUILD)/char-markov $(BUILD)/word-markov $(BUILD)/char-baseline

$(BUILD):
	mkdir -p $@

$(BUILD)/char-markov: src/markov.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/word-markov: src/token.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/char-baseline: src/back.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test: all
	printf '2\nth\nexit\n' | $(BUILD)/char-markov examples/sample.txt | grep -q 'Training complete'
	printf 'the moon\nexit\n' | $(BUILD)/word-markov examples/sample.txt | grep -q 'the moon'
	printf 'the \nexit\n' | $(BUILD)/char-baseline examples/sample.txt | grep -q 'Predicting'

clean:
	rm -r $(BUILD)

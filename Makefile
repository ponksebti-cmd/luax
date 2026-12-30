CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter
LDFLAGS  ?=

# OpenMP gives a solid speedup on multi-core machines. If your compiler lacks
# it, build with: make OPENMP=0
OPENMP ?= 1
ifeq ($(OPENMP),1)
  CXXFLAGS += -fopenmp
  LDFLAGS  += -fopenmp
endif

# Only use host-specific codegen for local builds.
ifeq ($(NATIVE),1)
  CXXFLAGS += -march=native
endif

SRC = src/main.cpp src/model.cpp src/spiking.cpp
OBJ = $(SRC:.cpp=.o)
HDR = src/model.hpp src/tensor.hpp src/tokenizer.hpp src/spiking.hpp

all: llm

llm: $(OBJ)
	$(CXX) $(OBJ) -o $@ $(LDFLAGS)

src/%.o: src/%.cpp $(HDR)
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

tests/gradcheck: tests/gradcheck.cpp src/model.o $(HDR)
	$(CXX) $(CXXFLAGS) -Isrc tests/gradcheck.cpp src/model.o -o $@ $(LDFLAGS)

tests/snncheck: tests/snncheck.cpp src/spiking.o $(HDR)
	$(CXX) $(CXXFLAGS) -Isrc tests/snncheck.cpp src/spiking.o -o $@ $(LDFLAGS)

test: tests/gradcheck tests/snncheck llm
	./tests/gradcheck
	./tests/snncheck

clean:
	rm -f llm $(OBJ) tests/gradcheck tests/snncheck

.PHONY: all clean test

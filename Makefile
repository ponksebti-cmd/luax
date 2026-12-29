# luax - top-level build wrapper around the bundled LuaJIT submodule.
#
# LuaJIT lives in the `luajit/` git submodule. This Makefile forwards common
# targets to it, plus an opt-in speed-tuned build and a benchmark target.

LUAJIT := luajit

# Speed-tuned build flags (opt-in via `make tuned`). -march=native makes the
# binary specific to this CPU, so it is NOT the default build.
TUNED_CCOPT     := -O3 -fomit-frame-pointer -fno-plt
TUNED_CCOPT_x64 := -march=native -mtune=native
TUNED_LTO       := -flto=auto

.PHONY: all build tuned test bench clean install
.DEFAULT_GOAL := build

all build:
	$(MAKE) -C $(LUAJIT)

# Rebuild LuaJIT with aggressive compiler optimizations and LTO.
tuned:
	$(MAKE) -C $(LUAJIT) clean
	$(MAKE) -C $(LUAJIT) CCOPT="$(TUNED_CCOPT)" CCOPT_x64="$(TUNED_CCOPT_x64)" \
		LDFLAGS="$(TUNED_LTO)" XCFLAGS="$(TUNED_LTO)"

test: build
	$(MAKE) -C $(LUAJIT) test

# Run the benchmark suite with the aggressive JIT settings (bench/jit-aggressive.lua).
bench: build
	./$(LUAJIT)/src/luajit -e 'dofile("bench/jit-aggressive.lua")' bench/benchmarks.lua 1

install:
	$(MAKE) -C $(LUAJIT) install

clean:
	$(MAKE) -C $(LUAJIT) clean

# luax

A project built around [LuaJIT](https://luajit.org/), a Just-In-Time (JIT)
compiler for the Lua programming language.

LuaJIT is brought in as a git submodule at `luajit/` (pointing at
[github.com/LuaJIT/LuaJIT](https://github.com/LuaJIT/LuaJIT)), so the project
always tracks a known upstream revision while keeping the engine's source
alongside the project code.

## Getting the source

```sh
git clone --recurse-submodules <this-repo>
# or, if already cloned:
git submodule update --init --recursive
```

## Building

From the project root:

```sh
make          # builds the bundled LuaJIT into luajit/src/luajit
make test     # builds and runs the LuaJIT test suite
make install  # installs LuaJIT (honours PREFIX, default /usr/local)
make tuned    # rebuild with -O3 -march=native and LTO (this CPU only)
make bench    # run bench/benchmarks.lua with aggressive JIT settings
make clean    # cleans the LuaJIT build
```

You can also build directly inside the submodule:

```sh
cd luajit && make
./src/luajit -e 'print(jit.version)'
```

## Layout

| Path        | Description                                            |
|-------------|--------------------------------------------------------|
| `luajit/`   | Git submodule: the LuaJIT 2.1 source tree and build.   |
| `Makefile`  | Root wrapper that forwards targets to the submodule.   |
| `bench/`    | Benchmark suite and aggressive JIT settings file.      |

## License

LuaJIT itself is MIT licensed — see `luajit/COPYRIGHT`. Project-specific code
added here is released under the same license unless noted otherwise.

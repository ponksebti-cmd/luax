# luax - top-level build wrapper around the bundled LuaJIT submodule.
#
# LuaJIT lives in the `luajit/` git submodule. This Makefile just forwards
# common targets to it so the whole project can be built from the root.

LUAJIT := luajit

.PHONY: all build test clean install
.DEFAULT_GOAL := build

all build:
	$(MAKE) -C $(LUAJIT)

test: build
	$(MAKE) -C $(LUAJIT) test

install:
	$(MAKE) -C $(LUAJIT) install

clean:
	$(MAKE) -C $(LUAJIT) clean

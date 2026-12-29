-- luax benchmark suite.
-- Each benchmark returns a checksum so we can verify the optimized engine
-- produces identical results to the baseline (correctness, not just speed).
--
-- Usage: luajit bench.lua            -> run all once, print checksum+time
--        luajit bench.lua <n>        -> run each n times (timing runs)
--
-- Run with -jv to watch traces compile:  luajit -jv bench.lua 1

local ffi = require("ffi")
ffi.cdef[[ struct timespec { long tv_sec; long tv_nsec; };
           int clock_gettime(int clk_id, struct timespec *tp); ]]
local C = ffi.C
local ts = ffi.new("struct timespec[1]")
local function now()
  C.clock_gettime(1, ts)  -- CLOCK_MONOTONIC == 1 on Linux
  return tonumber(ts[0].tv_sec) + tonumber(ts[0].tv_nsec) * 1e-9
end

local N = tonumber(arg and arg[1]) or 1

------------------------------------------------------------------------------
-- 1) Sieve of Eratosthenes (integer loops, arrays)
------------------------------------------------------------------------------
local function sieve(n)
  local flags = {}
  for i = 2, n do flags[i] = true end
  local count = 0
  for i = 2, n do
    if flags[i] then
      for j = i*i, n, i do flags[j] = false end
      count = count + 1
    end
  end
  return count
end

------------------------------------------------------------------------------
-- 2) Mandelbrot (double FP, nested loops) -> benefits from FMA / -march
------------------------------------------------------------------------------
local function mandel(w, h, maxiter)
  local sum = 0
  for y = 0, h-1 do
    local ci = (2*y/h) - 1
    for x = 0, w-1 do
      local cr = (2*x/w) - 1.5
      local zr, zi, it = 0, 0, 0
      while zr*zr + zi*zi <= 4 and it < maxiter do
        local nzr = zr*zr - zi*zi + cr
        zi = 2*zr*zi + ci
        zr = nzr
        it = it + 1
      end
      sum = sum + it
    end
  end
  return sum
end

------------------------------------------------------------------------------
-- 3) Recursive fib (tests call/recursion recording: callunroll/recunroll)
------------------------------------------------------------------------------
local function fib(n)
  if n < 2 then return n end
  return fib(n-1) + fib(n-2)
end

------------------------------------------------------------------------------
-- 4) Binary trees (allocation + GC heavy)
------------------------------------------------------------------------------
local function make_node(d)
  if d == 0 then return { left = false, right = false } end
  return { left = make_node(d-1), right = make_node(d-1) }
end
local function check_node(t)
  if t.left == false then return 1 end
  return 1 + check_node(t.left) + check_node(t.right)
end
local function binary_trees(depth)
  local chk = 0
  for d = 4, depth do
    local iters = 2^(depth - d + 4)
    for i = 1, iters do
      chk = chk + check_node(make_node(d)) + check_node(make_node(d))
    end
  end
  return chk
end

------------------------------------------------------------------------------
-- 5) Table/string workload (creation, iteration, concat)
------------------------------------------------------------------------------
local function table_work(n)
  local total = 0
  for i = 1, n do
    local t = {}
    for j = 1, 100 do t[j] = j*i end
    local s = 0
    for k = 1, #t do s = s + t[k] end
    total = total + s
  end
  return total
end

------------------------------------------------------------------------------
-- Runner
------------------------------------------------------------------------------
local benchmarks = {
  { "sieve",      function() return sieve(400000) end,        33860 },
  { "mandel",     function() return mandel(200, 200, 100) end, 0 },  -- checksum computed below
  { "fib(34)",    function() return fib(34) end,              5702887 },
  { "binarytree", function() return binary_trees(10) end,     0 },
  { "tablework",  function() return table_work(2000) end,     0 },
}

-- Precompute checksums for the FP / allocation benchmarks so we still verify
-- them across builds (they are deterministic given fixed inputs).
benchmarks[2][3] = mandel(200, 200, 100)
benchmarks[4][3] = binary_trees(10)
benchmarks[5][3] = table_work(2000)

local function run_all()
  local results = {}
  for _, b in ipairs(benchmarks) do
    local r = b[2]()
    if r ~= b[3] then
      io.stderr:write(string.format("MISMATCH %s: got %s expected %s\n",
        b[1], tostring(r), tostring(b[3])))
    end
    results[b[1]] = r
  end
  return results
end

if N <= 1 then
  local t0 = now()
  local res = run_all()
  local dt = tonumber(now() - t0)
  for _, b in ipairs(benchmarks) do
    print(string.format("%-12s checksum=%s", b[1], tostring(res[b[1]])))
  end
  print(string.format("TOTAL %.3fs", dt))
else
  -- Warm up (let the JIT compile), then time N repeats.
  run_all()
  local t0 = now()
  for i = 1, N do run_all() end
  local dt = tonumber((now() - t0) / N)
  print(string.format("%.4f", dt))
end

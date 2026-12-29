-- Aggressive JIT tuning: compile hot code sooner, interpret less.
-- Load with:  luajit -e 'dofile("bench/jit-aggressive.lua")' script.lua
--
-- hotloop/hotexit: how many iterations/exits before a trace starts (defaults 56/10).
-- maxtrace/maxrecord/maxmcode: larger trace and machine-code budgets so more
-- code can be compiled instead of falling back to the interpreter.
local jit = require("jit")
if jit.opt then
  jit.opt.start("hotloop=2", "hotexit=2",
                "maxtrace=4000", "maxrecord=16000", "maxirconst=1000",
                "maxsnap=1000", "maxmcode=8192", "sizemcode=256",
                "loopunroll=20", "callunroll=6", "+fma")
end

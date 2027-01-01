#!/usr/bin/env bash
# One command for the whole concept experiment: build, data, tests, two trained
# models, and their scores. Everything lands in ./runs/ (gitignored).
#
#   ./tools/run_all.sh              full run: 4000 steps per model (~30-60 min)
#   ./tools/run_all.sh --quick      smoke test: 300 steps (~2 min)
#   ./tools/run_all.sh --steps N    custom step count
#   ./tools/run_all.sh --setup      install, build and test only (no training)
#
# macOS: Homebrew supplies libomp (and python3 if missing). Xcode is not needed;
# Homebrew only asks for the small Command Line Tools package, which provides make.
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS=4000
BLANK=24
SETUP_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --quick) STEPS=300 ;;
        --setup) SETUP_ONLY=1 ;;
        --steps) STEPS="$2"; shift ;;
        -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

say() { printf '\n== %s\n' "$*"; }

say "environment"
if [ "$(uname -s)" = "Darwin" ]; then
    if ! command -v brew >/dev/null 2>&1; then
        cat <<'MSG'
Homebrew is not installed. Install it once (this asks for your password and
may install the Command Line Tools), then run this script again:

  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
MSG
        exit 1
    fi
    brew list libomp >/dev/null 2>&1 || brew install libomp
    command -v python3 >/dev/null 2>&1 || brew install python
fi
command -v make >/dev/null 2>&1 || { echo "make not found"; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "python3 not found"; exit 1; }
echo "ok: $(uname -s) $(uname -m), $(python3 --version)"

say "build"
JOBS=$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 2)
make -j"$JOBS"

say "concept data"
python3 tools/make_concepts.py --big

say "tests"
make test

if [ "$SETUP_ONLY" = "1" ]; then
    say "setup complete"
    echo "run the experiment with:  ./tools/run_all.sh --quick   (or without --quick for the full run)"
    exit 0
fi

mkdir -p runs
FIT="--ctx 192 --batch 16 --steps $STEPS --blank $BLANK"

say "training: attention head and linear baseline, $STEPS steps each, in parallel"
./llm snn fit data/concepts_qa.txt $FIT --head attn --head-units 32 --out runs/attn.bin > runs/attn.log 2>&1 &
p_attn=$!
./llm snn fit data/concepts_qa.txt $FIT --out runs/linear.bin > runs/linear.log 2>&1 &
p_lin=$!
wait "$p_attn"
wait "$p_lin"

say "scoring (held-out test, gap $BLANK)"
QA="data/concepts_test.txt --candidates data/concepts_candidates.txt --blank $BLANK"
: > runs/SUMMARY.txt
for name in linear attn; do
    echo "== $name" | tee -a runs/SUMMARY.txt
    ./llm snn qa $QA --model "runs/$name.bin" | tee "runs/$name.qa.txt" | grep -E "correct|retrieve|yesno" | tee -a runs/SUMMARY.txt
    echo "-- $name with --debias 0.5 (diagnostic)" | tee -a runs/SUMMARY.txt
    ./llm snn qa $QA --model "runs/$name.bin" --debias 0.5 | tee "runs/$name.debias.txt" | grep -E "correct|retrieve|yesno" | tee -a runs/SUMMARY.txt
done

say "done"
echo "summary: runs/SUMMARY.txt"
echo "models:  runs/attn.bin, runs/linear.bin   logs: runs/*.log"

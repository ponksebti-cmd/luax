#!/bin/sh
# Fetches a corpus worth training on: tiny-Shakespeare (~1.1 MB, 65 distinct
# bytes), the classic char-level benchmark from karpathy/char-rnn.
#
#   ./tools/get_data.sh [output-path]     (default: data/shakespeare.txt)
#
# The corpus is not committed to the repository; this script recreates it.
set -e

out="${1:-data/shakespeare.txt}"
url="https://codeload.github.com/karpathy/char-rnn/tar.gz/refs/heads/master"
inner="char-rnn-master/data/tinyshakespeare/input.txt"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "downloading $url"
if command -v curl >/dev/null 2>&1; then
    curl -sSL --fail --max-time 120 -o "$tmp/cr.tgz" "$url"
else
    wget -q -O "$tmp/cr.tgz" "$url"
fi

tar xzf "$tmp/cr.tgz" -C "$tmp" "$inner"
mkdir -p "$(dirname "$out")"
cp "$tmp/$inner" "$out"

echo "wrote $out ($(wc -c < "$out") bytes)"

#!/bin/sh
# Fetches ~20 MB of clean English prose for a 30-minute training run:
# 46 Project Gutenberg editions of Leo Tolstoy (public domain in the US),
# from the erinvk/DAML-Assignment-1 repository's header-stripped copies.
#
#   ./tools/get_tolstoy.sh [output-path]     (default: data/tolstoy.txt)
#
# The output is not committed; this script recreates it. Gutenberg licence
# text is removed from the files only where it is boilerplate; a few
# translator and proofreader credits remain (harmless for training).
set -e

out="${1:-data/tolstoy.txt}"
url="https://codeload.github.com/erinvk/DAML-Assignment-1/tar.gz/refs/heads/main"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "downloading $url"
if command -v curl >/dev/null 2>&1; then
    curl -sSL --fail --max-time 300 -o "$tmp/t.tgz" "$url"
else
    wget -q -O "$tmp/t.tgz" "$url"
fi
tar xzf "$tmp/t.tgz" -C "$tmp"

mkdir -p "$(dirname "$out")"
python3 - "$tmp" "$out" <<'PY'
import glob, os, re, sys
tmp, out = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(tmp, "*", "data_cleaned", "*.txt")))
if not files:
    sys.exit("no books found in the download")
parts = []
for f in files:
    t = open(f, encoding="utf-8", errors="replace").read().replace("\r\n", "\n")
    t = re.sub(r"E-text prepared by[\s\S]*?\n\s*\(https://www\.gutenberg\.org/dirs[^\n]*\n[^\n]*\n", "", t)
    t = re.sub(r"^End of (the )?Project Gutenberg[^\n]*\n?", "", t, flags=re.M)
    t = re.sub(r"^\s*\[Illustration[^\]]*\]\s*$", "", t, flags=re.M)
    parts.append(re.sub(r"\n{4,}", "\n\n\n", t).strip() + "\n\n\n")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write("".join(parts))
print(f"wrote {out}: {len(files)} books, {os.path.getsize(out)/1e6:.1f} MB")
PY

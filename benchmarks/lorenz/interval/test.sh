#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=$PWD
ulimit -v 980000
for x in stats nesting; do
    g++ -std=c++17 -O3 -ffp-contract=off -march=native -Wall -Wextra -pedantic "$x.cpp" -o "$x"
    "./$x" | tee "$x.log"
done

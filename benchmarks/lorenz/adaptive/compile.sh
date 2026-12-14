#!/usr/bin/env bash
set -eu
src=$(cd "$(dirname "$0")" && pwd)
flags=(-O3 -std=c++17 -march=native -fopenmp-simd -ffp-contract=off -Wall -Wextra)
if [[ $(uname -m) == x86_64 ]]; then flags+=(-mprefer-vector-width=512); fi
"${CXX:-g++}" "${flags[@]}" "$src/adaptive.cpp" -o adaptive

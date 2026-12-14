#!/usr/bin/env bash
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
flags=(-O3 -DNDEBUG -march=native -fopenmp -ffp-contract=off -std=c++17 -Wall -Wextra)
if [[ $(uname -m) == x86_64 ]]; then flags+=(-mprefer-vector-width=512); fi
"${CXX:-g++}" "${flags[@]}" "$@" "$src/sweep.cpp" -o sweep

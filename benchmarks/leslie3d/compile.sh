#!/usr/bin/env bash
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
for name in leslie3 reach sink_index; do
    "${CXX:-g++}" -Wall -Wextra -std=c++17 -O3 -ffp-contract=off -march=native "$src/$name.cpp" -o "$name"
done

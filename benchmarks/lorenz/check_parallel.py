"""Compare OpenMP results against a one-thread Tarjan sweep in fresh folders."""
import argparse
import csv
import filecmp
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def compare(left, right):
    """Check component IDs, every sorted cell, closure, clipping and reduction."""
    for name in ("components.csv", "cells.u64"):
        if not filecmp.cmp(left / name, right / name, shallow=False):
            raise ValueError(f"{left.name}: {name} differs")

    def edges(folder):
        with (folder / "edges.csv").open(newline="") as stream:
            return sorted(csv.reader(stream))

    if edges(left) != edges(right):
        raise ValueError(f"{left.name}: reduced edges differ")


def run(binary, work, ms, depth, threads):
    out = work / str(threads)
    out.mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE",
               OMP_WAIT_POLICY="PASSIVE")
    result = subprocess.run([binary, "21", str(ms), str(depth)], cwd=out,
                            check=True, stdout=subprocess.PIPE,
                            text=True, env=env)
    return [json.loads(line) for line in result.stdout.splitlines()]


def check(binary, times, depth, threads):
    for ms in times:
        with TemporaryDirectory(dir=".") as scratch:
            work = Path(scratch)
            reference = run(binary, work, ms, depth, 1)
            for count in threads:
                actual = run(binary, work, ms, depth, count)
                if len(reference) != len(actual):
                    raise ValueError("mismatched number of passes")
                for left, right in zip(reference, actual):
                    for field in left:
                        if field.endswith("_s") or field in ("threads", "certified", "rss_kib"):
                            continue
                        if left[field] != right[field]:
                            raise ValueError(f"{field}: {left[field]} vs {right[field]}")
                    if right["outer"]:
                        continue
                    name = f't{ms}d{right["depth"]}'
                    compare(work / "1/runs" / name, work / str(count) / "runs" / name)
                    print(f'{name}, {count} threads: {right["scc"]} components, '
                          f'{right["recurrent"]} cells, {right["reduced_edges"]} edges, '
                          f'{right["certified"]} cells in verified sink', flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("./sweep"))
    parser.add_argument("--threads", nargs="+", type=int, default=[2, 4])
    parser.add_argument("--depth", type=int, choices=range(21, 37, 3), default=24)
    parser.add_argument("--times", nargs="+", type=int, default=[5, 10, 20, 50])
    args = parser.parse_args()
    if min(args.threads) < 2:
        parser.error("use two or more threads for comparison")
    check(args.binary.resolve(), args.times, args.depth, args.threads)

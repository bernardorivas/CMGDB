"""Exact induced maps and CHomP index updates for the compact cubical lookup."""

import itertools
import os
from pathlib import Path
import shutil
import subprocess

import pytest

import CMGDB


@pytest.mark.parametrize("hole_degree,reflect,label", [
    (1, False, "x-1"), (1, True, "x+1"),
    (2, False, "x-1"), (2, True, "x+1"),
])
def test_cubical_shell_map(hole_degree, reflect, label):
    """Remove an interior tunnel or cavity, then act by identity or reflection."""
    n = 7
    cells = []
    mapping = {}
    for x, y, z in itertools.product(range(n), repeat=3):
        if x == y == n // 2 and (hole_degree == 1 or z == n // 2):
            continue
        i = x + n * (y + n * z)
        cells.append(i)
        mapping[i] = [(n-1-x if reflect else x) + n * (y + n * z)]
    labels = CMGDB.ComputeConleyIndex(cells, [], [n]*3, [False]*3, mapping, True)
    expected = ["x-1", "0", "0", "0"]
    expected[hole_degree] = label
    assert labels == expected


HEADER_TEST = r"""
#include <cassert>
#include "chomp/CubicalComplex.h"
#include "chomp/BitmapSubcomplex.h"
using namespace chomp;

// Compare both incidence directions, including order and coefficients, to
// an independent filter on incidence chains from the complete lattice.
void check(const CubicalComplex& base, const BitmapSubcomplex& sub,
           const std::vector<std::vector<bool>>& keep) {
  for (int d = 0; d <= 3; ++d) {
    Index next = 0;
    for (Index i = 0; i < base.size(d); ++i) {
      const auto cell = base.indexToCell(i,d);
      assert(base.bitmap(cell));
      assert(base.cellToIndex(cell,d) == i);
      const int wrong = (d+1)%4;
      assert(base.cellToIndex(cell,wrong) == base.size(wrong));
      if (!keep[d][i]) {
        assert(sub.cellToIndex(i,d) == sub.size(d));
        continue;
      }
      assert(sub.cellToIndex(i,d) == next && sub.indexToCell(next,d) == i);
      for (int step : {-1,1}) {
        auto all = step < 0 ? base.boundary(i,d) : base.coboundary(i,d);
        auto actual = step < 0 ? sub.boundary(next,d) : sub.coboundary(next,d);
        assert(actual.dimension() == d+step);
        std::vector<Term> expected;
        for (const auto& term : all()) {
          const auto& bits = keep[d+step];
          if (!bits[term.index()]) continue;
          auto rank = std::count(bits.begin(),bits.begin()+term.index(),true);
          expected.emplace_back(rank,term.coef());
        }
        assert(actual() == expected);
        // Boundary writes append. Never project terms the caller supplied.
        Chain out;
        out += Term(123456, Ring(1));
        if (step < 0) sub.boundary(&out,next,d);
        else sub.coboundary(&out,next,d);
        expected.insert(expected.begin(),Term(123456,Ring(1)));
        assert(out() == expected);
      }
      ++next;
    }
    assert(next == sub.size(d));
    assert(sub.cellToIndex(base.size(d),d) == sub.size(d));
  }
}

int main() {
  CubicalComplex base;
  base.initialize({5,5,5});
  for (Index x=0; x<5; ++x)
    for (Index y=0; y<5; ++y)
      for (Index z=0; z<5; ++z) base.addFullCube({x,y,z});
  base.finalize();
  base.finalize();
  BitmapSubcomplex sub(base,true);
  std::vector<std::vector<bool>> keep(4);
  for (int d=0; d<=3; ++d) keep[d].assign(base.size(d),true);
  sub.finalize();
  check(base,sub,keep);
  // A genuine relative pair: remove the closed exit cube, including faces.
  const auto exit = base.fullCubeIndexes({1,2,3});
  for (int d=0; d<=3; ++d)
    for (Index i : exit[d]) { sub.erase(i,d); keep[d][i]=false; }
  sub.finalize();
  check(base,sub,keep);
  for (int d=0; d<=3; ++d)
    for (Index i : exit[d]) { sub.insert(i,d); keep[d][i]=true; }
  sub.finalize();
  check(base,sub,keep);
  sub.initialize(base,false);
  for (int d=0; d<=3; ++d) {
    keep[d].assign(base.size(d),false);
    for (Index i : exit[d]) { sub.insert(i,d); keep[d][i]=true; }
  }
  sub.finalize();
  check(base,sub,keep);

  // Editing a compact finalized complex restores its mutable index.
  const auto top = base.cubeIndex({1,2,3});
  const auto address = base.indexToCell(top,3);
  base.erase(address);
  assert(!base.bitmap(address));
  assert(base.coboundary(exit[2].front(),2)().size() == 1);
  base.insert(address);
  base.finalize();
  assert(base.cubeIndex({1,2,3}) == top);
  assert(base.coboundary(exit[2].front(),2)().size() == 2);

  // Hash fallback must handle a huge coordinate span with just two cubes.
  CubicalComplex sparse;
  sparse.initialize({65536,65536,65536});
  sparse.addFullCube({0,0,0});
  sparse.addFullCube({65535,65535,65535});
  sparse.finalize();
  assert(sparse.size(3)==2 && sparse.size()==54);
  assert(sparse.cubeIndex({65535,65535,65535}) < 2);
  assert(sparse.cubeIndex({32768,32768,32768}) == 2);
}
"""


def test_compact_and_sparse_index_updates(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a C++17 compiler")
    root = Path(__file__).resolve().parents[1]
    includes = [root / "src/CMGDB/_cmgdb/include", Path("/opt/homebrew/include")]
    for name in ("BOOST_ROOT", "CONDA_PREFIX"):
        if prefix := os.environ.get(name):
            includes.append(Path(prefix) / "include")
    if directory := os.environ.get("BOOST_INCLUDEDIR"):
        includes.append(Path(directory))
    # The manylinux wheel job installs the versioned EPEL Boost headers.
    includes.append(Path("/usr/include/boost1.78"))
    executable = tmp_path / "index_updates"
    build = subprocess.run(
        [compiler, "-std=c++17", "-O1", *(f"-I{p}" for p in includes if p.is_dir()),
         "-x", "c++", "-", "-o", str(executable)],
        input=HEADER_TEST, text=True, capture_output=True, timeout=90,
    )
    if "boost/" in build.stderr and (
        "No such file or directory" in build.stderr or "file not found" in build.stderr
    ):
        pytest.skip("requires Boost headers for the standalone C++ test")
    assert build.returncode == 0, build.stderr
    subprocess.run([str(executable)], check=True, timeout=15)

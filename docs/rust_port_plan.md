# Porting CMGDB to Rust and proving it with Anneal: draft plan

Draft, 2026-12-09. Facts about Anneal come from its README and `docs/alpha.md`
as of that date (0.2.0-alpha, "Stage 0"). The project expects frequent breaking
changes, so recheck them before Phase 0.

## 1. Summary

- **Goal.** Replace the C++ extension `CMGDB._cmgdb` with a Rust one and give
  its results machine-checked guarantees. The guarantees are Lean 4 proofs,
  checked by Anneal against its model of Rust MIR, that the code meets
  specifications stated in terms of the dynamics of $f$.
- **Recommended shape: certify the solvers instead of verifying them.** A small
  Rust crate, `cmgdb-kernel`, with no dependencies and only integer arithmetic,
  is proven correct with Anneal. It contains:
  - the cover and the transition-graph builder, proven directly. This code is
    simple, and it is where float rigor is decided;
  - checkers for certificates that the fast, unproven engine emits: the SCC
    decomposition, the hierarchy bookkeeping and the Conley index data;
  - the parts that are simplest to prove directly: $\mathbb F_5$ arithmetic,
    reachability over a certified topological order, and invariant factors.

  The engine is not proven. It holds the Tarjan variant, rayon, PyO3, the
  CHomP-style homology and the memory controls. Every result passes through a
  proven checker before it is returned, so a solver bug raises an error instead
  of returning a wrong answer. The `SmithSolve` defect listed in `CLAUDE.md` is
  exactly the kind of bug this catches. (Approach: McConnell, Mehlhorn, Näher,
  Schweitzer, "Certifying algorithms", *Comput. Sci. Rev.* 5, 2011.)
- **The port and the proofs are decoupled.** The kernel can check the current
  C++ engine's output before any engine code is ported. That gives the first
  theorem-backed results early and turns the port into an incremental rewrite
  with an oracle.
- **What the finished project proves** (§3). Assume the box map encloses a
  continuous $f$. Then every Morse graph CMGDB returns is sound: every full
  orbit in $X$ has its $\alpha$- and $\omega$-limit sets in Morse sets that the
  graph orders, and an orbit lies in a single Morse set when the two Morse sets
  are the same. Each Conley annotation is the shift class of the induced map on
  relative cubical homology over $\mathbb F_5$, for a pair that passed the
  combinatorial index-pair checks.
- **What it does not prove:**
  - **The enclosure hypothesis itself.** CMGDB's own `BoxMap` samples corners,
    and `BoxMapData`, the precomputed maps and the learned maps are not
    enclosures either. For runs that use them, the checkers still certify a
    weaker statement: the graph is the correct Morse graph of the combinatorial
    map $\mathcal F$ that was built.
  - **The topology** that links the cubical homology of a combinatorial index
    pair to the Conley index of $\operatorname{Inv}(|S|,f)$.
  - **The Python layer.**
- **Main risk: Anneal is alpha software.** Its default profile refuses structs,
  slices and floats. The profile that has `Vec` is experimental, and its docs
  say nothing about proving loops. To limit the damage, the kernel is written in
  a subset that Aeneas (also Lean 4) handles too, and the mathematics lives in a
  separate Lean/Mathlib library. Switching verifiers would then cost only the
  code-level proofs.

## 2. Anneal today, and what it means for the kernel

| Topic | Anneal (2026-12-09) | Consequence for CMGDB |
|---|---|---|
| Pipeline | Captures rustc MIR with its own tool and checks Lean 4 proofs against a mechanized MIR semantics. Refinement is checked against lean-miri and MiniRust. Output is a receipt listing what is proven, what is assumed and what is not correct. | Keep the receipts in CI. |
| Specs | Out-of-line Lean modules. They may import only `Trusted.*`, `Init.*`/`Std.*` and declared spec helpers. A Rust-syntax spec lowering tool exists (`tools/anneal-spec/`, untrusted). | Unknown whether Mathlib can be a declared spec helper (Phase 0). |
| Profile v1 (default) | Integers, `bool`, `char`, fieldless enums. Refuses references, slices, arrays, structs, floats and generic types. | Only the $\mathbb F_5$ arithmetic fits. |
| Profile v2 (experimental) | Adds slices, arrays, `Vec`, `Box`, `Option`/`Result`, enums with payloads and structs that own their data. Refuses const generics, calls to `unsafe fn`, and bodies that mix references with raw pointers. | The kernel targets v2. |
| Floats | Refused in v1, undocumented in v2. | The kernel never handles an `f64`; it receives IEEE bits as `u64`. |
| Closures, iterators, `HashMap`, loop proofs | Undocumented. | No closures or trait objects in the kernel (it never calls the box map), dense `Vec`s indexed by cell id, plain `while` loops. Whether loops can be proven is the first spike item. |
| Crates | One lib crate, with no normal or build dependencies. | The kernel has no dependencies; the other crates depend on it. |
| Generics | Monomorphic instances only. | The kernel is not generic: cell ids are `u32`/`u64` and coordinates `u64`. |
| Platform | x86-64 Linux, pinned tools built with Nix, Lean elaboration sandboxed with bwrap or landlock. | Proofs run in Linux CI; macOS builds the engine only. |
| Trust | The trusted computing base has not been audited; the README calls Anneal "a useful oracle for program bugginess". | Treat receipts as strong evidence until Anneal reaches Stage 1 or later. |

## 3. What to prove

### 3.1 Setting and hypotheses

- $X=\prod_{i=1}^{d}[a_i,b_i]$, with $a_i<b_i$ finite `f64`, so the
  endpoints are dyadic rationals. Non-periodic axes first; periodic axes come in
  a later milestone, as the quotient torus.
- A grid $\mathcal G$ is the set of leaves of the bisection tree: closed dyadic
  boxes $|\xi|$ with disjoint interiors and $\bigcup_\xi|\xi|=X$. Subdivision
  $k$ bisects axis $k \bmod d$.
- A box map $B$ assigns a closed box $B(\xi)\subset\mathbb R^d$ with `f64`
  endpoints to each box it evaluates.
- $\mathcal F(\xi)=\{\eta\in\mathcal G : |\eta|\cap B(\xi)\neq\emptyset\}$.
  Escaping images are dropped, as now.
- **(H0)** $f\colon X\to\mathbb R^d$ is continuous.
- **(H1)** $f(|\xi|)\subseteq B(\xi)$ for every box $\xi$ that the algorithm
  evaluates, at every subdivision level.
- M1 to M3 below hold for any relation $\mathcal F'\supseteq\mathcal F$, since
  the proofs only use edges of $\mathcal F$. The engine may therefore build its
  graph with a padded float cover, provided the kernel checks the containment.

### 3.2 Target theorems

**K1 (cover; a statement about the code).** For every grid and every box $R$
given as `f64` bits, `cover(R)` returns exactly
$\{\eta\in\mathcal G : |\eta|\cap R\neq\emptyset\}$, without duplicates and in
DFS (Morton) leaf order. The CSR built from the images has row $\xi$ equal to
$\mathcal F(\xi)$. The computation is exact rational arithmetic on the decoded
IEEE bits, with no rounding. This removes the $2^{-50}$-relative padding and the
"phase space not too skinny" caveat in `TreeGrid::coverAccept`. In addition,
`csr::check_contains` accepts a CSR exactly when it is well formed and each row
$\xi$ contains $\mathcal F(\xi)$; that is how the kernel accepts an engine
graph $\mathcal F'\supseteq\mathcal F$.

**M1 (outer approximation).** Under (H1),
$x\in|\xi|$ and $f(x)\in|\eta|$ imply $\eta\in\mathcal F(\xi)$. Hence every
orbit segment in $X$ is shadowed by a path $(\xi_k)$ with $\gamma(k)\in|\xi_k|$
and $\xi_{k+1}\in\mathcal F(\xi_k)$.

**M2 (single-level Morse graph).** Let $M_1,\dots,M_n$ be the recurrent SCCs of
$(\mathcal G,\mathcal F)$: the SCCs that contain a cycle, self-loops included.
Write $M_i\preceq M_j$ if there is a path from $M_i$ to $M_j$. Then $\preceq$ is
a partial order. Under (H1), for every full orbit $\gamma\colon\mathbb Z\to X$
there are $i,j$ with $M_i\preceq M_j$, $\alpha(\gamma)\subseteq|M_i|$ and
$\omega(\gamma)\subseteq|M_j|$, and if $i=j$ then
$\gamma(\mathbb Z)\subseteq|M_i|$. In particular, if there is no recurrent SCC
then $\operatorname{Inv}(X,f)=\emptyset$.

*Sketch.* Shadow $\gamma$ by $(\xi_k)$ (M1). The cells visited infinitely often
as $k\to+\infty$ are pairwise mutually reachable, and each lies on a cycle. So
they lie in one recurrent SCC $M_j$, and $\xi_k\in M_j$ for all $k\ge K$, since
every other cell has a last visit. $|M_j|$ is closed, so
$\omega(\gamma)\subseteq|M_j|$; $\alpha(\gamma)$ is handled the same way. If
$i=j$, every $\xi_k$ is reachable from $M_i$ and reaches $M_i$, so
$\xi_k\in M_i$.

**M3 (hierarchical Morse graph).** Take `init ≤ min ≤ max` and any `limit`.
Under (H0) and (H1), the graph that `ComputeMorseGraph` returns satisfies the
conclusion of M2. Its vertices are the cell sets at depth `min`, and its order
is the transitive closure of its edges.

*Sketch.* Induction down the decomposition tree, applying M2 at each node to
the map restricted to the node's subgrid. Spurious pruning is sound: by (H0),
the limit sets of a full orbit are compact invariant sets, so a node that
contains one has a recurrent SCC at every deeper level. The `limit` rule only
skips pruning. Edges from coarse levels are a superset of the fine ones, and
the conclusion of M2 tolerates extra edges. Before stating M3 in Lean, check
its exact hypotheses against `ConstructMorseGraph` (spurious rules 1 and 2, the
`limit` rule, `join`).

**A1 (shift class).** For $A\in\mathbb F_5^{n\times n}$,
`ShiftClassString(A)` lists the invariant factors of $xI-A$ over
$\mathbb F_5[x]$ with the powers of $x$ removed. Moreover,
$\mathrm{SC}(A)=\mathrm{SC}(B)$ if and only if $A$ and $B$ are shift equivalent
over $\mathbb F_5$.

*Sketch.* Take the Fitting decomposition
$\mathbb F_5^n=\ker A^N\oplus\operatorname{im}A^N$. Over a field, shift
equivalence is similarity of the restrictions to $\operatorname{im}A^N$ (the
Leray reduction). If an invariant factor of $A$ is $x^{k}e$ with $x\nmid e$,
the corresponding factor of the restriction is $e$. Mathlib has the Fitting
decomposition for endomorphisms of Artinian modules and the structure theorem
for finitely generated modules over a PID; check the lemma names when
starting.

**C1 (Conley certificate).** The checker accepts only if all of the following
hold:

1. $(X,A)$ satisfies the combinatorial index-pair conditions for $\mathcal F$
   and $S$. These are the conditions `ComputeConleyIndexForCells` enforces; fix
   the exact list in Phase 1.
2. The boundary matrices are the relative cubical boundary of $(|X|,|A|)$ over
   $\mathbb F_5$. The checker regenerates them from the cell sets.
3. The homology bases and the induced matrix are correct, with explicit
   witnesses: cycles, classes that are not boundaries, preimages, and the
   isomorphism induced by the projection in the graph-of-the-map construction.

If it accepts, the reported string is $\mathrm{SC}$ of that matrix, by A1.

**Not formalized.** Two results stay cited rather than proven: that cubical
homology agrees with singular homology, and that a combinatorial index pair of
an outer approximation yields an index pair of $f$ for
$\operatorname{Inv}(|S|,f)$. References: Kaczynski, Mischaikow, Mrozek,
*Computational Homology* (2004); Bush, Gameiro, Harker, Kokubu, Mischaikow,
Obayashi, Pilarczyk, *Chaos* 22, 047508 (2012). Formalizing them would be a
research project of its own.

### 3.3 Proof organization

- `proofs/CmgdbMath`, in Lean 4 with Mathlib and independent of the verifier:
  - the definitions of grids, outer approximations, recurrent SCCs and the
    semantics of each certificate;
  - M1, M2, M3 and A1.
- `proofs/anneal`: one Anneal spec and proof per kernel function.
  - The specs are stated over Lean `Std` data, such as lists and arrays of
    naturals.
  - Bridge lemmas link them to `CmgdbMath`. If Anneal can import Mathlib as a
    spec helper, the bridge collapses.

## 4. Architecture

```
rust/
  Cargo.toml                 workspace
  crates/
    cmgdb-kernel/            no dependencies, Anneal Profile v2 subset, proven
      gf5.rs                 F_5 arithmetic
      dyadic.rs              f64 bits -> exact dyadic; lattice floor/ceil
      grid.rs                bisection tree as a Vec arena; cover (K1)
      csr.rs                 transition graph from image bits (K1)
      check_scc.rs           SCC certificate checker
      reach.rs               reachability sweep over the certified order
      check_hierarchy.rs     hierarchy -> Morse graph (checker or direct proof)
      chain.rs               GF(5) column reduction, homology bases
      shift_class.rs         invariant factors over F_5[x] (A1)
      check_conley.rs        index-pair and homology certificate checker (C1)
    cmgdb-engine/            rayon, chunked batch evaluation, memory limits and env
                             controls, CSR cache and checkpoints, the fast SCC,
                             hierarchy driver, MorseSetReachability, AtlasModel
    cmgdb-conley/            cubical complexes, coreduction, homology solver;
                             emits certificates
    cmgdb-py/                PyO3 + maturin; builds CMGDB._cmgdb as a drop-in
  proofs/
    CmgdbMath/               Lean 4 + Mathlib
    anneal/                  specs, proofs, receipts
```

The data flows in stages, so the kernel needs no higher-order functions:

1. The engine evaluates the box map (a Python callback, a batch map or a Rust
   function) on a chunk of cells. The result is a `Vec<u64>` of IEEE bits, of
   shape `(count, 2d)`.
2. The CSR comes from one of two places (K1):
   - the kernel's `csr::append_rows(grid, bits)`, which uses the exact cover;
   - an engine cover (for example the padded float cover, for output identity
     with C++), which the kernel accepts after `csr::check_contains`.
3. The engine computes the SCCs and emits a certificate.
4. The kernel checks the certificate, computes reachability and assembles the
   Morse graph. A rejection raises in Python.

### Certificates

Each certificate has linear size and is checked in linear time.

- **SCC partition.** The engine supplies:
  - a numbering $c\colon\mathcal G\to\{1,\dots,m\}$ of all SCCs, trivial ones
    included, in topological order;
  - for each component, a root and two spanning trees inside the component, one
    toward the root and one away from it, which witness strong connectivity.

  The checker verifies:
  - every edge $\xi\to\eta$ has $c(\xi)\le c(\eta)$, with equality only inside a
    component, which gives acyclicity;
  - a component is recurrent exactly when it has at least two cells or a
    self-loop.

  Proving this checker is much easier than proving Tarjan's algorithm (for the
  latter see Chen, Cohen, Lévy, Merz, Théry, ITP 2019, which does it in Why3,
  Coq and Isabelle).
- **Reachability.** No certificate is needed: given the certified topological
  numbering, the kernel computes the reach sets itself, by a sweep that
  propagates bitsets of Morse sets in 64-bit words. This is the engine's
  algorithm without the 128-bit words.
- **Hierarchy.** The engine supplies the decomposition tree with each node's
  certificate, and the checker replays the spurious rules and edge construction
  of `ConstructMorseGraph`. Phase 3 decides whether proving this bookkeeping
  directly is cheaper.
- **Conley.** Designed in Phase 5.

### Rules for kernel code

- No `f64`/`f32` values. Inputs are `u64` bits, decoded with shifts and masks.
  Whether Anneal accepts `f64::to_bits` is a Phase 0 question; if it does not,
  the engine calls it and passes `&[u64]`.
- No closures, trait objects, iterator adaptors, `HashMap` or `BTreeMap`. Use
  `Vec`, `while` loops and index arithmetic.
- No generics and no `unsafe`. No panics on valid input: either prove they
  cannot happen or return `Result`.
- Wide arithmetic for the cover. Along an axis at depth $k$, the cell indices
  that meet $[l,u]$ run from $\lceil (l-a)2^k/w\rceil-1$ to
  $\lfloor (u-a)2^k/w\rfloor$, where $w=b-a$ and both ends are clamped to
  $[0,2^k-1]$.
  - Clamp $l$ and $u$ to $[a,b]$ first.
  - Then the quotient needs only $k+O(1)$ bits plus a flag for a zero
    remainder. Use `u128` and a small limb type with a sticky bit.
  - If exactness proves too expensive, prove that the result is outward (a
    superset); M1 to M3 only need that.

## 5. Phases

Relative size: Phase 0 small; Phases 2 and 3 medium; Phases 1 and 4 large;
Phase 5 the largest and the least certain. Phase 1 runs in parallel with
Phases 2 to 4.

### Phase 0: spike (go/no-go gate)

- Install the pinned Anneal with Nix on x86-64 Linux, and verify its `scalar`
  fixture.
- Prove, in Profile v2:
  - (a) `gf5::inv`;
  - (b) a `while` loop over `&[u32]` with a loop invariant: prefix sums that
    give the CSR offsets;
  - (c) a function that returns a `Vec<u32>` built with `push` (a filter);
  - (d) decoding IEEE bits `u64 -> (sign, exponent, mantissa)`, with a Lean
    spec that is a dyadic rational.
- Answer these questions:
  - Can Mathlib be imported as a spec helper?
  - What does a receipt list as assumed?
  - How long does a proof take to write, and to check?
  - Does `--scope crate` handle a kernel of about 3k lines?
- **Exit:** if (a) to (d) are proven, Anneal is the primary verifier. If not,
  Aeneas becomes the primary verifier and Anneal is tracked; the Rust kernel and
  `CmgdbMath` stay unchanged.

### Phase 1: mathematics (`CmgdbMath`)

- Write the definitions, then M1 and M2, then M3 and A1, then the semantics of
  each certificate.
- **Exit:** Lean builds with no `sorry`, and you have reviewed the theorem
  statements.

### Phase 2: kernel geometry (K1), proven

- Write `dyadic.rs`, `grid.rs` and `csr.rs`.
- Run a differential test against the C++ `cover` on random boxes. Results may
  differ only within the C++ padding band ($2^{-50}$ of the domain width).
- **Exit:** an Anneal receipt for K1, and the differential test passes.

### Phase 3: checking the current C++ engine

- Build the kernel into a small module, `CMGDB._kernel`.
- Patch `GraphTheory.hpp` to emit the SCC certificate. It already records
  `SCC_root` and the topological sort.
- Add `CMGDB.CheckMorseGraph(...)`. It checks that the C++ CSR contains the
  exact $\mathcal F$, using `csr::check_contains`, and then checks the
  certificate against the C++ CSR. This needs the box images, so the check
  either keeps the image buffer or evaluates the map once more.
- **Exit:**
  - Every scenario in `benchmarks/references.json` passes the check.
  - For maps that are enclosures (interval arithmetic, `leslie2d_interval`), a
    pass is backed by M2 and M3.
  - For the other maps, a pass certifies the graph with respect to the
    $\mathcal F$ that was computed.

### Phase 4: Rust engine and drop-in bindings

- Port in this order, keeping the C++ suite and the benchmark references as the
  oracle at each step:
  1. `GF5.h`, `RelativeShiftClass.h`, `CarrierChainMap.h`,
     `MorseSetReachabilityCore.h`. These use only the standard library and
     already have C++ unit tests and Python reference parity.
  2. The grid, `MapGraph`, the CSR, the `CMGDB_MAPGRAPH_*` controls,
     `csr_view` and checkpoints.
  3. SCC and reachability.
  4. The hierarchy driver, `join` and `MorseGraph`.
  5. `Model`, `set_batch_map` and batch chunking.
  6. The native reachability queries.
  7. `AtlasModel`.
- During the transition, `CMGDB_BACKEND=rust|cpp` selects the backend, and
  pytest runs against both.
- **Output identity.** Reproduce the DFS leaf order, the C++ padded cover
  (checked by `csr::check_contains`) and the order in which Harker's SCC variant
  emits components. Then vertex ids and `references.digests.json` match without
  `--update-refs`. Only after that, decide whether the engine switches to the
  exact cover (decision 1 in §9).
- **Performance gate:** `benchmarks/benchmark.py` timings within a margin of
  C++, to be set after the first measurements.
- **Exit:** the full suite passes on the Rust backend, and the benchmark
  references are unchanged.

### Phase 5: Conley index

- Port the CHomP pipeline that CMGDB actually uses into `cmgdb-conley`, as an
  unproven solver that emits certificates. That pipeline is `CubicalComplex`,
  `CoreductionDecomposer`, `MorseComplex`, `RelativeMapHomology`,
  `FiberComplex`, `RectangularFiber` and `SparseMatrix` over $\mathbb Z_5$.
- Replace `FrobeniusNormalForm` (run in a `boost::thread` with a 3600 s
  timeout) with the proven `shift_class.rs`.
- Design the certificate for the map induced by a multivalued map, using the
  graph-of-the-map construction with acyclic rectangular fibers.
- Expected result: the `SmithSolve` defect turns into a checker rejection. Fix
  the solver until the Conley regression tests pass with certificates.
- **Exit:** `ComputeConleyMorseGraph`, `ComputeConleyIndexForCells` and
  `ComputeConleyIndex` return only checked annotations.

### Phase 6: cutover and release

- Remove the C++ sources, Boost, sdsl-lite and pybind11 from the build;
  maturin replaces scikit-build-core.
- Keep the cibuildwheel matrix (manylinux_2_28 x86_64, macOS arm64,
  cp311-cp313).
- Add a CI job that runs `cargo anneal verify` on Linux and fails if the
  receipt has any unproven item. Attach the receipts to releases.

## 6. Trusted computing base when done

- Anneal's trusted computing base (not yet audited), Lean's kernel, rustc's
  code generation, and the hardware.
- The box map, through (H0) and (H1). This is the user's responsibility; CMGDB
  can only offer interval-arithmetic builders that satisfy it.
- The engine, but only for completeness and performance. It cannot make the
  kernel accept a wrong result.
- PyO3 marshalling, and the Python layer: plotting, DOT parsing, `morse_lattice`
  and `cmgdb_roa`.
- The cited topological theorems in §3.2.

## 7. Map from C++ to Rust

| C++ (`src/CMGDB/_cmgdb/include/`) | Rust | Proof |
|---|---|---|
| `database/GF5.h` | `kernel/gf5.rs` | direct |
| `TreeGrid.h`, `PointerGrid.h`, `Tree.h`, `PointerTree.h`, `Grid.h`, `RectGeo.h` | `kernel/grid.rs`, `kernel/dyadic.rs`; float-compatible cover in the engine | direct (K1) |
| `MapGraph.h` | `kernel/csr.rs` and `engine/map_graph.rs` (chunking, limits, cache) | direct (K1) |
| `GraphTheory.hpp` | `engine/scc.rs`, `kernel/check_scc.rs`, `kernel/reach.rs` | checker, and direct for reach |
| `Compute_Morse_Graph.hpp`, `join.h`, `MorseGraph.h` | `engine/hierarchy.rs`, `kernel/check_hierarchy.rs` | checker or direct |
| `RelativeShiftClass.h` | `kernel/chain.rs`, `kernel/shift_class.rs` | direct (A1) |
| `CarrierChainMap.h` | `engine/carrier.rs` and a kernel checker (the C++ already checks $d\varphi=\varphi d$ at run time) | checker |
| `MorseSetReachabilityCore.h`, `MorseSetReachability.h` | `engine/` | path witnesses for REACHABLE; not proven at first |
| `chomp/*`, `ChompMap.h`, `conleyIndexString.h` | `cmgdb-conley/`, `kernel/check_conley.rs` | checker (C1) |
| `Atlas*.h`, `join.h` (Atlas) | `engine/atlas.rs`, using the kernel cover for each chart | K1 per chart |
| `SuccinctGrid.h`, `CompressedTree*`, `SuccinctTree.h`, `RankSelect.h`, `UniformGrid.h`, `EdgeGrid.h`, `PrismGeo.h`, `*ParameterSpace.h`, Boost serialization | drop, unless an audit in Phase 4 finds a Python-reachable use | none |

## 8. Risks

| Risk | Mitigation |
|---|---|
| Anneal changes or stalls; loops in Profile v2 are not provable in practice | Phase 0 gate; a kernel subset shared with Aeneas; `CmgdbMath` independent of the verifier; pin the Anneal version |
| Mathlib cannot be imported in Anneal specs | Specs over `Std` data, with bridge lemmas proven in `CmgdbMath` |
| Kernel subset is slow (no `HashMap`, no iterators) | Cells are dense indices, so the hot paths (cover, CSR, SCC check, reach) are arrays anyway; box-map evaluation dominates most scenarios |
| Output ids differ from C++ | Reproduce the leaf and SCC emission order; canonicalize only by deliberate choice |
| Exact cover changes reference outputs | The engine keeps the padded float cover, and the kernel checks that it contains the exact one; switching to the exact cover is a separate, explained change with `--update-refs` |
| Conley certificate design is harder than expected | It is the last phase; Morse graphs are fully certified before it starts |
| Checker cost | Linear time; the SCC check is a few passes over the CSR |

## 9. Decisions (accepted 2026-12-09: the recommendations below)

1. **Cover.** The engine keeps the C++-compatible padded cover in Phase 4, and
   the kernel checks that it contains the exact one. Switching the engine to
   the exact cover is a later, separate change with `--update-refs`. The exact
   cover gives slightly smaller graphs and needs no containment pass, but it
   changes outputs for images within about $2^{-50}$ of the domain width from a
   grid line.
2. **API.** The Rust extension is a drop-in `_cmgdb` with the same Python API,
   so the existing tests and benchmark references serve as the oracle.
3. **First Rust release.** It includes everything the C++ release has. Port
   `AtlasModel`, periodic axes and `MorseSetReachability` last in Phase 4; prove
   only the non-periodic `Model` path at first.
4. **Conley.** C1's algebraic statement is the goal. Formalizing the
   topological Conley theory is out of scope.
5. **Verifier.** Phase 0 runs the four spike functions through both Anneal and
   Aeneas. Anneal is primary if it proves them; otherwise Aeneas is.

## 10. How the work is organized

- **Repository.** Everything lives in this repository, in two new top-level
  folders, `rust/` and `proofs/`. Neither is a build input of the current
  package, and neither is in the path filter of `.github/workflows/wheels.yml`.
  So they can be merged into `master` phase by phase without affecting releases
  until the cutover. There is no long-lived port branch that drifts from
  `master`.
- **Branches and pull requests.**
  - Each piece of work (a spike, a kernel module with its proof, a ported
    header) goes on a short-lived branch.
  - It is merged through a pull request: a reviewable diff plus CI results.
  - A phase is a few pull requests.
- **CI.** A new workflow, `.github/workflows/rust.yml`, runs on pull requests
  that touch `rust/` or `proofs/`:
  - `cargo test`;
  - the Lean build, with Mathlib's prebuilt cache;
  - `cargo anneal verify` (or the Aeneas equivalent);
  - from Phase 3 on, the Python suite with `CMGDB_BACKEND=rust`.
- **Owner's role.** Review the theorem statements (the Lean `theorem` lines and
  §3), decide on anything that changes outputs, and merge. The proofs are
  checked mechanically, so reviewing them line by line is not needed; what needs
  human review is that the statements say what is intended.
- **Cutover (Phase 6).** `pyproject.toml` switches from scikit-build-core to
  maturin, and the wheels contain the Rust extension. Users keep installing
  `CMGDB` the same way.

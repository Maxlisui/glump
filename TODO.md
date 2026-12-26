# TODO

## Core API and backend coverage

- [x] Remaining data operations
  - [x] Device reductions / `min_value`, with an explicit algorithm design that does not hide blocking synchronization.
  - [x] Add `max_value` alongside `min_value`.
  - [ ] Expose more reductions beyond `min_value`/`max_value`: design a generic reduction API/trait (binary combiner and identity) and add operations such as sum, product, and boolean all/any reductions.
  - [x] Buffer-to-buffer copy or clone (`get_copy` equivalent).
  - [x] Convenience copy overloads for contiguous ranges (`std::vector`, etc.); currently only raw pointers are supported.
- [ ] USM and `ptr_view`
  - [x] USM storage policies with distinct host/shared/device capabilities.
  - [ ] Remove the in-order queue requirement for USM storage once
    dependencies are threaded into submission. Two possible approaches:
    - [ ] Executor-tail chaining: `executor_sycl` remembers its last submission
      event and makes each new command group depend on it via
      `handler::depends_on` (and blocking host operations wait on it too), so
      Glump submissions stay ordered on an out-of-order queue without changing
      the user-facing API.
    - [ ] Explicit dependencies (preferred): extend the execution/operation API
      to accept dependency events and call `handler::depends_on`. Dependency
      tracking belongs to the user, not the library; automatic per-allocation
      tracking is not our task. Note that Celerity cannot use USM anyway, so
      this is a small addition when needed.
  - [x] Use SYCL's built-in `sycl::reduction` for `min_value`/`max_value`. AdaptiveCpp 25.10 can crash in its accelerated-CPU `SubCfgFormationPass` on reduction kernels, so the Nix dev shell and CI use `ACPP_TARGETS=omp.library-only`; override `ACPP_TARGETS=omp` on toolchains without that issue. Also validate the built-in path with DPC++.
  - [ ] `ptr_view` built on the existing layout and access-policy machinery.
- [ ] DPC++ validation
  - [ ] Compile and test the existing CMake DPC++ branch.
  - [ ] Check backend-specific handling for `GLUMP_DEBUG_ASSERT` and device annotations.
- [ ] Device annotation strategy
  - [ ] Decide whether `GLUMP_HD` is needed for supported compilers or remove it until there is a concrete use.
- [ ] Extensibility contract
  - [ ] Document the exact `executor_traits`, `execution_traits`, and `storage_traits` interfaces and access-policy requirements.
  - [ ] Add a custom storage/executor test implemented outside the library to prove that backends can be extended without modifying Glump.

## Benchmarks

- [ ] Assembly/PTX/IR comparisons demonstrating zero-overhead abstractions.
  - Deferred until the first three benchmark points are complete.
  - Compare paired minimal fixtures compiled in Release with the same compiler
    and flags: raw pointer/`std::vector` versus Glump views and operations;
    hand-written loops versus CPU executor calls; raw SYCL accessors versus
    Glump SYCL views.
  - Inspect generated x86-64 assembly or LLVM IR for host code, and device
    IR, SPIR-V, or PTX for SYCL depending on the backend.
  - Check that inner loops and hot-path operations match: same loads, stores,
    branches, calls, and vectorization. Debug builds intentionally differ
    because bounds assertions are active.
  - Do not require byte-identical output across compilers; record toolchain,
    compiler flags, and backend versions with generated artifacts. Investigate
    how other libraries present reproducible code-generation comparisons.
- [ ] Extension-effort and error-message-quality measurements for the thesis.
  - Deferred until the first three benchmark points are complete.
  - Extension effort: implement a custom storage and executor outside the
    library using only the public traits. Record lines of code, required trait
    members, core files changed (target: zero), compiler errors before success,
    and implementation time; optionally add a small developer pilot.
  - Error-message quality: add a compile-fail corpus for unsupported storage
    and executor traits, wrong buffer types, invalid tokens, and const-view
    mutation. Assert failure plus stable message fragments, not full compiler
    output.
  - Measure diagnostic quality before and after changes across GCC and Clang:
    error count, diagnostic length, whether the message names the missing
    trait or operation and points to the user's call site, and time to fix.
  - Improve diagnostics at public entry points with detection traits and
    `static_assert` messages rather than relying on compiler-generated
    template errors. Investigate how other libraries test diagnostics and
    handle cross-compiler reproducibility.

## Examples

Examples stay small and self-checking; benchmark targets own timing and can
reuse the same kernels at parameterized sizes.

- [ ] STREAM-style triad (`a = b + q * c`): 1D memory-bound workload and a
  well-known bandwidth reference. Label it "STREAM-style" unless it follows
  the full official STREAM protocol.
- [ ] 2D five-point Jacobi stencil: neighbor reads, boundary handling, and
  double-buffered updates; analogous to the well-known PolyBench `jacobi-2d`
  kernel.
- [ ] Optional 3D seven-point stencil to exercise `Dim == 3` in a realistic
  workload.
- [ ] Keep matrix multiplication as a correctness example. Treat naive GEMM
  as an internal Glump-versus-raw comparison, not a BLAS comparison; report
  GFLOP/s against a roofline instead.
- [ ] Defer a solver such as conjugate gradient until reductions are
  available.
- [ ] Each example should check results against a scalar reference, with an
  appropriate tolerance for floating-point kernels.

## Additional tests

- [ ] Edge cases: empty buffers with null copy pointers, moved-from buffers, 1D/3D ranks, and async dependency ordering.
- [ ] Compile-failure tests for const-view mutation, invalid tokens, wrong buffer types, and missing trait specializations.
- [ ] Tests for clear extension error messages.

## CI

- [x] Add a CI workflow; the `just ci` target exists, but no CI configuration is present yet.
  - `.github/workflows/ci.yml` runs on GitHub-hosted Ubuntu runners using the flake dev shells.
- [x] Run formatting and clang-tidy validation.
- [x] Test GCC and Clang in debug and release configurations.
- [x] Test SYCL with AdaptiveCpp OMP, optionally CUDA.
  - CUDA and HIP need GPU hardware and a self-hosted runner; hosted CI covers the
    SYCL paths through the AdaptiveCpp OMP backend.
- [ ] Add DPC++ coverage once that backend path is validated.

Builds use ccache, persisted with `actions/cache` per compiler and preset.

## Documentation and releases

- [x] Build Sphinx documentation on pull requests and deploy it to GitHub Pages
  from `main` (`.github/workflows/docs.yml`).
- [ ] On the first release tag, publish versioned docs: point the root site at
  the latest release, keep `main` docs under `/dev/`, and keep snapshots under
  `/vX.Y.Z/`.
- [ ] Add a tag-triggered release workflow using SemVer tags and GitHub
  Releases.

# Tests, Benchmarks, and CI TODO

## Benchmarks

- [ ] Host buffer/view/fill/copy/indexing versus raw pointer and `std::vector` code.
- [ ] CPU executor overhead.
- [ ] SYCL accessor-based views versus raw SYCL code.
- [ ] Assembly/PTX/IR comparisons demonstrating zero-overhead abstractions.
- [ ] Extension-effort and error-message-quality measurements for the thesis.

## Additional tests

- [ ] Edge cases: empty buffers with null copy pointers, moved-from buffers, 1D/3D ranks, and async dependency ordering.
- [ ] Compile-failure tests for const-view mutation, invalid tokens, wrong buffer types, and missing trait specializations.
- [ ] Tests for clear extension error messages.

## CI

- [ ] Add a CI workflow; the `just ci` target exists, but no CI configuration is present yet.
- [ ] Run formatting and clang-tidy validation.
- [ ] Test GCC and Clang in debug and release configurations.
- [ ] Test SYCL with AdaptiveCpp OMP, optionally CUDA.
- [ ] Add DPC++ coverage once that backend path is validated.

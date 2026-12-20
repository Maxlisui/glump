# API and Backend TODO

## Core API and backend coverage

- [ ] Remaining data operations
  - [ ] Device reductions / `min_value`, with an explicit algorithm design that does not hide blocking synchronization.
  - [ ] Buffer-to-buffer copy or clone (`get_copy` equivalent).
  - [ ] Convenience copy overloads for contiguous ranges (`std::vector`, etc.); currently only raw pointers are supported.
- [ ] USM and `ptr_view`
  - [ ] USM storage policies with distinct host/shared/device capabilities.
  - [ ] `ptr_view` built on the existing layout and access-policy machinery.
- [ ] DPC++ validation
  - [ ] Compile and test the existing CMake DPC++ branch.
  - [ ] Check backend-specific handling for `GLUMP_DEBUG_ASSERT` and device annotations.
- [ ] Device annotation strategy
  - [ ] Decide whether `GLUMP_HD` is needed for supported compilers or remove it until there is a concrete use.
- [ ] Extensibility contract
  - [x] Document the exact `executor_traits`, `execution_traits`, and `storage_traits` interfaces and access-policy requirements.
  - Documented as Doxygen API reference and linked from the extending guide.
  - [ ] Add a custom storage/executor test implemented outside the library to prove that backends can be extended without modifying Glump.

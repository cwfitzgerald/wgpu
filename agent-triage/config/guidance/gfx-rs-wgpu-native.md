# gfx-rs/wgpu-native

`wgpu-native` is the C API of `wgpu`: `ffi/webgpu-headers/webgpu.h` (a git submodule of the
standard header), `ffi/wgpu.h` (native extensions), and Rust code in `src/` that converts the C
types and calls `wgpu-core`. Most bugs of a C user come from `wgpu`; search both repositories for
a related issue.

## What to look for

- Memory safety at the C boundary: null pointers, lengths, lifetimes of strings and arrays,
  reference counts of handles (`AddRef` and `Release`).
- A conversion of a C struct or enum that drops a field or maps a value wrong.
- A change of `ffi/wgpu.h` that breaks the C ABI without a reason in the PR.

## Serious fix

Set `serious_fix` only if the PR fixes undefined behavior, a crash, or a leak that a correct C
user can reach.

## Project rules

- **Version bumps.** An update of `wgpu` or of the header submodule is not trivial: it changes
  the API. An update of another dependency or a CI action is trivial if it changes only version
  numbers and lock files.

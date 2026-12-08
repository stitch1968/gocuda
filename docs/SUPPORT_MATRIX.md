# GoCUDA Support Matrix

GoCUDA is experimental. A passing test suite does not establish production
readiness or complete CUDA API coverage.

## Runtime modes

| Mode | Purpose | Limitations |
| --- | --- | --- |
| Default simulation build | Development and testing without a GPU | Host execution; not all CUDA semantics are modeled. |
| CUDA-tagged build | Selected NVIDIA runtime and library integrations | Requires CGO, CUDA and vendor libraries; some operations still run on the host or use external tools. |

CUDA-tagged builds are intended for supported Windows and Linux CUDA
configurations. macOS supports simulation only. The module targets Go 1.26 or
later; CUDA toolkit and driver compatibility depends on the installed libraries.

## Locally verified configuration

| Platform | Go | CUDA toolkit | Driver | GPU | Validation |
| --- | --- | --- | --- | --- | --- |
| Windows amd64 (build 26300) | 1.27.4 | 13.2.51 | 617.42 | GeForce RTX 5090 (compute capability 12.0) | Simulation and CUDA-tagged full race suites, native smoke, and the focused Windows Compute Sanitizer gate |

This records one tested configuration, not a general compatibility guarantee.
Multi-GPU tests are skipped on this single-GPU system; Linux native builds and
hosted CUDA CI have not been verified. The focused sanitizer gate excludes
documented nvJPEG, nvJPEG2000 and cuDSS findings as detailed below.

## Implementation boundaries

| Surface | Current behavior |
| --- | --- |
| Memory | Legacy `TypeDevice` and unified allocations use managed memory in CUDA mode. `TypeDeviceOnly` uses device-only memory; pinned allocations use page-locked host memory. Simulation uses Go memory while enforcing the device-only view restriction. Call `Free` after outstanding work completes. |
| Streams and events | Existing stream/event APIs model host queues and timing. Separate `NativeStream` and `NativeEvent` APIs provide CUDA streams, GPU events and async copies for pinned/device buffers in CUDA builds. |
| Kernels and graphs | PTX modules and `NativeOps` launch selected GPU kernels; `SimpleVectorAddNative` and `SimpleMatrixMultiplyNative` provide synchronous, native-only host-slice convenience APIs. Explicit native graphs support kernel, copy and memset nodes with dependencies and replay. Existing built-in kernel and host graph APIs remain host-side. |
| cuFFT, cuRAND, cuSOLVER, cuSPARSE | Selected native paths are available in CUDA builds. Simulation and individual operations have separate limitations. |
| Other library wrappers | `NativeBLAS` explicitly uses cuBLAS for float32/float64 GEMM, including transpose and row-stride options. Other wrappers select native paths, Go fallbacks, or external tools depending on operation and configuration. CUTLASS-named native GEMM paths also use cuBLAS. |

The programmatic readiness matrix reports library-wide production readiness as
unverified until operation-level coverage and validation are established.
Consult [library runtime boundaries](LIBRARY_RUNTIME_BOUNDARIES.md) before
assuming a call executes on a GPU.

## Verification

```bash
go test ./...
go test -race ./...
go run ./cmd/gocuda-verify-toolkit
go run ./cmd/gocuda-verify-production
```

The production verifier currently reports the outstanding readiness blockers.
For CUDA hardware, run `go test -tags cuda ./...` with the required vendor DLLs
or shared libraries available. On Windows,
`.\run_hardware_mode.ps1 -Command @('go','test','-tags','cuda','./...')` configures runtime
DLL paths before testing.

The GitHub Actions workflow runs simulation tests on Linux and Windows and a
Linux race job. Its Linux CUDA job is manually enabled and requires a self-hosted
Linux runner labelled `cuda` with the toolkit, GPU, and vendor libraries already
installed. Its required nvcc integration test needs compute capability 7.5 or
newer. The native smoke command fails if CUDA falls back to simulation;
individual optional-library tests may still skip unavailable capabilities.
The separately enabled `run_cuda_windows` job requires a self-hosted Windows
x64 runner labelled `cuda`, `CUDA_PATH`, MinGW GCC, Visual Studio C++ build
tools discoverable by `vswhere`, Compute Sanitizer, and the matching CUDA and
vendor SDKs and DLLs. It runs the native smoke command, full CUDA and Go race
suites with skip reporting, a focused Compute Sanitizer gate and a required nvcc GPU
launch test. The Windows commands have been exercised locally, but the job has
not yet been verified on a GitHub Actions self-hosted runner. The sanitizer
gate covers simple native operations, one hierarchical scan pipeline, float32
division; float64 arithmetic, scalar multiplication, affine, clamp, fill, sequence
sign transforms, SAXPY, sum, matching, extrema, inclusive/exclusive scans, selection, partition and sort; float32 scalar multiplication, affine, clamp, sign,
fill and sequence; sum, extrema, matching, sort,
selection, partition and sorted uint32 set operations, small float32 and float64 cuDSS asynchronous solve
pipelines, selected strided cuTENSOR operations
and an asynchronous cuTENSOR pipeline using memcheck, initcheck, synccheck and
racecheck. Native nvJPEG RGB/BGR and optimized-Huffman encoding are covered by the first three tools
only; racecheck reports warnings in nvJPEG's internal kernel. The larger cuDSS
SPD test is also covered by the first three tools only: racecheck reports a
factorization kernel hazard that also occurs in a direct cuDSS C API test.
Selected native JPEG 2000 tests run under memcheck, synccheck and racecheck;
encoder initcheck reports uninitialized accesses whose cause remains unverified.
This is not full-suite sanitizer coverage.
An independent opt-in `multi-gpu` job requires a self-hosted runner labelled
`multi-gpu` with at least two peer-capable GPUs; missing devices fail that job
instead of silently skipping the cross-device tests.
The Linux CUDA job also runs Compute Sanitizer memcheck and initcheck on the native
regression tests. API-error reporting is disabled for those checks because the tests and
kernel metadata discovery intentionally probe CUDA error paths; the ordinary
test suite still checks returned API errors.

# Production Readiness Plan

This file is the execution tracker for moving GoCUDA from a dual-mode development/runtime experiment into something that can be deployed with clear production guarantees.

## Current priorities

The checkmarks in the historical sections below record implementation work, not
production certification or complete native coverage. The current readiness
matrix reports all high-level libraries as unverified. Consult
[runtime boundaries](docs/LIBRARY_RUNTIME_BOUNDARIES.md) for per-operation limits.

- [x] Provide strict native-only simple vector addition with explicit device selection, error propagation, and hardware tests.
- [x] Provide strict native-only simple matrix multiplication with explicit device selection, error propagation, and hardware tests.
- [x] Run the full CUDA-tagged suite on Windows with CUDA 13.2 and an RTX 5090; this single-GPU run may skip unavailable capabilities.
- [x] Run the simulation race suite and the native cuFFT, cuRAND, and cuSPARSE smoke test on the local Windows setup.
- [x] Fix Thrust copies to preserve elements outside the requested count in simulation and CUDA modes.
- [x] Fix Thrust fill/generate bounds, host-memory zero fill, signed-zero preservation, and CUDA zero-fill allocation lifetime.
- [x] Document that Thrust-style algorithms execute in Go even when their context uses CUDA transfers.
- [x] Add an explicit native-only float32 Thrust-style addition and sum subset, with GPU and lifecycle tests. These use GoCUDA kernels, not NVIDIA Thrust.
- [x] Add a strict GPU-backed float32 inclusive scan with caller-provided scratch and tests across block boundaries. This baseline uses O(n log n) work, not NVIDIA Thrust.
- [x] Make blocking same-device CUDA copies wait for default-stream completion before returning, and stress their use before nonblocking native scan launches.
- [x] Add the corresponding native-only exclusive scan, with GPU boundary, buffer retention, and invalid-alias tests.
- [x] Add a strict GPU-backed float32 bitonic sort with caller-provided scratch, defined NaN and signed-zero ordering, in-place support, and GPU boundary tests. This baseline is not NVIDIA Thrust or a production-optimized sort.
- [x] Add native float32 equality count and first-match operations with device-side uint32 results, numerical edge cases and GPU boundary tests.
- [x] Add baseline native stable float32 equality selection and partition with device-side counts, caller-provided scratch, and GPU boundary tests.
- [x] Add baseline native sorted uint32 multiset intersection and difference with device-side counts, caller-provided scratch, and GPU tests for duplicates and bounds.
- [x] Validate cuTENSOR descriptors and distinguish cached plans by descriptor properties; fix Windows compute-descriptor data imports and verify a native column-major contraction on the GPU.
- [x] Validate cuTENSOR elementwise types and reduction/permutation shapes and modes; reject undersized, non-device, or misaligned buffers on native dispatch.
- [x] Correct legacy cuTENSOR mean and norm reductions in CUDA mode by using the deterministic fallback rather than incorrectly dispatching plain sum or max.
- [x] Validate cuTENSOR contraction mode mappings and plan ownership; fix the simple matrix-multiply mode mapping and test the numerical result.
- [x] Bind native cuTENSOR handles, plan creation, execution and destruction to the handle's creation device, and reject buffers from other devices. A two-GPU affinity test is present but was skipped on the single-GPU machine.
- [x] Add an explicit device-bound native-only cuTENSOR constructor that rejects unsupported operations and non-default contraction algorithms instead of falling back.
- [x] Verify native packed-column-major float32 cuTENSOR addition, multiplication, sum reduction and permutation numerically on the GPU.
- [x] Enable packed row-major and mixed-layout dispatch on the native-only cuTENSOR handle and verify float32 operations and float64 contraction on the GPU; preserve legacy fallback behavior.
- [x] Add native equal-shape cuTENSOR copies between distinct device buffers, including row-to-column layout conversion; retain fallback or explicit rejection for reshape and in-place copies.
- [x] Reject cuTENSOR input/output aliasing on native operations as required by the vendor API, with safe legacy fallbacks and GPU tests.
- [x] Add native-only mean, L1 and infinity-norm reductions and full scalar reductions, preserving legacy fallback behavior; verify scaling and output bounds on the GPU.
- [x] Add native-only full float32/float64 L2 reductions using cuBLAS nrm2, with GPU tests for large, tiny and nonfinite values, scaling and buffer bounds.
- [x] Add native-only single-mode float32/float64 L2 reductions with cuBLAS nrm2 for packed mixed layouts and GPU numerical tests.
- [x] Add staged native-only multi-mode partial L2 reductions, with GPU tests for mixed layouts, reduction-mode ordering, and large magnitudes.
- [x] Exercise concurrent strict-native handles on one GPU with independent sum and L2 reductions under the Go race detector.
- [x] Add strict-native non-overlapping strided cuTENSOR descriptors, storage-span validation and GPU tests for padded copies, elementwise operations, reductions and contraction.
- [x] Support packed and strided float32/float64 L2 inputs and outputs, with GPU tests for padded storage, mixed output layouts and large magnitudes.
- [x] Extend the native smoke command with strict cuTENSOR sum/L2 reductions and GPU algorithm addition, and run it on the local Windows GPU.
- [x] Fix deterministic cuTENSOR copy for reshape and layout conversion, with float32/float64 tests.
- [x] Serialize cuTENSOR handle and plan host-side operations, including cache updates and destruction, with concurrent plan lifecycle race tests.
- [x] Make synchronous native cuTENSOR operations complete on the default stream before returning, retain their buffers and temporary resources through synchronization, and retry failed synchronization or cleanup without freeing live resources. Test failure retries and nonblocking-stream consumers.
- [x] Add native-only cuTENSOR asynchronous permutation on an explicit stream, retaining resources until handle synchronization, later operation or destruction; test ordering and lifetime on the local GPU.
- [x] Add native-only asynchronous equal-shape tensor copy and strided layout conversion using the same stream and lifetime rules; test scaling, padding, alias and reshape rejection on the local GPU.
- [x] Add an opt-in native cuDSS sparse-diagnostics path without dense determinant calculation, and validate solve/refactor on a 4,096-row GPU system.
- [x] Configure an opt-in Windows CUDA CI job and verify its smoke, full-suite, and required nvcc launch commands locally; fix wrapper verification failures being ignored.
- [ ] Establish repeatable full CUDA hardware, native smoke, race, and Compute Sanitizer baselines; record skipped or unavailable coverage.
  Windows Compute Sanitizer memcheck could not attach to the Go test process
  and timed out; a separately compiled test executable also failed to attach.
  The new simple operations still require sanitizer validation.
  The local Windows CI-command run skipped the nvcc test in the full suite
  (then passed it separately under the MSVC environment) and three multi-GPU
  tests on the single-GPU machine.
- [ ] Automate native CUDA validation on supported Windows and Linux configurations, including multi-GPU coverage.
  The Windows job is configured and locally exercised; an actual self-hosted
  GitHub Actions run and multi-GPU validation remain outstanding.
- [ ] Expand operation-level native backend reporting and strict-native policies; document CPU and external-tool fallbacks.
- [ ] Complete cuDSS asynchronous resource lifetime protection and broader scalability validation. The default determinant path remains dense; opt-in sparse diagnostics still use host transfers.
- [ ] Validate library operation coverage, numerical behavior, concurrency, error handling, and resource lifetimes before declaring readiness.
- [ ] Improve toolkit discovery and packaging, and document verified toolkit, driver, GPU, and platform combinations.

## Foundation

- [x] Stabilize the core CUDA/runtime, stream, memory, and checked-view paths
- [x] Align Windows CUDA build and linker configuration
- [x] Remove panic-only public access patterns where error-returning APIs exist
- [x] Document helper-backed library boundaries honestly in the README and runtime-boundary docs
- [x] Fail fast in CUDA mode when a high-level library is still helper-backed
- [x] Add tests for the helper-backed runtime policy
- [x] Add a machine-readable library readiness matrix in code

## Release Gating

- [x] Add a release-mode verification command that fails when any non-production library is enabled in a production build
- [x] Add CI coverage for `go test ./...` in simulation mode and `go test -tags cuda ./...` in hardware mode
- [x] Add build verification for required CUDA toolkit components per supported platform
- [x] Add a documented support matrix for OS, Go version, CUDA toolkit version, and GPU architecture

## Library Implementation History

These items track implementation, not production readiness.

- [x] cuFFT: replace helper-backed FFT execution with native CUDA-tagged cuFFT bindings
- [x] cuDNN: add deterministic descriptor-driven tensor/convolution/pooling/activation execution and explicit device-transfer support
- [x] cuRAND: replace helper-backed RNG with native CUDA-tagged cuRAND bindings
- [x] cuSPARSE: replace helper-backed sparse operations with native CUDA-tagged cuSPARSE bindings
- [x] cuSOLVER: replace helper-backed solver paths with native CUDA-tagged cuSOLVER bindings
- [x] AmgX: add deterministic CSR solving and explicit device-transfer support
- [x] CUDA Math API: add deterministic execution and explicit device-transfer support
- [ ] Thrust: provide and validate production-ready GPU algorithm execution; the legacy algorithms are host-backed and the strict native subset covers float32 addition, sum, scans, equality count/find/selection/partition, baseline sort and sorted uint32 intersection/difference.
- [x] nvJPEG: add deterministic encode/decode and explicit device-transfer support
- [x] cuTENSOR: add deterministic descriptor-driven execution and explicit device-transfer support
- [x] CUTLASS: add deterministic linear algebra execution and explicit device-transfer support
- [x] cuDSS: add deterministic direct solving and explicit device-transfer support
- [x] nvJPEG2000: add `ffmpeg`/`ffprobe`-backed JPEG 2000 encode/decode and metadata extraction

## Native Parity Backlog

- [x] cuDNN: add native CUDA-tagged cuDNN bindings to complement the deterministic Go implementation (done: native dispatch, Windows+non-Windows build wiring, CUDA-tagged native tests, and import-lib setup path are in place; the full Windows CUDA-tagged `go test -tags cuda ./...` sweep now passes on the primary validation machine)
- [ ] Thrust: implement and validate broader GPU algorithms. The legacy CUDA-tagged context performs copies and zero-fill with CUDA where applicable, but its algorithms execute in Go; the separate native-only API currently offers float32 addition, sum, scans, equality count/find/selection/partition, baseline sort and sorted uint32 intersection/difference.
- [x] nvJPEG: add native CUDA-tagged nvJPEG bindings to complement the deterministic Go implementation (done: native dispatch, Windows+non-Windows build wiring, CUDA-tagged native tests, import-lib setup path, Windows GPU-backend encoder creation, and explicit 4:4:4 sampling-factor configuration are in place; the full Windows CUDA-tagged `go test -tags cuda ./...` sweep now passes on the primary validation machine)
- [x] nvJPEG2000: add native CUDA-tagged nvJPEG2000 bindings to complement the `ffmpeg`/`ffprobe`-backed implementation (done: native handle/state lifecycle, native metadata probing, native 8-bit interleaved encode/decode dispatch, CUDA-tagged native tests, Windows import-lib setup path, and C-owned encode component metadata are in place; the full Windows CUDA-tagged `go test -tags cuda ./...` sweep now passes on the primary validation machine)
- [x] CUTLASS: add native CUDA dispatch to complement the deterministic Go implementation (done: native cuBLAS-backed float32/float64 row-major GEMM dispatch, batched GEMM via native handle reuse, float32 Rank2k with beta=0, float32 Trmm, float32 SpMM, and convolution forward/dgrad/wgrad coverage are in place alongside corrected row-major Rank2k mapping, CUDA-tagged native tests, and Windows import-lib setup path; `go test -tags cuda ./libraries -run CUTLASS` and `go test -tags cuda ./libraries` pass on the primary validation machine)
- [x] cuDSS: add native CUDA-tagged bindings to complement the deterministic Go implementation (done: native dispatch, CUDA-tagged solve backend, CUDA-tagged native tests, Windows float32-to-float64 native-buffer marshaling, and CSR descriptor wiring aligned with NVIDIA cuDSS examples are in place; the full Windows CUDA-tagged `go test -tags cuda ./...` sweep now passes on the primary validation machine)
- [x] AmgX: add native CUDA-tagged bindings to complement the deterministic Go implementation (done: native dispatch, CUDA-tagged setup/solve backend, CUDA-tagged native tests, Windows import-lib setup path, and existing-matrix coefficient-update reuse are in place; the full Windows CUDA-tagged `go test -tags cuda ./...` sweep now passes on the primary validation machine)
- [ ] cuTENSOR: broaden and harden native CUDA-tagged bindings alongside the deterministic Go implementation. The native-only handle supports packed and non-overlapping strided layouts and selected full and partial reductions with GPU numerical tests; L2 uses cuBLAS nrm2. Concurrent independent sum/L2 operations across handles have been tested on one GPU; native permutation and equal-shape copy support one pending asynchronous operation per handle. The legacy handle preserves its original dispatch. Multi-GPU device-affinity validation, broader operation coverage and asynchronous support for other operations remain outstanding.

- [x] Add Windows-native verification for optional CUDA backlog headers, DLLs, and import libs so hardware-mode validation failures surface as actionable environment gaps instead of first-error compile failures
- [x] Add a machine-specific Windows SDK installation checklist keyed to the exact missing native backlog files reported by the verifier
- [x] Install the missing optional Windows vendor SDK headers, DLLs, and import libs for cuDNN, nvJPEG2000, cuTENSOR, and cuDSS on the primary validation machine
- [x] Regenerate MinGW import libs from the locally discovered DLL set and rerun CUDA-tagged validation after the missing vendor SDKs are installed (done: verifier and auto-helper now auto-discover the versioned vendor install layout and regenerate `libcudnn.a`, `libnvjpeg2k.a`, `libcudss.a`, `libcutensor.a`, and `libamgxsh.a`; current CUDA-tagged library validation now compiles on Windows and has moved on to runtime DLL-path and native-behavior failures in specific libraries)
- [x] Wire Windows CUDA-tagged cgo include discovery or a build-wrapper env path for non-toolkit vendor headers so cuDNN, nvJPEG2000, cuDSS, and cuTENSOR native builds do not require manual compiler include path injection
- [x] Install or build optional AmgX Windows headers, DLLs, and import libs if native AmgX validation is required on the primary validation machine (done: built upstream NVIDIA/AMGX locally on Windows, copied `include/amgx_c.h` and related headers into `C:\amgx\include`, copied `amgxsh.dll` into `C:\amgx\bin`, and generated `libamgxsh.a` for MinGW-linked validation)
- [x] Add a Windows CUDA runtime-path wrapper or equivalent documented test harness so CUDA-tagged validation picks up CUDA/vendor DLL directories without requiring an ad hoc shell `PATH` override
- [x] Clear the current Windows native-runtime blocker set in `go test -tags cuda ./libraries` (done: cuDSS float64 staging/CSR wiring, AmgX matrix-update reuse, cuTENSOR mixed plan fallback fixes, CUTLASS Rank2k row-major mapping correction, nvJPEG GPU-backend encoder setup, and nvJPEG2000 C-owned encode metadata fixes now allow the CUDA-tagged `./libraries` suite to pass on the primary Windows validation machine)
- [x] Validate the broader Windows CUDA-tagged repository sweep with `go test -tags cuda ./...` (done: repaired a malformed test block in `tests/cuda_test.go` and gated peer-copy tests on actual device count so the full CUDA-tagged repo sweep now passes on the primary single-GPU Windows validation machine)
- [ ] Add and validate GPU-backed Thrust-style sort, reduction, transform, scan, partition, selection, and set operations; existing CUDA-tagged tests also exercise host-backed algorithms.

## Operational Hardening

- [x] Add concurrency and lifecycle tests for contexts, streams, and memory ownership under load
- [x] Add negative tests for unsupported devices, missing drivers, and partial toolkit installs
- [x] Add benchmark baselines for native-library paths to detect performance regressions
- [x] Add production diagnostics for runtime mode, selected device, toolkit version, and linked-library availability
- [ ] Expand native smoke coverage beyond cuFFT, cuRAND, cuSPARSE, cuTENSOR sum/L2 and GPU addition, and validate each library before declaring it production-ready.
- [x] Ensure user-created stream destruction closes worker goroutines while preserving the default stream
- [x] Expose explicit initialization-state APIs so callers can detect successful runtime setup without relying on panics or implicit side effects
- [x] Make memory freeing idempotent and race-safe against finalizer-triggered cleanup paths
- [x] Add device-aware internal CUDA wrapper execution and a context-bound execution helper for locked-thread device selection
- [x] Guard zero-length transfer operations and keep same-device copies strict while introducing explicit peer-copy APIs for cross-device transfers

## Runtime Safety Backlog

- [x] Add explicit peer-copy support for cross-device transfers and multi-GPU memory ownership primitives
- [x] Expand context-bound execution across more high-level APIs so native CUDA mode consistently inherits device/thread affinity
- [x] Add CUDA-tagged validation covering the locked-thread device wrapper paths under real hardware mode

## Exit Criteria

- [ ] Every library advertised as production-ready has a validated production path, whether native CUDA, deterministic validated-go, or external-tool-backed where explicitly documented
- [x] Simulation mode remains available for development without changing production behavior claims
- [x] The README, docs, and readiness matrix all agree on what is and is not production-ready
- [ ] Supported production configurations pass automated build, test, and smoke-test gates

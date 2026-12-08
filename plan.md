# Production Readiness Plan

This file is the execution tracker for moving GoCUDA from a dual-mode development/runtime experiment into something that can be deployed with clear production guarantees.

## Current priorities

The checkmarks in the historical sections below record implementation work, not
production certification or complete native coverage. The current readiness
matrix reports all high-level libraries as unverified. Consult
[runtime boundaries](docs/LIBRARY_RUNTIME_BOUNDARIES.md) for per-operation limits.

### Next steps toward the exit criteria

1. Harden native operation coverage and lifetimes: finish cuDSS asynchronous
   ownership, extend cuTENSOR asynchronous support beyond the current subset,
   and validate error recovery and concurrency on each supported path.
2. Expand and optimize the native GPU algorithm subset, with numerical,
   boundary, lifetime and performance tests; legacy Thrust-style operations
   remain host-backed and baseline kernels are not NVIDIA Thrust.
3. Inventory and expose operation-level backends and fallbacks; expand smoke
   tests and validate each library before changing its readiness status.
4. Establish repeatable Windows and Linux hardware, race, smoke and Compute
   Sanitizer gates, including an actual hosted/self-hosted CI run and multi-GPU
   tests. The present machine alone cannot verify Linux or multi-GPU coverage.
5. Improve toolkit discovery and packaging, record verified environment
   combinations, and promote only validated configurations and libraries.

- [x] Provide strict native-only simple vector addition with explicit device selection, error propagation, and hardware tests.
- [x] Provide strict native-only simple matrix multiplication with explicit device selection, error propagation, and hardware tests.
- [x] Run the full CUDA-tagged suite on Windows with CUDA 13.2 and an RTX 5090; this single-GPU run may skip unavailable capabilities.
- [x] Run the simulation race suite and the native cuFFT, cuRAND, and cuSPARSE smoke test on the local Windows setup.
- [x] Run the full CUDA-tagged Go race suite on Windows with CUDA 13.2 and an RTX 5090. The nvcc launch test and four multi-GPU tests were skipped; these are not covered by this baseline.
- [x] Add that race suite to the opt-in Windows CUDA CI job and include existing cuTENSOR affinity and allocation/peer-copy tests in the multi-GPU job. The race command and test selectors were checked locally; actual CI and multi-GPU execution remain unverified.
- [x] Fix Thrust copies to preserve elements outside the requested count in simulation and CUDA modes.
- [x] Fix Thrust fill/generate bounds, host-memory zero fill, signed-zero preservation, and CUDA zero-fill allocation lifetime.
- [x] Document that Thrust-style algorithms execute in Go even when their context uses CUDA transfers.
- [x] Add an explicit native-only float32 Thrust-style addition and sum subset, with GPU and lifecycle tests. These use GoCUDA kernels, not NVIDIA Thrust.
- [x] Expose the native float32 fused SAXPY transform in the strict GPU algorithm context, with boundary, alias, rounding and lifetime tests.
- [x] Add native float32 elementwise multiplication with GPU boundary, alias, special-value and lifetime tests.
- [x] Add strict native float64 arithmetic, scalar multiplication, fused affine, clamp, fill, sequence, sign-bit transforms and SAXPY through `NativeOps` and `NativeThrustContext`, with 64-bit buffer validation, in-place arithmetic/transforms, bit-preserving fill and sign operations, fused affine/sequence/SAXPY, nonblocking-stream numerical tests for tie rounding/subnormals/NaN payloads and clamp edge cases, boundary rejection, native smoke verification and all four local Windows sanitizer tools.
- [x] Add a strict native float64 block sum with stream-ordered zero initialization, 64-bit capacity/alias/length validation, subnormal and nonfinite tests, large grid-stride boundaries, output-tail preservation, buffer lifetime checks, native smoke coverage and all four local Windows sanitizer tools.
- [x] Add native float64 equality count and first-match operations with IEEE NaN/signed-zero behavior, 64-bit input validation, uint32 output-tail preservation, alias/bounds/length checks, nonblocking-stream GPU tests, native smoke and all four local Windows sanitizer tools.
- [x] Add native float64 argmin/argmax and min/max element operations with bit-preserving selected values, NaN and signed-zero semantics, aligned scratch and buffer validation, GPU boundary/random/special-value tests, native smoke and all four Windows sanitizer tools.
- [x] Add native float64 inclusive and exclusive scans with shared-memory blocks through 1,024 elements, hierarchical offsets through 1,048,576 elements and a tested multi-pass fallback; cover numerical boundaries, output-tail preservation, stream ordering, invalid buffers, native smoke and all four local Windows sanitizer tools.
- [x] Add stable float64 selection and partition with IEEE equality, uint32 flag scratch, output-tail preservation, stream/lifetime/buffer validation, native smoke and focused sanitizer coverage; GPU tests and all four local Windows Compute Sanitizer tools pass.
- [x] Add native float64 baseline bitonic sorting with defined NaN and signed-zero ordering, padded scratch validation, in-place support, GPU boundary/random tests, smoke coverage and focused sanitizer validation; native GPU tests, smoke and all four local Windows Compute Sanitizer tools pass.
- [x] Add native float32 scalar multiplication with round-to-nearest arithmetic, in-place, boundary, special-value, stream-ordering and lifetime tests; verify it in the local GPU smoke and all four Windows sanitizer tools.
- [x] Add a strict native fused float32 affine transform with in-place, boundary, special-value, stream-ordering and lifetime tests; verify it in the local GPU smoke and all four Windows sanitizer tools, and add it to the focused gate.
- [x] Add a strict native float32 clamp with ordered-bound validation and bit-preserving NaN and signed-zero behavior; verify in-place, boundary, stream-ordering and lifetime behavior in the local GPU smoke and all four Windows sanitizer tools, and add it to the focused gate.
- [x] Add native float32 elementwise subtraction with GPU boundary, alias, special-value and lifetime tests, and exercise it in the local native smoke command.
- [x] Add native float32 elementwise division with GPU boundary, in-place alias, rounding, special-value and lifetime tests; include it in the locally verified Windows sanitizer gate.
- [x] Add native float32 absolute-value and negation transforms preserving all non-sign bits, with in-place, boundary, special-bit-pattern, stream-ordering and lifetime tests; verify them on the local GPU, in native smoke and with all four Windows sanitizer tools.
- [x] Add native float32 fill and fused arithmetic sequence with GPU boundary, bit-pattern, stream-ordering and lifetime tests; include them in the locally verified Windows sanitizer gate.
- [x] Extend the native smoke command with a fill, sequence, division and sum pipeline and verify its results on the local Windows GPU.
- [x] Reduce native float32 sum contention using grid-stride shared-memory block reductions and a global compare-and-swap loop per block, preserving subnormals. Boundary, special-value, stream-ordering and lifetime tests pass on the local GPU and in the Windows sanitizer gate; two short synchronized 65,536-element runs measured about 42-45 us versus 106 us before the change. Accumulation order changes.
- [x] Add a repeatable CUDA benchmark for native GPU addition, sum, count, find, argmin, argmax, inclusive scan and bitonic sort at 1,024 and 65,536 elements; measure synchronized end-to-end operation latency on the local Windows GPU.
  Run `go test -tags cuda ./libraries -run ^$ -bench ^BenchmarkNativeThrustAlgorithms$ -benchtime=100ms -count=1` through the hardware wrapper. Before the small-scan optimization, one short RTX 5090 run measured approximately 13/14 us for addition, 87/152 us for scan and 474/1,242 us for sort, respectively. These include host launch and stream synchronization overhead, not isolated kernel time; they are not performance guarantees.
- [x] Reduce launches for native float32 scans up to 1,024 elements with a shared-memory block, preserving scratch retention and matching the general scan's accumulation order. Boundary, bitwise cross-path and lifetime tests pass on the local GPU; a short 1,024-element benchmark measured about 16 us versus the earlier 87 us baseline.
- [x] Extend native float32 scans through 1,048,576 elements with hierarchical block offsets, retaining the existing larger-input path. GPU tests cover inclusive/exclusive boundaries, floating-point results, infinities, stream ordering and buffer retention; a short 65,536-element benchmark measured about 34 us versus the earlier 152 us baseline. Floating-point accumulation order differs across paths.
- [x] Validate the 2,049-element hierarchical inclusive-scan pipeline on Windows CUDA 13.2 with Compute Sanitizer memcheck, synccheck and racecheck. Use the driver parameter-count API when available to avoid expected out-of-range parameter probes; older toolkits retain the previous discovery method.
- [x] Validate the simple native vector addition and matrix multiplication test on Windows CUDA 13.2 with Compute Sanitizer memcheck, synccheck and racecheck.
- [x] Automate those focused Windows sanitizer checks, including initcheck, with strict native/test-presence enforcement and configure them in the opt-in Windows CI job; verified locally, not on a hosted runner.
- [x] Align Windows environment verification with toolkit-major vendor discovery and identify the primary cuDNN/cuDSS libraries instead of auxiliary DLLs; verify CUDA 13.2 discovery and missing-toolkit failure locally.
- [x] Add a strict GPU-backed float32 inclusive scan with caller-provided scratch and tests across block boundaries. The original baseline used O(n log n) work; it is not NVIDIA Thrust.
- [x] Make blocking same-device CUDA copies wait for default-stream completion before returning, and stress their use before nonblocking native scan launches.
- [x] Add the corresponding native-only exclusive scan, with GPU boundary, buffer retention, and invalid-alias tests.
- [x] Add a strict GPU-backed float32 bitonic sort with caller-provided scratch, defined NaN and signed-zero ordering, in-place support, and GPU boundary tests. This baseline is not NVIDIA Thrust or a production-optimized sort.
- [x] Add native float32 equality count and first-match operations with device-side uint32 results, numerical edge cases and GPU boundary tests.
- [x] Add native float32 argmin and argmax with device-side indices and aligned caller scratch; verify ties, NaNs, signed zeros, infinities, subnormals, stream ordering and grid-stride boundaries on the local GPU and in the Windows sanitizer gate. Short synchronized benchmarks measured approximately 31-35 us at 1,024 and 65,536 elements.
- [x] Add native float32 minimum and maximum element operations returning device-side values and indices; verify original NaN payloads, signed-zero ties, alias rejection and output lifetime on the local GPU and in the Windows sanitizer gate.
- [x] Exercise native minimum and maximum element values and indices in the Windows GPU smoke command.
- [x] Add baseline native stable float32 equality selection and partition with device-side counts, caller-provided scratch, and GPU boundary tests.
- [x] Optimize the shared integer flag scan used by selection, partition and sorted set operations through 1,048,576 elements; retain the larger-input path. GPU tests cover block boundaries and the cutoff, and the 2,049-element partition passes all four Windows sanitizer tools. Two short synchronized selection benchmarks measured 33-34 us at 1,024 and 48-52 us at 65,536 elements, versus 104-107 us and 154 us before optimization; these include host overhead and are not guarantees.
- [x] Add baseline native sorted uint32 multiset intersection and difference with device-side counts, caller-provided scratch, and GPU tests for duplicates and bounds.
- [x] Add baseline native sorted uint32 multiset union with device-side count, caller-provided scratch, and GPU tests for duplicates, block boundaries and aliasing.
- [x] Add baseline native sorted uint32 multiset symmetric difference using the union's merge and scan, with GPU duplicate, empty-result and boundary tests.
- [x] Validate native float32 matching, sort, selection and partition and all four sorted uint32 set operations on the local Windows GPU with Compute Sanitizer memcheck, initcheck, synccheck and racecheck; add them to the focused gate.
- [x] Extend the native GPU smoke pipeline with inclusive scan, equality count, first-match, sort and selection checks; verify the stream-ordered numerical results locally.
- [x] Extend the native GPU smoke command with sorted uint32 multiset union, intersection, difference and symmetric difference, including duplicate multiplicities; verify on the local Windows GPU.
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
- [x] Validate the focused strict-native strided cuTENSOR copy, addition, sum/L2 reductions and planned contraction test on Windows CUDA 13.2 with Compute Sanitizer memcheck, initcheck, synccheck and racecheck; include it in the focused Windows gate.
- [x] Support packed and strided float32/float64 L2 inputs and outputs, with GPU tests for padded storage, mixed output layouts and large magnitudes.
- [x] Extend the native smoke command with strict cuTENSOR sum/L2 reductions and GPU algorithm addition, and run it on the local Windows GPU.
- [x] Fix deterministic cuTENSOR copy for reshape and layout conversion, with float32/float64 tests.
- [x] Serialize cuTENSOR handle and plan host-side operations, including cache updates and destruction, with concurrent plan lifecycle race tests.
- [x] Make synchronous native cuTENSOR operations complete on the default stream before returning, retain their buffers and temporary resources through synchronization, and retry failed synchronization or cleanup without freeing live resources. Test failure retries and nonblocking-stream consumers.
- [x] Add native-only cuTENSOR asynchronous permutation on an explicit stream, retaining resources until handle synchronization, later operation or destruction; test ordering and lifetime on the local GPU.
- [x] Add native-only asynchronous equal-shape tensor copy and strided layout conversion using the same stream and lifetime rules; test scaling, padding, alias and reshape rejection on the local GPU.
- [x] Add native-only asynchronous float32/float64 elementwise addition and multiplication with explicit streams and resource retention; test mixed layouts, scaling, stream ordering and lifecycle on the local GPU.
- [x] Add native-only asynchronous float32/float64 planned contractions with explicit streams; test mixed and strided layouts, scaling, stream ordering, buffer retention and plan destruction on the local GPU.
- [x] Add native-only asynchronous float32/float64 contractions with temporary plans, using the existing retention and cleanup rules; test mixed and strided layouts, stream ordering and rejected inputs on the local GPU.
- [x] Validate a strict-native asynchronous temporary-plan cuTENSOR contraction followed by a sum reduction and stream copy with Windows CUDA 13.2 Compute Sanitizer memcheck, initcheck, synccheck and racecheck; include it in the focused Windows gate.
- [x] Exercise concurrent asynchronous planned and temporary-plan contractions on independent handles and streams under the race detector on one GPU.
- [x] Report the backend actually used by synchronous direct and planned cuTENSOR contractions, including legacy fallback from a native plan; test native, fallback and error results.
- [x] Report the backend actually used by synchronous cuTENSOR reductions and permutations, including aliased and statistical legacy fallbacks; test native, deterministic and error results.
- [x] Report the backend used by synchronous cuTENSOR elementwise addition, multiplication and copy, including legacy alias fallbacks and native strided copy; test native, deterministic and error results.
- [x] Add native-only asynchronous float32/float64 sum, min, max, mean, L1, L2 and infinity-norm reductions; test partial and full reductions, strided layouts, scaling and stream ordering on the local GPU. L2 host setup can block.
- [x] Exercise concurrent native asynchronous sum and L2 reductions on independent handles and streams under the race detector on one GPU.
- [x] Extend the native smoke command with asynchronous cuTENSOR planned contraction followed by L2 reduction, and run it on the local Windows GPU.
- [x] Add an opt-in native cuDSS sparse-diagnostics path without dense determinant calculation, and validate solve/refactor on a 4,096-row GPU system.
- [x] Report native cuDSS device execution status after analysis, factorization and solve; test non-positive-definite factorization, corrected-value recovery, injected asynchronous solve status and cleanup retry. Verify the GPU regression with all four Windows sanitizer tools and add it to the focused gate.
- [x] Add strict-native cuDSS factorization without host matrix-value diagnostics, with explicit synchronous-solve and float32-matrix rejection; validate two-RHS asynchronous solves and refactorization on a 16,384-row non-diagonal GPU system, including memcheck, initcheck and synccheck.
- [x] Add the larger diagnostic-free cuDSS test to the Windows sanitizer gate for memcheck, initcheck and synccheck, and rerun the full focused gate locally.
- [x] Correct native cuDSS symmetric CSR view selection and avoid reading uninitialized synchronous solve outputs; validate upper, lower and full matrices, reanalysis, changed values and separate-matrix refactorization on the local GPU and in all four Compute Sanitizer tools. Add the regression to the focused gate.
- [x] Avoid reading uninitialized native matrix values during descriptor creation and refresh float32 staging at analysis; test values initialized after creation with float32 and float64 under all four Windows sanitizer tools.
- [x] Verify a strict-native float64 asynchronous solve with two right-hand sides after refactoring a 4,096-row diagonal system, including nonblocking-stream input ordering and all output values on the local GPU.
- [x] Add strict-native float64 cuDSS asynchronous solve with multiple right-hand sides, event-bridged stream ordering and retained resources; validate LU, Cholesky, lifetime and cleanup retry on the local Windows GPU.
- [x] Add strict-native cuDSS asynchronous float32-buffer solves using GPU conversions and retained float64 scratch; verify two RHS, ordering, rejection, retention, grid-stride conversion and a 4,096-row solve on the local Windows GPU.
- [x] Add the two-row float32 asynchronous cuDSS pipeline to the focused Windows memcheck, initcheck, synccheck and racecheck gate; verify locally.
- [x] Validate a two-row, two-right-hand-side strict-native cuDSS asynchronous solve and stream-copy pipeline with Windows CUDA 13.2 Compute Sanitizer memcheck, initcheck, synccheck and racecheck; include it in the focused Windows gate.
- [x] Exercise concurrent strict-native cuDSS asynchronous solves on independent handles and streams under the race detector on one GPU.
- [x] Extend the native smoke command with a strict-native asynchronous cuDSS solve and verify its numerical result on the local Windows GPU.
- [x] Extend the cuDSS native smoke with a stream-ordered float32 asynchronous solve for two right-hand sides and verify the results on the local Windows GPU.
- [x] Report the backend used by each nvJPEG decode, including crop fallback; test simulation and native modes and add a native-only numerical decode smoke check on the local Windows GPU.
- [x] Add an explicit native-only nvJPEG decode method that rejects unsupported requests and non-native decoders instead of falling back; test both modes on the local Windows setup.
- [x] Report nvJPEG encode backends and provide native-only encoding; bind the encoder to its creation device, validate native buffers, serialize state access and retain input and pinned staging through retryable synchronization. Local simulation and Windows GPU race tests, native smoke and focused Compute Sanitizer memcheck passed.
- [x] Exercise native nvJPEG RGB/BGR encoding with a numerical test under all four Compute Sanitizer tools on the local Windows GPU: memcheck, initcheck and synccheck passed; racecheck reported six warnings in nvJPEG's internal `ACKernel`.
- [x] Reproduce the same `ACKernel` racecheck warnings using a standalone direct nvJPEG C API encode on the local CUDA 13.2 setup; the warning's underlying cause remains unverified.
- [x] Add native nvJPEG RGB/BGR encoding to the repeatable Windows sanitizer gate for memcheck, initcheck and synccheck, explicitly excluding racecheck; rerun the full gate locally.
- [x] Support optimized Huffman in native-only nvJPEG encoding and verify the resulting JPEG tables and reset to legacy defaults on the local Windows GPU; memcheck, initcheck and synccheck pass.
- [x] Report native CUDA versus external-tool backends for JPEG 2000 encoding, decoding and metadata probing, preserving legacy fallback behavior; test native, external fallback and error results in simulation and on the local Windows GPU.
- [x] Correct native JPEG 2000 crop dimensions, buffer size, bounds checks and decode-area reset on the local GPU; the encode/decode/crop test passes memcheck, synccheck and racecheck.
- [x] Verify an exact 32-by-32 RGB native lossless JPEG 2000 round trip and non-origin crop on the local GPU, including memcheck, synccheck and racecheck. Reproduce nine encoder initcheck reports with a standalone direct nvJPEG2000 C API encode using initialized device input; the cause remains unverified.
- [x] Reject native JPEG 2000 encoding with oversized dimensions or undersized, host-only or unavailable input buffers before submitting work; verify invalid inputs and valid round trips on the local GPU.
- [x] Serialize JPEG 2000 encoder and decoder state operations and destruction, reject operations after destruction starts, and make failed destruction retryable. Concurrent shared-state native encode/decode passes the Go race detector, memcheck and synccheck locally; racecheck passes with forced blocking launches but its normal configuration reports an internal tracking error and times out.
- [x] Retain native JPEG 2000 encoder input and pinned descriptors, configuration and bitstream staging until default-stream completion, with retryable cleanup and closed-state rejection. Verify cleanup retry and lossless output on the local GPU; the round trip passes memcheck, synccheck and racecheck.
- [x] Retain the native JPEG 2000 decoder's pinned bitstream and descriptors and its undelivered output until default-stream completion. Verify cleanup retry and retention after synchronization device-selection failure on the local GPU; injected CUDA stream failure and multi-GPU behavior remain unverified.
- [x] Recheck nvJPEG2000 initcheck after pinned encoder and decoder staging changes; the same nine encoder reports remain on the local CUDA 13.2 setup.
- [x] Add native JPEG 2000 lossless encode and cropped decode to the GPU smoke command, require native backend reporting and compare cropped pixels on the local Windows GPU.
- [x] Add native-only JPEG 2000 encode and decode methods that reject external-tool fallback and report unsupported operations explicitly; verify native lossless results and unsupported requests on the local GPU and non-native state rejection in simulation.
- [x] Add explicit device-bound native-only JPEG 2000 encoder and decoder constructors; verify device 0, invalid-device rejection, unsupported encoder codec rejection, and unavailable-CUDA errors. Two-GPU device-affinity validation remains outstanding.
- [x] Reject malformed crop and decode settings and unsupported codeblock dimensions, progression orders and resolution counts in native-only JPEG 2000 operations instead of silently adjusting them; verify rejection and the lossless round trip on the local GPU while preserving legacy dispatch.
- [x] Guard native JPEG 2000 decoded-output pitch and allocation-size arithmetic against integer overflow and zero dimensions; test exact allocation limits and native lossless/cropped decoding.
- [x] Validate every JPEG 2000 component's precision and signedness before native 8-bit decoding; GPU tests reject altered streams whose second component is signed or wider than 8 bits. The focused lossless test passes memcheck, synccheck and racecheck on Windows.
- [x] Replace hard-coded JPEG 2000 metadata layer counts and external decomposition levels with main-header coding-style values. Obtain component count and first-component bit depth from the codestream rather than guessing from ffprobe's decoded pixel format. Test real three-layer J2K/JP2 files with native and external probing, 12-bit grayscale and 16-bit RGBA external probing, extended boxes and malformed headers; tile-specific overrides remain distinct from main-header defaults.
- [x] Add an explicit device-bound native-only JPEG 2000 metadata probe and bind legacy native probing to its current device; test device 0, malformed data, unavailable CUDA and invalid devices. Two-GPU probing is included in the affinity test but remains unverified locally.
- [x] Fix external JPEG 2000 reduction and cropping to return the actual output dimensions and reject invalid crops; fix odd-sized planar YUV input sizing and validate decoded byte counts and allocation arithmetic. Verify odd-sized YUV420/YUV422 encoding and cropping, large reductions and overflow boundaries.
- [x] Bind native JPEG 2000 encoder and decoder operations and destruction to their creation device, and reject native encoder inputs from another device; exercise native operations on one GPU.
- [ ] Validate JPEG 2000 native device affinity on multiple GPUs. A two-GPU test is added to opt-in CI but was skipped locally; multi-GPU execution and CI remain unverified.
- [ ] Investigate normal Compute Sanitizer racecheck launch-tracking failure and timeout for concurrent native JPEG 2000 encode/decode. Reproduced `Internal Sanitizer Error: Detected a failure to track a kernel launch` followed by the two-minute test timeout; a decoder waited in default-stream synchronization while one worker remained in `nvjpeg2kEncode` and other workers waited on the state locks. Forced blocking launches pass but do not validate the same concurrency.
- [ ] Investigate Compute Sanitizer initcheck reports during native nvJPEG2000 encoding on Windows CUDA 13.2. Reproduced nine host API DtoH uninitialized-read reports in `TestNVJPEG2000NativeLosslessNumerical`; every captured stack goes through `nvjpeg2kStreamParseFile` inside `nvjpeg2kEncode`. The application initializes the image, component-info and encode-config descriptors before the call, but the reported allocation's ownership and root cause remain unverified. Keep this test excluded from initcheck in the focused gate until resolved.
- [ ] Investigate the nvJPEG encoding racecheck warnings and establish a clean supported encoder racecheck configuration. Reproduced six racecheck hazards in the vendor `nvjpeg::encoding::ACKernel<8, WARP_COM>` during the passing RGB/BGR numerical test on CUDA 13.2/RTX 5090; this identifies the reporting kernel but does not establish whether the conflicts are benign or a defect. The RGB/BGR encoder test remains excluded from racecheck in the gate.
- [ ] Investigate cuDSS racecheck errors in 16,384-row and mixed-layout 3-row and 300-row SPD factorization tests on Windows CUDA 13.2/cuDSS 0.7. Standalone direct cuDSS C API factorizations reproduce hazards for the normalized 3-row case and the large case (using both default and deterministic configurations for the latter); the cause remains unverified. These factorization tests are excluded from racecheck in the focused gate.
- [x] Support mixed-triangle symmetric CSR in native cuDSS while preserving lower-entry precedence through host index normalization and device value gathering. Verify float32 and diagnostic-free float64 refactorization, asynchronous solve and reanalysis on the local GPU; the end-to-end tests pass memcheck, initcheck and synccheck. The isolated gather passes all four sanitizer tools; end-to-end racecheck remains open above.
- [x] Apply native nvJPEG restart intervals through strict and legacy APIs, and reject non-native/fallback requests explicitly instead of silently ignoring them; cover the behavior with regression tests.
- [ ] Validate nonzero restart-marker output and decode on a supported nvJPEG hardware encoder. Local CUDA 13.2/RTX 5090 state creation returns architecture mismatch (7); NVIDIA documents hardware encoding for supported Jetson Thor/Linux ARM64 systems.
- [x] Extend the native smoke command with strict-native cuSOLVER Cholesky and cuDNN ReLU checks and verify their numerical results on the local Windows GPU.
- [x] Extend the native smoke command with strict-native cuBLAS SGEMM on a nonblocking stream and verify its scaled numerical result on the local Windows GPU.
- [x] Require strict-native cuFFT, cuRAND and cuSPARSE smoke contexts; check the FFT DC component, random-value range, SpMV output and full sparse round trip on the local Windows GPU.
- [x] Report the cuDSS solve backend for the currently factored matrix, distinguishing a native handle's host fallback; test native, simulated and strict-native policies.
- [x] Configure an opt-in Windows CUDA CI job and verify its smoke, full-suite, and required nvcc launch commands locally; fix wrapper verification failures being ignored.
- [x] Establish repeatable local Windows CUDA hardware, native smoke, Go race, and focused Compute Sanitizer baselines; record skipped or unavailable coverage. CUDA 13.2/RTX 5090 full CUDA-tagged race suite and native smoke pass; the simulation race suite and focused sanitizer gate pass. The focused sanitizer gate covers selected strided cuTENSOR operations, an asynchronous cuTENSOR pipeline, focused scan/cuDSS solve pipelines, simple native operations, and strict Thrust sort, stable sort-by-key, seeded scans, reduction, min/max, predicate selection/partition, stable merge, set union, set intersection and a concurrent strict sort-by-key/set-intersection pipeline; broader sanitizer coverage remains outstanding. The single-GPU machine skips multi-GPU tests; the nvcc launch test was skipped in the full CI-command run and passed separately under MSVC. Linux and hosted CI remain unverified. Documented cuDSS, nvJPEG and nvJPEG2000 sanitizer findings are not considered clean results; the gate excludes affected racecheck/initcheck cases as noted above.
- [ ] Automate native CUDA validation on supported Windows and Linux configurations, including multi-GPU coverage.
  The Windows job is configured and locally exercised; an actual self-hosted
  GitHub Actions run and multi-GPU validation remain outstanding.
  Ubuntu 24.04 under WSL can see the RTX 5090, but its Go compiler, nvcc and
  required CUDA library dependencies are not installed; Docker's Linux engine
  was unavailable. This is not a Linux native validation run.
- [x] Expand operation-level native backend reporting and strict-native policies; document CPU and external-tool fallbacks. Added `LibraryOperationBackends` inventory alongside the library readiness matrix, with native-only, validated-Go and external-tool classifications plus fallback descriptions. Every currently exposed legacy Thrust algorithm method routes through `PolicyCudaStrict` to native CUDA for its supported float32 operation/predicate and documented preconditions, including stable finite-key sort-by-key and finite sorted-sequence set operations. Unsupported operation names and predicates return errors instead of falling back. Other legacy algorithms retain their documented default policy behavior or the separate strict `NativeThrustContext`.
- [ ] Broaden cuDSS asynchronous coverage and scalability validation. Float32 and float64 buffer solves use an event bridge to the default stream. Strict-native `AnalyzeAsync`, `FactorAsync` and `RefactorAsync` now stream-order analysis/factorization through the default stream and report cuDSS device status through pending-operation synchronization. A native async pipeline test passes locally. CSR validation still uses host transfers even with diagnostics disabled, and broader large-matrix scalability, cross-stream concurrency and platform validation remain open. Native CSR determinant diagnostics use sparse elimination rather than allocating a dense host matrix.
- [ ] Validate library operation coverage, numerical behavior, concurrency, error handling, and resource lifetimes before declaring readiness.
- [ ] Improve toolkit discovery and packaging, and document verified toolkit, driver, GPU, and platform combinations. The locally verified Windows CUDA 13.2.51/driver 617.42/RTX 5090 configuration is recorded in the support matrix; Linux, multi-GPU and additional toolkit combinations remain unverified.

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
- [ ] Thrust: provide and validate production-ready GPU algorithm execution. The separate native-only API covers float32 arithmetic, clamp, fill, sequence, SAXPY, sum, argmin/argmax, scans, equality count/find/selection/partition, stable adjacent unique, baseline sort and sorted uint32 set operations, plus float64 arithmetic, scalar multiplication, affine, clamp, sign transforms, fill, sequence, SAXPY, sum, equality count/find, argmin/argmax, min/max element operations, scans, selection/partition, stable adjacent unique and baseline sort. All currently exposed legacy algorithm methods now have native strict paths for documented supported inputs; production readiness remains open pending broader native-only parity, numerical, concurrency, scalability and platform validation.
- [x] nvJPEG: add deterministic encode/decode and explicit device-transfer support
- [x] cuTENSOR: add deterministic descriptor-driven execution and explicit device-transfer support
- [x] CUTLASS: add deterministic linear algebra execution and explicit device-transfer support
- [x] cuDSS: add deterministic direct solving and explicit device-transfer support
- [x] nvJPEG2000: add `ffmpeg`/`ffprobe`-backed JPEG 2000 encode/decode and metadata extraction

## Native Parity Backlog

- [x] cuDNN: add native CUDA-tagged cuDNN bindings to complement the deterministic Go implementation (done: native dispatch, Windows+non-Windows build wiring, CUDA-tagged native tests, and import-lib setup path are in place; the full Windows CUDA-tagged `go test -tags cuda ./...` sweep now passes on the primary validation machine)
- [ ] Thrust: implement and validate broader GPU algorithms. Every currently exposed legacy algorithm method now routes through `PolicyCudaStrict` to a native CUDA implementation for its supported float32 operation/predicate and documented preconditions; unsupported operation names and predicates fail instead of falling back. Stable merge preserves left-before-right ordering for equal values; set union composes native merge with stable adjacent-unique compaction; set intersection uses sorted unique membership marking and stable device compaction. The stable bitonic key sort uses original indices to preserve equal-key order. The selector paths support stable nonzero, positive, negative, even-index, even and odd predicates, and new set-intersection, multi-block stable sort-by-key, and concurrent operation tests pass the local native smoke and all four Compute Sanitizer tools. Other execution policies retain their existing behavior. The separate native-only API offers broader float32/float64 algorithms including scans, selection/partition, stable adjacent unique and sorting; broader numerical parity, concurrency, scalability and cross-platform validation remain open.
- [x] Add stable adjacent-unique compaction for native float32 and float64 Thrust contexts; verify stable output/count, NaN and signed-zero behavior, buffer guards, native smoke, boundary-crossing CUDA tests and sanitizer-gate entries. Both precisions pass memcheck, initcheck, synccheck and racecheck on the local Windows GPU.
- [x] Enable legacy Thrust `PolicyCudaStrict` unique through the native float32 kernel; preserve in-place API semantics while rejecting host buffers and never running the algorithm on the CPU. The strict path passes all four Compute Sanitizer tools locally and is exercised by native smoke.
- [x] Enable legacy Thrust `PolicyCudaStrict` equality find/count through native GPU kernels; return indices/counts explicitly and reject host-backed inputs. Native find/count pass memcheck, initcheck, synccheck and racecheck on the local Windows GPU and are exercised by native smoke.
- [x] Enable legacy Thrust `PolicyCudaStrict` float32 fill and zero/one/sequence generation through native kernels; preserve exact floating-point bit patterns and reject unsupported generator names without fallback. Native strict fill/generation pass all four Compute Sanitizer tools and are covered by native smoke.
- [x] Enable legacy Thrust `PolicyCudaStrict` add/subtract/multiply/divide binary transforms through native kernels; reject unsupported transform names without fallback. Native strict transforms pass all four Compute Sanitizer tools and are covered by native smoke.
- [x] Enable legacy Thrust `PolicyCudaStrict` identity, negate, square, abs and index unary transforms through native GPU operations; reject unsupported transforms without fallback. Native strict unary tests pass all four Compute Sanitizer tools and native smoke.
- [x] Enable legacy Thrust `PolicyCudaStrict` in-place float32 sort through the native baseline GPU sort and temporary device scratch.
- [x] Enable legacy Thrust `PolicyCudaStrict` inclusive and seeded exclusive scans through native GPU kernels, including in-place calls and exact seed preservation for negative zero. Single- and multi-block seed behavior passes all four local Compute Sanitizer tools and native smoke; the native API's seeded O(n log n) multi-pass boundary also passes the CUDA numerical test.
- [x] Enable legacy Thrust `PolicyCudaStrict` reduction through the native float32 sum kernel, including empty input and initial values; the native result is scalar-transferred for the existing host-returning API. The focused test passes all four Compute Sanitizer tools and native smoke.
- [x] Enable legacy Thrust `PolicyCudaStrict` min/max element selection through native GPU reductions; return the value and index required by the legacy API, and reject empty inputs. The focused test passes all four Compute Sanitizer tools and native smoke.
- [x] Enable legacy Thrust `PolicyCudaStrict` predicate-based `CopyIf` and stable `Partition` for nonzero, positive, negative, even-index, even and odd predicates. Preserve in-place/overlapping `CopyIf` semantics with temporary device output, reject unsupported predicates rather than falling back, and validate bit-preserving small and multi-block stable results on the local CUDA GPU, native smoke and sanitizer gate.
- [x] Enable legacy Thrust `PolicyCudaStrict` stable merge for finite sorted float32 inputs. Use parallel binary-search ranks to preserve left-before-right ties, stage output to support aliases, handle either empty input, and verify signed-zero bit patterns in the GPU test, native smoke and sanitizer gate.
- [x] Enable legacy Thrust `PolicyCudaStrict` set union by composing native stable merge and adjacent-unique kernels. Preserve input/output alias safety, return the native result count, and verify duplicate multiplicity, signed-zero selection, native smoke and sanitizer coverage.
- [x] Enable legacy Thrust `PolicyCudaStrict` distinct set intersection for finite ascending float32 inputs. Mark unique left-side values found in the right input, scan/scatter on-device, preserve alias safety and verify signed-zero behavior, native smoke and sanitizer coverage.
- [x] Enable legacy Thrust `PolicyCudaStrict` stable sort-by-key for finite float32 keys. Carry values through a stable device bitonic sort, preserve equal-key input order, and verify signed-zero keys, multi-block output, native smoke and sanitizer coverage.
- [x] Exercise concurrent strict Thrust sort-by-key and set intersection on independent contexts/streams; verify numerical output, Go race-detector behavior and all four Compute Sanitizer tools.
- [x] nvJPEG: add native CUDA-tagged nvJPEG bindings to complement the deterministic Go implementation (done: native dispatch, Windows+non-Windows build wiring, CUDA-tagged native tests, import-lib setup path, Windows GPU-backend encoder creation, and explicit 4:4:4 sampling-factor configuration are in place; the full Windows CUDA-tagged `go test -tags cuda ./...` sweep now passes on the primary validation machine)
- [x] nvJPEG2000: add native CUDA-tagged nvJPEG2000 bindings to complement the `ffmpeg`/`ffprobe`-backed implementation (done: native handle/state lifecycle, native metadata probing, native 8-bit interleaved encode/decode dispatch, CUDA-tagged native tests, Windows import-lib setup path, and C-owned encode component metadata are in place; the full Windows CUDA-tagged `go test -tags cuda ./...` sweep now passes on the primary validation machine)
- [x] CUTLASS: add native CUDA dispatch to complement the deterministic Go implementation (done: native cuBLAS-backed float32/float64 row-major GEMM dispatch, batched GEMM via native handle reuse, float32 Rank2k with beta=0, float32 Trmm, float32 SpMM, and convolution forward/dgrad/wgrad coverage are in place alongside corrected row-major Rank2k mapping, CUDA-tagged native tests, and Windows import-lib setup path; `go test -tags cuda ./libraries -run CUTLASS` and `go test -tags cuda ./libraries` pass on the primary validation machine)
- [x] cuDSS: add native CUDA-tagged bindings to complement the deterministic Go implementation (done: native dispatch, CUDA-tagged solve backend, CUDA-tagged native tests, Windows float32-to-float64 native-buffer marshaling, and CSR descriptor wiring aligned with NVIDIA cuDSS examples are in place; the full Windows CUDA-tagged `go test -tags cuda ./...` sweep now passes on the primary validation machine)
- [x] AmgX: add native CUDA-tagged bindings to complement the deterministic Go implementation (done: native dispatch, CUDA-tagged setup/solve backend, CUDA-tagged native tests, Windows import-lib setup path, and existing-matrix coefficient-update reuse are in place; the full Windows CUDA-tagged `go test -tags cuda ./...` sweep now passes on the primary validation machine)
- [ ] cuTENSOR: broaden and harden native CUDA-tagged bindings alongside the deterministic Go implementation. The native-only handle supports packed and non-overlapping strided layouts and selected full and partial reductions with GPU numerical tests; L2 uses cuBLAS nrm2. Concurrent independent sum/L2 operations and planned and temporary-plan contractions across handles have been tested on one GPU; native permutation, equal-shape copy, elementwise addition/multiplication, selected reductions and contractions support one pending asynchronous operation per handle. The legacy handle preserves its original dispatch. Multi-GPU device-affinity validation, broader operation coverage, performance and concurrency validation remain outstanding.

- [x] Add Windows-native verification for optional CUDA backlog headers, DLLs, and import libs so hardware-mode validation failures surface as actionable environment gaps instead of first-error compile failures
- [x] Add a machine-specific Windows SDK installation checklist keyed to the exact missing native backlog files reported by the verifier
- [x] Install the missing optional Windows vendor SDK headers, DLLs, and import libs for cuDNN, nvJPEG2000, cuTENSOR, and cuDSS on the primary validation machine
- [x] Regenerate MinGW import libs from the locally discovered DLL set and rerun CUDA-tagged validation after the missing vendor SDKs are installed (done: verifier and auto-helper now auto-discover the versioned vendor install layout and regenerate `libcudnn.a`, `libnvjpeg2k.a`, `libcudss.a`, `libcutensor.a`, and `libamgxsh.a`; current CUDA-tagged library validation now compiles on Windows and has moved on to runtime DLL-path and native-behavior failures in specific libraries)
- [x] Wire Windows CUDA-tagged cgo include discovery or a build-wrapper env path for non-toolkit vendor headers so cuDNN, nvJPEG2000, cuDSS, and cuTENSOR native builds do not require manual compiler include path injection
- [x] Install or build optional AmgX Windows headers, DLLs, and import libs if native AmgX validation is required on the primary validation machine (done: built upstream NVIDIA/AMGX locally on Windows, copied `include/amgx_c.h` and related headers into `C:\amgx\include`, copied `amgxsh.dll` into `C:\amgx\bin`, and generated `libamgxsh.a` for MinGW-linked validation)
- [x] Add a Windows CUDA runtime-path wrapper or equivalent documented test harness so CUDA-tagged validation picks up CUDA/vendor DLL directories without requiring an ad hoc shell `PATH` override
- [x] Clear the current Windows native-runtime blocker set in `go test -tags cuda ./libraries` (done: cuDSS float64 staging/CSR wiring, AmgX matrix-update reuse, cuTENSOR mixed plan fallback fixes, CUTLASS Rank2k row-major mapping correction, nvJPEG GPU-backend encoder setup, and nvJPEG2000 C-owned encode metadata fixes now allow the CUDA-tagged `./libraries` suite to pass on the primary Windows validation machine)
- [x] Validate the broader Windows CUDA-tagged repository sweep with `go test -tags cuda ./...` (done: repaired a malformed test block in `tests/cuda_test.go` and gated peer-copy tests on actual device count so the full CUDA-tagged repo sweep now passes on the primary single-GPU Windows validation machine)
- [x] Add and validate GPU-backed Thrust-style sort, reduction, transform, scan, partition, selection, and set operation subsets; these are GoCUDA kernels, while existing CUDA-tagged legacy tests also exercise host-backed algorithms. Broader production-ready coverage remains outstanding above.

## Operational Hardening

- [x] Add concurrency and lifecycle tests for contexts, streams, and memory ownership under load
- [x] Add negative tests for unsupported devices, missing drivers, and partial toolkit installs
- [x] Add benchmark baselines for native-library paths to detect performance regressions
- [x] Add production diagnostics for runtime mode, selected device, toolkit version, and linked-library availability
- [x] Expand native smoke coverage across cuFFT, cuRAND, cuSPARSE, cuSOLVER Cholesky, cuBLAS SGEMM, cuDNN ReLU, cuDSS float32/float64 asynchronous solves, cuTENSOR sum/L2 and asynchronous contraction, nvJPEG and nvJPEG2000 decode/encode, plus float32 and float64 native algorithm coverage including sorting, selection and partition; the local Windows CUDA smoke command passes. Library-wide production readiness remains unverified separately.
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

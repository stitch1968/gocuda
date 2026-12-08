# Library Runtime Boundaries

GoCUDA's CUDA-tagged build combines native NVIDIA library calls with host-side
Go and external-tool implementations. A CUDA build or a library name alone does
not guarantee that a particular operation runs on the GPU.

## Core runtime

- Legacy `TypeDevice` and unified allocations use CUDA managed memory;
  `TypeDeviceOnly` uses `cudaMalloc`, and pinned host allocations use
  `cudaMallocHost`. Simulation uses Go memory, but device-only allocations still
  require copy helpers and reject host views. Allocations require explicit
  `Free` after outstanding work completes, and a view cannot outlive its allocation.
- `Context.Run` binds a callback to its device on a locked OS thread and
  restores the prior selection. `SetDevice` and `SetCudaDevice` affect the
  calling OS thread only: callers must use `runtime.LockOSThread` until their
  CUDA calls finish. Library initialization does not silently select a device.
  Allocations using an explicit host stream use that stream's device; other
  allocations use the current OS-thread device.
- `DeviceSynchronize` waits for the default host queue and the current CUDA
  device. `DeviceReset` returns an unsupported error in hardware mode rather
  than invalidating managed handles. Device-wide synchronization alone does
  not release buffer retentions held by native streams; synchronize or close
  those streams separately.
- `ForceFallbackToSimulation` changes high-level runtime dispatch, not every
  lower-level CUDA allocation or native API. Device discovery is cached; do not
  switch fallback mode after initialization. For an entirely CPU-only process,
  use the default build without the `cuda` tag.
- Legacy `Copy*WithStream` helpers are blocking copies and do not order work
  on the supplied host queue. Use `NativeStream.CopyAsync` with pinned buffers
  for actual CUDA stream ordering. Blocking same-device CUDA copies complete
  their default-stream transfer before returning; callers must still order
  earlier work submitted to nonblocking streams before starting a copy.
- `CopyDeviceToDeviceN` copies exactly the requested byte count and rejects
  sizes outside either allocation. Like `CopyDeviceToDevice`, it is blocking
  and requires explicit peer-copy APIs for cross-device CUDA allocations.
- Memory pools accept only unretained legacy `TypeDevice` allocations on their
  selected device. `Put` transfers ownership and returns an error on duplicate,
  retained, freed or incompatible buffers; the caller must not use a buffer
  after `Put`. `Close` frees cached allocations but not checked-out ones.
- `Go` and `GoWithStream` schedule host callbacks. Callback errors are returned
  by the next stream synchronization. Grid and block dimensions on these APIs
  do not launch GPU threads.
- `kernels.LoadPTX` loads a CUDA driver module and launches named kernels on a
  `NativeStream`. It accepts device/managed buffer pointers and 32- or 64-bit
  scalar arguments. Parameter metadata must be available from the CUDA driver;
  unsupported parameter sizes return errors. Launch validation checks argument
  counts and sizes, not PTX types or kernel memory accesses. Launch buffers
  remain retained until the stream is synchronized; closing a module
  synchronizes streams used by its direct launches.
  See the [native kernel test](../tests/native_kernel_cuda_test.go) for a
  complete PTX launch and pinned-buffer transfer example.
- `kernels.CompileCUDA` invokes a local `nvcc` to compile source to PTX with
  explicit virtual architecture, include paths and definitions. It supports
  cancellation and returns compiler diagnostics; it does not use NVRTC.
  Windows compilation requires an MSVC developer environment. See the
  [compiler integration test](../tests/compiler_cuda_test.go).
- `kernels.NativeOps` provides native float32 vector addition, SAXPY, sum,
  2D cross-correlation and a baseline row-major matrix multiply on compute
  capability 7.0 or newer. Sum uses global atomics, so accumulation order and
  floating-point rounding are nondeterministic. The matrix and reduction
  kernels are not optimized library replacements. These operations require
  native streams and device or managed buffers; they do not fall back to the
  CPU. See the [native operations test](../tests/native_ops_cuda_test.go) and
  [reduction and convolution test](../tests/native_ops_extra_cuda_test.go).
- `SimpleVectorAddNative` and `SimpleMatrixMultiplyNative` use these native
  kernels on an explicitly selected device, with device-only allocations.
  They return host slices, synchronize before returning, and return an error
  instead of falling back to CPU execution. They create a stream and load the
  kernels on each call, so use `NativeOps` with reusable buffers and a stream
  for repeated work. The matrix operation is the baseline kernel, not cuBLAS.
  Existing `SimpleVectorAdd`, `SimpleMatrixMultiply`, `Vector` and `Matrix`
  operations remain host-based.
- `libraries.NativeBLAS` provides explicit cuBLAS-backed float32 and float64
  row-major GEMM on a native stream, with alpha/beta scaling, transpose and
  row-stride options. `SGEMMStridedBatched` and `DGEMMStridedBatched` enqueue
  uniformly shaped batches with positive element strides; overlapping input
  batches are supported, but zero-stride broadcasting is not. Output batch
  strides must cover the complete output matrix storage span. These calls
  retain their buffers until stream synchronization. They do not fall back to
  Go. Closing the handle synchronizes its stream.
- Built-in kernels execute host-side algorithms. Existing root-level graphs
  schedule host work and do not track asynchronous work nested inside a node.
  `kernels.NativeGraph` separately supports CUDA driver kernel, memcpy and
  memset nodes, dependencies and replay. It retains referenced modules and
  buffers until   closed; `Free` returns an error while a graph retains a buffer. Closing a
  graph synchronizes the streams used for its launches before releasing its
  resources. Native graph host nodes and updates are not yet exposed.
  See the [native graph test](../tests/native_graph_cuda_test.go) and
  [graph memory-node test](../tests/native_graph_memory_cuda_test.go).
- Existing `Stream` and `Event` APIs model host queues and timing. The separate
  `streams.NativeStream` and `streams.NativeEvent` APIs use CUDA streams and
  GPU events; they return an explicit error when CUDA is unavailable.
- Native async copies accept CUDA device/managed and pinned host allocations,
  not pageable Go memory. Copies, native kernel launches, native-stream cuFFT
  and cuBLAS GEMM retain their buffers until the stream is synchronized or
  closed successfully; event completion alone does not release those retentions.
  Do not read or write buffers before the associated operation completes.
  The [native stream test](../tests/native_stream_cuda_test.go) demonstrates
  cross-stream event ordering and cuFFT execution.

## Library wrappers

- cuFFT, cuRAND, cuSOLVER and cuSPARSE have selected native CUDA paths. The
  cuFFT complex and real single- and double-precision execution APIs support
  out-of-place transforms; complex transforms also support in-place execution.
  Real transforms use packed Hermitian layout and inverse transforms are
  unnormalized. Native inverse real transforms may overwrite their input.
  Real in-place FFTs are not currently supported. `CreatePlanMany` supports
  contiguous batches of one- to three-dimensional transforms, but not
  advanced embedded or strided layouts. Native
  cuFFT plans can attach to `streams.NativeStream`; their input and output
  buffers and the stream must belong to the plan's device. Changing or
  destroying a plan synchronizes its prior native stream. Without an attached
  native stream, cuFFT calls synchronize the CUDA default stream before returning.
- `CreateNativeFFTContextOnDevice`, `CreateNativeRandomGeneratorOnDevice` and
  `CreateNativeSolverContextOnDevice` require native CUDA and bind their
  respective objects to a chosen device.
  Their `Backend` methods distinguish native CUDA from Go simulation; other
  wrappers can still use fallback paths, so these checks are not a global
  strict-native policy.
- cuSOLVER simulation computes column-major float32 LU, solve, upper Cholesky,
  QR, SVD, symmetric eigenvalues and pseudoinverse results. SVD and eigenvalue
  decompositions use Gonum and compute internally in float64. Eigenvalues use
  the upper triangle, matching the native symmetric solver; eigenvalues are
  returned as complex64 with zero imaginary part and eigenvectors as
  column-major float32. Wide native SVD and pseudoinverse transpose buffers
  on the host before/after the cuSOLVER decomposition; they are not fully
  GPU-resident. Native solver context calls are serialized and bound to the
  context's device.
- `QRInfo.Tau`, `LUInfo.Pivots` and the `SVDInfo` output accessors expose
  allocations owned by their result object. Call `Destroy` on the result; do
  not free these allocations separately.
- cuSPARSE CSR and COO SpMV, sparse-dense multiplication, triangular solve, dense/sparse conversion and
  sparse matrix multiplication use
  cuSPARSE in CUDA mode and synchronize before returning.
  `SparseContext.SetStream` attaches a native stream on the same device, or
  selects the default stream with nil. Operations wait for earlier work on
  the attached stream before host-side validation, then execute and synchronize
  on that stream. These calls are blocking, not asynchronous. `Synchronize`,
  stream changes and context destruction synchronize prior work and retry
  pending cleanup; `Synchronize` keeps the current stream attached.
  A closed attached stream causes operations to fail until detached; it may
  be detached or the context destroyed after the stream has closed.
  NativeStream-owned retentions from other queued operations remain held
  until the stream or context is explicitly synchronized, the stream is
  closed, or the sparse context changes streams or is destroyed. Do not call an attached sparse
  context from a callback holding that stream's native handle.
  Sparse inputs undergo host-side index validation; COO data and duplicate
  CSR entries are canonicalized on the host before execution because
  cuSPARSE requires COO row ordering and does not guarantee duplicate-index
  results. Sparse multiplication canonicalizes both inputs to CSR on the
  host, including mixed CSR/COO inputs, before the native cuSPARSE product.
  `SpMVEx` supports both non-transposed and transposed CSR/COO multiplication;
  for transpose, x has `A.rows` elements and y has `A.cols` elements. The
  simulation does not read the previous y values when beta is zero. Native
  transpose execution may be nondeterministic.
  `SpSVEx` solves with either the original triangular matrix or its transpose;
  the triangular fill is inferred from the stored matrix before transposition.
  Dense-to-sparse accepts device or managed input on the context device and
  limits the dense element count to the 32-bit sparse index capacity. Native
  dense-to-sparse output indices are not guaranteed to be sorted.
  `SpMMDense` multiplies a float32 CSR/COO matrix by a contiguous row-major
  dense matrix and writes a contiguous row-major result. `SpMMDenseEx` also
  supports transposed inputs and row strides; each dense buffer must contain
  all padded rows, including the last. Output padding is preserved. Both
  reject output aliasing, require device or managed buffers in CUDA mode and
  synchronize before returning. `SpMMDenseBatched` applies one shared sparse matrix to
  1 to 65535 separate dense B and C matrices. Batch strides are measured in
  elements, must include complete padded matrices and may not overlap; gaps
  and output padding are preserved. Broadcasting a dense B or batching
  different sparse A matrices is not supported. Native algorithms may be
  nondeterministic.
  Sparse-sparse `SpMM` computes the product with cuSPARSE SpGEMM and adds
  the initial output using the legacy `csrgeam2` API. It canonicalizes inputs,
  prunes zero results and copies the final CSR or COO output on the host; it
  is not fully GPU-resident. The destination may alias an input and must
  have enough capacity after pruning. Native addition rejects cases where
  the sum of input nonzero counts exceeds the 32-bit index limit.
  Sparse LU currently executes on the host in both modes, does not pivot,
  and returns an error when a nonzero pivot is
  unavailable. `CreateNativeSparseContextOnDevice` creates a strict
  native-only context: the native operations listed above are supported and
  host-only operations return `ErrNativeSparseOperationUnsupported`.
  `SpMVBackend` (including transposed calls), `SpMMDenseBackend` (including batched calls), `SpMMBackend`, `SpSVBackend` (including transposed calls), `SpGEMMBackend`, `SparseToDenseBackend` and
  `DenseToSparseBackend` report operation backends. Native
  vector and sparse-dense operations reject output buffers that alias input
  or sparse matrix buffers. Native triangular solves require device or managed input
  and output buffers on the context device, including for COO matrices.
  They require explicit finite, nonzero diagonal entries and infer lower or
  upper fill from the matrix.
- cuRAND simulation generates uniform, normal, log-normal and Poisson values
  using Go's pseudorandom generator, not the vendor's exact sequences. It
  rejects quasi-random generators and Poisson lambda above 1024. `SetSeed`
  returns an error and resets the pseudorandom sequence offset. Normal and
  log-normal generation requires an even sample count.
- Native cuRAND generators can attach to `streams.NativeStream` with
  `SetStream`. Stream execution retains output buffers until synchronization;
  default-stream generation completes before returning. Changing the stream,
  reseeding or destroying the generator synchronizes its outstanding work.
- cuDNN, cuDSS, AmgX, cuTENSOR, nvJPEG and nvJPEG2000 include selected native
  paths but can also use host or external-tool fallbacks.
- JPEG 2000 encode, decode and metadata probing provide `WithBackend` variants
  that report `native-cuda` or `external-tool` on success and an empty mode on
  error. The external path runs ffmpeg and/or ffprobe. Metadata probing may
  fall back after any native probe error; encoding and decoding fall back only
  when the native path reports unsupported parameters. `EncodeJpeg2000Native`
  and `DecodeJpeg2000Native` reject fallback and return
  `ErrNVJPEG2000NativeOperationUnsupported` for unsupported native requests or
  non-native states. `CreateNativeJpeg2000EncoderOnDevice` and
  `CreateNativeJpeg2000DecoderOnDevice` create native-only states on an
  explicitly selected CUDA device. Native-only encoding rejects unsupported
  codeblock dimensions, progression orders and resolution counts instead of
  silently substituting values; native-only decoding rejects malformed crop
  and negative decode settings. Legacy parameter handling is unchanged.
  Native decoding requires every component to be unsigned 8-bit; unsupported
  component precision or signedness can use the legacy external-tool fallback.
  JPEG 2000 metadata reports the default quality-layer count from the main
  codestream header. Decomposition levels come from tile 0 for native probing
  and from the main-header default for external probing; tile overrides can
  differ. Component count and first-component bit depth come from the image
  codestream rather than ffprobe's decoded pixel format.
  `GetNativeJpeg2000ImageInfoOnDevice` probes on a selected device without
  external-tool fallback.
  External decoding scales once for `ReduceFactor`, rounding each dimension
  down to at least one pixel, then applies crop coordinates to the reduced
  image. Planar YUV buffer sizes include rounded-up chroma planes for odd
  image dimensions.
  JPEG 2000 state methods
  serialize operations and destruction; operations reject closed states and
  failed destruction can be retried. Native handles select their creation
  device, and native encoding rejects inputs from another device. Multi-GPU
  affinity has not yet been verified.
  Native encoding rejects oversized dimensions and undersized, host-only or
  unavailable input buffers. It retains input and pinned staging until the
  default stream completes, including after errors; `Synchronize` or `Destroy`
  can retry failed synchronization and cleanup. The caller must not modify the
  input while encoding is in progress. Native decoding retains a pinned
  bitstream, descriptors and output until completion, with retryable cleanup
  for undelivered output after errors.
  The local nvJPEG2000 encode/decode/crop test passes Compute Sanitizer memcheck,
  synccheck and racecheck, but initcheck reports uninitialized accesses during
  `nvjpeg2kEncode`. The same nine reports occur with a standalone direct C API
  encoder and initialized device input; their cause is unverified.
  A shared-state encode/decode concurrency test passed memcheck and synccheck;
  racecheck timed out after reporting an internal launch-tracking error. It
  passed racecheck with forced blocking launches, which changes concurrency.
- cuDSS CSR analysis, factorization and refactorization validate host-read
  row offsets and column indices, rejecting out-of-range and duplicate entries.
  Symmetric CSR may contain upper, lower or mixed entries; for paired entries
  the lower value takes precedence, matching simulation. Analysis reads the
  indices to select a native view. Mixed layouts that cannot use a single
  original triangle allocate a normalized lower CSR structure and gather
  matrix values on the GPU at analysis and each factorization. This adds
  host index processing, device storage, a stream synchronization and an
  sm_70 PTX requirement for those layouts.
  Native handles and CSR descriptors are bound to their CUDA device; native
  matrices and solve buffers must use device or managed memory on that device.
  `CreateNativeDSSHandleOnDevice` rejects host fallbacks and unsupported
  non-default configuration; it accepts CSR LU/general and Cholesky/SPD.
  Its zero-valued ordering and pivot fields use cuDSS defaults, not guarantees
  of no ordering or pivoting. `Backend` reports the handle backend, not every
  operation of a non-strict handle; `SolveBackend` reports the solver used for
  the currently factored matrix. Native synchronous solve still performs host-side
  validation, conversion and diagnostics. Operations and destruction on the
  same handle are serialized.
  Factorization, refactorization and solve require the same CSR offsets,
  column order and symmetry as the last successful analysis. Reanalysis
  invalidates prior factors. Values may be initialized after matrix creation,
  but must be ready before analysis. Update values only before analysis,
  factorization or refactorization; native float32 copies refresh at each phase.
  Destroying a matrix does not free its caller-owned value buffer.
  Callers must not concurrently use a matrix from multiple handles or modify
  its buffers while cuDSS uses them. `SolveAsync` on strict-native handles
  accepts exact-size column-major float64 device or managed right-hand sides
  and output. `SolveAsyncFloat32` accepts float32 buffers and converts on the
  device through two temporary float64 buffers, using PTX targeting sm_70.
  `AnalyzeAsync`, `FactorAsync` and `RefactorAsync` extend the strict-native
  lifecycle to stream-ordered symbolic analysis and factorization. Pending
  phases are synchronized before later handle operations and expose cuDSS
  device status through `Synchronize` or the operation that drains pending work.
  Both return no diagnostics and do not revalidate the CSR contents. Setup,
  allocation and module loading can block. Concurrent submissions to the same
  stream must be externally serialized while `SolveAsyncFloat32` is enqueueing.
  Both order the default-stream cuDSS solve with the supplied stream
  using events, which may delay unrelated default-stream work. The handle
  retains the stream, buffers and temporary resources until synchronization,
  a later handle operation or destruction; synchronize even after a submission error.
  Native analysis, factorization and synchronous solves check cuDSS device
  status. Asynchronous solve status is checked by the handle's `Synchronize`
  or a later operation that synchronizes pending work, not by synchronizing the
  stream alone. A nonzero
  status returns `DSSDeviceExecutionError` and invalidates factors; correct
  the matrix or other cause and call `Factor` again. For SPD factorization a
  positive code is a 1-based index in the reordered matrix. cuDSS does not
  necessarily report every numerical accuracy issue through this status.
  Broader asynchronous support remains incomplete.
  By default native CSR factorization computes the determinant with sparse
  host-side elimination and retains sparse diagnostics instead of
  unconditionally allocating a dense matrix; elimination fill-in can still
  grow substantially for some sparsity patterns. Set
  `DSSConfig.SkipDeterminant` to avoid determinant elimination. Simulation and
  host fallback still use dense storage.
  When disabled, `GetDeterminant` returns `ErrDSSDeterminantUnavailable` and
  `DSSSolutionInfo.Determinant` is NaN. Index validation, float32 conversion
  and diagnostics still require host transfers and storage.
  Strict-native handles may additionally set `SkipDiagnostics` together with
  `SkipDeterminant` for native float64 matrix values. Factorization and
  refactorization then avoid host copies of matrix values for diagnostics;
  CSR index validation still transfers indices to the host. This mode rejects
  float32 matrix values and synchronous `Solve` and `SolveMultiple`; use
  `SolveAsync` or `SolveAsyncFloat32` with separate right-hand-side and output
  buffers instead.
  On Windows CUDA 13.2 with cuDSS 0.7, Compute Sanitizer racecheck reports
  hazards inside cuDSS factorization for a 16,384-row SPD tridiagonal matrix;
  a standalone direct cuDSS C API factorization reports hazards in both default
  and deterministic modes. The cause is unverified. The test passes numerical checks, memcheck,
  initcheck and synccheck, but is excluded from the focused racecheck gate.
  Racecheck also reports hazards in cuDSS factorization for the three-row and
  300-row normalized mixed-layout tests. A direct cuDSS C API factorization of
  the normalized three-row matrix also reports a hazard; its cause is unverified.
  These tests are excluded from racecheck, while the isolated value-gather kernel
  passes it.
  `Solve` reports the maximum
  infinity-norm residual, normwise backward error and componentwise backward
  error calculated from the returned (possibly float32-rounded) solution.
  `SolveMultiple` reports these separately for each right-hand side.
  Unmeasured `Error`, `PivotGrowth` and `ConditionNumber` values are NaN;
  `Iterations` is -1 and `InertiaAvailable` is false when unavailable.
  `GetInertia` returns `ErrDSSInertiaUnavailable` rather than fabricated
  inertia, and the refinement configuration is not applied by this wrapper.
  These paths are not yet suitable for scalable or production-verified sparse
  solves.
- Native nvJPEG decoding binds each decoder to its creation device and
  serializes its operations. Supported native decodes use pinned bitstream
  storage and synchronize the default stream before returning; output is
  allocated on the decoder's device. Failed synchronization retains internal
  buffers for retry by `JpegDecoderState.Synchronize` or `Destroy`.
  The constructor selects the native decoder backend; the per-call
  `JpegDecodeParams.Backend` field is not currently applied.
  Crop, scale and unsupported output formats may still use the host fallback;
  `DecodeJpegWithBackend` reports the implementation used on success and an
  empty mode on error. It does not prevent fallback. `DecodeJpegNative` instead
  rejects requests that cannot use the native path.
  Native nvJPEG encoders bind to their creation device and serialize encoding,
  quality changes and destruction. RGB/BGR inputs must be sufficiently large
  device or managed allocations on that device. Input and pinned bitstream
  staging are retained until synchronization; `Synchronize` retries cleanup
  after failure. Once `Destroy` starts, encoding and quality changes are
  rejected; `Synchronize` and `Destroy` can be retried. Grayscale and other
  unsupported formats can fall back to Go;
  `EncodeJpegWithBackend` reports the implementation used and
  `EncodeJpegNative` rejects fallback and supports nonzero restart intervals
  only with the hardware encoder when the installed nvJPEG/GPU combination
  supports it. Both legacy and native-only calls apply the interval on that
  encoder; non-native/fallback encoders return an explicit unsupported error
  rather than silently ignoring a nonzero interval. Native-only encoding
  applies optimized Huffman when requested; legacy encoding continues to
  ignore that option.
  nvJPEG2000 uses separate lifetime handling described above. A native nvJPEG
  backend can itself use hybrid
  CPU/GPU processing; native-only means no Go fallback, not GPU-only execution.
  On the tested Windows CUDA 13.2 setup, Compute Sanitizer initcheck reports
  uninitialized reads in nvJPEG's internal `rgba2rgb` kernel and grayscale
  copy; their cause is not established, and nvJPEG initcheck validation
  remains outstanding for decode. An RGB/BGR encoder test passed memcheck,
  initcheck and synccheck but racecheck reported six warnings in nvJPEG's
  internal `ACKernel`. A standalone direct nvJPEG C API encode reproduced
  the same warning pattern; its cause is not established.
- cuDNN 4D and N-dimensional tensor and filter descriptor dimensions must
  be positive and fit 32-bit values; tensor strides must fit signed 32-bit
  values. Failed native setters do not update Go-side descriptor metadata.
  The float32 activation
  simulation honors positive input and output strides and preserves padding;
  unsupported activation modes, including Swish, return an error in simulation.
  The float32 convolution simulation supports packed NCHW/NHWC tensors and
  packed NCHW filters, and distinguishes convolution from cross-correlation.
  Invalid convolution configuration or output dimensions return errors.
  Float32 pooling simulation supports positive 4D strides, propagates NaNs,
  excludes padding from maxima, and requires padding smaller than the window
  and matching output dimensions. Float32 batch-normalization inference
  simulation supports positive 4D input, output and parameter strides for
  spatial and per-activation modes and validates their dimensions. Other
  cuDNN host operations should not be assumed to support arbitrary strided
  layouts.
  `CreateNativeDNNHandleOnDevice` requires native cuDNN and
  binds the handle to a selected device; `Backend` reports its mode. Native
  execution accepts device or managed buffers on that device, validates
  storage extents and requires native descriptors with positive strides.
  Vectorized descriptor layouts without explicit strides are not supported
  by these execution paths. In-place activation requires matching dimensions
  and strides. Native activation is tested with float32, float64, float16
  and bfloat16; bfloat16 requires supported hardware and cuDNN. Mixed
  double/non-double scaling types are rejected, and the public alpha and beta
  arguments are float32 even for double-precision tensors.
  `DNNHandle.SetStream` attaches a native stream or selects the default with
  nil. Operations synchronize before returning; `Synchronize`, stream changes
  and destruction also retry pending cleanup. Buffers, workspaces and
  descriptors remain retained if synchronization fails, and descriptor
  mutation or destruction returns `ErrDNNDescriptorInUse` while retained.
  NativeStream-owned retentions remain held until the stream or handle is
  explicitly synchronized, the stream is closed, or the handle changes
  streams or is destroyed. A closed attached stream rejects new operations
  until detached. Do not call a handle from a callback holding its stream.
- CUTLASS-named native linear algebra paths use cuBLAS, not CUTLASS kernels.
  Other parameter combinations may fall back to Go.
- The CUDA Math API uses Go execution. The CUDA-tagged Thrust-style context
  uses CUDA runtime copies and zero-fill where applicable, but its sorting,
  reduction, transform, scan, selection and set algorithms execute in Go.
  Nonzero fills and generated sequences are prepared on the host. A
  `PolicyDevice` or `PolicyCuda` selection and a native context do not guarantee
  a Thrust GPU kernel. `PolicyCudaStrict` never falls back to the host and
  supports device-to-device copy, float32 fill, zero/one/sequence generation,
  add/subtract/multiply/divide binary transforms, equality-based find/count,
  identity/negate/square/abs/index unary transforms, stable float32
  adjacent-unique, baseline sort, stable finite-key sort-by-key, inclusive
  and seeded exclusive scans,
  reduction, min/max element selection, and stable predicate-based copy-if and
  partition for nonzero, positive, negative, `index_even`, even and odd
  predicates, plus stable merge, set union and distinct set intersection for
  finite sorted float32 inputs.
  Reduction and scalar/count results are transferred for the existing
  host-returning API; their data operations themselves are native.
  These algorithms use native GPU kernels;
  result indices/counts are transferred to
  the host because the legacy methods return them. Other legacy Thrust
  algorithms should use the separate `NativeThrustContext` for strict GPU
  execution. Zero fills of CUDA-backed
  allocations synchronize the default CUDA stream before returning; host and
  pinned allocations are filled on the host.
- `CreateNativeThrustContextOnDevice` provides a separate native-only float64
  `TransformAddFloat64`, `TransformSubtractFloat64`, `TransformMultiplyFloat64`
  and `TransformDivideFloat64` family, `TransformScaleFloat64`,
  `TransformAffineFloat64`, `TransformClampFloat64`, `TransformAbsFloat64` and
  `TransformNegateFloat64`, plus float64 `FillFloat64`, `SequenceFloat64` and
  `SumFloat64`, `CountEqualFloat64` and `FindFirstFloat64`,
  `ArgMinFloat64`, `ArgMaxFloat64`, `MinElementFloat64` and `MaxElementFloat64`,
  `InclusiveScanFloat64`, `ExclusiveScanFloat64`, `SelectEqualFloat64`,
  `PartitionEqualFloat64`, `UniqueFloat64`, `SortFloat64` and
  `TransformSAXPYFloat64`; float32
  `TransformAdd`, `TransformSubtract`, `TransformMultiply`, `TransformDivide`, `TransformScale`, `TransformAffine`, `TransformClamp`,
  `TransformAbs`, `TransformNegate`,
  `TransformSAXPY`, `Fill`, `Sequence`, `Sum`, `CountEqual`, `FindFirst`,
  `ArgMin`, `ArgMax`, `MinElement`, `MaxElement`, `SelectEqual`,
  `PartitionEqual`, `Unique`, `InclusiveScan`, `ExclusiveScan`, `Merge` and `Sort` subset using GoCUDA GPU kernels,
  not NVIDIA Thrust.
  `Unique` and `UniqueFloat64` are stable and use IEEE equality: signed zeros
  compare equal, while each NaN is retained.
  It does not fall back to Go, accepts device or managed buffers on the chosen
  device, and enqueues work on a native stream. Synchronize before reading
  results; sum uses a shared-memory block reduction and nondeterministic
  atomic accumulation of float32 block totals using a compare-and-swap loop
  that preserves subnormals.
  The float64 transforms use round-to-nearest arithmetic, validate eight-byte
  element capacity and permit in-place output.
  Float64 fill preserves the supplied bit pattern; sequence computes
  `fma(float64(i), step, start)`. Float64 sign transforms change only the sign
  bit and preserve NaN payloads and all other bits. Scalar multiplication uses
  round-to-nearest arithmetic; affine transformation uses fused multiply-add.
  Clamp bounds must be ordered and non-NaN; NaN inputs and values at the bounds
  retain their original bit patterns.
  Float64 SAXPY updates `y[i] = fma(alpha, x[i], y[i])` in place.
  Float64 sum uses a block reduction with atomic accumulation; result rounding
  depends on block scheduling. The output must not alias the input.
  Float64 matching uses IEEE equality (NaNs do not match; signed zeros do) and
  writes its count or first-match index to a device uint32.
  Float64 selection and partition use the same equality, preserve input order,
  write a device uint32 count and require distinct input, output, count and
  scratch buffers. Their scratch buffers hold uint32 flags; output beyond the
  selected or partitioned range is unchanged.
  Float64 extrema ignore NaNs when a numeric value is present, select index zero
  for all-NaN input, and treat signed zeros as equal. Extrema use distinct
  eight-byte aligned scratch; element variants preserve the selected input bits.
  Float64 scans use one shared-memory block through 1,024 elements, hierarchical
  block offsets through 1,048,576 elements, and a multi-pass path for larger
  inputs; accumulation order can differ from serial arithmetic.
  SAXPY updates `y` with a fused float32 multiply-add and permits `x` and `y`
  to be the same buffer.
  Division uses round-to-nearest float32 arithmetic, including IEEE NaNs,
  infinities, signed zeros and subnormals.
  Scalar multiplication uses round-to-nearest float32 arithmetic and permits
  in-place output.
  The affine transform computes `fma(input, factor, offset)` in float32 and
  permits in-place output.
  Clamp rejects unordered or NaN bounds; input NaNs and values equal to a
  bound retain their original bits, including signed zeros.
  Fill preserves the supplied float32 bit pattern; sequence rounds the index
  to float32 before a fused `index*step+start`.
  Count and find write a uint32 result on the device; find returns the input
  length when no element matches. Equality treats signed zeros as equal and
  never matches NaNs.
  Float32 and float64 ArgMin and ArgMax write the first matching index to a
  device uint32 and use an eight-byte aligned, distinct scratch allocation.
  They ignore NaNs if a number is present, return zero for all-NaN input and
  treat signed zeros as equal. Their semantics differ from the legacy
  host-backed min/max methods. MinElement and MaxElement also write the original
  value bits to a distinct device output, preserving the selected zero sign or
  NaN payload.
  Selection and partition preserve the input order within each group, write a
  device uint32 matching count, and require distinct input, output, count and
  two scratch buffers. Their prefix scan uses hierarchical blocks through
  1,048,576 elements and O(n log n) multi-pass scans for larger inputs.
  `SetUnionUint32`, `SetSymmetricDifferenceUint32`, `SetIntersectionUint32`
  and `SetDifferenceUint32` operate on nonempty sorted uint32 multisets,
  with duplicate multiplicities and a device result count.
  Sorting is a caller precondition; these baseline kernels use caller scratch
  and the same flag-scan strategy as selection.
  Intersection and difference do O(n log(n+m)) work; union and symmetric
  difference use an additional merged buffer and O((n+m) log(n+m)) work.
  The inputs may alias each other, but not output, scratch or count.
  Scan uses distinct caller-provided scratch and a parallel accumulation order.
  Up to 1,024 elements use one shared-memory block, and up to 1,048,576 use
  a hierarchical block scan. Larger scans perform O(n log n) work across
  multiple launches. Floating-point accumulation order varies by size.
  Sort is an unstable O(n log^2 n) bitonic baseline requiring scratch rounded
  up to a power of two. Float32 and float64 sorts place -0 before +0 and NaNs
  after numbers; NaN sign and payload determine their order. Input and output
  may alias, but scratch must be distinct. Synchronize even after a launch
  error before reusing buffers. Close the context before closing streams.
- The native-only cuTENSOR handle supports packed row-major and column-major
  descriptors, including mixed layouts. `CreateNativeStridedCuTensorDescriptor`
  also supports non-overlapping positive strides in elements, including padding,
  for cuTENSOR operations; buffers must cover the full addressed storage span.
  Such descriptors require a native-only handle. The legacy handle retains its
  column-major-only native dispatch; other layouts use Go fallbacks.
  `TensorContractionWithBackend`, `ExecuteContractionPlanWithBackend`,
  `TensorReduceWithBackend`, `TensorPermuteWithBackend`,
  `TensorElementwiseAddWithBackend`, `TensorElementwiseMulWithBackend` and
  `TensorCopyWithBackend` report the backend used by successful synchronous
  execution, including legacy fallbacks.
  Native L2 reduction reports native CUDA even though it uses cuBLAS.
  On error it reports no backend; native work may still have been submitted.
  The native-only handle supports partial and full reductions for sum, min,
  max, mean, L1 norm and infinity norm. Full and partial float32/float64 L2
  reductions use cuBLAS `nrm2` on packed or strided input. Vector lengths, strides, group
  counts and output counts are limited to 2^31-1. Partial L2 launches one norm
  per input slice and may require temporary storage and a second reduction per
  output; strided output is updated element by element. This baseline may be
  slow for large outputs. The legacy
  handle uses Go for mean, norms and full reductions. Parallel native reductions
  can differ from Go in floating-point rounding.
  Native handles are bound to their creation device and dispatch checks buffer
  device, size, memory type and alignment. Synchronous native operations serialize
  per handle and complete on the CUDA default stream before returning; callers
  must separately order earlier work on nonblocking streams. The native-only
  `TensorPermuteAsync`, `TensorCopyAsync`, `TensorElementwiseAddAsync`,
  `TensorElementwiseMulAsync`, `TensorReduceAsync`, `TensorContractionAsync` and
  `ExecuteContractionPlanAsync` submit a
  permutation, equal-shape copy/layout conversion, elementwise operation or
  supported reduction or contraction to a caller-supplied same-device
  native stream. Async reductions support sum, min, max, mean, L1, L2 and infinity
  norm. L2 allocates temporary storage and creates a cuBLAS handle on each call,
  so host-side setup can block even though work is submitted to the stream.
  `TensorContractionAsync` creates a temporary plan for each call and its setup
  can also block; use `ExecuteContractionPlanAsync` to reuse a plan.
  They retain their stream, buffers and temporary resources until
  `CuTensorHandle.Synchronize`, a later operation on the handle, or `Destroy`
  drains the work. Destroying a contraction plan also drains its owner's
  pending work before releasing the plan. Only one async operation can be pending per handle: a later
  handle operation waits for the previous one. Synchronize even after a launch
  error, and do not access or modify buffers before completion. Synchronizing
  the stream alone does not release the handle's retentions; stream `Close`
  returns `ErrNativeStreamInUse` until the handle drains them. Other cuTENSOR
  operations do not yet offer this async interface. Async copy rejects reshape
  and in-place copies. Native operation
  outputs cannot alias inputs; the legacy handle falls back for such cases,
  while the native-only handle returns `ErrCuTensorUnsupported`. Buffers and temporary
  resources remain retained if synchronization or cleanup fails. Retry with
  `CuTensorHandle.Synchronize` or `Destroy` before releasing them. Concurrent
  GPU work on separate handles has been tested for selected reductions and
  float32 planned and temporary-plan contractions on one
  GPU; multi-GPU behavior requires further validation.
  `CreateNativeCuTensorHandleOnDevice` rejects fallback operations with
  `ErrCuTensorUnsupported` and accepts only the default contraction algorithm;
  the legacy handle may fall back and currently uses the native default
  algorithm regardless of the requested algorithm. Contractions require unique
  nonnegative mode labels, matching extents for shared modes, and each
  input-only mode to be shared by both inputs. Contraction plans may only be
  executed by their owning handle.
  Tensor copy converts layouts in logical row-major order. The native-only
  handle supports equal-shape copies between distinct supported device buffers;
  reshaping and in-place copies return `ErrCuTensorUnsupported`. The legacy
  handle uses Go for copies. Input and output types must match.

The readiness matrix is library-wide and does not provide per-operation backend
selection. Apart from explicitly documented native-only APIs, production
validation and a library-wide strict-native policy remain outstanding; inspect
the operation implementation before relying on GPU execution or measuring its
performance.

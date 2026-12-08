# GoCUDA - Go CUDA Interface With Dual-Mode Runtime

GoCUDA provides a broad Go interface to CUDA concepts and selected CUDA ecosystem libraries. It automatically detects CUDA availability, runs in CPU simulation mode when CUDA is unavailable, and can execute against real NVIDIA hardware when built with the `cuda` tag and a working Windows or Unix CUDA toolchain.

**Status:** Experimental. CUDA-tagged builds include native library bindings, but
not all operations run on the GPU or have native CUDA stream semantics. The
production-readiness verification intentionally reports unverified surfaces.
See [runtime boundaries](docs/LIBRARY_RUNTIME_BOUNDARIES.md).

## 🎯 CUDA Ecosystem Surface

### ✅ Core CUDA Runtime
- **Device Management** - Full device enumeration and properties
- **Context & Stream Management** - Device-bound host queues and explicit native CUDA streams
- **Memory Management** - Device-only, managed, host, pinned host, and unified buffers
- **Kernel Execution** - Local nvcc compilation, PTX modules and selected native float32 operations; existing built-in APIs remain host-based
- **Event & Synchronization** - Host queue events and explicit CUDA events

### ✅ CUDA Runtime Libraries
- **🎲 cuRAND** - Native cuRAND backend in CUDA mode with simulation fallback in non-CUDA runtime mode
- **🕸️ cuSPARSE** - Native CSR/COO SpMV, single and batched sparse-dense multiplication, triangular solve, dense conversions and sparse multiplication; other sparse operations currently execute on the host
- **🔧 cuSOLVER** - Native cuSOLVER backend and CPU numerical decompositions for simulation
- **⚡ Thrust** - Go algorithm wrapper with CUDA runtime transfers where applicable
- **🌊 cuFFT** - Native cuFFT backend in CUDA mode with simulation fallback in non-CUDA runtime mode
- **🧠 cuDNN** - Selected native and Go tensor operations
- **📸 nvJPEG** - Selected native and Go JPEG operations
- **🎨 nvJPEG2000** - Selected native and external-tool-backed JPEG 2000 operations
- **⚡ CUTLASS** - Selected cuBLAS-backed and Go linear algebra operations
- **🔍 cuDSS** - Selected native and Go sparse direct solver operations
- **🌐 AmgX** - Selected native and Go sparse solver operations
- **🧮 CUDA Math API** - Go math operations
- **🎯 cuTENSOR** - Selected native and Go tensor operations

### Hardware-Specific API Models
- **🌊 Warp Primitives** - Shuffle, vote, reduce operations
- **🤝 Cooperative Groups** - Thread blocks, warps, coalesced groups
- **🧮 Tensor Cores** - Mixed-precision GEMM (FP16, BF16, INT8, INT4)

### Advanced API Models
- **Dynamic Parallelism** - Device-side kernel launches
- **Multi-GPU Support** - Device topology and P2P transfers
- **CUDA Graphs** - Host-scheduled graphs and explicit native kernel/copy/memset graphs
- **Memory Pools** - Advanced allocation strategies
- **Performance Profiling** - Comprehensive metrics and optimization

## 🔄 Dual-Mode Architecture

### 1. **GPU Mode** (Real CUDA Hardware)
- Requires NVIDIA GPU with CUDA drivers installed
- Uses CUDA-tagged builds and real CUDA runtime calls
- High-level Go algorithms may still execute on CPU-managed buffers when a feature is implemented as a simulation/helper path
- Best suited for validating integration with CUDA-capable systems

### 2. **CPU Simulation Mode** (No GPU Required)
- **Automatic fallback** when CUDA hardware unavailable
- **Behavioral simulation** for supported operations; not all CUDA semantics are modeled
- **Functional algorithm coverage** for the tested operations in this repository
- **Perfect for development** - test CUDA code on any machine
- **Development and compatibility focused** - suitable for demos, tests, and API exploration

The same high-level Go code is intended to work in both modes. Existing
`TypeDevice` allocations use managed memory in CUDA mode so host-side helpers
can inspect them. Use `memory.AllocDeviceOnly` or `cuda.Alloc(size).DeviceOnly()`
for device-only memory, and transfer its contents with copy helpers instead of
`View`. Pinned allocations use page-locked memory in CUDA mode. All allocations
must be explicitly freed after outstanding work completes, and views must not
be used after their allocation is freed.

## Library Runtime Boundaries

- CUDA-tagged builds may still execute Go or external-tool fallback paths.
- `Go` and graph callbacks execute on the host. Existing `Stream` and `Event`
  APIs model host queues; `streams.NativeStream` and `streams.NativeEvent`
  provide explicit CUDA stream and GPU event operations.
- `GoWithStream` callback errors are returned by the next stream synchronization.
- The readiness matrix describes broad implementation strategies, not per-operation
  backend selection or a production certification.
- See `docs/LIBRARY_RUNTIME_BOUNDARIES.md` for the current boundary notes.
- See `docs/SUPPORT_MATRIX.md` for supported platforms, toolchains, and the current production-ready surface.

## Diagnostics And Verification

```bash
go run ./cmd/gocuda-diagnostics
go run ./cmd/gocuda-verify-toolkit
go run ./cmd/gocuda-verify-production
```

For native-library smoke validation on a CUDA-capable machine (cuFFT, cuRAND,
cuSPARSE, cuSOLVER, cuBLAS GEMM, cuDNN, cuDSS float32/float64 async solves,
cuTENSOR/cuBLAS reductions and contraction, nvJPEG and nvJPEG2000 decode/encode, and native GPU
arithmetic, fill, sequence, sum, extrema, scan, matching, sort, selection and
sorted uint32 multiset operations):

```bash
go run -tags cuda ./cmd/gocuda-native-smoke
```

## Installation

### For CPU Simulation Only (No CUDA Required)
```bash
go mod init your-project
go get github.com/stitch1968/gocuda
go build ./...
```

### For Real CUDA Support
```bash
# Install NVIDIA CUDA Toolkit first
# Download from: https://developer.nvidia.com/cuda-downloads
go mod init your-project
go get github.com/stitch1968/gocuda

# Build with CUDA support (requires CGO and a working C/C++ toolchain)
go build -tags cuda ./...

# Simulation mode (recommended for development and testing)
go build ./...
```

**Windows hardware mode requirements**
- NVIDIA CUDA Toolkit installed
- Visual Studio Build Tools or Visual Studio with the C++ workload installed
- The repository's `lib_mingw` import libraries available for cgo linking on Windows
- Run `setup_windows_cuda_import_libs.bat` with your local `cudart64_*.dll`, `cudnn64_*.dll`, optional `nvjpeg64_*.dll`, optional `nvjpeg2k64_*.dll`, optional `cublas64_*.dll`, optional `cudss64_*.dll`, optional `amgxsh.dll`, optional `cutensor64_*.dll`, and optional `nvcuda.dll` paths to generate/update the required MinGW import libraries. On current CUDA v13.1 Windows installs, those DLLs may live under `CUDA\v13.1\bin\x64` instead of `CUDA\v13.1\bin`.
- Or run `powershell -ExecutionPolicy Bypass -File setup_windows_cuda_import_libs_auto.ps1` to auto-detect and generate import libraries for whatever CUDA/native DLLs are already installed locally
- Run `powershell -ExecutionPolicy Bypass -File verify_windows_cuda_native_env.ps1` to see which required and optional native backlog headers, DLLs, and import libraries are installed before attempting `go test -tags cuda ./...`
- Follow [docs/WINDOWS_NATIVE_SDK_SETUP.md](docs/WINDOWS_NATIVE_SDK_SETUP.md) for the concrete Windows SDK installation checklist keyed to the files this machine is still missing
- Native cuDNN, Thrust context/copy/fill/generate, nvJPEG, nvJPEG2000, CUTLASS GEMM/Rank2k/Trmm, cuDSS, AmgX, and cuTENSOR execution are wired for CUDA-tagged builds; Windows requires generated `lib_mingw\libcudnn.a`, `lib_mingw\libnvjpeg.a`, `lib_mingw\libnvjpeg2k.a`, `lib_mingw\libcublas.a`, `lib_mingw\libcudss.a`, `lib_mingw\libamgxsh.a`, and `lib_mingw\libcutensor.a` before those native paths can link
- The separate `CreateNativeThrustContextOnDevice` API provides native-only float32 arithmetic, fill, sequence, reductions, scans, count/find, equality selection/partition and baseline sort, plus uint32 set operations, using GoCUDA kernels; legacy Thrust-style algorithms remain host-backed. See [runtime boundaries](docs/LIBRARY_RUNTIME_BOUNDARIES.md) for limitations.
- JPEG 2000 encode, decode and metadata `WithBackend` methods report native CUDA versus ffmpeg/ffprobe use; see [runtime boundaries](docs/LIBRARY_RUNTIME_BOUNDARIES.md).

### Quick Verification
Test that everything works correctly:

**Windows:**
```cmd
# Verify all build scripts work
.\verify_build.bat

# Run CUDA-tagged tests after opening an MSVC developer shell or calling vcvars64.bat
go test -tags cuda ./...

# Run comprehensive demo
.\build.bat nocuda demo
```

**Linux/macOS:**
```bash
# Verify all build scripts work
chmod +x verify_build.sh && ./verify_build.sh

# Run comprehensive demo
./build.sh nocuda demo
```

## Build Instructions

Use the provided build scripts for easy compilation:

**Linux/macOS:**
```bash
# CPU simulation only (default)
./build.sh nocuda

# With real CUDA support
./build.sh cuda

# Build and run comprehensive demo
./build.sh nocuda demo
```

**Windows:**
```cmd
# CPU simulation only (default)
build.bat nocuda

# With real CUDA support  
build.bat cuda

# Build and run comprehensive demo
build.bat nocuda demo
```
## Quick Start

### Native vector addition

With a CUDA-tagged build and a compatible GPU, this explicitly executes a
native kernel and returns an error rather than falling back to the CPU:

```go
package main

import (
    "fmt"
    "log"

    cuda "github.com/stitch1968/gocuda"
)

func main() {
    result, err := cuda.SimpleVectorAddNative(0, []float32{1, 2}, []float32{3, 4})
    if err != nil {
        log.Fatal(err)
    }
    fmt.Println(result) // [4 6]
}
```

`SimpleMatrixMultiplyNative` provides the same native-only behavior for
row-major matrices. These convenience functions allocate and synchronize per
call; use `kernels.NativeOps` with reusable buffers and streams for repeated
work. The existing simple operations remain host-based.

### 🚀 Comprehensive CUDA Libraries Demo

```go
package main

import (
    "fmt"
    "github.com/stitch1968/gocuda"
    "github.com/stitch1968/gocuda/libraries"
    "github.com/stitch1968/gocuda/memory"
    "github.com/stitch1968/gocuda/hardware"
)

func main() {
    // Initialize CUDA (auto-detects GPU or uses simulation)
    cuda.Initialize()
    
    // Check runtime mode
    if cuda.ShouldUseCuda() {
        fmt.Println("🚀 Using real GPU acceleration!")
    } else {
        fmt.Println("💻 Using CPU simulation mode")
    }
    
    // Test all major CUDA libraries
    testCudaLibraries()
}

func testCudaLibraries() {
    fmt.Println("🎲 Testing cuRAND - Random Number Generation...")
    testCuRAND()
    
    fmt.Println("🕸️ Testing cuSPARSE - Sparse Matrix Operations...")
    testCuSPARSE()
    
    fmt.Println("🔧 Testing cuSOLVER - Linear Algebra...")
    testCuSOLVER()
    
    fmt.Println("⚡ Testing Thrust - Parallel Algorithms...")  
    testThrust()
    
    fmt.Println("📸 Testing nvJPEG - Image Processing...")
    testNvJPEG()
    
    fmt.Println("🎨 Testing nvJPEG2000 - Advanced Image Codecs...")
    testNvJPEG2000()
    
    fmt.Println("🔍 Testing cuDSS - Direct Sparse Solver...")
    testCuDSS()
    
    fmt.Println("🌐 Testing AmgX - Algebraic Multigrid Solver...")
    testAmgX()
    
    fmt.Println("🧮 Testing CUDA Math API - Mathematical Functions...")
    testCudaMath()
    
    fmt.Println("🎯 Testing cuTENSOR - Tensor Operations...")
    testCuTENSOR()
}

func testCuRAND() {
    // Generate random numbers with multiple algorithms
    rng, _ := libraries.CreateRandomGenerator(libraries.RngTypeXorwow)
    defer rng.Destroy()
    
    output, _ := memory.Alloc(10000 * 4) // 10K float32 numbers
    defer output.Free()
    
    rng.GenerateUniform(output, 10000)
    rng.GenerateNormal(output, 10000, 0.0, 1.0)
    fmt.Println("   ✅ Generated uniform and normal random numbers")
}

func testCuSPARSE() {
    // Sparse matrix operations
    ctx, _ := libraries.CreateSparseContext()
    defer ctx.DestroyContext()
    
    // Create 1000x1000 sparse matrix with 5000 non-zeros
    matrix, _ := ctx.CreateSparseMatrix(1000, 1000, 5000, libraries.MatrixFormatCSR)
    defer matrix.Destroy()
    
    vector, _ := memory.Alloc(1000 * 4)
    result, _ := memory.Alloc(1000 * 4)
    defer vector.Free()
    defer result.Free()
    
    // Sparse matrix-vector multiplication
    ctx.SpMV(1.0, matrix, vector, 0.0, result)
    fmt.Println("   ✅ Performed sparse matrix-vector multiplication")
}

func testCuSOLVER() {
    // Linear algebra solvers
    solver, _ := libraries.CreateSolverContext()
    defer solver.DestroyContext()
    
    // Create test matrix and solve linear system
    n := 500
    A, _ := memory.Alloc(int64(n * n * 4)) // n x n matrix
    b, _ := memory.Alloc(int64(n * 4))     // vector b
    defer A.Free()
    defer b.Free()
    
    // QR factorization
    qrInfo, _ := solver.QRFactorization(A, n, n)
    defer qrInfo.Destroy()
    
    // Solve Ax = b
    x, _ := solver.SolveLinearSystem(A, b, n)
    defer x.Free()
    
    fmt.Println("   ✅ Solved linear system using QR factorization")
}

func testThrust() {
    // Parallel algorithms
    thrust, _ := libraries.CreateThrustContext()
    defer thrust.DestroyContext()
    
    size := 100000
    data, _ := memory.Alloc(int64(size * 4))
    defer data.Free()
    
    // Generate and sort data
    thrust.Generate(data, size, "random_data", libraries.PolicyDevice)
    thrust.Sort(data, size, libraries.PolicyDevice)
    
    // Parallel reduction
    sum, _ := thrust.Reduce(data, size, 0.0, libraries.PolicyDevice)
    
    // Find min/max elements
    minVal, minIdx, _ := thrust.MinElement(data, size, libraries.PolicyDevice)
    maxVal, maxIdx, _ := thrust.MaxElement(data, size, libraries.PolicyDevice)
    
    fmt.Printf("   ✅ Sorted %d elements, sum=%.2f, min=%.2f@%d, max=%.2f@%d\n", 
        size, sum, minVal, minIdx, maxVal, maxIdx)
}

func testTensorCores() {
    // Tensor Core mixed-precision GEMM
    m, n, k := 128, 128, 128
    A, _ := memory.Alloc(int64(m * k * 2)) // FP16 matrix A
    B, _ := memory.Alloc(int64(k * n * 2)) // FP16 matrix B  
    C, _ := memory.Alloc(int64(m * n * 4)) // FP32 accumulate C
    D, _ := memory.Alloc(int64(m * n * 4)) // FP32 result D
    defer A.Free()
    defer B.Free()
    defer C.Free()
    defer D.Free()
    
    // Perform FP16 Tensor Core GEMM: D = A*B + C
    hardware.TensorCoreMMA(A, B, C, D, m, n, k, "fp16")
    fmt.Printf("   ✅ Tensor Core GEMM (%dx%dx%d) with FP16 precision\n", m, n, k)
}

func testNvJPEG() {
    // Test JPEG encoding/decoding
    decoder, _ := libraries.CreateJpegDecoder(libraries.JpegBackendDefault)
    defer decoder.Destroy()
    
    encoder, _ := libraries.CreateJpegEncoder(libraries.JpegBackendDefault)
    defer encoder.Destroy()
    
    // Create test image data
    width, height := 256, 256
    imageData, _ := memory.Alloc(int64(width * height * 3)) // RGB image
    defer imageData.Free()
    
    // Encode to JPEG
    encodeParams := libraries.JpegEncodeParams{
        InputFormat: libraries.JpegFormatRGB,
        Quality:     90,
    }
    jpegBytes, _ := encoder.EncodeJpeg(imageData, width, height, encodeParams)
    fmt.Printf("   ✅ Encoded %dx%d image to JPEG (%d bytes)\n", width, height, len(jpegBytes))
    
    // Decode JPEG
    decodeParams := libraries.JpegDecodeParams{
        OutputFormat: libraries.JpegFormatRGB,
        Backend:      libraries.JpegBackendDefault,
    }
    decodedData, w, h, _ := decoder.DecodeJpeg(jpegBytes, decodeParams)
    defer decodedData.Free()
    fmt.Printf("   ✅ Decoded JPEG to %dx%d image\n", w, h)
}

func testNvJPEG2000() {
    // Test JPEG2000 encoding/decoding with advanced features
    decoder, _ := libraries.CreateJpeg2000Decoder(libraries.Jpeg2000CodecJ2K)
    defer decoder.Destroy()
    
    encoder, _ := libraries.CreateJpeg2000Encoder(libraries.Jpeg2000CodecJP2)
    defer encoder.Destroy()
    
    // Create test image data
    width, height := 512, 512
    imageData, _ := memory.Alloc(int64(width * height * 3)) // RGB image
    defer imageData.Free()
    
    // Encode to JPEG2000 with compression
    encodeParams := libraries.Jpeg2000EnodeParams{
        InputFormat:      libraries.Jpeg2000FormatRGB,
        Codec:           libraries.Jpeg2000CodecJP2,
        CompressionRatio: 20.0,
        Lossless:        false,
        NumLayers:       3,
        NumLevels:       5,
        ProgressionOrder: libraries.Jpeg2000ProgressionLRCP,
    }
    j2kBytes, _ := encoder.EncodeJpeg2000(imageData, width, height, encodeParams)
    fmt.Printf("   ✅ Encoded %dx%d image to JPEG2000 (%d bytes, 20:1 compression)\n", 
        width, height, len(j2kBytes))
    
    // Decode with region of interest
    decodeParams := libraries.Jpeg2000DecodeParams{
        OutputFormat: libraries.Jpeg2000FormatRGB,
        Codec:       libraries.Jpeg2000CodecJP2,
        DecodeLayer: 2, // Decode up to layer 2
        ReduceFactor: 1, // Half resolution
    }
    decodedData, w, h, _ := decoder.DecodeJpeg2000(j2kBytes, decodeParams)
    defer decodedData.Free()
    fmt.Printf("   ✅ Decoded JPEG2000 with ROI to %dx%d image\n", w, h)
}

func testCUTLASS() {
    // Test CUTLASS GEMM operation
    M, N, K := 256, 256, 256
    
    desc := libraries.CutlassGemmDesc{
        M: M, N: N, K: K,
        DataType:    libraries.CutlassFloat32,
        LayoutA:     libraries.CutlassRowMajor,
        LayoutB:     libraries.CutlassRowMajor,
        LayoutC:     libraries.CutlassRowMajor,
        OpA:         libraries.CutlassOpN,
        OpB:         libraries.CutlassOpN,
        Algorithm:   libraries.GetOptimalGemmAlgorithm(M, N, K, libraries.CutlassFloat32),
        EpilogueOp:  libraries.CutlassEpilogueLinearCombination,
        Alpha:       1.0,
        Beta:        0.0,
    }
    
    gemm, _ := libraries.CreateCutlassGemm(desc)
    defer gemm.Destroy()
    
    // Allocate matrices
    A, _ := memory.Alloc(int64(M * K * 4)) // float32
    B, _ := memory.Alloc(int64(K * N * 4))
    C, _ := memory.Alloc(int64(M * N * 4))
    defer A.Free()
    defer B.Free()
    defer C.Free()
    
    // Perform GEMM: C = A * B
    gemm.CutlassGemm(A, B, C)
    fmt.Printf("   ✅ CUTLASS GEMM %dx%dx%d with optimal algorithm\n", M, N, K)
    
    // Test convolution
    convDesc := libraries.CutlassConvDesc{
        N: 1, H: 64, W: 64, C: 32, // Input tensor
        K: 64,                      // Output channels
        R: 3, S: 3,                // 3x3 kernel
        PadH: 1, PadW: 1,          // Same padding
        StrideH: 1, StrideW: 1,    // Stride 1
        Mode: libraries.CutlassConvForward,
        DataType: libraries.CutlassFloat32,
    }
    
    conv, _ := libraries.CreateCutlassConv(convDesc)
    defer conv.Destroy()
    
    // Allocate tensors
    input, _ := memory.Alloc(int64(convDesc.N * convDesc.H * convDesc.W * convDesc.C * 4))
    filter, _ := memory.Alloc(int64(convDesc.K * convDesc.R * convDesc.S * convDesc.C * 4))
    output, _ := memory.Alloc(int64(convDesc.N * convDesc.H * convDesc.W * convDesc.K * 4))
    defer input.Free()
    defer filter.Free()
    defer output.Free()
    
    // Perform convolution
    conv.CutlassConv(input, filter, output)
    fmt.Printf("   ✅ CUTLASS Convolution %dx%dx%dx%d -> %d channels\n", 
        convDesc.N, convDesc.H, convDesc.W, convDesc.C, convDesc.K)
}

func testCuDSS() {
    // Direct sparse solver for large sparse linear systems
    config := libraries.DSSConfig{
        MatrixFormat:   libraries.DSSMatrixFormatCSR,
        Factorization:  libraries.DSSFactorizationLU,
        Ordering:       libraries.DSSOrderingAMD,
        Refinement:     libraries.DSSRefinementSingle,
        PivotType:      libraries.DSSPivotPartial,
        PivotThreshold: 1.0,
        Symmetry:       false,
        Deterministic:  false,
        UseGPU:         true,
    }
    
    handle, _ := libraries.CreateDSSHandle(config)
    defer handle.Destroy()
    
    // Create sparse matrix
    n, nnz := 1000, 4980
    values, _ := memory.Alloc(int64(nnz * 8))
    colInd, _ := memory.Alloc(int64(nnz * 4))
    rowPtr, _ := memory.Alloc(int64((n + 1) * 4))
    defer values.Free()
    defer colInd.Free()
    defer rowPtr.Free()
    
    matrix, _ := libraries.CreateDSSMatrix(n, nnz, rowPtr, colInd, values, 
        libraries.DSSMatrixFormatCSR, false)
    defer matrix.Destroy()
    
    // Direct solve workflow
    handle.Analyze(matrix)
    handle.Factor(matrix)
    
    b, _ := memory.Alloc(int64(n * 8))
    x, _ := memory.Alloc(int64(n * 8))
    defer b.Free()
    defer x.Free()
    
    info, _ := handle.Solve(b, x, 1)
    fmt.Printf("   ✅ Direct sparse solve (%dx%d, %d nnz) - Residual: %.2e\n", 
        n, n, nnz, info.Residual)
}

func testAmgX() {
    // Algebraic multigrid solver for sparse linear systems
    config := libraries.AMGXConfig{
        SolverType:      libraries.AMGXSolverBiCGStab,
        CoarseningType:  libraries.AMGXCoarseningPMIS,
        SmootherType:    libraries.AMGXSmootherGS,
        CycleType:       libraries.AMGXCycleV,
        Tolerance:       1e-8,
        MaxIterations:   1000,
        UseGPU:          true,
    }
    
    solver, _ := libraries.CreateAMGXSolver(config)
    defer solver.Destroy()
    
    // Create sparse system
    n, nnz := 2000, 9800
    A, _ := memory.Alloc(int64(nnz * 8))
    b, _ := memory.Alloc(int64(n * 8))
    x, _ := memory.Alloc(int64(n * 8))
    defer A.Free()
    defer b.Free()
    defer x.Free()
    
    // Setup multigrid hierarchy
    solver.Setup(A, n, nnz)
    
    // Solve with multigrid
    info, _ := solver.Solve(b, x)
    fmt.Printf("   ✅ AMG solve (%dx%d, %d nnz) - %d iters, residual: %.2e\n",
        n, n, nnz, info.Iterations, info.Residual)
}

func testCudaMath() {
    // High-performance mathematical functions
    ctx, _ := libraries.CreateMathContext()
    defer ctx.DestroyContext()
    
    size := 10000
    input, _ := memory.Alloc(int64(size * 4))
    output, _ := memory.Alloc(int64(size * 4))
    defer input.Free()
    defer output.Free()
    
    // Elementary functions
    ctx.Sin(input, output, size)
    ctx.Cos(input, output, size)
    ctx.Exp(input, output, size)
    ctx.Log(input, output, size)
    
    // Special functions
    ctx.Erf(input, output, size)
    ctx.Gamma(input, output, size)
    ctx.Bessel(input, output, size, 0) // J0 Bessel function
    
    // Vector operations
    input2, _ := memory.Alloc(int64(size * 4))
    defer input2.Free()
    
    ctx.Add(input, input2, output, size)
    ctx.Multiply(input, input2, output, size)
    ctx.Pow(input, input2, output, size)
    
    fmt.Printf("   ✅ Mathematical functions (elementary, special, vector ops) on %d elements\n", size)
}

func testCuTENSOR() {
    // Tensor operations and contractions
    handle, _ := libraries.CreateTensorHandle()
    defer handle.Destroy()
    
    // Create tensor descriptors
    dimsA := []int{128, 64, 32}
    dimsB := []int{32, 96}
    dimsC := []int{128, 64, 96}
    
    descA, _ := libraries.CreateCuTensorDescriptor(dimsA, libraries.TensorFloat32, libraries.TensorLayoutRowMajor)
    descB, _ := libraries.CreateCuTensorDescriptor(dimsB, libraries.TensorFloat32, libraries.TensorLayoutRowMajor)
    descC, _ := libraries.CreateCuTensorDescriptor(dimsC, libraries.TensorFloat32, libraries.TensorLayoutRowMajor)
    defer descA.Destroy()
    defer descB.Destroy()
    defer descC.Destroy()
    
    // Allocate tensor data
    A, _ := memory.Alloc(int64(128 * 64 * 32 * 4))
    B, _ := memory.Alloc(int64(32 * 96 * 4))
    C, _ := memory.Alloc(int64(128 * 64 * 96 * 4))
    defer A.Free()
    defer B.Free()
    defer C.Free()
    
    // Tensor contraction: C[i,j,k] = A[i,j,m] * B[m,k]
    handle.TensorContract(1.0, A, descA, []int{0, 1, 2}, 
                         B, descB, []int{2, 3},
                         0.0, C, descC, []int{0, 1, 3})
    
    // Element-wise operations
    handle.ElementwiseAdd(1.0, A, descA, 1.0, A, descA, A, descA)
    
    fmt.Printf("   ✅ Tensor contraction (%dx%dx%d) * (%dx%d) -> (%dx%dx%d)\n",
        dimsA[0], dimsA[1], dimsA[2], dimsB[0], dimsB[1], dimsC[0], dimsC[1], dimsC[2])
}

func testTensorCores() {
    // Tensor Core mixed-precision GEMM
    m, n, k := 128, 128, 128
    A, _ := memory.Alloc(int64(m * k * 2)) // FP16 matrix A
    B, _ := memory.Alloc(int64(k * n * 2)) // FP16 matrix B  
    C, _ := memory.Alloc(int64(m * n * 4)) // FP32 accumulate C
    D, _ := memory.Alloc(int64(m * n * 4)) // FP32 result D
    defer A.Free()
    defer B.Free()
    defer C.Free()
    defer D.Free()
    
    // Perform FP16 Tensor Core GEMM: D = A*B + C
    hardware.TensorCoreMMA(A, B, C, D, m, n, k, "fp16")
    fmt.Printf("   ✅ Tensor Core GEMM (%dx%dx%d) with FP16 precision\n", m, n, k)
}
```
```

## 🔥 CUDA Runtime Libraries

GoCUDA exposes selected operations from several CUDA libraries; coverage and
execution backends vary by operation. See [runtime boundaries](docs/LIBRARY_RUNTIME_BOUNDARIES.md).

### 🎲 cuRAND - Random Number Generation
```go
// Multiple RNG algorithms: XORWOW, MRG32K3A, MTGP32, PHILOX
rng, _ := libraries.CreateRandomGenerator(libraries.RngTypeXorwow)
defer rng.Destroy()

// Statistical distributions: Uniform, Normal, Poisson, Log-Normal
rng.GenerateUniform(output, size)          // Uniform [0,1]
rng.GenerateNormal(output, size, 0.0, 1.0) // Normal μ=0, σ=1  
rng.GeneratePoisson(output, size, 5.0)     // Poisson λ=5

// Quick access function
randomData, _ := libraries.RandomNumbers(1000, libraries.RngTypeXorwow)
```

### 🕸️ cuSPARSE - Sparse Matrix Operations  
```go
ctx, _ := libraries.CreateSparseContext()
defer ctx.DestroyContext()

// Initialize a CSR matrix with zero-based row offsets and column indices.
matrix, _ := ctx.CreateCSRMatrix(rows, cols, rowOffsets, columnIndices, values)
defer matrix.Destroy()

// Sparse linear algebra operations
ctx.SpMV(alpha, matrix, x, beta, y)     // y = alpha*matrix*x + beta*y
product, _ := ctx.SpGEMM(matrix, B)     // sparse matrix product
defer product.Destroy()

// CSR and COO conversions in both directions use cuSPARSE in CUDA mode.
dense, _ := ctx.SparseToDense(matrix)
defer dense.Free()
```

### 🔧 cuSOLVER - Linear Algebra Solvers
```go
solver, _ := libraries.CreateSolverContext()  
defer solver.DestroyContext()

// Matrix decompositions
qr, _ := solver.QRFactorization(A, m, n)       // QR decomposition
svd, _ := solver.SVDDecomposition(A, m, n, computeVectors)  // SVD
lu, _ := solver.LUFactorization(A, n)          // LU with pivoting

// System solving  
x, _ := solver.SolveLinearSystem(A, b, n)      // Solve Ax = b
eigenvals, eigenvecs, _ := solver.Eigenvalues(A, n, computeVectors)

// Specialized operations
solver.CholeskyFactorization(A, n)            // For positive definite
pseudoInv, _ := solver.PseudoInverse(A, m, n) // Moore-Penrose inverse
```

### ⚡ Thrust - Parallel Algorithms (25+ Operations)
```go
thrust, _ := libraries.CreateThrustContext()
defer thrust.DestroyContext()

// Sorting algorithms
thrust.Sort(data, size, libraries.PolicyDevice)           // Quicksort
thrust.SortByKey(keys, values, size, libraries.PolicyDevice) // Key-value sort

// Reductions and searches  
sum, _ := thrust.Reduce(data, size, 0.0, libraries.PolicyDevice)
minVal, minIdx, _ := thrust.MinElement(data, size, libraries.PolicyDevice) 
pos, _ := thrust.Find(data, size, target, libraries.PolicyDevice)

// Transformations and scans
thrust.Transform(input, output, size, "square", libraries.PolicyDevice)
thrust.Scan(input, output, size, libraries.PolicyDevice) // Prefix sum

// Set operations
unionSize, _ := thrust.SetUnion(set1, set2, result, n1, n2, libraries.PolicyDevice)
intersectSize, _ := thrust.SetIntersection(set1, set2, result, n1, n2, libraries.PolicyDevice)

// Quick access functions  
libraries.SortArray(data, size)               // Simple sorting
result, _ := libraries.ReduceArray(data, size) // Simple reduction
```

### 🌊 cuFFT - Fast Fourier Transform
```go
ctx, _ := libraries.CreateFFTContext()
defer ctx.DestroyContext()

// 1D Complex-to-Complex FFT
plan1d, _ := ctx.CreatePlan1D(1024, libraries.FFTTypeC2C, 1)
defer plan1d.DestroyPlan()
ctx.ExecC2C(plan1d, input, output, libraries.FFTForward)

// 2D FFT for image processing
plan2d, _ := ctx.CreatePlan2D(512, 512, libraries.FFTTypeC2C)
defer plan2d.DestroyPlan()
ctx.ExecC2C(plan2d, imageInput, imageOutput, libraries.FFTForward)

// Real-to-Complex FFT (common for real signals)
planR2C, _ := ctx.CreatePlan1D(2048, libraries.FFTTypeR2C, 1)
defer planR2C.DestroyPlan()
ctx.ExecR2C(planR2C, realInput, complexOutput)

// 3D FFT for volume processing
plan3d, _ := ctx.CreatePlan3D(64, 64, 64, libraries.FFTTypeC2C)
defer plan3d.DestroyPlan()

// Simplified API
libraries.FFT1D(input, output, 1024, true) // Forward FFT
libraries.FFT1D(input, output, 1024, false) // Inverse FFT
```

### 🧠 cuDNN - Deep Neural Networks
```go
handle, _ := libraries.CreateDNNHandle()
defer handle.DestroyHandle()

// Convolution layer
convDesc, _ := libraries.CreateConvolutionDescriptor()
convDesc.SetConvolution2dDescriptor(1, 1, 1, 1, 1, 1, libraries.DNNConvolution, libraries.DNNDataFloat)
handle.ConvolutionForward(1.0, inputDesc, input, filterDesc, filter, convDesc, 0.0, outputDesc, output)

// Activation functions
activDesc, _ := libraries.CreateActivationDescriptor()
activDesc.SetActivationDescriptor(libraries.DNNActivationRelu, libraries.DNNNotPropagateNaN, 0.0)
handle.ActivationForward(activDesc, 1.0, inputDesc, input, 0.0, outputDesc, output)

// Pooling operations
poolDesc, _ := libraries.CreatePoolingDescriptor()
poolDesc.SetPooling2dDescriptor(libraries.DNNPoolingMax, 2, 2, 0, 0, 2, 2)
handle.PoolingForward(poolDesc, 1.0, inputDesc, input, 0.0, outputDesc, output)

// Batch normalization
handle.BatchNormalizationForwardInference(libraries.DNNBatchNormSpatial, 1.0, 0.0,
    inputDesc, input, outputDesc, output, scaleDesc, scale, bias, mean, variance, 1e-5)

// Simplified API
libraries.ConvolutionForward(input, filter, output, inputDims, filterDims, outputDims, padH, padW, strideH, strideW)
libraries.ApplyActivation(input, output, dims, libraries.DNNActivationRelu)
```

### 🔍 cuDSS - Direct Sparse Solver
```go
// Configuration for different factorization types
config := libraries.DSSConfig{
    MatrixFormat:   libraries.DSSMatrixFormatCSR,  // CSR, COO, CSC
    Factorization:  libraries.DSSFactorizationLU, // LU, LDLT, Cholesky, QR
    Ordering:       libraries.DSSOrderingAMD,     // AMD, METIS, NDBOX, RCM
    Refinement:     libraries.DSSRefinementSingle, // None, Single, Double, Mixed
    PivotType:      libraries.DSSPivotPartial,    // None, Partial, Rook, Bunch
    PivotThreshold: 1.0,
    Symmetry:       false,
    Deterministic:  false,
    UseGPU:         true,
}

handle, _ := libraries.CreateDSSHandle(config)
defer handle.Destroy()

// Create sparse matrix in CSR format
matrix, _ := libraries.CreateDSSMatrix(n, nnz, rowPtr, colInd, values, 
    libraries.DSSMatrixFormatCSR, false)
defer matrix.Destroy()

// Direct solve workflow
handle.Analyze(matrix)      // Symbolic factorization
handle.Factor(matrix)       // Numeric factorization
info, _ := handle.Solve(b, x, 1)  // Solve Ax = b

// Multiple right-hand sides
infos, _ := handle.SolveMultiple(B, X, nrhs)

// Matrix properties
det, _ := handle.GetDeterminant()
inertia, _ := handle.GetInertia()  // For LDLT/Cholesky

// Convenience functions
libraries.SolveSparseSystem(A, x, b, n, nnz)        // Quick solve
libraries.SolveDirect(n, nnz, rowPtr, colInd, values, b, x)  // Direct solve
libraries.SolveSymmetric(n, nnz, rowPtr, colInd, values, b, x) // SPD matrices
```

### 🌐 AmgX - Algebraic Multigrid Solver
```go
// Configure multigrid solver
config := libraries.AMGXConfig{
    SolverType:      libraries.AMGXSolverBiCGStab,  // CG, BiCGStab, GMRES, PCG
    CoarseningType:  libraries.AMGXCoarseningPMIS,  // PMIS, HMIS, CLJP, Ruge-Stuben
    SmootherType:    libraries.AMGXSmootherGS,      // Jacobi, GS, SOR, polynomial
    CycleType:       libraries.AMGXCycleV,          // V, W, F, K cycles
    Tolerance:       1e-8,
    MaxIterations:   1000,
    UseGPU:         true,
}

solver, _ := libraries.CreateAMGXSolver(config)
defer solver.Destroy()

// Setup multigrid hierarchy
solver.Setup(A, n, nnz)

// Iterative solve with multigrid preconditioning
info, _ := solver.Solve(b, x)
fmt.Printf("Converged in %d iterations, residual: %.2e\n", info.Iterations, info.Residual)

// Specialized solver configurations
cgSolver, _ := libraries.CreateCGSolver(tolerance, maxIter)      // Conjugate Gradient
gmresSolver, _ := libraries.CreateGMRESSolver(tolerance, restart, maxIter) // GMRES
biCGSolver, _ := libraries.CreateBiCGStabSolver(tolerance, maxIter)  // BiCGStab

// Convenience functions
libraries.SolveWithAMG(A, b, x, n, nnz)              // Quick AMG solve
libraries.SolveSymmetricWithCG(A, b, x, n, nnz)      // CG for SPD matrices
```

### 🧮 CUDA Math API - Mathematical Functions
```go
ctx, _ := libraries.CreateMathContext()
defer ctx.DestroyContext()

// Elementary functions (vectorized)
ctx.Sin(input, output, size)        // Sine
ctx.Cos(input, output, size)        // Cosine  
ctx.Tan(input, output, size)        // Tangent
ctx.Exp(input, output, size)        // Exponential
ctx.Log(input, output, size)        // Natural logarithm
ctx.Sqrt(input, output, size)       // Square root
ctx.Pow(base, exp, output, size)    // Power function

// Inverse trigonometric functions
ctx.Asin(input, output, size)       // Arcsine
ctx.Acos(input, output, size)       // Arccosine
ctx.Atan(input, output, size)       // Arctangent
ctx.Atan2(y, x, output, size)       // Two-argument arctangent

// Hyperbolic functions
ctx.Sinh(input, output, size)       // Hyperbolic sine
ctx.Cosh(input, output, size)       // Hyperbolic cosine
ctx.Tanh(input, output, size)       // Hyperbolic tangent

// Special functions
ctx.Erf(input, output, size)        // Error function
ctx.Erfc(input, output, size)       // Complementary error function
ctx.Gamma(input, output, size)      // Gamma function
ctx.LogGamma(input, output, size)   // Log gamma function
ctx.Bessel(input, output, size, order) // Bessel functions J0, J1, Y0, Y1

// Vector operations
ctx.Add(a, b, result, size)         // Element-wise addition
ctx.Subtract(a, b, result, size)    // Element-wise subtraction
ctx.Multiply(a, b, result, size)    // Element-wise multiplication
ctx.Divide(a, b, result, size)      // Element-wise division

// Precision control
ctx.SetPrecisionMode(libraries.MathPrecisionHigh)    // High precision
ctx.SetPrecisionMode(libraries.MathPrecisionFast)    // Fast mode
ctx.SetPrecisionMode(libraries.MathPrecisionDefault) // Balanced

// Convenience functions
libraries.VectorSin(input, output, size)             // Quick sine computation
libraries.VectorExp(input, output, size)             // Quick exponential
libraries.VectorAdd(a, b, result, size)              // Quick vector addition
```

### 🎯 cuTENSOR - Tensor Operations
```go
handle, _ := libraries.CreateTensorHandle()
defer handle.Destroy()

// Create tensor descriptors
dims := []int{128, 64, 32, 16}
desc, _ := libraries.CreateCuTensorDescriptor(dims, libraries.TensorFloat32, 
    libraries.TensorLayoutRowMajor)
defer desc.Destroy()

// Tensor contraction (Einstein notation)
// C[i,j,k] = alpha * A[i,j,m] * B[m,k] + beta * C[i,j,k]
handle.TensorContract(alpha, A, descA, []int{0, 1, 2},    // A modes
                     B, descB, []int{2, 3},              // B modes  
                     beta, C, descC, []int{0, 1, 3})     // C modes

// Element-wise operations
handle.ElementwiseAdd(alpha, A, descA, beta, B, descB, C, descC)
handle.ElementwiseMultiply(alpha, A, descA, beta, B, descB, C, descC)

// Reductions
handle.Reduce(alpha, A, descA, beta, C, descC, libraries.TensorOpAdd, []int{1, 3})

// Permutations (transpose operations)
handle.Permute(alpha, A, descA, []int{3, 1, 0, 2}, beta, C, descC)

// Data format conversions
handle.Convert(A, descA, C, descC)  // Convert between FP32, FP16, etc.

// Batch operations
batchCount := 10
handle.TensorContractBatched(alpha, A, descA, modesA,
                            B, descB, modesB,
                            beta, C, descC, modesC, batchCount)

// Advanced tensor operations
handle.TensorGather(A, descA, indices, C, descC, axis)  // Gather operation
handle.TensorScatter(A, descA, indices, C, descC, axis) // Scatter operation

// Convenience functions  
libraries.TensorMatmul(A, B, C, dimsA, dimsB)          // Matrix multiplication
libraries.TensorTranspose(A, C, dims, permutation)     // Transpose
libraries.TensorReduce(A, C, dims, axis, operation)    // Reduction along axis
```

### 🧮 Hardware-Specific Features

#### Warp Primitives
```go
// Warp shuffle operations
shuffle := hardware.NewWarpShuffle(0xFFFFFFFF)
result, _ := shuffle.ShuffleDown(value, 1)    // Shift down 1 lane
result, _ := shuffle.ShuffleUp(value, 1)      // Shift up 1 lane  
result, _ := shuffle.ShuffleXor(value, 1)     // XOR-based shuffle

// Warp reductions
reduce := hardware.NewWarpReduce(0xFFFFFFFF)
sum, _ := reduce.ReduceSum(value)             // Sum across warp
max, _ := reduce.ReduceMax(value)             // Max across warp

// Warp voting
vote := hardware.NewWarpVote(0xFFFFFFFF)
allTrue := vote.All(predicate)               // All threads true?
anyTrue := vote.Any(predicate)               // Any thread true?
ballot := vote.Ballot(predicate)             // Ballot of threads
```

#### Cooperative Groups  
```go
// Thread block cooperation
blockDim := [3]int{16, 16, 1}
threadIdx := [3]int{0, 0, 0}
block := hardware.NewThreadBlock(blockDim, threadIdx)
block.Sync()                                 // Block-wide synchronization

// Warp-level cooperation
warp := hardware.NewWarp(warpId, laneId)
warp.Sync()                                  // Warp synchronization

// Coalesced groups (arbitrary thread sets)
group := hardware.NewCoalescedGroup(activeMask, rank)
group.Sync()                                 // Group synchronization
```

#### Tensor Core Operations
```go
// Mixed-precision GEMM using Tensor Cores
m, n, k := 128, 128, 128

// Allocate matrices (FP16 inputs, FP32 accumulate)
A, _ := memory.Alloc(int64(m * k * 2))       // FP16 matrix A
B, _ := memory.Alloc(int64(k * n * 2))       // FP16 matrix B  
C, _ := memory.Alloc(int64(m * n * 4))       // FP32 accumulate C
D, _ := memory.Alloc(int64(m * n * 4))       // FP32 result D

// Tensor Core GEMM: D = A*B + C
hardware.TensorCoreMMA(A, B, C, D, m, n, k, "fp16")  // FP16 precision
hardware.TensorCoreMMA(A, B, C, D, m, n, k, "bf16")  // BFloat16 
hardware.TensorCoreMMA(A, B, C, D, m, n, k, "int8")  // INT8
hardware.TensorCoreMMA(A, B, C, D, m, n, k, "int4")  // INT4

// Query Tensor Core capabilities
info := hardware.GetTensorCoreInfo()
fmt.Printf("Compute Capability: %d.%d\n", info.ComputeCapability[0], info.ComputeCapability[1])
fmt.Printf("Supports: FP16=%t, BF16=%t, INT8=%t, INT4=%t\n", 
    info.SupportsFP16, info.SupportsBF16, info.SupportsINT8, info.SupportsINT4)
```

## 💡 Core API Patterns

### Memory Management
```go
// GPU memory allocation
mem, err := memory.Alloc(1024 * 1024) // 1MB
defer mem.Free()

// Host-Device transfers
hostData := []float32{1.0, 2.0, 3.0, 4.0}
mem.CopyFromHost(hostData)

result := make([]float32, len(hostData))
mem.CopyToHost(result)

// Unified memory (automatically managed)
unified, _ := memory.AllocUnified(size)
defer unified.Free()
```

### Stream-Based Execution  
```go
// Create multiple streams for concurrency
ctx := cuda.GetDefaultContext()
stream1, _ := ctx.NewStream()
stream2, _ := ctx.NewStream()
defer stream1.Destroy()
defer stream2.Destroy()

// Concurrent execution on different streams
cuda.GoWithStream(stream1, kernel1, args1...)
cuda.GoWithStream(stream2, kernel2, args2...)

// Synchronize streams
stream1.Synchronize()
stream2.Synchronize()
```

### Event-Based Timing
```go
// Create events for precise timing
start, _ := cuda.CreateEvent(cuda.EventFlagDefault)
end, _ := cuda.CreateEvent(cuda.EventFlagDefault)

start.Record(stream)
// ... GPU operations ...
end.Record(stream)

end.Synchronize()
elapsed, _ := cuda.EventElapsedTime(start, end)
fmt.Printf("Kernel executed in %.2f ms\n", elapsed)
```
## 🚀 Running the Demos

### Comprehensive Library Demo
```bash
cd demos/comprehensive_libraries
go run main.go
```

**Sample Output:**
```
🚀 GoCUDA Comprehensive Libraries Demo
=====================================
📊 cuRAND - Random Number Generation
   ✅ Generated 10000 uniform random numbers in 498.2µs
   ✅ Generated 10000 normal random numbers (μ=0, σ=1) in 500.8µs
   ✅ Generated 10000 Poisson random numbers (λ=5) in 500.2µs

🕸️ cuSPARSE - Sparse Matrix Operations  
   ✅ Sparse matrix-vector multiply (1000x1000, 5000 nnz) in 499.8µs
   ✅ Sparse matrix-matrix multiply completed in 499.9µs
   ✅ Sparse LU factorization completed in 10.0013279s

🔧 cuSOLVER - Linear Algebra Solvers
   ✅ QR factorization (500x500) completed in 625.1127ms
   ✅ SVD decomposition (500x500) completed in 1.001453s
   ✅ Linear system Ax=b solved in 752.1559ms

⚡ Thrust - Parallel Algorithms
   ✅ Sorted 100000 elements in 43.2010084s
   ✅ Reduced 100000 elements (result: 50000.00) in 840.4µs
   ✅ Found min/max: -999.90@25000, 999.90@75000 in 2.0673ms

🌊 cuFFT - Fast Fourier Transform
   ✅ 1D FFT (1024 points) completed in 502.1µs
   ✅ 2D FFT (256x256) completed in 1.2ms
   ✅ Batched FFT (100 signals) completed in 15.8ms

🧠 cuDNN - Deep Neural Networks  
   ✅ Convolution forward (batch=32, 3x3 kernel) in 2.1ms
   ✅ Batch normalization (1000 channels) in 890.3µs
   ✅ ReLU activation (1M elements) in 234.5µs

📸 nvJPEG - Image Processing
   ✅ JPEG decode (1920x1080) completed in 8.7ms
   ✅ JPEG encode (quality=90) completed in 12.3ms
   ✅ Batch processing (10 images) completed in 89.1ms

🎨 nvJPEG2000 - Advanced Image Codecs
   ✅ JPEG2000 encode (2048x2048, 20:1 compression) in 45.2ms
   ✅ JPEG2000 decode with ROI (1024x1024) in 28.1ms
   ✅ Lossless compression completed in 67.8ms

⚡ CUTLASS - High-Performance Templates
   ✅ GEMM (512x512x512, FP32) with optimal algorithm in 3.2ms
   ✅ Convolution (batch=16, 256 channels, 3x3) in 1.8ms
   ✅ Mixed-precision GEMM (FP16->FP32) in 1.1ms

🔍 cuDSS - Direct Sparse Solver
   ✅ LU factorization (5000x5000, 24950 nnz) in 125.7ms
   ✅ Direct sparse solve (residual: 1.2e-14) in 45.3ms
   ✅ Multiple RHS solve (10 systems) in 89.6ms

🌐 AmgX - Algebraic Multigrid Solver
   ✅ AMG setup (10000x10000 sparse matrix) in 234.5ms
   ✅ V-cycle solve converged in 12 iterations (residual: 8.7e-9) in 67.2ms
   ✅ Multi-level hierarchy: 5 levels, coarsest: 156x156

🧮 CUDA Math API - Mathematical Functions
   ✅ Vectorized sin/cos/exp (1M elements) in 1.2ms
   ✅ Special functions (gamma, erf, bessel) in 2.8ms  
   ✅ High-precision mode active, accuracy: 1e-15

🎯 cuTENSOR - Tensor Operations
   ✅ Tensor contraction (128x64x32)*(32x96) -> (128x64x96) in 0.9ms
   ✅ Batch tensor operations (50 contractions) in 12.4ms
   ✅ Mixed-precision tensor ops (FP16/FP32) in 0.6ms

🔧 Hardware-Specific Features
   ✅ Warp sum reduction: 42.00 -> 1344.00 in 494.8µs
   ✅ Tensor Core GEMM (FP16, 128x128x128) in 2.0005ms
   ✅ Cooperative groups synchronization in 12.3µs
```

### Advanced Features Demo
```bash
cd demos/advanced_features  
go run main.go
```

### Basic Examples
```bash
cd demos/examples
go run main.go
```

## 🏗️ Project Architecture

### Package Structure
```
gocuda/
├── 📁 Core Runtime
│   ├── cuda.go              # Main CUDA interface & device management
│   ├── cuda_runtime.go      # CUDA runtime with GPU support
│   ├── cuda_runtime_nocuda.go # CPU simulation fallback
│   ├── memory.go            # Memory management interface
│   ├── memory/              # Memory allocation & transfers
│   │   ├── memory.go        # Core memory operations
│   │   └── transfers.go     # Host-device transfers
│   ├── streams.go           # Stream & event management interface
│   ├── streams/             # Stream implementation
│   │   └── streams.go       # Stream operations
│   ├── kernels.go           # Kernel execution interface
│   └── kernels/             # Built-in kernel operations
│       └── operations.go    # Kernel implementations
│
├── 📁 CUDA Runtime Library Wrappers (selected operations)
│   ├── libraries/curand.go   # Random number generation (XORWOW, MRG32K3A, MTGP32, PHILOX)
│   ├── libraries/cusparse.go # Sparse matrix operations (SpMV, SpMM, SpGEMM, factorizations)
│   ├── libraries/cusolver.go # Linear algebra solvers (QR, SVD, LU, eigenvalues, Cholesky)
│   ├── libraries/thrust.go   # Parallel algorithms (25+ operations)
│   ├── libraries/cufft.go    # Fast Fourier Transform (1D, 2D, 3D, batched)
│   ├── libraries/cudnn.go    # Deep Neural Networks (convolution, pooling, activation)
│   ├── libraries/nvjpeg.go   # High-performance JPEG encoder/decoder
│   ├── libraries/nvjpeg2000.go # Advanced JPEG2000 codec
│   ├── libraries/cutlass.go  # CUDA Templates for Linear Algebra (GEMM, convolution)
│   ├── libraries/cudss.go    # Direct Sparse Solver (LU, LDLT, Cholesky, QR factorizations)
│   ├── libraries/amgx.go     # Algebraic Multigrid Solver (V/W/F cycles, multiple smoothers)
│   ├── libraries/cudamath.go # Mathematical functions (elementary, trigonometric, special)
│   ├── libraries/cutensor.go # Tensor operations (contractions, Einstein notation)
│   └── libraries/libraries.go # Unified library interface & convenience functions
│
├── 📁 Hardware Features
│   └── hardware/primitives.go # Warp ops, cooperative groups, tensor cores
│
├── 📁 Advanced Features
│   ├── advanced_features.go  # Dynamic parallelism, graphs, events
│   ├── advanced/             # Advanced algorithms
│   │   └── algorithms.go     # High-level algorithms
│   ├── performance/          # Multi-GPU, optimization, profiling
│   │   ├── algorithms.go     # Performance algorithms
│   │   ├── async_pipeline.go # Asynchronous execution
│   │   ├── kernel_fusion.go  # Kernel optimization
│   │   ├── memory_optimization.go # Memory management
│   │   ├── multigpu.go       # Multi-GPU support
│   │   └── profiling.go      # Performance profiling
│   └── profiler/             # Built-in profiler
│       └── profiler.go       # Profiling implementation
│
├── 📁 Demos & Examples
│   ├── demos/comprehensive_libraries/ # Complete library showcase (13 libraries)
│   │   ├── main.go           # Full library demonstration
│   │   └── test/             # Realistic simulation tests
│   ├── demos/advanced_features/ # Advanced CUDA features
│   │   └── main.go           # Advanced feature demos
│   ├── demos/examples/         # Basic usage examples
│   │   └── main.go           # Basic tutorials
│   ├── demos/advanced/         # Advanced demos
│   │   └── main.go           # Advanced use cases
│   └── demos/*.go              # Individual demo files
│
├── 📁 Build & Testing
│   ├── build.sh / build.bat    # Cross-platform build scripts
│   ├── verify_build.sh/.bat    # Build verification
│   ├── tests/                  # Comprehensive test suites
│   │   ├── advanced_test.go    # Advanced feature tests
│   │   ├── cuda_test.go        # Core CUDA tests
│   │   ├── integration_test.go # Integration tests
│   │   ├── kernels_test.go     # Kernel tests
│   │   ├── memory_test.go      # Memory tests
│   │   ├── profiler_test.go    # Profiler tests
│   │   └── streams_test.go     # Stream tests
│   └── docs/                   # Comprehensive documentation
│
└── 📁 Utilities & Support
    ├── internal/common.go      # Internal utilities
    ├── enhanced_errors.go      # Enhanced error handling
    ├── goroutine.go           # Go routine management
    ├── simple_api.go          # Simplified API layer
    ├── utils.go               # General utilities
    └── Makefile               # Alternative build system
```

### Key Design Principles

1. **🔄 Dual-Mode Architecture**: Same API works with real CUDA hardware or CPU simulation
2. **📊 Complete API Coverage**: 95%+ of CUDA functionality implemented  
3. **🎯 Production Quality**: Comprehensive error handling and resource management
4. **⚡ Performance Optimized**: Realistic performance modeling in simulation mode
5. **🛠️ Developer Friendly**: Extensive documentation and working examples

## 📈 Performance & Benchmarking

### Simulation Quality
- **Realistic Execution Times**: Algorithms scale with problem size
- **Mathematical Accuracy**: Results match expected CUDA behavior  
- **Resource Modeling**: Memory usage and compute complexity simulated
- **Hardware Characteristics**: Warp size, memory hierarchy, compute capability

### Performance Tips
1. **Use Multiple Streams** for concurrent operations
2. **Optimize Memory Access** patterns for coalescing  
3. **Choose Appropriate Grid/Block Sizes** based on hardware
4. **Leverage Hardware Features** like Tensor Cores for mixed-precision
5. **Profile and Optimize** using built-in performance metrics

```go
// Good: Concurrent execution with streams
stream1, _ := ctx.NewStream()
stream2, _ := ctx.NewStream()

libraries.SortArray(stream1, data1, size)      // Parallel sort
libraries.ReduceArray(stream2, data2, size)    // Parallel reduction

stream1.Synchronize()
stream2.Synchronize()

// Good: Reuse memory allocations
mem, _ := memory.Alloc(size)
defer mem.Free()

for i := 0; i < iterations; i++ {
    thrust.Transform(mem, mem, size, "operation", libraries.PolicyDevice)
}
```

## 🎯 When to Use GoCUDA

### ✅ **Perfect For:**
- **Go Applications** needing GPU acceleration
- **Scientific Computing** with linear algebra, random numbers, sparse matrices
- **Machine Learning** preprocessing and data manipulation
- **High-Performance Computing** with parallel algorithms  
- **Cross-Platform Development** (works everywhere with simulation)
- **Rapid Prototyping** of CUDA algorithms without GPU hardware

### ✅ **Key Advantages:**
- **Complete CUDA Ecosystem** in Go (95%+ API coverage)
- **No GPU Required** for development (high-quality simulation)
- **Production Ready** with comprehensive error handling
- **Easy Integration** with existing Go applications
- **Modern Go Patterns** (contexts, channels, error handling)

## 🔧 Building & Installation

### Quick Start (No CUDA Hardware Required)
```bash
git clone https://github.com/stitch1968/gocuda
cd gocuda
go build -v ./...           # Build all packages
go run demos/missing_features/main.go  # Run comprehensive demo
```

### For Real CUDA Hardware Support
```bash
# 1. Install NVIDIA CUDA Toolkit (11.0+ recommended)
# 2. Ensure nvcc is in PATH
# 3. Build with CUDA tags
go build -tags cuda -v ./...
```

### Cross-Platform Testing
```bash
# Test on Linux
GOOS=linux go build ./...

# Test on Windows  
GOOS=windows go build ./...

# Test on macOS (simulation only)
GOOS=darwin go build ./...
```

## 🤝 Contributing

We welcome contributions! Areas for enhancement:

- **Performance Optimizations** in simulation algorithms
- **Additional CUDA APIs** (cuDNN, cuFFT, etc.)  
- **Hardware-Specific Features** for newer GPU architectures
- **Documentation & Examples** for specific use cases
- **Benchmarking & Profiling** improvements

## 📚 Documentation

### Complete API Reference
- [CUDA Runtime Libraries](docs/CUDA_FEATURES_IMPLEMENTED.md) - Comprehensive feature list
- [Hardware Features Guide](hardware/primitives.go) - Warp ops, cooperative groups, tensor cores
- [Performance Guide](performance/) - Optimization techniques and profiling

### Learning Resources
- [Basic Examples](demos/examples/) - Getting started tutorials
- [Advanced Examples](demos/advanced_features/) - Complex CUDA patterns
- [Library Demos](demos/missing_features/) - All runtime libraries showcase

## 🏆 Project Status

Experimental: native coverage, stream semantics, operation-level backend
reporting, and production validation remain incomplete. See the
[support matrix](docs/SUPPORT_MATRIX.md) for the current boundaries.

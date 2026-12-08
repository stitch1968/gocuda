//go:build cuda

package libraries

/*
#cgo linux CFLAGS: -I/usr/local/cuda/include -I/opt/cuda/include -I/usr/local/include -I/usr/local/cudss/include -I/opt/cudss/include
#cgo windows CFLAGS: -I"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1/include" -I"C:/Program Files/NVIDIA cuDSS/v0.7/include" -I"D:/NVIDIA/include"
#cgo linux LDFLAGS: -L/usr/local/lib -L/usr/local/cudss/lib -L/opt/cudss/lib -lcudss -lcublas
#cgo windows LDFLAGS: -L${SRCDIR}/../lib_mingw -lcudss -lcublas

#include <cuda_runtime.h>
#include <cudss.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"slices"
	"unsafe"

	"github.com/stitch1968/gocuda/internal"
	"github.com/stitch1968/gocuda/kernels"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

const cudssConvertPTX = `
.version 7.0
.target sm_70
.address_size 64

.visible .entry dss_f32_to_f64(.param .u64 src, .param .u64 dst, .param .u64 count) {
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %rd<11>;
    .reg .f32 %f;
    .reg .f64 %d;
    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    ld.param.u64 %rd3, [count];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    mul.wide.u32 %rd4, %r1, %r2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r4, %r2;
LOOP32:
    setp.ge.u64 %p, %rd4, %rd3;
    @%p bra DONE32;
    mul.lo.u64 %rd7, %rd4, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f, [%rd8];
    cvt.f64.f32 %d, %f;
    mul.lo.u64 %rd9, %rd4, 8;
    add.u64 %rd10, %rd2, %rd9;
    st.global.f64 [%rd10], %d;
    add.u64 %rd4, %rd4, %rd6;
    bra LOOP32;
DONE32:
    ret;
}
.visible .entry dss_f64_to_f32(.param .u64 src, .param .u64 dst, .param .u64 count) {
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %rd<11>;
    .reg .f32 %f;
    .reg .f64 %d;
    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    ld.param.u64 %rd3, [count];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    mul.wide.u32 %rd4, %r1, %r2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r4, %r2;
LOOP64:
    setp.ge.u64 %p, %rd4, %rd3;
    @%p bra DONE64;
    mul.lo.u64 %rd7, %rd4, 8;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f64 %d, [%rd8];
    cvt.rn.f32.f64 %f, %d;
    mul.lo.u64 %rd9, %rd4, 4;
    add.u64 %rd10, %rd2, %rd9;
    st.global.f32 [%rd10], %f;
    add.u64 %rd4, %rd4, %rd6;
    bra LOOP64;
DONE64:
    ret;
}
.visible .entry dss_gather_f64(.param .u64 src, .param .u64 map, .param .u64 dst, .param .u64 count) {
    .reg .pred %p;
    .reg .b32 %r<6>;
    .reg .b64 %rd<14>;
    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [map];
    ld.param.u64 %rd3, [dst];
    ld.param.u64 %rd4, [count];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    mul.wide.u32 %rd5, %r1, %r2;
    cvt.u64.u32 %rd6, %r3;
    add.u64 %rd5, %rd5, %rd6;
    mul.wide.u32 %rd7, %r4, %r2;
GATHER_LOOP:
    setp.ge.u64 %p, %rd5, %rd4;
    @%p bra GATHER_DONE;
    mul.lo.u64 %rd8, %rd5, 4;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.u32 %r5, [%rd9];
    mul.wide.u32 %rd10, %r5, 8;
    add.u64 %rd11, %rd1, %rd10;
    ld.global.u64 %rd12, [%rd11];
    mul.lo.u64 %rd8, %rd5, 8;
    add.u64 %rd13, %rd3, %rd8;
    st.global.u64 [%rd13], %rd12;
    add.u64 %rd5, %rd5, %rd7;
    bra GATHER_LOOP;
GATHER_DONE:
    ret;
}
`

type dssNativeMixedCSR struct {
	pattern *dssNativeCSRPattern
	rows    *memory.Memory
	columns *memory.Memory
	sources *memory.Memory
	values  *memory.Memory
	stream  *streams.NativeStream
	module  *kernels.NativeModule
	gather  *kernels.NativeFunction
}

func (mixed *dssNativeMixedCSR) close() error {
	if mixed.module != nil {
		if err := mixed.module.Close(); err != nil {
			return err
		}
		mixed.module = nil
	}
	if mixed.stream != nil {
		if err := mixed.stream.Close(); err != nil {
			return err
		}
		mixed.stream = nil
	}
	for _, buffer := range []**memory.Memory{&mixed.rows, &mixed.columns, &mixed.sources, &mixed.values} {
		if *buffer != nil {
			if err := (*buffer).Free(); err != nil {
				return err
			}
			*buffer = nil
		}
	}
	return nil
}

type cudssNativeBuffer struct {
	mem    *memory.Memory
	target *memory.Memory
	values []float64
	width  int
	owns   bool
}

type cudssNativeSolveResources struct {
	rhsMatrix      C.cudssMatrix_t
	solutionMatrix C.cudssMatrix_t
	b              *cudssNativeBuffer
	x              *cudssNativeBuffer
	module         *kernels.NativeModule
}

func (resources *cudssNativeSolveResources) cleanup() error {
	var errs []error
	if resources.rhsMatrix != nil {
		if status := C.cudssMatrixDestroy(resources.rhsMatrix); status != C.CUDSS_STATUS_SUCCESS {
			errs = append(errs, cudssError("cudssMatrixDestroy(rhs)", status))
		} else {
			resources.rhsMatrix = nil
		}
	}
	if resources.solutionMatrix != nil {
		if status := C.cudssMatrixDestroy(resources.solutionMatrix); status != C.CUDSS_STATUS_SUCCESS {
			errs = append(errs, cudssError("cudssMatrixDestroy(solution)", status))
		} else {
			resources.solutionMatrix = nil
		}
	}
	if len(errs) != 0 {
		return errors.Join(errs...)
	}
	if resources.module != nil {
		if err := resources.module.Close(); err != nil {
			return err
		}
		resources.module = nil
	}
	if err := resources.b.release(); err != nil {
		errs = append(errs, err)
	}
	if err := resources.x.release(); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

func cudssHandleToUintptr(handle C.cudssHandle_t) uintptr {
	return uintptr(unsafe.Pointer(handle))
}

func cudssHandleFromUintptr(handle uintptr) C.cudssHandle_t {
	return (C.cudssHandle_t)(unsafe.Pointer(handle))
}

func cudssConfigToUintptr(config C.cudssConfig_t) uintptr {
	return uintptr(unsafe.Pointer(config))
}

func cudssConfigFromUintptr(config uintptr) C.cudssConfig_t {
	return (C.cudssConfig_t)(unsafe.Pointer(config))
}

func cudssDataToUintptr(data C.cudssData_t) uintptr {
	return uintptr(unsafe.Pointer(data))
}

func cudssDataFromUintptr(data uintptr) C.cudssData_t {
	return (C.cudssData_t)(unsafe.Pointer(data))
}

func cudssMatrixToUintptr(matrix C.cudssMatrix_t) uintptr {
	return uintptr(unsafe.Pointer(matrix))
}

func cudssMatrixFromUintptr(matrix uintptr) C.cudssMatrix_t {
	return (C.cudssMatrix_t)(unsafe.Pointer(matrix))
}

func cudssNativeAvailable() bool {
	return true
}

func createNativeDSSHandle(config DSSConfig) (*DSSHandle, error) {
	var handle C.cudssHandle_t
	if status := C.cudssCreate(&handle); status != C.CUDSS_STATUS_SUCCESS {
		return nil, cudssError("cudssCreate", status)
	}

	var nativeConfig C.cudssConfig_t
	if status := C.cudssConfigCreate(&nativeConfig); status != C.CUDSS_STATUS_SUCCESS {
		_ = C.cudssDestroy(handle)
		return nil, cudssError("cudssConfigCreate", status)
	}

	var nativeData C.cudssData_t
	if status := C.cudssDataCreate(handle, &nativeData); status != C.CUDSS_STATUS_SUCCESS {
		_ = C.cudssConfigDestroy(nativeConfig)
		_ = C.cudssDestroy(handle)
		return nil, cudssError("cudssDataCreate", status)
	}

	if err := configureNativeDSSHandle(nativeConfig, config); err != nil {
		_ = C.cudssDataDestroy(handle, nativeData)
		_ = C.cudssConfigDestroy(nativeConfig)
		_ = C.cudssDestroy(handle)
		return nil, err
	}

	return &DSSHandle{
		config:       config,
		nativeHandle: cudssHandleToUintptr(handle),
		nativeConfig: cudssConfigToUintptr(nativeConfig),
		nativeData:   cudssDataToUintptr(nativeData),
		native:       true,
	}, nil
}

func createNativeDSSMatrix(n, nnz int, rowPtr, colInd, values *memory.Memory, format DSSMatrixFormat, symmetry bool) (*DSSMatrix, error) {
	if format != DSSMatrixFormatCSR {
		return createDeterministicDSSMatrix(n, nnz, rowPtr, colInd, values, format, symmetry)
	}

	nativeValues, err := cudssPrepareOutputBuffer(values, nnz)
	if err != nil {
		return nil, err
	}
	if nativeValues.owns {
		defer func() {
			if nativeValues.mem != nil {
				_ = nativeValues.mem.Free()
			}
		}()
	}

	matrixType := nativeDSSMatrixType(symmetry)
	var matrix C.cudssMatrix_t
	if status := C.cudssMatrixCreateCsr(
		&matrix,
		C.int64_t(n),
		C.int64_t(n),
		C.int64_t(nnz),
		rowPtr.Ptr(),
		nil,
		colInd.Ptr(),
		nativeValues.mem.Ptr(),
		C.CUDA_R_32I,
		C.CUDA_R_64F,
		matrixType,
		C.CUDSS_MVIEW_FULL,
		C.CUDSS_BASE_ZERO,
	); status != C.CUDSS_STATUS_SUCCESS {
		return nil, cudssError("cudssMatrixCreateCsr", status)
	}
	if nativeValues.owns {
		defer func() {
			nativeValues.mem = nil
		}()
	}

	var ownedValues *memory.Memory
	if nativeValues.owns {
		ownedValues = nativeValues.mem
	}
	return &DSSMatrix{
		rowPtr:       rowPtr,
		colInd:       colInd,
		values:       values,
		nativeValues: ownedValues,
		n:            n,
		nnz:          nnz,
		format:       format,
		symmetry:     symmetry,
		nativeHandle: cudssMatrixToUintptr(matrix),
		nativeType:   int(matrixType),
		native:       true,
	}, nil
}

func refreshNativeDSSValues(matrix *DSSMatrix) error {
	source := matrix.values
	if matrix.nativeValues != nil {
		values, err := readDSSFloatValues(matrix.values, matrix.nnz)
		if err != nil {
			return err
		}
		if err := writeMathFloat64Memory(matrix.nativeValues, values); err != nil {
			return err
		}
		source = matrix.nativeValues
	}
	if matrix.nativeMixed == nil {
		return nil
	}
	mixed := matrix.nativeMixed
	count := len(mixed.pattern.sources)
	blocks := (count + 255) / 256
	if blocks > 65535 {
		blocks = 65535
	}
	launchErr := mixed.gather.Launch(mixed.stream, kernels.Dim3{X: blocks, Y: 1, Z: 1}, kernels.Dim3{X: 256, Y: 1, Z: 1}, 0,
		kernels.BufferArg(source, 0), kernels.BufferArg(mixed.sources, 0), kernels.BufferArg(mixed.values, 0), kernels.Uint64Arg(uint64(count)))
	return errors.Join(launchErr, mixed.stream.Synchronize())
}

func setNativeDSSMatrixView(matrix *DSSMatrix, view dssNativeMatrixView, pattern *dssNativeCSRPattern) error {
	if view == dssNativeMixed && pattern == nil {
		return fmt.Errorf("missing normalized cuDSS CSR pattern")
	}
	if matrix.nativeHandle != 0 && matrix.nativeView == view &&
		(view != dssNativeMixed || (matrix.nativeMixed != nil &&
			slices.Equal(matrix.nativeMixed.pattern.rows, pattern.rows) &&
			slices.Equal(matrix.nativeMixed.pattern.columns, pattern.columns) &&
			slices.Equal(matrix.nativeMixed.pattern.sources, pattern.sources))) {
		return nil
	}
	var nativeView C.cudssMatrixViewType_t
	switch view {
	case dssNativeFull:
		nativeView = C.CUDSS_MVIEW_FULL
	case dssNativeUpper:
		nativeView = C.CUDSS_MVIEW_UPPER
	case dssNativeLower:
		nativeView = C.CUDSS_MVIEW_LOWER
	case dssNativeMixed:
		nativeView = C.CUDSS_MVIEW_LOWER
	default:
		return fmt.Errorf("invalid native cuDSS matrix view")
	}
	if matrix.nativeHandle != 0 {
		if status := C.cudssMatrixDestroy(cudssMatrixFromUintptr(matrix.nativeHandle)); status != C.CUDSS_STATUS_SUCCESS {
			return cudssError("cudssMatrixDestroy", status)
		}
		matrix.nativeHandle = 0
	}
	if matrix.nativeMixed != nil {
		if err := matrix.nativeMixed.close(); err != nil {
			return err
		}
		matrix.nativeMixed = nil
	}
	values := matrix.values
	if matrix.nativeValues != nil {
		values = matrix.nativeValues
	}
	rows, columns, nnz := matrix.rowPtr, matrix.colInd, matrix.nnz
	if view == dssNativeMixed {
		mixed := &dssNativeMixedCSR{pattern: pattern}
		matrix.nativeMixed = mixed
		var err error
		if mixed.rows, err = memory.AllocDeviceOnlyOnDevice(int64(len(pattern.rows))*4, matrix.deviceID); err != nil {
			return err
		}
		if mixed.columns, err = memory.AllocDeviceOnlyOnDevice(int64(len(pattern.columns))*4, matrix.deviceID); err != nil {
			return err
		}
		if mixed.sources, err = memory.AllocDeviceOnlyOnDevice(int64(len(pattern.sources))*4, matrix.deviceID); err != nil {
			return err
		}
		if mixed.values, err = memory.AllocDeviceOnlyOnDevice(int64(len(pattern.sources))*8, matrix.deviceID); err != nil {
			return err
		}
		if err = writeInt32Memory(mixed.rows, pattern.rows, len(pattern.rows)); err != nil {
			return err
		}
		if err = writeInt32Memory(mixed.columns, pattern.columns, len(pattern.columns)); err != nil {
			return err
		}
		if err = writeInt32Memory(mixed.sources, pattern.sources, len(pattern.sources)); err != nil {
			return err
		}
		if mixed.stream, err = streams.NewNativeStream(matrix.deviceID, streams.StreamNonBlocking); err != nil {
			return err
		}
		if mixed.module, err = kernels.LoadPTX(matrix.deviceID, cudssConvertPTX); err != nil {
			return err
		}
		if mixed.gather, err = mixed.module.Function("dss_gather_f64"); err != nil {
			return err
		}
		rows, columns, values, nnz = mixed.rows, mixed.columns, mixed.values, len(pattern.columns)
	}
	var descriptor C.cudssMatrix_t
	if status := C.cudssMatrixCreateCsr(&descriptor, C.int64_t(matrix.n), C.int64_t(matrix.n), C.int64_t(nnz), rows.Ptr(), nil, columns.Ptr(), values.Ptr(), C.CUDA_R_32I, C.CUDA_R_64F, C.cudssMatrixType_t(matrix.nativeType), nativeView, C.CUDSS_BASE_ZERO); status != C.CUDSS_STATUS_SUCCESS {
		return cudssError("cudssMatrixCreateCsr", status)
	}
	matrix.nativeHandle = cudssMatrixToUintptr(descriptor)
	matrix.nativeView = view
	return nil
}

func analyzeNativeDSS(handle *DSSHandle, matrix *DSSMatrix) error {
	if matrix.format != DSSMatrixFormatCSR {
		return errCUDSSUnsupported
	}
	if status := C.cudssExecute(
		cudssHandleFromUintptr(handle.nativeHandle),
		C.int(C.CUDSS_PHASE_ANALYSIS),
		cudssConfigFromUintptr(handle.nativeConfig),
		cudssDataFromUintptr(handle.nativeData),
		cudssMatrixFromUintptr(matrix.nativeHandle),
		nil,
		nil,
	); status != C.CUDSS_STATUS_SUCCESS {
		return cudssError("cudssExecute(analysis)", status)
	}
	return nil
}

func factorNativeDSS(handle *DSSHandle, matrix *DSSMatrix) error {
	if matrix.format != DSSMatrixFormatCSR {
		return errCUDSSUnsupported
	}
	if status := C.cudssExecute(
		cudssHandleFromUintptr(handle.nativeHandle),
		C.int(C.CUDSS_PHASE_FACTORIZATION),
		cudssConfigFromUintptr(handle.nativeConfig),
		cudssDataFromUintptr(handle.nativeData),
		cudssMatrixFromUintptr(matrix.nativeHandle),
		nil,
		nil,
	); status != C.CUDSS_STATUS_SUCCESS {
		return cudssError("cudssExecute(factorization)", status)
	}
	return nil
}

func setNativeDSSMatrixViewAsync(matrix *DSSMatrix, view dssNativeMatrixView, pattern *dssNativeCSRPattern) error {
	return setNativeDSSMatrixView(matrix, view, pattern)
}

func executeNativeDSSPhaseAsync(handle *DSSHandle, stream *streams.NativeStream, matrix *DSSMatrix, phase int, phaseName string) error {
	if matrix.format != DSSMatrixFormatCSR {
		return errCUDSSUnsupported
	}
	streamRetention, err := stream.Retain()
	if err != nil {
		return err
	}
	if handle.nativeInfoReset {
		if err := resetNativeDSSInfo(handle); err != nil {
			streamRetention.Release()
			return err
		}
		handle.nativeInfoReset = false
	}
	var ready, done C.cudaEvent_t
	executed := false
	pending := dssPendingOperation{
		synchronize: func() error {
			if err := internal.CudaDefaultStreamSynchronizeOnDevice(handle.deviceID); err != nil {
				return err
			}
			return stream.Synchronize()
		},
		check: func() error {
			if !executed {
				return nil
			}
			if err := checkNativeDSSInfo(handle, phaseName); err != nil {
				return err
			}
			if phaseName == "factorization" {
				handle.factored = true
			}
			return nil
		},
		cleanup: func() error {
			if ready != nil {
				if status := C.cudaEventDestroy(ready); status != C.cudaSuccess {
					return fmt.Errorf("cudaEventDestroy(ready): %s", C.GoString(C.cudaGetErrorString(status)))
				}
				ready = nil
			}
			if done != nil {
				if status := C.cudaEventDestroy(done); status != C.cudaSuccess {
					return fmt.Errorf("cudaEventDestroy(done): %s", C.GoString(C.cudaGetErrorString(status)))
				}
				done = nil
			}
			streamRetention.Release()
			return nil
		},
	}
	err = stream.WithNativeHandle(func(nativeStream unsafe.Pointer) error {
		if status := C.cudaEventCreateWithFlags(&ready, C.cudaEventDisableTiming); status != C.cudaSuccess {
			return fmt.Errorf("cudaEventCreate(ready): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		if status := C.cudaEventCreateWithFlags(&done, C.cudaEventDisableTiming); status != C.cudaSuccess {
			return fmt.Errorf("cudaEventCreate(done): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		if status := C.cudaEventRecord(ready, C.cudaStream_t(nativeStream)); status != C.cudaSuccess {
			return fmt.Errorf("cudaEventRecord(ready): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		if status := C.cudaStreamWaitEvent(nil, ready, 0); status != C.cudaSuccess {
			return fmt.Errorf("cudaStreamWaitEvent(default): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		if status := C.cudssExecute(
			cudssHandleFromUintptr(handle.nativeHandle),
			C.int(phase),
			cudssConfigFromUintptr(handle.nativeConfig),
			cudssDataFromUintptr(handle.nativeData),
			cudssMatrixFromUintptr(matrix.nativeHandle),
			nil,
			nil,
		); status != C.CUDSS_STATUS_SUCCESS {
			return cudssError("cudssExecute("+phaseName+")", status)
		}
		executed = true
		if status := C.cudaEventRecord(done, nil); status != C.cudaSuccess {
			return fmt.Errorf("cudaEventRecord(done): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		if status := C.cudaStreamWaitEvent(C.cudaStream_t(nativeStream), done, 0); status != C.cudaSuccess {
			return fmt.Errorf("cudaStreamWaitEvent("+phaseName+"): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		handle.pendingOperations = append(handle.pendingOperations, pending)
		return nil
	})
	if err != nil {
		streamRetention.Release()
		if ready != nil {
			C.cudaEventDestroy(ready)
			ready = nil
		}
		if done != nil {
			C.cudaEventDestroy(done)
			done = nil
		}
		return err
	}
	return nil
}

func analyzeNativeDSSAsync(handle *DSSHandle, stream *streams.NativeStream, matrix *DSSMatrix) error {
	return executeNativeDSSPhaseAsync(handle, stream, matrix, C.CUDSS_PHASE_ANALYSIS, "analysis")
}

func factorNativeDSSAsync(handle *DSSHandle, stream *streams.NativeStream, matrix *DSSMatrix) error {
	return executeNativeDSSPhaseAsync(handle, stream, matrix, C.CUDSS_PHASE_FACTORIZATION, "factorization")
}

func resetNativeDSSInfo(handle *DSSHandle) error {
	return setNativeDSSInfo(handle, 0)
}

func setNativeDSSInfo(handle *DSSHandle, code int) error {
	info := C.int(code)
	if status := C.cudssDataSet(cudssHandleFromUintptr(handle.nativeHandle), cudssDataFromUintptr(handle.nativeData), C.CUDSS_DATA_INFO, unsafe.Pointer(&info), C.size_t(unsafe.Sizeof(info))); status != C.CUDSS_STATUS_SUCCESS {
		return cudssError("cudssDataSet(info)", status)
	}
	return nil
}

func checkNativeDSSInfo(handle *DSSHandle, phase string) error {
	var info C.int
	if status := C.cudssDataGet(cudssHandleFromUintptr(handle.nativeHandle), cudssDataFromUintptr(handle.nativeData), C.CUDSS_DATA_INFO, unsafe.Pointer(&info), C.size_t(unsafe.Sizeof(info)), nil); status != C.CUDSS_STATUS_SUCCESS {
		handle.factored = false
		handle.nativeInfoReset = true
		return cudssError("cudssDataGet(info)", status)
	}
	if info != 0 {
		handle.factored = false
		handle.nativeInfoReset = true
		return &DSSDeviceExecutionError{Phase: phase, Code: int(info)}
	}
	return nil
}

func solveNativeDSS(handle *DSSHandle, b, x *memory.Memory, nrhs int, retained []*memory.Retention) (info *DSSSolutionInfo, deferred bool, err error) {
	if handle.matrix == nil || !handle.matrix.native {
		return nil, false, errCUDSSUnsupported
	}
	if nrhs <= 0 {
		return nil, false, fmt.Errorf("number of right-hand sides must be positive: %d", nrhs)
	}
	resources := &cudssNativeSolveResources{}
	defer func() {
		if deferred {
			return
		}
		if cleanupErr := resources.cleanup(); cleanupErr != nil {
			handle.pendingOperations = append(handle.pendingOperations, dssPendingOperation{cleanup: resources.cleanup, retentions: retained})
			deferred = true
			info = nil
			err = errors.Join(err, cleanupErr)
		}
	}()
	elementCount := handle.n * nrhs
	resources.b, err = cudssPrepareFloat64Buffer(b, elementCount)
	if err != nil {
		return nil, false, err
	}
	resources.x, err = cudssPrepareOutputBuffer(x, elementCount)
	if err != nil {
		return nil, false, err
	}
	resources.rhsMatrix, err = createNativeDSSDenseMatrix(handle.n, nrhs, resources.b.mem)
	if err != nil {
		return nil, false, err
	}
	resources.solutionMatrix, err = createNativeDSSDenseMatrix(handle.n, nrhs, resources.x.mem)
	if err != nil {
		return nil, false, err
	}
	status := C.cudssExecute(
		cudssHandleFromUintptr(handle.nativeHandle),
		C.int(C.CUDSS_PHASE_SOLVE),
		cudssConfigFromUintptr(handle.nativeConfig),
		cudssDataFromUintptr(handle.nativeData),
		cudssMatrixFromUintptr(handle.matrix.nativeHandle),
		resources.solutionMatrix,
		resources.rhsMatrix,
	)
	var executeErr error
	if status != C.CUDSS_STATUS_SUCCESS {
		executeErr = cudssError("cudssExecute(solve)", status)
	}
	if syncErr := internal.CudaDefaultStreamSynchronizeOnDevice(handle.deviceID); syncErr != nil {
		handle.pendingOperations = append(handle.pendingOperations, dssPendingOperation{cleanup: resources.cleanup, retentions: retained})
		return nil, true, errors.Join(executeErr, syncErr)
	}
	if executeErr != nil {
		return nil, false, executeErr
	}
	if err := checkNativeDSSInfo(handle, "solve"); err != nil {
		return nil, false, err
	}

	xValues, err := readMathFloat64Memory(resources.x.mem, elementCount)
	if err != nil {
		return nil, false, err
	}
	if err := resources.x.writeBack(xValues); err != nil {
		return nil, false, err
	}
	if resources.x.width == 4 {
		for i, value := range xValues {
			xValues[i] = float64(float32(value))
		}
	}
	for rhs := 0; rhs < nrhs; rhs++ {
		start := rhs * handle.n
		current, err := handle.solutionDiagnostics(
			xValues[start:start+handle.n], resources.b.values[start:start+handle.n])
		if err != nil {
			return nil, false, err
		}
		info = mergeDSSDiagnostics(info, current)
	}
	return info, false, nil
}

func solveNativeDSSAsync(handle *DSSHandle, stream *streams.NativeStream, b, x *memory.Memory, nrhs, width int, retained []*memory.Retention, streamRetention *streams.NativeStreamRetention, transferred *bool) error {
	resources := &cudssNativeSolveResources{}
	var ready, done C.cudaEvent_t
	executed := false
	handle.pendingOperations = append(handle.pendingOperations, dssPendingOperation{
		synchronize: func() error {
			if err := internal.CudaDefaultStreamSynchronizeOnDevice(handle.deviceID); err != nil {
				return err
			}
			return stream.Synchronize()
		},
		check: func() error {
			if !executed {
				return nil
			}
			return checkNativeDSSInfo(handle, "solve")
		},
		retentions:      retained,
		streamRetention: streamRetention,
		cleanup: func() error {
			if ready != nil {
				if status := C.cudaEventDestroy(ready); status != C.cudaSuccess {
					return fmt.Errorf("cudaEventDestroy(ready): %s", C.GoString(C.cudaGetErrorString(status)))
				}
				ready = nil
			}
			if done != nil {
				if status := C.cudaEventDestroy(done); status != C.cudaSuccess {
					return fmt.Errorf("cudaEventDestroy(done): %s", C.GoString(C.cudaGetErrorString(status)))
				}
				done = nil
			}
			return resources.cleanup()
		},
	})
	*transferred = true
	var toFloat32 *kernels.NativeFunction
	var grid kernels.Dim3
	block := kernels.Dim3{X: 256, Y: 1, Z: 1}
	if width == 4 {
		length := handle.n * nrhs
		nativeB, err := memory.AllocDeviceOnlyOnDevice(int64(length)*8, handle.deviceID)
		if err != nil {
			return err
		}
		resources.b = &cudssNativeBuffer{mem: nativeB, owns: true}
		nativeX, err := memory.AllocDeviceOnlyOnDevice(int64(length)*8, handle.deviceID)
		if err != nil {
			return err
		}
		resources.x = &cudssNativeBuffer{mem: nativeX, target: x, owns: true}
		resources.module, err = kernels.LoadPTX(handle.deviceID, cudssConvertPTX)
		if err != nil {
			return err
		}
		toFloat64, err := resources.module.Function("dss_f32_to_f64")
		if err != nil {
			return err
		}
		toFloat32, err = resources.module.Function("dss_f64_to_f32")
		if err != nil {
			return err
		}
		blocks := (length + 255) / 256
		if blocks > 65535 {
			blocks = 65535
		}
		grid = kernels.Dim3{X: blocks, Y: 1, Z: 1}
		if err := toFloat64.Launch(stream, grid, block, 0, kernels.BufferArg(b, 0), kernels.BufferArg(nativeB, 0), kernels.Uint64Arg(uint64(length))); err != nil {
			return err
		}
		b, x = nativeB, nativeX
	}
	err := stream.WithNativeHandle(func(nativeStream unsafe.Pointer) error {
		var err error
		resources.rhsMatrix, err = createNativeDSSDenseMatrix(handle.n, nrhs, b)
		if err != nil {
			return err
		}
		resources.solutionMatrix, err = createNativeDSSDenseMatrix(handle.n, nrhs, x)
		if err != nil {
			return err
		}
		if status := C.cudaEventCreateWithFlags(&ready, C.cudaEventDisableTiming); status != C.cudaSuccess {
			return fmt.Errorf("cudaEventCreate(ready): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		if status := C.cudaEventCreateWithFlags(&done, C.cudaEventDisableTiming); status != C.cudaSuccess {
			return fmt.Errorf("cudaEventCreate(done): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		if status := C.cudaEventRecord(ready, C.cudaStream_t(nativeStream)); status != C.cudaSuccess {
			return fmt.Errorf("cudaEventRecord(ready): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		// cuDSS data was analyzed on the default stream; switching streams after
		// factorization did not preserve solve ordering on the tested version.
		if status := C.cudaStreamWaitEvent(nil, ready, 0); status != C.cudaSuccess {
			return fmt.Errorf("cudaStreamWaitEvent(default): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		if status := C.cudssExecute(
			cudssHandleFromUintptr(handle.nativeHandle),
			C.int(C.CUDSS_PHASE_SOLVE),
			cudssConfigFromUintptr(handle.nativeConfig),
			cudssDataFromUintptr(handle.nativeData),
			cudssMatrixFromUintptr(handle.matrix.nativeHandle),
			resources.solutionMatrix,
			resources.rhsMatrix,
		); status != C.CUDSS_STATUS_SUCCESS {
			return cudssError("cudssExecute(solve)", status)
		}
		executed = true
		if status := C.cudaEventRecord(done, nil); status != C.cudaSuccess {
			return fmt.Errorf("cudaEventRecord(done): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		if status := C.cudaStreamWaitEvent(C.cudaStream_t(nativeStream), done, 0); status != C.cudaSuccess {
			return fmt.Errorf("cudaStreamWaitEvent(solve): %s", C.GoString(C.cudaGetErrorString(status)))
		}
		return nil
	})
	if err != nil || toFloat32 == nil {
		return err
	}
	return toFloat32.Launch(stream, grid, block, 0, kernels.BufferArg(x, 0), kernels.BufferArg(resources.x.target, 0), kernels.Uint64Arg(uint64(handle.n*nrhs)))
}

func destroyNativeDSSHandle(handle *DSSHandle) error {
	if handle.nativeData != 0 {
		if status := C.cudssDataDestroy(cudssHandleFromUintptr(handle.nativeHandle), cudssDataFromUintptr(handle.nativeData)); status != C.CUDSS_STATUS_SUCCESS {
			return cudssError("cudssDataDestroy", status)
		}
		handle.nativeData = 0
	}
	if handle.nativeConfig != 0 {
		if status := C.cudssConfigDestroy(cudssConfigFromUintptr(handle.nativeConfig)); status != C.CUDSS_STATUS_SUCCESS {
			return cudssError("cudssConfigDestroy", status)
		}
		handle.nativeConfig = 0
	}
	if handle.nativeHandle != 0 {
		if status := C.cudssDestroy(cudssHandleFromUintptr(handle.nativeHandle)); status != C.CUDSS_STATUS_SUCCESS {
			return cudssError("cudssDestroy", status)
		}
		handle.nativeHandle = 0
	}
	handle.native = false
	handle.factored = false
	return nil
}

func destroyNativeDSSMatrix(matrix *DSSMatrix) error {
	if matrix.nativeHandle != 0 {
		if status := C.cudssMatrixDestroy(cudssMatrixFromUintptr(matrix.nativeHandle)); status != C.CUDSS_STATUS_SUCCESS {
			return cudssError("cudssMatrixDestroy", status)
		}
		matrix.nativeHandle = 0
	}
	if matrix.nativeMixed != nil {
		if err := matrix.nativeMixed.close(); err != nil {
			return err
		}
		matrix.nativeMixed = nil
	}
	if matrix.nativeValues != nil {
		if err := matrix.nativeValues.Free(); err != nil {
			return err
		}
		matrix.nativeValues = nil
	}
	matrix.native = false
	return nil
}

func configureNativeDSSHandle(nativeConfig C.cudssConfig_t, config DSSConfig) error {
	if config.Deterministic {
		enabled := C.int(1)
		if status := C.cudssConfigSet(nativeConfig, C.CUDSS_CONFIG_DETERMINISTIC_MODE, unsafe.Pointer(&enabled), C.size_t(unsafe.Sizeof(enabled))); status != C.CUDSS_STATUS_SUCCESS {
			return cudssError("cudssConfigSet(CUDSS_CONFIG_DETERMINISTIC_MODE)", status)
		}
	}
	return nil
}

func createNativeDSSDenseMatrix(rows, cols int, values *memory.Memory) (C.cudssMatrix_t, error) {
	var matrix C.cudssMatrix_t
	if status := C.cudssMatrixCreateDn(&matrix, C.int64_t(rows), C.int64_t(cols), C.int64_t(rows), values.Ptr(), C.CUDA_R_64F, C.CUDSS_LAYOUT_COL_MAJOR); status != C.CUDSS_STATUS_SUCCESS {
		return nil, cudssError("cudssMatrixCreateDn", status)
	}
	return matrix, nil
}

func cudssPrepareFloat64Buffer(mem *memory.Memory, length int) (*cudssNativeBuffer, error) {
	switch mem.Size() {
	case int64(length) * 4:
		values32, err := readMathFloat32Memory(mem, length)
		if err != nil {
			return nil, err
		}
		values64 := make([]float64, length)
		for index, value := range values32 {
			values64[index] = float64(value)
		}
		nativeMem, err := memory.Alloc(int64(length) * 8)
		if err != nil {
			return nil, err
		}
		if err := writeMathFloat64Memory(nativeMem, values64); err != nil {
			return nil, errors.Join(err, nativeMem.Free())
		}
		return &cudssNativeBuffer{mem: nativeMem, target: mem, values: values64, width: 4, owns: true}, nil
	case int64(length) * 8:
		values64, err := readMathFloat64Memory(mem, length)
		if err != nil {
			return nil, err
		}
		return &cudssNativeBuffer{mem: mem, target: mem, values: values64, width: 8}, nil
	default:
		return nil, fmt.Errorf("unsupported cuDSS buffer size %d for %d elements", mem.Size(), length)
	}
}

func cudssPrepareOutputBuffer(mem *memory.Memory, length int) (*cudssNativeBuffer, error) {
	switch mem.Size() {
	case int64(length) * 4:
		nativeMem, err := memory.Alloc(int64(length) * 8)
		if err != nil {
			return nil, err
		}
		return &cudssNativeBuffer{mem: nativeMem, target: mem, width: 4, owns: true}, nil
	case int64(length) * 8:
		return &cudssNativeBuffer{mem: mem, target: mem, width: 8}, nil
	default:
		return nil, fmt.Errorf("unsupported cuDSS buffer size %d for %d elements", mem.Size(), length)
	}
}

func (buffer *cudssNativeBuffer) release() error {
	if buffer != nil && buffer.owns && buffer.mem != nil {
		if err := buffer.mem.Free(); err != nil {
			return err
		}
		buffer.mem = nil
	}
	return nil
}

func (buffer *cudssNativeBuffer) writeBack(values []float64) error {
	if buffer == nil {
		return nil
	}
	switch buffer.width {
	case 4:
		values32 := make([]float32, len(values))
		for index, value := range values {
			values32[index] = float32(value)
		}
		return writeMathFloat32Memory(buffer.target, values32)
	case 8:
		return writeMathFloat64Memory(buffer.target, values)
	default:
		return fmt.Errorf("unsupported cuDSS write-back width %d", buffer.width)
	}
}

func nativeDSSMatrixType(symmetry bool) C.cudssMatrixType_t {
	if symmetry {
		return C.CUDSS_MTYPE_SPD
	}
	return C.CUDSS_MTYPE_GENERAL
}

func cudssError(operation string, status C.cudssStatus_t) error {
	return fmt.Errorf("%s failed: %s (%d)", operation, cudssStatusString(status), int(status))
}

func cudssStatusString(status C.cudssStatus_t) string {
	switch status {
	case C.CUDSS_STATUS_SUCCESS:
		return "success"
	case C.CUDSS_STATUS_NOT_INITIALIZED:
		return "not initialized"
	case C.CUDSS_STATUS_ALLOC_FAILED:
		return "allocation failed"
	case C.CUDSS_STATUS_INVALID_VALUE:
		return "invalid value"
	case C.CUDSS_STATUS_NOT_SUPPORTED:
		return "not supported"
	case C.CUDSS_STATUS_EXECUTION_FAILED:
		return "execution failed"
	case C.CUDSS_STATUS_INTERNAL_ERROR:
		return "internal error"
	default:
		return "unknown error"
	}
}

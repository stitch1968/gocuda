//go:build cuda

package libraries

/*
#cgo linux CFLAGS: -I/usr/local/cuda/include -I/opt/cuda/include
#cgo windows CFLAGS: -I"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1/include" -I"C:/Program Files/NVIDIA cuTensor/v2.5/include" -I"C:/Program Files/NVIDIA cuTENSOR/v2.5/include" -I"D:/NVIDIA/include"
#cgo linux LDFLAGS: -L/usr/local/cuda/lib64 -L/opt/cuda/lib64 -lcutensor -lcublas
#cgo windows LDFLAGS: -L${SRCDIR}/../lib_mingw -lcutensor -lcublas

#include <cuda_runtime.h>
#include <cublas_v2.h>
// cuTENSOR exports compute descriptors as data, not functions. MinGW needs
// dllimport here; cgo must read the values through C rather than C globals.
#ifdef _WIN32
#define CUTENSOR_EXTERN __declspec(dllimport) extern
#endif
#include <cutensor.h>

static cutensorComputeDescriptor_t gocuda_cutensor_compute_32f(void) {
	return CUTENSOR_COMPUTE_DESC_32F;
}

static cutensorComputeDescriptor_t gocuda_cutensor_compute_64f(void) {
	return CUTENSOR_COMPUTE_DESC_64F;
}
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"unsafe"

	"github.com/stitch1968/gocuda/internal"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func newCuTensorNativeWork(handle *CuTensorHandle) *cuTensorNativeWork {
	return &cuTensorNativeWork{
		synchronize: func() error { return internal.CudaDefaultStreamSynchronizeOnDevice(handle.deviceID) },
	}
}

func newCuTensorStreamWork(handle *CuTensorHandle, stream *streams.NativeStream) (*cuTensorNativeWork, error) {
	work := newCuTensorNativeWork(handle)
	if stream != nil {
		retention, err := stream.Retain()
		if err != nil {
			return nil, err
		}
		work.cleanup = append(work.cleanup, func() error {
			retention.Release()
			return nil
		})
		work.synchronize = stream.Synchronize
	}
	return work, nil
}

func (handle *CuTensorHandle) finishCuTensorSubmission(work *cuTensorNativeWork, stream *streams.NativeStream) error {
	if stream != nil && work.needsSync {
		handle.pending = work
		return nil
	}
	return handle.finishNativeWork(work)
}

func trackCuTensorDescriptor(work *cuTensorNativeWork, desc C.cutensorTensorDescriptor_t) {
	work.cleanup = append(work.cleanup, func() error {
		if status := C.cutensorDestroyTensorDescriptor(desc); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroyTensorDescriptor", status)
		}
		return nil
	})
}

func trackCuTensorOperation(work *cuTensorNativeWork, desc C.cutensorOperationDescriptor_t) {
	work.cleanup = append(work.cleanup, func() error {
		if status := C.cutensorDestroyOperationDescriptor(desc); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroyOperationDescriptor", status)
		}
		return nil
	})
}

func trackCuTensorPlan(work *cuTensorNativeWork, pref C.cutensorPlanPreference_t, plan C.cutensorPlan_t) {
	work.cleanup = append(work.cleanup, func() error {
		if status := C.cutensorDestroyPlanPreference(pref); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroyPlanPreference", status)
		}
		return nil
	}, func() error {
		if status := C.cutensorDestroyPlan(plan); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroyPlan", status)
		}
		return nil
	})
}

func cutensorHandleToUintptr(handle C.cutensorHandle_t) uintptr {
	return uintptr(unsafe.Pointer(handle))
}

func cutensorHandleFromUintptr(handle uintptr) C.cutensorHandle_t {
	return (C.cutensorHandle_t)(unsafe.Pointer(handle))
}

func cutensorPlanToUintptr(plan C.cutensorPlan_t) uintptr {
	return uintptr(unsafe.Pointer(plan))
}

func cutensorPlanFromUintptr(plan uintptr) C.cutensorPlan_t {
	return (C.cutensorPlan_t)(unsafe.Pointer(plan))
}

func cutensorPlanPreferenceToUintptr(planPref C.cutensorPlanPreference_t) uintptr {
	return uintptr(unsafe.Pointer(planPref))
}

func cutensorPlanPreferenceFromUintptr(planPref uintptr) C.cutensorPlanPreference_t {
	return (C.cutensorPlanPreference_t)(unsafe.Pointer(planPref))
}

func cutensorOperationDescriptorToUintptr(desc C.cutensorOperationDescriptor_t) uintptr {
	return uintptr(unsafe.Pointer(desc))
}

func cutensorOperationDescriptorFromUintptr(desc uintptr) C.cutensorOperationDescriptor_t {
	return (C.cutensorOperationDescriptor_t)(unsafe.Pointer(desc))
}

func cutensorTensorDescriptorToUintptr(desc C.cutensorTensorDescriptor_t) uintptr {
	return uintptr(unsafe.Pointer(desc))
}

func cutensorTensorDescriptorFromUintptr(desc uintptr) C.cutensorTensorDescriptor_t {
	return (C.cutensorTensorDescriptor_t)(unsafe.Pointer(desc))
}

func cutensorNativeAvailable() bool {
	return true
}

func createNativeCuTensorHandle() (*CuTensorHandle, error) {
	var nativeHandle C.cutensorHandle_t
	if status := C.cutensorCreate(&nativeHandle); status != C.CUTENSOR_STATUS_SUCCESS {
		return nil, cutensorError("cutensorCreate", status)
	}

	return &CuTensorHandle{
		planCache:    make(map[string]*TensorPlan),
		descriptors:  make([]*CuTensorDescriptor, 0),
		computeType:  TensorFloat32,
		mathMode:     TensorMathDefault,
		nativeHandle: cutensorHandleToUintptr(nativeHandle),
		native:       true,
	}, nil
}

func executeNativeTensorContraction(handle *CuTensorHandle, desc *ContractionDescriptor, tensorA, tensorB, tensorC *memory.Memory) error {
	if !cutensorNativeDescriptorsSupported(desc.TensorA, desc.TensorB, desc.TensorC) {
		return errCuTensorUnsupported
	}
	plan, err := buildNativeContractionPlan(handle, desc.TensorA, desc.ModesA, desc.TensorB, desc.ModesB, desc.TensorC, desc.ModesC, desc.Algorithm)
	if err != nil {
		return err
	}
	return executeNativeContractionPlanWithCleanup(handle, plan, desc.Alpha, tensorA, tensorB, desc.Beta, tensorC, true)
}

func executeNativeTensorContractionAsync(handle *CuTensorHandle, stream *streams.NativeStream, desc *ContractionDescriptor, tensorA, tensorB, tensorC *memory.Memory) error {
	if !cutensorNativeDescriptorsSupported(desc.TensorA, desc.TensorB, desc.TensorC) {
		return errCuTensorUnsupported
	}
	plan, err := buildNativeContractionPlan(handle, desc.TensorA, desc.ModesA, desc.TensorB, desc.ModesB, desc.TensorC, desc.ModesC, desc.Algorithm)
	if err != nil {
		return err
	}
	return executeNativeContractionPlanOnStream(handle, stream, plan, desc.Alpha, tensorA, tensorB, desc.Beta, tensorC, true)
}

func executeNativeTensorElementwise(handle *CuTensorHandle, descA *CuTensorDescriptor, tensorA *memory.Memory, descB *CuTensorDescriptor, tensorB *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, alpha, beta, gamma float64, multiply bool) error {
	return executeNativeTensorElementwiseOnStream(handle, nil, descA, tensorA, descB, tensorB, descC, tensorC, alpha, beta, gamma, multiply)
}

func executeNativeTensorElementwiseAsync(handle *CuTensorHandle, stream *streams.NativeStream, descA *CuTensorDescriptor, tensorA *memory.Memory, descB *CuTensorDescriptor, tensorB *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, alpha, beta, gamma float64, multiply bool) error {
	return executeNativeTensorElementwiseOnStream(handle, stream, descA, tensorA, descB, tensorB, descC, tensorC, alpha, beta, gamma, multiply)
}

func executeNativeTensorElementwiseOnStream(handle *CuTensorHandle, stream *streams.NativeStream, descA *CuTensorDescriptor, tensorA *memory.Memory, descB *CuTensorDescriptor, tensorB *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, alpha, beta, gamma float64, multiply bool) (err error) {
	if !cutensorNativeDescriptorsSupported(descA, descB, descC) {
		return errCuTensorUnsupported
	}
	if len(descA.dimensions) != len(descB.dimensions) || len(descA.dimensions) != len(descC.dimensions) {
		return fmt.Errorf("elementwise tensor ranks must match")
	}
	computeDesc, err := cutensorComputeDescriptor(descC.dataType)
	if err != nil {
		return err
	}
	work, err := newCuTensorStreamWork(handle, stream)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, handle.finishCuTensorSubmission(work, stream)) }()
	if err := work.retain(tensorA, tensorB, tensorC); err != nil {
		return err
	}
	if err := validateNativeCuTensorBuffers(handle.deviceID,
		[]*CuTensorDescriptor{descA, descB, descC},
		[]*memory.Memory{tensorA, tensorB, tensorC},
	); err != nil {
		return err
	}
	if tensorA.Ptr() == tensorC.Ptr() || tensorB.Ptr() == tensorC.Ptr() {
		return fmt.Errorf("%w: elementwise output must not alias an input", ErrCuTensorUnsupported)
	}

	nativeDescA, err := cutensorCreateTensorDescriptor(handle, descA)
	if err != nil {
		return err
	}
	trackCuTensorDescriptor(work, nativeDescA)

	nativeDescB, err := cutensorCreateTensorDescriptor(handle, descB)
	if err != nil {
		return err
	}
	trackCuTensorDescriptor(work, nativeDescB)

	nativeDescC, err := cutensorCreateTensorDescriptor(handle, descC)
	if err != nil {
		return err
	}
	trackCuTensorDescriptor(work, nativeDescC)

	modes := cutensorNaturalModes(len(descA.dimensions))
	var opDesc C.cutensorOperationDescriptor_t
	opAB := C.cutensorOperator_t(C.CUTENSOR_OP_ADD)
	if multiply {
		opAB = C.cutensorOperator_t(C.CUTENSOR_OP_MUL)
	}
	if status := C.cutensorCreateElementwiseTrinary(
		cutensorHandleFromUintptr(handle.nativeHandle),
		&opDesc,
		nativeDescA,
		cutensorModePointer(modes),
		C.cutensorOperator_t(C.CUTENSOR_OP_IDENTITY),
		nativeDescB,
		cutensorModePointer(modes),
		C.cutensorOperator_t(C.CUTENSOR_OP_IDENTITY),
		nativeDescC,
		cutensorModePointer(modes),
		C.cutensorOperator_t(C.CUTENSOR_OP_IDENTITY),
		nativeDescC,
		cutensorModePointer(modes),
		opAB,
		C.cutensorOperator_t(C.CUTENSOR_OP_ADD),
		computeDesc,
	); status != C.CUTENSOR_STATUS_SUCCESS {
		return cutensorError("cutensorCreateElementwiseTrinary", status)
	}
	trackCuTensorOperation(work, opDesc)

	planPref, plan, workspaceSize, err := cutensorCreateContractionPlanResources(handle, opDesc)
	if err != nil {
		return err
	}
	trackCuTensorPlan(work, planPref, plan)

	workspacePtr, err := cutensorEnsureWorkspace(handle, workspaceSize)
	if err != nil {
		return err
	}

	launch := func(nativeStream unsafe.Pointer) error {
		work.needsSync = true
		switch descC.dataType {
		case TensorFloat32:
			alpha32 := float32(alpha)
			beta32 := float32(beta)
			gamma32 := float32(gamma)
			if status := C.cutensorElementwiseTrinaryExecute(
				cutensorHandleFromUintptr(handle.nativeHandle),
				plan,
				unsafe.Pointer(&alpha32),
				tensorA.Ptr(),
				unsafe.Pointer(&beta32),
				tensorB.Ptr(),
				unsafe.Pointer(&gamma32),
				tensorC.Ptr(),
				tensorC.Ptr(),
				C.cudaStream_t(nativeStream),
			); status != C.CUTENSOR_STATUS_SUCCESS {
				return cutensorError("cutensorElementwiseTrinaryExecute", status)
			}
		case TensorFloat64:
			alpha64 := alpha
			beta64 := beta
			gamma64 := gamma
			if status := C.cutensorElementwiseTrinaryExecute(
				cutensorHandleFromUintptr(handle.nativeHandle),
				plan,
				unsafe.Pointer(&alpha64),
				tensorA.Ptr(),
				unsafe.Pointer(&beta64),
				tensorB.Ptr(),
				unsafe.Pointer(&gamma64),
				tensorC.Ptr(),
				tensorC.Ptr(),
				C.cudaStream_t(nativeStream),
			); status != C.CUTENSOR_STATUS_SUCCESS {
				return cutensorError("cutensorElementwiseTrinaryExecute", status)
			}
		default:
			_ = workspacePtr
			return errCuTensorUnsupported
		}
		return nil
	}
	if stream != nil {
		return stream.WithNativeHandle(launch)
	}
	return launch(nil)
}

func executeNativeTensorNorm2(handle *CuTensorHandle, stream *streams.NativeStream, descA *CuTensorDescriptor, tensorA *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, reduceModes []int, alpha, beta float64) (err error) {
	if descA.dataType != TensorFloat32 && descA.dataType != TensorFloat64 {
		return errCuTensorUnsupported
	}
	full := len(reduceModes) == len(descA.dimensions)
	contiguousFull := full && cutensorIsPacked(descA)
	packedOutput := cutensorIsPacked(descC)
	size := getTensorDataTypeSize(descA.dataType)
	n, stride := calculateTensorElements(descA), 1
	primary := reduceModes[0]
	reduced := make([]bool, len(descA.dimensions))
	for _, mode := range reduceModes {
		reduced[mode] = true
		if descA.dimensions[mode] > descA.dimensions[primary] {
			primary = mode
		}
	}
	groups := 1
	if !contiguousFull {
		n, stride = descA.dimensions[primary], descA.strides[primary]/size
		for _, mode := range reduceModes {
			if mode != primary {
				groups *= descA.dimensions[mode]
			}
		}
	}
	outputCount := calculateTensorElements(descC)
	if n <= 0 || groups <= 0 || outputCount <= 0 || stride <= 0 || uint64(n) > math.MaxInt32 || uint64(groups) > math.MaxInt32 || uint64(stride) > math.MaxInt32 || uint64(outputCount) > math.MaxInt32 {
		return fmt.Errorf("%w: L2 dimensions exceed cuBLAS limits", ErrCuTensorUnsupported)
	}
	work, err := newCuTensorStreamWork(handle, stream)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, handle.finishCuTensorSubmission(work, stream)) }()
	if err := work.retain(tensorA, tensorC); err != nil {
		return err
	}
	if err := validateNativeCuTensorBuffers(handle.deviceID,
		[]*CuTensorDescriptor{descA, descC}, []*memory.Memory{tensorA, tensorC}); err != nil {
		return err
	}
	if tensorA.Ptr() == tensorC.Ptr() {
		return fmt.Errorf("%w: reduction output must not alias input", ErrCuTensorUnsupported)
	}
	scratch, err := memory.AllocDeviceOnlyOnDevice(int64(outputCount)*int64(size), handle.deviceID)
	if err != nil {
		return err
	}
	work.cleanup = append(work.cleanup, scratch.Free)
	var partial *memory.Memory
	if groups > 1 {
		partial, err = memory.AllocDeviceOnlyOnDevice(int64(outputCount)*int64(groups)*int64(size), handle.deviceID)
		if err != nil {
			return err
		}
		work.cleanup = append(work.cleanup, partial.Free)
	}
	var blas C.cublasHandle_t
	if status := C.cublasCreate_v2(&blas); status != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasCreate: status %d", int(status))
	}
	work.cleanup = append(work.cleanup, func() error {
		if status := C.cublasDestroy_v2(blas); status != C.CUBLAS_STATUS_SUCCESS {
			return fmt.Errorf("cublasDestroy: status %d", int(status))
		}
		return nil
	})
	launch := func(nativeStream unsafe.Pointer) error {
		if status := C.cublasSetStream_v2(blas, C.cudaStream_t(nativeStream)); status != C.CUBLAS_STATUS_SUCCESS {
			return fmt.Errorf("cublasSetStream: status %d", int(status))
		}
		if status := C.cublasSetPointerMode_v2(blas, C.CUBLAS_POINTER_MODE_DEVICE); status != C.CUBLAS_STATUS_SUCCESS {
			return fmt.Errorf("cublasSetPointerMode(device): status %d", int(status))
		}
		work.needsSync = true
		norm := func(inputPtr, resultPtr unsafe.Pointer, length, increment int) error {
			switch descA.dataType {
			case TensorFloat32:
				if status := C.cublasSnrm2_v2(blas, C.int(length), (*C.float)(inputPtr), C.int(increment), (*C.float)(resultPtr)); status != C.CUBLAS_STATUS_SUCCESS {
					return fmt.Errorf("cublasSnrm2: status %d", int(status))
				}
			case TensorFloat64:
				if status := C.cublasDnrm2_v2(blas, C.int(length), (*C.double)(inputPtr), C.int(increment), (*C.double)(resultPtr)); status != C.CUBLAS_STATUS_SUCCESS {
					return fmt.Errorf("cublasDnrm2: status %d", int(status))
				}
			}
			return nil
		}
		coords := make([]int, len(descC.dimensions))
		for out := 0; out < outputCount; out++ {
			baseOffset := 0
			if !full {
				linear := out
				for i := len(coords) - 1; i >= 0; i-- {
					if packedOutput {
						coords[i] = (out / (descC.strides[i] / size)) % descC.dimensions[i]
					} else {
						coords[i] = linear % descC.dimensions[i]
						linear /= descC.dimensions[i]
					}
				}
				outputMode := 0
				for inputMode := range descA.dimensions {
					if reduced[inputMode] {
						continue
					}
					baseOffset += coords[outputMode] * descA.strides[inputMode]
					outputMode++
				}
			}
			resultPtr := unsafe.Add(scratch.Ptr(), out*size)
			for group := 0; group < groups; group++ {
				inputOffset, index := baseOffset, group
				for _, mode := range reduceModes {
					if mode != primary && !contiguousFull {
						inputOffset += (index % descA.dimensions[mode]) * descA.strides[mode]
						index /= descA.dimensions[mode]
					}
				}
				groupResult := resultPtr
				if partial != nil {
					groupResult = unsafe.Add(partial.Ptr(), (out*groups+group)*size)
				}
				if err := norm(unsafe.Add(tensorA.Ptr(), inputOffset), groupResult, n, stride); err != nil {
					return err
				}
			}
			if partial != nil {
				if err := norm(unsafe.Add(partial.Ptr(), out*groups*size), resultPtr, groups, 1); err != nil {
					return err
				}
			}
		}
		if status := C.cublasSetPointerMode_v2(blas, C.CUBLAS_POINTER_MODE_HOST); status != C.CUBLAS_STATUS_SUCCESS {
			return fmt.Errorf("cublasSetPointerMode(host): status %d", int(status))
		}
		betaIsZero := beta == 0
		if descA.dataType == TensorFloat32 {
			betaIsZero = float32(beta) == 0
		}
		steps := 1
		if !packedOutput {
			steps = outputCount
		}
		for out := 0; out < steps; out++ {
			outputOffset, count := 0, outputCount
			if !packedOutput {
				count = 1
				linear := out
				for i := len(descC.dimensions) - 1; i >= 0; i-- {
					outputOffset += (linear % descC.dimensions[i]) * descC.strides[i]
					linear /= descC.dimensions[i]
				}
			}
			outputPtr := unsafe.Add(tensorC.Ptr(), outputOffset)
			resultPtr := unsafe.Add(scratch.Ptr(), out*size)
			if betaIsZero {
				if status := C.cudaMemsetAsync(outputPtr, 0, C.size_t(count)*C.size_t(size), C.cudaStream_t(nativeStream)); status != C.cudaSuccess {
					return fmt.Errorf("cudaMemsetAsync: %s", C.GoString(C.cudaGetErrorString(status)))
				}
			}
			switch descA.dataType {
			case TensorFloat32:
				alpha32, beta32 := C.float(alpha), C.float(beta)
				if !betaIsZero {
					if status := C.cublasSscal_v2(blas, C.int(count), &beta32, (*C.float)(outputPtr), 1); status != C.CUBLAS_STATUS_SUCCESS {
						return fmt.Errorf("cublasSscal: status %d", int(status))
					}
				}
				if status := C.cublasSaxpy_v2(blas, C.int(count), &alpha32, (*C.float)(resultPtr), 1, (*C.float)(outputPtr), 1); status != C.CUBLAS_STATUS_SUCCESS {
					return fmt.Errorf("cublasSaxpy: status %d", int(status))
				}
			case TensorFloat64:
				alpha64, beta64 := C.double(alpha), C.double(beta)
				if !betaIsZero {
					if status := C.cublasDscal_v2(blas, C.int(count), &beta64, (*C.double)(outputPtr), 1); status != C.CUBLAS_STATUS_SUCCESS {
						return fmt.Errorf("cublasDscal: status %d", int(status))
					}
				}
				if status := C.cublasDaxpy_v2(blas, C.int(count), &alpha64, (*C.double)(resultPtr), 1, (*C.double)(outputPtr), 1); status != C.CUBLAS_STATUS_SUCCESS {
					return fmt.Errorf("cublasDaxpy: status %d", int(status))
				}
			}
		}
		return nil
	}
	if stream != nil {
		return stream.WithNativeHandle(launch)
	}
	return launch(nil)
}

func executeNativeTensorReduce(handle *CuTensorHandle, descA *CuTensorDescriptor, tensorA *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, reduceModes []int, reductionOp TensorReduction, alpha, beta float64) error {
	return executeNativeTensorReduceOnStream(handle, nil, descA, tensorA, descC, tensorC, reduceModes, reductionOp, alpha, beta)
}

func executeNativeTensorReduceAsync(handle *CuTensorHandle, stream *streams.NativeStream, descA *CuTensorDescriptor, tensorA *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, reduceModes []int, reductionOp TensorReduction, alpha, beta float64) error {
	return executeNativeTensorReduceOnStream(handle, stream, descA, tensorA, descC, tensorC, reduceModes, reductionOp, alpha, beta)
}

func executeNativeTensorReduceOnStream(handle *CuTensorHandle, stream *streams.NativeStream, descA *CuTensorDescriptor, tensorA *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, reduceModes []int, reductionOp TensorReduction, alpha, beta float64) (err error) {
	if !cutensorNativeDescriptorsSupported(descA, descC) {
		return errCuTensorUnsupported
	}
	if !handle.nativeOnly && len(reduceModes) == len(descA.dimensions) {
		return errCuTensorUnsupported
	}
	if handle.nativeOnly && reductionOp == TensorReduceNorm2 {
		return executeNativeTensorNorm2(handle, stream, descA, tensorA, descC, tensorC, reduceModes, alpha, beta)
	}
	computeDesc, err := cutensorComputeDescriptor(descA.dataType)
	if err != nil {
		return err
	}
	inputOp := C.cutensorOperator_t(C.CUTENSOR_OP_IDENTITY)
	if handle.nativeOnly {
		switch reductionOp {
		case TensorReduceMean:
			count := 1
			for _, mode := range reduceModes {
				count *= descA.dimensions[mode]
			}
			alpha /= float64(count)
			reductionOp = TensorReduceSum
		case TensorReduceNorm1:
			inputOp = C.cutensorOperator_t(C.CUTENSOR_OP_ABS)
			reductionOp = TensorReduceSum
		case TensorReduceNormInf:
			inputOp = C.cutensorOperator_t(C.CUTENSOR_OP_ABS)
			reductionOp = TensorReduceMax
		}
	}
	reduceOp, err := cutensorReductionOperator(reductionOp)
	if err != nil {
		return err
	}
	work, err := newCuTensorStreamWork(handle, stream)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, handle.finishCuTensorSubmission(work, stream)) }()
	if err := work.retain(tensorA, tensorC); err != nil {
		return err
	}
	if err := validateNativeCuTensorBuffers(handle.deviceID,
		[]*CuTensorDescriptor{descA, descC},
		[]*memory.Memory{tensorA, tensorC},
	); err != nil {
		return err
	}
	if tensorA.Ptr() == tensorC.Ptr() {
		return fmt.Errorf("%w: reduction output must not alias input", ErrCuTensorUnsupported)
	}

	nativeDescA, err := cutensorCreateTensorDescriptor(handle, descA)
	if err != nil {
		return err
	}
	trackCuTensorDescriptor(work, nativeDescA)

	var nativeDescC C.cutensorTensorDescriptor_t
	if len(reduceModes) == len(descA.dimensions) {
		nativeDescC, err = cutensorCreateScalarDescriptor(handle, descC)
	} else {
		nativeDescC, err = cutensorCreateTensorDescriptor(handle, descC)
	}
	if err != nil {
		return err
	}
	trackCuTensorDescriptor(work, nativeDescC)

	modesA := cutensorNaturalModes(len(descA.dimensions))
	modesC, err := cutensorReductionOutputModes(descA, reduceModes)
	if err != nil {
		return err
	}

	var opDesc C.cutensorOperationDescriptor_t
	if status := C.cutensorCreateReduction(
		cutensorHandleFromUintptr(handle.nativeHandle),
		&opDesc,
		nativeDescA,
		cutensorModePointer(modesA),
		inputOp,
		nativeDescC,
		cutensorModePointer(modesC),
		C.cutensorOperator_t(C.CUTENSOR_OP_IDENTITY),
		nativeDescC,
		cutensorModePointer(modesC),
		reduceOp,
		computeDesc,
	); status != C.CUTENSOR_STATUS_SUCCESS {
		return cutensorError("cutensorCreateReduction", status)
	}
	trackCuTensorOperation(work, opDesc)

	planPref, plan, workspaceSize, err := cutensorCreateContractionPlanResources(handle, opDesc)
	if err != nil {
		return err
	}
	trackCuTensorPlan(work, planPref, plan)

	workspacePtr, err := cutensorEnsureWorkspace(handle, workspaceSize)
	if err != nil {
		return err
	}

	launch := func(nativeStream unsafe.Pointer) error {
		work.needsSync = true
		switch descA.dataType {
		case TensorFloat32:
			alpha32 := float32(alpha)
			beta32 := float32(beta)
			if status := C.cutensorReduce(
				cutensorHandleFromUintptr(handle.nativeHandle),
				plan,
				unsafe.Pointer(&alpha32),
				tensorA.Ptr(),
				unsafe.Pointer(&beta32),
				tensorC.Ptr(),
				tensorC.Ptr(),
				workspacePtr,
				C.uint64_t(workspaceSize),
				C.cudaStream_t(nativeStream),
			); status != C.CUTENSOR_STATUS_SUCCESS {
				return cutensorError("cutensorReduce", status)
			}
		case TensorFloat64:
			alpha64 := alpha
			beta64 := beta
			if status := C.cutensorReduce(
				cutensorHandleFromUintptr(handle.nativeHandle),
				plan,
				unsafe.Pointer(&alpha64),
				tensorA.Ptr(),
				unsafe.Pointer(&beta64),
				tensorC.Ptr(),
				tensorC.Ptr(),
				workspacePtr,
				C.uint64_t(workspaceSize),
				C.cudaStream_t(nativeStream),
			); status != C.CUTENSOR_STATUS_SUCCESS {
				return cutensorError("cutensorReduce", status)
			}
		default:
			return errCuTensorUnsupported
		}
		return nil
	}
	if stream != nil {
		return stream.WithNativeHandle(launch)
	}
	return launch(nil)
}

func executeNativeTensorPermute(handle *CuTensorHandle, descA *CuTensorDescriptor, tensorA *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, perm []int, alpha float64) error {
	return executeNativeTensorPermuteOnStream(handle, nil, descA, tensorA, descC, tensorC, perm, alpha)
}

func executeNativeTensorPermuteAsync(handle *CuTensorHandle, stream *streams.NativeStream, descA *CuTensorDescriptor, tensorA *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, perm []int, alpha float64) error {
	return executeNativeTensorPermuteOnStream(handle, stream, descA, tensorA, descC, tensorC, perm, alpha)
}

func executeNativeTensorPermuteOnStream(handle *CuTensorHandle, stream *streams.NativeStream, descA *CuTensorDescriptor, tensorA *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, perm []int, alpha float64) (err error) {
	if !cutensorNativeDescriptorsSupported(descA, descC) {
		return errCuTensorUnsupported
	}
	computeDesc, err := cutensorComputeDescriptor(descA.dataType)
	if err != nil {
		return err
	}
	work, err := newCuTensorStreamWork(handle, stream)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, handle.finishCuTensorSubmission(work, stream)) }()
	if err := work.retain(tensorA, tensorC); err != nil {
		return err
	}
	if err := validateNativeCuTensorBuffers(handle.deviceID,
		[]*CuTensorDescriptor{descA, descC},
		[]*memory.Memory{tensorA, tensorC},
	); err != nil {
		return err
	}
	if tensorA.Ptr() == tensorC.Ptr() {
		return fmt.Errorf("%w: permutation output must not alias input", ErrCuTensorUnsupported)
	}

	nativeDescA, err := cutensorCreateTensorDescriptor(handle, descA)
	if err != nil {
		return err
	}
	trackCuTensorDescriptor(work, nativeDescA)

	nativeDescC, err := cutensorCreateTensorDescriptor(handle, descC)
	if err != nil {
		return err
	}
	trackCuTensorDescriptor(work, nativeDescC)

	modesA := cutensorNaturalModes(len(descA.dimensions))
	modesC := cutensorPermutedModes(len(descA.dimensions), perm)

	var opDesc C.cutensorOperationDescriptor_t
	if status := C.cutensorCreatePermutation(
		cutensorHandleFromUintptr(handle.nativeHandle),
		&opDesc,
		nativeDescA,
		cutensorModePointer(modesA),
		C.cutensorOperator_t(C.CUTENSOR_OP_IDENTITY),
		nativeDescC,
		cutensorModePointer(modesC),
		computeDesc,
	); status != C.CUTENSOR_STATUS_SUCCESS {
		return cutensorError("cutensorCreatePermutation", status)
	}
	trackCuTensorOperation(work, opDesc)

	planPref, plan, _, err := cutensorCreateContractionPlanResources(handle, opDesc)
	if err != nil {
		return err
	}
	trackCuTensorPlan(work, planPref, plan)

	launch := func(nativeStream unsafe.Pointer) error {
		work.needsSync = true
		switch descA.dataType {
		case TensorFloat32:
			alpha32 := float32(alpha)
			if status := C.cutensorPermute(
				cutensorHandleFromUintptr(handle.nativeHandle),
				plan,
				unsafe.Pointer(&alpha32),
				tensorA.Ptr(),
				tensorC.Ptr(),
				C.cudaStream_t(nativeStream),
			); status != C.CUTENSOR_STATUS_SUCCESS {
				return cutensorError("cutensorPermute", status)
			}
		case TensorFloat64:
			alpha64 := alpha
			if status := C.cutensorPermute(
				cutensorHandleFromUintptr(handle.nativeHandle),
				plan,
				unsafe.Pointer(&alpha64),
				tensorA.Ptr(),
				tensorC.Ptr(),
				C.cudaStream_t(nativeStream),
			); status != C.CUTENSOR_STATUS_SUCCESS {
				return cutensorError("cutensorPermute", status)
			}
		default:
			return errCuTensorUnsupported
		}
		return nil
	}
	if stream != nil {
		return stream.WithNativeHandle(launch)
	}
	return launch(nil)
}

func createNativeContractionPlan(handle *CuTensorHandle, descA *CuTensorDescriptor, modesA []int, descB *CuTensorDescriptor, modesB []int, descC *CuTensorDescriptor, modesC []int, algorithm ContractionAlgorithm) (*TensorPlan, error) {
	return buildNativeContractionPlan(handle, descA, modesA, descB, modesB, descC, modesC, algorithm)
}

func executeNativeContractionPlan(handle *CuTensorHandle, plan *TensorPlan, alpha float64, tensorA, tensorB *memory.Memory, beta float64, tensorC *memory.Memory) error {
	return executeNativeContractionPlanOnStream(handle, nil, plan, alpha, tensorA, tensorB, beta, tensorC, false)
}

func executeNativeContractionPlanAsync(handle *CuTensorHandle, stream *streams.NativeStream, plan *TensorPlan, alpha float64, tensorA, tensorB *memory.Memory, beta float64, tensorC *memory.Memory) error {
	return executeNativeContractionPlanOnStream(handle, stream, plan, alpha, tensorA, tensorB, beta, tensorC, false)
}

func executeNativeContractionPlanWithCleanup(handle *CuTensorHandle, plan *TensorPlan, alpha float64, tensorA, tensorB *memory.Memory, beta float64, tensorC *memory.Memory, temporary bool) error {
	return executeNativeContractionPlanOnStream(handle, nil, plan, alpha, tensorA, tensorB, beta, tensorC, temporary)
}

func executeNativeContractionPlanOnStream(handle *CuTensorHandle, stream *streams.NativeStream, plan *TensorPlan, alpha float64, tensorA, tensorB *memory.Memory, beta float64, tensorC *memory.Memory, temporary bool) (err error) {
	if handle == nil || !handle.native || handle.nativeHandle == 0 {
		return errCuTensorUnsupported
	}
	if plan == nil || !plan.native || plan.nativeHandle == 0 {
		return errCuTensorUnsupported
	}
	work, err := newCuTensorStreamWork(handle, stream)
	if err != nil {
		if temporary {
			cleanup := &cuTensorNativeWork{cleanup: []func() error{func() error { return destroyNativeTensorPlan(plan) }}}
			return errors.Join(err, handle.finishNativeWork(cleanup))
		}
		return err
	}
	if temporary {
		work.cleanup = append(work.cleanup, func() error { return destroyNativeTensorPlan(plan) })
	}
	defer func() { err = errors.Join(err, handle.finishCuTensorSubmission(work, stream)) }()
	if err := work.retain(tensorA, tensorB, tensorC); err != nil {
		return err
	}
	if err := validateNativeCuTensorBuffers(handle.deviceID,
		[]*CuTensorDescriptor{plan.descA, plan.descB, plan.descC},
		[]*memory.Memory{tensorA, tensorB, tensorC},
	); err != nil {
		return err
	}
	if tensorA.Ptr() == tensorC.Ptr() || tensorB.Ptr() == tensorC.Ptr() {
		return fmt.Errorf("%w: contraction output must not alias an input", ErrCuTensorUnsupported)
	}

	workspacePtr, err := cutensorEnsureWorkspace(handle, uint64(plan.workspaceSize))
	if err != nil {
		return err
	}

	launch := func(nativeStream unsafe.Pointer) error {
		work.needsSync = true
		switch plan.descC.dataType {
		case TensorFloat32:
			alpha32 := float32(alpha)
			beta32 := float32(beta)
			if status := C.cutensorContract(
				cutensorHandleFromUintptr(handle.nativeHandle),
				cutensorPlanFromUintptr(plan.nativeHandle),
				unsafe.Pointer(&alpha32),
				tensorA.Ptr(),
				tensorB.Ptr(),
				unsafe.Pointer(&beta32),
				tensorC.Ptr(),
				tensorC.Ptr(),
				workspacePtr,
				C.uint64_t(plan.workspaceSize),
				C.cudaStream_t(nativeStream),
			); status != C.CUTENSOR_STATUS_SUCCESS {
				return cutensorError("cutensorContract", status)
			}
		case TensorFloat64:
			alpha64 := alpha
			beta64 := beta
			if status := C.cutensorContract(
				cutensorHandleFromUintptr(handle.nativeHandle),
				cutensorPlanFromUintptr(plan.nativeHandle),
				unsafe.Pointer(&alpha64),
				tensorA.Ptr(),
				tensorB.Ptr(),
				unsafe.Pointer(&beta64),
				tensorC.Ptr(),
				tensorC.Ptr(),
				workspacePtr,
				C.uint64_t(plan.workspaceSize),
				C.cudaStream_t(nativeStream),
			); status != C.CUTENSOR_STATUS_SUCCESS {
				return cutensorError("cutensorContract", status)
			}
		default:
			return errCuTensorUnsupported
		}
		return nil
	}
	if stream != nil {
		return stream.WithNativeHandle(launch)
	}
	return launch(nil)
}

func destroyNativeCuTensorHandle(handle *CuTensorHandle) error {
	if handle.nativeHandle != 0 {
		if status := C.cutensorDestroy(cutensorHandleFromUintptr(handle.nativeHandle)); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroy", status)
		}
		handle.nativeHandle = 0
	}
	handle.native = false
	return nil
}

func destroyNativeTensorPlan(plan *TensorPlan) error {
	if plan.nativeHandle != 0 {
		if status := C.cutensorDestroyPlan(cutensorPlanFromUintptr(plan.nativeHandle)); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroyPlan", status)
		}
		plan.nativeHandle = 0
	}
	if plan.nativePlanPref != 0 {
		if status := C.cutensorDestroyPlanPreference(cutensorPlanPreferenceFromUintptr(plan.nativePlanPref)); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroyPlanPreference", status)
		}
		plan.nativePlanPref = 0
	}
	if plan.nativeOpDesc != 0 {
		if status := C.cutensorDestroyOperationDescriptor(cutensorOperationDescriptorFromUintptr(plan.nativeOpDesc)); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroyOperationDescriptor", status)
		}
		plan.nativeOpDesc = 0
	}
	if plan.nativeDescA != 0 {
		if status := C.cutensorDestroyTensorDescriptor(cutensorTensorDescriptorFromUintptr(plan.nativeDescA)); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroyTensorDescriptor(A)", status)
		}
		plan.nativeDescA = 0
	}
	if plan.nativeDescB != 0 {
		if status := C.cutensorDestroyTensorDescriptor(cutensorTensorDescriptorFromUintptr(plan.nativeDescB)); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroyTensorDescriptor(B)", status)
		}
		plan.nativeDescB = 0
	}
	if plan.nativeDescC != 0 {
		if status := C.cutensorDestroyTensorDescriptor(cutensorTensorDescriptorFromUintptr(plan.nativeDescC)); status != C.CUTENSOR_STATUS_SUCCESS {
			return cutensorError("cutensorDestroyTensorDescriptor(C)", status)
		}
		plan.nativeDescC = 0
	}
	plan.native = false
	return nil
}

func buildNativeContractionPlan(handle *CuTensorHandle, descA *CuTensorDescriptor, modesA []int, descB *CuTensorDescriptor, modesB []int, descC *CuTensorDescriptor, modesC []int, algorithm ContractionAlgorithm) (*TensorPlan, error) {
	_ = algorithm
	if !cutensorNativeDescriptorsSupported(descA, descB, descC) {
		return nil, errCuTensorUnsupported
	}
	computeDesc, err := cutensorComputeDescriptor(descC.dataType)
	if err != nil {
		return nil, err
	}
	if descA.dataType != descB.dataType || descA.dataType != descC.dataType {
		return nil, fmt.Errorf("tensor contraction requires matching data types")
	}
	if len(modesA) != len(descA.dimensions) || len(modesB) != len(descB.dimensions) || len(modesC) != len(descC.dimensions) {
		return nil, fmt.Errorf("mode count must match tensor dimensions")
	}

	nativeDescA, err := cutensorCreateTensorDescriptor(handle, descA)
	if err != nil {
		return nil, err
	}
	cleanupA := true
	defer func() {
		if cleanupA {
			_ = C.cutensorDestroyTensorDescriptor(nativeDescA)
		}
	}()

	nativeDescB, err := cutensorCreateTensorDescriptor(handle, descB)
	if err != nil {
		return nil, err
	}
	cleanupB := true
	defer func() {
		if cleanupB {
			_ = C.cutensorDestroyTensorDescriptor(nativeDescB)
		}
	}()

	nativeDescC, err := cutensorCreateTensorDescriptor(handle, descC)
	if err != nil {
		return nil, err
	}
	cleanupC := true
	defer func() {
		if cleanupC {
			_ = C.cutensorDestroyTensorDescriptor(nativeDescC)
		}
	}()

	modeA, err := cutensorModesFromInts(modesA)
	if err != nil {
		return nil, err
	}
	modeB, err := cutensorModesFromInts(modesB)
	if err != nil {
		return nil, err
	}
	modeC, err := cutensorModesFromInts(modesC)
	if err != nil {
		return nil, err
	}

	var opDesc C.cutensorOperationDescriptor_t
	if status := C.cutensorCreateContraction(
		cutensorHandleFromUintptr(handle.nativeHandle),
		&opDesc,
		nativeDescA,
		cutensorModePointer(modeA),
		C.cutensorOperator_t(C.CUTENSOR_OP_IDENTITY),
		nativeDescB,
		cutensorModePointer(modeB),
		C.cutensorOperator_t(C.CUTENSOR_OP_IDENTITY),
		nativeDescC,
		cutensorModePointer(modeC),
		C.cutensorOperator_t(C.CUTENSOR_OP_IDENTITY),
		nativeDescC,
		cutensorModePointer(modeC),
		computeDesc,
	); status != C.CUTENSOR_STATUS_SUCCESS {
		return nil, cutensorError("cutensorCreateContraction", status)
	}
	cleanupOp := true
	defer func() {
		if cleanupOp {
			_ = C.cutensorDestroyOperationDescriptor(opDesc)
		}
	}()

	planPref, planHandle, workspaceSize, err := cutensorCreateContractionPlanResources(handle, opDesc)
	if err != nil {
		return nil, err
	}

	cleanupA = false
	cleanupB = false
	cleanupC = false
	cleanupOp = false

	return &TensorPlan{
		owner:          handle,
		operation:      TensorOpContraction,
		algorithm:      algorithm,
		workspaceSize:  int64(workspaceSize),
		descA:          descA,
		descB:          descB,
		descC:          descC,
		modesA:         append([]int(nil), modesA...),
		modesB:         append([]int(nil), modesB...),
		modesC:         append([]int(nil), modesC...),
		nativeHandle:   cutensorPlanToUintptr(planHandle),
		nativeOpDesc:   cutensorOperationDescriptorToUintptr(opDesc),
		nativePlanPref: cutensorPlanPreferenceToUintptr(planPref),
		nativeDescA:    cutensorTensorDescriptorToUintptr(nativeDescA),
		nativeDescB:    cutensorTensorDescriptorToUintptr(nativeDescB),
		nativeDescC:    cutensorTensorDescriptorToUintptr(nativeDescC),
		native:         true,
		memoryReq:      calculateMemoryRequirement(descA, descB, descC),
	}, nil
}

func cutensorCreateTensorDescriptor(handle *CuTensorHandle, desc *CuTensorDescriptor) (C.cutensorTensorDescriptor_t, error) {
	dataType, err := cutensorCUDADataType(desc.dataType)
	if err != nil {
		return nil, err
	}
	if len(desc.dimensions) == 0 {
		return nil, fmt.Errorf("tensor must have at least one dimension")
	}

	extents := make([]C.int64_t, len(desc.dimensions))
	strides := make([]C.int64_t, len(desc.strides))
	elementSize := getTensorDataTypeSize(desc.dataType)
	for index, dim := range desc.dimensions {
		extents[index] = C.int64_t(dim)
	}
	for index, stride := range desc.strides {
		strides[index] = C.int64_t(stride / elementSize)
	}

	var nativeDesc C.cutensorTensorDescriptor_t
	if status := C.cutensorCreateTensorDescriptor(
		cutensorHandleFromUintptr(handle.nativeHandle),
		&nativeDesc,
		C.uint32_t(len(extents)),
		(*C.int64_t)(unsafe.Pointer(&extents[0])),
		(*C.int64_t)(unsafe.Pointer(&strides[0])),
		dataType,
		C.uint32_t(cutensorAlignment(desc.alignReq)),
	); status != C.CUTENSOR_STATUS_SUCCESS {
		return nil, cutensorError("cutensorCreateTensorDescriptor", status)
	}
	return nativeDesc, nil
}

func cutensorCreateScalarDescriptor(handle *CuTensorHandle, desc *CuTensorDescriptor) (C.cutensorTensorDescriptor_t, error) {
	dataType, err := cutensorCUDADataType(desc.dataType)
	if err != nil {
		return nil, err
	}
	var nativeDesc C.cutensorTensorDescriptor_t
	if status := C.cutensorCreateTensorDescriptor(
		cutensorHandleFromUintptr(handle.nativeHandle),
		&nativeDesc,
		0,
		nil,
		nil,
		dataType,
		C.uint32_t(cutensorAlignment(desc.alignReq)),
	); status != C.CUTENSOR_STATUS_SUCCESS {
		return nil, cutensorError("cutensorCreateTensorDescriptor", status)
	}
	return nativeDesc, nil
}

func cutensorCreateContractionPlanResources(handle *CuTensorHandle, opDesc C.cutensorOperationDescriptor_t) (C.cutensorPlanPreference_t, C.cutensorPlan_t, uint64, error) {
	var planPref C.cutensorPlanPreference_t
	if status := C.cutensorCreatePlanPreference(
		cutensorHandleFromUintptr(handle.nativeHandle),
		&planPref,
		C.cutensorAlgo_t(C.CUTENSOR_ALGO_DEFAULT),
		C.cutensorJitMode_t(C.CUTENSOR_JIT_MODE_NONE),
	); status != C.CUTENSOR_STATUS_SUCCESS {
		return nil, nil, 0, cutensorError("cutensorCreatePlanPreference", status)
	}
	cleanupPref := true
	defer func() {
		if cleanupPref {
			_ = C.cutensorDestroyPlanPreference(planPref)
		}
	}()

	workspaceEstimate := C.uint64_t(0)
	if status := C.cutensorEstimateWorkspaceSize(
		cutensorHandleFromUintptr(handle.nativeHandle),
		opDesc,
		planPref,
		C.cutensorWorksizePreference_t(C.CUTENSOR_WORKSPACE_DEFAULT),
		&workspaceEstimate,
	); status != C.CUTENSOR_STATUS_SUCCESS {
		return nil, nil, 0, cutensorError("cutensorEstimateWorkspaceSize", status)
	}

	var plan C.cutensorPlan_t
	if status := C.cutensorCreatePlan(
		cutensorHandleFromUintptr(handle.nativeHandle),
		&plan,
		opDesc,
		planPref,
		workspaceEstimate,
	); status != C.CUTENSOR_STATUS_SUCCESS {
		return nil, nil, 0, cutensorError("cutensorCreatePlan", status)
	}
	cleanupPlan := true
	defer func() {
		if cleanupPlan {
			_ = C.cutensorDestroyPlan(plan)
		}
	}()

	workspaceRequired := C.uint64_t(0)
	if status := C.cutensorPlanGetAttribute(
		cutensorHandleFromUintptr(handle.nativeHandle),
		plan,
		C.cutensorPlanAttribute_t(C.CUTENSOR_PLAN_REQUIRED_WORKSPACE),
		unsafe.Pointer(&workspaceRequired),
		C.size_t(unsafe.Sizeof(workspaceRequired)),
	); status != C.CUTENSOR_STATUS_SUCCESS {
		return nil, nil, 0, cutensorError("cutensorPlanGetAttribute", status)
	}

	cleanupPref = false
	cleanupPlan = false
	return planPref, plan, uint64(workspaceRequired), nil
}

func cutensorEnsureWorkspace(handle *CuTensorHandle, required uint64) (unsafe.Pointer, error) {
	if required == 0 {
		return nil, nil
	}
	if handle.workspace == nil || handle.workspace.Size() < int64(required) {
		if handle.workspace != nil {
			if err := handle.workspace.Free(); err != nil {
				return nil, err
			}
		}
		workspace, err := memory.Alloc(int64(required))
		if err != nil {
			return nil, err
		}
		handle.workspace = workspace
	}
	return handle.workspace.Ptr(), nil
}

func cutensorNaturalModes(rank int) []C.int32_t {
	modes := make([]C.int32_t, rank)
	for index := range modes {
		modes[index] = cutensorModeLabel(index)
	}
	return modes
}

func cutensorNativeDescriptorsSupported(descs ...*CuTensorDescriptor) bool {
	for _, desc := range descs {
		if desc == nil || (!desc.nativeStrided && !cutensorIsPacked(desc)) {
			return false
		}
	}
	return true
}

func validateNativeCuTensorBuffers(deviceID int, descs []*CuTensorDescriptor, buffers []*memory.Memory) error {
	for i, desc := range descs {
		buffer := buffers[i]
		if buffer == nil || buffer.Ptr() == nil {
			return fmt.Errorf("cuTENSOR buffer %d is nil or freed", i)
		}
		switch buffer.GetType() {
		case memory.TypeDevice, memory.TypeDeviceOnly, memory.TypeUnified:
		default:
			return fmt.Errorf("native cuTENSOR requires device or managed memory for buffer %d", i)
		}
		if buffer.GetDeviceID() != deviceID {
			return fmt.Errorf("cuTENSOR buffer %d belongs to device %d, not device %d", i, buffer.GetDeviceID(), deviceID)
		}
		size := tensorStorageBytes(desc)
		if buffer.Size() < size {
			return fmt.Errorf("cuTENSOR buffer %d needs %d bytes, got %d", i, size, buffer.Size())
		}
		alignment := cutensorAlignment(desc.alignReq)
		if uintptr(buffer.Ptr())%uintptr(alignment) != 0 {
			return fmt.Errorf("cuTENSOR buffer %d does not satisfy %d-byte alignment", i, alignment)
		}
	}
	return nil
}

func cutensorIsPacked(desc *CuTensorDescriptor) bool {
	if desc.layout != TensorLayoutColMajor && desc.layout != TensorLayoutRowMajor {
		return false
	}
	if desc.baseOffset != 0 || len(desc.dimensions) == 0 || len(desc.dimensions) != len(desc.strides) {
		return false
	}
	elementSize := getTensorDataTypeSize(desc.dataType)
	expectedStride := 1
	for i := range desc.dimensions {
		index := i
		if desc.layout == TensorLayoutRowMajor {
			index = len(desc.dimensions) - 1 - i
		}
		dim := desc.dimensions[index]
		if dim <= 0 || desc.strides[index] != expectedStride*elementSize {
			return false
		}
		expectedStride *= dim
	}
	return true
}

func cutensorModesFromInts(modes []int) ([]C.int32_t, error) {
	result := make([]C.int32_t, len(modes))
	for index, mode := range modes {
		if mode < 0 {
			return nil, fmt.Errorf("invalid tensor mode: %d", mode)
		}
		result[index] = cutensorModeLabel(mode)
	}
	return result, nil
}

func cutensorPermutedModes(rank int, perm []int) []C.int32_t {
	result := make([]C.int32_t, rank)
	for inputIndex, targetIndex := range perm {
		result[targetIndex] = cutensorModeLabel(inputIndex)
	}
	return result
}

func cutensorReductionOutputModes(descA *CuTensorDescriptor, reduceModes []int) ([]C.int32_t, error) {
	reduceSet := make(map[int]bool, len(reduceModes))
	for _, mode := range reduceModes {
		if mode < 0 || mode >= len(descA.dimensions) {
			return nil, fmt.Errorf("invalid reduction mode: %d", mode)
		}
		reduceSet[mode] = true
	}
	modes := make([]C.int32_t, 0, len(descA.dimensions)-len(reduceModes))
	for index := range descA.dimensions {
		if !reduceSet[index] {
			modes = append(modes, cutensorModeLabel(index))
		}
	}
	return modes, nil
}

func cutensorModeLabel(mode int) C.int32_t {
	return C.int32_t(mode + 1)
}

func cutensorModePointer(modes []C.int32_t) *C.int32_t {
	if len(modes) == 0 {
		return nil
	}
	return (*C.int32_t)(unsafe.Pointer(&modes[0]))
}

func cutensorComputeDescriptor(dataType TensorDataType) (C.cutensorComputeDescriptor_t, error) {
	switch dataType {
	case TensorFloat32:
		return C.gocuda_cutensor_compute_32f(), nil
	case TensorFloat64:
		return C.gocuda_cutensor_compute_64f(), nil
	default:
		return nil, errCuTensorUnsupported
	}
}

func cutensorCUDADataType(dataType TensorDataType) (C.cudaDataType_t, error) {
	switch dataType {
	case TensorFloat32:
		return C.cudaDataType_t(C.CUDA_R_32F), nil
	case TensorFloat64:
		return C.cudaDataType_t(C.CUDA_R_64F), nil
	default:
		return 0, errCuTensorUnsupported
	}
}

func cutensorReductionOperator(reductionOp TensorReduction) (C.cutensorOperator_t, error) {
	switch reductionOp {
	case TensorReduceSum:
		return C.cutensorOperator_t(C.CUTENSOR_OP_ADD), nil
	case TensorReduceMax:
		return C.cutensorOperator_t(C.CUTENSOR_OP_MAX), nil
	case TensorReduceMin:
		return C.cutensorOperator_t(C.CUTENSOR_OP_MIN), nil
	default:
		return 0, errCuTensorUnsupported
	}
}

func cutensorAlignment(alignment int) int {
	if alignment > 0 {
		return alignment
	}
	return 256
}

func cutensorError(operation string, status C.cutensorStatus_t) error {
	base := fmt.Errorf("%s failed: %s (%d)", operation, C.GoString(C.cutensorGetErrorString(status)), int(status))
	switch status {
	case C.CUTENSOR_STATUS_NOT_SUPPORTED, C.CUTENSOR_STATUS_ARCH_MISMATCH:
		return fmt.Errorf("%w: %v", errCuTensorUnsupported, base)
	default:
		return base
	}
}

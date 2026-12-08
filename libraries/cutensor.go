// Package libraries provides CUDA runtime library bindings for GoCUDA
// This implements cuTENSOR functionality for tensor operations and contractions
package libraries

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/internal"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

// cuTENSOR - High-Performance Tensor Operations Library

// TensorDataType data types
type TensorDataType int

const (
	TensorFloat16 TensorDataType = iota
	TensorFloat32
	TensorFloat64
	TensorComplex32
	TensorComplex64
	TensorInt8
	TensorInt16
	TensorInt32
	TensorInt64
	TensorUInt8
	TensorUInt16
	TensorUInt32
	TensorUInt64
	TensorBFloat16
)

// TensorLayout memory layout
type TensorLayout int

const (
	TensorLayoutRowMajor TensorLayout = iota // C-style (last dimension contiguous)
	TensorLayoutColMajor                     // Fortran-style (first dimension contiguous)
	TensorLayoutCustom                       // Custom stride pattern
)

// TensorOperation operation types
type TensorOperation int

const (
	// Basic operations
	TensorOpAdd TensorOperation = iota
	TensorOpSub
	TensorOpMul
	TensorOpDiv
	TensorOpScale
	TensorOpCopy
	TensorOpTranspose
	TensorOpPermute
	TensorOpReduce

	// Contractions
	TensorOpContraction
	TensorOpBilinear
	TensorOpElementwise

	// Advanced operations
	TensorOpConvolution
	TensorOpGEMM
	TensorOpBatchedGEMM
	TensorOpTensorCore
)

// TensorReduction reduction operations
type TensorReduction int

const (
	TensorReduceSum TensorReduction = iota
	TensorReduceMax
	TensorReduceMin
	TensorReduceMean
	TensorReduceNorm1
	TensorReduceNorm2
	TensorReduceNormInf
	TensorReduceAny
	TensorReduceAll
)

// CuTensorDescriptor descriptor
type CuTensorDescriptor struct {
	dataType      TensorDataType
	layout        TensorLayout
	dimensions    []int
	strides       []int
	baseOffset    int64
	alignReq      int
	nativeStrided bool
}

// ErrCuTensorUnsupported indicates that a native cuTENSOR operation is unavailable.
var ErrCuTensorUnsupported = errors.New("cutensor native path unsupported for requested parameters")

var errCuTensorUnsupported = ErrCuTensorUnsupported

// ContractionDescriptor contraction descriptor
type ContractionDescriptor struct {
	TensorA   *CuTensorDescriptor
	TensorB   *CuTensorDescriptor
	TensorC   *CuTensorDescriptor
	ModesA    []int // Contraction modes for tensor A
	ModesB    []int // Contraction modes for tensor B
	ModesC    []int // Output modes for tensor C
	Alpha     float64
	Beta      float64
	Algorithm ContractionAlgorithm
	Workspace *memory.Memory
}

// ContractionAlgorithm algorithms
type ContractionAlgorithm int

const (
	ContractionAlgoDefault ContractionAlgorithm = iota
	ContractionAlgoGEMM
	ContractionAlgoTensorCore
	ContractionAlgoOptimal
	ContractionAlgoFastest
	ContractionAlgoLowestMemory
)

// CuTensorHandle holds cuTENSOR state. Synchronous operations complete before
// returning; Synchronize waits for asynchronous operations and retries cleanup
// after an error. Do not copy it.
type CuTensorHandle struct {
	mu           sync.Mutex
	handle       *memory.Memory
	workspace    *memory.Memory
	planCache    map[string]*TensorPlan
	descriptors  []*CuTensorDescriptor
	computeType  TensorDataType
	mathMode     TensorMathMode
	streamHandle *memory.Memory
	nativeHandle uintptr
	native       bool
	nativeOnly   bool
	deviceID     int
	pending      *cuTensorNativeWork
}

type cuTensorNativeWork struct {
	synchronize func() error
	needsSync   bool
	cleanup     []func() error
	retentions  []*memory.Retention
}

func (work *cuTensorNativeWork) retain(buffers ...*memory.Memory) error {
	for i, buffer := range buffers {
		retention, err := buffer.Retain()
		if err != nil {
			return fmt.Errorf("cuTENSOR buffer %d: %w", i, err)
		}
		work.retentions = append(work.retentions, retention)
	}
	return nil
}

func (work *cuTensorNativeWork) finish() error {
	if work.needsSync {
		if err := work.synchronize(); err != nil {
			return fmt.Errorf("cuTENSOR synchronization failed: %w", err)
		}
		work.needsSync = false
	}
	for len(work.cleanup) > 0 {
		last := len(work.cleanup) - 1
		if err := work.cleanup[last](); err != nil {
			return err
		}
		work.cleanup = work.cleanup[:last]
	}
	for _, retention := range work.retentions {
		retention.Release()
	}
	work.retentions = nil
	return nil
}

func (handle *CuTensorHandle) finishNativeWork(work *cuTensorNativeWork) error {
	if err := work.finish(); err != nil {
		handle.pending = work
		return err
	}
	return nil
}

func (handle *CuTensorHandle) drainNativeWork() error {
	if handle.pending == nil {
		return nil
	}
	if err := handle.runNative(handle.pending.finish); err != nil {
		return err
	}
	handle.pending = nil
	return nil
}

// TensorMathMode math modes
type TensorMathMode int

const (
	TensorMathDefault TensorMathMode = iota
	TensorMathTensorCore
	TensorMathFast
	TensorMathAccurate
)

// TensorPlan for optimized execution
type TensorPlan struct {
	owner          *CuTensorHandle
	handle         *memory.Memory
	operation      TensorOperation
	algorithm      ContractionAlgorithm
	workspaceSize  int64
	executionTime  float64
	memoryReq      int64
	descA          *CuTensorDescriptor
	descB          *CuTensorDescriptor
	descC          *CuTensorDescriptor
	modesA         []int
	modesB         []int
	modesC         []int
	nativeHandle   uintptr
	nativeOpDesc   uintptr
	nativePlanPref uintptr
	nativeDescA    uintptr
	nativeDescB    uintptr
	nativeDescC    uintptr
	native         bool
}

// CreateCuTensorHandle creates a new cuTENSOR handle
func CreateCuTensorHandle() (*CuTensorHandle, error) {
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}
	if cuda.ShouldUseCuda() && cutensorNativeAvailable() {
		deviceID, err := internal.CurrentDevice()
		if err != nil {
			return nil, err
		}
		handle, err := createCuTensorHandleOnDevice(deviceID)
		if err == nil {
			return handle, nil
		}
		if !errors.Is(err, errCuTensorUnsupported) {
			return nil, err
		}
	}
	return createDeterministicCuTensorHandle()
}

// CreateNativeCuTensorHandleOnDevice creates a device-bound handle that rejects
// operations requiring the Go fallback instead of silently executing them.
func CreateNativeCuTensorHandleOnDevice(deviceID int) (*CuTensorHandle, error) {
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}
	if !cuda.ShouldUseCuda() || !cutensorNativeAvailable() {
		return nil, streams.ErrNativeCUDAUnavailable
	}
	if deviceID < 0 || deviceID >= internal.GetCudaDeviceCount() {
		return nil, fmt.Errorf("device ID %d out of range", deviceID)
	}
	handle, err := createCuTensorHandleOnDevice(deviceID)
	if err != nil {
		return nil, err
	}
	handle.nativeOnly = true
	return handle, nil
}

func createCuTensorHandleOnDevice(deviceID int) (*CuTensorHandle, error) {
	var handle *CuTensorHandle
	binding := &CuTensorHandle{deviceID: deviceID}
	err := binding.runNative(func() error {
		var createErr error
		handle, createErr = createNativeCuTensorHandle()
		return createErr
	})
	if err != nil {
		if handle != nil {
			cleanupErr := internal.RunOnDevice(deviceID, func() error { return destroyNativeCuTensorHandle(handle) })
			return nil, errors.Join(err, cleanupErr)
		}
		return nil, err
	}
	handle.deviceID = deviceID
	return handle, nil
}

func (handle *CuTensorHandle) runNative(fn func() error) error {
	var operationErr error
	if err := internal.RunOnDevice(handle.deviceID, func() error {
		operationErr = fn()
		return nil
	}); err != nil {
		if operationErr != nil {
			return errors.Join(err, fmt.Errorf("cuTENSOR operation failed: %w", operationErr))
		}
		return err
	}
	return operationErr
}

func (handle *CuTensorHandle) checkActive() error {
	if handle == nil {
		return fmt.Errorf("nil cuTENSOR handle")
	}
	if handle.nativeHandle == 0 && handle.handle == nil {
		return fmt.Errorf("cuTENSOR handle has been destroyed")
	}
	return nil
}

func (handle *CuTensorHandle) useNativeTensorLayouts(descs ...*CuTensorDescriptor) bool {
	if !handle.native {
		return false
	}
	if handle.nativeOnly {
		return true
	}
	for _, desc := range descs {
		if desc == nil || desc.layout != TensorLayoutColMajor {
			return false
		}
	}
	return true
}

func (handle *CuTensorHandle) validateNativeStridedDescriptors(descs ...*CuTensorDescriptor) error {
	if !handle.nativeOnly {
		for _, desc := range descs {
			if desc != nil && desc.nativeStrided {
				return fmt.Errorf("%w: strided descriptors require a native-only handle", ErrCuTensorUnsupported)
			}
		}
	}
	return nil
}

func (handle *CuTensorHandle) lockActive() error {
	if handle == nil {
		return fmt.Errorf("nil cuTENSOR handle")
	}
	handle.mu.Lock()
	if err := handle.checkActive(); err != nil {
		handle.mu.Unlock()
		return err
	}
	if err := handle.drainNativeWork(); err != nil {
		handle.mu.Unlock()
		return err
	}
	return nil
}

// Synchronize waits for pending native work and retries any failed cleanup.
// It does not synchronize unrelated work on other CUDA streams.
func (handle *CuTensorHandle) Synchronize() error {
	if err := handle.lockActive(); err != nil {
		return err
	}
	handle.mu.Unlock()
	return nil
}

func createDeterministicCuTensorHandle() (*CuTensorHandle, error) {
	handle := &CuTensorHandle{
		planCache:   make(map[string]*TensorPlan),
		descriptors: make([]*CuTensorDescriptor, 0),
		computeType: TensorFloat32,
		mathMode:    TensorMathDefault,
	}

	// Allocate main handle
	var err error
	handle.handle, err = memory.Alloc(8192)
	if err != nil {
		return nil, fmt.Errorf("failed to allocate cuTENSOR handle: %v", err)
	}

	// Allocate workspace for operations
	handle.workspace, err = memory.Alloc(64 * 1024 * 1024) // 64MB default workspace
	if err != nil {
		handle.handle.Free()
		return nil, fmt.Errorf("failed to allocate cuTENSOR workspace: %v", err)
	}

	// Create stream handle
	handle.streamHandle, err = memory.Alloc(1024)
	if err != nil {
		handle.handle.Free()
		handle.workspace.Free()
		return nil, fmt.Errorf("failed to allocate stream handle: %v", err)
	}

	return handle, nil
}

// CreateCuTensorDescriptor creates a tensor descriptor
func CreateCuTensorDescriptor(dataType TensorDataType, dimensions []int, layout TensorLayout) (*CuTensorDescriptor, error) {
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}

	if len(dimensions) == 0 {
		return nil, fmt.Errorf("tensor must have at least one dimension")
	}
	if dataType < TensorFloat16 || dataType > TensorBFloat16 {
		return nil, fmt.Errorf("invalid tensor data type: %d", dataType)
	}
	if layout < TensorLayoutRowMajor || layout > TensorLayoutCustom {
		return nil, fmt.Errorf("invalid tensor layout: %d", layout)
	}
	maxInt := int(^uint(0) >> 1)
	size := getTensorDataTypeSize(dataType)
	for _, dim := range dimensions {
		if dim <= 0 {
			return nil, fmt.Errorf("tensor dimensions must be positive")
		}
		if size > maxInt/dim {
			return nil, fmt.Errorf("tensor size exceeds supported range")
		}
		size *= dim
	}

	// Calculate strides based on layout
	strides := make([]int, len(dimensions))
	elementSize := getTensorDataTypeSize(dataType)

	switch layout {
	case TensorLayoutRowMajor:
		strides[len(dimensions)-1] = 1
		for i := len(dimensions) - 2; i >= 0; i-- {
			strides[i] = strides[i+1] * dimensions[i+1]
		}
	case TensorLayoutColMajor:
		strides[0] = 1
		for i := 1; i < len(dimensions); i++ {
			strides[i] = strides[i-1] * dimensions[i-1]
		}
	default:
		// Custom layout - use default row major
		strides[len(dimensions)-1] = 1
		for i := len(dimensions) - 2; i >= 0; i-- {
			strides[i] = strides[i+1] * dimensions[i+1]
		}
	}

	// Scale strides by element size
	for i := range strides {
		strides[i] *= elementSize
	}

	desc := &CuTensorDescriptor{
		dataType:   dataType,
		layout:     layout,
		dimensions: make([]int, len(dimensions)),
		strides:    strides,
		baseOffset: 0,
		alignReq:   256, // 256-byte alignment for optimal performance
	}

	copy(desc.dimensions, dimensions)

	return desc, nil
}

// CreateNativeStridedCuTensorDescriptor creates a descriptor with strides in
// elements. Strides must be positive and satisfy cuTENSOR's non-overlapping
// dense-layout rule. The descriptor requires a native-only cuTENSOR handle.
// The allocation must cover the last addressed element, including padding.
func CreateNativeStridedCuTensorDescriptor(dataType TensorDataType, dimensions, strides []int) (*CuTensorDescriptor, error) {
	desc, err := CreateCuTensorDescriptor(dataType, dimensions, TensorLayoutCustom)
	if err != nil {
		return nil, err
	}
	if len(strides) != len(dimensions) {
		return nil, fmt.Errorf("tensor stride count must match rank")
	}
	type axis struct{ stride, dimension int }
	axes := make([]axis, len(strides))
	maxInt := int(^uint(0) >> 1)
	size := getTensorDataTypeSize(dataType)
	span := size
	for i, stride := range strides {
		if stride <= 0 || stride > maxInt/size {
			return nil, fmt.Errorf("tensor strides must be positive and representable")
		}
		byteStride := stride * size
		if dimensions[i]-1 > (maxInt-span)/byteStride {
			return nil, fmt.Errorf("tensor storage span exceeds supported range")
		}
		span += (dimensions[i] - 1) * byteStride
		desc.strides[i] = byteStride
		axes[i] = axis{stride, dimensions[i]}
	}
	slices.SortFunc(axes, func(a, b axis) int {
		if a.stride < b.stride {
			return -1
		}
		if a.stride > b.stride {
			return 1
		}
		if a.dimension < b.dimension {
			return -1
		}
		if a.dimension > b.dimension {
			return 1
		}
		return 0
	})
	for i := 1; i < len(axes); i++ {
		prev := axes[i-1]
		if prev.stride > maxInt/prev.dimension || axes[i].stride < prev.stride*prev.dimension {
			return nil, fmt.Errorf("tensor strides do not satisfy cuTENSOR non-overlap requirements")
		}
	}
	desc.nativeStrided = true
	return desc, nil
}

func tensorStorageBytes(desc *CuTensorDescriptor) int64 {
	span := int64(getTensorDataTypeSize(desc.dataType))
	for i, dim := range desc.dimensions {
		span += int64(dim-1) * int64(desc.strides[i])
	}
	return span
}

// Tensor Contraction Operations

func validateCuTensorContraction(descA *CuTensorDescriptor, modesA []int, descB *CuTensorDescriptor, modesB []int, descC *CuTensorDescriptor, modesC []int) error {
	if descA == nil || descB == nil || descC == nil {
		return fmt.Errorf("tensor descriptors cannot be nil")
	}
	if descA.dataType != descB.dataType || descA.dataType != descC.dataType {
		return fmt.Errorf("tensor contraction requires matching data types")
	}
	type modeInfo struct {
		extent  int
		tensors uint8
	}
	modes := make(map[int]modeInfo)
	for i, tensor := range []struct {
		desc   *CuTensorDescriptor
		labels []int
	}{{descA, modesA}, {descB, modesB}, {descC, modesC}} {
		if len(tensor.labels) != len(tensor.desc.dimensions) {
			return fmt.Errorf("mode count must match tensor dimensions")
		}
		flag := uint8(1 << i)
		for j, mode := range tensor.labels {
			if mode < 0 || mode >= math.MaxInt32 {
				return fmt.Errorf("invalid tensor mode: %d", mode)
			}
			info, exists := modes[mode]
			if info.tensors&flag != 0 {
				return fmt.Errorf("duplicate tensor mode: %d", mode)
			}
			if exists && info.extent != tensor.desc.dimensions[j] {
				return fmt.Errorf("tensor mode %d has mismatched dimensions", mode)
			}
			info.extent = tensor.desc.dimensions[j]
			info.tensors |= flag
			modes[mode] = info
		}
	}
	for mode, info := range modes {
		if info.tensors == 4 {
			return fmt.Errorf("output mode %d is absent from both inputs", mode)
		}
		if info.tensors == 1 || info.tensors == 2 {
			return fmt.Errorf("input-only mode %d is not shared for contraction", mode)
		}
	}
	return nil
}

// TensorContraction performs general tensor contraction
func (handle *CuTensorHandle) TensorContraction(
	alpha float64,
	tensorA *memory.Memory, descA *CuTensorDescriptor, modesA []int,
	tensorB *memory.Memory, descB *CuTensorDescriptor, modesB []int,
	beta float64,
	tensorC *memory.Memory, descC *CuTensorDescriptor, modesC []int,
	algorithm ContractionAlgorithm) error {

	_, err := handle.TensorContractionWithBackend(alpha, tensorA, descA, modesA, tensorB, descB, modesB, beta, tensorC, descC, modesC, algorithm)
	return err
}

// TensorContractionWithBackend reports the backend used by a successful
// synchronous contraction, including legacy fallback. On error the backend is
// empty; native execution may still have submitted work before failing.
func (handle *CuTensorHandle) TensorContractionWithBackend(
	alpha float64,
	tensorA *memory.Memory, descA *CuTensorDescriptor, modesA []int,
	tensorB *memory.Memory, descB *CuTensorDescriptor, modesB []int,
	beta float64,
	tensorC *memory.Memory, descC *CuTensorDescriptor, modesC []int,
	algorithm ContractionAlgorithm) (LibraryImplementationMode, error) {

	if err := handle.lockActive(); err != nil {
		return "", err
	}
	defer handle.mu.Unlock()
	if tensorA == nil || tensorB == nil || tensorC == nil {
		return "", fmt.Errorf("tensor pointers cannot be nil")
	}

	if err := validateCuTensorContraction(descA, modesA, descB, modesB, descC, modesC); err != nil {
		return "", err
	}
	if err := handle.validateNativeStridedDescriptors(descA, descB, descC); err != nil {
		return "", err
	}
	if handle.nativeOnly && algorithm != ContractionAlgoDefault {
		return "", fmt.Errorf("%w: non-default contraction algorithms are not implemented", ErrCuTensorUnsupported)
	}

	// Create contraction descriptor
	contractionDesc := &ContractionDescriptor{
		TensorA:   descA,
		TensorB:   descB,
		TensorC:   descC,
		ModesA:    modesA,
		ModesB:    modesB,
		ModesC:    modesC,
		Alpha:     alpha,
		Beta:      beta,
		Algorithm: algorithm,
		Workspace: handle.workspace,
	}
	if handle.useNativeTensorLayouts(descA, descB, descC) {
		err := handle.runNative(func() error {
			return executeNativeTensorContraction(handle, contractionDesc, tensorA, tensorB, tensorC)
		})
		if err == nil {
			return ImplementationModeNativeCUDA, nil
		}
		if handle.pending != nil || handle.nativeOnly || !errors.Is(err, errCuTensorUnsupported) {
			return "", err
		}
	}

	if err := executeTensorContraction(contractionDesc, tensorA, tensorB, tensorC); err != nil {
		return "", err
	}
	return ImplementationModeValidatedGo, nil
}

// TensorContractionAsync enqueues a native-only contraction using a temporary
// plan. Setup may block. The plan, stream and buffers remain retained until
// Synchronize, another handle operation or Destroy completes. Synchronize even
// after an error, since work may have been submitted.
func (handle *CuTensorHandle) TensorContractionAsync(
	stream *streams.NativeStream, alpha float64,
	tensorA *memory.Memory, descA *CuTensorDescriptor, modesA []int,
	tensorB *memory.Memory, descB *CuTensorDescriptor, modesB []int,
	beta float64,
	tensorC *memory.Memory, descC *CuTensorDescriptor, modesC []int,
	algorithm ContractionAlgorithm) error {

	if err := handle.lockActive(); err != nil {
		return err
	}
	defer handle.mu.Unlock()
	if !handle.nativeOnly {
		return fmt.Errorf("%w: asynchronous contraction requires a native-only handle", ErrCuTensorUnsupported)
	}
	if stream == nil || stream.DeviceID() != handle.deviceID {
		return fmt.Errorf("stream must belong to the cuTENSOR handle device")
	}
	if tensorA == nil || tensorB == nil || tensorC == nil {
		return fmt.Errorf("tensor pointers cannot be nil")
	}
	if err := validateCuTensorContraction(descA, modesA, descB, modesB, descC, modesC); err != nil {
		return err
	}
	if err := handle.validateNativeStridedDescriptors(descA, descB, descC); err != nil {
		return err
	}
	if algorithm != ContractionAlgoDefault {
		return fmt.Errorf("%w: non-default contraction algorithms are not implemented", ErrCuTensorUnsupported)
	}
	desc := &ContractionDescriptor{
		TensorA: descA, TensorB: descB, TensorC: descC,
		ModesA: modesA, ModesB: modesB, ModesC: modesC,
		Alpha: alpha, Beta: beta, Algorithm: algorithm,
	}
	return handle.runNative(func() error {
		return executeNativeTensorContractionAsync(handle, stream, desc, tensorA, tensorB, tensorC)
	})
}

// BatchedTensorContraction performs batched tensor contractions
func (handle *CuTensorHandle) BatchedTensorContraction(
	batchCount int,
	alpha float64,
	tensorA []*memory.Memory, descA *CuTensorDescriptor, modesA []int,
	tensorB []*memory.Memory, descB *CuTensorDescriptor, modesB []int,
	beta float64,
	tensorC []*memory.Memory, descC *CuTensorDescriptor, modesC []int,
	algorithm ContractionAlgorithm) error {

	if batchCount <= 0 {
		return fmt.Errorf("batch count must be positive: %d", batchCount)
	}

	if len(tensorA) != batchCount || len(tensorB) != batchCount || len(tensorC) != batchCount {
		return fmt.Errorf("tensor array sizes must match batch count")
	}

	// Execute each contraction in the batch
	for i := range batchCount {
		err := handle.TensorContraction(
			alpha, tensorA[i], descA, modesA,
			tensorB[i], descB, modesB,
			beta, tensorC[i], descC, modesC,
			algorithm)
		if err != nil {
			return fmt.Errorf("batched contraction failed at index %d: %v", i, err)
		}
	}

	return nil
}

// Element-wise Operations

// TensorElementwiseAdd performs element-wise addition
func (handle *CuTensorHandle) TensorElementwiseAdd(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorB *memory.Memory, descB *CuTensorDescriptor,
	gamma float64, tensorC *memory.Memory, descC *CuTensorDescriptor) error {

	_, err := handle.TensorElementwiseAddWithBackend(alpha, tensorA, descA, beta, tensorB, descB, gamma, tensorC, descC)
	return err
}

// TensorElementwiseAddWithBackend reports the backend used by a successful
// synchronous addition. On error the backend is empty; native execution may
// still have submitted work before failing.
func (handle *CuTensorHandle) TensorElementwiseAddWithBackend(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorB *memory.Memory, descB *CuTensorDescriptor,
	gamma float64, tensorC *memory.Memory, descC *CuTensorDescriptor) (LibraryImplementationMode, error) {
	return handle.tensorElementwiseWithBackend(alpha, tensorA, descA, beta, tensorB, descB, gamma, tensorC, descC, false)
}

// TensorElementwiseMul performs element-wise multiplication
func (handle *CuTensorHandle) TensorElementwiseMul(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorB *memory.Memory, descB *CuTensorDescriptor,
	gamma float64, tensorC *memory.Memory, descC *CuTensorDescriptor) error {

	_, err := handle.TensorElementwiseMulWithBackend(alpha, tensorA, descA, beta, tensorB, descB, gamma, tensorC, descC)
	return err
}

// TensorElementwiseMulWithBackend reports the backend used by a successful
// synchronous multiplication. On error the backend is empty; native execution
// may still have submitted work before failing.
func (handle *CuTensorHandle) TensorElementwiseMulWithBackend(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorB *memory.Memory, descB *CuTensorDescriptor,
	gamma float64, tensorC *memory.Memory, descC *CuTensorDescriptor) (LibraryImplementationMode, error) {
	return handle.tensorElementwiseWithBackend(alpha, tensorA, descA, beta, tensorB, descB, gamma, tensorC, descC, true)
}

func (handle *CuTensorHandle) tensorElementwiseWithBackend(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorB *memory.Memory, descB *CuTensorDescriptor,
	gamma float64, tensorC *memory.Memory, descC *CuTensorDescriptor, multiply bool) (LibraryImplementationMode, error) {
	if err := handle.lockActive(); err != nil {
		return "", err
	}
	defer handle.mu.Unlock()
	if err := handle.validateNativeStridedDescriptors(descA, descB, descC); err != nil {
		return "", err
	}
	if tensorA == nil || tensorB == nil || tensorC == nil {
		return "", fmt.Errorf("tensor pointers cannot be nil")
	}
	if !validateTensorCompatibility(descA, descB, descC) {
		return "", fmt.Errorf("tensor dimensions are not compatible for element-wise operations")
	}
	if handle.useNativeTensorLayouts(descA, descB, descC) {
		err := handle.runNative(func() error {
			return executeNativeTensorElementwise(handle, descA, tensorA, descB, tensorB, descC, tensorC, alpha, beta, gamma, multiply)
		})
		if err == nil {
			return ImplementationModeNativeCUDA, nil
		}
		if handle.pending != nil || handle.nativeOnly || !errors.Is(err, errCuTensorUnsupported) {
			return "", err
		}
	}

	if err := executeTensorElementwise(descA, tensorA, descB, tensorB, descC, tensorC, alpha, beta, gamma, multiply); err != nil {
		return "", err
	}
	return ImplementationModeValidatedGo, nil
}

// TensorElementwiseAddAsync enqueues native-only elementwise addition on stream.
// Its synchronization and retention rules match TensorPermuteAsync.
func (handle *CuTensorHandle) TensorElementwiseAddAsync(
	stream *streams.NativeStream,
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorB *memory.Memory, descB *CuTensorDescriptor,
	gamma float64, tensorC *memory.Memory, descC *CuTensorDescriptor) error {
	return handle.tensorElementwiseAsync(stream, alpha, tensorA, descA, beta, tensorB, descB, gamma, tensorC, descC, false)
}

// TensorElementwiseMulAsync enqueues native-only elementwise multiplication on
// stream. Its synchronization and retention rules match TensorPermuteAsync.
func (handle *CuTensorHandle) TensorElementwiseMulAsync(
	stream *streams.NativeStream,
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorB *memory.Memory, descB *CuTensorDescriptor,
	gamma float64, tensorC *memory.Memory, descC *CuTensorDescriptor) error {
	return handle.tensorElementwiseAsync(stream, alpha, tensorA, descA, beta, tensorB, descB, gamma, tensorC, descC, true)
}

func (handle *CuTensorHandle) tensorElementwiseAsync(
	stream *streams.NativeStream,
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorB *memory.Memory, descB *CuTensorDescriptor,
	gamma float64, tensorC *memory.Memory, descC *CuTensorDescriptor, multiply bool) error {
	if err := handle.lockActive(); err != nil {
		return err
	}
	defer handle.mu.Unlock()
	if !handle.nativeOnly {
		return fmt.Errorf("%w: asynchronous elementwise operations require a native-only handle", ErrCuTensorUnsupported)
	}
	if stream == nil || tensorA == nil || tensorB == nil || tensorC == nil {
		return fmt.Errorf("stream and tensor pointers cannot be nil")
	}
	if stream.DeviceID() != handle.deviceID {
		return fmt.Errorf("stream device does not match cuTENSOR handle device")
	}
	if !validateTensorCompatibility(descA, descB, descC) {
		return fmt.Errorf("tensor dimensions and data types are not compatible for element-wise operations")
	}
	return handle.runNative(func() error {
		return executeNativeTensorElementwiseAsync(handle, stream, descA, tensorA, descB, tensorB, descC, tensorC, alpha, beta, gamma, multiply)
	})
}

// Tensor Reduction Operations

// TensorReduce performs tensor reduction along specified modes
func (handle *CuTensorHandle) TensorReduce(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorC *memory.Memory, descC *CuTensorDescriptor,
	reduceModes []int, reductionOp TensorReduction) error {

	_, err := handle.TensorReduceWithBackend(alpha, tensorA, descA, beta, tensorC, descC, reduceModes, reductionOp)
	return err
}

// TensorReduceWithBackend reports the backend used by a successful
// synchronous reduction, including legacy fallback. On error the backend is
// empty; native execution may still have submitted work before failing.
func (handle *CuTensorHandle) TensorReduceWithBackend(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorC *memory.Memory, descC *CuTensorDescriptor,
	reduceModes []int, reductionOp TensorReduction) (LibraryImplementationMode, error) {

	if err := handle.lockActive(); err != nil {
		return "", err
	}
	defer handle.mu.Unlock()
	if err := handle.validateNativeStridedDescriptors(descA, descC); err != nil {
		return "", err
	}
	if err := validateCuTensorReduction(tensorA, descA, tensorC, descC, reduceModes, reductionOp); err != nil {
		return "", err
	}
	if handle.useNativeTensorLayouts(descA, descC) {
		err := handle.runNative(func() error {
			return executeNativeTensorReduce(handle, descA, tensorA, descC, tensorC, reduceModes, reductionOp, alpha, beta)
		})
		if err == nil {
			return ImplementationModeNativeCUDA, nil
		}
		if handle.pending != nil || handle.nativeOnly || !errors.Is(err, errCuTensorUnsupported) {
			return "", err
		}
	}

	if err := executeTensorReduce(descA, tensorA, descC, tensorC, reduceModes, reductionOp, alpha, beta); err != nil {
		return "", err
	}
	return ImplementationModeValidatedGo, nil
}

func validateCuTensorReduction(tensorA *memory.Memory, descA *CuTensorDescriptor, tensorC *memory.Memory, descC *CuTensorDescriptor, reduceModes []int, reductionOp TensorReduction) error {
	if tensorA == nil || tensorC == nil || descA == nil || descC == nil {
		return fmt.Errorf("tensor pointers and descriptors cannot be nil")
	}
	if descA.dataType != descC.dataType {
		return fmt.Errorf("tensor reduction requires matching data types")
	}
	if reductionOp < TensorReduceSum || reductionOp > TensorReduceAll {
		return fmt.Errorf("invalid reduction operation: %d", reductionOp)
	}
	if len(reduceModes) == 0 {
		return fmt.Errorf("must specify at least one reduction mode")
	}

	// Validate reduction modes
	reduced := make([]bool, len(descA.dimensions))
	for _, mode := range reduceModes {
		if mode < 0 || mode >= len(descA.dimensions) || reduced[mode] {
			return fmt.Errorf("invalid reduction mode: %d", mode)
		}
		reduced[mode] = true
	}
	expected := make([]int, 0, len(descA.dimensions)-len(reduceModes))
	for i, dim := range descA.dimensions {
		if !reduced[i] {
			expected = append(expected, dim)
		}
	}
	if len(expected) == 0 {
		expected = []int{1}
	}
	if !slices.Equal(expected, descC.dimensions) {
		return fmt.Errorf("reduction output dimensions do not match unreduced dimensions")
	}
	return nil
}

// TensorReduceAsync enqueues a native-only sum, min, max, mean, L1, L2 or
// infinity norm reduction. Synchronization and retention rules match
// TensorPermuteAsync.
func (handle *CuTensorHandle) TensorReduceAsync(
	stream *streams.NativeStream, alpha float64,
	tensorA *memory.Memory, descA *CuTensorDescriptor,
	beta float64, tensorC *memory.Memory, descC *CuTensorDescriptor,
	reduceModes []int, reductionOp TensorReduction) error {
	if err := handle.lockActive(); err != nil {
		return err
	}
	defer handle.mu.Unlock()
	if !handle.nativeOnly {
		return fmt.Errorf("%w: asynchronous reduction requires a native-only handle", ErrCuTensorUnsupported)
	}
	if stream == nil {
		return fmt.Errorf("stream cannot be nil")
	}
	if stream.DeviceID() != handle.deviceID {
		return fmt.Errorf("stream device does not match cuTENSOR handle device")
	}
	if err := validateCuTensorReduction(tensorA, descA, tensorC, descC, reduceModes, reductionOp); err != nil {
		return err
	}
	return handle.runNative(func() error {
		return executeNativeTensorReduceAsync(handle, stream, descA, tensorA, descC, tensorC, reduceModes, reductionOp, alpha, beta)
	})
}

// Tensor Transformation Operations

// TensorPermute performs tensor permutation (transpose generalization)
func (handle *CuTensorHandle) TensorPermute(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	tensorC *memory.Memory, descC *CuTensorDescriptor,
	perm []int) error {

	_, err := handle.TensorPermuteWithBackend(alpha, tensorA, descA, tensorC, descC, perm)
	return err
}

// TensorPermuteWithBackend reports the backend used by a successful
// synchronous permutation, including legacy fallback. On error the backend is
// empty; native execution may still have submitted work before failing.
func (handle *CuTensorHandle) TensorPermuteWithBackend(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	tensorC *memory.Memory, descC *CuTensorDescriptor,
	perm []int) (LibraryImplementationMode, error) {

	if err := handle.lockActive(); err != nil {
		return "", err
	}
	defer handle.mu.Unlock()
	if err := handle.validateNativeStridedDescriptors(descA, descC); err != nil {
		return "", err
	}
	if tensorA == nil || tensorC == nil || descA == nil || descC == nil {
		return "", fmt.Errorf("tensor pointers and descriptors cannot be nil")
	}
	if err := validateCuTensorPermutation(descA, descC, perm); err != nil {
		return "", err
	}
	if handle.useNativeTensorLayouts(descA, descC) {
		err := handle.runNative(func() error {
			return executeNativeTensorPermute(handle, descA, tensorA, descC, tensorC, perm, alpha)
		})
		if err == nil {
			return ImplementationModeNativeCUDA, nil
		}
		if handle.pending != nil || handle.nativeOnly || !errors.Is(err, errCuTensorUnsupported) {
			return "", err
		}
	}

	if err := executeTensorPermute(descA, tensorA, descC, tensorC, perm, alpha); err != nil {
		return "", err
	}
	return ImplementationModeValidatedGo, nil
}

// TensorPermuteAsync enqueues a native-only permutation on stream. The stream
// and buffers remain retained until handle.Synchronize, another handle
// operation, or Destroy completes. Synchronize even after a launch error.
// A subsequent operation on this handle waits for the previous one.
func (handle *CuTensorHandle) TensorPermuteAsync(
	stream *streams.NativeStream, alpha float64,
	tensorA *memory.Memory, descA *CuTensorDescriptor,
	tensorC *memory.Memory, descC *CuTensorDescriptor, perm []int) error {

	if err := handle.lockActive(); err != nil {
		return err
	}
	defer handle.mu.Unlock()
	if !handle.nativeOnly {
		return fmt.Errorf("%w: asynchronous permutation requires a native-only handle", ErrCuTensorUnsupported)
	}
	if stream == nil || tensorA == nil || tensorC == nil || descA == nil || descC == nil {
		return fmt.Errorf("stream, tensor pointers and descriptors cannot be nil")
	}
	if stream.DeviceID() != handle.deviceID {
		return fmt.Errorf("stream device does not match cuTENSOR handle device")
	}
	if err := validateCuTensorPermutation(descA, descC, perm); err != nil {
		return err
	}
	return handle.runNative(func() error {
		return executeNativeTensorPermuteAsync(handle, stream, descA, tensorA, descC, tensorC, perm, alpha)
	})
}

func validateCuTensorPermutation(descA, descC *CuTensorDescriptor, perm []int) error {
	if descA.dataType != descC.dataType {
		return fmt.Errorf("tensor permutation requires matching data types")
	}
	if len(perm) != len(descA.dimensions) {
		return fmt.Errorf("permutation array length must match tensor dimensions")
	}
	if len(descC.dimensions) != len(perm) {
		return fmt.Errorf("permutation output rank must match input rank")
	}
	used := make([]bool, len(perm))
	for i, p := range perm {
		if p < 0 || p >= len(perm) || used[p] {
			return fmt.Errorf("invalid permutation array")
		}
		if descC.dimensions[p] != descA.dimensions[i] {
			return fmt.Errorf("permutation output dimensions do not match input")
		}
		used[p] = true
	}
	return nil
}

// TensorCopy copies values in logical row-major order, reshaping and converting
// layouts when the descriptors have the same element count and data type.
// Native copies require equal shapes and distinct buffers.
func (handle *CuTensorHandle) TensorCopy(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	tensorC *memory.Memory, descC *CuTensorDescriptor) error {

	_, err := handle.TensorCopyWithBackend(alpha, tensorA, descA, tensorC, descC)
	return err
}

// TensorCopyWithBackend reports the backend used by a successful synchronous
// copy. On error the backend is empty; native execution may still have
// submitted work before failing.
func (handle *CuTensorHandle) TensorCopyWithBackend(
	alpha float64, tensorA *memory.Memory, descA *CuTensorDescriptor,
	tensorC *memory.Memory, descC *CuTensorDescriptor) (LibraryImplementationMode, error) {

	if err := handle.lockActive(); err != nil {
		return "", err
	}
	defer handle.mu.Unlock()
	if err := handle.validateNativeStridedDescriptors(descA, descC); err != nil {
		return "", err
	}
	if tensorA == nil || tensorC == nil || descA == nil || descC == nil {
		return "", fmt.Errorf("tensor pointers and descriptors cannot be nil")
	}
	if descA.dataType != descC.dataType {
		return "", fmt.Errorf("tensor copy requires matching data types")
	}
	if !validateTensorSameSize(descA, descC) {
		return "", fmt.Errorf("tensors must have the same total size for copy operation")
	}
	if handle.native && handle.nativeOnly && slices.Equal(descA.dimensions, descC.dimensions) && tensorA.Ptr() != tensorC.Ptr() {
		perm := make([]int, len(descA.dimensions))
		for i := range perm {
			perm[i] = i
		}
		err := handle.runNative(func() error {
			return executeNativeTensorPermute(handle, descA, tensorA, descC, tensorC, perm, alpha)
		})
		if err != nil {
			return "", err
		}
		return ImplementationModeNativeCUDA, nil
	}
	if handle.nativeOnly {
		return "", errCuTensorUnsupported
	}

	if err := executeTensorCopy(descA, tensorA, descC, tensorC, alpha); err != nil {
		return "", err
	}
	return ImplementationModeValidatedGo, nil
}

// TensorCopyAsync enqueues a native-only equal-shape copy or layout conversion
// on stream. Its synchronization and retention rules match TensorPermuteAsync.
func (handle *CuTensorHandle) TensorCopyAsync(
	stream *streams.NativeStream, alpha float64,
	tensorA *memory.Memory, descA *CuTensorDescriptor,
	tensorC *memory.Memory, descC *CuTensorDescriptor) error {

	if descA == nil || descC == nil {
		return fmt.Errorf("tensor descriptors cannot be nil")
	}
	if !slices.Equal(descA.dimensions, descC.dimensions) {
		return fmt.Errorf("%w: asynchronous copy requires equal shapes", ErrCuTensorUnsupported)
	}
	perm := make([]int, len(descA.dimensions))
	for i := range perm {
		perm[i] = i
	}
	return handle.TensorPermuteAsync(stream, alpha, tensorA, descA, tensorC, descC, perm)
}

// Plan-based Execution for Optimization

// CreateContractionPlan creates an optimized execution plan for tensor contraction
func (handle *CuTensorHandle) CreateContractionPlan(
	descA *CuTensorDescriptor, modesA []int,
	descB *CuTensorDescriptor, modesB []int,
	descC *CuTensorDescriptor, modesC []int,
	algorithm ContractionAlgorithm) (*TensorPlan, error) {

	if err := handle.lockActive(); err != nil {
		return nil, err
	}
	defer handle.mu.Unlock()
	if err := validateCuTensorContraction(descA, modesA, descB, modesB, descC, modesC); err != nil {
		return nil, err
	}
	if err := handle.validateNativeStridedDescriptors(descA, descB, descC); err != nil {
		return nil, err
	}
	if handle.nativeOnly && algorithm != ContractionAlgoDefault {
		return nil, fmt.Errorf("%w: non-default contraction algorithms are not implemented", ErrCuTensorUnsupported)
	}
	// Generate plan key for caching
	planKey := generatePlanKey(descA, descB, descC, modesA, modesB, modesC, algorithm)

	// Check if plan exists in cache
	if cachedPlan, exists := handle.planCache[planKey]; exists {
		if cachedPlan.handle != nil || cachedPlan.nativeHandle != 0 {
			return cachedPlan, nil
		}
		if cachedPlan.nativeOpDesc != 0 || cachedPlan.nativePlanPref != 0 || cachedPlan.nativeDescA != 0 || cachedPlan.nativeDescB != 0 || cachedPlan.nativeDescC != 0 {
			return nil, fmt.Errorf("cached tensor plan cleanup is incomplete")
		}
		delete(handle.planCache, planKey)
	}
	if handle.useNativeTensorLayouts(descA, descB, descC) {
		var plan *TensorPlan
		err := handle.runNative(func() error {
			var planErr error
			plan, planErr = createNativeContractionPlan(handle, descA, modesA, descB, modesB, descC, modesC, algorithm)
			return planErr
		})
		if err == nil {
			handle.planCache[planKey] = plan
			return plan, nil
		}
		if plan != nil {
			return nil, errors.Join(err, plan.destroyLocked())
		}
		if handle.nativeOnly || !errors.Is(err, errCuTensorUnsupported) {
			return nil, err
		}
	}
	return createDeterministicContractionPlan(handle, planKey, descA, modesA, descB, modesB, descC, modesC, algorithm)
}

func createDeterministicContractionPlan(
	handle *CuTensorHandle,
	planKey string,
	descA *CuTensorDescriptor, modesA []int,
	descB *CuTensorDescriptor, modesB []int,
	descC *CuTensorDescriptor, modesC []int,
	algorithm ContractionAlgorithm,
) (*TensorPlan, error) {
	// Create new plan
	planHandle, err := memory.Alloc(2048)
	if err != nil {
		return nil, fmt.Errorf("failed to allocate plan handle: %v", err)
	}

	plan := &TensorPlan{
		owner:     handle,
		handle:    planHandle,
		operation: TensorOpContraction,
		algorithm: algorithm,
		descA:     descA,
		descB:     descB,
		descC:     descC,
		modesA:    append([]int(nil), modesA...),
		modesB:    append([]int(nil), modesB...),
		modesC:    append([]int(nil), modesC...),
	}

	// Calculate optimal workspace size
	plan.workspaceSize = calculateOptimalWorkspaceSize(descA, descB, descC, algorithm)

	// Estimate execution time and memory requirements
	plan.executionTime = estimateContractionTime(descA, descB, descC, algorithm)
	plan.memoryReq = calculateMemoryRequirement(descA, descB, descC)

	// Cache the plan
	handle.planCache[planKey] = plan

	return plan, nil
}

// ExecuteContractionPlan executes a pre-compiled contraction plan
func (handle *CuTensorHandle) ExecuteContractionPlan(
	plan *TensorPlan,
	alpha float64,
	tensorA *memory.Memory, tensorB *memory.Memory,
	beta float64,
	tensorC *memory.Memory) error {

	_, err := handle.ExecuteContractionPlanWithBackend(plan, alpha, tensorA, tensorB, beta, tensorC)
	return err
}

// ExecuteContractionPlanWithBackend executes a contraction and reports the
// backend actually used, including legacy fallback. On error the backend is
// empty; native execution may still have submitted work before failing.
func (handle *CuTensorHandle) ExecuteContractionPlanWithBackend(
	plan *TensorPlan,
	alpha float64,
	tensorA *memory.Memory, tensorB *memory.Memory,
	beta float64,
	tensorC *memory.Memory) (LibraryImplementationMode, error) {

	if err := handle.lockActive(); err != nil {
		return "", err
	}
	defer handle.mu.Unlock()
	if err := handle.validateContractionPlanExecution(plan, tensorA, tensorB, tensorC); err != nil {
		return "", err
	}
	if handle.native && plan.native {
		err := handle.runNative(func() error {
			return executeNativeContractionPlan(handle, plan, alpha, tensorA, tensorB, beta, tensorC)
		})
		if err == nil {
			return ImplementationModeNativeCUDA, nil
		}
		if handle.pending != nil || handle.nativeOnly || !errors.Is(err, errCuTensorUnsupported) {
			return "", err
		}
	}

	// Ensure workspace is large enough
	if !plan.native && plan.workspaceSize > 0 && (handle.workspace == nil || handle.workspace.Size() < plan.workspaceSize) {
		// Reallocate larger workspace
		if handle.workspace != nil {
			handle.workspace.Free()
		}
		newWorkspace, err := memory.Alloc(plan.workspaceSize)
		if err != nil {
			return "", fmt.Errorf("failed to allocate larger workspace: %v", err)
		}
		handle.workspace = newWorkspace
	}

	contractionDesc := &ContractionDescriptor{
		TensorA:   plan.descA,
		TensorB:   plan.descB,
		TensorC:   plan.descC,
		ModesA:    plan.modesA,
		ModesB:    plan.modesB,
		ModesC:    plan.modesC,
		Alpha:     alpha,
		Beta:      beta,
		Algorithm: plan.algorithm,
		Workspace: handle.workspace,
	}
	if err := executeTensorContraction(contractionDesc, tensorA, tensorB, tensorC); err != nil {
		return "", err
	}
	return ImplementationModeValidatedGo, nil
}

func (handle *CuTensorHandle) validateContractionPlanExecution(plan *TensorPlan, tensorA, tensorB, tensorC *memory.Memory) error {
	if plan == nil {
		return fmt.Errorf("invalid or destroyed plan")
	}
	if plan.owner != handle {
		return fmt.Errorf("contraction plan belongs to a different cuTENSOR handle")
	}
	if tensorA == nil || tensorB == nil || tensorC == nil {
		return fmt.Errorf("tensor pointers cannot be nil")
	}
	if plan.handle == nil && (!plan.native || plan.nativeHandle == 0) {
		return fmt.Errorf("invalid or destroyed plan")
	}
	return nil
}

// ExecuteContractionPlanAsync enqueues a native-only planned contraction on
// stream. Its synchronization and retention rules match TensorPermuteAsync;
// destroying the plan also drains pending work on its owner handle.
func (handle *CuTensorHandle) ExecuteContractionPlanAsync(
	stream *streams.NativeStream, plan *TensorPlan, alpha float64,
	tensorA *memory.Memory, tensorB *memory.Memory, beta float64, tensorC *memory.Memory) error {
	if err := handle.lockActive(); err != nil {
		return err
	}
	defer handle.mu.Unlock()
	if !handle.nativeOnly {
		return fmt.Errorf("%w: asynchronous contraction requires a native-only handle", ErrCuTensorUnsupported)
	}
	if stream == nil {
		return fmt.Errorf("stream cannot be nil")
	}
	if stream.DeviceID() != handle.deviceID {
		return fmt.Errorf("stream device does not match cuTENSOR handle device")
	}
	if err := handle.validateContractionPlanExecution(plan, tensorA, tensorB, tensorC); err != nil {
		return err
	}
	if !plan.native {
		return errCuTensorUnsupported
	}
	return handle.runNative(func() error {
		return executeNativeContractionPlanAsync(handle, stream, plan, alpha, tensorA, tensorB, beta, tensorC)
	})
}

// Utility Functions

// calculateContractionComplexity estimates the computational complexity of a contraction
func calculateContractionComplexity(desc *ContractionDescriptor) int {
	// Basic complexity estimation based on tensor dimensions
	elementsA := calculateTensorElements(desc.TensorA)
	elementsB := calculateTensorElements(desc.TensorB)
	elementsC := calculateTensorElements(desc.TensorC)

	// Estimate based on the largest tensor and algorithm
	maxElements := elementsA
	if elementsB > maxElements {
		maxElements = elementsB
	}
	if elementsC > maxElements {
		maxElements = elementsC
	}

	baseComplexity := maxElements

	// Algorithm-specific complexity modifiers
	switch desc.Algorithm {
	case ContractionAlgoGEMM:
		return baseComplexity * 2
	case ContractionAlgoTensorCore:
		return baseComplexity / 2 // Hardware acceleration
	case ContractionAlgoOptimal:
		return baseComplexity * 3
	case ContractionAlgoFastest:
		return baseComplexity / 2
	case ContractionAlgoLowestMemory:
		return baseComplexity * 4
	default:
		return baseComplexity
	}
}

// calculateTensorElements calculates total number of elements in a tensor
func calculateTensorElements(desc *CuTensorDescriptor) int {
	if len(desc.dimensions) == 0 {
		return 0
	}

	elements := 1
	for _, dim := range desc.dimensions {
		elements *= dim
	}
	return elements
}

// validateTensorCompatibility checks if tensors are compatible for element-wise operations
func validateTensorCompatibility(descA, descB, descC *CuTensorDescriptor) bool {
	if descA == nil || descB == nil || descC == nil || descA.dataType != descB.dataType || descA.dataType != descC.dataType {
		return false
	}
	// Check if all tensors have same dimensions
	if len(descA.dimensions) != len(descB.dimensions) || len(descB.dimensions) != len(descC.dimensions) {
		return false
	}

	for i := range descA.dimensions {
		if descA.dimensions[i] != descB.dimensions[i] || descB.dimensions[i] != descC.dimensions[i] {
			return false
		}
	}

	return true
}

// validateTensorSameSize checks if tensors have the same total size
func validateTensorSameSize(descA, descB *CuTensorDescriptor) bool {
	return calculateTensorElements(descA) == calculateTensorElements(descB)
}

// getTensorDataTypeSize returns the size in bytes for tensor data types
func getTensorDataTypeSize(dataType TensorDataType) int {
	switch dataType {
	case TensorFloat16, TensorBFloat16:
		return 2
	case TensorFloat32:
		return 4
	case TensorFloat64:
		return 8
	case TensorComplex32:
		return 8
	case TensorComplex64:
		return 16
	case TensorInt8, TensorUInt8:
		return 1
	case TensorInt16, TensorUInt16:
		return 2
	case TensorInt32, TensorUInt32:
		return 4
	case TensorInt64, TensorUInt64:
		return 8
	default:
		return 4
	}
}

// getContractionKernelName returns the kernel name for a contraction algorithm
func getContractionKernelName(algorithm ContractionAlgorithm) string {
	switch algorithm {
	case ContractionAlgoGEMM:
		return "tensorContractionGEMM"
	case ContractionAlgoTensorCore:
		return "tensorContractionTensorCore"
	case ContractionAlgoOptimal:
		return "tensorContractionOptimal"
	case ContractionAlgoFastest:
		return "tensorContractionFast"
	case ContractionAlgoLowestMemory:
		return "tensorContractionMemOpt"
	default:
		return "tensorContractionDefault"
	}
}

// generatePlanKey generates a unique key for plan caching
func generatePlanKey(descA, descB, descC *CuTensorDescriptor, modesA, modesB, modesC []int, algorithm ContractionAlgorithm) string {
	return fmt.Sprintf("plan_%v_%v_%v_%v_%v_%v_%d",
		tensorPlanDescriptorKey(descA), tensorPlanDescriptorKey(descB), tensorPlanDescriptorKey(descC),
		modesA, modesB, modesC, algorithm)
}

func tensorPlanDescriptorKey(desc *CuTensorDescriptor) string {
	return fmt.Sprintf("%d:%d:%v:%v:%d:%d", desc.dataType, desc.layout, desc.dimensions, desc.strides, desc.baseOffset, desc.alignReq)
}

// calculateOptimalWorkspaceSize calculates the optimal workspace size for an operation
func calculateOptimalWorkspaceSize(descA, descB, descC *CuTensorDescriptor, algorithm ContractionAlgorithm) int64 {
	baseSize := int64(calculateTensorElements(descA) * getTensorDataTypeSize(descA.dataType))

	// Algorithm-specific workspace requirements
	switch algorithm {
	case ContractionAlgoOptimal:
		return baseSize * 4
	case ContractionAlgoTensorCore:
		return baseSize * 2
	case ContractionAlgoLowestMemory:
		return baseSize / 2
	default:
		return baseSize * 2
	}
}

// estimateContractionTime estimates execution time for a contraction
func estimateContractionTime(descA, descB, descC *CuTensorDescriptor, algorithm ContractionAlgorithm) float64 {
	complexity := float64(calculateTensorElements(descA) + calculateTensorElements(descB) + calculateTensorElements(descC))

	switch algorithm {
	case ContractionAlgoFastest:
		return complexity * 0.5e-9 // 0.5 ns per element
	case ContractionAlgoTensorCore:
		return complexity * 0.2e-9 // 0.2 ns per element (hardware acceleration)
	case ContractionAlgoOptimal:
		return complexity * 1.0e-9 // 1.0 ns per element
	default:
		return complexity * 2.0e-9 // 2.0 ns per element
	}
}

// calculateMemoryRequirement calculates total memory requirement for tensors
func calculateMemoryRequirement(descA, descB, descC *CuTensorDescriptor) int64 {
	sizeA := tensorStorageBytes(descA)
	sizeB := tensorStorageBytes(descB)
	sizeC := tensorStorageBytes(descC)

	return sizeA + sizeB + sizeC
}

// Destroy cleans up cuTENSOR handle resources
func (handle *CuTensorHandle) Destroy() error {
	if handle == nil {
		return fmt.Errorf("nil cuTENSOR handle")
	}
	handle.mu.Lock()
	defer handle.mu.Unlock()
	if err := handle.drainNativeWork(); err != nil {
		return err
	}
	// Free plan cache
	for _, plan := range handle.planCache {
		if plan != nil {
			if err := plan.destroyLocked(); err != nil {
				return err
			}
		}
	}
	handle.planCache = make(map[string]*TensorPlan)

	if handle.nativeHandle != 0 {
		if err := internal.RunOnDevice(handle.deviceID, func() error { return destroyNativeCuTensorHandle(handle) }); err != nil {
			return err
		}
	}

	// Free workspace
	if handle.workspace != nil {
		if err := handle.workspace.Free(); err != nil {
			return fmt.Errorf("free cuTENSOR workspace: %w", err)
		}
		handle.workspace = nil
	}

	// Free stream handle
	if handle.streamHandle != nil {
		if err := handle.streamHandle.Free(); err != nil {
			return fmt.Errorf("free cuTENSOR stream handle: %w", err)
		}
		handle.streamHandle = nil
	}

	// Free main handle
	if handle.handle != nil {
		if err := handle.handle.Free(); err != nil {
			return fmt.Errorf("free cuTENSOR handle: %w", err)
		}
		handle.handle = nil
	}

	return nil
}

func executeTensorElementwise(descA *CuTensorDescriptor, tensorA *memory.Memory, descB *CuTensorDescriptor, tensorB *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, alpha, beta, gamma float64, multiply bool) error {
	switch descA.dataType {
	case TensorFloat32:
		valuesA, err := readMathFloat32Memory(tensorA, calculateTensorElements(descA))
		if err != nil {
			return err
		}
		valuesB, err := readMathFloat32Memory(tensorB, calculateTensorElements(descB))
		if err != nil {
			return err
		}
		valuesC, err := readMathFloat32Memory(tensorC, calculateTensorElements(descC))
		if err != nil {
			return err
		}
		for index := range valuesC {
			result := alpha * float64(valuesA[index])
			if multiply {
				result *= beta * float64(valuesB[index])
			} else {
				result += beta * float64(valuesB[index])
			}
			result += gamma * float64(valuesC[index])
			valuesC[index] = float32(result)
		}
		return writeMathFloat32Memory(tensorC, valuesC)
	case TensorFloat64:
		valuesA, err := readMathFloat64Memory(tensorA, calculateTensorElements(descA))
		if err != nil {
			return err
		}
		valuesB, err := readMathFloat64Memory(tensorB, calculateTensorElements(descB))
		if err != nil {
			return err
		}
		valuesC, err := readMathFloat64Memory(tensorC, calculateTensorElements(descC))
		if err != nil {
			return err
		}
		for index := range valuesC {
			result := alpha * valuesA[index]
			if multiply {
				result *= beta * valuesB[index]
			} else {
				result += beta * valuesB[index]
			}
			result += gamma * valuesC[index]
			valuesC[index] = result
		}
		return writeMathFloat64Memory(tensorC, valuesC)
	default:
		return fmt.Errorf("cuTENSOR deterministic path supports TensorFloat32 and TensorFloat64, got %d", descA.dataType)
	}
}

func executeTensorReduce(descA *CuTensorDescriptor, tensorA *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, reduceModes []int, reductionOp TensorReduction, alpha, beta float64) error {
	if descA.dataType != TensorFloat32 && descA.dataType != TensorFloat64 {
		return fmt.Errorf("cuTENSOR deterministic reduction supports TensorFloat32 and TensorFloat64, got %d", descA.dataType)
	}
	modeSet := make(map[int]bool, len(reduceModes))
	for _, mode := range reduceModes {
		modeSet[mode] = true
	}
	keptDims := make([]int, 0, len(descA.dimensions))
	for index, dim := range descA.dimensions {
		if !modeSet[index] {
			keptDims = append(keptDims, dim)
		}
	}
	if len(keptDims) == 0 {
		keptDims = []int{1}
	}
	if descA.dataType == TensorFloat32 {
		input, err := readMathFloat32Memory(tensorA, calculateTensorElements(descA))
		if err != nil {
			return err
		}
		output, err := readMathFloat32Memory(tensorC, calculateTensorElements(descC))
		if err != nil {
			return err
		}
		accum := make([]float64, len(output))
		counts := make([]int, len(output))
		seedReduction(accum, reductionOp)
		for linear := range input {
			coords := tensorCoordsFromLinear(descA, linear)
			outCoords := make([]int, 0, len(keptDims))
			for index, coord := range coords {
				if !modeSet[index] {
					outCoords = append(outCoords, coord)
				}
			}
			if len(outCoords) == 0 {
				outCoords = []int{0}
			}
			outIndex := linearIndexForCoords(descC, outCoords)
			applyReductionValue(accum, counts, outIndex, float64(input[linear]), reductionOp)
		}
		finalizeReduction(accum, counts, reductionOp)
		for index := range output {
			output[index] = float32(alpha*accum[index] + beta*float64(output[index]))
		}
		return writeMathFloat32Memory(tensorC, output)
	}
	input, err := readMathFloat64Memory(tensorA, calculateTensorElements(descA))
	if err != nil {
		return err
	}
	output, err := readMathFloat64Memory(tensorC, calculateTensorElements(descC))
	if err != nil {
		return err
	}
	accum := make([]float64, len(output))
	counts := make([]int, len(output))
	seedReduction(accum, reductionOp)
	for linear := range input {
		coords := tensorCoordsFromLinear(descA, linear)
		outCoords := make([]int, 0, len(descC.dimensions))
		for index, coord := range coords {
			if !modeSet[index] {
				outCoords = append(outCoords, coord)
			}
		}
		if len(outCoords) == 0 {
			outCoords = []int{0}
		}
		outIndex := linearIndexForCoords(descC, outCoords)
		applyReductionValue(accum, counts, outIndex, input[linear], reductionOp)
	}
	finalizeReduction(accum, counts, reductionOp)
	for index := range output {
		output[index] = alpha*accum[index] + beta*output[index]
	}
	return writeMathFloat64Memory(tensorC, output)
}

func executeTensorPermute(descA *CuTensorDescriptor, tensorA *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, perm []int, alpha float64) error {
	if descA.dataType == TensorFloat32 {
		input, err := readMathFloat32Memory(tensorA, calculateTensorElements(descA))
		if err != nil {
			return err
		}
		output := make([]float32, calculateTensorElements(descC))
		for linear := range input {
			coords := tensorCoordsFromLinear(descA, linear)
			outCoords := make([]int, len(perm))
			for index, target := range perm {
				outCoords[target] = coords[index]
			}
			outIndex := linearIndexForCoords(descC, outCoords)
			output[outIndex] = float32(alpha * float64(input[linear]))
		}
		return writeMathFloat32Memory(tensorC, output)
	}
	if descA.dataType == TensorFloat64 {
		input, err := readMathFloat64Memory(tensorA, calculateTensorElements(descA))
		if err != nil {
			return err
		}
		output := make([]float64, calculateTensorElements(descC))
		for linear := range input {
			coords := tensorCoordsFromLinear(descA, linear)
			outCoords := make([]int, len(perm))
			for index, target := range perm {
				outCoords[target] = coords[index]
			}
			outIndex := linearIndexForCoords(descC, outCoords)
			output[outIndex] = alpha * input[linear]
		}
		return writeMathFloat64Memory(tensorC, output)
	}
	return fmt.Errorf("cuTENSOR deterministic permutation supports TensorFloat32 and TensorFloat64, got %d", descA.dataType)
}

func executeTensorCopy(descA *CuTensorDescriptor, tensorA *memory.Memory, descC *CuTensorDescriptor, tensorC *memory.Memory, alpha float64) error {
	count := calculateTensorElements(descA)
	switch descA.dataType {
	case TensorFloat32:
		input, err := readMathFloat32Memory(tensorA, count)
		if err != nil {
			return err
		}
		return writeMathFloat32Memory(tensorC, reshapeTensorCopy(input, descA, descC, alpha))
	case TensorFloat64:
		input, err := readMathFloat64Memory(tensorA, count)
		if err != nil {
			return err
		}
		return writeMathFloat64Memory(tensorC, reshapeTensorCopy(input, descA, descC, alpha))
	default:
		return fmt.Errorf("cuTENSOR deterministic copy supports TensorFloat32 and TensorFloat64, got %d", descA.dataType)
	}
}

func reshapeTensorCopy[T float32 | float64](input []T, descA, descC *CuTensorDescriptor, alpha float64) []T {
	output := make([]T, len(input))
	for i := range input {
		src := rowMajorTensorIndex(descA, i)
		dst := rowMajorTensorIndex(descC, i)
		output[dst] = T(alpha * float64(input[src]))
	}
	return output
}

func rowMajorTensorIndex(desc *CuTensorDescriptor, linear int) int {
	offset := 0
	for i := len(desc.dimensions) - 1; i >= 0; i-- {
		offset += (linear % desc.dimensions[i]) * desc.strides[i]
		linear /= desc.dimensions[i]
	}
	return offset / getTensorDataTypeSize(desc.dataType)
}

func executeTensorContraction(desc *ContractionDescriptor, tensorA, tensorB, tensorC *memory.Memory) error {
	if desc.TensorA.dataType != desc.TensorB.dataType || desc.TensorA.dataType != desc.TensorC.dataType {
		return fmt.Errorf("tensor contraction requires matching data types")
	}
	if desc.TensorA.dataType == TensorFloat32 {
		valuesA, err := readMathFloat32Memory(tensorA, calculateTensorElements(desc.TensorA))
		if err != nil {
			return err
		}
		valuesB, err := readMathFloat32Memory(tensorB, calculateTensorElements(desc.TensorB))
		if err != nil {
			return err
		}
		valuesC, err := readMathFloat32Memory(tensorC, calculateTensorElements(desc.TensorC))
		if err != nil {
			return err
		}
		result := executeTensorContractionFloat32(desc, valuesA, valuesB, valuesC)
		return writeMathFloat32Memory(tensorC, result)
	}
	if desc.TensorA.dataType == TensorFloat64 {
		valuesA, err := readMathFloat64Memory(tensorA, calculateTensorElements(desc.TensorA))
		if err != nil {
			return err
		}
		valuesB, err := readMathFloat64Memory(tensorB, calculateTensorElements(desc.TensorB))
		if err != nil {
			return err
		}
		valuesC, err := readMathFloat64Memory(tensorC, calculateTensorElements(desc.TensorC))
		if err != nil {
			return err
		}
		result := executeTensorContractionFloat64(desc, valuesA, valuesB, valuesC)
		return writeMathFloat64Memory(tensorC, result)
	}
	return fmt.Errorf("cuTENSOR deterministic contraction supports TensorFloat32 and TensorFloat64, got %d", desc.TensorA.dataType)
}

func executeTensorContractionFloat32(desc *ContractionDescriptor, valuesA, valuesB, valuesC []float32) []float32 {
	result := make([]float32, len(valuesC))
	copy(result, valuesC)
	contraction := tensorContractionIndices(desc)
	for outIndex := range result {
		coordsC := tensorCoordsFromLinear(desc.TensorC, outIndex)
		accum := 0.0
		tensorIterate(contraction.dims, func(contractCoords []int) {
			coordsA := buildTensorCoords(desc.ModesA, contraction.modeToDim, contraction.modesC, coordsC, contraction.contractModes, contractCoords)
			coordsB := buildTensorCoords(desc.ModesB, contraction.modeToDim, contraction.modesC, coordsC, contraction.contractModes, contractCoords)
			indexA := linearIndexForCoords(desc.TensorA, coordsA)
			indexB := linearIndexForCoords(desc.TensorB, coordsB)
			accum += float64(valuesA[indexA]) * float64(valuesB[indexB])
		})
		result[outIndex] = float32(desc.Alpha*accum + desc.Beta*float64(valuesC[outIndex]))
	}
	return result
}

func executeTensorContractionFloat64(desc *ContractionDescriptor, valuesA, valuesB, valuesC []float64) []float64 {
	result := make([]float64, len(valuesC))
	copy(result, valuesC)
	contraction := tensorContractionIndices(desc)
	for outIndex := range result {
		coordsC := tensorCoordsFromLinear(desc.TensorC, outIndex)
		accum := 0.0
		tensorIterate(contraction.dims, func(contractCoords []int) {
			coordsA := buildTensorCoords(desc.ModesA, contraction.modeToDim, contraction.modesC, coordsC, contraction.contractModes, contractCoords)
			coordsB := buildTensorCoords(desc.ModesB, contraction.modeToDim, contraction.modesC, coordsC, contraction.contractModes, contractCoords)
			indexA := linearIndexForCoords(desc.TensorA, coordsA)
			indexB := linearIndexForCoords(desc.TensorB, coordsB)
			accum += valuesA[indexA] * valuesB[indexB]
		})
		result[outIndex] = desc.Alpha*accum + desc.Beta*valuesC[outIndex]
	}
	return result
}

type contractionIndexData struct {
	modeToDim     map[int]int
	modesC        []int
	contractModes []int
	dims          []int
}

func tensorContractionIndices(desc *ContractionDescriptor) contractionIndexData {
	modeToDim := make(map[int]int)
	for index, mode := range desc.ModesA {
		modeToDim[mode] = desc.TensorA.dimensions[index]
	}
	modesC := append([]int(nil), desc.ModesC...)
	contractModes := make([]int, 0)
	seenC := make(map[int]bool, len(desc.ModesC))
	for _, mode := range desc.ModesC {
		seenC[mode] = true
	}
	for _, mode := range desc.ModesA {
		if containsInt(desc.ModesB, mode) && !seenC[mode] {
			contractModes = append(contractModes, mode)
		}
	}
	dims := make([]int, len(contractModes))
	for index, mode := range contractModes {
		dims[index] = modeToDim[mode]
	}
	return contractionIndexData{modeToDim: modeToDim, modesC: modesC, contractModes: contractModes, dims: dims}
}

func buildTensorCoords(modes []int, modeToDim map[int]int, modesC []int, coordsC []int, contractModes []int, contractCoords []int) []int {
	coordByMode := make(map[int]int, len(modesC)+len(contractModes))
	for index, mode := range modesC {
		coordByMode[mode] = coordsC[index]
	}
	for index, mode := range contractModes {
		coordByMode[mode] = contractCoords[index]
	}
	coords := make([]int, len(modes))
	for index, mode := range modes {
		coords[index] = coordByMode[mode]
		_ = modeToDim[mode]
	}
	return coords
}

func tensorCoordsFromLinear(desc *CuTensorDescriptor, linear int) []int {
	coords := make([]int, len(desc.dimensions))
	remaining := linear
	if desc.layout == TensorLayoutColMajor {
		for index := 0; index < len(desc.dimensions); index++ {
			coords[index] = remaining % desc.dimensions[index]
			remaining /= desc.dimensions[index]
		}
		return coords
	}
	for index := len(desc.dimensions) - 1; index >= 0; index-- {
		coords[index] = remaining % desc.dimensions[index]
		remaining /= desc.dimensions[index]
	}
	return coords
}

func linearIndexForCoords(desc *CuTensorDescriptor, coords []int) int {
	elementSize := getTensorDataTypeSize(desc.dataType)
	byteOffset := 0
	for index, coord := range coords {
		byteOffset += coord * desc.strides[index]
	}
	return byteOffset / elementSize
}

func tensorIterate(dimensions []int, fn func([]int)) {
	if len(dimensions) == 0 {
		fn([]int{})
		return
	}
	coords := make([]int, len(dimensions))
	for {
		current := append([]int(nil), coords...)
		fn(current)
		index := len(coords) - 1
		for index >= 0 {
			coords[index]++
			if coords[index] < dimensions[index] {
				break
			}
			coords[index] = 0
			index--
		}
		if index < 0 {
			return
		}
	}
}

func seedReduction(accum []float64, reductionOp TensorReduction) {
	for index := range accum {
		switch reductionOp {
		case TensorReduceMax, TensorReduceNormInf:
			accum[index] = -math.MaxFloat64
		case TensorReduceMin:
			accum[index] = math.MaxFloat64
		default:
			accum[index] = 0
		}
	}
}

func applyReductionValue(accum []float64, counts []int, index int, value float64, reductionOp TensorReduction) {
	counts[index]++
	switch reductionOp {
	case TensorReduceSum, TensorReduceMean:
		accum[index] += value
	case TensorReduceMax:
		if value > accum[index] {
			accum[index] = value
		}
	case TensorReduceMin:
		if value < accum[index] {
			accum[index] = value
		}
	case TensorReduceNorm1:
		accum[index] += math.Abs(value)
	case TensorReduceNorm2:
		accum[index] += value * value
	case TensorReduceNormInf:
		absValue := math.Abs(value)
		if absValue > accum[index] {
			accum[index] = absValue
		}
	case TensorReduceAny:
		if value != 0 {
			accum[index] = 1
		}
	case TensorReduceAll:
		if counts[index] == 1 {
			accum[index] = 1
		}
		if value == 0 {
			accum[index] = 0
		}
	}
}

func finalizeReduction(accum []float64, counts []int, reductionOp TensorReduction) {
	for index := range accum {
		switch reductionOp {
		case TensorReduceMean:
			if counts[index] > 0 {
				accum[index] /= float64(counts[index])
			}
		case TensorReduceNorm2:
			accum[index] = math.Sqrt(accum[index])
		}
	}
}

func containsInt(values []int, target int) bool {
	return slices.Contains(values, target)
}

// Destroy destroys a tensor plan and frees its resources
func (plan *TensorPlan) Destroy() error {
	if plan == nil || plan.owner == nil {
		return fmt.Errorf("invalid tensor plan")
	}
	plan.owner.mu.Lock()
	defer plan.owner.mu.Unlock()
	if err := plan.owner.drainNativeWork(); err != nil {
		return err
	}
	return plan.destroyLocked()
}

func (plan *TensorPlan) destroyLocked() error {
	if plan.handle != nil {
		if err := plan.handle.Free(); err != nil {
			return fmt.Errorf("free tensor plan: %w", err)
		}
		plan.handle = nil
	}
	if plan.nativeHandle != 0 || plan.nativeOpDesc != 0 || plan.nativePlanPref != 0 || plan.nativeDescA != 0 || plan.nativeDescB != 0 || plan.nativeDescC != 0 {
		if err := internal.RunOnDevice(plan.owner.deviceID, func() error { return destroyNativeTensorPlan(plan) }); err != nil {
			return err
		}
	}
	return nil
}

// Convenience Functions

// SimpleContraction performs a simple tensor contraction with default settings
func SimpleContraction(
	alpha float64,
	tensorA *memory.Memory, dimA []int,
	tensorB *memory.Memory, dimB []int,
	beta float64,
	tensorC *memory.Memory, dimC []int) error {

	handle, err := CreateCuTensorHandle()
	if err != nil {
		return err
	}
	defer handle.Destroy()

	// Create descriptors
	descA, err := CreateCuTensorDescriptor(TensorFloat32, dimA, TensorLayoutRowMajor)
	if err != nil {
		return err
	}

	descB, err := CreateCuTensorDescriptor(TensorFloat32, dimB, TensorLayoutRowMajor)
	if err != nil {
		return err
	}

	descC, err := CreateCuTensorDescriptor(TensorFloat32, dimC, TensorLayoutRowMajor)
	if err != nil {
		return err
	}

	// Generate simple contraction modes (assume last mode of A contracts with first mode of B)
	modesA := make([]int, len(dimA))
	modesB := make([]int, len(dimB))
	modesC := make([]int, len(dimC))

	for i := range modesA {
		modesA[i] = i
	}
	for i := range modesB {
		modesB[i] = len(dimA) + i
	}
	// Contract last mode of A with first mode of B
	if len(dimA) > 0 && len(dimB) > 0 {
		modesB[0] = modesA[len(modesA)-1]
	}
	if len(modesC) != len(modesA)+len(modesB)-2 {
		return fmt.Errorf("output rank must match uncontracted input modes")
	}
	copy(modesC, modesA[:len(modesA)-1])
	copy(modesC[len(modesA)-1:], modesB[1:])

	return handle.TensorContraction(
		alpha, tensorA, descA, modesA,
		tensorB, descB, modesB,
		beta, tensorC, descC, modesC,
		ContractionAlgoDefault)
}

// MatrixMultiply performs matrix multiplication using tensor contraction
func MatrixMultiply(
	alpha float64,
	matA *memory.Memory, rowsA, colsA int,
	matB *memory.Memory, rowsB, colsB int,
	beta float64,
	matC *memory.Memory) error {

	if colsA != rowsB {
		return fmt.Errorf("matrix dimensions incompatible: A[%dx%d] * B[%dx%d]", rowsA, colsA, rowsB, colsB)
	}

	return SimpleContraction(
		alpha,
		matA, []int{rowsA, colsA},
		matB, []int{rowsB, colsB},
		beta,
		matC, []int{rowsA, colsB})
}

// TensorElementwiseOp performs element-wise operations on tensors
func TensorElementwiseOp(
	operation TensorOperation,
	alpha float64, tensorA *memory.Memory, dimA []int,
	beta float64, tensorB *memory.Memory, dimB []int,
	tensorC *memory.Memory) error {

	handle, err := CreateCuTensorHandle()
	if err != nil {
		return err
	}
	defer handle.Destroy()

	// Create descriptors
	descA, err := CreateCuTensorDescriptor(TensorFloat32, dimA, TensorLayoutRowMajor)
	if err != nil {
		return err
	}

	descB, err := CreateCuTensorDescriptor(TensorFloat32, dimB, TensorLayoutRowMajor)
	if err != nil {
		return err
	}

	descC, err := CreateCuTensorDescriptor(TensorFloat32, dimA, TensorLayoutRowMajor) // Assume output has same dims as A
	if err != nil {
		return err
	}

	switch operation {
	case TensorOpAdd:
		return handle.TensorElementwiseAdd(alpha, tensorA, descA, beta, tensorB, descB, 0.0, tensorC, descC)
	case TensorOpMul:
		return handle.TensorElementwiseMul(alpha, tensorA, descA, beta, tensorB, descB, 0.0, tensorC, descC)
	default:
		return fmt.Errorf("unsupported elementwise operation: %v", operation)
	}
}

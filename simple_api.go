package cuda

import (
	"fmt"
	"unsafe"
)

// Simple API Layer - addressing the "complex API" and "beginner guidance" issues

// SimpleMemory provides a builder pattern for memory allocation
type SimpleMemory struct {
	size      int64
	memType   Type
	stream    *Stream
	alignment int
}

// Alloc creates a new memory allocation builder (Simple API - Layer 1)
func Alloc(size int64) *SimpleMemory {
	return &SimpleMemory{
		size:      size,
		memType:   TypeDevice, // Smart default
		alignment: 256,        // Smart default
	}
}

// OnDevice specifies device memory allocation
func (sm *SimpleMemory) OnDevice() *SimpleMemory {
	sm.memType = TypeDevice
	return sm
}

// DeviceOnly specifies device-only memory, which cannot be viewed on the host.
func (sm *SimpleMemory) DeviceOnly() *SimpleMemory {
	sm.memType = TypeDeviceOnly
	return sm
}

// OnHost specifies host memory allocation
func (sm *SimpleMemory) OnHost() *SimpleMemory {
	sm.memType = TypeHost
	return sm
}

// Pinned specifies pinned host memory allocation
func (sm *SimpleMemory) Pinned() *SimpleMemory {
	sm.memType = TypePinned
	return sm
}

// Unified specifies unified memory allocation
func (sm *SimpleMemory) Unified() *SimpleMemory {
	sm.memType = TypeUnified
	return sm
}

// WithStream specifies a custom stream
func (sm *SimpleMemory) WithStream(stream *Stream) *SimpleMemory {
	sm.stream = stream
	return sm
}

// Allocate performs the actual memory allocation
func (sm *SimpleMemory) Allocate() (*Memory, error) {
	if err := Initialize(); err != nil {
		return nil, err
	}
	return MallocWithTypeAndStream(sm.stream, sm.size, sm.memType)
}

// SimpleContext provides a simplified context for beginners
type SimpleContext struct {
	ctx *Context
}

// NewSimpleContext creates a new simplified context (addresses complex initialization)
func NewSimpleContext() (*SimpleContext, error) {
	// Auto-detects and handles everything
	err := Initialize()
	if err != nil {
		return nil, &EnhancedError{
			Operation:  "Context Creation",
			Cause:      err.Error(),
			Suggestion: "Ensure CUDA drivers are installed or use CPU simulation mode",
			Details: map[string]any{
				"cuda_available": IsCudaAvailable(),
				"device_count":   GetCudaDeviceCount(),
			},
		}
	}

	ctx, err := DefaultContext()
	if err != nil {
		return nil, err
	}
	return &SimpleContext{ctx: ctx}, nil
}

// Run executes a function in the GPU context (Simple API)
func (sc *SimpleContext) Run(fn func() error) error {
	if sc == nil || sc.ctx == nil {
		return fmt.Errorf("nil simple context")
	}
	return sc.ctx.Run(fn)
}

// Compute provides auto-managed memory computation (Simplest API)
func Compute(data []float32, fn func(input []float32) []float32) ([]float32, error) {
	// Auto-managed memory approach
	result := fn(data) // For simulation, just call the function
	return result, nil
}

// Vector represents a GPU vector with simple operations
type Vector struct {
	mem  *Memory
	size int
	data []float32
}

// NewVector creates a vector (Simple API - Layer 1)
func NewVector(data []float32) (*Vector, error) {
	size := len(data)
	if size == 0 {
		return nil, &EnhancedError{
			Operation:  "Vector Creation",
			Cause:      "vector length must be greater than zero",
			Suggestion: "Provide at least one float32 value",
		}
	}
	mem, err := Alloc(int64(size * 4)).OnDevice().Allocate() // 4 bytes per float32
	if err != nil {
		return nil, &EnhancedError{
			Operation:  "Vector Creation",
			Cause:      err.Error(),
			Suggestion: "Try reducing vector size or use CPU simulation mode",
			Details: map[string]any{
				"requested_size":   size * 4,
				"available_memory": func() int64 { free, _ := GetMemoryInfo(); return free }(),
			},
		}
	}

	// Copy data to GPU/memory (handle both simulation and real CUDA)
	floatData, err := View[float32](mem, size)
	if err != nil {
		mem.Free()
		return nil, err
	}

	if mem.Data() != nil {
		copy(floatData, data)
	} else {
		// Real CUDA mode - use memory copy functions
		hostData := make([]byte, size*4)
		for i, v := range data {
			bits := FloatToBits(v)
			hostData[i*4] = byte(bits)
			hostData[i*4+1] = byte(bits >> 8)
			hostData[i*4+2] = byte(bits >> 16)
			hostData[i*4+3] = byte(bits >> 24)
		}

		err = CopyHostToDevice(mem, hostData)
		if err != nil {
			mem.Free()
			return nil, err
		}
	}

	return &Vector{
		mem:  mem,
		size: size,
		data: data, // Keep copy for simulation
	}, nil
}

// Add performs vector addition (Simple API)
func (v *Vector) Add(other *Vector) (*Vector, error) {
	if v == nil || v.mem == nil || other == nil || other.mem == nil {
		return nil, fmt.Errorf("nil vector")
	}
	if v.size != other.size {
		return nil, &EnhancedError{
			Operation:  "Vector Addition",
			Cause:      "Vector size mismatch",
			Suggestion: "Ensure both vectors have the same size",
			Details: map[string]any{
				"vector1_size": v.size,
				"vector2_size": other.size,
			},
		}
	}

	result, err := NewVector(make([]float32, v.size))
	if err != nil {
		return nil, err
	}

	// Perform addition using existing kernel
	err = ExecuteVectorAdd(v.mem, other.mem, result.mem, v.size)
	if err != nil {
		result.Free()
		return nil, err
	}
	output, err := result.ToSlice()
	if err != nil {
		result.Free()
		return nil, err
	}
	result.data = output

	return result, nil
}

// Multiply performs scalar multiplication (Simple API)
func (v *Vector) Multiply(scalar float32) (*Vector, error) {
	if v == nil || v.mem == nil {
		return nil, fmt.Errorf("nil vector")
	}
	input, err := v.ToSlice()
	if err != nil {
		return nil, err
	}
	output := make([]float32, v.size)
	for i := range output {
		output[i] = input[i] * scalar
	}
	return NewVector(output)
}

// ToSlice returns the vector as a Go slice (Simple API)
func (v *Vector) ToSlice() ([]float32, error) {
	if v == nil || v.mem == nil {
		return nil, fmt.Errorf("nil vector")
	}
	hostData := make([]byte, v.size*4)
	err := CopyDeviceToHost(hostData, v.mem)
	if err != nil {
		return nil, err
	}

	result := make([]float32, v.size)
	for i := 0; i < v.size; i++ {
		bits := uint32(hostData[i*4]) |
			(uint32(hostData[i*4+1]) << 8) |
			(uint32(hostData[i*4+2]) << 16) |
			(uint32(hostData[i*4+3]) << 24)
		result[i] = BitsToFloat(bits)
	}
	v.data = result
	return result, nil
}

// Free releases the vector memory
func (v *Vector) Free() error {
	if v.mem != nil {
		return v.mem.Free()
	}
	return nil
}

// Length returns the vector length
func (v *Vector) Length() int {
	return v.size
}

// Size returns the vector size in bytes
func (v *Vector) Size() int {
	return v.size * 4 // 4 bytes per float32
}

// createEmptyVector creates a vector without initializing data (for results)
func createEmptyVector(size int) (*Vector, error) {
	mem, err := Alloc(int64(size * 4)).OnDevice().Allocate()
	if err != nil {
		return nil, err
	}

	return &Vector{
		mem:  mem,
		size: size,
		data: nil, // No initial data
	}, nil
}

// createEmptyMatrix creates a matrix without initializing data (for results)
func createEmptyMatrix(rows, cols int) (*Matrix, error) {
	size := rows * cols
	mem, err := Alloc(int64(size * 4)).OnDevice().Allocate()
	if err != nil {
		return nil, err
	}

	return &Matrix{
		mem:  mem,
		rows: rows,
		cols: cols,
		data: nil, // No initial data
	}, nil
}

// Helper functions for float conversion
func FloatToBits(f float32) uint32 {
	return *(*uint32)(unsafe.Pointer(&f))
}

func BitsToFloat(bits uint32) float32 {
	return *(*float32)(unsafe.Pointer(&bits))
}

// Simple API functions for common operations

// Run executes a function on GPU (Simple API - addresses naming consistency)
func Run(fn func() error) error {
	// Consistent naming instead of Go()
	return fn()
}

// Parallel executes a parallel loop (Simple API - consistent naming)
func Parallel(start, end int, fn func(int) error) error {
	// Consistent naming instead of ParallelFor()
	return ParallelFor(start, end, fn)
}

// Matrix represents a GPU matrix with simple operations (Simple API)
type Matrix struct {
	mem  *Memory
	rows int
	cols int
	data []float32
}

// NewMatrix creates a matrix (Simple API)
func NewMatrix(rows, cols int, data []float32) (*Matrix, error) {
	if rows <= 0 || cols <= 0 {
		return nil, &EnhancedError{
			Operation:  "Matrix Creation",
			Cause:      "matrix dimensions must be greater than zero",
			Suggestion: "Provide positive row and column counts",
		}
	}
	if len(data) != rows*cols {
		return nil, &EnhancedError{
			Operation:  "Matrix Creation",
			Cause:      "Data size doesn't match matrix dimensions",
			Suggestion: fmt.Sprintf("Provide exactly %d elements for a %dx%d matrix", rows*cols, rows, cols),
			Details: map[string]any{
				"expected_size": rows * cols,
				"actual_size":   len(data),
				"matrix_dims":   fmt.Sprintf("%dx%d", rows, cols),
			},
		}
	}

	size := rows * cols
	mem, err := Alloc(int64(size * 4)).OnDevice().Allocate()
	if err != nil {
		return nil, err
	}

	// Copy data to GPU/memory (handle both simulation and real CUDA)
	floatData, err := View[float32](mem, size)
	if err != nil {
		mem.Free()
		return nil, err
	}

	if mem.Data() != nil {
		copy(floatData, data)
	} else {
		// Real CUDA mode - use memory copy functions
		hostData := make([]byte, size*4)
		for i, v := range data {
			bits := FloatToBits(v)
			hostData[i*4] = byte(bits)
			hostData[i*4+1] = byte(bits >> 8)
			hostData[i*4+2] = byte(bits >> 16)
			hostData[i*4+3] = byte(bits >> 24)
		}

		err = CopyHostToDevice(mem, hostData)
		if err != nil {
			mem.Free()
			return nil, err
		}
	}

	return &Matrix{
		mem:  mem,
		rows: rows,
		cols: cols,
		data: data,
	}, nil
}

// Multiply performs matrix multiplication (Simple API)
func (m *Matrix) Multiply(other *Matrix) (*Matrix, error) {
	if m == nil || m.mem == nil || other == nil || other.mem == nil {
		return nil, fmt.Errorf("nil matrix")
	}
	if m.cols != other.rows {
		return nil, &EnhancedError{
			Operation:  "Matrix Multiplication",
			Cause:      "Matrix dimensions incompatible for multiplication",
			Suggestion: fmt.Sprintf("Left matrix columns (%d) must equal right matrix rows (%d)", m.cols, other.rows),
			Details: map[string]any{
				"left_matrix":  fmt.Sprintf("%dx%d", m.rows, m.cols),
				"right_matrix": fmt.Sprintf("%dx%d", other.rows, other.cols),
			},
		}
	}

	result, err := NewMatrix(m.rows, other.cols, make([]float32, m.rows*other.cols))
	if err != nil {
		return nil, err
	}

	// Use existing matrix multiplication kernel
	err = ExecuteMatrixMultiply(m.mem, other.mem, result.mem, m.rows, other.cols, m.cols)
	if err != nil {
		result.Free()
		return nil, err
	}
	_, err = result.ToSlice()
	if err != nil {
		result.Free()
		return nil, err
	}

	return result, nil
}

// ToSlice returns the matrix contents as row-major Go slices.
func (m *Matrix) ToSlice() ([][]float32, error) {
	if m == nil || m.mem == nil {
		return nil, fmt.Errorf("nil matrix")
	}
	hostData := make([]byte, m.rows*m.cols*4)
	if err := CopyDeviceToHost(hostData, m.mem); err != nil {
		return nil, err
	}
	flat := make([]float32, m.rows*m.cols)
	for i := range flat {
		offset := i * 4
		bits := uint32(hostData[offset]) |
			uint32(hostData[offset+1])<<8 |
			uint32(hostData[offset+2])<<16 |
			uint32(hostData[offset+3])<<24
		flat[i] = BitsToFloat(bits)
	}
	m.data = flat
	output := make([][]float32, m.rows)
	for i := range m.rows {
		output[i] = append([]float32(nil), flat[i*m.cols:(i+1)*m.cols]...)
	}
	return output, nil
}

// Free releases the matrix memory
func (m *Matrix) Free() error {
	if m.mem != nil {
		return m.mem.Free()
	}
	return nil
}

// Rows returns the number of rows
func (m *Matrix) Rows() int {
	return m.rows
}

// Cols returns the number of columns
func (m *Matrix) Cols() int {
	return m.cols
}

// Size returns the matrix size in bytes
func (m *Matrix) Size() int {
	return m.rows * m.cols * 4 // 4 bytes per float32
}

// Simple API wrapper functions that use the existing kernel functions

// SimpleVectorAdd provides an easy-to-use vector addition function
func SimpleVectorAdd(a, b []float32) ([]float32, error) {
	if len(a) != len(b) {
		return nil, fmt.Errorf("vector lengths must match: %d != %d", len(a), len(b))
	}

	// Create vectors using Simple API
	va, err := NewVector(a)
	if err != nil {
		return nil, err
	}
	defer va.Free()

	vb, err := NewVector(b)
	if err != nil {
		return nil, err
	}
	defer vb.Free()

	result, err := createEmptyVector(len(a))
	if err != nil {
		return nil, err
	}
	defer result.Free()

	// Use the existing kernel function
	err = ExecuteVectorAdd(va.mem, vb.mem, result.mem, len(a))
	if err != nil {
		return nil, err
	}

	// Ensure kernel completion
	err = SynchronizeDevice()
	if err != nil {
		return nil, err
	}

	// Get result
	output := make([]float32, len(a))
	floatData, err := View[float32](result.mem, len(a))
	if err != nil {
		return nil, err
	}

	if result.mem.Data() != nil {
		copy(output, floatData)
	} else {
		// Real CUDA mode - use memory copy
		err = CopyDeviceToHost(unsafe.Slice((*byte)(unsafe.Pointer(&output[0])), len(output)*4), result.mem)
		if err != nil {
			return nil, err
		}
	}

	return output, nil
}

func flattenMatrixInputs(a, b [][]float32) (flatA, flatB []float32, rows, cols, common int, err error) {
	if len(a) == 0 || len(b) == 0 {
		return nil, nil, 0, 0, 0, fmt.Errorf("invalid matrix dimensions for multiplication")
	}
	common = len(a[0])
	if common == 0 {
		return nil, nil, 0, 0, 0, fmt.Errorf("invalid matrix dimensions for multiplication")
	}
	for i := range a {
		if len(a[i]) != common {
			return nil, nil, 0, 0, 0, fmt.Errorf("left matrix must be rectangular")
		}
	}
	if len(b) != common {
		return nil, nil, 0, 0, 0, fmt.Errorf("invalid matrix dimensions for multiplication")
	}
	cols = len(b[0])
	if cols == 0 {
		return nil, nil, 0, 0, 0, fmt.Errorf("invalid matrix dimensions for multiplication")
	}
	for i := range b {
		if len(b[i]) != cols {
			return nil, nil, 0, 0, 0, fmt.Errorf("right matrix must be rectangular")
		}
	}

	rows = len(a)
	maxElements := int(^uint(0)>>1) / 4
	if rows > maxElements/common || common > maxElements/cols || rows > maxElements/cols {
		return nil, nil, 0, 0, 0, fmt.Errorf("matrix dimensions are too large")
	}
	flatA = make([]float32, rows*common)
	flatB = make([]float32, common*cols)
	for i := range a {
		copy(flatA[i*common:], a[i])
	}
	for i := range b {
		copy(flatB[i*cols:], b[i])
	}
	return flatA, flatB, rows, cols, common, nil
}

// SimpleMatrixMultiply provides an easy-to-use matrix multiplication function
func SimpleMatrixMultiply(a, b [][]float32) ([][]float32, error) {
	flatA, flatB, rows, cols, common, err := flattenMatrixInputs(a, b)
	if err != nil {
		return nil, err
	}

	// Create matrices using Simple API
	ma, err := NewMatrix(rows, common, flatA)
	if err != nil {
		return nil, err
	}
	defer ma.Free()

	mb, err := NewMatrix(common, cols, flatB)
	if err != nil {
		return nil, err
	}
	defer mb.Free()

	result, err := createEmptyMatrix(rows, cols)
	if err != nil {
		return nil, err
	}
	defer result.Free()

	// Use the existing kernel function
	err = ExecuteMatrixMultiply(ma.mem, mb.mem, result.mem, rows, cols, common)
	if err != nil {
		return nil, err
	}

	// Ensure kernel completion
	err = SynchronizeDevice()
	if err != nil {
		return nil, err
	}

	// Get result and reshape
	flatResult := make([]float32, rows*cols)
	floatData, err := View[float32](result.mem, rows*cols)
	if err != nil {
		return nil, err
	}

	if result.mem.Data() != nil {
		copy(flatResult, floatData)
	} else {
		// Real CUDA mode - use memory copy
		err = CopyDeviceToHost(unsafe.Slice((*byte)(unsafe.Pointer(&flatResult[0])), len(flatResult)*4), result.mem)
		if err != nil {
			return nil, err
		}
	}

	output := make([][]float32, rows)
	for i := range rows {
		output[i] = make([]float32, cols)
		for j := range cols {
			output[i][j] = flatResult[i*cols+j]
		}
	}

	return output, nil
}

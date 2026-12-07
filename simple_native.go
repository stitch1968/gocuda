package cuda

import (
	"errors"
	"fmt"
	"math"
	"unsafe"

	"github.com/stitch1968/gocuda/kernels"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

// SimpleVectorAddNative adds two vectors on deviceID and returns a host copy.
// It requires CUDA and never falls back to host execution.
func SimpleVectorAddNative(deviceID int, a, b []float32) ([]float32, error) {
	if len(a) == 0 || len(a) != len(b) {
		return nil, fmt.Errorf("vectors must have the same positive length")
	}
	return runSimpleNative(deviceID, a, b, len(a), func(ops *kernels.NativeOps, stream *streams.NativeStream, inputA, inputB, output *memory.Memory) error {
		return ops.VectorAdd(stream, inputA, inputB, output, len(a))
	})
}

// SimpleMatrixMultiplyNative multiplies row-major matrices on deviceID and
// returns a host copy. It requires CUDA and never falls back to host execution.
// This uses the baseline NativeOps kernel, not cuBLAS.
func SimpleMatrixMultiplyNative(deviceID int, a, b [][]float32) ([][]float32, error) {
	flatA, flatB, rows, cols, common, err := flattenMatrixInputs(a, b)
	if err != nil {
		return nil, err
	}
	result, err := runSimpleNative(deviceID, flatA, flatB, rows*cols, func(ops *kernels.NativeOps, stream *streams.NativeStream, inputA, inputB, output *memory.Memory) error {
		return ops.MatrixMultiply(stream, inputA, inputB, output, rows, cols, common)
	})
	if err != nil {
		return nil, err
	}
	matrix := make([][]float32, rows)
	for i := range matrix {
		matrix[i] = result[i*cols : (i+1)*cols : (i+1)*cols]
	}
	return matrix, nil
}

func runSimpleNative(deviceID int, a, b []float32, outputCount int, launch func(*kernels.NativeOps, *streams.NativeStream, *memory.Memory, *memory.Memory, *memory.Memory) error) (result []float32, err error) {
	for _, count := range []int{len(a), len(b), outputCount} {
		if count <= 0 || uint64(count) > math.MaxUint32 || count > int(^uint(0)>>1)/4 {
			return nil, fmt.Errorf("native element count must be positive and fit in 32 bits and host memory")
		}
	}
	if !ShouldUseCuda() {
		return nil, streams.ErrNativeCUDAUnavailable
	}
	stream, err := streams.NewNativeStream(deviceID, streams.StreamNonBlocking)
	if err != nil {
		return nil, err
	}
	var ops *kernels.NativeOps
	var buffers []*memory.Memory
	defer func() {
		if ops != nil {
			if closeErr := ops.Close(); closeErr != nil {
				err = errors.Join(err, fmt.Errorf("close native operations: %w", closeErr))
			}
		}
		if closeErr := stream.Close(); closeErr != nil {
			err = errors.Join(err, fmt.Errorf("close native stream: %w", closeErr))
		}
		for i := len(buffers) - 1; i >= 0; i-- {
			if freeErr := buffers[i].Free(); freeErr != nil {
				err = errors.Join(err, fmt.Errorf("free native buffer: %w", freeErr))
			}
		}
		if err != nil {
			result = nil
		}
	}()

	ops, err = kernels.NewNativeOps(deviceID)
	if err != nil {
		return nil, err
	}
	for _, count := range []int{len(a), len(b), outputCount} {
		var buffer *memory.Memory
		buffer, err = memory.AllocDeviceOnlyOnDevice(int64(count)*4, deviceID)
		if err != nil {
			return nil, err
		}
		buffers = append(buffers, buffer)
	}
	if err = memory.CopyHostToDevice(buffers[0], float32Bytes(a)); err != nil {
		return nil, err
	}
	if err = memory.CopyHostToDevice(buffers[1], float32Bytes(b)); err != nil {
		return nil, err
	}
	if err = launch(ops, stream, buffers[0], buffers[1], buffers[2]); err != nil {
		return nil, err
	}
	if err = stream.Synchronize(); err != nil {
		return nil, err
	}
	result = make([]float32, outputCount)
	if err = memory.CopyDeviceToHost(float32Bytes(result), buffers[2]); err != nil {
		return nil, err
	}
	return result, nil
}

func float32Bytes(values []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(values))), len(values)*4)
}

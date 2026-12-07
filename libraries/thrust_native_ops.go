package libraries

import (
	"fmt"

	"github.com/stitch1968/gocuda/kernels"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

// NativeThrustContext provides a small, strictly GPU-backed algorithm subset.
// The context must not be copied. Close it before closing associated streams.
type NativeThrustContext struct {
	ops *kernels.NativeOps
}

// CreateNativeThrustContextOnDevice loads GPU kernels for the selected device.
// It returns an error instead of falling back to host execution.
func CreateNativeThrustContextOnDevice(deviceID int) (*NativeThrustContext, error) {
	ops, err := kernels.NewNativeOps(deviceID)
	if err != nil {
		return nil, err
	}
	return &NativeThrustContext{ops: ops}, nil
}

// TransformAdd enqueues elementwise float32 addition on stream. Device or
// managed buffers must belong to the context's device. In-place output is
// supported. Synchronize the stream before accessing the result.
func (ctx *NativeThrustContext) TransformAdd(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.VectorAdd(stream, a, b, output, n)
}

// Sum enqueues a float32 reduction into output[0]. The accumulation order is
// nondeterministic; its result can differ from a serial sum. Output must not
// alias input. Synchronize the stream before reading the result.
func (ctx *NativeThrustContext) Sum(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.Sum(stream, input, output, n)
}

// CountEqual enqueues a float32 equality count into output[0] as uint32.
// NaNs never compare equal, while positive and negative zero compare equal.
// Output must not alias input. Synchronize before reading or reusing buffers,
// including after a launch error.
func (ctx *NativeThrustContext) CountEqual(stream *streams.NativeStream, input, output *memory.Memory, n int, target float32) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.CountEqualFloat32(stream, input, output, n, target)
}

// FindFirst enqueues the first index equal to target into output[0] as uint32,
// or n if no element matches. Equality and buffer rules match CountEqual.
func (ctx *NativeThrustContext) FindFirst(stream *streams.NativeStream, input, output *memory.Memory, n int, target float32) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.FindFirstFloat32(stream, input, output, n, target)
}

// SelectEqual stably copies matching float32 values to output and writes the
// number selected as a uint32 to count. All five buffers must be distinct;
// input, output and both scratch buffers require at least n elements, and
// count requires one uint32. Equality follows CountEqual. Output elements
// beyond the selected count are unchanged. Synchronize before reusing buffers,
// including after an error. This baseline does O(n log n) work.
func (ctx *NativeThrustContext) SelectEqual(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float32) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SelectEqualFloat32(stream, input, output, scratchA, scratchB, count, n, target)
}

// PartitionEqual stably groups matching values before nonmatching values and
// writes the matching count. Buffer and synchronization rules match SelectEqual.
func (ctx *NativeThrustContext) PartitionEqual(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float32) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.PartitionEqualFloat32(stream, input, output, scratchA, scratchB, count, n, target)
}

// SetIntersectionUint32 enqueues the multiset intersection of ascending-sorted
// uint32 inputs a and b. Duplicate multiplicity is the minimum in each input.
// Both lengths must be positive. Output and both scratch buffers require n
// elements; count requires one uint32. The inputs may alias each other, but
// output, scratch and count must be distinct from each other and both inputs.
// Input ordering is a caller precondition, not checked by the kernel. Output
// beyond the device-side count is unchanged. Synchronize before reusing any
// buffers, including after an error. This baseline does O(n log(n+m)) work.
func (ctx *NativeThrustContext) SetIntersectionUint32(stream *streams.NativeStream, a, b, output, scratchA, scratchB, count *memory.Memory, n, m int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SetIntersectionUint32(stream, a, b, output, scratchA, scratchB, count, n, m)
}

// SetDifferenceUint32 enqueues the sorted multiset difference a minus b.
// Duplicate multiplicity is max(count(a)-count(b), 0). Buffer, sorting and
// synchronization requirements match SetIntersectionUint32.
func (ctx *NativeThrustContext) SetDifferenceUint32(stream *streams.NativeStream, a, b, output, scratchA, scratchB, count *memory.Memory, n, m int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SetDifferenceUint32(stream, a, b, output, scratchA, scratchB, count, n, m)
}

// InclusiveScan enqueues a float32 prefix sum using distinct input, output and
// scratch buffers of at least n elements. Scratch is overwritten. Accumulation
// order is parallel and may differ from a serial scan. Synchronize before
// reading or reusing the buffers, including when a launch reports an error.
func (ctx *NativeThrustContext) InclusiveScan(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.InclusiveScan(stream, input, output, scratch, n)
}

// ExclusiveScan enqueues a float32 prefix sum excluding each input element.
// Buffer, synchronization and accumulation requirements match InclusiveScan.
func (ctx *NativeThrustContext) ExclusiveScan(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ExclusiveScan(stream, input, output, scratch, n)
}

// Sort enqueues a float32 ascending sort. Scratch must be distinct and contain
// at least the next power of two elements. Input and output may be identical.
// NaNs sort after numbers, ordered by sign and payload; -0 precedes +0.
// This baseline bitonic sort is not stable and performs O(n log^2 n) work.
// Synchronize before reusing buffers, including after a launch error.
func (ctx *NativeThrustContext) Sort(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SortFloat32(stream, input, output, scratch, n)
}

// Close synchronizes outstanding operations and unloads the GPU kernels. If
// synchronization fails, it returns an error and may be retried.
func (ctx *NativeThrustContext) Close() error {
	if ctx == nil || ctx.ops == nil {
		return nil
	}
	return ctx.ops.Close()
}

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

// TransformAddFloat64 enqueues elementwise float64 addition on stream. Buffer,
// in-place and synchronization rules match TransformAdd.
func (ctx *NativeThrustContext) TransformAddFloat64(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.VectorAddFloat64(stream, a, b, output, n)
}

// TransformSubtractFloat64 enqueues elementwise float64 subtraction. Buffer,
// in-place and synchronization rules match TransformAddFloat64.
func (ctx *NativeThrustContext) TransformSubtractFloat64(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.VectorSubtractFloat64(stream, a, b, output, n)
}

// TransformMultiplyFloat64 enqueues elementwise float64 multiplication. Buffer,
// in-place and synchronization rules match TransformAddFloat64.
func (ctx *NativeThrustContext) TransformMultiplyFloat64(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.VectorMultiplyFloat64(stream, a, b, output, n)
}

// TransformDivideFloat64 enqueues elementwise float64 division. Buffer,
// in-place and synchronization rules match TransformAddFloat64.
func (ctx *NativeThrustContext) TransformDivideFloat64(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.VectorDivideFloat64(stream, a, b, output, n)
}

// TransformScaleFloat64 multiplies float64 inputs by factor using
// round-to-nearest arithmetic. Buffer and synchronization rules match
// TransformAbsFloat64.
func (ctx *NativeThrustContext) TransformScaleFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int, factor float64) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ScaleFloat64(stream, input, output, n, factor)
}

// TransformAffineFloat64 enqueues output[i] = fma(input[i], factor, offset).
// Buffer and synchronization rules match TransformAbsFloat64.
func (ctx *NativeThrustContext) TransformAffineFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int, factor, offset float64) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.AffineFloat64(stream, input, output, n, factor, offset)
}

// TransformAbsFloat64 clears each float64 sign bit, preserving all other bits.
// In-place output and synchronization rules match TransformAbs.
func (ctx *NativeThrustContext) TransformAbsFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.AbsFloat64(stream, input, output, n)
}

// TransformNegateFloat64 flips each float64 sign bit, preserving all other
// bits. In-place output and synchronization rules match TransformAbs.
func (ctx *NativeThrustContext) TransformNegateFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.NegateFloat64(stream, input, output, n)
}

// TransformSubtract enqueues elementwise float32 subtraction. Buffer,
// in-place and synchronization rules match TransformAdd.
func (ctx *NativeThrustContext) TransformSubtract(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.VectorSubtract(stream, a, b, output, n)
}

// TransformMultiply enqueues elementwise float32 multiplication. Buffer,
// in-place and synchronization rules match TransformAdd.
func (ctx *NativeThrustContext) TransformMultiply(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.VectorMultiply(stream, a, b, output, n)
}

// TransformScale multiplies each input by factor using round-to-nearest
// float32 arithmetic. Buffer and synchronization rules match TransformAbs.
func (ctx *NativeThrustContext) TransformScale(stream *streams.NativeStream, input, output *memory.Memory, n int, factor float32) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ScaleFloat32(stream, input, output, n, factor)
}

// TransformAffine enqueues output[i] = fma(input[i], factor, offset) with
// fused float32 arithmetic. Buffer and synchronization rules match TransformAbs.
func (ctx *NativeThrustContext) TransformAffine(stream *streams.NativeStream, input, output *memory.Memory, n int, factor, offset float32) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.AffineFloat32(stream, input, output, n, factor, offset)
}

// TransformClamp enqueues a float32 clamp to ordered, non-NaN inclusive bounds.
// Input NaNs and values equal to a bound retain their original bits, including
// signed zeros. Buffer and synchronization rules match TransformAbs.
func (ctx *NativeThrustContext) TransformClamp(stream *streams.NativeStream, input, output *memory.Memory, n int, lower, upper float32) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ClampFloat32(stream, input, output, n, lower, upper)
}

// TransformClampFloat64 clamps float64 inputs to ordered inclusive bounds.
// NaNs and values equal to a bound retain their original bits. Buffer and
// synchronization rules match TransformAbsFloat64.
func (ctx *NativeThrustContext) TransformClampFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int, lower, upper float64) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ClampFloat64(stream, input, output, n, lower, upper)
}

// TransformDivide enqueues round-to-nearest float32 division, including IEEE
// infinity and NaN results for zero divisors. Buffer, in-place and
// synchronization rules match TransformAdd.
func (ctx *NativeThrustContext) TransformDivide(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.VectorDivide(stream, a, b, output, n)
}

// TransformAbs clears the sign bit of each float32 input, preserving all other
// bits, including NaN payloads. In-place output is supported. Synchronize before
// reading or reusing buffers, including after a launch error.
func (ctx *NativeThrustContext) TransformAbs(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.AbsFloat32(stream, input, output, n)
}

// TransformNegate flips each float32 input's sign bit, preserving all other
// bits. Buffer and synchronization rules match TransformAbs.
func (ctx *NativeThrustContext) TransformNegate(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.NegateFloat32(stream, input, output, n)
}

// Fill enqueues a bit-preserving float32 fill of the first n elements.
// Output must be device or managed memory on the context device. Synchronize
// before reading or reusing it, including after a launch error.
func (ctx *NativeThrustContext) Fill(stream *streams.NativeStream, output *memory.Memory, n int, value float32) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.FillFloat32(stream, output, n, value)
}

// FillFloat64 enqueues a bit-preserving float64 fill. Buffer and synchronization
// requirements match Fill.
func (ctx *NativeThrustContext) FillFloat64(stream *streams.NativeStream, output *memory.Memory, n int, value float64) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.FillFloat64(stream, output, n, value)
}

// Sequence enqueues output[i] = fma(float32(i), step, start). The index is
// rounded to float32 before the fused multiply-add. Buffer and synchronization
// requirements match Fill.
func (ctx *NativeThrustContext) Sequence(stream *streams.NativeStream, output *memory.Memory, n int, start, step float32) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SequenceFloat32(stream, output, n, start, step)
}

// SequenceFloat64 enqueues output[i] = fma(float64(i), step, start). Buffer and
// synchronization requirements match FillFloat64.
func (ctx *NativeThrustContext) SequenceFloat64(stream *streams.NativeStream, output *memory.Memory, n int, start, step float64) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SequenceFloat64(stream, output, n, start, step)
}

// TransformSAXPY enqueues y[i] = alpha*x[i] + y[i] using fused float32
// multiply-add. The inputs may alias. Synchronize before accessing or reusing
// buffers, including after a launch error.
func (ctx *NativeThrustContext) TransformSAXPY(stream *streams.NativeStream, alpha float32, x, y *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SAXPY(stream, alpha, x, y, n)
}

// TransformSAXPYFloat64 enqueues y[i] = fma(alpha, x[i], y[i]) using fused
// float64 multiply-add. The inputs may alias. Synchronization rules match
// TransformSAXPY.
func (ctx *NativeThrustContext) TransformSAXPYFloat64(stream *streams.NativeStream, alpha float64, x, y *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SAXPYFloat64(stream, alpha, x, y, n)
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

// SumFloat64 enqueues a nondeterministic float64 reduction into output[0].
// Output must not alias input; synchronize the stream before reading it.
func (ctx *NativeThrustContext) SumFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SumFloat64(stream, input, output, n)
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

// CountEqualFloat64 enqueues a float64 equality count into output[0] as uint32.
// NaNs never compare equal, while positive and negative zero compare equal.
// Output must not alias input; synchronization rules match CountEqual.
func (ctx *NativeThrustContext) CountEqualFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int, target float64) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.CountEqualFloat64(stream, input, output, n, target)
}

// FindFirstFloat64 enqueues the first matching float64 index into output[0] as
// uint32, or n if no element matches. Equality and buffer rules match
// CountEqualFloat64.
func (ctx *NativeThrustContext) FindFirstFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int, target float64) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.FindFirstFloat64(stream, input, output, n, target)
}

// ArgMinFloat64 writes the first index of the minimum float64 value to output
// as a uint32. NaNs are ignored unless all values are NaN, in which case index
// zero is returned. Signed zeros compare equal. Scratch must be eight-byte
// aligned and all buffers must be distinct.
func (ctx *NativeThrustContext) ArgMinFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ArgMinFloat64(stream, input, output, scratch, n)
}

// ArgMaxFloat64 shares ArgMinFloat64's NaN, signed-zero, buffer and
// synchronization rules.
func (ctx *NativeThrustContext) ArgMaxFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ArgMaxFloat64(stream, input, output, scratch, n)
}

// MinElementFloat64 writes the first minimum's original float64 bits and uint32
// index to separate device buffers. Buffer and synchronization rules match
// ArgMinFloat64.
func (ctx *NativeThrustContext) MinElementFloat64(stream *streams.NativeStream, input, value, index, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.MinElementFloat64(stream, input, value, index, scratch, n)
}

// MaxElementFloat64 shares MinElementFloat64's buffer and synchronization
// rules.
func (ctx *NativeThrustContext) MaxElementFloat64(stream *streams.NativeStream, input, value, index, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.MaxElementFloat64(stream, input, value, index, scratch, n)
}

// ArgMin writes the first index of the minimum float32 value to output as a
// uint32. NaNs are ignored unless all values are NaN, in which case index zero
// is returned. Signed zeros compare equal. Input, output and the eight-byte
// aligned scratch allocation must be distinct. Synchronize before reusing them,
// including after a launch error.
func (ctx *NativeThrustContext) ArgMin(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ArgMinFloat32(stream, input, output, scratch, n)
}

// ArgMax writes the first index of the maximum float32 value. NaN, signed-zero,
// buffer and synchronization rules match ArgMin.
func (ctx *NativeThrustContext) ArgMax(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ArgMaxFloat32(stream, input, output, scratch, n)
}

// MinElement writes the first minimum's original float32 bits and uint32 index
// to separate device buffers. NaN, signed-zero and scratch rules match ArgMin;
// value, index, input and scratch must all be distinct.
func (ctx *NativeThrustContext) MinElement(stream *streams.NativeStream, input, value, index, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.MinElementFloat32(stream, input, value, index, scratch, n)
}

// MaxElement writes the first maximum's original float32 bits and uint32 index.
// NaN, signed-zero, buffer and synchronization rules match MinElement.
func (ctx *NativeThrustContext) MaxElement(stream *streams.NativeStream, input, value, index, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.MaxElementFloat32(stream, input, value, index, scratch, n)
}

// SelectEqual stably copies matching float32 values to output and writes the
// number selected as a uint32 to count. All five buffers must be distinct;
// input, output and both scratch buffers require at least n elements, and
// count requires one uint32. Equality follows CountEqual. Output elements
// beyond the selected count are unchanged. Synchronize before reusing buffers,
// including after an error. The flag scan uses hierarchical blocks through
// 1,048,576 elements and O(n log n) multi-pass scans for larger inputs.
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

// SelectPredicate stably compacts values matching predicate and writes the
// selected count. Supported predicates are nonzero, positive, negative,
// index_even, even, and odd. Buffer and synchronization rules match SelectEqual.
func (ctx *NativeThrustContext) SelectPredicate(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, predicate string) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	mode, err := nativeThrustPredicateMode(predicate)
	if err != nil {
		return err
	}
	return ctx.ops.SelectPredicateFloat32(stream, input, output, scratchA, scratchB, count, n, mode)
}

// PartitionPredicate stably groups matching values before nonmatching values
// and writes the matching count. Supported predicates and buffer rules match
// SelectPredicate.
func (ctx *NativeThrustContext) PartitionPredicate(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, predicate string) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	mode, err := nativeThrustPredicateMode(predicate)
	if err != nil {
		return err
	}
	return ctx.ops.PartitionPredicateFloat32(stream, input, output, scratchA, scratchB, count, n, mode)
}

func nativeThrustPredicateMode(predicate string) (uint32, error) {
	switch predicate {
	case "", "nonzero":
		return 0, nil
	case "positive":
		return 1, nil
	case "negative":
		return 2, nil
	case "index_even":
		return 3, nil
	case "even":
		return 4, nil
	case "odd":
		return 5, nil
	default:
		return 0, fmt.Errorf("%w: unsupported strict CUDA predicate %q", errThrustUnsupported, predicate)
	}
}

// SelectEqualFloat64 stably copies matching float64 values to output and writes
// the selected count as uint32. Input, output, scratch and count buffers must
// be distinct; scratch buffers contain n uint32 flags. Equality follows
// CountEqualFloat64. Output beyond the selected count is unchanged. Synchronize
// before reusing buffers, including after an error.
func (ctx *NativeThrustContext) SelectEqualFloat64(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float64) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SelectEqualFloat64(stream, input, output, scratchA, scratchB, count, n, target)
}

// PartitionEqualFloat64 stably groups matching float64 values before
// nonmatching values and writes their count. Buffer and synchronization rules
// match SelectEqualFloat64.
func (ctx *NativeThrustContext) PartitionEqualFloat64(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float64) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.PartitionEqualFloat64(stream, input, output, scratchA, scratchB, count, n, target)
}

// Unique stably removes adjacent float32 values equal under IEEE equality and
// writes the result count. NaNs are never equal; signed zeros compare equal.
// Input, output, both scratch buffers and count must be distinct. Output
// beyond count is unchanged. Synchronize before reading or reusing the buffers.
func (ctx *NativeThrustContext) Unique(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.UniqueFloat32(stream, input, output, scratchA, scratchB, count, n)
}

// UniqueFloat64 stably removes adjacent float64 values equal under IEEE
// equality and writes the result count. NaNs are never equal; signed zeros
// compare equal. Input, output, both scratch buffers and count must be
// distinct. Output beyond count is unchanged. Synchronize before reading or
// reusing the buffers.
func (ctx *NativeThrustContext) UniqueFloat64(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.UniqueFloat64(stream, input, output, scratchA, scratchB, count, n)
}

// SetUnionUint32 enqueues the multiset union of ascending-sorted uint32 inputs.
// Duplicate multiplicity is the maximum in either input. Both lengths must be
// positive with a sum representable as both int and uint32. Output, merged and both scratch buffers
// require n+m elements; count requires one uint32. Inputs may alias each
// other; output, merged, scratch and count must be distinct from both inputs
// and each other. Input ordering is not checked.
// Output beyond the device-side count is unchanged. Synchronize before reusing
// buffers, including after an error. This baseline does O((n+m) log(n+m)) work.
func (ctx *NativeThrustContext) SetUnionUint32(stream *streams.NativeStream, a, b, output, merged, scratchA, scratchB, count *memory.Memory, n, m int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SetUnionUint32(stream, a, b, output, merged, scratchA, scratchB, count, n, m)
}

// SetSymmetricDifferenceUint32 enqueues the sorted multiset symmetric difference.
// Each value appears abs(count(a)-count(b)) times. Buffer, ordering and
// synchronization requirements match SetUnionUint32.
func (ctx *NativeThrustContext) SetSymmetricDifferenceUint32(stream *streams.NativeStream, a, b, output, merged, scratchA, scratchB, count *memory.Memory, n, m int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SetSymmetricDifferenceUint32(stream, a, b, output, merged, scratchA, scratchB, count, n, m)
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

// ExclusiveScanWithInit enqueues a float32 exclusive prefix sum starting at
// initial. Buffer, synchronization and accumulation requirements match
// ExclusiveScan.
func (ctx *NativeThrustContext) ExclusiveScanWithInit(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int, initial float32) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ExclusiveScanWithInit(stream, input, output, scratch, n, initial)
}

// InclusiveScanFloat64 enqueues a float64 prefix sum using distinct input,
// output and scratch buffers of at least n elements. Scratch is overwritten.
// Accumulation order is parallel and may differ from a serial scan.
func (ctx *NativeThrustContext) InclusiveScanFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.InclusiveScanFloat64(stream, input, output, scratch, n)
}

// ExclusiveScanFloat64 enqueues a float64 prefix sum excluding each input
// element. Buffer, synchronization and accumulation requirements match
// InclusiveScanFloat64.
func (ctx *NativeThrustContext) ExclusiveScanFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.ExclusiveScanFloat64(stream, input, output, scratch, n)
}

// SetIntersectionFloat32 stably compacts the distinct finite values from
// ascending inputA that also occur in ascending inputB. Output requires at
// least min(n,m) elements; scratch buffers require n elements and count one
// uint32. Inputs may alias each other; output, scratch and count must not alias
// inputs or each other. Input ordering is a caller precondition.
func (ctx *NativeThrustContext) SetIntersectionFloat32(stream *streams.NativeStream, inputA, inputB, output, scratchA, scratchB, count *memory.Memory, n, m int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SetIntersectionFloat32(stream, inputA, inputB, output, scratchA, scratchB, count, n, m)
}

// Merge stably merges two ascending finite float32 sequences. Equal values
// from inputA precede equal values from inputB. Inputs and output require
// n, m and n+m elements respectively, and output must not alias either input.
func (ctx *NativeThrustContext) Merge(stream *streams.NativeStream, inputA, inputB, output *memory.Memory, n, m int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.MergeFloat32(stream, inputA, inputB, output, n, m)
}

// SortByKeyFloat32 stably sorts finite ascending float32 keys and carries their
// corresponding float32 values. Scratch buffers must be distinct and contain
// at least the next power of two elements.
func (ctx *NativeThrustContext) SortByKeyFloat32(stream *streams.NativeStream, keys, values, scratchKeys, scratchValues, scratchIndices *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SortByKeyFloat32(stream, keys, values, scratchKeys, scratchValues, scratchIndices, n)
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

// SortFloat64 enqueues a float64 ascending sort. Scratch must be distinct and
// contain at least the next power of two elements. Input and output may be
// identical. NaNs sort after numbers, ordered by sign and payload; -0 precedes
// +0. This baseline bitonic sort is unstable and performs O(n log^2 n) work.
func (ctx *NativeThrustContext) SortFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if ctx == nil || ctx.ops == nil {
		return fmt.Errorf("native Thrust context is required")
	}
	return ctx.ops.SortFloat64(stream, input, output, scratch, n)
}

// Close synchronizes outstanding operations and unloads the GPU kernels. If
// synchronization fails, it returns an error and may be retried.
func (ctx *NativeThrustContext) Close() error {
	if ctx == nil || ctx.ops == nil {
		return nil
	}
	return ctx.ops.Close()
}

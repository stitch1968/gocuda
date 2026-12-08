// Package libraries provides CUDA runtime library bindings for GoCUDA
// This implements Thrust-style algorithms for GPU computing
package libraries

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"time"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

// Thrust - Parallel Algorithms Library

// ThrustContext manages Thrust operations
type ThrustContext struct {
	handle uintptr
	native bool
}

var errThrustUnsupported = errors.New("thrust native path unsupported for requested parameters")
var errStrictNativeThrustRequired = errors.New("strict CUDA execution requires a native Thrust context")

// ExecutionPolicy defines how algorithms should execute.
type ExecutionPolicy int

const (
	PolicyDevice     ExecutionPolicy = iota // Prefer device-oriented paths; algorithms may run on the host.
	PolicyHost                              // Execute on CPU.
	PolicyCuda                              // Prefer CUDA-oriented paths; algorithms may run on the host.
	PolicyCudaStrict                        // Require a supported native CUDA path; never fall back to the host.
)

func strictThrustFallbackError(ctx *ThrustContext, policy ExecutionPolicy) error {
	if policy != PolicyCudaStrict {
		return nil
	}
	if ctx == nil || !ctx.native {
		return errStrictNativeThrustRequired
	}
	return fmt.Errorf("%w: strict CUDA policy forbids the host fallback", errThrustUnsupported)
}

func requireStrictThrustDeviceBuffers(ctx *ThrustContext, buffers ...*memory.Memory) error {
	if ctx == nil || !ctx.native || !cuda.ShouldUseCuda() {
		return errStrictNativeThrustRequired
	}
	deviceID := -1
	for _, buffer := range buffers {
		if buffer == nil || buffer.Ptr() == nil {
			return fmt.Errorf("strict native Thrust requires live device buffers")
		}
		switch buffer.GetType() {
		case memory.TypeDevice, memory.TypeDeviceOnly, memory.TypeUnified:
		default:
			return fmt.Errorf("strict native Thrust requires device or managed memory")
		}
		if deviceID < 0 {
			deviceID = buffer.GetDeviceID()
		} else if buffer.GetDeviceID() != deviceID {
			return fmt.Errorf("strict native Thrust buffers must use the same device")
		}
	}
	return nil
}

func thrustReadValuesForPolicy(ctx *ThrustContext, policy ExecutionPolicy, data *memory.Memory, n int) ([]float32, error) {
	if err := strictThrustFallbackError(ctx, policy); err != nil {
		return nil, err
	}
	return thrustReadValues(data, n)
}

// CreateThrustContext creates a new Thrust context
func CreateThrustContext() (*ThrustContext, error) {
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}
	if cuda.ShouldUseCuda() && thrustNativeAvailable() {
		ctx, err := createNativeThrustContext()
		if err == nil {
			return ctx, nil
		}
	}
	return createDeterministicThrustContext(), nil
}

func createDeterministicThrustContext() *ThrustContext {
	return &ThrustContext{
		handle: uintptr(time.Now().UnixNano()),
	}
}

// Sort sorts elements in ascending order
func (ctx *ThrustContext) Sort(data *memory.Memory, n int, policy ExecutionPolicy) error {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, data); err != nil {
			return err
		}
		return executeStrictNativeThrustSort(data, n)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		err := executeNativeThrustSort(data, n)
		if err == nil {
			return nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return err
		}
	}
	values, err := thrustReadValuesForPolicy(ctx, policy, data, n)
	if err != nil {
		return err
	}
	slices.Sort(values)
	return thrustWriteValues(data, values)
}

// SortByKey sorts key-value pairs by keys
func (ctx *ThrustContext) SortByKey(keys, values *memory.Memory, n int, policy ExecutionPolicy) error {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, keys, values); err != nil {
			return err
		}
		return executeStrictNativeThrustSortByKey(keys, values, n)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		err := executeNativeThrustSortByKey(keys, values, n)
		if err == nil {
			return nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return err
		}
	}
	keyValues, err := thrustReadValuesForPolicy(ctx, policy, keys, n)
	if err != nil {
		return err
	}
	associatedValues, err := thrustReadValuesForPolicy(ctx, policy, values, n)
	if err != nil {
		return err
	}
	type pair struct {
		key   float32
		value float32
	}
	pairs := make([]pair, n)
	for index := range pairs {
		pairs[index] = pair{key: keyValues[index], value: associatedValues[index]}
	}
	sort.SliceStable(pairs, func(i, j int) bool {
		return pairs[i].key < pairs[j].key
	})
	for index, item := range pairs {
		keyValues[index] = item.key
		associatedValues[index] = item.value
	}
	if err := thrustWriteValues(keys, keyValues); err != nil {
		return err
	}
	return thrustWriteValues(values, associatedValues)
}

// Reduce sums the input values starting with initValue.
func (ctx *ThrustContext) Reduce(data *memory.Memory, n int, initValue float32, policy ExecutionPolicy) (float32, error) {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, data); err != nil {
			return 0, err
		}
		return executeStrictNativeThrustReduce(data, n, initValue)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		result, err := executeNativeThrustReduce(data, n, initValue)
		if err == nil {
			return result, nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return 0, err
		}
	}
	values, err := thrustReadValuesForPolicy(ctx, policy, data, n)
	if err != nil {
		return 0, err
	}
	total := initValue
	for _, value := range values {
		total += value
	}
	return total, nil
}

// Transform applies unary operation to each element
func (ctx *ThrustContext) Transform(input, output *memory.Memory, n int, operation string, policy ExecutionPolicy) error {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, input, output); err != nil {
			return err
		}
		return executeStrictNativeThrustTransform(input, output, n, operation)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		err := executeNativeThrustTransform(input, output, n, operation)
		if err == nil {
			return nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return err
		}
	}
	inputValues, err := thrustReadValuesForPolicy(ctx, policy, input, n)
	if err != nil {
		return err
	}
	outputValues := make([]float32, n)
	for index, value := range inputValues {
		result, transformErr := applyThrustUnaryOperation(operation, value, index)
		if transformErr != nil {
			return transformErr
		}
		outputValues[index] = result
	}
	return thrustWriteValues(output, outputValues)
}

// TransformBinary applies binary operation to pairs of elements
func (ctx *ThrustContext) TransformBinary(input1, input2, output *memory.Memory, n int, operation string, policy ExecutionPolicy) error {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, input1, input2, output); err != nil {
			return err
		}
		return executeStrictNativeThrustTransformBinary(input1, input2, output, n, operation)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		err := executeNativeThrustTransformBinary(input1, input2, output, n, operation)
		if err == nil {
			return nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return err
		}
	}
	leftValues, err := thrustReadValuesForPolicy(ctx, policy, input1, n)
	if err != nil {
		return err
	}
	rightValues, err := thrustReadValuesForPolicy(ctx, policy, input2, n)
	if err != nil {
		return err
	}
	outputValues := make([]float32, n)
	for index := range n {
		result, transformErr := applyThrustBinaryOperation(operation, leftValues[index], rightValues[index])
		if transformErr != nil {
			return transformErr
		}
		outputValues[index] = result
	}
	return thrustWriteValues(output, outputValues)
}

// Scan performs inclusive prefix sum
func (ctx *ThrustContext) Scan(input, output *memory.Memory, n int, policy ExecutionPolicy) error {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, input, output); err != nil {
			return err
		}
		return executeStrictNativeThrustScan(input, output, n, false, 0)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		err := executeNativeThrustScan(input, output, n)
		if err == nil {
			return nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return err
		}
	}
	inputValues, err := thrustReadValuesForPolicy(ctx, policy, input, n)
	if err != nil {
		return err
	}
	outputValues := make([]float32, n)
	running := float32(0)
	for index, value := range inputValues {
		running += value
		outputValues[index] = running
	}
	return thrustWriteValues(output, outputValues)
}

// ExclusiveScan performs exclusive prefix sum
func (ctx *ThrustContext) ExclusiveScan(input, output *memory.Memory, n int, initValue float32, policy ExecutionPolicy) error {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, input, output); err != nil {
			return err
		}
		return executeStrictNativeThrustScan(input, output, n, true, initValue)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		err := executeNativeThrustExclusiveScan(input, output, n, initValue)
		if err == nil {
			return nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return err
		}
	}
	inputValues, err := thrustReadValuesForPolicy(ctx, policy, input, n)
	if err != nil {
		return err
	}
	outputValues := make([]float32, n)
	running := initValue
	for index, value := range inputValues {
		outputValues[index] = running
		running += value
	}
	return thrustWriteValues(output, outputValues)
}

// Find locates first occurrence of value
func (ctx *ThrustContext) Find(data *memory.Memory, n int, value float32, policy ExecutionPolicy) (int, error) {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, data); err != nil {
			return -1, err
		}
		return executeStrictNativeThrustMatch(data, n, value, true)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		index, err := executeNativeThrustFind(data, n, value)
		if err == nil {
			return index, nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return -1, err
		}
	}
	values, err := thrustReadValuesForPolicy(ctx, policy, data, n)
	if err != nil {
		return -1, err
	}
	for index, candidate := range values {
		if candidate == value {
			return index, nil
		}
	}
	return -1, nil
}

// Count counts occurrences of value
func (ctx *ThrustContext) Count(data *memory.Memory, n int, value float32, policy ExecutionPolicy) (int, error) {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, data); err != nil {
			return 0, err
		}
		return executeStrictNativeThrustMatch(data, n, value, false)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		count, err := executeNativeThrustCount(data, n, value)
		if err == nil {
			return count, nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return 0, err
		}
	}
	values, err := thrustReadValuesForPolicy(ctx, policy, data, n)
	if err != nil {
		return 0, err
	}
	total := 0
	for _, candidate := range values {
		if candidate == value {
			total++
		}
	}
	return total, nil
}

// Unique removes consecutive duplicate elements
func (ctx *ThrustContext) Unique(data *memory.Memory, n int, policy ExecutionPolicy) (int, error) {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, data); err != nil {
			return 0, err
		}
		return executeStrictNativeThrustUnique(data, n)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		newLen, err := executeNativeThrustUnique(data, n)
		if err == nil {
			return newLen, nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return 0, err
		}
	}
	values, err := thrustReadValuesForPolicy(ctx, policy, data, n)
	if err != nil {
		return 0, err
	}
	if len(values) == 0 {
		return 0, nil
	}
	writeIndex := 1
	for readIndex := 1; readIndex < len(values); readIndex++ {
		if values[readIndex] != values[writeIndex-1] {
			values[writeIndex] = values[readIndex]
			writeIndex++
		}
	}
	return writeIndex, thrustWriteValues(data, values)
}

func executeStrictNativeThrustUnique(data *memory.Memory, n int) (result int, retErr error) {
	if n < 0 || uint64(n) > math.MaxUint32 {
		return 0, fmt.Errorf("unique length must be between 0 and 2^32-1")
	}
	if n == 0 {
		return 0, nil
	}
	size := int64(n) * 4
	if data.Size() < size {
		return 0, fmt.Errorf("strict native Thrust unique input is too small")
	}
	deviceID := data.GetDeviceID()
	var allocations []*memory.Memory
	var stream *streams.NativeStream
	var native *NativeThrustContext
	defer func() {
		if native != nil {
			retErr = errors.Join(retErr, native.Close())
		}
		if stream != nil {
			retErr = errors.Join(retErr, stream.Close())
		}
		for _, allocation := range allocations {
			retErr = errors.Join(retErr, allocation.Free())
		}
	}()
	allocate := func(bytes int64) (*memory.Memory, error) {
		buffer, err := memory.AllocDeviceOnlyOnDevice(bytes, deviceID)
		if err != nil {
			return nil, err
		}
		allocations = append(allocations, buffer)
		return buffer, nil
	}
	output, err := allocate(size)
	if err != nil {
		return 0, err
	}
	scratchA, err := allocate(size)
	if err != nil {
		return 0, err
	}
	scratchB, err := allocate(size)
	if err != nil {
		return 0, err
	}
	count, err := allocate(4)
	if err != nil {
		return 0, err
	}
	stream, err = streams.NewNativeStream(deviceID, streams.StreamNonBlocking)
	if err != nil {
		return 0, err
	}
	native, err = CreateNativeThrustContextOnDevice(deviceID)
	if err != nil {
		return 0, err
	}
	if err := native.Unique(stream, data, output, scratchA, scratchB, count, n); err != nil {
		return 0, err
	}
	if err := stream.Synchronize(); err != nil {
		return 0, err
	}
	countBytes := make([]byte, 4)
	if err := memory.CopyDeviceToHost(countBytes, count); err != nil {
		return 0, err
	}
	result = int(binary.LittleEndian.Uint32(countBytes))
	if result > n {
		return 0, fmt.Errorf("native unique returned invalid count %d for length %d", result, n)
	}
	if result > 0 {
		if err := memory.CopyDeviceToDeviceN(data, output, int64(result)*4); err != nil {
			return 0, err
		}
	}
	return result, nil
}

func executeStrictNativeThrustMatch(data *memory.Memory, n int, target float32, findFirst bool) (result int, retErr error) {
	if n < 0 || uint64(n) > math.MaxUint32 {
		return 0, fmt.Errorf("match length must be between 0 and 2^32-1")
	}
	if n == 0 {
		if findFirst {
			return -1, nil
		}
		return 0, nil
	}
	if data.Size() < int64(n)*4 {
		return 0, fmt.Errorf("strict native Thrust match input is too small")
	}
	deviceID := data.GetDeviceID()
	output, err := memory.AllocDeviceOnlyOnDevice(4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, output.Free()) }()
	stream, err := streams.NewNativeStream(deviceID, streams.StreamNonBlocking)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, stream.Close()) }()
	native, err := CreateNativeThrustContextOnDevice(deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, native.Close()) }()
	if findFirst {
		err = native.FindFirst(stream, data, output, n, target)
	} else {
		err = native.CountEqual(stream, data, output, n, target)
	}
	if err != nil {
		return 0, err
	}
	if err := stream.Synchronize(); err != nil {
		return 0, err
	}
	countBytes := make([]byte, 4)
	if err := memory.CopyDeviceToHost(countBytes, output); err != nil {
		return 0, err
	}
	value := binary.LittleEndian.Uint32(countBytes)
	if value > uint32(n) {
		return 0, fmt.Errorf("native match returned invalid result %d for length %d", value, n)
	}
	if findFirst && value == uint32(n) {
		return -1, nil
	}
	return int(value), nil
}

func executeStrictNativeThrustBufferOperation(data *memory.Memory, n int, operation func(*NativeThrustContext, *streams.NativeStream) error) (retErr error) {
	if n < 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("native Thrust length must be between 0 and 2^32-1")
	}
	if n == 0 {
		return nil
	}
	if data.Size() < int64(n)*4 {
		return fmt.Errorf("strict native Thrust buffer is too small")
	}
	deviceID := data.GetDeviceID()
	return executeStrictNativeThrustOnDevice(deviceID, operation)
}

func executeStrictNativeThrustOnDevice(deviceID int, operation func(*NativeThrustContext, *streams.NativeStream) error) (retErr error) {
	stream, err := streams.NewNativeStream(deviceID, streams.StreamNonBlocking)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, stream.Close()) }()
	native, err := CreateNativeThrustContextOnDevice(deviceID)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, native.Close()) }()
	if err := operation(native, stream); err != nil {
		return err
	}
	return stream.Synchronize()
}

func executeStrictNativeThrustPredicate(input, destination *memory.Memory, n int, predicate string, partition bool) (result int, retErr error) {
	if n < 0 || uint64(n) > math.MaxUint32 {
		return 0, fmt.Errorf("strict native Thrust predicate length must be between 0 and 2^32-1")
	}
	if n == 0 {
		return 0, nil
	}
	size := int64(n) * 4
	if input.Size() < size || destination.Size() < size {
		return 0, fmt.Errorf("strict native Thrust predicate buffer is too small")
	}
	if _, err := nativeThrustPredicateMode(predicate); err != nil {
		return 0, err
	}
	deviceID := input.GetDeviceID()
	output, err := memory.AllocDeviceOnlyOnDevice(size, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, output.Free()) }()
	scratchA, err := memory.AllocDeviceOnlyOnDevice(size, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, scratchA.Free()) }()
	scratchB, err := memory.AllocDeviceOnlyOnDevice(size, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, scratchB.Free()) }()
	countBuffer, err := memory.AllocDeviceOnlyOnDevice(4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, countBuffer.Free()) }()
	err = executeStrictNativeThrustOnDevice(deviceID, func(native *NativeThrustContext, stream *streams.NativeStream) error {
		if partition {
			if err := native.PartitionPredicate(stream, input, output, scratchA, scratchB, countBuffer, n, predicate); err != nil {
				return err
			}
			return stream.CopyAsync(destination, output, size)
		}
		return native.SelectPredicate(stream, input, output, scratchA, scratchB, countBuffer, n, predicate)
	})
	if err != nil {
		return 0, err
	}
	countBytes := make([]byte, 4)
	if err := memory.CopyDeviceToHost(countBytes, countBuffer); err != nil {
		return 0, err
	}
	result = int(binary.LittleEndian.Uint32(countBytes))
	if result > n {
		return 0, fmt.Errorf("native Thrust predicate returned invalid count %d for length %d", result, n)
	}
	if !partition && result > 0 {
		if err := memory.CopyDeviceToDeviceN(destination, output, int64(result)*4); err != nil {
			return 0, err
		}
	}
	return result, nil
}

func executeStrictNativeThrustMerge(inputA, inputB, output *memory.Memory, n, m int) (retErr error) {
	if n < 0 || m < 0 || uint64(n)+uint64(m) > math.MaxUint32 || uint64(n)+uint64(m) > uint64(^uint(0)>>1) {
		return fmt.Errorf("strict native Thrust merge lengths must be nonnegative and total at most %d", uint64(math.MaxUint32))
	}
	total := uint64(n) + uint64(m)
	if total == 0 {
		return nil
	}
	if (n > 0 && inputA.Size() < int64(n)*4) ||
		(m > 0 && inputB.Size() < int64(m)*4) ||
		output.Size() < int64(total)*4 {
		return fmt.Errorf("strict native Thrust merge buffer is too small")
	}
	deviceID := inputA.GetDeviceID()
	merged, err := memory.AllocDeviceOnlyOnDevice(int64(total)*4, deviceID)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, merged.Free()) }()
	return executeStrictNativeThrustOnDevice(deviceID, func(native *NativeThrustContext, stream *streams.NativeStream) error {
		if err := native.Merge(stream, inputA, inputB, merged, n, m); err != nil {
			return err
		}
		return stream.CopyAsync(output, merged, int64(total)*4)
	})
}

func executeStrictNativeThrustSetUnion(inputA, inputB, output *memory.Memory, n, m int) (result int, retErr error) {
	if n < 0 || m < 0 || uint64(n)+uint64(m) > math.MaxUint32 || uint64(n)+uint64(m) > uint64(^uint(0)>>1) {
		return 0, fmt.Errorf("strict native Thrust set-union lengths must be nonnegative and total at most %d", uint64(math.MaxUint32))
	}
	total := uint64(n) + uint64(m)
	if total == 0 {
		return 0, nil
	}
	if (n > 0 && inputA.Size() < int64(n)*4) ||
		(m > 0 && inputB.Size() < int64(m)*4) ||
		output.Size() < int64(total)*4 {
		return 0, fmt.Errorf("strict native Thrust set-union buffer is too small")
	}
	deviceID := inputA.GetDeviceID()
	merged, err := memory.AllocDeviceOnlyOnDevice(int64(total)*4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, merged.Free()) }()
	compacted, err := memory.AllocDeviceOnlyOnDevice(int64(total)*4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, compacted.Free()) }()
	scratchA, err := memory.AllocDeviceOnlyOnDevice(int64(total)*4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, scratchA.Free()) }()
	scratchB, err := memory.AllocDeviceOnlyOnDevice(int64(total)*4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, scratchB.Free()) }()
	countBuffer, err := memory.AllocDeviceOnlyOnDevice(4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, countBuffer.Free()) }()
	err = executeStrictNativeThrustOnDevice(deviceID, func(native *NativeThrustContext, stream *streams.NativeStream) error {
		if err := native.Merge(stream, inputA, inputB, merged, n, m); err != nil {
			return err
		}
		return native.Unique(stream, merged, compacted, scratchA, scratchB, countBuffer, int(total))
	})
	if err != nil {
		return 0, err
	}
	countBytes := make([]byte, 4)
	if err := memory.CopyDeviceToHost(countBytes, countBuffer); err != nil {
		return 0, err
	}
	result = int(binary.LittleEndian.Uint32(countBytes))
	if result > int(total) {
		return 0, fmt.Errorf("native Thrust set union returned invalid count %d for total %d", result, total)
	}
	if result > 0 {
		if err := memory.CopyDeviceToDeviceN(output, compacted, int64(result)*4); err != nil {
			return 0, err
		}
	}
	return result, nil
}

func executeStrictNativeThrustSetIntersection(inputA, inputB, output *memory.Memory, n, m int) (result int, retErr error) {
	if n < 0 || m < 0 || uint64(n) > math.MaxUint32 || uint64(m) > math.MaxUint32 {
		return 0, fmt.Errorf("strict native Thrust set-intersection lengths must be between 0 and 2^32-1")
	}
	outputCount := min(n, m)
	if (n > 0 && inputA.Size() < int64(n)*4) ||
		(m > 0 && inputB.Size() < int64(m)*4) ||
		output.Size() < int64(outputCount)*4 {
		return 0, fmt.Errorf("strict native Thrust set-intersection buffer is too small")
	}
	if outputCount == 0 {
		return 0, nil
	}
	deviceID := inputA.GetDeviceID()
	stagedOutput, err := memory.AllocDeviceOnlyOnDevice(int64(outputCount)*4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, stagedOutput.Free()) }()
	scratchA, err := memory.AllocDeviceOnlyOnDevice(int64(n)*4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, scratchA.Free()) }()
	scratchB, err := memory.AllocDeviceOnlyOnDevice(int64(n)*4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, scratchB.Free()) }()
	countBuffer, err := memory.AllocDeviceOnlyOnDevice(4, deviceID)
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, countBuffer.Free()) }()
	if err := executeStrictNativeThrustOnDevice(deviceID, func(native *NativeThrustContext, stream *streams.NativeStream) error {
		return native.SetIntersectionFloat32(stream, inputA, inputB, stagedOutput, scratchA, scratchB, countBuffer, n, m)
	}); err != nil {
		return 0, err
	}
	countBytes := make([]byte, 4)
	if err := memory.CopyDeviceToHost(countBytes, countBuffer); err != nil {
		return 0, err
	}
	result = int(binary.LittleEndian.Uint32(countBytes))
	if result > outputCount {
		return 0, fmt.Errorf("native Thrust set intersection returned invalid count %d for capacity %d", result, outputCount)
	}
	if result > 0 {
		if err := memory.CopyDeviceToDeviceN(output, stagedOutput, int64(result)*4); err != nil {
			return 0, err
		}
	}
	return result, nil
}

func executeStrictNativeThrustTransformBinary(input1, input2, output *memory.Memory, n int, operation string) error {
	if n < 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("native Thrust length must be between 0 and 2^32-1")
	}
	if n == 0 {
		return nil
	}
	size := int64(n) * 4
	for _, buffer := range []*memory.Memory{input1, input2, output} {
		if buffer.Size() < size {
			return fmt.Errorf("strict native Thrust transform buffer is too small")
		}
	}
	switch operation {
	case "", "add", "sub", "mul", "div":
	default:
		return fmt.Errorf("%w: unsupported strict CUDA binary transform %q", errThrustUnsupported, operation)
	}
	deviceID := input1.GetDeviceID()
	return executeStrictNativeThrustOnDevice(deviceID, func(native *NativeThrustContext, stream *streams.NativeStream) error {
		switch operation {
		case "", "add":
			return native.TransformAdd(stream, input1, input2, output, n)
		case "sub":
			return native.TransformSubtract(stream, input1, input2, output, n)
		case "mul":
			return native.TransformMultiply(stream, input1, input2, output, n)
		default:
			return native.TransformDivide(stream, input1, input2, output, n)
		}
	})
}

func executeStrictNativeThrustTransform(input, output *memory.Memory, n int, operation string) error {
	if n < 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("native Thrust length must be between 0 and 2^32-1")
	}
	if n == 0 {
		return nil
	}
	size := int64(n) * 4
	if input.Size() < size || output.Size() < size {
		return fmt.Errorf("strict native Thrust transform buffer is too small")
	}
	switch operation {
	case "", "identity", "negate", "square", "abs", "index":
	default:
		return fmt.Errorf("%w: unsupported strict CUDA unary transform %q", errThrustUnsupported, operation)
	}
	if operation == "" || operation == "identity" {
		return memory.CopyDeviceToDeviceN(output, input, size)
	}
	return executeStrictNativeThrustOnDevice(input.GetDeviceID(), func(native *NativeThrustContext, stream *streams.NativeStream) error {
		switch operation {
		case "negate":
			return native.TransformNegate(stream, input, output, n)
		case "square":
			return native.TransformMultiply(stream, input, input, output, n)
		case "abs":
			return native.TransformAbs(stream, input, output, n)
		default:
			return native.Sequence(stream, output, n, 0, 1)
		}
	})
}

func executeStrictNativeThrustSort(data *memory.Memory, n int) (retErr error) {
	if n < 0 || uint64(n) > 1<<31 {
		return fmt.Errorf("strict native Thrust sort length must be between 0 and 2^31")
	}
	if n == 0 {
		return nil
	}
	size := int64(n) * 4
	if data.Size() < size {
		return fmt.Errorf("strict native Thrust sort input is too small")
	}
	padded := uint64(1)
	for padded < uint64(n) {
		padded *= 2
	}
	deviceID := data.GetDeviceID()
	output, err := memory.AllocDeviceOnlyOnDevice(size, deviceID)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, output.Free()) }()
	scratch, err := memory.AllocDeviceOnlyOnDevice(int64(padded)*4, deviceID)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, scratch.Free()) }()
	return executeStrictNativeThrustOnDevice(deviceID, func(native *NativeThrustContext, stream *streams.NativeStream) error {
		if err := native.Sort(stream, data, output, scratch, n); err != nil {
			return err
		}
		return stream.CopyAsync(data, output, size)
	})
}

func executeStrictNativeThrustSortByKey(keys, values *memory.Memory, n int) (retErr error) {
	if n < 0 || uint64(n) > 1<<31 {
		return fmt.Errorf("strict native Thrust sort-by-key length must be between 0 and 2^31")
	}
	if n == 0 {
		return nil
	}
	size := int64(n) * 4
	if keys.Size() < size || values.Size() < size {
		return fmt.Errorf("strict native Thrust sort-by-key buffer is too small")
	}
	if keys.Ptr() == values.Ptr() {
		return fmt.Errorf("strict native Thrust sort-by-key keys and values must be distinct")
	}
	padded := uint64(1)
	for padded < uint64(n) {
		padded *= 2
	}
	deviceID := keys.GetDeviceID()
	scratchKeys, err := memory.AllocDeviceOnlyOnDevice(int64(padded)*4, deviceID)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, scratchKeys.Free()) }()
	scratchValues, err := memory.AllocDeviceOnlyOnDevice(int64(padded)*4, deviceID)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, scratchValues.Free()) }()
	scratchIndices, err := memory.AllocDeviceOnlyOnDevice(int64(padded)*4, deviceID)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, scratchIndices.Free()) }()
	return executeStrictNativeThrustOnDevice(deviceID, func(native *NativeThrustContext, stream *streams.NativeStream) error {
		return native.SortByKeyFloat32(stream, keys, values, scratchKeys, scratchValues, scratchIndices, n)
	})
}

func executeStrictNativeThrustScan(input, output *memory.Memory, n int, exclusive bool, initial float32) (retErr error) {
	if n < 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("strict native Thrust scan length must be between 0 and 2^32-1")
	}
	if n == 0 {
		return nil
	}
	size := int64(n) * 4
	if input.Size() < size || output.Size() < size {
		return fmt.Errorf("strict native Thrust scan buffer is too small")
	}
	deviceID := input.GetDeviceID()
	inputCopy, err := memory.AllocDeviceOnlyOnDevice(size, deviceID)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, inputCopy.Free()) }()
	scratch, err := memory.AllocDeviceOnlyOnDevice(size, deviceID)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, scratch.Free()) }()
	return executeStrictNativeThrustOnDevice(deviceID, func(native *NativeThrustContext, stream *streams.NativeStream) error {
		if err := stream.CopyAsync(inputCopy, input, size); err != nil {
			return err
		}
		if exclusive {
			return native.ExclusiveScanWithInit(stream, inputCopy, output, scratch, n, initial)
		}
		return native.InclusiveScan(stream, inputCopy, output, scratch, n)
	})
}

func executeStrictNativeThrustReduce(data *memory.Memory, n int, initValue float32) (sum float32, retErr error) {
	if n < 0 || uint64(n) > math.MaxUint32 {
		return 0, fmt.Errorf("strict native Thrust reduction length must be between 0 and 2^32-1")
	}
	if n == 0 {
		return initValue, nil
	}
	if data.Size() < int64(n)*4 {
		return 0, fmt.Errorf("strict native Thrust reduction input is too small")
	}
	result, err := memory.AllocDeviceOnlyOnDevice(4, data.GetDeviceID())
	if err != nil {
		return 0, err
	}
	defer func() { retErr = errors.Join(retErr, result.Free()) }()
	if err := executeStrictNativeThrustOnDevice(data.GetDeviceID(), func(native *NativeThrustContext, stream *streams.NativeStream) error {
		return native.Sum(stream, data, result, n)
	}); err != nil {
		return 0, err
	}
	values, err := readMathFloat32Memory(result, 1)
	if err != nil {
		return 0, err
	}
	return values[0] + initValue, nil
}

func executeStrictNativeThrustExtreme(data *memory.Memory, n int, maximum bool) (value float32, index int, retErr error) {
	if n <= 0 || uint64(n) > math.MaxUint32 {
		return 0, -1, fmt.Errorf("strict native Thrust extremum length must be between 1 and 2^32-1")
	}
	if data.Size() < int64(n)*4 {
		return 0, -1, fmt.Errorf("strict native Thrust extremum input is too small")
	}
	deviceID := data.GetDeviceID()
	valueOutput, err := memory.AllocDeviceOnlyOnDevice(4, deviceID)
	if err != nil {
		return 0, -1, err
	}
	defer func() { retErr = errors.Join(retErr, valueOutput.Free()) }()
	indexOutput, err := memory.AllocDeviceOnlyOnDevice(4, deviceID)
	if err != nil {
		return 0, -1, errors.Join(err, valueOutput.Free())
	}
	defer func() { retErr = errors.Join(retErr, indexOutput.Free()) }()
	scratch, err := memory.AllocDeviceOnlyOnDevice(8, deviceID)
	if err != nil {
		return 0, -1, errors.Join(err, indexOutput.Free(), valueOutput.Free())
	}
	defer func() { retErr = errors.Join(retErr, scratch.Free()) }()
	if err := executeStrictNativeThrustOnDevice(deviceID, func(native *NativeThrustContext, stream *streams.NativeStream) error {
		if maximum {
			return native.MaxElement(stream, data, valueOutput, indexOutput, scratch, n)
		}
		return native.MinElement(stream, data, valueOutput, indexOutput, scratch, n)
	}); err != nil {
		return 0, -1, err
	}
	values, err := readMathFloat32Memory(valueOutput, 1)
	if err != nil {
		return 0, -1, err
	}
	indices := make([]byte, 4)
	if err := memory.CopyDeviceToHost(indices, indexOutput); err != nil {
		return 0, -1, err
	}
	resultIndex := binary.LittleEndian.Uint32(indices)
	if resultIndex >= uint32(n) {
		return 0, -1, fmt.Errorf("native extremum returned invalid index %d for length %d", resultIndex, n)
	}
	return values[0], int(resultIndex), nil
}

// Partition partitions elements based on predicate
func (ctx *ThrustContext) Partition(data *memory.Memory, n int, predicate string, policy ExecutionPolicy) (int, error) {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, data); err != nil {
			return 0, err
		}
		return executeStrictNativeThrustPredicate(data, data, n, predicate, true)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		partitionIndex, err := executeNativeThrustPartition(data, n, predicate)
		if err == nil {
			return partitionIndex, nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return 0, err
		}
	}
	values, err := thrustReadValuesForPolicy(ctx, policy, data, n)
	if err != nil {
		return 0, err
	}
	matched := make([]float32, 0, len(values))
	remainder := make([]float32, 0, len(values))
	for index, value := range values {
		keep, predicateErr := evaluateThrustPredicate(predicate, value, index)
		if predicateErr != nil {
			return 0, predicateErr
		}
		if keep {
			matched = append(matched, value)
			continue
		}
		remainder = append(remainder, value)
	}
	partitionIndex := len(matched)
	values = append(matched, remainder...)
	if err := thrustWriteValues(data, values); err != nil {
		return 0, err
	}
	return partitionIndex, nil
}

// Copy copies elements from source to destination
func (ctx *ThrustContext) Copy(src, dst *memory.Memory, n int, policy ExecutionPolicy) error {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, src, dst); err != nil {
			return err
		}
		return executeNativeThrustCopy(src, dst, n)
	}
	if ctx != nil && ctx.native && policy != PolicyHost {
		err := executeNativeThrustCopy(src, dst, n)
		if err == nil {
			return nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return err
		}
	}
	values, err := thrustReadValuesForPolicy(ctx, policy, src, n)
	if err != nil {
		return err
	}
	return thrustWriteValues(dst, values)
}

// CopyIf copies elements that satisfy predicate
func (ctx *ThrustContext) CopyIf(src, dst *memory.Memory, n int, predicate string, policy ExecutionPolicy) (int, error) {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, src, dst); err != nil {
			return 0, err
		}
		return executeStrictNativeThrustPredicate(src, dst, n, predicate, false)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		count, err := executeNativeThrustCopyIf(src, dst, n, predicate)
		if err == nil {
			return count, nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return 0, err
		}
	}
	values, err := thrustReadValuesForPolicy(ctx, policy, src, n)
	if err != nil {
		return 0, err
	}
	selected := make([]float32, 0, len(values))
	for index, value := range values {
		keep, predicateErr := evaluateThrustPredicate(predicate, value, index)
		if predicateErr != nil {
			return 0, predicateErr
		}
		if keep {
			selected = append(selected, value)
		}
	}
	if len(selected) > 0 {
		if err := thrustWriteValues(dst, selected); err != nil {
			return 0, err
		}
	}
	return len(selected), nil
}

// Fill fills memory with specified value
func (ctx *ThrustContext) Fill(data *memory.Memory, n int, value float32, policy ExecutionPolicy) error {
	if err := validateThrustOutput(data, n); err != nil {
		return err
	}
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, data); err != nil {
			return err
		}
		return executeStrictNativeThrustBufferOperation(data, n, func(native *NativeThrustContext, stream *streams.NativeStream) error {
			return native.Fill(stream, data, n, value)
		})
	}
	if ctx != nil && ctx.native && policy != PolicyHost {
		err := executeNativeThrustFill(data, n, value)
		if err == nil {
			return nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return err
		}
	}
	if err := strictThrustFallbackError(ctx, policy); err != nil {
		return err
	}
	values := make([]float32, n)
	for index := range values {
		values[index] = value
	}
	return thrustWriteValues(data, values)
}

// Generate fills memory using generator function
func (ctx *ThrustContext) Generate(data *memory.Memory, n int, generator string, policy ExecutionPolicy) error {
	if err := validateThrustOutput(data, n); err != nil {
		return err
	}
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, data); err != nil {
			return err
		}
		switch generator {
		case "", "zeros":
			return executeStrictNativeThrustBufferOperation(data, n, func(native *NativeThrustContext, stream *streams.NativeStream) error {
				return native.Fill(stream, data, n, 0)
			})
		case "ones":
			return executeStrictNativeThrustBufferOperation(data, n, func(native *NativeThrustContext, stream *streams.NativeStream) error {
				return native.Fill(stream, data, n, 1)
			})
		case "sequence", "index":
			return executeStrictNativeThrustBufferOperation(data, n, func(native *NativeThrustContext, stream *streams.NativeStream) error {
				return native.Sequence(stream, data, n, 0, 1)
			})
		default:
			return fmt.Errorf("%w: unsupported strict CUDA generator %q", errThrustUnsupported, generator)
		}
	}
	if ctx != nil && ctx.native && policy != PolicyHost {
		err := executeNativeThrustGenerate(data, n, generator)
		if err == nil {
			return nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return err
		}
	}
	if err := strictThrustFallbackError(ctx, policy); err != nil {
		return err
	}
	values := make([]float32, n)
	for index := range values {
		generated, err := evaluateThrustGenerator(generator, index)
		if err != nil {
			return err
		}
		values[index] = generated
	}
	return thrustWriteValues(data, values)
}

// Merge merges two sorted sequences
func (ctx *ThrustContext) Merge(input1, input2, output *memory.Memory, n1, n2 int, policy ExecutionPolicy) error {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, input1, input2, output); err != nil {
			return err
		}
		return executeStrictNativeThrustMerge(input1, input2, output, n1, n2)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		err := executeNativeThrustMerge(input1, input2, output, n1, n2)
		if err == nil {
			return nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return err
		}
	}
	leftValues, err := thrustReadValuesForPolicy(ctx, policy, input1, n1)
	if err != nil {
		return err
	}
	rightValues, err := thrustReadValuesForPolicy(ctx, policy, input2, n2)
	if err != nil {
		return err
	}
	merged := make([]float32, 0, n1+n2)
	i, j := 0, 0
	for i < len(leftValues) && j < len(rightValues) {
		if leftValues[i] <= rightValues[j] {
			merged = append(merged, leftValues[i])
			i++
			continue
		}
		merged = append(merged, rightValues[j])
		j++
	}
	merged = append(merged, leftValues[i:]...)
	merged = append(merged, rightValues[j:]...)
	return thrustWriteValues(output, merged)
}

// SetUnion computes union of two sorted sequences
func (ctx *ThrustContext) SetUnion(input1, input2, output *memory.Memory, n1, n2 int, policy ExecutionPolicy) (int, error) {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, input1, input2, output); err != nil {
			return 0, err
		}
		return executeStrictNativeThrustSetUnion(input1, input2, output, n1, n2)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		count, err := executeNativeThrustSetUnion(input1, input2, output, n1, n2)
		if err == nil {
			return count, nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return 0, err
		}
	}
	leftValues, err := thrustReadValuesForPolicy(ctx, policy, input1, n1)
	if err != nil {
		return 0, err
	}
	rightValues, err := thrustReadValuesForPolicy(ctx, policy, input2, n2)
	if err != nil {
		return 0, err
	}
	result := make([]float32, 0, n1+n2)
	i, j := 0, 0
	for i < len(leftValues) || j < len(rightValues) {
		var next float32
		switch {
		case j >= len(rightValues) || (i < len(leftValues) && leftValues[i] < rightValues[j]):
			next = leftValues[i]
			i++
		case i >= len(leftValues) || rightValues[j] < leftValues[i]:
			next = rightValues[j]
			j++
		default:
			next = leftValues[i]
			i++
			j++
		}
		if len(result) == 0 || result[len(result)-1] != next {
			result = append(result, next)
		}
	}
	if err := thrustWriteValues(output, result); err != nil {
		return 0, err
	}
	return len(result), nil
}

// SetIntersection computes intersection of two sorted sequences
func (ctx *ThrustContext) SetIntersection(input1, input2, output *memory.Memory, n1, n2 int, policy ExecutionPolicy) (int, error) {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, input1, input2, output); err != nil {
			return 0, err
		}
		return executeStrictNativeThrustSetIntersection(input1, input2, output, n1, n2)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		count, err := executeNativeThrustSetIntersection(input1, input2, output, n1, n2)
		if err == nil {
			return count, nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return 0, err
		}
	}
	leftValues, err := thrustReadValuesForPolicy(ctx, policy, input1, n1)
	if err != nil {
		return 0, err
	}
	rightValues, err := thrustReadValuesForPolicy(ctx, policy, input2, n2)
	if err != nil {
		return 0, err
	}
	result := make([]float32, 0, minInt(n1, n2))
	i, j := 0, 0
	for i < len(leftValues) && j < len(rightValues) {
		if leftValues[i] == rightValues[j] {
			if len(result) == 0 || result[len(result)-1] != leftValues[i] {
				result = append(result, leftValues[i])
			}
			i++
			j++
			continue
		}
		if leftValues[i] < rightValues[j] {
			i++
			continue
		}
		j++
	}
	if err := thrustWriteValues(output, result); err != nil {
		return 0, err
	}
	return len(result), nil
}

// MinElement finds minimum element
func (ctx *ThrustContext) MinElement(data *memory.Memory, n int, policy ExecutionPolicy) (float32, int, error) {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, data); err != nil {
			return 0, -1, err
		}
		return executeStrictNativeThrustExtreme(data, n, false)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		value, index, err := executeNativeThrustMinElement(data, n)
		if err == nil {
			return value, index, nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return 0, -1, err
		}
	}
	values, err := thrustReadValuesForPolicy(ctx, policy, data, n)
	if err != nil {
		return 0, -1, err
	}
	minValue, minIndex := values[0], 0
	for index := 1; index < len(values); index++ {
		if values[index] < minValue {
			minValue = values[index]
			minIndex = index
		}
	}
	return minValue, minIndex, nil
}

// MaxElement finds maximum element
func (ctx *ThrustContext) MaxElement(data *memory.Memory, n int, policy ExecutionPolicy) (float32, int, error) {
	if policy == PolicyCudaStrict {
		if err := requireStrictThrustDeviceBuffers(ctx, data); err != nil {
			return 0, -1, err
		}
		return executeStrictNativeThrustExtreme(data, n, true)
	}
	if ctx != nil && ctx.native && policy != PolicyHost && policy != PolicyCudaStrict {
		value, index, err := executeNativeThrustMaxElement(data, n)
		if err == nil {
			return value, index, nil
		}
		if !errors.Is(err, errThrustUnsupported) {
			return 0, -1, err
		}
	}
	values, err := thrustReadValuesForPolicy(ctx, policy, data, n)
	if err != nil {
		return 0, -1, err
	}
	maxValue, maxIndex := values[0], 0
	for index := 1; index < len(values); index++ {
		if values[index] > maxValue {
			maxValue = values[index]
			maxIndex = index
		}
	}
	return maxValue, maxIndex, nil
}

// DestroyContext cleans up Thrust context
func (ctx *ThrustContext) DestroyContext() error {
	if ctx != nil && ctx.native {
		return destroyNativeThrustContext(ctx)
	}
	ctx.handle = 0
	return nil
}

func thrustReadValues(mem *memory.Memory, n int) ([]float32, error) {
	if mem == nil {
		return nil, fmt.Errorf("memory cannot be nil")
	}
	if n <= 0 {
		return nil, fmt.Errorf("number of elements must be positive")
	}
	return readMathFloat32Memory(mem, n)
}

func validateThrustOutput(mem *memory.Memory, n int) error {
	if mem == nil {
		return fmt.Errorf("memory cannot be nil")
	}
	if n < 0 {
		return fmt.Errorf("number of elements must be non-negative: %d", n)
	}
	if uint64(n) > uint64(mem.Size())/4 {
		return fmt.Errorf("allocation too small for %d requested elements", n)
	}
	return nil
}

func thrustWriteValues(mem *memory.Memory, values []float32) error {
	if mem == nil {
		return fmt.Errorf("memory cannot be nil")
	}
	return writeMathFloat32Memory(mem, values)
}

func applyThrustUnaryOperation(operation string, value float32, index int) (float32, error) {
	switch operation {
	case "", "identity":
		return value, nil
	case "negate":
		return -value, nil
	case "square":
		return value * value, nil
	case "sqrt":
		return float32(math.Sqrt(float64(value))), nil
	case "sin":
		return float32(math.Sin(float64(value))), nil
	case "cos":
		return float32(math.Cos(float64(value))), nil
	case "exp":
		return float32(math.Exp(float64(value))), nil
	case "log":
		return float32(math.Log(float64(value))), nil
	case "abs":
		return float32(math.Abs(float64(value))), nil
	case "index":
		return float32(index), nil
	default:
		return 0, fmt.Errorf("unsupported thrust unary operation: %s", operation)
	}
}

func applyThrustBinaryOperation(operation string, left, right float32) (float32, error) {
	switch operation {
	case "", "add":
		return left + right, nil
	case "sub":
		return left - right, nil
	case "mul":
		return left * right, nil
	case "div":
		return left / right, nil
	case "max":
		if left > right {
			return left, nil
		}
		return right, nil
	case "min":
		if left < right {
			return left, nil
		}
		return right, nil
	default:
		return 0, fmt.Errorf("unsupported thrust binary operation: %s", operation)
	}
}

func evaluateThrustPredicate(predicate string, value float32, index int) (bool, error) {
	switch predicate {
	case "", "nonzero":
		return value != 0, nil
	case "positive":
		return value > 0, nil
	case "negative":
		return value < 0, nil
	case "even":
		return int(value)%2 == 0, nil
	case "odd":
		return int(value)%2 != 0, nil
	case "index_even":
		return index%2 == 0, nil
	default:
		return false, fmt.Errorf("unsupported thrust predicate: %s", predicate)
	}
}

func evaluateThrustGenerator(generator string, index int) (float32, error) {
	switch generator {
	case "", "zeros":
		return 0, nil
	case "ones":
		return 1, nil
	case "sequence", "index":
		return float32(index), nil
	default:
		return 0, fmt.Errorf("unsupported thrust generator: %s", generator)
	}
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

//go:build cuda

package libraries

import (
	"errors"
	"math"
	"math/rand"
	"sort"
	"strconv"
	"sync"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func TestNativeThrustGPUArgExtremes(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 65537
	alloc := func(size int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, scratch, value := alloc(maxN*4), alloc(8), alloc(8), alloc(8)
	short := alloc(4)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	check := func(values []float32, maximum bool) {
		t.Helper()
		if err := writeMathTypedMemory(input, values); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(output, []uint32{0, 123}); err != nil {
			t.Fatal(err)
		}
		want := 0
		for i := 1; i < len(values); i++ {
			if math.IsNaN(float64(values[i])) {
				continue
			}
			if math.IsNaN(float64(values[want])) ||
				(maximum && values[i] > values[want]) ||
				(!maximum && values[i] < values[want]) {
				want = i
			}
		}
		var err error
		if maximum {
			err = ctx.ArgMax(stream, input, output, scratch, len(values))
		} else {
			err = ctx.ArgMin(stream, input, output, scratch, len(values))
		}
		if err != nil {
			t.Fatal(err)
		}
		for _, buffer := range []*memory.Memory{input, output, scratch} {
			if err := buffer.Free(); err == nil {
				t.Fatal("queued arg reduction must retain all buffers")
			}
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[uint32](output, 2)
		if err != nil || got[0] != uint32(want) || got[1] != 123 {
			t.Fatalf("arg maximum=%v length=%d: %v, error %v, want [%d 123]", maximum, len(values), got, err, want)
		}
		if err := writeMathTypedMemory(value, []float32{0, 123}); err != nil {
			t.Fatal(err)
		}
		if maximum {
			err = ctx.MaxElement(stream, input, value, output, scratch, len(values))
		} else {
			err = ctx.MinElement(stream, input, value, output, scratch, len(values))
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := value.Free(); err == nil {
			t.Fatal("queued element reduction must retain value output")
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		gotValue, err := readMathTypedMemory[float32](value, 2)
		if err != nil || math.Float32bits(gotValue[0]) != math.Float32bits(values[want]) || gotValue[1] != 123 {
			t.Fatalf("element maximum=%v length=%d: %v, error %v, want [%v 123]", maximum, len(values), gotValue, err, values[want])
		}
		got, err = readMathTypedMemory[uint32](output, 2)
		if err != nil || got[0] != uint32(want) || got[1] != 123 {
			t.Fatalf("element index maximum=%v length=%d: %v, error %v, want [%d 123]", maximum, len(values), got, err, want)
		}
	}
	values := make([]float32, maxN)
	for i := range values {
		values[i] = float32(i%19 - 9)
		if i%173 == 0 {
			values[i] = float32(math.NaN())
		}
	}
	for _, n := range []int{1, 255, 256, 257, 1025, 32768, 32769, 65536, maxN} {
		check(values[:n], false)
		check(values[:n], true)
	}
	for _, values := range [][]float32{
		{math.Float32frombits(0xffc12345), float32(math.NaN())},
		{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.Inf(1))},
		{0, float32(math.Copysign(0, -1)), 0},
		{float32(math.Copysign(0, -1)), 0, float32(math.Copysign(0, -1))},
		{math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32, 0},
	} {
		check(values, false)
		check(values, true)
	}
	random := rand.New(rand.NewSource(42))
	randomValues := make([]float32, 8193)
	for i := range randomValues {
		randomValues[i] = math.Float32frombits(random.Uint32())
	}
	check(randomValues, false)
	check(randomValues, true)
	if err := ctx.Sequence(stream, input, 1025, 0, 1); err != nil {
		t.Fatal(err)
	}
	if err := ctx.ArgMax(stream, input, output, scratch, 1025); err != nil {
		t.Fatal(err)
	}
	if err := stream.CopyAsync(short, output, 4); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	index, err := readMathTypedMemory[uint32](short, 1)
	if err != nil || index[0] != 1024 {
		t.Fatalf("ordered argmax = %v, error %v, want 1024", index, err)
	}
	if err := ctx.ArgMin(stream, input, output, scratch, 0); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.ArgMin(stream, input, input, scratch, 1); err == nil {
		t.Fatal("output alias must fail")
	}
	if err := ctx.ArgMax(stream, input, output, output, 1); err == nil {
		t.Fatal("scratch alias must fail")
	}
	if err := ctx.ArgMax(stream, input, output, short, 1); err == nil {
		t.Fatal("undersized scratch must fail")
	}
	if err := ctx.MinElement(stream, input, input, output, scratch, 1); err == nil {
		t.Fatal("value and input alias must fail")
	}
	if err := ctx.MaxElement(stream, input, output, output, scratch, 1); err == nil {
		t.Fatal("value and index alias must fail")
	}
	if err := ctx.MaxElement(stream, input, scratch, output, scratch, 1); err == nil {
		t.Fatal("value and scratch alias must fail")
	}
}

func TestNativeThrustGPUArgExtremesFloat64(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 65537
	alloc := func(size int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, scratch := alloc(maxN*8), alloc(8), alloc(8)
	value, short := alloc(16), alloc(4)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	check := func(values []float64, maximum bool) {
		t.Helper()
		if err := writeMathTypedMemory(input, values); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(output, []uint32{0, 123}); err != nil {
			t.Fatal(err)
		}
		want := 0
		for i := 1; i < len(values); i++ {
			if math.IsNaN(values[i]) {
				continue
			}
			if math.IsNaN(values[want]) ||
				(maximum && values[i] > values[want]) ||
				(!maximum && values[i] < values[want]) {
				want = i
			}
		}
		if maximum {
			err = ctx.ArgMaxFloat64(stream, input, output, scratch, len(values))
		} else {
			err = ctx.ArgMinFloat64(stream, input, output, scratch, len(values))
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[uint32](output, 2)
		if err != nil || got[0] != uint32(want) || got[1] != 123 {
			t.Fatalf("float64 arg maximum=%v length=%d: %v, error %v, want [%d 123]", maximum, len(values), got, err, want)
		}
		if err := writeMathTypedMemory(value, []float64{0, 123}); err != nil {
			t.Fatal(err)
		}
		if maximum {
			err = ctx.MaxElementFloat64(stream, input, value, output, scratch, len(values))
		} else {
			err = ctx.MinElementFloat64(stream, input, value, output, scratch, len(values))
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		gotValues, err := readMathTypedMemory[float64](value, 2)
		if err != nil || math.Float64bits(gotValues[0]) != math.Float64bits(values[want]) || gotValues[1] != 123 {
			t.Fatalf("float64 element maximum=%v length=%d: %v, error %v, want [%v 123]", maximum, len(values), gotValues, err, values[want])
		}
		got, err = readMathTypedMemory[uint32](output, 2)
		if err != nil || got[0] != uint32(want) || got[1] != 123 {
			t.Fatalf("float64 element index maximum=%v length=%d: %v, error %v, want [%d 123]", maximum, len(values), got, err, want)
		}
	}
	values := make([]float64, maxN)
	for i := range values {
		values[i] = float64(i%19 - 9)
		if i%173 == 0 {
			values[i] = math.NaN()
		}
	}
	for _, n := range []int{1, 255, 256, 257, 1025, 32768, 32769, 65536, maxN} {
		check(values[:n], false)
		check(values[:n], true)
	}
	for _, values := range [][]float64{
		{math.Float64frombits(0xfff8123456789abc), math.NaN()},
		{math.NaN(), math.Inf(1), math.Inf(-1), math.Inf(1)},
		{0, math.Copysign(0, -1), 0},
		{math.Copysign(0, -1), 0, math.Copysign(0, -1)},
		{math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64, 0},
	} {
		check(values, false)
		check(values, true)
	}
	random := rand.New(rand.NewSource(42))
	randomValues := make([]float64, 8193)
	for i := range randomValues {
		randomValues[i] = math.Float64frombits(random.Uint64())
	}
	check(randomValues, false)
	check(randomValues, true)

	if err := ctx.ArgMinFloat64(stream, input, output, scratch, 0); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.ArgMinFloat64(stream, input, input, scratch, 1); err == nil {
		t.Fatal("output alias must fail")
	}
	if err := ctx.ArgMaxFloat64(stream, input, output, output, 1); err == nil {
		t.Fatal("scratch alias must fail")
	}
	if err := ctx.ArgMaxFloat64(stream, input, output, short, 1); err == nil {
		t.Fatal("undersized scratch must fail")
	}
	if err := ctx.MinElementFloat64(stream, input, input, output, scratch, 1); err == nil {
		t.Fatal("value and input alias must fail")
	}
	if err := ctx.MaxElementFloat64(stream, input, output, output, scratch, 1); err == nil {
		t.Fatal("value and index alias must fail")
	}
	if err := ctx.MaxElementFloat64(stream, input, short, output, scratch, 1); err == nil {
		t.Fatal("undersized value output must fail")
	}
}

func TestNativeThrustGPUSumBlockReduction(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 65537
	input, err := memory.AllocDeviceOnlyOnDevice(maxN*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	})
	output, err := memory.AllocDeviceOnlyOnDevice(8, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := output.Free(); err != nil {
			t.Error(err)
		}
	})
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	values := make([]float32, maxN)
	for i := range values {
		values[i] = float32(i%7 - 3)
	}
	if err := writeMathTypedMemory(input, values); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(output, []float32{0, 123}); err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{1, 255, 256, 257, 1025, 32768, 32769, 65536, maxN} {
		want := float32(0)
		for _, v := range values[:n] {
			want += v
		}
		if err := ctx.Sum(stream, input, output, n); err != nil {
			t.Fatal(err)
		}
		if err := input.Free(); err == nil {
			t.Fatal("queued sum must retain input")
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](output, 2)
		if err != nil || got[0] != want || got[1] != 123 {
			t.Fatalf("sum length %d = %v, error %v, want [%v 123]", n, got, err, want)
		}
	}
	for _, values := range [][]float32{
		{1, float32(math.Inf(1)), 2},
		{1, float32(math.NaN()), 2},
		{float32(math.Inf(1)), float32(math.Inf(-1))},
	} {
		if err := writeMathTypedMemory(input, values); err != nil {
			t.Fatal(err)
		}
		if err := ctx.Sum(stream, input, output, len(values)); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](output, 1)
		if err != nil {
			t.Fatal(err)
		}
		if len(values) == 3 && math.IsInf(float64(values[1]), 1) {
			if !math.IsInf(float64(got[0]), 1) {
				t.Fatalf("sum %v = %v, want +Inf", values, got)
			}
		} else if !math.IsNaN(float64(got[0])) {
			t.Fatalf("sum %v = %v, want NaN", values, got)
		}
	}
	tiny := make([]float32, 257)
	for i := range tiny {
		tiny[i] = math.SmallestNonzeroFloat32
	}
	if err := writeMathTypedMemory(input, tiny); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Sum(stream, input, output, len(tiny)); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	tinyResult, err := readMathTypedMemory[float32](output, 1)
	if err != nil || math.Float32bits(tinyResult[0]) != uint32(len(tiny)) {
		t.Fatalf("subnormal sum = %v, error %v", tinyResult, err)
	}
	if err := ctx.Fill(stream, input, maxN, 2); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Sum(stream, input, output, maxN); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float32](output, 1)
	if err != nil || got[0] != 2*maxN {
		t.Fatalf("ordered fill and sum = %v, error %v", got, err)
	}
}

func TestNativeThrustGPUSumFloat64(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 65537
	alloc := func(bytes int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(bytes, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input := alloc(maxN * 8)
	shortInput := alloc((maxN - 1) * 8)
	output := alloc(16)
	shortOutput := alloc(7)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	values := make([]float64, maxN)
	for i := range values {
		values[i] = float64(i%7-3) * 0.25
	}
	if err := writeMathTypedMemory(input, values); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(output, []float64{0, 123.5}); err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{1, 255, 256, 257, 1025, 32768, 32769, 65536, maxN} {
		var want float64
		for _, value := range values[:n] {
			want += value
		}
		if err := ctx.SumFloat64(stream, input, output, n); err != nil {
			t.Fatal(err)
		}
		if n == 1 {
			if err := input.Free(); err == nil {
				t.Fatal("queued float64 sum must retain input")
			}
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float64](output, 2)
		if err != nil || got[0] != want || got[1] != 123.5 {
			t.Fatalf("float64 sum length %d = %v, error %v, want [%v 123.5]", n, got, err, want)
		}
	}
	for _, values := range [][]float64{
		{1, math.Inf(1), 2},
		{1, math.NaN(), 2},
		{math.Inf(1), math.Inf(-1)},
	} {
		if err := writeMathTypedMemory(input, values); err != nil {
			t.Fatal(err)
		}
		if err := ctx.SumFloat64(stream, input, output, len(values)); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float64](output, 1)
		if err != nil {
			t.Fatal(err)
		}
		if len(values) == 3 && math.IsInf(values[1], 1) {
			if !math.IsInf(got[0], 1) {
				t.Fatalf("float64 sum %v = %v, want +Inf", values, got)
			}
		} else if !math.IsNaN(got[0]) {
			t.Fatalf("float64 sum %v = %v, want NaN", values, got)
		}
	}
	tiny := make([]float64, 257)
	for i := range tiny {
		tiny[i] = math.SmallestNonzeroFloat64
	}
	if err := writeMathTypedMemory(input, tiny); err != nil {
		t.Fatal(err)
	}
	if err := ctx.SumFloat64(stream, input, output, len(tiny)); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	tinyResult, err := readMathTypedMemory[float64](output, 1)
	if err != nil || math.Float64bits(tinyResult[0]) != uint64(len(tiny)) {
		t.Fatalf("float64 subnormal sum = %v, error %v", tinyResult, err)
	}
	if err := ctx.FillFloat64(stream, input, maxN, 2); err != nil {
		t.Fatal(err)
	}
	if err := ctx.SumFloat64(stream, input, output, maxN); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float64](output, 1)
	if err != nil || got[0] != 2*maxN {
		t.Fatalf("ordered float64 fill and sum = %v, error %v", got, err)
	}
	if err := ctx.SumFloat64(stream, shortInput, output, maxN); err == nil {
		t.Fatal("undersized float64 sum input must fail")
	}
	if err := ctx.SumFloat64(stream, input, shortOutput, 1); err == nil {
		t.Fatal("undersized float64 sum output must fail")
	}
	if err := ctx.SumFloat64(stream, input, output, 0); err == nil {
		t.Fatal("zero-length float64 sum must fail")
	}
	if err := ctx.SumFloat64(stream, output, output, 1); err == nil {
		t.Fatal("float64 sum output alias must fail")
	}
}

func TestNativeThrustGPUFillSequence(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func() *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice((maxN+1)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	output, copied := alloc(), alloc()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, bits := range []uint32{0x80000000, 0x7fc12345, 0x00000001} {
		value := math.Float32frombits(bits)
		if err := ctx.Fill(stream, output, maxN, value); err != nil {
			t.Fatal(err)
		}
		if err := output.Free(); err == nil {
			t.Fatal("queued fill must retain output")
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](output, maxN)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range got {
			if math.Float32bits(v) != bits {
				t.Fatalf("fill[%d] = %#x, want %#x", i, math.Float32bits(v), bits)
			}
		}
	}
	for _, n := range []int{1, 255, 256, 257, maxN} {
		if err := ctx.Fill(stream, output, n+1, 123); err != nil {
			t.Fatal(err)
		}
		const start, step = float32(0.1), float32(-0.2)
		if err := ctx.Sequence(stream, output, n, start, step); err != nil {
			t.Fatal(err)
		}
		if err := stream.CopyAsync(copied, output, int64(n+1)*4); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](copied, n+1)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < n; i++ {
			want := float32(math.FMA(float64(float32(i)), float64(step), float64(start)))
			if math.Float32bits(got[i]) != math.Float32bits(want) {
				t.Fatalf("sequence length %d output[%d] = %v, want %v", n, i, got[i], want)
			}
		}
		if got[n] != 123 {
			t.Fatalf("sequence length %d overwrote output tail", n)
		}
	}
	if err := ctx.Fill(stream, output, 0, 1); err == nil {
		t.Fatal("zero length fill must fail")
	}
	if err := ctx.Sequence(stream, output, maxN+2, 0, 1); err == nil {
		t.Fatal("undersized sequence output must fail")
	}
}

func TestNativeThrustGPUTransformSignBits(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func() *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice((maxN+1)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, copied := alloc(), alloc(), alloc()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	patterns := []uint32{0, 0x80000000, 1, 0x80000001, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7f800001, 0xffc12345}
	for _, n := range []int{1, 255, 256, 257, maxN} {
		values := make([]uint32, n+1)
		initial := make([]uint32, n+1)
		for i := 0; i < n; i++ {
			values[i] = patterns[i%len(patterns)]
		}
		initial[n] = 0xdeadbeef
		if err := writeMathTypedMemory(input, values); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(output, initial); err != nil {
			t.Fatal(err)
		}
		if err := ctx.TransformAbs(stream, input, output, n); err != nil {
			t.Fatal(err)
		}
		if err := stream.CopyAsync(copied, output, int64(n+1)*4); err != nil {
			t.Fatal(err)
		}
		if err := ctx.TransformNegate(stream, output, output, n); err != nil {
			t.Fatal(err)
		}
		for _, buffer := range []*memory.Memory{input, output, copied} {
			if err := buffer.Free(); err == nil {
				t.Fatal("queued transform must retain buffers")
			}
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		absolute, err := readMathTypedMemory[uint32](copied, n+1)
		if err != nil {
			t.Fatal(err)
		}
		negated, err := readMathTypedMemory[uint32](output, n+1)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < n; i++ {
			want := values[i] & 0x7fffffff
			if absolute[i] != want || negated[i] != want^0x80000000 {
				t.Fatalf("length %d element %d: abs=%#x negate=%#x, input=%#x", n, i, absolute[i], negated[i], values[i])
			}
		}
		if absolute[n] != initial[n] || negated[n] != initial[n] {
			t.Fatalf("length %d overwrote output tail", n)
		}
		if err := ctx.TransformNegate(stream, input, input, n); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		negated, err = readMathTypedMemory[uint32](input, n)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < n; i++ {
			if negated[i] != values[i]^0x80000000 {
				t.Fatalf("in-place negate[%d] = %#x, input %#x", i, negated[i], values[i])
			}
		}
		if err := ctx.TransformAbs(stream, input, input, n); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		absolute, err = readMathTypedMemory[uint32](input, n)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < n; i++ {
			if absolute[i] != values[i]&0x7fffffff {
				t.Fatalf("in-place abs[%d] = %#x, input %#x", i, absolute[i], values[i])
			}
		}
	}
	if err := ctx.TransformAbs(stream, input, output, 0); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.TransformNegate(stream, input, output, maxN+2); err == nil {
		t.Fatal("undersized buffers must fail")
	}
	if err := ctx.TransformAbs(nil, input, output, 1); err == nil {
		t.Fatal("nil stream must fail")
	}
	host, err := memory.AllocWithTypeAndStream(nil, 4, memory.TypeHost)
	if err != nil {
		t.Fatal(err)
	}
	defer host.Free()
	if err := ctx.TransformNegate(stream, host, output, 1); err == nil {
		t.Fatal("host input must fail")
	}
}

func TestNativeThrustGPUTransformDivide(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func() *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice((maxN+1)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	a, b, out := alloc(), alloc(), alloc()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, n := range []int{1, 255, 256, 257, maxN} {
		left, right, initial := make([]float32, n+1), make([]float32, n+1), make([]float32, n+1)
		for i := 0; i < n; i++ {
			left[i], right[i] = float32(i%37-18), float32(i%11+1)
		}
		initial[n] = 123
		for _, data := range []struct {
			buffer *memory.Memory
			values []float32
		}{{a, left}, {b, right}, {out, initial}} {
			if err := writeMathTypedMemory(data.buffer, data.values); err != nil {
				t.Fatal(err)
			}
		}
		if err := ctx.TransformDivide(stream, a, b, out, n); err != nil {
			t.Fatal(err)
		}
		if err := out.Free(); err == nil {
			t.Fatal("queued division must retain output")
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](out, n+1)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < n; i++ {
			want := left[i] / right[i]
			if math.Float32bits(got[i]) != math.Float32bits(want) {
				t.Fatalf("length %d output[%d] = %v, want %v", n, i, got[i], want)
			}
		}
		if got[n] != 123 {
			t.Fatalf("length %d overwrote output tail", n)
		}
	}
	left := []float32{1, -1, 0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), math.SmallestNonzeroFloat32, float32(math.NaN())}
	right := []float32{0, 0, 0, 2, float32(math.Inf(1)), 1, 3}
	for _, destination := range []*memory.Memory{a, b} {
		if err := writeMathTypedMemory(a, left); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(b, right); err != nil {
			t.Fatal(err)
		}
		if err := ctx.TransformDivide(stream, a, b, destination, len(left)); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](destination, len(left))
		if err != nil {
			t.Fatal(err)
		}
		for i := range left {
			want := left[i] / right[i]
			if math.IsNaN(float64(want)) {
				if !math.IsNaN(float64(got[i])) {
					t.Fatalf("output[%d] = %v, want NaN", i, got[i])
				}
			} else if math.Float32bits(got[i]) != math.Float32bits(want) {
				t.Fatalf("output[%d] = %v, want %v", i, got[i], want)
			}
		}
	}
	if err := ctx.TransformDivide(stream, a, b, out, 0); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.TransformDivide(stream, a, b, out, maxN+2); err == nil {
		t.Fatal("undersized buffers must fail")
	}
}

func TestNativeThrustGPUTransformSubtract(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func() *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice((maxN+1)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	a, b, out := alloc(), alloc(), alloc()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, n := range []int{1, 255, 256, 257, maxN} {
		left, right, initial := make([]float32, n+1), make([]float32, n+1), make([]float32, n+1)
		for i := 0; i < n; i++ {
			left[i], right[i] = float32(i%7-3), float32(i%5-2)
		}
		initial[n] = 123
		for _, data := range []struct {
			buffer *memory.Memory
			values []float32
		}{{a, left}, {b, right}, {out, initial}} {
			if err := writeMathTypedMemory(data.buffer, data.values); err != nil {
				t.Fatal(err)
			}
		}
		if err := ctx.TransformSubtract(stream, a, b, out, n); err != nil {
			t.Fatal(err)
		}
		if err := out.Free(); err == nil {
			t.Fatal("queued subtraction must retain output")
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](out, n+1)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < n; i++ {
			if want := left[i] - right[i]; got[i] != want {
				t.Fatalf("length %d output[%d] = %v, want %v", n, i, got[i], want)
			}
		}
		if got[n] != 123 {
			t.Fatalf("length %d overwrote output tail", n)
		}
	}
	if err := writeMathTypedMemory(a, []float32{0, float32(math.Inf(1)), float32(math.NaN()), -3}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(b, []float32{0, float32(math.Inf(1)), 1, -2}); err != nil {
		t.Fatal(err)
	}
	if err := ctx.TransformSubtract(stream, a, b, b, 4); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float32](b, 4)
	if err != nil || math.Float32bits(got[0]) != 0 || !math.IsNaN(float64(got[1])) || !math.IsNaN(float64(got[2])) || got[3] != -1 {
		t.Fatalf("in-place special values = %v, error = %v", got, err)
	}
	if err := ctx.TransformSubtract(stream, a, b, out, 0); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.TransformSubtract(stream, a, b, out, maxN+2); err == nil {
		t.Fatal("undersized buffers must fail")
	}
}

func TestNativeThrustGPUTransformClamp(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func() *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice((maxN+1)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, copied := alloc(), alloc(), alloc()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	special := []uint32{0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x7f800000, 0xff800000, 0x7fc00001, 0xffc12345, 0x7f800001}
	bounds := []struct{ lower, upper float32 }{
		{-1, 1},
		{math.Float32frombits(0x80000001), math.Float32frombits(1)},
		{0, math.Float32frombits(0x80000000)},
		{float32(math.Inf(-1)), float32(math.Inf(1))},
		{2, 2},
	}
	for _, n := range []int{1, 255, 256, 257, maxN} {
		values := make([]float32, n+1)
		for i := 0; i < n; i++ {
			if i < len(special) {
				values[i] = math.Float32frombits(special[i])
			} else {
				values[i] = float32(i%17-8) / 3
			}
		}
		for _, limits := range bounds {
			initial := make([]float32, n+1)
			initial[n] = 123
			if err := writeMathTypedMemory(input, values); err != nil {
				t.Fatal(err)
			}
			if err := writeMathTypedMemory(output, initial); err != nil {
				t.Fatal(err)
			}
			if err := ctx.TransformClamp(stream, input, output, n, limits.lower, limits.upper); err != nil {
				t.Fatal(err)
			}
			if err := stream.CopyAsync(copied, output, int64(n+1)*4); err != nil {
				t.Fatal(err)
			}
			if err := ctx.TransformClamp(stream, output, output, n, -0.5, 0.5); err != nil {
				t.Fatal(err)
			}
			if err := input.Free(); err == nil {
				t.Fatal("queued clamp must retain input")
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatal(err)
			}
			result, err := readMathTypedMemory[float32](copied, n+1)
			if err != nil {
				t.Fatal(err)
			}
			inPlace, err := readMathTypedMemory[float32](output, n+1)
			if err != nil {
				t.Fatal(err)
			}
			clamp := func(value, lower, upper float32) float32 {
				if value < lower {
					return lower
				}
				if value > upper {
					return upper
				}
				return value
			}
			for i := 0; i < n; i++ {
				want := clamp(values[i], limits.lower, limits.upper)
				wantInPlace := clamp(want, -0.5, 0.5)
				if math.Float32bits(result[i]) != math.Float32bits(want) || math.Float32bits(inPlace[i]) != math.Float32bits(wantInPlace) {
					t.Fatalf("length %d value[%d]: got %#x, %#x; want %#x, %#x", n, i, math.Float32bits(result[i]), math.Float32bits(inPlace[i]), math.Float32bits(want), math.Float32bits(wantInPlace))
				}
			}
			if result[n] != 123 || inPlace[n] != 123 {
				t.Fatalf("length %d overwrote output tail", n)
			}
		}
	}
	for _, limits := range []struct{ lower, upper float32 }{{1, -1}, {float32(math.NaN()), 1}, {-1, float32(math.NaN())}} {
		if err := ctx.TransformClamp(stream, input, output, 1, limits.lower, limits.upper); err == nil {
			t.Fatal("invalid clamp bounds must fail")
		}
	}
	if err := ctx.TransformClamp(stream, input, output, 0, -1, 1); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.TransformClamp(stream, input, output, maxN+2, -1, 1); err == nil {
		t.Fatal("undersized buffers must fail")
	}
	if err := ctx.TransformClamp(nil, input, output, 1, -1, 1); err == nil {
		t.Fatal("nil stream must fail")
	}
	host, err := memory.AllocWithTypeAndStream(nil, 4, memory.TypeHost)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := host.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := ctx.TransformClamp(stream, input, host, 1, -1, 1); err == nil {
		t.Fatal("host output must fail")
	}
}

func TestNativeThrustGPUTransformAffine(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func() *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice((maxN+1)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, copied := alloc(), alloc(), alloc()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	special := []uint32{0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x7f800000, 0xff800000, 0x7fc00001, 0x3f800001}
	factors := []struct{ factor, offset float32 }{
		{math.Float32frombits(0x3f800001), -1},
		{-2.5, 0.25},
		{0, float32(math.Copysign(0, -1))},
		{float32(math.Inf(1)), 1},
		{1, float32(math.NaN())},
	}
	for _, n := range []int{1, 255, 256, 257, maxN} {
		values := make([]float32, n+1)
		for i := 0; i < n; i++ {
			if i < len(special) {
				values[i] = math.Float32frombits(special[i])
			} else {
				values[i] = float32(i%17-8) / 3
			}
		}
		for _, params := range factors {
			initial := make([]float32, n+1)
			initial[n] = 123
			if err := writeMathTypedMemory(input, values); err != nil {
				t.Fatal(err)
			}
			if err := writeMathTypedMemory(output, initial); err != nil {
				t.Fatal(err)
			}
			if err := ctx.TransformAffine(stream, input, output, n, params.factor, params.offset); err != nil {
				t.Fatal(err)
			}
			if err := stream.CopyAsync(copied, output, int64(n+1)*4); err != nil {
				t.Fatal(err)
			}
			if err := ctx.TransformAffine(stream, output, output, n, 1, -1); err != nil {
				t.Fatal(err)
			}
			if err := input.Free(); err == nil {
				t.Fatal("queued affine transform must retain input")
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatal(err)
			}
			result, err := readMathTypedMemory[float32](copied, n+1)
			if err != nil {
				t.Fatal(err)
			}
			inPlace, err := readMathTypedMemory[float32](output, n+1)
			if err != nil {
				t.Fatal(err)
			}
			for i := 0; i < n; i++ {
				want := float32(math.FMA(float64(values[i]), float64(params.factor), float64(params.offset)))
				wantInPlace := float32(math.FMA(float64(want), 1, -1))
				if !(math.IsNaN(float64(want)) && math.IsNaN(float64(result[i]))) && math.Float32bits(result[i]) != math.Float32bits(want) {
					t.Fatalf("length %d affine[%d] = %#x, want %#x", n, i, math.Float32bits(result[i]), math.Float32bits(want))
				}
				if !(math.IsNaN(float64(wantInPlace)) && math.IsNaN(float64(inPlace[i]))) && math.Float32bits(inPlace[i]) != math.Float32bits(wantInPlace) {
					t.Fatalf("length %d in-place[%d] = %#x, want %#x", n, i, math.Float32bits(inPlace[i]), math.Float32bits(wantInPlace))
				}
			}
			if result[n] != 123 || inPlace[n] != 123 {
				t.Fatalf("length %d overwrote output tail", n)
			}
		}
	}
	if err := ctx.TransformAffine(stream, input, output, 0, 1, 0); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.TransformAffine(stream, input, output, maxN+2, 1, 0); err == nil {
		t.Fatal("undersized buffers must fail")
	}
	if err := ctx.TransformAffine(nil, input, output, 1, 1, 0); err == nil {
		t.Fatal("nil stream must fail")
	}
	host, err := memory.AllocWithTypeAndStream(nil, 4, memory.TypeHost)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := host.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := ctx.TransformAffine(stream, input, host, 1, 1, 0); err == nil {
		t.Fatal("host output must fail")
	}
}

func TestNativeThrustGPUTransformScale(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func() *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice((maxN+1)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, copied := alloc(), alloc(), alloc()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	special := []uint32{0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x7f800000, 0xff800000, 0x7fc00001, 0x3f800001}
	for _, n := range []int{1, 255, 256, 257, maxN} {
		values := make([]float32, n+1)
		for i := 0; i < n; i++ {
			if i < len(special) {
				values[i] = math.Float32frombits(special[i])
			} else {
				values[i] = float32(i%17-8) / 3
			}
		}
		for _, factor := range []float32{-2.5, 0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.NaN())} {
			initial := make([]float32, n+1)
			initial[n] = 123
			if err := writeMathTypedMemory(input, values); err != nil {
				t.Fatal(err)
			}
			if err := writeMathTypedMemory(output, initial); err != nil {
				t.Fatal(err)
			}
			if err := ctx.TransformScale(stream, input, output, n, factor); err != nil {
				t.Fatal(err)
			}
			if err := stream.CopyAsync(copied, output, int64(n+1)*4); err != nil {
				t.Fatal(err)
			}
			if err := ctx.TransformScale(stream, output, output, n, -1); err != nil {
				t.Fatal(err)
			}
			if err := input.Free(); err == nil {
				t.Fatal("queued scaling must retain input")
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatal(err)
			}
			scaled, err := readMathTypedMemory[float32](copied, n+1)
			if err != nil {
				t.Fatal(err)
			}
			inPlace, err := readMathTypedMemory[float32](output, n+1)
			if err != nil {
				t.Fatal(err)
			}
			for i := 0; i < n; i++ {
				want := values[i] * factor
				wantNegated := want * -1
				if !(math.IsNaN(float64(want)) && math.IsNaN(float64(scaled[i]))) && math.Float32bits(scaled[i]) != math.Float32bits(want) {
					t.Fatalf("length %d factor %v scaled[%d] = %#x, want %#x", n, factor, i, math.Float32bits(scaled[i]), math.Float32bits(want))
				}
				if !(math.IsNaN(float64(wantNegated)) && math.IsNaN(float64(inPlace[i]))) && math.Float32bits(inPlace[i]) != math.Float32bits(wantNegated) {
					t.Fatalf("length %d factor %v in-place[%d] = %#x, want %#x", n, factor, i, math.Float32bits(inPlace[i]), math.Float32bits(wantNegated))
				}
			}
			if scaled[n] != 123 || inPlace[n] != 123 {
				t.Fatalf("length %d overwrote output tail", n)
			}
		}
	}
	if err := ctx.TransformScale(stream, input, output, 0, 1); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.TransformScale(stream, input, output, maxN+2, 1); err == nil {
		t.Fatal("undersized buffers must fail")
	}
	if err := ctx.TransformScale(nil, input, output, 1, 1); err == nil {
		t.Fatal("nil stream must fail")
	}
	host, err := memory.AllocWithTypeAndStream(nil, 4, memory.TypeHost)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := host.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := ctx.TransformScale(stream, input, host, 1, 1); err == nil {
		t.Fatal("host output must fail")
	}
}

func TestNativeThrustGPUTransformMultiply(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func() *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice((maxN+1)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	a, b, out := alloc(), alloc(), alloc()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, n := range []int{1, 255, 256, 257, maxN} {
		left, right, initial := make([]float32, n+1), make([]float32, n+1), make([]float32, n+1)
		for i := 0; i < n; i++ {
			left[i], right[i] = float32(i%7-3), float32(i%5-2)
		}
		initial[n] = 123
		if err := writeMathTypedMemory(a, left); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(b, right); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(out, initial); err != nil {
			t.Fatal(err)
		}
		if err := ctx.TransformMultiply(stream, a, b, out, n); err != nil {
			t.Fatal(err)
		}
		if err := out.Free(); err == nil {
			t.Fatal("queued multiplication must retain output")
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](out, n+1)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < n; i++ {
			if want := left[i] * right[i]; got[i] != want {
				t.Fatalf("length %d output[%d] = %v, want %v", n, i, got[i], want)
			}
		}
		if got[n] != 123 {
			t.Fatalf("length %d overwrote output tail", n)
		}
	}
	left := []float32{float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.NaN()), -3}
	right := []float32{2, 0, 1, -2}
	if err := writeMathTypedMemory(a, left); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(b, right); err != nil {
		t.Fatal(err)
	}
	if err := ctx.TransformMultiply(stream, a, b, a, len(left)); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float32](a, len(left))
	if err != nil || math.Float32bits(got[0]) != 0x80000000 || !math.IsNaN(float64(got[1])) || !math.IsNaN(float64(got[2])) || got[3] != 6 {
		t.Fatalf("in-place special values = %v, error = %v", got, err)
	}
	if err := ctx.TransformMultiply(stream, a, b, out, 0); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.TransformMultiply(stream, a, b, out, maxN+2); err == nil {
		t.Fatal("undersized buffers must fail")
	}
}

func TestNativeThrustGPUSetUnionUint32(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func(n int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(n)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	a, b := alloc(maxN), alloc(maxN)
	out, merged, scratchA, scratchB, count := alloc(2*maxN+1), alloc(2*maxN), alloc(2*maxN), alloc(2*maxN), alloc(2)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	cases := [][2][]uint32{
		{{1, 1, 1, 2}, {1, 2, 2, 2}},
		{{0, 3, 5}, {1, 2, 4, math.MaxUint32}},
		{{4, 4}, {4, 4, 4, 4}},
	}
	random := rand.New(rand.NewSource(42))
	for _, lengths := range [][2]int{{1, 1}, {1, 257}, {255, 257}, {256, 256}, {maxN, 513}} {
		left, right := make([]uint32, lengths[0]), make([]uint32, lengths[1])
		for i := range left {
			left[i] = uint32(random.Intn(19))
		}
		for i := range right {
			right[i] = uint32(random.Intn(19))
		}
		left[len(left)-1], right[len(right)-1] = math.MaxUint32, math.MaxUint32
		sort.Slice(left, func(i, j int) bool { return left[i] < left[j] })
		sort.Slice(right, func(i, j int) bool { return right[i] < right[j] })
		cases = append(cases, [2][]uint32{left, right})
	}
	for _, test := range cases {
		left, right := test[0], test[1]
		n, m := len(left), len(right)
		want := make([]uint32, 0, n+m)
		for i, j := 0, 0; i < n || j < m; {
			switch {
			case j == m || (i < n && left[i] < right[j]):
				want = append(want, left[i])
				i++
			case i == n || right[j] < left[i]:
				want = append(want, right[j])
				j++
			default:
				want = append(want, left[i])
				i++
				j++
			}
		}
		if err := writeMathTypedMemory(a, left); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(b, right); err != nil {
			t.Fatal(err)
		}
		initial := make([]uint32, n+m+1)
		for i := range initial {
			initial[i] = 0xabcdef01
		}
		if err := writeMathTypedMemory(out, initial); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(count, []uint32{0, 0x12345678}); err != nil {
			t.Fatal(err)
		}
		if err := ctx.SetUnionUint32(stream, a, b, out, merged, scratchA, scratchB, count, n, m); err != nil {
			t.Fatal(err)
		}
		if err := b.Free(); err == nil {
			t.Fatal("queued union must retain its inputs")
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[uint32](out, n+m+1)
		if err != nil {
			t.Fatal(err)
		}
		gotCount, err := readMathTypedMemory[uint32](count, 2)
		if err != nil || gotCount[0] != uint32(len(want)) || gotCount[1] != 0x12345678 {
			t.Fatalf("lengths %d,%d: count %v, error %v, want %d", n, m, gotCount, err, len(want))
		}
		for i, value := range want {
			if got[i] != value {
				t.Fatalf("lengths %d,%d: output[%d] = %d, want %d", n, m, i, got[i], value)
			}
		}
		for i := len(want); i < len(got); i++ {
			if got[i] != 0xabcdef01 {
				t.Fatalf("lengths %d,%d: output tail overwritten at %d", n, m, i)
			}
		}
		var wantSymmetric []uint32
		for i, j := 0, 0; i < n || j < m; {
			switch {
			case j == m || (i < n && left[i] < right[j]):
				wantSymmetric = append(wantSymmetric, left[i])
				i++
			case i == n || right[j] < left[i]:
				wantSymmetric = append(wantSymmetric, right[j])
				j++
			default:
				i++
				j++
			}
		}
		if err := writeMathTypedMemory(out, initial); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(count, []uint32{0xffffffff, 0x12345678}); err != nil {
			t.Fatal(err)
		}
		if err := ctx.SetSymmetricDifferenceUint32(stream, a, b, out, merged, scratchA, scratchB, count, n, m); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err = readMathTypedMemory[uint32](out, n+m+1)
		if err != nil {
			t.Fatal(err)
		}
		gotCount, err = readMathTypedMemory[uint32](count, 2)
		if err != nil || gotCount[0] != uint32(len(wantSymmetric)) || gotCount[1] != 0x12345678 {
			t.Fatalf("symmetric lengths %d,%d: count %v, error %v, want %d", n, m, gotCount, err, len(wantSymmetric))
		}
		for i, value := range wantSymmetric {
			if got[i] != value {
				t.Fatalf("symmetric lengths %d,%d: output[%d] = %d, want %d", n, m, i, got[i], value)
			}
		}
		for i := len(wantSymmetric); i < len(got); i++ {
			if got[i] != 0xabcdef01 {
				t.Fatalf("symmetric lengths %d,%d: output tail overwritten at %d", n, m, i)
			}
		}
	}
	if err := ctx.SetUnionUint32(stream, a, a, out, merged, scratchA, scratchB, count, maxN, maxN); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	gotCount, err := readMathTypedMemory[uint32](count, 1)
	if err != nil || gotCount[0] != maxN {
		t.Fatalf("self union count = %v, error = %v", gotCount, err)
	}
	if err := ctx.SetSymmetricDifferenceUint32(stream, a, a, out, merged, scratchA, scratchB, count, maxN, maxN); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	gotCount, err = readMathTypedMemory[uint32](count, 1)
	if err != nil || gotCount[0] != 0 {
		t.Fatalf("self symmetric difference count = %v, error = %v", gotCount, err)
	}
	if err := ctx.SetUnionUint32(stream, a, b, a, merged, scratchA, scratchB, count, 3, 3); err == nil {
		t.Fatal("output cannot alias an input")
	}
	if err := ctx.SetUnionUint32(stream, a, b, out, merged, scratchA, scratchA, count, 3, 3); err == nil {
		t.Fatal("scratch buffers must be distinct")
	}
	if err := ctx.SetUnionUint32(stream, a, b, out, merged, scratchA, scratchB, count, 0, 1); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.SetUnionUint32(stream, a, b, out, merged, scratchA, scratchB, count, maxN, maxN+1); err == nil {
		t.Fatal("undersized input must fail")
	}
}

func TestNativeThrustGPUTransformSAXPY(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func() *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice((maxN+1)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	x, y := alloc(), alloc()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, n := range []int{1, 255, 256, 257, maxN} {
		xValues, yValues := make([]float32, n+1), make([]float32, n+1)
		for i := 0; i < n; i++ {
			xValues[i], yValues[i] = float32(i%7-3), float32(i%5-2)
		}
		xValues[n], yValues[n] = 123, 456
		if err := writeMathTypedMemory(x, xValues); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(y, yValues); err != nil {
			t.Fatal(err)
		}
		if err := ctx.TransformSAXPY(stream, 2, x, y, n); err != nil {
			t.Fatal(err)
		}
		if err := y.Free(); err == nil {
			t.Fatal("queued transform must retain output")
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](y, n+1)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < n; i++ {
			if want := 2*xValues[i] + yValues[i]; got[i] != want {
				t.Fatalf("length %d result[%d] = %v, want %v", n, i, got[i], want)
			}
		}
		if got[n] != yValues[n] {
			t.Fatalf("length %d overwrote output tail", n)
		}
	}
	if err := writeMathTypedMemory(x, []float32{1, -2, 3}); err != nil {
		t.Fatal(err)
	}
	if err := ctx.TransformSAXPY(stream, 2, x, x, 3); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float32](x, 3)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{3, -6, 9} {
		if got[i] != want {
			t.Fatalf("in-place result[%d] = %v, want %v", i, got[i], want)
		}
	}
	alpha := math.Float32frombits(0x3f800001)
	operand := math.Float32frombits(0x3f800001)
	addend := math.Float32frombits(0xbf800002)
	if err := writeMathTypedMemory(x, []float32{operand}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(y, []float32{addend}); err != nil {
		t.Fatal(err)
	}
	if err := ctx.TransformSAXPY(stream, alpha, x, y, 1); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err = readMathTypedMemory[float32](y, 1)
	if err != nil {
		t.Fatal(err)
	}
	if want := float32(math.FMA(float64(alpha), float64(operand), float64(addend))); got[0] != want {
		t.Fatalf("fused result = %v, want %v", got[0], want)
	}
	if err := ctx.TransformSAXPY(stream, 1, x, y, 0); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.TransformSAXPY(stream, 1, x, y, maxN+2); err == nil {
		t.Fatal("undersized buffers must fail")
	}
}

func TestNativeThrustGPUSort(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	const scratchN = 2048
	alloc := func(count int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(count)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, scratch := alloc(maxN+1), alloc(maxN+1), alloc(scratchN+1)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	special := []uint32{
		0x00000000, 0x80000000, 0x7f800000, 0xff800000,
		0x7f800001, 0x7fc00000, 0x7fffffff, 0xff800001, 0xffc00000, 0xffffffff,
		0x00000001, 0x80000001,
	}
	scratchInitial := make([]float32, scratchN+1)
	scratchInitial[scratchN] = 123
	if err := writeMathFloat32Memory(scratch, scratchInitial); err != nil {
		t.Fatal(err)
	}
	random := rand.New(rand.NewSource(42))
	less := func(a, b float32) bool {
		aNaN, bNaN := math.IsNaN(float64(a)), math.IsNaN(float64(b))
		if aNaN != bNaN {
			return !aNaN
		}
		if aNaN {
			ab, bb := math.Float32bits(a), math.Float32bits(b)
			if ab>>31 != bb>>31 {
				return ab>>31 < bb>>31
			}
			return ab&0x7fffff < bb&0x7fffff
		}
		if a == 0 && b == 0 {
			return math.Float32bits(a)>>31 > math.Float32bits(b)>>31
		}
		return a < b
	}
	for _, n := range []int{1, 2, 3, 7, 255, 256, 257, maxN} {
		values := make([]float32, n)
		for i := range values {
			if i < len(special) {
				values[i] = math.Float32frombits(special[i])
			} else if i%2 == 0 {
				values[i] = float32((i*37)%109 - 54)
			} else {
				values[i] = math.Float32frombits(random.Uint32())
			}
		}
		want := append([]float32(nil), values...)
		sort.Slice(want, func(i, j int) bool { return less(want[i], want[j]) })
		initial := make([]float32, n+1)
		initial[n] = 77
		if err := writeMathFloat32Memory(input, values); err != nil {
			t.Fatal(err)
		}
		if err := writeMathFloat32Memory(output, initial); err != nil {
			t.Fatal(err)
		}
		if err := ctx.Sort(stream, input, output, scratch, n); err != nil {
			t.Fatalf("sort length %d: %v", n, err)
		}
		if err := scratch.Free(); err == nil {
			t.Fatal("queued sort must retain scratch")
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathFloat32Memory(output, n+1)
		if err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("sort length %d result[%d] = %#08x, want %#08x", n, i, math.Float32bits(got[i]), math.Float32bits(want[i]))
			}
		}
		if got[n] != 77 {
			t.Fatalf("sort length %d overwrote output tail", n)
		}
	}
	scratchValues, err := readMathFloat32Memory(scratch, scratchN+1)
	if err != nil || scratchValues[scratchN] != 123 {
		t.Fatalf("sort overwrote scratch tail: %v", err)
	}
	if err := writeMathFloat32Memory(input, []float32{3, -1, 2}); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Sort(stream, input, input, scratch, 3); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathFloat32Memory(input, 3)
	if err != nil || len(got) != 3 || got[0] != -1 || got[1] != 2 || got[2] != 3 {
		t.Fatalf("in-place sort = %v, error = %v", got, err)
	}
	if err := ctx.Sort(stream, input, output, output, 3); err == nil {
		t.Fatal("aliased scratch must fail")
	}
	if err := ctx.Sort(stream, input, output, input, maxN); err == nil {
		t.Fatal("undersized scratch must fail")
	}
	if err := ctx.Sort(stream, input, output, scratch, 0); err == nil {
		t.Fatal("zero length must fail")
	}
}

func TestNativeThrustGPUFlagScanBoundaries(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1024*1024 + 1
	alloc := func(n int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(n)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, scratchA, scratchB, count := alloc(maxN), alloc(maxN+1), alloc(maxN), alloc(maxN), alloc(1)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	values := make([]float32, maxN)
	for i := range values {
		if i%7 == 0 {
			values[i] = math.Float32frombits(uint32(i%2) << 31)
		} else {
			values[i] = float32(i + 1)
		}
	}
	if err := writeMathTypedMemory(input, values); err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{1023, 1024, 1025, 2048, 2049, 65537, 1024 * 1024, maxN} {
		t.Run(strconv.Itoa(n), func(t *testing.T) {
			if err := ctx.PartitionEqual(stream, input, output, scratchA, scratchB, count, n, 0); err != nil {
				t.Fatal(err)
			}
			if err := scratchA.Free(); err == nil {
				t.Fatal("queued partition must retain scratch")
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatal(err)
			}
			result, err := readMathTypedMemory[float32](output, n)
			if err != nil {
				t.Fatal(err)
			}
			gotCount, err := readMathTypedMemory[uint32](count, 1)
			if err != nil {
				t.Fatal(err)
			}
			wantCount := (n + 6) / 7
			if gotCount[0] != uint32(wantCount) {
				t.Fatalf("count = %d, want %d", gotCount[0], wantCount)
			}
			matching, other := 0, wantCount
			for i, value := range values[:n] {
				pos := other
				if i%7 == 0 {
					pos = matching
					matching++
				} else {
					other++
				}
				if math.Float32bits(result[pos]) != math.Float32bits(value) {
					t.Fatalf("position %d = %#x, want %#x", pos, math.Float32bits(result[pos]), math.Float32bits(value))
				}
			}
		})
	}
}

func TestNativeThrustGPUSelectionAndPartition(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}

	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func(count int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(count)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, scratchA, scratchB, count := alloc(maxN), alloc(maxN+1), alloc(maxN+1), alloc(maxN+1), alloc(2)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	values := make([]float32, maxN)
	for i := range values {
		values[i] = float32(i%5 - 2)
	}
	values[0] = math.Float32frombits(0x80000000)
	values[1] = math.Float32frombits(1)
	values[2] = math.Float32frombits(0x80000001)
	values[3] = math.Float32frombits(0x7fc00001)
	if err := writeMathFloat32Memory(input, values); err != nil {
		t.Fatal(err)
	}
	scratchInitial := make([]uint32, maxN+1)
	scratchInitial[maxN] = 0x12345678
	for _, buffer := range []*memory.Memory{scratchA, scratchB} {
		if err := writeMathTypedMemory(buffer, scratchInitial); err != nil {
			t.Fatal(err)
		}
	}
	for _, n := range []int{1, 2, 3, 255, 256, 257, maxN} {
		for _, target := range []float32{0, values[1], values[2], values[3], 2, 99} {
			matches, others := []float32{}, []float32{}
			for _, value := range values[:n] {
				if value == target {
					matches = append(matches, value)
				} else {
					others = append(others, value)
				}
			}
			for _, partition := range []bool{false, true} {
				initial := make([]float32, n+1)
				for i := range initial {
					initial[i] = 12345
				}
				if err := writeMathFloat32Memory(output, initial); err != nil {
					t.Fatal(err)
				}
				if err := writeMathTypedMemory(count, []uint32{0, 0x12345678}); err != nil {
					t.Fatal(err)
				}
				if partition {
					err = ctx.PartitionEqual(stream, input, output, scratchA, scratchB, count, n, target)
				} else {
					err = ctx.SelectEqual(stream, input, output, scratchA, scratchB, count, n, target)
				}
				if err != nil {
					t.Fatalf("length %d partition %v: %v", n, partition, err)
				}
				if err := count.Free(); err == nil {
					t.Fatal("queued operation must retain its count buffer")
				}
				if err := stream.Synchronize(); err != nil {
					t.Fatal(err)
				}
				got, err := readMathFloat32Memory(output, n+1)
				if err != nil {
					t.Fatal(err)
				}
				gotCount, err := readMathTypedMemory[uint32](count, 2)
				if err != nil {
					t.Fatal(err)
				}
				if gotCount[0] != uint32(len(matches)) || gotCount[1] != 0x12345678 {
					t.Fatalf("length %d partition %v: count %v, want %d", n, partition, gotCount, len(matches))
				}
				want := append([]float32(nil), matches...)
				if partition {
					want = append(want, others...)
				}
				for i, value := range want {
					if math.Float32bits(got[i]) != math.Float32bits(value) {
						t.Fatalf("length %d target %v partition %v result[%d] = %#x, want %#x", n, target, partition, i, math.Float32bits(got[i]), math.Float32bits(value))
					}
				}
				for i := len(want); i < len(got); i++ {
					if got[i] != 12345 {
						t.Fatalf("length %d partition %v overwrote output tail at %d", n, partition, i)
					}
				}
			}
		}
	}
	for _, buffer := range []*memory.Memory{scratchA, scratchB} {
		got, err := readMathTypedMemory[uint32](buffer, maxN+1)
		if err != nil || got[maxN] != 0x12345678 {
			t.Fatalf("scratch tail overwritten: %v", err)
		}
	}
	all := make([]float32, 257)
	for i := range all {
		all[i] = 2
	}
	if err := writeMathFloat32Memory(input, all); err != nil {
		t.Fatal(err)
	}
	if err := ctx.PartitionEqual(stream, input, output, scratchA, scratchB, count, len(all), 2); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	allCount, err := readMathTypedMemory[uint32](count, 1)
	if err != nil || allCount[0] != uint32(len(all)) {
		t.Fatalf("all-matching partition count = %v, error = %v", allCount, err)
	}
	allOutput, err := readMathFloat32Memory(output, len(all))
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range allOutput {
		if value != 2 {
			t.Fatalf("all-matching partition output[%d] = %v", i, value)
		}
	}
	if err := ctx.SelectEqual(stream, input, input, scratchA, scratchB, count, 3, 0); err == nil {
		t.Fatal("selection must reject aliased input and output")
	}
	if err := ctx.PartitionEqual(stream, input, output, scratchA, scratchA, count, 3, 0); err == nil {
		t.Fatal("partition must reject aliased scratch")
	}
	if err := ctx.SelectEqual(stream, input, output, scratchA, scratchB, scratchA, 3, 0); err == nil {
		t.Fatal("selection must reject aliased count")
	}
	if err := ctx.SelectEqual(stream, input, output, scratchA, scratchB, count, maxN+1, 0); err == nil {
		t.Fatal("selection must reject undersized input")
	}
	if err := ctx.PartitionEqual(stream, input, output, scratchA, scratchB, count, 0, 0); err == nil {
		t.Fatal("partition must reject zero length")
	}
}

func TestNativeThrustGPUFloat64SelectionAndPartition(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 257
	alloc := func(size int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output := alloc(maxN*8), alloc((maxN+1)*8)
	scratchA, scratchB := alloc(maxN*4), alloc(maxN*4)
	count := alloc(8)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	values := make([]float64, maxN)
	for i := range values {
		values[i] = float64(i%5 - 2)
	}
	values[0] = math.Copysign(0, -1)
	values[1] = 0
	values[2] = math.SmallestNonzeroFloat64
	values[3] = math.Float64frombits(0xfff8000000001234)
	for _, n := range []int{1, 2, 3, 255, 256, maxN} {
		for _, target := range []float64{0, values[2], values[3], 2, 99} {
			matches, others := []float64{}, []float64{}
			for _, value := range values[:n] {
				if value == target {
					matches = append(matches, value)
				} else {
					others = append(others, value)
				}
			}
			for _, partition := range []bool{false, true} {
				initial := make([]float64, n+1)
				for i := range initial {
					initial[i] = 12345
				}
				if err := writeMathTypedMemory(input, values[:n]); err != nil {
					t.Fatal(err)
				}
				if err := writeMathTypedMemory(output, initial); err != nil {
					t.Fatal(err)
				}
				if err := writeMathTypedMemory(count, []uint32{0, 0x12345678}); err != nil {
					t.Fatal(err)
				}
				if partition {
					err = ctx.PartitionEqualFloat64(stream, input, output, scratchA, scratchB, count, n, target)
				} else {
					err = ctx.SelectEqualFloat64(stream, input, output, scratchA, scratchB, count, n, target)
				}
				if err != nil {
					t.Fatalf("length %d partition %v: %v", n, partition, err)
				}
				if n == 1 && target == 0 && !partition {
					if err := input.Free(); err == nil {
						t.Fatal("queued selection must retain its input")
					}
				}
				if err := stream.Synchronize(); err != nil {
					t.Fatal(err)
				}
				got, err := readMathTypedMemory[float64](output, n+1)
				if err != nil {
					t.Fatal(err)
				}
				gotCount, err := readMathTypedMemory[uint32](count, 2)
				if err != nil {
					t.Fatal(err)
				}
				if gotCount[0] != uint32(len(matches)) || gotCount[1] != 0x12345678 {
					t.Fatalf("length %d partition %v: count %v, want %d", n, partition, gotCount, len(matches))
				}
				want := append([]float64(nil), matches...)
				if partition {
					want = append(want, others...)
				}
				for i, value := range want {
					if math.Float64bits(got[i]) != math.Float64bits(value) {
						t.Fatalf("length %d target %v partition %v result[%d] = %#x, want %#x", n, target, partition, i, math.Float64bits(got[i]), math.Float64bits(value))
					}
				}
				if got[n] != 12345 {
					t.Fatalf("length %d partition %v overwrote output tail", n, partition)
				}
			}
		}
	}
	if err := ctx.SelectEqualFloat64(stream, input, input, scratchA, scratchB, count, 3, 0); err == nil {
		t.Fatal("selection must reject aliased input and output")
	}
	if err := ctx.PartitionEqualFloat64(stream, input, output, scratchA, scratchA, count, 3, 0); err == nil {
		t.Fatal("partition must reject aliased scratch")
	}
	if err := ctx.SelectEqualFloat64(stream, input, output, scratchA, scratchB, count, 0, 0); err == nil {
		t.Fatal("selection must reject zero length")
	}
	short := alloc(4)
	if err := ctx.PartitionEqualFloat64(stream, input, output, short, scratchB, count, 3, 0); err == nil {
		t.Fatal("partition must reject undersized scratch")
	}
}

func TestNativeThrustGPUUniqueFloat64(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 2049
	alloc := func(size int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output := alloc(maxN*8), alloc((maxN+1)*8)
	scratchA, scratchB := alloc(maxN*4), alloc(maxN*4)
	count := alloc(8)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	values := make([]float64, maxN)
	for i := range values {
		values[i] = float64((i / 3) % 7)
	}
	values[0] = math.Copysign(0, -1)
	values[1] = 0
	values[2] = math.Float64frombits(0x7ff8000000001234)
	values[3] = math.Float64frombits(0x7ff8000000001234)
	values[4], values[5] = 2, 2
	for _, n := range []int{1, 2, 3, 4, 255, 256, 1023, 1024, 1025, maxN} {
		if err := writeMathTypedMemory(input, values[:n]); err != nil {
			t.Fatal(err)
		}
		initialOutput := make([]float64, n+1)
		for i := range initialOutput {
			initialOutput[i] = 12345
		}
		if err := writeMathTypedMemory(output, initialOutput); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(count, []uint32{0, 0xdeadbeef}); err != nil {
			t.Fatal(err)
		}
		if err := ctx.UniqueFloat64(stream, input, output, scratchA, scratchB, count, n); err != nil {
			t.Fatalf("length %d: %v", n, err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float64](output, n+1)
		if err != nil {
			t.Fatal(err)
		}
		gotCount, err := readMathTypedMemory[uint32](count, 2)
		if err != nil {
			t.Fatal(err)
		}
		want := make([]float64, 0, n)
		for i, value := range values[:n] {
			if i == 0 || value != values[i-1] {
				want = append(want, value)
			}
		}
		if gotCount[0] != uint32(len(want)) || gotCount[1] != 0xdeadbeef {
			t.Fatalf("length %d count = %v, want %d and preserved sentinel", n, gotCount, len(want))
		}
		for i, value := range want {
			if math.Float64bits(got[i]) != math.Float64bits(value) {
				t.Fatalf("length %d result[%d] = %#x, want %#x", n, i, math.Float64bits(got[i]), math.Float64bits(value))
			}
		}
		if got[n] != 12345 {
			t.Fatalf("length %d overwrote output tail", n)
		}
	}
	if err := ctx.UniqueFloat64(stream, input, input, scratchA, scratchB, count, 3); err == nil {
		t.Fatal("unique must reject aliased input and output")
	}
	if err := ctx.UniqueFloat64(stream, input, output, scratchA, scratchA, count, 3); err == nil {
		t.Fatal("unique must reject aliased scratch")
	}
	if err := ctx.UniqueFloat64(stream, input, output, scratchA, scratchB, count, 0); err == nil {
		t.Fatal("unique must reject zero length")
	}
	short := alloc(4)
	if err := ctx.UniqueFloat64(stream, input, output, short, scratchB, count, 3); err == nil {
		t.Fatal("unique must reject undersized scratch")
	}
}

func TestNativeThrustGPUUniqueFloat32(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	alloc := func(size int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output := alloc(6*4), alloc(7*4)
	scratchA, scratchB := alloc(6*4), alloc(6*4)
	count := alloc(8)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	values := []float32{
		math.Float32frombits(0x80000000),
		0,
		math.Float32frombits(0x7fc01234),
		math.Float32frombits(0x7fc01234),
		1,
		1,
	}
	if err := writeMathTypedMemory(input, values); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(output, []float32{99, 99, 99, 99, 99, 99, 99}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(count, []uint32{0, 0xdeadbeef}); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Unique(stream, input, output, scratchA, scratchB, count, len(values)); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float32](output, 7)
	if err != nil {
		t.Fatal(err)
	}
	gotCount, err := readMathTypedMemory[uint32](count, 2)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{values[0], values[2], values[3], 1}
	if gotCount[0] != uint32(len(want)) || gotCount[1] != 0xdeadbeef {
		t.Fatalf("count = %v, want %d and preserved sentinel", gotCount, len(want))
	}
	for i, value := range want {
		if math.Float32bits(got[i]) != math.Float32bits(value) {
			t.Fatalf("result[%d] = %#x, want %#x", i, math.Float32bits(got[i]), math.Float32bits(value))
		}
	}
	if got[len(want)] != 99 {
		t.Fatal("unique overwrote output tail")
	}
}

func TestThrustStrictUniqueUsesNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	data, err := memory.AllocDeviceOnlyOnDevice(7*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := data.Free(); err != nil {
			t.Error(err)
		}
	}()
	values := []float32{1, 1, 2, 2, math.Float32frombits(0x7fc01234), math.Float32frombits(0x7fc01234), 3}
	if err := writeMathTypedMemory(data, values); err != nil {
		t.Fatal(err)
	}
	count, err := ctx.Unique(data, len(values), PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if count != 5 {
		t.Fatalf("strict unique count = %d, want 5", count)
	}
	got, err := readMathTypedMemory[float32](data, count)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1, 2, values[4], values[5], 3}
	for i, value := range want {
		if math.Float32bits(got[i]) != math.Float32bits(value) {
			t.Fatalf("strict unique[%d] = %#x, want %#x", i, math.Float32bits(got[i]), math.Float32bits(value))
		}
	}
	host, err := memory.AllocWithTypeAndStream(nil, 7*4, memory.TypeHost)
	if err != nil {
		t.Fatal(err)
	}
	defer host.Free()
	if _, err := ctx.Unique(host, len(values), PolicyCudaStrict); err == nil {
		t.Fatal("strict unique accepted host memory")
	}
}

func TestThrustStrictFindAndCountUseNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	data, err := memory.AllocDeviceOnlyOnDevice(5*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := data.Free(); err != nil {
			t.Error(err)
		}
	}()
	values := []float32{2, 1, 2, 3, 2}
	if err := writeMathTypedMemory(data, values); err != nil {
		t.Fatal(err)
	}
	first, err := ctx.Find(data, len(values), 2, PolicyCudaStrict)
	if err != nil || first != 0 {
		t.Fatalf("strict find = %d, error = %v, want index 0", first, err)
	}
	matches, err := ctx.Count(data, len(values), 2, PolicyCudaStrict)
	if err != nil || matches != 3 {
		t.Fatalf("strict count = %d, error = %v, want 3", matches, err)
	}
	missing, err := ctx.Find(data, len(values), 99, PolicyCudaStrict)
	if err != nil || missing != -1 {
		t.Fatalf("strict missing find = %d, error = %v, want -1", missing, err)
	}
}

func TestThrustStrictFillAndGenerateUseNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	const n = 5
	data, err := memory.AllocDeviceOnlyOnDevice(n*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := data.Free(); err != nil {
			t.Error(err)
		}
	}()
	check := func(want []float32) {
		t.Helper()
		got, err := readMathTypedMemory[float32](data, n)
		if err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("result[%d] = %#x, want %#x", i, math.Float32bits(got[i]), math.Float32bits(want[i]))
			}
		}
	}
	negativeZero := math.Float32frombits(0x80000000)
	if err := ctx.Fill(data, n, negativeZero, PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	check([]float32{negativeZero, negativeZero, negativeZero, negativeZero, negativeZero})
	nan := math.Float32frombits(0x7fc01234)
	if err := ctx.Fill(data, n, nan, PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	check([]float32{nan, nan, nan, nan, nan})
	if err := ctx.Generate(data, n, "ones", PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	check([]float32{1, 1, 1, 1, 1})
	if err := ctx.Generate(data, n, "sequence", PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	check([]float32{0, 1, 2, 3, 4})
	if err := ctx.Generate(data, n, "zeros", PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	check([]float32{0, 0, 0, 0, 0})
	if err := ctx.Generate(data, n, "unsupported", PolicyCudaStrict); !errors.Is(err, errThrustUnsupported) {
		t.Fatalf("unsupported generator error = %v", err)
	}
}

func TestThrustStrictBinaryTransformsUseNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	a, err := memory.AllocDeviceOnlyOnDevice(3*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := a.Free(); err != nil {
			t.Error(err)
		}
	}()
	b, err := memory.AllocDeviceOnlyOnDevice(3*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := b.Free(); err != nil {
			t.Error(err)
		}
	}()
	output, err := memory.AllocDeviceOnlyOnDevice(3*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := output.Free(); err != nil {
			t.Error(err)
		}
	}()
	left, right := []float32{6, 8, 15}, []float32{2, 4, 3}
	if err := writeMathTypedMemory(a, left); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(b, right); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		op   string
		want []float32
	}{
		{"add", []float32{8, 12, 18}},
		{"sub", []float32{4, 4, 12}},
		{"mul", []float32{12, 32, 45}},
		{"div", []float32{3, 2, 5}},
	} {
		if err := ctx.TransformBinary(a, b, output, len(left), test.op, PolicyCudaStrict); err != nil {
			t.Fatalf("%s: %v", test.op, err)
		}
		got, err := readMathTypedMemory[float32](output, len(test.want))
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range test.want {
			if got[i] != value {
				t.Fatalf("%s result[%d] = %v, want %v", test.op, i, got[i], value)
			}
		}
	}
	if err := ctx.TransformBinary(a, b, output, len(left), "max", PolicyCudaStrict); !errors.Is(err, errThrustUnsupported) {
		t.Fatalf("unsupported strict transform error = %v", err)
	}
}

func TestThrustStrictUnaryTransformsUseNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	input, err := memory.AllocDeviceOnlyOnDevice(3*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	}()
	output, err := memory.AllocDeviceOnlyOnDevice(3*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := output.Free(); err != nil {
			t.Error(err)
		}
	}()
	values := []float32{-2, 0.5, 3}
	if err := writeMathTypedMemory(input, values); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		op   string
		want []float32
	}{
		{"identity", values},
		{"negate", []float32{2, -0.5, -3}},
		{"square", []float32{4, 0.25, 9}},
		{"abs", []float32{2, 0.5, 3}},
		{"index", []float32{0, 1, 2}},
	} {
		if err := ctx.Transform(input, output, len(values), test.op, PolicyCudaStrict); err != nil {
			t.Fatalf("%s: %v", test.op, err)
		}
		got, err := readMathTypedMemory[float32](output, len(test.want))
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range test.want {
			if got[i] != value {
				t.Fatalf("%s result[%d] = %v, want %v", test.op, i, got[i], value)
			}
		}
	}
	if err := ctx.Transform(input, output, len(values), "sin", PolicyCudaStrict); !errors.Is(err, errThrustUnsupported) {
		t.Fatalf("unsupported strict unary transform error = %v", err)
	}
}

func TestThrustStrictSortUsesNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	data, err := memory.AllocDeviceOnlyOnDevice(4*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := data.Free(); err != nil {
			t.Error(err)
		}
	}()
	if err := writeMathTypedMemory(data, []float32{3, 1, 4, 2}); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Sort(data, 4, PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float32](data, 4)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{1, 2, 3, 4} {
		if got[i] != want {
			t.Fatalf("strict sort[%d] = %v, want %v", i, got[i], want)
		}
	}
}

func TestThrustStrictSortByKeyUsesNativeStableDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	keys, err := memory.AllocDeviceOnlyOnDevice(6*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := keys.Free(); err != nil {
			t.Error(err)
		}
	}()
	values, err := memory.AllocDeviceOnlyOnDevice(6*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := values.Free(); err != nil {
			t.Error(err)
		}
	}()
	inputKeys := []float32{2, 1, 1, 0, math.Float32frombits(0x80000000), 2}
	inputValues := []float32{20, 10, 11, 30, 31, 21}
	if err := writeMathTypedMemory(keys, inputKeys); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(values, inputValues); err != nil {
		t.Fatal(err)
	}
	if err := ctx.SortByKey(keys, values, len(inputKeys), PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	gotKeys, err := readMathTypedMemory[float32](keys, len(inputKeys))
	if err != nil {
		t.Fatal(err)
	}
	gotValues, err := readMathTypedMemory[float32](values, len(inputValues))
	if err != nil {
		t.Fatal(err)
	}
	wantKeys := []float32{0, math.Float32frombits(0x80000000), 1, 1, 2, 2}
	wantValues := []float32{30, 31, 10, 11, 20, 21}
	for i := range wantKeys {
		if math.Float32bits(gotKeys[i]) != math.Float32bits(wantKeys[i]) {
			t.Fatalf("strict sort-by-key key[%d] = %08x, want %08x", i, math.Float32bits(gotKeys[i]), math.Float32bits(wantKeys[i]))
		}
		if gotValues[i] != wantValues[i] {
			t.Fatalf("strict sort-by-key value[%d] = %v, want %v", i, gotValues[i], wantValues[i])
		}
	}

	const largeN = 2050
	type keyValue struct {
		key   float32
		value float32
	}
	largeKeys := make([]float32, largeN)
	largeValues := make([]float32, largeN)
	expected := make([]keyValue, largeN)
	for i := range largeKeys {
		key := float32((i*37)%23 - 11)
		value := float32(i)
		largeKeys[i] = key
		largeValues[i] = value
		expected[i] = keyValue{key: key, value: value}
	}
	sort.SliceStable(expected, func(i, j int) bool { return expected[i].key < expected[j].key })
	largeKeysBuffer, err := memory.AllocDeviceOnlyOnDevice(largeN*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := largeKeysBuffer.Free(); err != nil {
			t.Error(err)
		}
	}()
	largeValuesBuffer, err := memory.AllocDeviceOnlyOnDevice(largeN*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := largeValuesBuffer.Free(); err != nil {
			t.Error(err)
		}
	}()
	if err := writeMathTypedMemory(largeKeysBuffer, largeKeys); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(largeValuesBuffer, largeValues); err != nil {
		t.Fatal(err)
	}
	if err := ctx.SortByKey(largeKeysBuffer, largeValuesBuffer, largeN, PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	sortedKeys, err := readMathTypedMemory[float32](largeKeysBuffer, largeN)
	if err != nil {
		t.Fatal(err)
	}
	sortedValues, err := readMathTypedMemory[float32](largeValuesBuffer, largeN)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range expected {
		if math.Float32bits(sortedKeys[i]) != math.Float32bits(want.key) || sortedValues[i] != want.value {
			t.Fatalf("multi-block sort-by-key pair[%d] = (%v, %v), want (%v, %v)", i, sortedKeys[i], sortedValues[i], want.key, want.value)
		}
	}
}

func TestThrustStrictNativeAlgorithmsRunConcurrently(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	sortContext, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !sortContext.native {
		t.Fatal("expected native sort context")
	}
	defer func() {
		if err := sortContext.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	intersectionContext, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !intersectionContext.native {
		t.Fatal("expected native intersection context")
	}
	defer func() {
		if err := intersectionContext.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	alloc := func(count int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(count)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	keys := alloc(6)
	values := alloc(6)
	left := alloc(8)
	right := alloc(8)
	intersectionOutput := alloc(8)
	if err := writeMathTypedMemory(keys, []float32{2, 1, 1, 0, math.Float32frombits(0x80000000), 2}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(values, []float32{20, 10, 11, 30, 31, 21}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(left, []float32{-3, math.Float32frombits(0x80000000), 0, 1, 1, 2, 4, 4}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(right, []float32{math.Float32frombits(0x80000000), 0, 1, 1, 1, 3, 4, 4}); err != nil {
		t.Fatal(err)
	}
	var wait sync.WaitGroup
	errs := make(chan error, 2)
	wait.Add(2)
	go func() {
		defer wait.Done()
		errs <- sortContext.SortByKey(keys, values, 6, PolicyCudaStrict)
	}()
	go func() {
		defer wait.Done()
		count, err := intersectionContext.SetIntersection(left, right, intersectionOutput, 8, 8, PolicyCudaStrict)
		if err == nil && count != 3 {
			t.Errorf("concurrent set-intersection count = %d, want 3", count)
		}
		errs <- err
	}()
	wait.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	gotKeys, err := readMathTypedMemory[float32](keys, 6)
	if err != nil {
		t.Fatal(err)
	}
	gotValues, err := readMathTypedMemory[float32](values, 6)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{0, math.Float32frombits(0x80000000), 1, 1, 2, 2} {
		if math.Float32bits(gotKeys[i]) != math.Float32bits(want) {
			t.Fatalf("concurrent sort key[%d] = %08x, want %08x", i, math.Float32bits(gotKeys[i]), math.Float32bits(want))
		}
	}
	for i, want := range []float32{30, 31, 10, 11, 20, 21} {
		if gotValues[i] != want {
			t.Fatalf("concurrent sort value[%d] = %v, want %v", i, gotValues[i], want)
		}
	}
	gotIntersection, err := readMathFloat32Memory(intersectionOutput, 3)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{math.Float32frombits(0x80000000), 1, 4} {
		if math.Float32bits(gotIntersection[i]) != math.Float32bits(want) {
			t.Fatalf("concurrent intersection[%d] = %08x, want %08x", i, math.Float32bits(gotIntersection[i]), math.Float32bits(want))
		}
	}
}

func TestThrustStrictScansUseNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	data, err := memory.AllocDeviceOnlyOnDevice(5*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := data.Free(); err != nil {
			t.Error(err)
		}
	}()
	input := []float32{1, 2, 3, 4, 5}
	if err := writeMathTypedMemory(data, input); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Scan(data, data, len(input), PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float32](data, len(input))
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{1, 3, 6, 10, 15} {
		if got[i] != want {
			t.Fatalf("strict inclusive scan[%d] = %v, want %v", i, got[i], want)
		}
	}
	if err := writeMathTypedMemory(data, input); err != nil {
		t.Fatal(err)
	}
	if err := ctx.ExclusiveScan(data, data, len(input), 0, PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	got, err = readMathTypedMemory[float32](data, len(input))
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{0, 1, 3, 6, 10} {
		if got[i] != want {
			t.Fatalf("strict exclusive scan[%d] = %v, want %v", i, got[i], want)
		}
	}
	if err := writeMathTypedMemory(data, input); err != nil {
		t.Fatal(err)
	}
	if err := ctx.ExclusiveScan(data, data, len(input), 7, PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	got, err = readMathTypedMemory[float32](data, len(input))
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{7, 8, 10, 13, 17} {
		if got[i] != want {
			t.Fatalf("strict seeded exclusive scan[%d] = %v, want %v", i, got[i], want)
		}
	}
	negativeZero := math.Float32frombits(0x80000000)
	if err := writeMathTypedMemory(data, input); err != nil {
		t.Fatal(err)
	}
	if err := ctx.ExclusiveScan(data, data, len(input), negativeZero, PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	got, err = readMathTypedMemory[float32](data, len(input))
	if err != nil {
		t.Fatal(err)
	}
	if math.Float32bits(got[0]) != math.Float32bits(negativeZero) {
		t.Fatalf("strict exclusive scan first value = %08x, want negative zero", math.Float32bits(got[0]))
	}
	for i, want := range []float32{0, 1, 3, 6, 10} {
		if i > 0 && got[i] != want {
			t.Fatalf("strict negative-zero exclusive scan[%d] = %v, want %v", i, got[i], want)
		}
	}

	const largeN = 2050
	large, err := memory.AllocDeviceOnlyOnDevice(int64(largeN)*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := large.Free(); err != nil {
			t.Error(err)
		}
	}()
	ones := make([]float32, largeN)
	for i := range ones {
		ones[i] = 1
	}
	if err := writeMathTypedMemory(large, ones); err != nil {
		t.Fatal(err)
	}
	if err := ctx.ExclusiveScan(large, large, largeN, 2.5, PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	largeValues, err := readMathTypedMemory[float32](large, largeN)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range largeValues {
		want := float32(2.5) + float32(i)
		if value != want {
			t.Fatalf("strict multi-block exclusive scan[%d] = %v, want %v", i, value, want)
		}
	}
}

func TestThrustStrictReduceUsesNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	data, err := memory.AllocDeviceOnlyOnDevice(4*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := data.Free(); err != nil {
			t.Error(err)
		}
	}()
	if err := writeMathTypedMemory(data, []float32{1, 2, 3, 4}); err != nil {
		t.Fatal(err)
	}
	got, err := ctx.Reduce(data, 4, 5, PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if got != 15 {
		t.Fatalf("strict reduce = %v, want 15", got)
	}
	got, err = ctx.Reduce(data, 0, 7, PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if got != 7 {
		t.Fatalf("strict empty reduce = %v, want 7", got)
	}
}

func TestThrustStrictMinMaxElementUseNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	data, err := memory.AllocDeviceOnlyOnDevice(6*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := data.Free(); err != nil {
			t.Error(err)
		}
	}()
	if err := writeMathTypedMemory(data, []float32{9, -3, 4, 2, 7, -1}); err != nil {
		t.Fatal(err)
	}
	minimum, minIndex, err := ctx.MinElement(data, 6, PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if minimum != -3 || minIndex != 1 {
		t.Fatalf("strict minimum = (%v, %d), want (-3, 1)", minimum, minIndex)
	}
	maximum, maxIndex, err := ctx.MaxElement(data, 6, PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if maximum != 9 || maxIndex != 0 {
		t.Fatalf("strict maximum = (%v, %d), want (9, 0)", maximum, maxIndex)
	}
	if _, _, err := ctx.MinElement(data, 0, PolicyCudaStrict); err == nil {
		t.Fatal("strict min-element accepted an empty input")
	}
}

func TestThrustStrictPredicateAlgorithmsUseNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	const n = 11
	data, err := memory.AllocDeviceOnlyOnDevice(n*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := data.Free(); err != nil {
			t.Error(err)
		}
	}()
	output, err := memory.AllocDeviceOnlyOnDevice(n*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := output.Free(); err != nil {
			t.Error(err)
		}
	}()
	values := []float32{-2, 3, 0, math.Float32frombits(0x80000000), float32(math.NaN()), 4, -1, 2.9, -3.9, float32(math.Inf(1)), float32(math.Inf(-1))}
	writeInput := func() {
		t.Helper()
		if err := writeMathFloat32Memory(data, values); err != nil {
			t.Fatal(err)
		}
	}
	assertBits := func(buffer *memory.Memory, want []float32, count int) {
		t.Helper()
		got, err := readMathFloat32Memory(buffer, count)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want) {
			t.Fatalf("got %d values, want %d", len(got), len(want))
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("value %d = %08x, want %08x", i, math.Float32bits(got[i]), math.Float32bits(want[i]))
			}
		}
	}
	expectedFor := func(predicate string) (matched, remainder []float32) {
		t.Helper()
		for i, value := range values {
			keep, err := evaluateThrustPredicate(predicate, value, i)
			if err != nil {
				t.Fatal(err)
			}
			if keep {
				matched = append(matched, value)
			} else {
				remainder = append(remainder, value)
			}
		}
		return matched, remainder
	}

	writeInput()
	for _, predicate := range []string{"index_even", "even", "odd"} {
		want, _ := expectedFor(predicate)
		count, err := ctx.CopyIf(data, output, n, predicate, PolicyCudaStrict)
		if err != nil {
			t.Fatal(err)
		}
		if count != len(want) {
			t.Fatalf("strict %s copy-if count = %d, want %d", predicate, count, len(want))
		}
		assertBits(output, want, count)
	}

	writeInput()
	wantNonzero, _ := expectedFor("nonzero")
	count, err := ctx.CopyIf(data, data, n, "nonzero", PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if count != len(wantNonzero) {
		t.Fatalf("strict in-place nonzero copy-if count = %d, want %d", count, len(wantNonzero))
	}
	assertBits(data, wantNonzero, count)

	writeInput()
	wantPositive, wantRemainder := expectedFor("positive")
	wantPartitioned := append(append([]float32(nil), wantPositive...), wantRemainder...)
	partition, err := ctx.Partition(data, n, "positive", PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if partition != len(wantPositive) {
		t.Fatalf("strict positive partition index = %d, want %d", partition, len(wantPositive))
	}
	assertBits(data, wantPartitioned, n)

	writeInput()
	if _, err := ctx.Partition(data, n, "unsupported", PolicyCudaStrict); !errors.Is(err, errThrustUnsupported) {
		t.Fatalf("strict unsupported predicate error = %v, want unsupported error", err)
	}
	assertBits(data, values, n)

	const largeN = 2050
	largeData, err := memory.AllocDeviceOnlyOnDevice(largeN*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := largeData.Free(); err != nil {
			t.Error(err)
		}
	}()
	largeValues := make([]float32, largeN)
	wantLargeMatched := make([]float32, 0, largeN/3)
	wantLargeRemainder := make([]float32, 0, largeN-largeN/3)
	for i := range largeValues {
		largeValues[i] = float32(i%3 - 1)
		if largeValues[i] > 0 {
			wantLargeMatched = append(wantLargeMatched, largeValues[i])
		} else {
			wantLargeRemainder = append(wantLargeRemainder, largeValues[i])
		}
	}
	if err := writeMathFloat32Memory(largeData, largeValues); err != nil {
		t.Fatal(err)
	}
	largePartition, err := ctx.Partition(largeData, largeN, "positive", PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if largePartition != len(wantLargeMatched) {
		t.Fatalf("strict multi-block partition index = %d, want %d", largePartition, len(wantLargeMatched))
	}
	wantLarge := append(wantLargeMatched, wantLargeRemainder...)
	assertBits(largeData, wantLarge, largeN)
}

func TestThrustStrictMergeUsesNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	leftValues := []float32{-2, math.Float32frombits(0x80000000), 1, 1, 4}
	rightValues := []float32{-1, 0, 1, 3}
	want := []float32{-2, -1, math.Float32frombits(0x80000000), 0, 1, 1, 1, 3, 4}
	left, err := memory.AllocDeviceOnlyOnDevice(int64(len(want))*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := left.Free(); err != nil {
			t.Error(err)
		}
	}()
	right, err := memory.AllocDeviceOnlyOnDevice(int64(len(rightValues))*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := right.Free(); err != nil {
			t.Error(err)
		}
	}()
	output, err := memory.AllocDeviceOnlyOnDevice(int64(len(want))*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := output.Free(); err != nil {
			t.Error(err)
		}
	}()
	if err := writeMathFloat32Memory(left, leftValues); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(right, rightValues); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Merge(left, right, output, len(leftValues), len(rightValues), PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	assertMerged := func(buffer *memory.Memory) {
		t.Helper()
		got, err := readMathFloat32Memory(buffer, len(want))
		if err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("merged value %d = %08x, want %08x", i, math.Float32bits(got[i]), math.Float32bits(want[i]))
			}
		}
	}
	assertMerged(output)

	if err := ctx.Merge(left, right, left, len(leftValues), len(rightValues), PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	assertMerged(left)

	if err := ctx.Merge(left, right, output, 0, len(rightValues), PolicyCudaStrict); err != nil {
		t.Fatal(err)
	}
	got, err := readMathFloat32Memory(output, len(rightValues))
	if err != nil {
		t.Fatal(err)
	}
	for i := range rightValues {
		if math.Float32bits(got[i]) != math.Float32bits(rightValues[i]) {
			t.Fatalf("empty-left merge[%d] = %08x, want %08x", i, math.Float32bits(got[i]), math.Float32bits(rightValues[i]))
		}
	}
}

func TestThrustStrictSetUnionUsesNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	leftValues := []float32{-2, math.Float32frombits(0x80000000), 1, 1, 4, 4}
	rightValues := []float32{-1, 0, 1, 3, 3}
	want := []float32{-2, -1, math.Float32frombits(0x80000000), 1, 3, 4}
	total := len(leftValues) + len(rightValues)
	left, err := memory.AllocDeviceOnlyOnDevice(int64(total)*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := left.Free(); err != nil {
			t.Error(err)
		}
	}()
	right, err := memory.AllocDeviceOnlyOnDevice(int64(len(rightValues))*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := right.Free(); err != nil {
			t.Error(err)
		}
	}()
	if err := writeMathFloat32Memory(left, leftValues); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(right, rightValues); err != nil {
		t.Fatal(err)
	}
	count, err := ctx.SetUnion(left, right, left, len(leftValues), len(rightValues), PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if count != len(want) {
		t.Fatalf("strict set-union count = %d, want %d", count, len(want))
	}
	got, err := readMathFloat32Memory(left, count)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("set-union value %d = %08x, want %08x", i, math.Float32bits(got[i]), math.Float32bits(want[i]))
		}
	}
}

func TestThrustStrictSetIntersectionUsesNativeDevicePath(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	if !ctx.native {
		t.Fatal("expected native Thrust context")
	}
	defer func() {
		if err := ctx.DestroyContext(); err != nil {
			t.Error(err)
		}
	}()
	leftValues := []float32{-3, math.Float32frombits(0x80000000), 0, 1, 1, 2, 4, 4}
	rightValues := []float32{math.Float32frombits(0x80000000), 0, 1, 1, 1, 3, 4, 4}
	want := []float32{math.Float32frombits(0x80000000), 1, 4}
	left, err := memory.AllocDeviceOnlyOnDevice(int64(len(leftValues))*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := left.Free(); err != nil {
			t.Error(err)
		}
	}()
	right, err := memory.AllocDeviceOnlyOnDevice(int64(len(rightValues))*4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := right.Free(); err != nil {
			t.Error(err)
		}
	}()
	if err := writeMathFloat32Memory(left, leftValues); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(right, rightValues); err != nil {
		t.Fatal(err)
	}
	count, err := ctx.SetIntersection(left, right, left, len(leftValues), len(rightValues), PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if count != len(want) {
		t.Fatalf("strict set-intersection count = %d, want %d", count, len(want))
	}
	got, err := readMathFloat32Memory(left, count)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("set-intersection value %d = %08x, want %08x", i, math.Float32bits(got[i]), math.Float32bits(want[i]))
		}
	}

	const largeN = 2050
	largeLeftValues := make([]float32, largeN)
	for i := range largeLeftValues {
		largeLeftValues[i] = float32(i)
	}
	largeRightValues := make([]float32, (largeN+1)/2)
	for i := range largeRightValues {
		largeRightValues[i] = float32(i * 2)
	}
	allocDeviceValues := func(count int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(count)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	largeLeft := allocDeviceValues(len(largeLeftValues))
	largeRight := allocDeviceValues(len(largeRightValues))
	largeOutput := allocDeviceValues(len(largeRightValues))
	if err := writeMathFloat32Memory(largeLeft, largeLeftValues); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(largeRight, largeRightValues); err != nil {
		t.Fatal(err)
	}
	largeCount, err := ctx.SetIntersection(largeLeft, largeRight, largeOutput, len(largeLeftValues), len(largeRightValues), PolicyCudaStrict)
	if err != nil {
		t.Fatal(err)
	}
	if largeCount != len(largeRightValues) {
		t.Fatalf("multi-block set-intersection count = %d, want %d", largeCount, len(largeRightValues))
	}
	largeGot, err := readMathFloat32Memory(largeOutput, largeCount)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range largeGot {
		if value != float32(i*2) {
			t.Fatalf("multi-block set-intersection[%d] = %v, want %v", i, value, float32(i*2))
		}
	}
}

func TestNativeThrustGPUMatching(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const n = 2050
	alloc := func(count int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(count)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, count, index := alloc(n), alloc(2), alloc(2)
	values := make([]float32, n)
	for i := range values {
		values[i] = float32(i%3 - 1)
	}
	values[0] = math.Float32frombits(0x80000000)
	values[1] = 0
	values[2] = math.Float32frombits(1)
	values[3] = math.Float32frombits(0x80000001)
	values[4] = math.Float32frombits(0x7fc00000)
	values[n-1] = 42
	if err := writeMathFloat32Memory(input, values); err != nil {
		t.Fatal(err)
	}
	for _, buffer := range []*memory.Memory{count, index} {
		if err := writeMathTypedMemory(buffer, []uint32{0, 0x12345678}); err != nil {
			t.Fatal(err)
		}
	}
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	targets := []float32{0, math.Float32frombits(0x80000000), values[2], values[3], values[4], -1, 42, 99}
	for _, length := range []int{1, 2, 3, 255, 256, 257, n} {
		for _, target := range targets {
			var wantCount uint32
			wantIndex := uint32(length)
			for i, value := range values[:length] {
				if value == target {
					wantCount++
					if wantIndex == uint32(length) {
						wantIndex = uint32(i)
					}
				}
			}
			if err := ctx.CountEqual(stream, input, count, length, target); err != nil {
				t.Fatal(err)
			}
			if err := ctx.FindFirst(stream, input, index, length, target); err != nil {
				t.Fatal(err)
			}
			if err := count.Free(); err == nil {
				t.Fatal("queued count must retain its output")
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatal(err)
			}
			gotCount, err := readMathTypedMemory[uint32](count, 2)
			if err != nil {
				t.Fatal(err)
			}
			gotIndex, err := readMathTypedMemory[uint32](index, 2)
			if err != nil {
				t.Fatal(err)
			}
			if gotCount[0] != wantCount || gotIndex[0] != wantIndex || gotCount[1] != 0x12345678 || gotIndex[1] != 0x12345678 {
				t.Fatalf("length %d target %v: count %v, index %v; want %d, %d", length, target, gotCount, gotIndex, wantCount, wantIndex)
			}
		}
	}
	if err := ctx.CountEqual(stream, input, input, n, 0); err == nil {
		t.Fatal("count must reject aliased output")
	}
	if err := ctx.FindFirst(stream, input, index, n+1, 0); err == nil {
		t.Fatal("find must reject undersized input")
	}
	if err := ctx.FindFirst(stream, input, index, 0, 0); err == nil {
		t.Fatal("find must reject zero length")
	}
}

func TestNativeThrustGPUMatchingFloat64(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const n = 2050
	alloc := func(bytes int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(bytes, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, shortInput := alloc(n*8), alloc((n-1)*8)
	count, index := alloc(8), alloc(8)
	values := make([]float64, n)
	for i := range values {
		values[i] = float64(i%3 - 1)
	}
	values[0] = math.Float64frombits(0x8000000000000000)
	values[1] = 0
	values[2] = math.SmallestNonzeroFloat64
	values[3] = -math.SmallestNonzeroFloat64
	values[4] = math.Float64frombits(0x7ff8000000001234)
	values[n-1] = 42
	if err := writeMathTypedMemory(input, values); err != nil {
		t.Fatal(err)
	}
	for _, buffer := range []*memory.Memory{count, index} {
		if err := writeMathTypedMemory(buffer, []uint32{0, 0x12345678}); err != nil {
			t.Fatal(err)
		}
	}
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	targets := []float64{0, math.Copysign(0, -1), values[2], values[3], values[4], -1, 42, 99, math.Inf(1), math.NaN()}
	for _, length := range []int{1, 2, 3, 255, 256, 257, n} {
		for _, target := range targets {
			var wantCount uint32
			wantIndex := uint32(length)
			for i, value := range values[:length] {
				if value == target {
					wantCount++
					if wantIndex == uint32(length) {
						wantIndex = uint32(i)
					}
				}
			}
			if err := ctx.CountEqualFloat64(stream, input, count, length, target); err != nil {
				t.Fatal(err)
			}
			if err := ctx.FindFirstFloat64(stream, input, index, length, target); err != nil {
				t.Fatal(err)
			}
			if length == 1 && target == 0 {
				if err := count.Free(); err == nil {
					t.Fatal("queued float64 count must retain its output")
				}
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatal(err)
			}
			gotCount, err := readMathTypedMemory[uint32](count, 2)
			if err != nil {
				t.Fatal(err)
			}
			gotIndex, err := readMathTypedMemory[uint32](index, 2)
			if err != nil {
				t.Fatal(err)
			}
			if gotCount[0] != wantCount || gotIndex[0] != wantIndex || gotCount[1] != 0x12345678 || gotIndex[1] != 0x12345678 {
				t.Fatalf("length %d target %v: count %v, index %v; want %d, %d", length, target, gotCount, gotIndex, wantCount, wantIndex)
			}
		}
	}
	if err := ctx.CountEqualFloat64(stream, input, input, n, 0); err == nil {
		t.Fatal("float64 count must reject aliased output")
	}
	if err := ctx.FindFirstFloat64(stream, shortInput, index, n, 0); err == nil {
		t.Fatal("float64 find must reject undersized input")
	}
	if err := ctx.FindFirstFloat64(stream, input, index, 0, 0); err == nil {
		t.Fatal("float64 find must reject zero length")
	}
}

func TestNativeThrustGPUInclusiveScan(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func(count int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(count)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, scratch := alloc(maxN), alloc(maxN+1), alloc(maxN)
	values := make([]float32, maxN)
	for i := range values {
		values[i] = float32(i%5 - 2)
	}
	if err := writeMathFloat32Memory(input, values); err != nil {
		t.Fatal(err)
	}
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, n := range []int{1, 2, 3, 255, 256, 257, 511, 513, 1023, 1024, 1025} {
		initial := make([]float32, maxN+1)
		initial[n] = 77
		if err := writeMathFloat32Memory(output, initial); err != nil {
			t.Fatal(err)
		}
		if err := ctx.InclusiveScan(stream, input, output, scratch, n); err != nil {
			t.Fatalf("scan length %d: %v", n, err)
		}
		if n == 1024 || n == maxN {
			if err := scratch.Free(); err == nil {
				t.Fatal("queued scan must retain scratch")
			}
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathFloat32Memory(output, n+1)
		if err != nil {
			t.Fatal(err)
		}
		var want float32
		for i := range n {
			want += values[i]
			if got[i] != want {
				t.Fatalf("scan length %d result[%d] = %v, want %v", n, i, got[i], want)
			}
		}
		if got[n] != 77 {
			t.Fatalf("scan length %d overwrote output tail", n)
		}
	}
	for _, n := range []int{1, 2, 3, 255, 256, 257, 511, 513, 1023, 1024, 1025} {
		initial := make([]float32, maxN+1)
		initial[n] = 77
		if err := writeMathFloat32Memory(output, initial); err != nil {
			t.Fatal(err)
		}
		if err := ctx.ExclusiveScan(stream, input, output, scratch, n); err != nil {
			t.Fatalf("exclusive scan length %d: %v", n, err)
		}
		if n == 1024 || n == maxN {
			if err := scratch.Free(); err == nil {
				t.Fatal("queued exclusive scan must retain scratch")
			}
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathFloat32Memory(output, n+1)
		if err != nil {
			t.Fatal(err)
		}
		var want float32
		for i := range n {
			if got[i] != want {
				t.Fatalf("exclusive scan length %d result[%d] = %v, want %v", n, i, got[i], want)
			}
			want += values[i]
		}
		if got[n] != 77 {
			t.Fatalf("exclusive scan length %d overwrote output tail", n)
		}
	}
	rng := rand.New(rand.NewSource(42))
	for i := range values {
		values[i] = (rng.Float32() - 0.5) * 1e5
		if i%2 == 0 {
			values[i] *= 1e-7
		}
	}
	if err := writeMathFloat32Memory(input, values); err != nil {
		t.Fatal(err)
	}
	for _, scan := range []struct {
		name string
		run  func(*streams.NativeStream, *memory.Memory, *memory.Memory, *memory.Memory, int) error
	}{{"inclusive", ctx.InclusiveScan}, {"exclusive", ctx.ExclusiveScan}} {
		var results [2][]float32
		for i, n := range []int{1024, 1025} {
			if err := scan.run(stream, input, output, scratch, n); err != nil {
				t.Fatal(err)
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatal(err)
			}
			results[i], err = readMathFloat32Memory(output, 1024)
			if err != nil {
				t.Fatal(err)
			}
		}
		for i := range results[0] {
			if math.Float32bits(results[0][i]) != math.Float32bits(results[1][i]) {
				t.Fatalf("%s scan path mismatch at %d: %v vs %v", scan.name, i, results[0][i], results[1][i])
			}
		}
	}
	for i := range 100 {
		want := float32(i + 1)
		if err := writeMathFloat32Memory(input, []float32{want}); err != nil {
			t.Fatal(err)
		}
		if err := writeMathFloat32Memory(output, []float32{0}); err != nil {
			t.Fatal(err)
		}
		if err := ctx.InclusiveScan(stream, input, output, scratch, 1); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathFloat32Memory(output, 1)
		if err != nil || got[0] != want {
			t.Fatalf("blocking copy and scan iteration %d = %v, want %v; error = %v", i, got, want, err)
		}
	}
	if err := ctx.InclusiveScan(stream, input, output, output, 3); err == nil {
		t.Fatal("aliased scratch must fail")
	}
	if err := ctx.InclusiveScan(stream, input, output, scratch, maxN+1); err == nil {
		t.Fatal("undersized input must fail")
	}
	if err := ctx.InclusiveScan(stream, input, output, scratch, 0); err == nil {
		t.Fatal("zero length must fail")
	}
	if err := ctx.ExclusiveScan(stream, input, output, input, 3); err == nil {
		t.Fatal("exclusive scan must reject aliased scratch")
	}
}

func TestNativeThrustGPUHierarchicalScan(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1024*1024 + 1
	alloc := func(n int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(n)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, scratch := alloc(maxN), alloc(maxN+1), alloc(maxN)
	source := alloc(2049)
	values := make([]float32, maxN)
	for i := range values {
		values[i] = float32(i%7 - 3)
	}
	if err := writeMathTypedMemory(input, values); err != nil {
		t.Fatal(err)
	}
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	t.Run("numerics", func(t *testing.T) {
		for _, scan := range []struct {
			name      string
			exclusive bool
			run       func(*streams.NativeStream, *memory.Memory, *memory.Memory, *memory.Memory, int) error
		}{{"inclusive", false, ctx.InclusiveScan}, {"exclusive", true, ctx.ExclusiveScan}} {
			for _, n := range []int{1025, 2047, 2048, 2049, 65535, 65536, 65537, maxN - 2, maxN - 1, maxN} {
				initial := make([]float32, n+1)
				initial[n] = 12345
				if err := writeMathTypedMemory(output, initial); err != nil {
					t.Fatal(err)
				}
				if err := scan.run(stream, input, output, scratch, n); err != nil {
					t.Fatalf("%s scan length %d: %v", scan.name, n, err)
				}
				if err := stream.Synchronize(); err != nil {
					t.Fatal(err)
				}
				got, err := readMathTypedMemory[float32](output, n+1)
				if err != nil {
					t.Fatal(err)
				}
				var sum float32
				for i := 0; i < n; i++ {
					want := sum
					sum += values[i]
					if !scan.exclusive {
						want = sum
					}
					if got[i] != want {
						t.Fatalf("%s scan length %d result[%d] = %v, want %v", scan.name, n, i, got[i], want)
					}
				}
				if got[n] != 12345 {
					t.Fatalf("%s scan length %d overwrote output tail", scan.name, n)
				}
			}
		}
		seededOutput := make([]float32, maxN+1)
		seededOutput[maxN] = 12345
		if err := writeMathTypedMemory(output, seededOutput); err != nil {
			t.Fatal(err)
		}
		const seed = float32(2.5)
		if err := ctx.ExclusiveScanWithInit(stream, input, output, scratch, maxN, seed); err != nil {
			t.Fatalf("seeded multi-pass scan: %v", err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		seeded, err := readMathTypedMemory[float32](output, maxN+1)
		if err != nil {
			t.Fatal(err)
		}
		seededSum := seed
		for i := 0; i < maxN; i++ {
			if seeded[i] != seededSum {
				t.Fatalf("seeded multi-pass scan result[%d] = %v, want %v", i, seeded[i], seededSum)
			}
			seededSum += values[i]
		}
		if seeded[maxN] != 12345 {
			t.Fatal("seeded multi-pass scan overwrote output tail")
		}
		const floatN = 65537
		rng := rand.New(rand.NewSource(99))
		for i := 0; i < floatN; i++ {
			values[i] = (rng.Float32() - 0.5) * 100
		}
		if err := writeMathTypedMemory(input, values[:floatN]); err != nil {
			t.Fatal(err)
		}
		if err := ctx.InclusiveScan(stream, input, output, scratch, floatN); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](output, floatN)
		if err != nil {
			t.Fatal(err)
		}
		var sum float64
		for i, value := range values[:floatN] {
			sum += float64(value)
			if math.Abs(float64(got[i])-sum) > 0.01+math.Abs(sum)*1e-5 {
				t.Fatalf("floating scan result[%d] = %v, want approximately %v", i, got[i], sum)
			}
		}
		clear(values[:2049])
		values[1023], values[1024] = float32(math.Inf(1)), float32(math.Inf(-1))
		if err := writeMathTypedMemory(input, values[:2049]); err != nil {
			t.Fatal(err)
		}
		for _, scan := range []struct {
			name      string
			exclusive bool
			run       func(*streams.NativeStream, *memory.Memory, *memory.Memory, *memory.Memory, int) error
		}{{"inclusive", false, ctx.InclusiveScan}, {"exclusive", true, ctx.ExclusiveScan}} {
			if err := scan.run(stream, input, output, scratch, 2049); err != nil {
				t.Fatal(err)
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatal(err)
			}
			got, err := readMathTypedMemory[float32](output, 2049)
			if err != nil {
				t.Fatal(err)
			}
			infIndex := 1023
			if scan.exclusive {
				infIndex++
			}
			if got[infIndex-1] != 0 || !math.IsInf(float64(got[infIndex]), 1) || !math.IsNaN(float64(got[infIndex+1])) || !math.IsNaN(float64(got[2048])) {
				t.Fatalf("%s scan special values at block boundary: %v, %v, %v, %v", scan.name, got[infIndex-1], got[infIndex], got[infIndex+1], got[2048])
			}
		}
	})
	t.Run("pipeline", func(t *testing.T) {
		for i := range values[:2049] {
			values[i] = 1
		}
		if err := writeMathTypedMemory(source, values[:2049]); err != nil {
			t.Fatal(err)
		}
		if err := stream.CopyAsync(input, source, 2049*4); err != nil {
			t.Fatal(err)
		}
		if err := ctx.InclusiveScan(stream, input, output, scratch, 2049); err != nil {
			t.Fatal(err)
		}
		if err := stream.CopyAsync(source, output, 2049*4); err != nil {
			t.Fatal(err)
		}
		for _, buffer := range []*memory.Memory{input, output, scratch, source} {
			if err := buffer.Free(); err == nil {
				t.Fatal("queued scan pipeline must retain its buffers")
			}
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[float32](source, 2049)
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range got {
			if value != float32(i+1) {
				t.Fatalf("scan pipeline result[%d] = %v, want %d", i, value, i+1)
			}
		}
	})
}

func TestNativeThrustGPUAlgorithms(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const n = 1025
	alloc := func(count int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(count)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	a, b, out, sum := alloc(n), alloc(n), alloc(n+1), alloc(1)
	left, right, initial := make([]float32, n), make([]float32, n), make([]float32, n+1)
	for i := range n {
		left[i], right[i] = float32(i%7), 2
	}
	initial[n] = 77
	for _, entry := range []struct {
		buffer *memory.Memory
		values []float32
	}{{a, left}, {b, right}, {out, initial}} {
		if err := writeMathFloat32Memory(entry.buffer, entry.values); err != nil {
			t.Fatal(err)
		}
	}
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	if err := ctx.TransformAdd(stream, a, b, out, n); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Sum(stream, out, sum, n); err != nil {
		t.Fatal(err)
	}
	if err := out.Free(); err == nil {
		t.Fatal("queued work must retain output")
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	result, err := readMathFloat32Memory(out, n+1)
	if err != nil {
		t.Fatal(err)
	}
	total := float32(0)
	for i := range n {
		want := left[i] + right[i]
		if result[i] != want {
			t.Fatalf("result[%d] = %v, want %v", i, result[i], want)
		}
		total += want
	}
	if result[n] != 77 {
		t.Fatalf("tail overwritten: %v", result[n])
	}
	reduced, err := readMathFloat32Memory(sum, 1)
	if err != nil || reduced[0] != total {
		t.Fatalf("sum = %v, want %v; error = %v", reduced, total, err)
	}
	if err := ctx.TransformAdd(stream, a, b, a, n); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	inPlace, err := readMathFloat32Memory(a, n)
	if err != nil || inPlace[0] != left[0]+right[0] || inPlace[n-1] != left[n-1]+right[n-1] {
		t.Fatalf("in-place result = %v, error = %v", inPlace, err)
	}
	if err := ctx.Sum(stream, a, a, n); err == nil {
		t.Fatal("aliased reduction must fail")
	}
	if err := ctx.TransformAdd(stream, a, b, sum, n); err == nil {
		t.Fatal("undersized output must fail")
	}
	if err := ctx.Close(); err != nil {
		t.Fatal(err)
	}
	if err := ctx.TransformAdd(stream, a, b, out, n); err == nil {
		t.Fatal("closed context must reject work")
	}
}

func TestNativeThrustGPUSortedSets(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 1025
	alloc := func(n int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(n)*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	a, b, out, scratchA, scratchB, count := alloc(maxN), alloc(maxN), alloc(maxN+1), alloc(maxN+1), alloc(maxN+1), alloc(2)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	random := rand.New(rand.NewSource(42))
	for _, lengths := range [][2]int{{1, 1}, {2, 1}, {1, 257}, {255, 257}, {256, 256}, {257, 255}, {maxN, 513}} {
		n, m := lengths[0], lengths[1]
		left, right := make([]uint32, n), make([]uint32, m)
		for i := range left {
			left[i] = uint32(random.Intn(19))
		}
		for i := range right {
			right[i] = uint32(random.Intn(19))
		}
		left[n-1], right[m-1] = math.MaxUint32, math.MaxUint32
		sort.Slice(left, func(i, j int) bool { return left[i] < left[j] })
		sort.Slice(right, func(i, j int) bool { return right[i] < right[j] })
		if err := writeMathTypedMemory(a, left); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(b, right); err != nil {
			t.Fatal(err)
		}
		for _, difference := range []bool{false, true} {
			remaining := make(map[uint32]int)
			for _, value := range right {
				remaining[value]++
			}
			var want []uint32
			for _, value := range left {
				matched := remaining[value] > 0
				if matched {
					remaining[value]--
				}
				if matched != difference {
					want = append(want, value)
				}
			}
			initial := make([]uint32, n+1)
			for i := range initial {
				initial[i] = 0xabcdef01
			}
			if err := writeMathTypedMemory(out, initial); err != nil {
				t.Fatal(err)
			}
			if err := writeMathTypedMemory(count, []uint32{0, 0x12345678}); err != nil {
				t.Fatal(err)
			}
			if difference {
				err = ctx.SetDifferenceUint32(stream, a, b, out, scratchA, scratchB, count, n, m)
			} else {
				err = ctx.SetIntersectionUint32(stream, a, b, out, scratchA, scratchB, count, n, m)
			}
			if err != nil {
				t.Fatalf("lengths %v difference %v: %v", lengths, difference, err)
			}
			if err := b.Free(); err == nil {
				t.Fatal("queued set operation must retain both inputs")
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatal(err)
			}
			got, err := readMathTypedMemory[uint32](out, n+1)
			if err != nil {
				t.Fatal(err)
			}
			gotCount, err := readMathTypedMemory[uint32](count, 2)
			if err != nil {
				t.Fatal(err)
			}
			if gotCount[0] != uint32(len(want)) || gotCount[1] != 0x12345678 {
				t.Fatalf("lengths %v difference %v: count %v, want %d", lengths, difference, gotCount, len(want))
			}
			for i, value := range want {
				if got[i] != value {
					t.Fatalf("lengths %v difference %v: output[%d] = %d, want %d", lengths, difference, i, got[i], value)
				}
			}
			for i := len(want); i < len(got); i++ {
				if got[i] != 0xabcdef01 {
					t.Fatalf("lengths %v difference %v: output tail overwritten at %d", lengths, difference, i)
				}
			}
		}
	}
	if err := ctx.SetDifferenceUint32(stream, a, a, out, scratchA, scratchB, count, maxN, maxN); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	emptyCount, err := readMathTypedMemory[uint32](count, 1)
	if err != nil || emptyCount[0] != 0 {
		t.Fatalf("self difference count = %v, error = %v", emptyCount, err)
	}
	if err := ctx.SetIntersectionUint32(stream, a, b, b, scratchA, scratchB, count, 3, 3); err == nil {
		t.Fatal("set output cannot alias input")
	}
	if err := ctx.SetDifferenceUint32(stream, a, b, out, scratchA, scratchA, count, 3, 3); err == nil {
		t.Fatal("set scratch buffers must be distinct")
	}
	if err := ctx.SetDifferenceUint32(stream, a, b, out, scratchA, scratchB, count, 3, maxN+1); err == nil {
		t.Fatal("set input b must be large enough")
	}
	if err := ctx.SetIntersectionUint32(stream, a, b, out, scratchA, scratchB, count, 0, 1); err == nil {
		t.Fatal("zero length must fail")
	}
}

func TestNativeThrustGPUFloat64Operations(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const n = 257
	alloc := func(count int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(count)*8, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	a, b, out, short := alloc(n), alloc(n), alloc(n), alloc(n-1)
	left, right := make([]float64, n), make([]float64, n)
	for i := range n {
		left[i] = float64(i-128) / 8
		right[i] = float64(i%7-3) / 16
	}
	left[0], right[0] = math.Ldexp(1, 53), 1
	left[1], right[1] = math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64
	for _, entry := range []struct {
		buffer *memory.Memory
		values []float64
	}{{a, left}, {b, right}} {
		if err := writeMathTypedMemory(entry.buffer, entry.values); err != nil {
			t.Fatal(err)
		}
	}
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, operation := range []struct {
		name string
		run  func() error
		want func(float64, float64) float64
	}{
		{"add", func() error { return ctx.TransformAddFloat64(stream, a, b, out, n) }, func(x, y float64) float64 { return x + y }},
		{"subtract", func() error { return ctx.TransformSubtractFloat64(stream, a, b, out, n) }, func(x, y float64) float64 { return x - y }},
		{"multiply", func() error { return ctx.TransformMultiplyFloat64(stream, a, b, out, n) }, func(x, y float64) float64 { return x * y }},
		{"divide", func() error { return ctx.TransformDivideFloat64(stream, a, b, out, n) }, func(x, y float64) float64 { return x / y }},
	} {
		if err := operation.run(); err != nil {
			t.Fatalf("%s: %v", operation.name, err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatalf("%s synchronize: %v", operation.name, err)
		}
		got, err := readMathTypedMemory[float64](out, n)
		if err != nil {
			t.Fatalf("%s read: %v", operation.name, err)
		}
		for i, value := range got {
			if want := operation.want(left[i], right[i]); math.Float64bits(value) != math.Float64bits(want) {
				t.Fatalf("%s output[%d] = %v, want %v", operation.name, i, value, want)
			}
		}
	}
	scaleFactor := math.Nextafter(1, 2)
	affineFactor, affineOffset := 0.1, -0.3
	for _, transform := range []struct {
		name string
		run  func(*memory.Memory, *memory.Memory) error
		want func(float64) float64
	}{
		{"scale", func(input, output *memory.Memory) error {
			return ctx.TransformScaleFloat64(stream, input, output, n, scaleFactor)
		}, func(value float64) float64 { return value * scaleFactor }},
		{"affine", func(input, output *memory.Memory) error {
			return ctx.TransformAffineFloat64(stream, input, output, n, affineFactor, affineOffset)
		}, func(value float64) float64 { return math.FMA(value, affineFactor, affineOffset) }},
	} {
		for _, inPlace := range []bool{false, true} {
			output := out
			if inPlace {
				output = a
			}
			if err := transform.run(a, output); err != nil {
				t.Fatalf("%s (in-place %t): %v", transform.name, inPlace, err)
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatalf("%s (in-place %t) synchronize: %v", transform.name, inPlace, err)
			}
			got, err := readMathTypedMemory[float64](output, n)
			if err != nil {
				t.Fatalf("%s (in-place %t) read: %v", transform.name, inPlace, err)
			}
			for i, value := range got {
				if want := transform.want(left[i]); math.Float64bits(value) != math.Float64bits(want) {
					t.Fatalf("%s (in-place %t) output[%d] = %v, want %v", transform.name, inPlace, i, value, want)
				}
			}
			if inPlace {
				if err := writeMathTypedMemory(a, left); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	if err := ctx.TransformScaleFloat64(stream, a, short, n, scaleFactor); err == nil {
		t.Fatal("undersized scale output must fail")
	}
	if err := ctx.TransformScaleFloat64(stream, a, out, 0, scaleFactor); err == nil {
		t.Fatal("zero-length scale must fail")
	}
	if err := ctx.TransformAffineFloat64(stream, a, short, n, affineFactor, affineOffset); err == nil {
		t.Fatal("undersized affine output must fail")
	}
	if err := ctx.TransformAffineFloat64(stream, a, out, 0, affineFactor, affineOffset); err == nil {
		t.Fatal("zero-length affine must fail")
	}
	clampValues := []float64{
		math.Inf(-1), -2, math.Float64frombits(0x8000000000000001),
		math.Copysign(0, -1), 0, 0.5, 2, math.Inf(1),
		math.Float64frombits(0xfff8000000004321),
	}
	clampInput := make([]float64, n)
	for i := range n {
		clampInput[i] = clampValues[i%len(clampValues)]
	}
	if err := writeMathTypedMemory(a, clampInput); err != nil {
		t.Fatal(err)
	}
	const lower, upper = -1.0, 1.0
	for _, inPlace := range []bool{false, true} {
		output := out
		if inPlace {
			output = a
		}
		if err := ctx.TransformClampFloat64(stream, a, output, n, lower, upper); err != nil {
			t.Fatalf("clamp (in-place %t): %v", inPlace, err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatalf("clamp (in-place %t) synchronize: %v", inPlace, err)
		}
		got, err := readMathTypedMemory[float64](output, n)
		if err != nil {
			t.Fatalf("clamp (in-place %t) read: %v", inPlace, err)
		}
		for i, value := range got {
			want := clampInput[i]
			if want < lower {
				want = lower
			} else if want > upper {
				want = upper
			}
			if math.Float64bits(value) != math.Float64bits(want) {
				t.Fatalf("clamp (in-place %t) output[%d] = %#x, want %#x", inPlace, i, math.Float64bits(value), math.Float64bits(want))
			}
		}
		if inPlace {
			if err := writeMathTypedMemory(a, clampInput); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := ctx.TransformClampFloat64(stream, a, short, n, lower, upper); err == nil {
		t.Fatal("undersized clamp output must fail")
	}
	if err := ctx.TransformClampFloat64(stream, a, out, 0, lower, upper); err == nil {
		t.Fatal("zero-length clamp must fail")
	}
	if err := ctx.TransformClampFloat64(stream, a, out, n, 1, -1); err == nil {
		t.Fatal("unordered clamp bounds must fail")
	}
	if err := ctx.TransformClampFloat64(stream, a, out, n, math.NaN(), upper); err == nil {
		t.Fatal("NaN clamp bounds must fail")
	}
	if err := writeMathTypedMemory(a, left); err != nil {
		t.Fatal(err)
	}
	const saxpyAlpha = 0.125
	if err := ctx.TransformSAXPYFloat64(stream, saxpyAlpha, a, b, n); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	saxpyResult, err := readMathTypedMemory[float64](b, n)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range saxpyResult {
		if want := math.FMA(saxpyAlpha, left[i], right[i]); math.Float64bits(value) != math.Float64bits(want) {
			t.Fatalf("SAXPY output[%d] = %v, want %v", i, value, want)
		}
	}
	if err := writeMathTypedMemory(b, right); err != nil {
		t.Fatal(err)
	}
	if err := ctx.TransformSAXPYFloat64(stream, saxpyAlpha, a, a, n); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	saxpyInPlace, err := readMathTypedMemory[float64](a, n)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range saxpyInPlace {
		if want := math.FMA(saxpyAlpha, left[i], left[i]); math.Float64bits(value) != math.Float64bits(want) {
			t.Fatalf("in-place SAXPY output[%d] = %v, want %v", i, value, want)
		}
	}
	if err := writeMathTypedMemory(a, left); err != nil {
		t.Fatal(err)
	}
	if err := ctx.TransformSAXPYFloat64(stream, saxpyAlpha, short, b, n); err == nil {
		t.Fatal("undersized SAXPY input must fail")
	}
	if err := ctx.TransformSAXPYFloat64(stream, saxpyAlpha, a, short, n); err == nil {
		t.Fatal("undersized SAXPY output must fail")
	}
	if err := ctx.TransformSAXPYFloat64(stream, saxpyAlpha, a, b, 0); err == nil {
		t.Fatal("zero-length SAXPY must fail")
	}
	if err := ctx.TransformAddFloat64(stream, a, b, a, n); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	inPlace, err := readMathTypedMemory[float64](a, n)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range inPlace {
		if want := left[i] + right[i]; math.Float64bits(value) != math.Float64bits(want) {
			t.Fatalf("in-place output[%d] = %v, want %v", i, value, want)
		}
	}
	if err := ctx.TransformAddFloat64(stream, a, b, short, n); err == nil {
		t.Fatal("undersized output must fail")
	}
	if err := ctx.TransformAddFloat64(stream, a, b, out, 0); err == nil {
		t.Fatal("zero length must fail")
	}
	signPatterns := []uint64{
		0, 0x8000000000000000,
		0x7ff0000000000000, 0xfff0000000000000,
		1, 0x8000000000000001,
		0x7ff8000000001234, 0xfff8000000005678,
	}
	signInput := make([]float64, n)
	signBits := make([]uint64, n)
	for i := range n {
		signBits[i] = signPatterns[i%len(signPatterns)]
		signInput[i] = math.Float64frombits(signBits[i])
	}
	if err := writeMathTypedMemory(a, signInput); err != nil {
		t.Fatal(err)
	}
	for _, transform := range []struct {
		name string
		run  func(*memory.Memory, *memory.Memory) error
		mask func(uint64) uint64
	}{
		{"abs", func(input, output *memory.Memory) error {
			return ctx.TransformAbsFloat64(stream, input, output, n)
		}, func(bits uint64) uint64 { return bits & 0x7fffffffffffffff }},
		{"negate", func(input, output *memory.Memory) error {
			return ctx.TransformNegateFloat64(stream, input, output, n)
		}, func(bits uint64) uint64 { return bits ^ 0x8000000000000000 }},
	} {
		if err := transform.run(a, out); err != nil {
			t.Fatalf("%s: %v", transform.name, err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatalf("%s synchronize: %v", transform.name, err)
		}
		got, err := readMathTypedMemory[float64](out, n)
		if err != nil {
			t.Fatalf("%s read: %v", transform.name, err)
		}
		for i, value := range got {
			if want := transform.mask(signBits[i]); math.Float64bits(value) != want {
				t.Fatalf("%s output[%d] = %#x, want %#x", transform.name, i, math.Float64bits(value), want)
			}
		}
		if err := transform.run(a, a); err != nil {
			t.Fatalf("in-place %s: %v", transform.name, err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatalf("in-place %s synchronize: %v", transform.name, err)
		}
		inPlace, err := readMathTypedMemory[float64](a, n)
		if err != nil {
			t.Fatalf("in-place %s read: %v", transform.name, err)
		}
		for i, value := range inPlace {
			if want := transform.mask(signBits[i]); math.Float64bits(value) != want {
				t.Fatalf("in-place %s output[%d] = %#x, want %#x", transform.name, i, math.Float64bits(value), want)
			}
		}
		if err := writeMathTypedMemory(a, signInput); err != nil {
			t.Fatal(err)
		}
	}
	if err := ctx.TransformAbsFloat64(stream, a, short, n); err == nil {
		t.Fatal("undersized absolute-value output must fail")
	}
	if err := ctx.TransformAbsFloat64(stream, a, out, 0); err == nil {
		t.Fatal("zero-length absolute-value transform must fail")
	}
	if err := ctx.TransformNegateFloat64(stream, a, short, n); err == nil {
		t.Fatal("undersized negation output must fail")
	}
	if err := ctx.TransformNegateFloat64(stream, a, out, 0); err == nil {
		t.Fatal("zero-length negation transform must fail")
	}
	for _, bits := range []uint64{0, 0x8000000000000000, 1, 0xfff8000000001234} {
		fillValue := math.Float64frombits(bits)
		if err := ctx.FillFloat64(stream, out, n, fillValue); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		filled, err := readMathTypedMemory[float64](out, n)
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range filled {
			if got := math.Float64bits(value); got != bits {
				t.Fatalf("fill[%d] = %#x, want %#x", i, got, bits)
			}
		}
	}
	if err := ctx.FillFloat64(stream, short, n, 0); err == nil {
		t.Fatal("undersized fill output must fail")
	}
	if err := ctx.FillFloat64(stream, out, 0, 0); err == nil {
		t.Fatal("zero-length fill must fail")
	}
	const start, step = 0.1, -0.2
	if err := ctx.SequenceFloat64(stream, out, n, start, step); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	sequence, err := readMathTypedMemory[float64](out, n)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range sequence {
		if want := math.FMA(float64(i), step, start); math.Float64bits(value) != math.Float64bits(want) {
			t.Fatalf("sequence[%d] = %v, want %v", i, value, want)
		}
	}
	if err := ctx.SequenceFloat64(stream, short, n, start, step); err == nil {
		t.Fatal("undersized sequence output must fail")
	}
	if err := ctx.SequenceFloat64(stream, out, 0, start, step); err == nil {
		t.Fatal("zero-length sequence must fail")
	}
}

func TestNativeThrustGPUFloat64Scan(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 65537
	alloc := func(size int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, scratch := alloc(maxN*8), alloc((maxN+1)*8), alloc(maxN*8)
	short := alloc(4)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, n := range []int{1, 255, 256, 1023, 1024, 1025, 2049, 32769, maxN} {
		values := make([]float64, n)
		var inclusiveSum float64
		wantInclusive := make([]float64, n)
		wantExclusive := make([]float64, n)
		for i := range values {
			values[i] = float64(i%5 - 2)
			wantExclusive[i] = inclusiveSum
			inclusiveSum += values[i]
			wantInclusive[i] = inclusiveSum
		}
		if err := writeMathTypedMemory(input, values); err != nil {
			t.Fatal(err)
		}
		for _, mode := range []struct {
			name string
			run  func() error
			want []float64
		}{
			{"inclusive", func() error { return ctx.InclusiveScanFloat64(stream, input, output, scratch, n) }, wantInclusive},
			{"exclusive", func() error { return ctx.ExclusiveScanFloat64(stream, input, output, scratch, n) }, wantExclusive},
		} {
			if err := ctx.FillFloat64(stream, output, n+1, 777); err != nil {
				t.Fatal(err)
			}
			if err := mode.run(); err != nil {
				t.Fatalf("%s scan length %d: %v", mode.name, n, err)
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatalf("%s scan length %d synchronize: %v", mode.name, n, err)
			}
			got, err := readMathTypedMemory[float64](output, n+1)
			if err != nil {
				t.Fatalf("%s scan length %d read: %v", mode.name, n, err)
			}
			for i, value := range mode.want {
				if value != got[i] {
					t.Fatalf("%s scan length %d output[%d] = %v, want %v", mode.name, n, i, got[i], value)
				}
			}
			if got[n] != 777 {
				t.Fatalf("%s scan length %d changed output tail to %v", mode.name, n, got[n])
			}
		}
	}
	if err := ctx.SequenceFloat64(stream, input, 2049, 1, 1); err != nil {
		t.Fatal(err)
	}
	if err := ctx.InclusiveScanFloat64(stream, input, output, scratch, 2049); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	ordered, err := readMathTypedMemory[float64](output, 2049)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range ordered {
		if want := float64((i + 1) * (i + 2) / 2); value != want {
			t.Fatalf("stream-ordered inclusive scan[%d] = %v, want %v", i, value, want)
		}
	}
	if err := ctx.InclusiveScanFloat64(stream, input, output, scratch, 0); err == nil {
		t.Fatal("zero-length inclusive scan must fail")
	}
	if err := ctx.ExclusiveScanFloat64(stream, input, output, scratch, 0); err == nil {
		t.Fatal("zero-length exclusive scan must fail")
	}
	if err := ctx.InclusiveScanFloat64(stream, input, input, scratch, 1); err == nil {
		t.Fatal("aliased inclusive scan output must fail")
	}
	if err := ctx.ExclusiveScanFloat64(stream, input, output, short, 1); err == nil {
		t.Fatal("undersized exclusive scan scratch must fail")
	}
}

func TestNativeThrustGPUFloat64MultiPassScan(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const n = 1024*1024 + 1
	alloc := func(size int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, scratch := alloc(n*8), alloc(n*8), alloc(n*8)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	if err := ctx.FillFloat64(stream, input, n, 1); err != nil {
		t.Fatal(err)
	}
	if err := ctx.InclusiveScanFloat64(stream, input, output, scratch, n); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float64](output, n)
	if err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{0, 1, 1023, 1024, 65535, 1048575, n - 1} {
		if want := float64(i + 1); got[i] != want {
			t.Fatalf("multi-pass inclusive scan[%d] = %v, want %v", i, got[i], want)
		}
	}
	if err := ctx.FillFloat64(stream, output, n, 777); err != nil {
		t.Fatal(err)
	}
	if err := ctx.ExclusiveScanFloat64(stream, input, output, scratch, n); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err = readMathTypedMemory[float64](output, n)
	if err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{0, 1, 1023, 1024, 65535, 1048575, n - 1} {
		if want := float64(i); got[i] != want {
			t.Fatalf("multi-pass exclusive scan[%d] = %v, want %v", i, got[i], want)
		}
	}
}

func TestNativeThrustGPUSortFloat64(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA unavailable")
	}
	const maxN = 4097
	alloc := func(size int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		return buffer
	}
	input, output, scratch := alloc(maxN*8), alloc((maxN+1)*8), alloc(8192*8)
	shortScratch := alloc(24)
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	ctx, err := CreateNativeThrustContextOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			t.Error(err)
		}
	})
	sortKey := func(value float64) uint64 {
		bits := math.Float64bits(value)
		absolute := bits & 0x7fffffffffffffff
		if absolute > 0x7ff0000000000000 {
			key := bits & 0x0007ffffffffffff
			if bits&0x8000000000000000 != 0 {
				key |= 0x0008000000000000
			}
			return 0xfff0000000000000 | key
		}
		if bits&0x8000000000000000 != 0 {
			return ^bits
		}
		return bits ^ 0x8000000000000000
	}
	check := func(values []float64, inPlace bool) {
		t.Helper()
		if err := writeMathTypedMemory(input, values); err != nil {
			t.Fatal(err)
		}
		expected := append([]float64(nil), values...)
		sort.Slice(expected, func(i, j int) bool {
			leftKey, rightKey := sortKey(expected[i]), sortKey(expected[j])
			if leftKey != rightKey {
				return leftKey < rightKey
			}
			return math.Float64bits(expected[i]) < math.Float64bits(expected[j])
		})
		if err := ctx.FillFloat64(stream, output, len(values)+1, 123); err != nil {
			t.Fatal(err)
		}
		dst := output
		if inPlace {
			dst = input
		}
		if err := ctx.SortFloat64(stream, input, dst, scratch, len(values)); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		readCount := len(values)
		if !inPlace {
			readCount++
		}
		got, err := readMathTypedMemory[float64](dst, readCount)
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range expected {
			if math.Float64bits(got[i]) != math.Float64bits(want) {
				t.Fatalf("sort in-place=%v length=%d output[%d]=%#x, want %#x", inPlace, len(values), i, math.Float64bits(got[i]), math.Float64bits(want))
			}
		}
		if !inPlace && got[len(values)] != 123 {
			t.Fatalf("sort length=%d changed output tail to %v", len(values), got[len(values)])
		}
	}
	random := rand.New(rand.NewSource(64))
	values := make([]float64, maxN)
	for i := range values {
		values[i] = math.Float64frombits(random.Uint64())
	}
	for i, bits := range []uint64{
		0xfff0000000000000, 0xbff0000000000000,
		0x8000000000000000, 0,
		0x3ff0000000000000, 0x7ff0000000000000,
		0x7ff0000000000011, 0x7ff8000000000011,
		0xfff0000000000022, 0xfff8000000000022,
		0x7fefffffffffffff, 0xffefffffffffffff,
		0x7fffffffffffffff, 0xffffffffffffffff,
	} {
		values[i] = math.Float64frombits(bits)
	}
	for _, n := range []int{1, 2, 3, 7, 8, 257, 1025, maxN} {
		check(values[:n], false)
	}
	check(values[:1025], true)
	if err := ctx.SortFloat64(stream, input, output, output, 3); err == nil {
		t.Fatal("aliased sort scratch must fail")
	}
	if err := ctx.SortFloat64(stream, input, output, shortScratch, 3); err == nil {
		t.Fatal("undersized sort scratch must fail")
	}
	if err := ctx.SortFloat64(stream, input, output, scratch, 0); err == nil {
		t.Fatal("zero-length sort must fail")
	}
}

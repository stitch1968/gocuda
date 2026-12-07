//go:build cuda

package libraries

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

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
	for _, n := range []int{1, 2, 3, 256, 1024, 1025} {
		initial := make([]float32, maxN+1)
		initial[n] = 77
		if err := writeMathFloat32Memory(output, initial); err != nil {
			t.Fatal(err)
		}
		if err := ctx.InclusiveScan(stream, input, output, scratch, n); err != nil {
			t.Fatalf("scan length %d: %v", n, err)
		}
		if n == maxN {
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
	for _, n := range []int{1, 2, 3, 256, 1024, 1025} {
		initial := make([]float32, maxN+1)
		initial[n] = 77
		if err := writeMathFloat32Memory(output, initial); err != nil {
			t.Fatal(err)
		}
		if err := ctx.ExclusiveScan(stream, input, output, scratch, n); err != nil {
			t.Fatalf("exclusive scan length %d: %v", n, err)
		}
		if n == maxN {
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

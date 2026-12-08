//go:build cuda

package libraries

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/kernels"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func TestCuDSSNativeDeviceAffinityOnEachDevice(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	devices, err := cuda.GetDevices()
	if err != nil {
		t.Fatal(err)
	}
	caller, err := cuda.NewContext(0)
	if err != nil {
		t.Fatal(err)
	}
	for deviceID := range devices {
		t.Run(fmt.Sprintf("%d_%s", deviceID, devices[deviceID].Name), func(t *testing.T) {
			if err := caller.Run(func() error {
				testCuDSSNativeDevice(t, deviceID, len(devices))
				return nil
			}); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestCuDSSNativeAsyncPipeline(t *testing.T) {
	testCuDSSNativeAsyncPipeline(t, false)
}

func TestCuDSSNativeAsyncFloat32Pipeline(t *testing.T) {
	testCuDSSNativeAsyncPipeline(t, true)
}

func testCuDSSNativeAsyncPipeline(t *testing.T, float32Buffers bool) {
	t.Helper()
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	allocate := func(size int64) *memory.Memory {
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
	rows, columns, values := allocate(12), allocate(8), allocate(8)
	if err := writeInt32Memory(rows, []int32{0, 1, 2}, 3); err != nil {
		t.Fatal(err)
	}
	if err := writeInt32Memory(columns, []int32{0, 1}, 2); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(values, []float32{2, 4}); err != nil {
		t.Fatal(err)
	}
	matrix, err := CreateDSSMatrix(2, 2, rows, columns, values, DSSMatrixFormatCSR, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := matrix.Destroy(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateNativeDSSHandleOnDevice(DSSConfig{MatrixFormat: DSSMatrixFormatCSR}, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := handle.Analyze(matrix); err != nil {
		t.Fatal(err)
	}
	if err := handle.Factor(matrix); err != nil {
		t.Fatal(err)
	}
	size := int64(32)
	if float32Buffers {
		size = 16
	}
	source, rhs, output, copied := allocate(size), allocate(size), allocate(size), allocate(size)
	if float32Buffers {
		if err := writeMathFloat32Memory(source, []float32{6.5, -8.25, 2.25, 12.5}); err != nil {
			t.Fatal(err)
		}
		if err := writeMathFloat32Memory(rhs, []float32{0, 0, 0, 0}); err != nil {
			t.Fatal(err)
		}
	} else {
		if err := writeMathFloat64Memory(source, []float64{6, 8, 2, 12}); err != nil {
			t.Fatal(err)
		}
	}
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Synchronize(); err != nil {
			t.Error(err)
		}
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	if float32Buffers {
		if err := handle.SolveAsyncFloat32(stream, rhs, rhs, 2); err == nil {
			t.Fatal("expected alias rejection")
		}
		if err := handle.SolveAsyncFloat32(stream, rhs, output, 1); err == nil {
			t.Fatal("expected exact-size rejection")
		}
		if err := handle.SolveAsyncFloat32(stream, rhs, output, 0); err == nil {
			t.Fatal("expected invalid rhs count rejection")
		}
	}
	if err := stream.CopyAsync(rhs, source, size); err != nil {
		t.Fatal(err)
	}
	if float32Buffers {
		err = handle.SolveAsyncFloat32(stream, rhs, output, 2)
	} else {
		err = handle.SolveAsync(stream, rhs, output, 2)
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := stream.Close(); !errors.Is(err, streams.ErrNativeStreamInUse) {
		t.Fatalf("stream close error = %v", err)
	}
	for _, buffer := range []*memory.Memory{rhs, output} {
		if err := buffer.Free(); err == nil {
			t.Fatal("pending solve must retain buffers")
		}
	}
	if err := stream.CopyAsync(copied, output, size); err != nil {
		t.Fatal(err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	var got []float64
	if float32Buffers {
		got32, err := readMathFloat32Memory(copied, 4)
		if err != nil {
			t.Fatal(err)
		}
		for _, value := range got32 {
			got = append(got, float64(value))
		}
	} else {
		got, err = readMathFloat64Memory(copied, 4)
		if err != nil {
			t.Fatal(err)
		}
	}
	want := []float64{3, 2, 1, 3}
	if float32Buffers {
		want = []float64{3.25, -2.0625, 1.125, 3.125}
	}
	for i, want := range want {
		if math.Abs(got[i]-want) > 1e-10 || math.IsNaN(got[i]) {
			t.Fatalf("solution[%d] = %v, want %v", i, got[i], want)
		}
	}
}

func TestCuDSSNativeAsyncFloat32ConversionGridStride(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	const n = 1027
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
	source, intermediate, output := alloc(n*4), alloc(n*8), alloc(n*4)
	values := make([]float32, n)
	for i := range values {
		values[i] = float32(i-513) / 8
	}
	if err := writeMathFloat32Memory(source, values); err != nil {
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
	module, err := kernels.LoadPTX(0, cudssConvertPTX)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := module.Close(); err != nil {
			t.Error(err)
		}
	})
	to64, err := module.Function("dss_f32_to_f64")
	if err != nil {
		t.Fatal(err)
	}
	to32, err := module.Function("dss_f64_to_f32")
	if err != nil {
		t.Fatal(err)
	}
	grid, block := kernels.Dim3{X: 2, Y: 1, Z: 1}, kernels.Dim3{X: 256, Y: 1, Z: 1}
	if err := to64.Launch(stream, grid, block, 0, kernels.BufferArg(source, 0), kernels.BufferArg(intermediate, 0), kernels.Uint64Arg(n)); err != nil {
		t.Fatal(err)
	}
	if err := to32.Launch(stream, grid, block, 0, kernels.BufferArg(intermediate, 0), kernels.BufferArg(output, 0), kernels.Uint64Arg(n)); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathFloat32Memory(output, n)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range values {
		if got[i] != want {
			t.Fatalf("conversion[%d] = %v, want %v", i, got[i], want)
		}
	}
}

func testCuDSSNativeDevice(t *testing.T, deviceID, deviceCount int) {
	t.Helper()
	allocate := func(size int64, device int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(size, device)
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
	rows, columns, values := allocate(12, deviceID), allocate(8, deviceID), allocate(8, deviceID)
	rhs, output := allocate(8, deviceID), allocate(8, deviceID)
	for _, entry := range []struct {
		buffer *memory.Memory
		data   []int32
	}{{rows, []int32{0, 1, 2}}, {columns, []int32{0, 1}}} {
		if err := writeInt32Memory(entry.buffer, entry.data, len(entry.data)); err != nil {
			t.Fatal(err)
		}
	}
	for _, entry := range []struct {
		buffer *memory.Memory
		data   []float32
	}{{values, []float32{2, 4}}, {rhs, []float32{2, 4}}, {output, []float32{0, 0}}} {
		if err := writeMathFloat32Memory(entry.buffer, entry.data); err != nil {
			t.Fatal(err)
		}
	}
	matrix, err := CreateDSSMatrix(2, 2, rows, columns, values, DSSMatrixFormatCSR, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := matrix.Destroy(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateNativeDSSHandleOnDevice(DSSConfig{MatrixFormat: DSSMatrixFormatCSR}, deviceID)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if handle.Backend() != ImplementationModeNativeCUDA || matrix.deviceID != deviceID {
		t.Fatalf("backend = %q, matrix device = %d, want native device %d", handle.Backend(), matrix.deviceID, deviceID)
	}
	if err := handle.Analyze(&DSSMatrix{}); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("strict fallback error = %v", err)
	}
	if err := handle.validateNativeMatrix(&DSSMatrix{native: true, deviceID: deviceID, symmetry: true}); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("strict symmetry mismatch error = %v", err)
	}
	if err := handle.Analyze(matrix); err != nil {
		t.Fatal(err)
	}
	if err := handle.Factor(matrix); err != nil {
		t.Fatal(err)
	}
	t.Run("async float64 multiple rhs", func(t *testing.T) {
		source, b, x, copied := allocate(32, deviceID), allocate(32, deviceID), allocate(32, deviceID), allocate(32, deviceID)
		if err := writeMathFloat64Memory(source, []float64{6, 8, 2, 12}); err != nil {
			t.Fatal(err)
		}
		if err := writeMathFloat64Memory(b, []float64{0, 0, 0, 0}); err != nil {
			t.Fatal(err)
		}
		stream, err := streams.NewNativeStream(deviceID, streams.StreamNonBlocking)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := handle.Synchronize(); err != nil {
				t.Error(err)
			}
			if err := stream.Close(); err != nil {
				t.Error(err)
			}
		})
		if err := handle.SolveAsync(stream, b, b, 2); err == nil {
			t.Fatal("expected alias rejection")
		}
		if err := handle.SolveAsync(nil, b, x, 2); err == nil {
			t.Fatal("expected nil stream rejection")
		}
		if err := handle.SolveAsync(stream, rhs, x, 2); err == nil {
			t.Fatal("expected float64 size rejection")
		}
		if err := handle.SolveAsync(stream, b, x, 0); err == nil {
			t.Fatal("expected invalid rhs count rejection")
		}
		if err := handle.SolveAsync(stream, b, x, 2); err != nil {
			t.Fatal(err)
		}
		if err := handle.Synchronize(); err != nil {
			t.Fatal(err)
		}
		devices, err := cuda.GetDevices()
		if err != nil {
			t.Fatal(err)
		}
		var event *streams.NativeEvent
		if devices[deviceID].Properties.Major >= 7 {
			module, err := kernels.LoadPTX(deviceID, nativeTestDelayPTX)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := stream.Synchronize(); err != nil {
					t.Error(err)
				}
				if err := module.Close(); err != nil {
					t.Error(err)
				}
			})
			delay, err := module.Function("wait_ticks")
			if err != nil {
				t.Fatal(err)
			}
			event, err = streams.NewNativeEvent(deviceID, streams.NativeEventDisableTiming)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := event.Close(); err != nil {
					t.Error(err)
				}
			})
			if err := delay.Launch(stream, kernels.Dim3{X: 1, Y: 1, Z: 1}, kernels.Dim3{X: 1, Y: 1, Z: 1}, 0, kernels.Uint64Arg(1_000_000_000)); err != nil {
				t.Fatal(err)
			}
			if err := event.Record(stream); err != nil {
				t.Fatal(err)
			}
		}
		if err := stream.CopyAsync(b, source, 32); err != nil {
			t.Fatal(err)
		}
		if err := handle.SolveAsync(stream, b, x, 2); err != nil {
			t.Fatal(err)
		}
		if event != nil {
			complete, err := event.Query()
			if err != nil {
				t.Fatal(err)
			}
			if complete {
				t.Log("earlier stream work completed before the latency check")
			} else {
				t.Log("solve returned while earlier stream work was pending")
			}
		}
		if err := stream.Close(); !errors.Is(err, streams.ErrNativeStreamInUse) {
			t.Fatalf("stream close error = %v", err)
		}
		for _, buffer := range []*memory.Memory{b, x} {
			if err := buffer.Free(); err == nil {
				t.Fatal("pending solve must retain buffers")
			}
		}
		if err := stream.CopyAsync(copied, x, 32); err != nil {
			t.Fatal(err)
		}
		if err := handle.Synchronize(); err != nil {
			t.Fatal(err)
		}
		got, err := readMathFloat64Memory(copied, 4)
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range []float64{3, 2, 1, 3} {
			if math.Abs(got[i]-want) > 1e-10 {
				actual, actualErr := readMathFloat64Memory(x, 4)
				input, inputErr := readMathFloat64Memory(b, 4)
				t.Fatalf("solution[%d] = %v, want %v; output %v (%v), input %v (%v)", i, got[i], want, actual, actualErr, input, inputErr)
			}
		}
		if err := handle.SolveAsync(stream, b, x, 2); err != nil {
			t.Fatal(err)
		}
		if _, err := handle.Solve(rhs, output, 1); err != nil {
			t.Fatalf("synchronous solve after async: %v", err)
		}
	})
	if _, err := handle.Solve(rhs, output, 1); err != nil {
		t.Fatal(err)
	}
	result, err := readMathFloat32Memory(output, 2)
	if err != nil || math.Abs(float64(result[0]-1)) > 1e-5 || math.Abs(float64(result[1]-1)) > 1e-5 {
		t.Fatalf("solution = %v, error = %v, want [1 1]", result, err)
	}
	t.Run("cholesky", func(t *testing.T) {
		spd, err := CreateDSSMatrix(2, 2, rows, columns, values, DSSMatrixFormatCSR, true)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := spd.Destroy(); err != nil {
				t.Error(err)
			}
		})
		cholesky, err := CreateNativeDSSHandleOnDevice(DSSConfig{
			MatrixFormat: DSSMatrixFormatCSR, Factorization: DSSFactorizationCholesky, Symmetry: true,
		}, deviceID)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := cholesky.Destroy(); err != nil {
				t.Error(err)
			}
		})
		if err := cholesky.Analyze(spd); err != nil {
			t.Fatal(err)
		}
		if err := cholesky.Factor(spd); err != nil {
			t.Fatal(err)
		}
		if _, err := cholesky.Solve(rhs, output, 1); err != nil {
			t.Fatal(err)
		}
		got, err := readMathFloat32Memory(output, 2)
		if err != nil || math.Abs(float64(got[0]-1)) > 1e-5 || math.Abs(float64(got[1]-1)) > 1e-5 {
			t.Fatalf("cholesky solution = %v, error = %v", got, err)
		}
		b64, x64 := allocate(16, deviceID), allocate(16, deviceID)
		if err := writeMathFloat64Memory(b64, []float64{6, 8}); err != nil {
			t.Fatal(err)
		}
		stream, err := streams.NewNativeStream(deviceID, streams.StreamNonBlocking)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := cholesky.Destroy(); err != nil {
				t.Error(err)
			}
			if err := stream.Close(); err != nil {
				t.Error(err)
			}
		})
		if err := cholesky.SolveAsync(stream, b64, x64, 1); err != nil {
			t.Fatal(err)
		}
		if err := cholesky.Destroy(); err != nil {
			t.Fatal(err)
		}
		result, err := readMathFloat64Memory(x64, 2)
		if err != nil || math.Abs(result[0]-3) > 1e-10 || math.Abs(result[1]-2) > 1e-10 {
			t.Fatalf("async cholesky solution = %v, error = %v", result, err)
		}
	})
	t.Run("independent async handles", func(t *testing.T) {
		secondMatrix, err := CreateDSSMatrix(2, 2, rows, columns, values, DSSMatrixFormatCSR, false)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := secondMatrix.Destroy(); err != nil {
				t.Error(err)
			}
		})
		second, err := CreateNativeDSSHandleOnDevice(DSSConfig{MatrixFormat: DSSMatrixFormatCSR}, deviceID)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := second.Destroy(); err != nil {
				t.Error(err)
			}
		})
		if err := second.Analyze(secondMatrix); err != nil {
			t.Fatal(err)
		}
		if err := second.Factor(secondMatrix); err != nil {
			t.Fatal(err)
		}
		type worker struct {
			handle              *DSSHandle
			stream              *streams.NativeStream
			source, rhs, output *memory.Memory
			want                []float64
		}
		workers := []worker{
			{handle: handle, want: []float64{3, 2}},
			{handle: second, want: []float64{5, 7}},
		}
		for i := range workers {
			w := &workers[i]
			w.source, w.rhs, w.output = allocate(16, deviceID), allocate(16, deviceID), allocate(16, deviceID)
			if err := writeMathFloat64Memory(w.source, []float64{2 * w.want[0], 4 * w.want[1]}); err != nil {
				t.Fatal(err)
			}
			w.stream, err = streams.NewNativeStream(deviceID, streams.StreamNonBlocking)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := w.handle.Synchronize(); err != nil {
					t.Error(err)
				}
				if err := w.stream.Close(); err != nil {
					t.Error(err)
				}
			})
		}
		var wg sync.WaitGroup
		errs := make(chan error, len(workers))
		for i := range workers {
			wg.Add(1)
			go func(w worker) {
				defer wg.Done()
				for iteration := 0; iteration < 4; iteration++ {
					if err := w.stream.CopyAsync(w.rhs, w.source, 16); err != nil {
						errs <- err
						return
					}
					if err := w.handle.SolveAsync(w.stream, w.rhs, w.output, 1); err != nil {
						errs <- err
						return
					}
					if err := w.handle.Synchronize(); err != nil {
						errs <- err
						return
					}
					got, err := readMathFloat64Memory(w.output, 2)
					if err != nil {
						errs <- err
						return
					}
					for j, want := range w.want {
						if math.IsNaN(got[j]) || math.Abs(got[j]-want) > 1e-10 {
							errs <- fmt.Errorf("solution[%d] = %v, want %v", j, got[j], want)
							return
						}
					}
				}
			}(workers[i])
		}
		wg.Wait()
		close(errs)
		for err := range errs {
			t.Error(err)
		}
	})
	host, err := memory.AllocWithTypeAndStream(nil, 8, memory.TypeHost)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := host.Free(); err != nil {
			t.Error(err)
		}
	})
	if _, err := handle.Solve(rhs, host, 1); err == nil {
		t.Fatal("expected host-only output to fail")
	}
	if _, err := CreateDSSMatrix(2, 2, rows, columns, host, DSSMatrixFormatCSR, false); err == nil {
		t.Fatal("expected host-only matrix values to fail")
	}
	short := allocate(4, deviceID)
	if _, err := CreateDSSMatrix(2, 2, short, columns, values, DSSMatrixFormatCSR, false); err == nil {
		t.Fatal("expected short row offset buffer to fail")
	}
	if deviceCount > 1 {
		other := (deviceID + 1) % deviceCount
		foreign := allocate(8, other)
		if _, err := handle.Solve(rhs, foreign, 1); err == nil {
			t.Fatal("expected cross-device output to fail")
		}
		if _, err := CreateDSSMatrix(2, 2, rows, columns, foreign, DSSMatrixFormatCSR, false); err == nil {
			t.Fatal("expected cross-device matrix buffer to fail")
		}
		foreignRows, foreignColumns := allocate(12, other), allocate(8, other)
		if err := writeInt32Memory(foreignRows, []int32{0, 1, 2}, 3); err != nil {
			t.Fatal(err)
		}
		if err := writeInt32Memory(foreignColumns, []int32{0, 1}, 2); err != nil {
			t.Fatal(err)
		}
		if err := writeMathFloat32Memory(foreign, []float32{2, 4}); err != nil {
			t.Fatal(err)
		}
		foreignMatrix, err := CreateDSSMatrix(2, 2, foreignRows, foreignColumns, foreign, DSSMatrixFormatCSR, false)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := foreignMatrix.Destroy(); err != nil {
				t.Error(err)
			}
		})
		if err := handle.Analyze(foreignMatrix); err == nil {
			t.Fatal("expected matrix on another device to fail")
		}
		if _, err := handle.Solve(rhs, output, 1); err != nil {
			t.Fatalf("rejected analysis must preserve original factors: %v", err)
		}
	}
}

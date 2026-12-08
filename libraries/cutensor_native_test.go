//go:build cuda

package libraries

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/internal"
	"github.com/stitch1968/gocuda/kernels"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func TestCuTensorStrictNativeRejectsFallbacks(t *testing.T) {
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if _, err := CreateNativeCuTensorHandleOnDevice(internal.GetCudaDeviceCount()); err == nil {
		t.Fatal("invalid device must fail")
	}
	custom, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutCustom)
	if err != nil {
		t.Fatal(err)
	}
	col, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	reduced, err := CreateCuTensorDescriptor(TensorFloat32, []int{2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	buffer, err := memory.AllocDeviceOnlyOnDevice(16, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := buffer.Free(); err != nil {
			t.Error(err)
		}
	})
	if _, err := handle.CreateContractionPlan(custom, []int{0, 1}, custom, []int{1, 2}, custom, []int{0, 2}, ContractionAlgoDefault); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("custom layout plan error = %v", err)
	}
	if _, err := handle.CreateContractionPlan(col, []int{0, 1}, col, []int{1, 2}, col, []int{0, 2}, ContractionAlgoGEMM); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("non-default algorithm error = %v", err)
	}
	backend, err := handle.TensorReduceWithBackend(1, buffer, col, 0, buffer, reduced, []int{1}, TensorReduceNorm2)
	if !errors.Is(err, ErrCuTensorUnsupported) || backend != "" {
		t.Fatalf("aliased norm2 reduction backend = %q, error = %v", backend, err)
	}
	backend, err = handle.TensorCopyWithBackend(1, buffer, col, buffer, col)
	if !errors.Is(err, ErrCuTensorUnsupported) || backend != "" {
		t.Fatalf("copy backend = %q, error = %v", backend, err)
	}
	plan, err := handle.CreateContractionPlan(col, []int{0, 1}, col, []int{1, 2}, col, []int{0, 2}, ContractionAlgoDefault)
	if err != nil || !plan.native {
		t.Fatalf("native plan = %v, error = %v", plan, err)
	}
	other, err := memory.AllocDeviceOnlyOnDevice(16, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := other.Free(); err != nil {
			t.Error(err)
		}
	})
	for name, run := range map[string]func() error{
		"elementwise A": func() error { return handle.TensorElementwiseAdd(1, buffer, col, 1, other, col, 0, buffer, col) },
		"elementwise B": func() error { return handle.TensorElementwiseMul(1, other, col, 1, buffer, col, 0, buffer, col) },
		"reduction": func() error {
			return handle.TensorReduce(1, buffer, col, 0, buffer, reduced, []int{1}, TensorReduceSum)
		},
		"permutation":   func() error { return handle.TensorPermute(1, buffer, col, buffer, col, []int{1, 0}) },
		"contraction A": func() error { return handle.ExecuteContractionPlan(plan, 1, buffer, other, 0, buffer) },
		"contraction B": func() error { return handle.ExecuteContractionPlan(plan, 1, other, buffer, 0, buffer) },
	} {
		if err := run(); !errors.Is(err, ErrCuTensorUnsupported) {
			t.Errorf("%s alias error = %v", name, err)
		}
	}
	if err := handle.Destroy(); err != nil {
		t.Fatal(err)
	}
	if _, err := handle.CreateContractionPlan(col, []int{0, 1}, col, []int{1, 2}, col, []int{0, 2}, ContractionAlgoDefault); err == nil {
		t.Fatal("destroyed handle accepted a plan")
	}
}

func TestCuTensorNativeAsyncPipeline(t *testing.T) {
	desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	scalarDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{1}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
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
	source, left, right, product, scalar, copied := alloc(4), alloc(4), alloc(4), alloc(4), alloc(1), alloc(1)
	if err := writeMathFloat32Memory(source, []float32{1, 2, 3, 4}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(right, []float32{5, 6, 7, 8}); err != nil {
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
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := stream.CopyAsync(left, source, 16); err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorContractionAsync(stream, 1, left, desc, []int{0, 1}, right, desc, []int{1, 2}, 0, product, desc, []int{0, 2}, ContractionAlgoDefault); err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorReduceAsync(stream, 1, product, desc, 0, scalar, scalarDesc, []int{0, 1}, TensorReduceSum); err != nil {
		t.Fatal(err)
	}
	if err := stream.CopyAsync(copied, scalar, 4); err != nil {
		t.Fatal(err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	result, err := readMathFloat32Memory(copied, 1)
	if err != nil || len(result) != 1 || result[0] != 134 {
		t.Fatalf("contraction reduction = %v, error = %v, want [134]", result, err)
	}
}

func TestCuTensorNativeFullL2(t *testing.T) {
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	for _, dtype := range []TensorDataType{TensorFloat32, TensorFloat64} {
		for _, layout := range []TensorLayout{TensorLayoutRowMajor, TensorLayoutColMajor} {
			inputDesc, err := CreateCuTensorDescriptor(dtype, []int{2, 2}, layout)
			if err != nil {
				t.Fatal(err)
			}
			outputDesc, err := CreateCuTensorDescriptor(dtype, []int{1}, layout)
			if err != nil {
				t.Fatal(err)
			}
			size := int64(getTensorDataTypeSize(dtype))
			input, err := memory.AllocDeviceOnlyOnDevice(4*size, 0)
			if err != nil {
				t.Fatal(err)
			}
			output, err := memory.AllocDeviceOnlyOnDevice(2*size, 0)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := input.Free(); err != nil {
					t.Error(err)
				}
				if err := output.Free(); err != nil {
					t.Error(err)
				}
			})
			if err := handle.TensorReduce(1, input, inputDesc, 0, input, outputDesc, []int{0, 1}, TensorReduceNorm2); !errors.Is(err, ErrCuTensorUnsupported) {
				t.Fatalf("full L2 must reject aliased input and output: %v", err)
			}
			type testCase struct {
				values []float64
				alpha  float64
				beta   float64
				old    float64
				want   float64
			}
			large, tiny := 1e20, 1e-30
			if dtype == TensorFloat64 {
				large, tiny = 1e200, 1e-200
			}
			tests := []testCase{
				{[]float64{3, 4, 0, 0}, 2, 3, 7, 31},
				{[]float64{3 * large, 4 * large, 0, 0}, 1, 0, math.NaN(), 5 * large},
				{[]float64{3 * tiny, 4 * tiny, 0, 0}, 1, 0, 0, 5 * tiny},
				{[]float64{0, 0, 0, 0}, 1, 0, 0, 0},
				{[]float64{math.Inf(1), 0, 0, 0}, 1, 0, 0, math.Inf(1)},
				{[]float64{math.NaN(), 0, 0, 0}, 1, 0, 0, math.NaN()},
			}
			if dtype == TensorFloat32 {
				tests = append(tests, testCase{[]float64{3, 4, 0, 0}, 1, 1e-100, math.NaN(), 5})
			}
			for _, test := range tests {
				if dtype == TensorFloat32 {
					values := make([]float32, len(test.values))
					for i, value := range test.values {
						values[i] = float32(value)
					}
					if err := writeMathTypedMemory(input, values); err != nil {
						t.Fatal(err)
					}
					if err := writeMathTypedMemory(output, []float32{float32(test.old), 99}); err != nil {
						t.Fatal(err)
					}
				} else {
					if err := writeMathTypedMemory(input, test.values); err != nil {
						t.Fatal(err)
					}
					if err := writeMathTypedMemory(output, []float64{test.old, 99}); err != nil {
						t.Fatal(err)
					}
				}
				backend, err := handle.TensorReduceWithBackend(test.alpha, input, inputDesc, test.beta, output, outputDesc, []int{0, 1}, TensorReduceNorm2)
				if err != nil || backend != ImplementationModeNativeCUDA {
					t.Fatalf("L2 type %v layout %v backend = %q, error = %v", dtype, layout, backend, err)
				}
				var got, tail float64
				if dtype == TensorFloat32 {
					values, err := readMathTypedMemory[float32](output, 2)
					if err != nil {
						t.Fatal(err)
					}
					got, tail = float64(values[0]), float64(values[1])
				} else {
					values, err := readMathTypedMemory[float64](output, 2)
					if err != nil {
						t.Fatal(err)
					}
					got, tail = values[0], values[1]
				}
				matches := got == test.want || math.IsNaN(got) && math.IsNaN(test.want)
				if !matches && !math.IsInf(got, 0) && !math.IsNaN(got) && test.want != 0 {
					matches = math.Abs((got-test.want)/test.want) < 1e-6
				}
				if !matches || tail != 99 {
					t.Fatalf("L2 type %v layout %v input %v = %v, want %v; tail %v", dtype, layout, test.values, got, test.want, tail)
				}
			}
		}
	}
}

func TestCuTensorNativePartialL2(t *testing.T) {
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	for _, dtype := range []TensorDataType{TensorFloat32, TensorFloat64} {
		size := getTensorDataTypeSize(dtype)
		for _, inputLayout := range []TensorLayout{TensorLayoutRowMajor, TensorLayoutColMajor} {
			inputDesc, err := CreateCuTensorDescriptor(dtype, []int{2, 3, 2}, inputLayout)
			if err != nil {
				t.Fatal(err)
			}
			input, err := memory.AllocDeviceOnlyOnDevice(int64(12*size), 0)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := input.Free(); err != nil {
					t.Error(err)
				}
			})
			values := make([]float64, 12)
			for i := 0; i < 2; i++ {
				for j := 0; j < 3; j++ {
					for k := 0; k < 2; k++ {
						offset := (i*inputDesc.strides[0] + j*inputDesc.strides[1] + k*inputDesc.strides[2]) / size
						values[offset] = float64(1 + 2*i + 3*j + 4*k)
					}
				}
			}
			if dtype == TensorFloat32 {
				converted := make([]float32, len(values))
				for i, value := range values {
					converted[i] = float32(value)
				}
				if err := writeMathTypedMemory(input, converted); err != nil {
					t.Fatal(err)
				}
			} else if err := writeMathTypedMemory(input, values); err != nil {
				t.Fatal(err)
			}
			for _, outputLayout := range []TensorLayout{TensorLayoutRowMajor, TensorLayoutColMajor} {
				for _, modes := range [][]int{{0}, {1}, {2}, {0, 1}, {0, 2}, {2, 1}} {
					reduced := [3]bool{}
					for _, mode := range modes {
						reduced[mode] = true
					}
					dims := make([]int, 0, 2)
					for i, dim := range inputDesc.dimensions {
						if !reduced[i] {
							dims = append(dims, dim)
						}
					}
					outputDesc, err := CreateCuTensorDescriptor(dtype, dims, outputLayout)
					if err != nil {
						t.Fatal(err)
					}
					count := calculateTensorElements(outputDesc)
					output, err := memory.AllocDeviceOnlyOnDevice(int64((count+1)*size), 0)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(func() {
						if err := output.Free(); err != nil {
							t.Error(err)
						}
					})
					initial := make([]float64, count+1)
					for i := range initial {
						initial[i] = 2
					}
					initial[count] = 77
					if dtype == TensorFloat32 {
						converted := make([]float32, len(initial))
						for i, value := range initial {
							converted[i] = float32(value)
						}
						if err := writeMathTypedMemory(output, converted); err != nil {
							t.Fatal(err)
						}
					} else if err := writeMathTypedMemory(output, initial); err != nil {
						t.Fatal(err)
					}
					if err := handle.TensorReduce(1.5, input, inputDesc, 2, output, outputDesc, modes, TensorReduceNorm2); err != nil {
						t.Fatalf("partial L2 type %v layouts %v/%v modes %v: %v", dtype, inputLayout, outputLayout, modes, err)
					}
					got := make([]float64, count+1)
					if dtype == TensorFloat32 {
						read, err := readMathTypedMemory[float32](output, count+1)
						if err != nil {
							t.Fatal(err)
						}
						for i, value := range read {
							got[i] = float64(value)
						}
					} else {
						got, err = readMathTypedMemory[float64](output, count+1)
						if err != nil {
							t.Fatal(err)
						}
					}
					want := make([]float64, count)
					for i := 0; i < 2; i++ {
						for j := 0; j < 3; j++ {
							for k := 0; k < 2; k++ {
								coords := []int{i, j, k}
								in := (i*inputDesc.strides[0] + j*inputDesc.strides[1] + k*inputDesc.strides[2]) / size
								out, outMode := 0, 0
								for inputMode, coord := range coords {
									if !reduced[inputMode] {
										out += coord * outputDesc.strides[outMode] / size
										outMode++
									}
								}
								want[out] = math.Hypot(want[out], values[in])
							}
						}
					}
					for i, value := range want {
						value = 1.5*value + 4
						if math.Abs(got[i]-value) > 1e-5 {
							t.Fatalf("partial L2 type %v layouts %v/%v modes %v [%d] = %v, want %v", dtype, inputLayout, outputLayout, modes, i, got[i], value)
						}
					}
					if got[count] != 77 {
						t.Fatal("partial L2 overwrote output tail")
					}
				}
			}
		}
	}
}

func TestCuTensorNativeMultiModeL2LargeValues(t *testing.T) {
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	for _, dtype := range []TensorDataType{TensorFloat32, TensorFloat64} {
		size := getTensorDataTypeSize(dtype)
		scale := 1e20
		if dtype == TensorFloat64 {
			scale = 1e200
		}
		inputDesc, err := CreateCuTensorDescriptor(dtype, []int{2, 2, 2, 2}, TensorLayoutRowMajor)
		if err != nil {
			t.Fatal(err)
		}
		outputDesc, err := CreateCuTensorDescriptor(dtype, []int{2, 2}, TensorLayoutColMajor)
		if err != nil {
			t.Fatal(err)
		}
		input, err := memory.AllocDeviceOnlyOnDevice(int64(16*size), 0)
		if err != nil {
			t.Fatal(err)
		}
		output, err := memory.AllocDeviceOnlyOnDevice(int64(5*size), 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := input.Free(); err != nil {
				t.Error(err)
			}
			if err := output.Free(); err != nil {
				t.Error(err)
			}
		})
		values := make([]float64, 16)
		for a := 0; a < 2; a++ {
			for b := 0; b < 2; b++ {
				for c := 0; c < 2; c++ {
					for d := 0; d < 2; d++ {
						values[((a*2+b)*2+c)*2+d] = float64(3+a) * float64(1+2*b+d) * scale
					}
				}
			}
		}
		if dtype == TensorFloat32 {
			inputValues := make([]float32, len(values))
			for i, value := range values {
				inputValues[i] = float32(value)
			}
			if err := writeMathTypedMemory(input, inputValues); err != nil {
				t.Fatal(err)
			}
			if err := writeMathTypedMemory(output, []float32{0, 0, 0, 0, 77}); err != nil {
				t.Fatal(err)
			}
		} else {
			if err := writeMathTypedMemory(input, values); err != nil {
				t.Fatal(err)
			}
			if err := writeMathTypedMemory(output, []float64{0, 0, 0, 0, 77}); err != nil {
				t.Fatal(err)
			}
		}
		if err := handle.TensorReduce(1, input, inputDesc, 0, output, outputDesc, []int{2, 0}, TensorReduceNorm2); err != nil {
			t.Fatal(err)
		}
		got := make([]float64, 5)
		if dtype == TensorFloat32 {
			read, err := readMathTypedMemory[float32](output, 5)
			if err != nil {
				t.Fatal(err)
			}
			for i, value := range read {
				got[i] = float64(value)
			}
		} else {
			got, err = readMathTypedMemory[float64](output, 5)
			if err != nil {
				t.Fatal(err)
			}
		}
		for b := 0; b < 2; b++ {
			for d := 0; d < 2; d++ {
				want := 5 * math.Sqrt2 * float64(1+2*b+d) * scale
				index := b + 2*d
				if math.IsInf(got[index], 0) || math.IsNaN(got[index]) || math.Abs((got[index]-want)/want) > 1e-6 {
					t.Fatalf("multi-mode L2 type %v [%d] = %v, want %v", dtype, index, got[index], want)
				}
			}
		}
		if got[4] != 77 {
			t.Fatal("multi-mode L2 overwrote output tail")
		}
		stridedDesc, err := CreateNativeStridedCuTensorDescriptor(dtype, []int{2, 2}, []int{1, 4})
		if err != nil {
			t.Fatal(err)
		}
		strided, err := memory.AllocDeviceOnlyOnDevice(int64(6*size), 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := strided.Free(); err != nil {
				t.Error(err)
			}
		})
		if dtype == TensorFloat32 {
			err = writeMathTypedMemory(strided, []float32{0, 0, 77, 77, 0, 0})
		} else {
			err = writeMathTypedMemory(strided, []float64{0, 0, 77, 77, 0, 0})
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := handle.TensorReduce(1, input, inputDesc, 0, strided, stridedDesc, []int{2, 0}, TensorReduceNorm2); err != nil {
			t.Fatal(err)
		}
		stridedResult := make([]float64, 6)
		if dtype == TensorFloat32 {
			values, err := readMathTypedMemory[float32](strided, 6)
			if err != nil {
				t.Fatal(err)
			}
			for i, value := range values {
				stridedResult[i] = float64(value)
			}
		} else {
			stridedResult, err = readMathTypedMemory[float64](strided, 6)
			if err != nil {
				t.Fatal(err)
			}
		}
		for b := 0; b < 2; b++ {
			for d := 0; d < 2; d++ {
				want := 5 * math.Sqrt2 * float64(1+2*b+d) * scale
				index := b + 4*d
				if math.IsInf(stridedResult[index], 0) || math.IsNaN(stridedResult[index]) || math.Abs((stridedResult[index]-want)/want) > 1e-6 {
					t.Fatalf("strided multi-mode L2 type %v [%d] = %v, want %v", dtype, index, stridedResult[index], want)
				}
			}
		}
		if stridedResult[2] != 77 || stridedResult[3] != 77 {
			t.Fatal("strided multi-mode L2 overwrote padding")
		}
	}
}

func TestCuTensorNativeConcurrentHandles(t *testing.T) {
	type worker struct {
		handle *CuTensorHandle
		input  *memory.Memory
		output *memory.Memory
		want   float64
	}
	inputDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 3}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	outputDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{1}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	const workers = 4
	items := make([]worker, workers)
	for i := range items {
		input, err := memory.AllocDeviceOnlyOnDevice(6*4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := input.Free(); err != nil {
				t.Error(err)
			}
		})
		output, err := memory.AllocDeviceOnlyOnDevice(4, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := output.Free(); err != nil {
				t.Error(err)
			}
		})
		handle, err := CreateNativeCuTensorHandleOnDevice(0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := handle.Destroy(); err != nil {
				t.Error(err)
			}
		})
		value := float32(i + 1)
		if err := writeMathTypedMemory(input, []float32{3 * value, 4 * value, 0, 0, 0, 0}); err != nil {
			t.Fatal(err)
		}
		items[i] = worker{handle, input, output, float64(5 * value)}
	}
	start := make(chan struct{})
	results := make(chan error, workers)
	for _, item := range items {
		go func(item worker) {
			<-start
			for range 10 {
				if err := item.handle.TensorReduce(1, item.input, inputDesc, 0, item.output, outputDesc, []int{0, 1}, TensorReduceNorm2); err != nil {
					results <- err
					return
				}
				got, err := readMathTypedMemory[float32](item.output, 1)
				if err != nil {
					results <- err
					return
				}
				if got[0] != float32(item.want) {
					results <- fmt.Errorf("concurrent norm = %v, want %v", got[0], item.want)
					return
				}
				if err := item.handle.TensorReduce(1, item.input, inputDesc, 0, item.output, outputDesc, []int{0, 1}, TensorReduceSum); err != nil {
					results <- err
					return
				}
				got, err = readMathTypedMemory[float32](item.output, 1)
				if err != nil {
					results <- err
					return
				}
				if float64(got[0]) != item.want*7/5 {
					results <- fmt.Errorf("concurrent sum = %v, want %v", got[0], item.want*7/5)
					return
				}
			}
			results <- nil
		}(item)
	}
	close(start)
	for range workers {
		if err := <-results; err != nil {
			t.Error(err)
		}
	}
}

func TestCuTensorNativeAsyncConcurrentHandles(t *testing.T) {
	inputDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 3}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	outputDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{1}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	type worker struct {
		handle *CuTensorHandle
		stream *streams.NativeStream
		input  *memory.Memory
		output *memory.Memory
		value  float32
	}
	const workers = 4
	items := make([]worker, workers)
	for i := range items {
		input, err := memory.AllocDeviceOnlyOnDevice(24, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := input.Free(); err != nil {
				t.Error(err)
			}
		})
		output, err := memory.AllocDeviceOnlyOnDevice(4, 0)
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
		handle, err := CreateNativeCuTensorHandleOnDevice(0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := handle.Destroy(); err != nil {
				t.Error(err)
			}
		})
		value := float32(i + 1)
		if err := writeMathTypedMemory(input, []float32{3 * value, 4 * value, 0, 0, 0, 0}); err != nil {
			t.Fatal(err)
		}
		items[i] = worker{handle, stream, input, output, value}
	}
	start := make(chan struct{})
	results := make(chan error, workers)
	for _, item := range items {
		go func(item worker) {
			<-start
			for range 5 {
				for _, test := range []struct {
					op   TensorReduction
					want float32
				}{{TensorReduceSum, 7 * item.value}, {TensorReduceNorm2, 5 * item.value}} {
					if err := item.handle.TensorReduceAsync(item.stream, 1, item.input, inputDesc, 0, item.output, outputDesc, []int{0, 1}, test.op); err != nil {
						results <- err
						return
					}
					if err := item.handle.Synchronize(); err != nil {
						results <- err
						return
					}
					got, err := readMathTypedMemory[float32](item.output, 1)
					if err != nil {
						results <- err
						return
					}
					if got[0] != test.want {
						results <- fmt.Errorf("concurrent async reduction = %v, want %v", got[0], test.want)
						return
					}
				}
			}
			results <- nil
		}(item)
	}
	close(start)
	for range workers {
		if err := <-results; err != nil {
			t.Error(err)
		}
	}
}

func TestCuTensorNativeAsyncConcurrentContractions(t *testing.T) {
	desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	type worker struct {
		handle                        *CuTensorHandle
		stream                        *streams.NativeStream
		plan                          *TensorPlan
		source, left, right, out, dst *memory.Memory
		value                         float32
	}
	const workers = 4
	items := make([]worker, workers)
	for i := range items {
		alloc := func(values []float32) *memory.Memory {
			t.Helper()
			buffer, err := memory.AllocDeviceOnlyOnDevice(16, 0)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := buffer.Free(); err != nil {
					t.Error(err)
				}
			})
			if err := writeMathTypedMemory(buffer, values); err != nil {
				t.Fatal(err)
			}
			return buffer
		}
		value := float32(i + 1)
		item := worker{
			source: alloc([]float32{value, 2 * value, 3 * value, 4 * value}),
			left:   alloc([]float32{0, 0, 0, 0}),
			right:  alloc([]float32{1, 2, 3, 4}),
			out:    alloc([]float32{0, 0, 0, 0}),
			dst:    alloc([]float32{0, 0, 0, 0}),
			value:  value,
		}
		item.stream, err = streams.NewNativeStream(0, streams.StreamNonBlocking)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := item.stream.Close(); err != nil {
				t.Error(err)
			}
		})
		item.handle, err = CreateNativeCuTensorHandleOnDevice(0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := item.handle.Destroy(); err != nil {
				t.Error(err)
			}
		})
		item.plan, err = item.handle.CreateContractionPlan(desc, []int{0, 1}, desc, []int{1, 2}, desc, []int{0, 2}, ContractionAlgoDefault)
		if err != nil {
			t.Fatal(err)
		}
		items[i] = item
	}
	start := make(chan struct{})
	results := make(chan error, workers)
	for _, item := range items {
		go func(item worker) {
			<-start
			for iteration := range 6 {
				if err := item.stream.CopyAsync(item.left, item.source, 16); err != nil {
					results <- err
					return
				}
				var err error
				if iteration%2 == 0 {
					err = item.handle.ExecuteContractionPlanAsync(item.stream, item.plan, 1, item.left, item.right, 0, item.out)
				} else {
					err = item.handle.TensorContractionAsync(item.stream, 1, item.left, desc, []int{0, 1}, item.right, desc, []int{1, 2}, 0, item.out, desc, []int{0, 2}, ContractionAlgoDefault)
				}
				if err != nil {
					results <- err
					return
				}
				if err := item.stream.CopyAsync(item.dst, item.out, 16); err != nil {
					results <- err
					return
				}
				if err := item.handle.Synchronize(); err != nil {
					results <- err
					return
				}
				got, err := readMathTypedMemory[float32](item.dst, 4)
				if err != nil {
					results <- err
					return
				}
				for i, want := range []float32{7 * item.value, 10 * item.value, 15 * item.value, 22 * item.value} {
					if got[i] != want {
						results <- fmt.Errorf("concurrent async contraction[%d] = %v, want %v", i, got[i], want)
						return
					}
				}
			}
			results <- nil
		}(item)
	}
	close(start)
	for range workers {
		if err := <-results; err != nil {
			t.Error(err)
		}
	}
}

func TestCuTensorNativeStridedOperations(t *testing.T) {
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	custom := func(dims, strides []int) *CuTensorDescriptor {
		t.Helper()
		desc, err := CreateNativeStridedCuTensorDescriptor(TensorFloat32, dims, strides)
		if err != nil {
			t.Fatal(err)
		}
		return desc
	}
	alloc := func(values []float32) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(len(values)*4), 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		if err := writeMathTypedMemory(buffer, values); err != nil {
			t.Fatal(err)
		}
		return buffer
	}
	check := func(buffer *memory.Memory, want []float32) {
		t.Helper()
		got, err := readMathTypedMemory[float32](buffer, len(want))
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range want {
			if got[i] != value {
				t.Fatalf("strided result[%d] = %v, want %v", i, got[i], value)
			}
		}
	}
	inputDesc := custom([]int{2, 3}, []int{5, 1})
	outputDesc := custom([]int{2, 3}, []int{1, 4})
	input := alloc([]float32{1, 2, 3, 77, 77, 4, 5, 6})
	output := alloc([]float32{77, 77, 77, 77, 77, 77, 77, 77, 77, 77})
	backend, err := handle.TensorCopyWithBackend(2, input, inputDesc, output, outputDesc)
	if err != nil || backend != ImplementationModeNativeCUDA {
		t.Fatalf("strided copy backend = %q, error = %v", backend, err)
	}
	check(output, []float32{2, 8, 77, 77, 4, 10, 77, 77, 6, 12})
	if err := handle.TensorElementwiseAdd(1, input, inputDesc, 1, input, inputDesc, 0, output, outputDesc); err != nil {
		t.Fatalf("strided addition: %v", err)
	}
	check(output, []float32{2, 8, 77, 77, 4, 10, 77, 77, 6, 12})
	reducedDesc := custom([]int{2}, []int{2})
	reduced := alloc([]float32{0, 77, 0})
	if err := handle.TensorReduce(1, input, inputDesc, 0, reduced, reducedDesc, []int{1}, TensorReduceSum); err != nil {
		t.Fatalf("strided reduction: %v", err)
	}
	check(reduced, []float32{6, 77, 15})
	if err := handle.TensorReduce(1, input, inputDesc, 0, reduced, reducedDesc, []int{1}, TensorReduceNorm2); err != nil {
		t.Fatalf("strided partial L2: %v", err)
	}
	l2, err := readMathTypedMemory[float32](reduced, 3)
	if err != nil || math.IsNaN(float64(l2[0])) || math.IsNaN(float64(l2[2])) || math.Abs(float64(l2[0])-math.Sqrt(14)) > 1e-6 || l2[1] != 77 || math.Abs(float64(l2[2])-math.Sqrt(77)) > 1e-6 {
		t.Fatalf("strided partial L2 = %v, error %v", l2, err)
	}
	if err := handle.TensorReduce(2, input, inputDesc, 3, reduced, reducedDesc, []int{1}, TensorReduceNorm2); err != nil {
		t.Fatalf("scaled strided partial L2: %v", err)
	}
	scaled, err := readMathTypedMemory[float32](reduced, 3)
	if err != nil || math.IsNaN(float64(scaled[0])) || math.IsNaN(float64(scaled[2])) || math.Abs(float64(scaled[0])-5*math.Sqrt(14)) > 1e-5 || scaled[1] != 77 || math.Abs(float64(scaled[2])-5*math.Sqrt(77)) > 1e-5 {
		t.Fatalf("scaled strided partial L2 = %v, error %v", scaled, err)
	}
	scalarDesc := custom([]int{1}, []int{2})
	scalar := alloc([]float32{0})
	if err := handle.TensorReduce(1, input, inputDesc, 0, scalar, scalarDesc, []int{0, 1}, TensorReduceNorm2); err != nil {
		t.Fatalf("strided full L2: %v", err)
	}
	fullL2, err := readMathTypedMemory[float32](scalar, 1)
	if err != nil || math.IsNaN(float64(fullL2[0])) || math.Abs(float64(fullL2[0])-math.Sqrt(91)) > 1e-6 {
		t.Fatalf("strided full L2 = %v, error %v", fullL2, err)
	}
	short := alloc([]float32{0, 0, 0, 0, 0, 0})
	if err := handle.TensorCopy(1, short, inputDesc, output, outputDesc); err == nil {
		t.Fatal("strided input must include padding in its allocation")
	}
	if err := handle.TensorCopy(1, input, inputDesc, short, outputDesc); err == nil {
		t.Fatal("strided output must include padding in its allocation")
	}
	rightDesc := custom([]int{3, 2}, []int{3, 1})
	productDesc := custom([]int{2, 2}, []int{3, 1})
	right := alloc([]float32{7, 8, 77, 9, 10, 77, 11, 12})
	product := alloc([]float32{0, 0, 77, 0, 0})
	plan, err := handle.CreateContractionPlan(inputDesc, []int{0, 1}, rightDesc, []int{1, 2}, productDesc, []int{0, 2}, ContractionAlgoDefault)
	if err != nil {
		t.Fatalf("strided contraction plan: %v", err)
	}
	if err := handle.ExecuteContractionPlan(plan, 1, input, right, 0, product); err != nil {
		t.Fatalf("strided contraction: %v", err)
	}
	check(product, []float32{58, 64, 77, 139, 154})
}

func TestCuTensorNativeAsyncPermutation(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	devices, err := cuda.GetDevices()
	if err != nil {
		t.Fatal(err)
	}
	if len(devices) == 0 || devices[0].Properties.Major < 7 {
		t.Skip("the delay kernel requires compute capability 7.0 or newer")
	}
	inputDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 3}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	outputDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{3, 2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	alloc := func() *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(24, 0)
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
	if err := writeMathTypedMemory(input, []float32{1, 2, 3, 4, 5, 6}); err != nil {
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
	module, err := kernels.LoadPTX(0, nativeTestDelayPTX)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := module.Close(); err != nil {
			t.Error(err)
		}
	})
	delay, err := module.Function("wait_ticks")
	if err != nil {
		t.Fatal(err)
	}
	event, err := streams.NewNativeEvent(0, streams.NativeEventDisableTiming)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := event.Close(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := handle.TensorPermuteAsync(nil, 1, input, inputDesc, output, outputDesc, []int{1, 0}); err == nil {
		t.Fatal("nil stream must fail")
	}
	if err := handle.TensorPermuteAsync(stream, 1, input, inputDesc, output, outputDesc, []int{0, 0}); err == nil {
		t.Fatal("invalid permutation must fail")
	}
	if err := handle.TensorPermuteAsync(stream, 1, input, inputDesc, input, outputDesc, []int{1, 0}); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("aliased permutation error = %v", err)
	}
	legacy, err := createDeterministicCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := legacy.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := legacy.TensorPermuteAsync(stream, 1, input, inputDesc, output, outputDesc, []int{1, 0}); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("legacy handle error = %v", err)
	}
	if internal.GetCudaDeviceCount() > 1 {
		other, err := streams.NewNativeStream(1, streams.StreamNonBlocking)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := other.Close(); err != nil {
				t.Error(err)
			}
		})
		if err := handle.TensorPermuteAsync(other, 1, input, inputDesc, output, outputDesc, []int{1, 0}); err == nil {
			t.Fatal("stream on another device must fail")
		}
	} else {
		t.Log("cross-device stream check requires a second GPU")
	}
	if err := handle.TensorPermute(1, input, inputDesc, output, outputDesc, []int{1, 0}); err != nil {
		t.Fatal(err)
	}
	if err := delay.Launch(stream, kernels.Dim3{X: 1, Y: 1, Z: 1}, kernels.Dim3{X: 1, Y: 1, Z: 1}, 0, kernels.Uint64Arg(1_000_000_000)); err != nil {
		t.Fatal(err)
	}
	if err := event.Record(stream); err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorPermuteAsync(stream, 2, input, inputDesc, output, outputDesc, []int{1, 0}); err != nil {
		t.Fatal(err)
	}
	complete, err := event.Query()
	if err != nil {
		t.Fatal(err)
	}
	if complete {
		t.Log("delay completed before the async latency check")
	} else {
		t.Log("async submission returned while earlier stream work was still pending")
	}
	if err := input.Free(); err == nil {
		t.Fatal("asynchronous permutation must retain input")
	}
	if err := output.Free(); err == nil {
		t.Fatal("asynchronous permutation must retain output")
	}
	if err := stream.Close(); !errors.Is(err, streams.ErrNativeStreamInUse) {
		t.Fatalf("stream closed while retained: %v", err)
	}
	if err := stream.CopyAsync(copied, output, 24); err != nil {
		t.Fatal(err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float32](copied, 6)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{2, 8, 4, 10, 6, 12} {
		if got[i] != want {
			t.Fatalf("asynchronous result[%d] = %v, want %v", i, got[i], want)
		}
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatalf("repeated synchronization: %v", err)
	}
	if err := handle.TensorPermuteAsync(stream, 1, input, inputDesc, output, outputDesc, []int{1, 0}); err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorPermute(1, input, inputDesc, output, outputDesc, []int{1, 0}); err != nil {
		t.Fatalf("later operation failed to drain pending work: %v", err)
	}
	if handle.pending != nil {
		t.Fatal("later operation left pending work")
	}
	if err := handle.TensorPermuteAsync(stream, 1, input, inputDesc, output, outputDesc, []int{1, 0}); err != nil {
		t.Fatal(err)
	}
	if err := handle.Destroy(); err != nil {
		t.Fatalf("destroy with pending work: %v", err)
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("stream remains retained after synchronization: %v", err)
	}
	handle, err = CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorPermuteAsync(stream, 1, input, inputDesc, output, outputDesc, []int{1, 0}); !errors.Is(err, streams.ErrNativeStreamClosed) {
		t.Errorf("closed stream error = %v", err)
	}
	if err := handle.Destroy(); err != nil {
		t.Error(err)
	}
}

func TestCuTensorNativeAsyncCopy(t *testing.T) {
	inputDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 3}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	outputDesc, err := CreateNativeStridedCuTensorDescriptor(TensorFloat32, []int{2, 3}, []int{1, 3})
	if err != nil {
		t.Fatal(err)
	}
	reshape, err := CreateCuTensorDescriptor(TensorFloat32, []int{6}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	input, err := memory.AllocDeviceOnlyOnDevice(24, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	})
	output, err := memory.AllocDeviceOnlyOnDevice(32, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := output.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := writeMathTypedMemory(input, []float32{1, 2, 3, 4, 5, 6}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(output, []float32{99, 99, 99, 99, 99, 99, 99, 99}); err != nil {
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
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := handle.TensorCopyAsync(stream, 2, input, inputDesc, output, reshape); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("reshape error = %v", err)
	}
	if err := handle.TensorCopyAsync(stream, 2, input, inputDesc, input, inputDesc); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("in-place copy error = %v", err)
	}
	if err := handle.TensorCopyAsync(stream, 2, input, inputDesc, output, outputDesc); err != nil {
		t.Fatal(err)
	}
	if err := stream.Close(); !errors.Is(err, streams.ErrNativeStreamInUse) {
		t.Fatalf("retained stream close error = %v", err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[float32](output, 8)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{2, 8, 99, 4, 10, 99, 6, 12} {
		if got[i] != want {
			t.Fatalf("strided copy result[%d] = %v, want %v", i, got[i], want)
		}
	}
}

func TestCuTensorNativeAsyncElementwise(t *testing.T) {
	t.Run("float32", func(t *testing.T) {
		testCuTensorNativeAsyncElementwise[float32](t, TensorFloat32, 4)
	})
	t.Run("float64", func(t *testing.T) {
		testCuTensorNativeAsyncElementwise[float64](t, TensorFloat64, 8)
	})
}

func testCuTensorNativeAsyncElementwise[T ~float32 | ~float64](t *testing.T, dataType TensorDataType, size int64) {
	t.Helper()
	row, err := CreateCuTensorDescriptor(dataType, []int{2, 2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	col, err := CreateCuTensorDescriptor(dataType, []int{2, 2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	padded, err := CreateNativeStridedCuTensorDescriptor(dataType, []int{2, 2}, []int{3, 1})
	if err != nil {
		t.Fatal(err)
	}
	invalid, err := CreateCuTensorDescriptor(dataType, []int{4}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	alloc := func(values []T) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(len(values))*size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		if err := writeMathTypedMemory(buffer, values); err != nil {
			t.Fatal(err)
		}
		return buffer
	}
	source := alloc([]T{1, 2, 3, 4})
	a := alloc([]T{0, 0, 0, 0})
	b := alloc([]T{2, 4, 3, 5})
	out := alloc([]T{1, 1, 99, 1, 1})
	result := alloc([]T{0, 0, 0, 0, 0})
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := handle.TensorElementwiseAddAsync(nil, 2, a, row, 3, b, col, 4, out, padded); err == nil {
		t.Fatal("nil stream must fail")
	}
	if err := handle.TensorElementwiseAddAsync(stream, 2, a, invalid, 3, b, col, 4, out, padded); err == nil {
		t.Fatal("incompatible shapes must fail")
	}
	if err := handle.TensorElementwiseAddAsync(stream, 2, a, nil, 3, b, col, 4, out, padded); err == nil {
		t.Fatal("nil descriptor must fail")
	}
	if err := handle.TensorElementwiseMulAsync(stream, 2, a, row, 3, b, col, 4, a, row); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("aliased output error = %v", err)
	}
	legacy, err := createDeterministicCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := legacy.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := legacy.TensorElementwiseAddAsync(stream, 2, a, row, 3, b, col, 4, out, padded); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("legacy handle error = %v", err)
	}
	if err := handle.TensorElementwiseAdd(2, a, row, 3, b, col, 4, out, padded); err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorElementwiseMul(2, a, row, 3, b, col, 4, out, padded); err != nil {
		t.Fatal(err)
	}
	devices, err := cuda.GetDevices()
	if err != nil {
		t.Fatal(err)
	}
	var delay *kernels.NativeFunction
	var event *streams.NativeEvent
	if len(devices) > 0 && devices[0].Properties.Major >= 7 {
		module, err := kernels.LoadPTX(0, nativeTestDelayPTX)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := module.Close(); err != nil {
				t.Error(err)
			}
		})
		delay, err = module.Function("wait_ticks")
		if err != nil {
			t.Fatal(err)
		}
		event, err = streams.NewNativeEvent(0, streams.NativeEventDisableTiming)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := event.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	for _, test := range []struct {
		name string
		want []T
		run  func() error
	}{
		{"add", []T{12, 17, 99, 22, 27}, func() error {
			return handle.TensorElementwiseAddAsync(stream, 2, a, row, 3, b, col, 4, out, padded)
		}},
		{"multiply", []T{16, 40, 99, 76, 124}, func() error {
			return handle.TensorElementwiseMulAsync(stream, 2, a, row, 3, b, col, 4, out, padded)
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if err := writeMathTypedMemory(out, []T{1, 1, 99, 1, 1}); err != nil {
				t.Fatal(err)
			}
			if err := writeMathTypedMemory(a, []T{0, 0, 0, 0}); err != nil {
				t.Fatal(err)
			}
			if delay != nil {
				if err := delay.Launch(stream, kernels.Dim3{X: 1, Y: 1, Z: 1}, kernels.Dim3{X: 1, Y: 1, Z: 1}, 0, kernels.Uint64Arg(1_000_000_000)); err != nil {
					t.Fatal(err)
				}
				if err := event.Record(stream); err != nil {
					t.Fatal(err)
				}
			}
			if err := stream.CopyAsync(a, source, 4*size); err != nil {
				t.Fatal(err)
			}
			if err := test.run(); err != nil {
				t.Fatal(err)
			}
			if event != nil {
				complete, err := event.Query()
				if err != nil {
					t.Fatal(err)
				}
				if complete {
					t.Log("delay completed before the async latency check")
				} else {
					t.Log("async submission returned while earlier stream work was still pending")
				}
			}
			if err := b.Free(); err == nil {
				t.Fatal("input must be retained")
			}
			if err := out.Free(); err == nil {
				t.Fatal("output must be retained")
			}
			if err := stream.Close(); !errors.Is(err, streams.ErrNativeStreamInUse) {
				t.Fatalf("stream close error = %v", err)
			}
			if err := stream.CopyAsync(result, out, 5*size); err != nil {
				t.Fatal(err)
			}
			if err := handle.Synchronize(); err != nil {
				t.Fatal(err)
			}
			got, err := readMathTypedMemory[T](result, len(test.want))
			if err != nil {
				t.Fatal(err)
			}
			for i, want := range test.want {
				if got[i] != want {
					t.Fatalf("result[%d] = %v, want %v", i, got[i], want)
				}
			}
		})
	}
	if err := stream.Close(); err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorElementwiseAddAsync(stream, 2, a, row, 3, b, col, 4, out, padded); !errors.Is(err, streams.ErrNativeStreamClosed) {
		t.Fatalf("closed stream error = %v", err)
	}
}

func TestCuTensorNativeAsyncContraction(t *testing.T) {
	t.Run("float32", func(t *testing.T) {
		testCuTensorNativeAsyncContraction[float32](t, TensorFloat32, 4)
	})
	t.Run("float64", func(t *testing.T) {
		testCuTensorNativeAsyncContraction[float64](t, TensorFloat64, 8)
	})
}

func testCuTensorNativeAsyncContraction[T ~float32 | ~float64](t *testing.T, dataType TensorDataType, size int64) {
	t.Helper()
	desc := func(dim []int, layout TensorLayout) *CuTensorDescriptor {
		t.Helper()
		result, err := CreateCuTensorDescriptor(dataType, dim, layout)
		if err != nil {
			t.Fatal(err)
		}
		return result
	}
	leftDesc := desc([]int{2, 3}, TensorLayoutRowMajor)
	rightDesc := desc([]int{3, 2}, TensorLayoutColMajor)
	outputDesc, err := CreateNativeStridedCuTensorDescriptor(dataType, []int{2, 2}, []int{3, 1})
	if err != nil {
		t.Fatal(err)
	}
	alloc := func(values []T) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(len(values))*size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		if err := writeMathTypedMemory(buffer, values); err != nil {
			t.Fatal(err)
		}
		return buffer
	}
	source := alloc([]T{1, 2, 3, 4, 5, 6})
	left := alloc([]T{0, 0, 0, 0, 0, 0})
	right := alloc([]T{7, 9, 11, 8, 10, 12})
	output := alloc([]T{1, 1, 99, 1, 1})
	copyOut := alloc([]T{0, 0, 0, 0, 0})
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	plan, err := handle.CreateContractionPlan(leftDesc, []int{0, 1}, rightDesc, []int{1, 2}, outputDesc, []int{0, 2}, ContractionAlgoDefault)
	if err != nil {
		t.Fatal(err)
	}
	other, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := other.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := handle.ExecuteContractionPlanAsync(nil, plan, 2, left, right, 3, output); err == nil {
		t.Fatal("nil stream must fail")
	}
	if err := handle.ExecuteContractionPlanAsync(stream, nil, 2, left, right, 3, output); err == nil {
		t.Fatal("nil plan must fail")
	}
	if err := other.ExecuteContractionPlanAsync(stream, plan, 2, left, right, 3, output); err == nil {
		t.Fatal("plan from another handle must fail")
	}
	if err := handle.ExecuteContractionPlanAsync(stream, plan, 2, left, right, 3, left); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("aliased output error = %v", err)
	}
	temporary := func(s *streams.NativeStream, result *memory.Memory, algorithm ContractionAlgorithm) error {
		return handle.TensorContractionAsync(s, 2, left, leftDesc, []int{0, 1}, right, rightDesc, []int{1, 2}, 3, result, outputDesc, []int{0, 2}, algorithm)
	}
	if err := temporary(nil, output, ContractionAlgoDefault); err == nil {
		t.Fatal("temporary contraction with nil stream must fail")
	}
	if err := temporary(stream, output, ContractionAlgoGEMM); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("unsupported algorithm error = %v", err)
	}
	if err := temporary(stream, left, ContractionAlgoDefault); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("temporary contraction aliased output error = %v", err)
	}
	closedStream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	if err := closedStream.Close(); err != nil {
		t.Fatal(err)
	}
	if err := temporary(closedStream, output, ContractionAlgoDefault); !errors.Is(err, streams.ErrNativeStreamClosed) {
		t.Fatalf("temporary contraction with closed stream error = %v", err)
	}
	if err := handle.ExecuteContractionPlan(plan, 2, left, right, 3, output); err != nil {
		t.Fatal(err)
	}
	devices, err := cuda.GetDevices()
	if err != nil {
		t.Fatal(err)
	}
	var delay *kernels.NativeFunction
	var event *streams.NativeEvent
	if len(devices) > 0 && devices[0].Properties.Major >= 7 {
		module, err := kernels.LoadPTX(0, nativeTestDelayPTX)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := module.Close(); err != nil {
				t.Error(err)
			}
		})
		delay, err = module.Function("wait_ticks")
		if err != nil {
			t.Fatal(err)
		}
		event, err = streams.NewNativeEvent(0, streams.NativeEventDisableTiming)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := event.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	for iteration := range 3 {
		if err := writeMathTypedMemory(left, []T{0, 0, 0, 0, 0, 0}); err != nil {
			t.Fatal(err)
		}
		if err := writeMathTypedMemory(output, []T{1, 1, 99, 1, 1}); err != nil {
			t.Fatal(err)
		}
		if delay != nil {
			if err := delay.Launch(stream, kernels.Dim3{X: 1, Y: 1, Z: 1}, kernels.Dim3{X: 1, Y: 1, Z: 1}, 0, kernels.Uint64Arg(1_000_000_000)); err != nil {
				t.Fatal(err)
			}
			if err := event.Record(stream); err != nil {
				t.Fatal(err)
			}
		}
		if err := stream.CopyAsync(left, source, 6*size); err != nil {
			t.Fatal(err)
		}
		if iteration == 2 {
			err = temporary(stream, output, ContractionAlgoDefault)
		} else {
			err = handle.ExecuteContractionPlanAsync(stream, plan, 2, left, right, 3, output)
		}
		if err != nil {
			t.Fatal(err)
		}
		if event != nil {
			complete, err := event.Query()
			if err != nil {
				t.Fatal(err)
			}
			if complete {
				t.Log("delay completed before the async latency check")
			} else {
				t.Log("async contraction returned while earlier stream work was pending")
			}
		}
		for _, buffer := range []*memory.Memory{left, right, output} {
			if err := buffer.Free(); err == nil {
				t.Fatal("pending contraction must retain its buffers")
			}
		}
		if err := stream.Close(); !errors.Is(err, streams.ErrNativeStreamInUse) {
			t.Fatalf("retained stream close error = %v", err)
		}
		if err := stream.CopyAsync(copyOut, output, 5*size); err != nil {
			t.Fatal(err)
		}
		if iteration == 1 {
			err = plan.Destroy()
		} else {
			err = handle.Synchronize()
		}
		if err != nil {
			t.Fatal(err)
		}
		got, err := readMathTypedMemory[T](copyOut, 5)
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range []T{119, 131, 99, 281, 311} {
			if got[i] != want {
				t.Fatalf("result[%d] = %v, want %v", i, got[i], want)
			}
		}
	}
	if err := handle.ExecuteContractionPlanAsync(stream, plan, 1, left, right, 0, output); err == nil {
		t.Fatal("destroyed plan must fail")
	}
}

func TestCuTensorNativeAsyncReduction(t *testing.T) {
	t.Run("float32", func(t *testing.T) {
		testCuTensorNativeAsyncReduction[float32](t, TensorFloat32, 4)
	})
	t.Run("float64", func(t *testing.T) {
		testCuTensorNativeAsyncReduction[float64](t, TensorFloat64, 8)
	})
}

func testCuTensorNativeAsyncReduction[T ~float32 | ~float64](t *testing.T, dataType TensorDataType, size int64) {
	t.Helper()
	inputDesc, err := CreateCuTensorDescriptor(dataType, []int{2, 3}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	outputDesc, err := CreateNativeStridedCuTensorDescriptor(dataType, []int{2}, []int{2})
	if err != nil {
		t.Fatal(err)
	}
	scalarDesc, err := CreateCuTensorDescriptor(dataType, []int{1}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	alloc := func(values []T) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(len(values))*size, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		if err := writeMathTypedMemory(buffer, values); err != nil {
			t.Fatal(err)
		}
		return buffer
	}
	source := alloc([]T{-1, 2, -3, 4, -5, 6})
	input := alloc([]T{0, 0, 0, 0, 0, 0})
	output := alloc([]T{1, 99, 1})
	result := alloc([]T{0, 0, 0})
	scalar := alloc([]T{1})
	paddedInput := alloc([]T{3, 4, 0, 99, 0, 0, 12})
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := handle.TensorReduceAsync(nil, 3, input, inputDesc, 2, output, outputDesc, []int{1}, TensorReduceSum); err == nil {
		t.Fatal("nil stream must fail")
	}
	if err := handle.TensorReduceAsync(stream, 3, input, inputDesc, 2, output, outputDesc, []int{1, 1}, TensorReduceSum); err == nil {
		t.Fatal("duplicate modes must fail")
	}
	if err := handle.TensorReduceAsync(stream, 3, input, inputDesc, 2, output, outputDesc, []int{1}, TensorReduceAll); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("unsupported reduction error = %v", err)
	}
	if err := handle.TensorReduceAsync(stream, 3, input, inputDesc, 2, input, outputDesc, []int{1}, TensorReduceSum); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("aliased output error = %v", err)
	}
	if err := handle.TensorReduce(3, input, inputDesc, 2, output, outputDesc, []int{1}, TensorReduceSum); err != nil {
		t.Fatal(err)
	}
	devices, err := cuda.GetDevices()
	if err != nil {
		t.Fatal(err)
	}
	var delay *kernels.NativeFunction
	var event *streams.NativeEvent
	if len(devices) > 0 && devices[0].Properties.Major >= 7 {
		module, err := kernels.LoadPTX(0, nativeTestDelayPTX)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := module.Close(); err != nil {
				t.Error(err)
			}
		})
		delay, err = module.Function("wait_ticks")
		if err != nil {
			t.Fatal(err)
		}
		event, err = streams.NewNativeEvent(0, streams.NativeEventDisableTiming)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := event.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	for _, test := range []struct {
		name string
		op   TensorReduction
		want []T
	}{
		{"sum", TensorReduceSum, []T{-4, 99, 17}},
		{"mean", TensorReduceMean, []T{0, 99, 7}},
		{"min", TensorReduceMin, []T{-7, 99, -13}},
		{"max", TensorReduceMax, []T{8, 99, 20}},
		{"l1", TensorReduceNorm1, []T{20, 99, 47}},
		{"l2", TensorReduceNorm2, []T{T(3*math.Sqrt(14) + 2), 99, T(3*math.Sqrt(77) + 2)}},
		{"infinity", TensorReduceNormInf, []T{11, 99, 20}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if err := writeMathTypedMemory(input, []T{0, 0, 0, 0, 0, 0}); err != nil {
				t.Fatal(err)
			}
			if err := writeMathTypedMemory(output, []T{1, 99, 1}); err != nil {
				t.Fatal(err)
			}
			if (test.op == TensorReduceSum || test.op == TensorReduceNorm2) && delay != nil {
				if err := delay.Launch(stream, kernels.Dim3{X: 1, Y: 1, Z: 1}, kernels.Dim3{X: 1, Y: 1, Z: 1}, 0, kernels.Uint64Arg(1_000_000_000)); err != nil {
					t.Fatal(err)
				}
				if err := event.Record(stream); err != nil {
					t.Fatal(err)
				}
			}
			if err := stream.CopyAsync(input, source, 6*size); err != nil {
				t.Fatal(err)
			}
			if err := handle.TensorReduceAsync(stream, 3, input, inputDesc, 2, output, outputDesc, []int{1}, test.op); err != nil {
				t.Fatal(err)
			}
			if (test.op == TensorReduceSum || test.op == TensorReduceNorm2) && event != nil {
				complete, err := event.Query()
				if err != nil {
					t.Fatal(err)
				}
				if complete {
					t.Log("delay completed before the async latency check")
				} else {
					t.Log("async reduction returned while earlier stream work was pending")
				}
			}
			if err := output.Free(); err == nil {
				t.Fatal("pending reduction must retain its output")
			}
			if err := stream.Close(); !errors.Is(err, streams.ErrNativeStreamInUse) {
				t.Fatalf("retained stream close error = %v", err)
			}
			if err := stream.CopyAsync(result, output, 3*size); err != nil {
				t.Fatal(err)
			}
			if err := handle.Synchronize(); err != nil {
				t.Fatal(err)
			}
			got, err := readMathTypedMemory[T](result, len(test.want))
			if err != nil {
				t.Fatal(err)
			}
			for i, want := range test.want {
				if math.IsNaN(float64(got[i])) || math.Abs(float64(got[i]-want)) > 1e-5 {
					t.Fatalf("result[%d] = %v, want %v", i, got[i], want)
				}
			}
		})
	}
	if err := handle.TensorReduceAsync(stream, 3, source, inputDesc, 2, scalar, scalarDesc, []int{0, 1}, TensorReduceSum); err != nil {
		t.Fatal(err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathTypedMemory[T](scalar, 1)
	if err != nil || len(got) != 1 || got[0] != 11 {
		t.Fatalf("full reduction = %v, error = %v, want 11", got, err)
	}
	strided, err := CreateNativeStridedCuTensorDescriptor(dataType, []int{2, 3}, []int{4, 1})
	if err != nil {
		t.Fatal(err)
	}
	if err := writeMathTypedMemory(scalar, []T{T(math.NaN())}); err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorReduceAsync(stream, 1, paddedInput, strided, 0, scalar, scalarDesc, []int{0, 1}, TensorReduceNorm2); err != nil {
		t.Fatal(err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err = readMathTypedMemory[T](scalar, 1)
	if err != nil || len(got) != 1 || got[0] != 13 {
		t.Fatalf("strided full L2 = %v, error = %v, want 13", got, err)
	}
}

func TestCuTensorConcurrentNativePlanCache(t *testing.T) {
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	type result struct {
		plan *TensorPlan
		err  error
	}
	const workers = 16
	results := make(chan result, workers)
	for range workers {
		go func() {
			plan, err := handle.CreateContractionPlan(desc, []int{0, 1}, desc, []int{1, 2}, desc, []int{0, 2}, ContractionAlgoDefault)
			results <- result{plan, err}
		}()
	}
	var plan *TensorPlan
	for range workers {
		result := <-results
		if result.err != nil {
			t.Fatal(result.err)
		}
		if plan != nil && result.plan != plan {
			t.Fatal("concurrent native plan creation did not reuse the cached plan")
		}
		plan = result.plan
	}
}

func TestCuTensorLegacyRowMajorHostFallback(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	alloc := func(values []float32) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocWithTypeAndStream(nil, 16, memory.TypeHost)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		if err := writeMathFloat32Memory(buffer, values); err != nil {
			t.Fatal(err)
		}
		return buffer
	}
	a, b, out := alloc([]float32{1, 2, 3, 4}), alloc([]float32{5, 6, 7, 8}), alloc([]float32{0, 0, 0, 0})
	if err := handle.TensorElementwiseAdd(1, a, desc, 1, b, desc, 0, out, desc); err != nil {
		t.Fatal(err)
	}
	got, err := readMathFloat32Memory(out, 4)
	if err != nil || got[0] != 6 || got[1] != 8 || got[2] != 10 || got[3] != 12 {
		t.Fatalf("host addition = %v, error = %v", got, err)
	}
	plan, err := handle.CreateContractionPlan(desc, []int{0, 1}, desc, []int{1, 2}, desc, []int{0, 2}, ContractionAlgoDefault)
	if err != nil || plan == nil || plan.native {
		t.Fatalf("host fallback plan = %v, error = %v", plan, err)
	}
	if err := handle.ExecuteContractionPlan(plan, 1, a, b, 0, out); err != nil {
		t.Fatal(err)
	}
	got, err = readMathFloat32Memory(out, 4)
	if err != nil || got[0] != 19 || got[1] != 22 || got[2] != 43 || got[3] != 50 {
		t.Fatalf("host contraction = %v, error = %v", got, err)
	}
}

func TestCuTensorLegacyAliasedOperationsFallBack(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	reduced, err := CreateCuTensorDescriptor(TensorFloat32, []int{2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	alloc := func(values []float32) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(16, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		if err := writeMathFloat32Memory(buffer, values); err != nil {
			t.Fatal(err)
		}
		return buffer
	}
	a, b := alloc([]float32{1, 3, 2, 4}), alloc([]float32{5, 7, 6, 8})
	check := func(want []float32) {
		t.Helper()
		got, err := readMathFloat32Memory(a, len(want))
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range want {
			if got[i] != value {
				t.Fatalf("result[%d] = %v, want %v", i, got[i], value)
			}
		}
	}
	reset := func() {
		t.Helper()
		if err := writeMathFloat32Memory(a, []float32{1, 3, 2, 4}); err != nil {
			t.Fatal(err)
		}
	}
	backend, err := handle.TensorElementwiseAddWithBackend(1, a, desc, 1, b, desc, 0, a, desc)
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("aliased add backend = %q, error = %v", backend, err)
	}
	check([]float32{6, 10, 8, 12})
	reset()
	backend, err = handle.TensorElementwiseMulWithBackend(1, a, desc, 1, b, desc, 0, a, desc)
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("aliased multiply backend = %q, error = %v", backend, err)
	}
	check([]float32{5, 21, 12, 32})
	reset()
	backend, err = handle.TensorPermuteWithBackend(1, a, desc, a, desc, []int{1, 0})
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("aliased permutation backend = %q, error = %v", backend, err)
	}
	check([]float32{1, 2, 3, 4})
	reset()
	backend, err = handle.TensorReduceWithBackend(1, a, desc, 0, a, reduced, []int{1}, TensorReduceSum)
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("aliased reduction backend = %q, error = %v", backend, err)
	}
	check([]float32{3, 7})
	reset()
	out := alloc([]float32{0, 0, 0, 0})
	for _, test := range []struct {
		name string
		run  func() (LibraryImplementationMode, error)
		want []float32
	}{
		{"add", func() (LibraryImplementationMode, error) {
			return handle.TensorElementwiseAddWithBackend(1, a, desc, 1, b, desc, 0, out, desc)
		}, []float32{6, 10, 8, 12}},
		{"multiply", func() (LibraryImplementationMode, error) {
			return handle.TensorElementwiseMulWithBackend(1, a, desc, 1, b, desc, 0, out, desc)
		}, []float32{5, 21, 12, 32}},
	} {
		backend, err = test.run()
		if err != nil || backend != ImplementationModeNativeCUDA {
			t.Fatalf("native %s backend = %q, error = %v", test.name, backend, err)
		}
		got, err := readMathFloat32Memory(out, 4)
		if err != nil || !reflect.DeepEqual(got, test.want) {
			t.Fatalf("native %s = %v, error = %v", test.name, got, err)
		}
	}
	backend, err = handle.TensorCopyWithBackend(1, a, desc, out, desc)
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("legacy copy backend = %q, error = %v", backend, err)
	}
	backend, err = handle.TensorPermuteWithBackend(1, a, desc, out, desc, []int{1, 0})
	if err != nil || backend != ImplementationModeNativeCUDA {
		t.Fatalf("native permutation backend = %q, error = %v", backend, err)
	}
	got, err := readMathFloat32Memory(out, 4)
	if err != nil || !reflect.DeepEqual(got, []float32{1, 2, 3, 4}) {
		t.Fatalf("native permutation = %v, error = %v", got, err)
	}
	backend, err = handle.TensorReduceWithBackend(1, a, desc, 0, out, reduced, []int{1}, TensorReduceSum)
	if err != nil || backend != ImplementationModeNativeCUDA {
		t.Fatalf("native reduction backend = %q, error = %v", backend, err)
	}
	got, err = readMathFloat32Memory(out, 2)
	if err != nil || !reflect.DeepEqual(got, []float32{3, 7}) {
		t.Fatalf("native reduction = %v, error = %v", got, err)
	}
	backend, err = handle.TensorReduceWithBackend(1, a, desc, 0, out, reduced, []int{1}, TensorReduceMean)
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("legacy mean backend = %q, error = %v", backend, err)
	}
	got, err = readMathFloat32Memory(out, 2)
	if err != nil || !reflect.DeepEqual(got, []float32{1.5, 3.5}) {
		t.Fatalf("legacy mean = %v, error = %v", got, err)
	}
	backend, err = handle.TensorReduceWithBackend(1, nil, desc, 0, out, reduced, []int{1}, TensorReduceSum)
	if err == nil || backend != "" {
		t.Fatalf("invalid reduction backend = %q, error = %v", backend, err)
	}
	backend, err = handle.TensorPermuteWithBackend(1, a, desc, out, desc, []int{0, 0})
	if err == nil || backend != "" {
		t.Fatalf("invalid permutation backend = %q, error = %v", backend, err)
	}
	plan, err := handle.CreateContractionPlan(desc, []int{0, 1}, desc, []int{1, 2}, desc, []int{0, 2}, ContractionAlgoDefault)
	if err != nil || plan == nil || !plan.native {
		t.Fatalf("native plan = %v, error = %v", plan, err)
	}
	backend, err = handle.ExecuteContractionPlanWithBackend(plan, 1, a, b, 0, out)
	if err != nil || backend != ImplementationModeNativeCUDA {
		t.Fatalf("native contraction backend = %q, error = %v", backend, err)
	}
	got, err = readMathFloat32Memory(out, 4)
	if err != nil || !reflect.DeepEqual(got, []float32{19, 43, 22, 50}) {
		t.Fatalf("native contraction = %v, error = %v", got, err)
	}
	backend, err = handle.ExecuteContractionPlanWithBackend(plan, 1, a, b, 0, a)
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("aliased contraction backend = %q, error = %v", backend, err)
	}
	check([]float32{19, 43, 22, 50})
	reset()
	backend, err = handle.TensorContractionWithBackend(1, a, desc, []int{0, 1}, b, desc, []int{1, 2}, 0, out, desc, []int{0, 2}, ContractionAlgoDefault)
	if err != nil || backend != ImplementationModeNativeCUDA {
		t.Fatalf("native direct contraction backend = %q, error = %v", backend, err)
	}
	backend, err = handle.TensorContractionWithBackend(1, a, desc, []int{0, 1}, b, desc, []int{1, 2}, 0, a, desc, []int{0, 2}, ContractionAlgoDefault)
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("aliased direct contraction backend = %q, error = %v", backend, err)
	}
	check([]float32{19, 43, 22, 50})
}

func TestCuTensorNativeRowAndMixedLayouts(t *testing.T) {
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	descriptor := func(dims []int, layout TensorLayout) *CuTensorDescriptor {
		t.Helper()
		desc, err := CreateCuTensorDescriptor(TensorFloat32, dims, layout)
		if err != nil {
			t.Fatal(err)
		}
		return desc
	}
	alloc := func(values []float32) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(len(values)*4), 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		if err := writeMathFloat32Memory(buffer, values); err != nil {
			t.Fatal(err)
		}
		return buffer
	}
	check := func(buffer *memory.Memory, want []float32) {
		t.Helper()
		got, err := readMathFloat32Memory(buffer, len(want))
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range want {
			if got[i] != value {
				t.Fatalf("result[%d] = %v, want %v", i, got[i], value)
			}
		}
	}
	row, col := descriptor([]int{2, 3}, TensorLayoutRowMajor), descriptor([]int{2, 3}, TensorLayoutColMajor)
	a := alloc([]float32{-3, 0, 4, 4, -2, 6})
	b := alloc([]float32{1, 2, 3, 4, 5, 6})
	out := alloc([]float32{1, 1, 1, 1, 1, 1})
	if err := handle.TensorElementwiseAdd(2, a, row, 3, b, col, 4, out, row); err != nil {
		t.Fatal(err)
	}
	check(out, []float32{1, 13, 27, 18, 12, 34})
	if err := writeMathFloat32Memory(out, []float32{1, 1, 1, 1, 1, 1}); err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorElementwiseMul(2, a, row, 3, b, col, 4, out, row); err != nil {
		t.Fatal(err)
	}
	check(out, []float32{-14, 4, 124, 52, -44, 220})
	reduced := alloc([]float32{0, 0})
	if err := handle.TensorReduce(1, a, row, 0, reduced, descriptor([]int{2}, TensorLayoutRowMajor), []int{1}, TensorReduceSum); err != nil {
		t.Fatal(err)
	}
	check(reduced, []float32{1, 8})
	reducedDesc := descriptor([]int{2}, TensorLayoutRowMajor)
	for _, test := range []struct {
		op   TensorReduction
		want []float32
	}{
		{TensorReduceMean, []float32{11.0 / 3, 25.0 / 3}},
		{TensorReduceNorm1, []float32{17, 27}},
		{TensorReduceNormInf, []float32{11, 15}},
	} {
		if err := writeMathFloat32Memory(reduced, []float32{1, 1}); err != nil {
			t.Fatal(err)
		}
		if err := handle.TensorReduce(2, a, row, 3, reduced, reducedDesc, []int{1}, test.op); err != nil {
			t.Fatalf("reduction %v: %v", test.op, err)
		}
		got, err := readMathFloat32Memory(reduced, 2)
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range test.want {
			if math.Abs(float64(got[i]-want)) > 1e-5 {
				t.Fatalf("reduction %v result[%d] = %v, want %v", test.op, i, got[i], want)
			}
		}
	}
	scalar := descriptor([]int{1}, TensorLayoutRowMajor)
	for _, test := range []struct {
		op   TensorReduction
		want float32
	}{
		{TensorReduceSum, 21},
		{TensorReduceMean, 6},
		{TensorReduceNorm1, 41},
		{TensorReduceNormInf, 15},
	} {
		if err := writeMathFloat32Memory(reduced, []float32{1, 99}); err != nil {
			t.Fatal(err)
		}
		if err := handle.TensorReduce(2, a, row, 3, reduced, scalar, []int{0, 1}, test.op); err != nil {
			t.Fatalf("full reduction %v: %v", test.op, err)
		}
		got, err := readMathFloat32Memory(reduced, 2)
		if err != nil || math.Abs(float64(got[0]-test.want)) > 1e-5 || got[1] != 99 {
			t.Fatalf("full reduction %v = %v, want %v with untouched tail; error = %v", test.op, got, test.want, err)
		}
	}
	if err := handle.TensorPermute(1, a, row, out, descriptor([]int{3, 2}, TensorLayoutRowMajor), []int{1, 0}); err != nil {
		t.Fatal(err)
	}
	check(out, []float32{-3, 4, 0, -2, 4, 6})
	if err := handle.TensorCopy(2, a, row, out, col); err != nil {
		t.Fatal(err)
	}
	check(out, []float32{-6, 8, 0, -4, 8, 12})
	if err := handle.TensorCopy(1, a, row, a, row); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("native in-place copy error = %v", err)
	}
	if err := handle.TensorCopy(1, a, row, out, descriptor([]int{3, 2}, TensorLayoutRowMajor)); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("native reshape copy error = %v", err)
	}

	rowSquare := descriptor([]int{2, 2}, TensorLayoutRowMajor)
	colSquare := descriptor([]int{2, 2}, TensorLayoutColMajor)
	left := alloc([]float32{1, 2, 3, 4})
	right := alloc([]float32{5, 7, 6, 8})
	product := alloc([]float32{0, 0, 0, 0})
	plan, err := handle.CreateContractionPlan(rowSquare, []int{0, 1}, colSquare, []int{1, 2}, rowSquare, []int{0, 2}, ContractionAlgoDefault)
	if err != nil || plan == nil || !plan.native {
		t.Fatalf("mixed-layout native plan = %v, error = %v", plan, err)
	}
	if err := handle.ExecuteContractionPlan(plan, 1, left, right, 0, product); err != nil {
		t.Fatal(err)
	}
	check(product, []float32{19, 22, 43, 50})

	doubleDesc, err := CreateCuTensorDescriptor(TensorFloat64, []int{2, 2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	doubleBuffers := make([]*memory.Memory, 3)
	for i, values := range [][]float64{{1, 2, 3, 4}, {5, 6, 7, 8}, {0, 0, 0, 0}} {
		buffer, err := memory.AllocDeviceOnlyOnDevice(32, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		if err := writeMathFloat64Memory(buffer, values); err != nil {
			t.Fatal(err)
		}
		doubleBuffers[i] = buffer
	}
	if err := handle.TensorContraction(1, doubleBuffers[0], doubleDesc, []int{0, 1}, doubleBuffers[1], doubleDesc, []int{1, 2}, 0, doubleBuffers[2], doubleDesc, []int{0, 2}, ContractionAlgoDefault); err != nil {
		t.Fatal(err)
	}
	doubles, err := readMathFloat64Memory(doubleBuffers[2], 4)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{19, 22, 43, 50} {
		if doubles[i] != want {
			t.Fatalf("float64 result[%d] = %v, want %v", i, doubles[i], want)
		}
	}
}

func TestCuTensorNativeResultsAvailableToNonblockingStream(t *testing.T) {
	handle, err := CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	reducedDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	alloc := func(values []float32) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(int64(len(values)*4), 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		})
		if err := writeMathFloat32Memory(buffer, values); err != nil {
			t.Fatal(err)
		}
		return buffer
	}
	a := alloc([]float32{1, 3, 2, 4})
	b := alloc([]float32{1, 0, 0, 1})
	out := alloc([]float32{0, 0, 0, 0})
	zero := alloc([]float32{0, 0, 0, 0})
	result := alloc([]float32{0, 0, 0, 0})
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
	plan, err := handle.CreateContractionPlan(desc, []int{0, 1}, desc, []int{1, 2}, desc, []int{0, 2}, ContractionAlgoDefault)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		run  func() error
		want []float32
	}{
		{"add", func() error { return handle.TensorElementwiseAdd(1, a, desc, 1, b, desc, 0, out, desc) }, []float32{2, 3, 2, 5}},
		{"multiply", func() error { return handle.TensorElementwiseMul(1, a, desc, 1, b, desc, 0, out, desc) }, []float32{1, 0, 0, 4}},
		{"reduce", func() error { return handle.TensorReduce(1, a, desc, 0, out, reducedDesc, []int{1}, TensorReduceSum) }, []float32{3, 7}},
		{"permute", func() error { return handle.TensorPermute(1, a, desc, out, desc, []int{1, 0}) }, []float32{1, 2, 3, 4}},
		{"cached contraction", func() error { return handle.ExecuteContractionPlan(plan, 1, a, b, 0, out) }, []float32{1, 3, 2, 4}},
		{"temporary contraction", func() error {
			return handle.TensorContraction(1, a, desc, []int{0, 1}, b, desc, []int{1, 2}, 0, out, desc, []int{0, 2}, ContractionAlgoDefault)
		}, []float32{1, 3, 2, 4}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := test.run(); err != nil {
				t.Fatal(err)
			}
			if err := ctx.TransformAdd(stream, out, zero, result, len(test.want)); err != nil {
				t.Fatal(err)
			}
			if err := stream.Synchronize(); err != nil {
				t.Fatal(err)
			}
			got, err := readMathFloat32Memory(result, len(test.want))
			if err != nil {
				t.Fatal(err)
			}
			for i, want := range test.want {
				if got[i] != want {
					t.Fatalf("result[%d] = %v, want %v", i, got[i], want)
				}
			}
		})
	}
}

func TestCuTensorNativeDeviceAffinity(t *testing.T) {
	if err := ensureCudaReady(); err != nil {
		t.Fatal(err)
	}
	if internal.GetCudaDeviceCount() < 2 {
		t.Skip("requires two CUDA devices")
	}
	var handle *CuTensorHandle
	if err := internal.RunOnDevice(0, func() error {
		var err error
		handle, err = CreateCuTensorHandle()
		return err
	}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	alloc := func(device int) *memory.Memory {
		t.Helper()
		buffer, err := memory.AllocDeviceOnlyOnDevice(16, device)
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
	a, b, out, other := alloc(0), alloc(0), alloc(0), alloc(1)
	for _, entry := range []struct {
		buffer *memory.Memory
		values []float32
	}{{a, []float32{1, 0, 0, 1}}, {b, []float32{1, 3, 2, 4}}, {out, []float32{0, 0, 0, 0}}} {
		if err := writeMathFloat32Memory(entry.buffer, entry.values); err != nil {
			t.Fatal(err)
		}
	}
	desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	err = internal.RunOnDevice(1, func() error {
		plan, err := handle.CreateContractionPlan(desc, []int{0, 1}, desc, []int{1, 2}, desc, []int{0, 2}, ContractionAlgoDefault)
		if err != nil {
			return err
		}
		if !plan.native {
			return fmt.Errorf("expected a native cuTENSOR plan")
		}
		if err := handle.ExecuteContractionPlan(plan, 1, other, b, 0, out); err == nil {
			return fmt.Errorf("cross-device input was accepted")
		}
		if err := handle.ExecuteContractionPlan(plan, 1, a, b, 0, out); err != nil {
			return err
		}
		if err := internal.CudaDefaultStreamSynchronizeOnDevice(0); err != nil {
			return err
		}
		values, err := readMathFloat32Memory(out, 4)
		if err != nil {
			return err
		}
		for i, want := range []float32{1, 3, 2, 4} {
			if values[i] != want {
				return fmt.Errorf("result[%d] = %v, want %v", i, values[i], want)
			}
		}
		if err := plan.Destroy(); err != nil {
			return err
		}
		device, err := internal.CurrentDevice()
		if err != nil {
			return err
		}
		if device != 1 {
			return fmt.Errorf("caller device = %d, want 1", device)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestCuTensorNativeRejectsInvalidBuffers(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	valid, err := memory.AllocDeviceOnly(16)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := valid.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := validateNativeCuTensorBuffers(valid.GetDeviceID()+1, []*CuTensorDescriptor{desc}, []*memory.Memory{valid}); err == nil {
		t.Fatal("buffer on another device must be rejected")
	}
	short, err := memory.AllocDeviceOnly(4)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := short.Free(); err != nil {
			t.Error(err)
		}
	})
	host, err := memory.AllocWithTypeAndStream(nil, 16, memory.TypeHost)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := host.Free(); err != nil {
			t.Error(err)
		}
	})
	plan, err := handle.CreateContractionPlan(desc, []int{0, 1}, desc, []int{1, 2}, desc, []int{0, 2}, ContractionAlgoDefault)
	if err != nil {
		t.Fatal(err)
	}
	if !plan.native {
		t.Fatal("expected native plan")
	}
	for _, test := range []struct {
		name   string
		buffer *memory.Memory
		want   string
	}{
		{"nil", nil, "tensor pointers cannot be nil"},
		{"short", short, "needs 16 bytes"},
		{"host", host, "device or managed"},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := handle.ExecuteContractionPlan(plan, 1, test.buffer, valid, 0, valid)
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("error = %v, want %q", err, test.want)
			}
		})
	}
	if err := handle.TensorElementwiseAdd(1, short, desc, 1, valid, desc, 0, valid, desc); err == nil {
		t.Fatal("elementwise operation accepted an undersized buffer")
	}
	if err := handle.TensorPermute(1, nil, desc, valid, desc, []int{1, 0}); err == nil {
		t.Fatal("permutation accepted a nil buffer")
	}
	reduceDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorReduce(1, valid, desc, 0, short, reduceDesc, []int{1}, TensorReduceSum); err == nil {
		t.Fatal("reduction accepted an undersized buffer")
	}
}

func TestCuTensorNativeColumnMajorContraction(t *testing.T) {
	err := internal.RunOnDevice(0, func() error {
		handle, err := CreateNativeCuTensorHandleOnDevice(0)
		if err != nil {
			return err
		}
		defer func() {
			if err := handle.Destroy(); err != nil {
				t.Error(err)
			}
		}()
		descA, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 3}, TensorLayoutColMajor)
		if err != nil {
			return err
		}
		descB, err := CreateCuTensorDescriptor(TensorFloat32, []int{3, 2}, TensorLayoutColMajor)
		if err != nil {
			return err
		}
		descC, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutColMajor)
		if err != nil {
			return err
		}
		buffers := make([]*memory.Memory, 3)
		for i, values := range [][]float32{{1, 4, 2, 5, 3, 6}, {7, 9, 11, 8, 10, 12}, {0, 0, 0, 0}} {
			buffers[i], err = memory.AllocDeviceOnly(int64(len(values) * 4))
			if err != nil {
				return err
			}
			buffer := buffers[i]
			defer func() {
				if err := buffer.Free(); err != nil {
					t.Error(err)
				}
			}()
			if err := writeMathFloat32Memory(buffer, values); err != nil {
				return err
			}
		}
		plan, err := handle.CreateContractionPlan(descA, []int{0, 1}, descB, []int{1, 2}, descC, []int{0, 2}, ContractionAlgoDefault)
		if err != nil {
			return err
		}
		if !plan.native {
			t.Error("expected a native cuTENSOR plan, not a fallback")
			return nil
		}
		if err := handle.ExecuteContractionPlan(plan, 1, buffers[0], buffers[1], 0, buffers[2]); err != nil {
			return err
		}
		if err := internal.CudaDefaultStreamSynchronizeOnDevice(0); err != nil {
			return err
		}
		values, err := readMathFloat32Memory(buffers[2], 4)
		if err != nil {
			return err
		}
		for i, want := range []float32{58, 139, 64, 154} {
			if math.Abs(float64(values[i]-want)) > 1e-5 {
				t.Errorf("result[%d] = %v, want %v", i, values[i], want)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestCuTensorNativeColumnMajorOperations(t *testing.T) {
	err := internal.RunOnDevice(0, func() error {
		handle, err := CreateCuTensorHandle()
		if err != nil {
			return err
		}
		defer func() {
			if err := handle.Destroy(); err != nil {
				t.Error(err)
			}
		}()
		desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 3}, TensorLayoutColMajor)
		if err != nil {
			return err
		}
		reduceDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2}, TensorLayoutColMajor)
		if err != nil {
			return err
		}
		permuteDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{3, 2}, TensorLayoutColMajor)
		if err != nil {
			return err
		}
		alloc := func(values []float32) (*memory.Memory, error) {
			buffer, err := memory.AllocDeviceOnly(int64(len(values) * 4))
			if err != nil {
				return nil, err
			}
			t.Cleanup(func() {
				if err := buffer.Free(); err != nil {
					t.Error(err)
				}
			})
			if err := writeMathFloat32Memory(buffer, values); err != nil {
				return nil, err
			}
			return buffer, nil
		}
		a, err := alloc([]float32{-3, 4, 0, -2, 4, 6})
		if err != nil {
			return err
		}
		b, err := alloc([]float32{1, 1, 1, 1, 1, 1})
		if err != nil {
			return err
		}
		out, err := alloc([]float32{1, 1, 1, 1, 1, 1})
		if err != nil {
			return err
		}
		reduced, err := alloc([]float32{0, 0})
		if err != nil {
			return err
		}
		check := func(buffer *memory.Memory, want []float32) error {
			if err := internal.CudaDefaultStreamSynchronizeOnDevice(0); err != nil {
				return err
			}
			got, err := readMathFloat32Memory(buffer, len(want))
			if err != nil {
				return err
			}
			for i := range want {
				if math.Abs(float64(got[i]-want[i])) > 1e-5 {
					return fmt.Errorf("result[%d] = %v, want %v", i, got[i], want[i])
				}
			}
			return nil
		}
		if err := executeNativeTensorElementwise(handle, desc, a, desc, b, desc, out, 2, 3, 4, false); err != nil {
			return err
		}
		if err := check(out, []float32{1, 15, 7, 3, 15, 19}); err != nil {
			return fmt.Errorf("native add: %w", err)
		}
		if err := writeMathFloat32Memory(out, []float32{1, 1, 1, 1, 1, 1}); err != nil {
			return err
		}
		if err := executeNativeTensorElementwise(handle, desc, a, desc, b, desc, out, 2, 3, 4, true); err != nil {
			return err
		}
		if err := check(out, []float32{-14, 28, 4, -8, 28, 40}); err != nil {
			return fmt.Errorf("native multiply: %w", err)
		}
		if err := executeNativeTensorReduce(handle, desc, a, reduceDesc, reduced, []int{1}, TensorReduceSum, 1, 0); err != nil {
			return err
		}
		if err := check(reduced, []float32{1, 8}); err != nil {
			return fmt.Errorf("native reduction: %w", err)
		}
		if err := executeNativeTensorPermute(handle, desc, a, permuteDesc, out, []int{1, 0}, 1); err != nil {
			return err
		}
		if err := check(out, []float32{-3, 0, 4, 4, -2, 6}); err != nil {
			return fmt.Errorf("native permutation: %w", err)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestCuTensorNativeBackendSelection(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatalf("CreateCuTensorHandle failed: %v", err)
	}
	defer handle.Destroy()

	if !handle.native {
		t.Fatalf("expected native cuTENSOR handle in cuda build")
	}
}

func TestCuTensorNativeContractionAndElementwise(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatalf("CreateCuTensorHandle failed: %v", err)
	}
	defer handle.Destroy()

	descA, _ := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutRowMajor)
	descB, _ := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutRowMajor)
	descC, _ := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutRowMajor)

	a, _ := memory.Alloc(4 * 4)
	b, _ := memory.Alloc(4 * 4)
	c, _ := memory.Alloc(4 * 4)
	defer a.Free()
	defer b.Free()
	defer c.Free()

	if err := writeMathFloat32Memory(a, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("write a failed: %v", err)
	}
	if err := writeMathFloat32Memory(b, []float32{5, 6, 7, 8}); err != nil {
		t.Fatalf("write b failed: %v", err)
	}
	if err := writeMathFloat32Memory(c, []float32{1, 1, 1, 1}); err != nil {
		t.Fatalf("write c failed: %v", err)
	}

	if err := handle.TensorElementwiseAdd(1, a, descA, 1, b, descB, 1, c, descC); err != nil {
		t.Fatalf("TensorElementwiseAdd failed: %v", err)
	}
	added, err := readMathFloat32Memory(c, 4)
	if err != nil {
		t.Fatalf("read add result failed: %v", err)
	}
	expectedAdd := []float32{7, 9, 11, 13}
	for index, value := range added {
		if math.Abs(float64(value-expectedAdd[index])) > 1e-5 {
			t.Fatalf("unexpected add[%d]: got %v want %v", index, value, expectedAdd[index])
		}
	}

	descLeft, _ := CreateCuTensorDescriptor(TensorFloat64, []int{2, 3}, TensorLayoutRowMajor)
	descRight, _ := CreateCuTensorDescriptor(TensorFloat64, []int{3, 2}, TensorLayoutRowMajor)
	descOut, _ := CreateCuTensorDescriptor(TensorFloat64, []int{2, 2}, TensorLayoutRowMajor)

	left, _ := memory.Alloc(2 * 3 * 8)
	right, _ := memory.Alloc(3 * 2 * 8)
	out, _ := memory.Alloc(2 * 2 * 8)
	defer left.Free()
	defer right.Free()
	defer out.Free()

	writeMathFloat64Memory(left, []float64{1, 2, 3, 4, 5, 6})
	writeMathFloat64Memory(right, []float64{7, 8, 9, 10, 11, 12})
	writeMathFloat64Memory(out, []float64{0, 0, 0, 0})

	if err := handle.TensorContraction(1, left, descLeft, []int{0, 1}, right, descRight, []int{1, 2}, 0, out, descOut, []int{0, 2}, ContractionAlgoGEMM); err != nil {
		t.Fatalf("TensorContraction failed: %v", err)
	}
	values, err := readMathFloat64Memory(out, 4)
	if err != nil {
		t.Fatalf("read contraction result failed: %v", err)
	}
	expected := []float64{58, 64, 139, 154}
	for index, value := range values {
		if math.Abs(value-expected[index]) > 1e-9 {
			t.Fatalf("unexpected contraction[%d]: got %v want %v", index, value, expected[index])
		}
	}
}

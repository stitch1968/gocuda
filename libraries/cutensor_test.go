package libraries

import (
	"errors"
	"math"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func TestCuTensorNativeConstructorRequiresCUDA(t *testing.T) {
	if !cuda.ShouldUseCuda() {
		if _, err := CreateNativeCuTensorHandleOnDevice(0); !errors.Is(err, streams.ErrNativeCUDAUnavailable) {
			t.Fatalf("native constructor error = %v", err)
		}
	}
}

func TestCuTensorReductionAndPermutationBackend(t *testing.T) {
	handle, err := createDeterministicCuTensorHandle()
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
	reduced, err := CreateCuTensorDescriptor(TensorFloat32, []int{2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	input, err := memory.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	})
	output, err := memory.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := output.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := writeMathFloat32Memory(input, []float32{1, 2, 3, 4}); err != nil {
		t.Fatal(err)
	}
	backend, err := handle.TensorReduceWithBackend(1, input, desc, 0, output, reduced, []int{1}, TensorReduceSum)
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("reduction backend = %q, error = %v", backend, err)
	}
	got, err := readMathFloat32Memory(output, 2)
	if err != nil || len(got) != 2 || got[0] != 3 || got[1] != 7 {
		t.Fatalf("reduction result = %v, error = %v", got, err)
	}
	backend, err = handle.TensorPermuteWithBackend(1, input, desc, output, desc, []int{1, 0})
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("permutation backend = %q, error = %v", backend, err)
	}
	got, err = readMathFloat32Memory(output, 4)
	if err != nil || len(got) != 4 || got[0] != 1 || got[1] != 3 || got[2] != 2 || got[3] != 4 {
		t.Fatalf("permutation result = %v, error = %v", got, err)
	}
	for _, test := range []struct {
		name string
		run  func() (LibraryImplementationMode, error)
		want []float32
	}{
		{"add", func() (LibraryImplementationMode, error) {
			return handle.TensorElementwiseAddWithBackend(1, input, desc, 1, input, desc, 0, output, desc)
		}, []float32{2, 4, 6, 8}},
		{"multiply", func() (LibraryImplementationMode, error) {
			return handle.TensorElementwiseMulWithBackend(1, input, desc, 1, input, desc, 0, output, desc)
		}, []float32{1, 4, 9, 16}},
		{"copy", func() (LibraryImplementationMode, error) {
			return handle.TensorCopyWithBackend(2, input, desc, output, desc)
		}, []float32{2, 4, 6, 8}},
	} {
		backend, err = test.run()
		if err != nil || backend != ImplementationModeValidatedGo {
			t.Fatalf("%s backend = %q, error = %v", test.name, backend, err)
		}
		got, err = readMathFloat32Memory(output, 4)
		if err != nil || len(got) != len(test.want) {
			t.Fatalf("%s result = %v, error = %v", test.name, got, err)
		}
		for i, value := range got {
			if value != test.want[i] {
				t.Fatalf("%s result[%d] = %v, want %v", test.name, i, value, test.want[i])
			}
		}
	}
	backend, err = handle.TensorReduceWithBackend(1, nil, desc, 0, output, reduced, []int{1}, TensorReduceSum)
	if err == nil || backend != "" {
		t.Fatalf("invalid reduction backend = %q, error = %v", backend, err)
	}
	backend, err = handle.TensorPermuteWithBackend(1, input, desc, output, desc, []int{0, 0})
	if err == nil || backend != "" {
		t.Fatalf("invalid permutation backend = %q, error = %v", backend, err)
	}
	for name, run := range map[string]func() (LibraryImplementationMode, error){
		"add": func() (LibraryImplementationMode, error) {
			return handle.TensorElementwiseAddWithBackend(1, nil, desc, 1, input, desc, 0, output, desc)
		},
		"multiply": func() (LibraryImplementationMode, error) {
			return handle.TensorElementwiseMulWithBackend(1, nil, desc, 1, input, desc, 0, output, desc)
		},
		"copy": func() (LibraryImplementationMode, error) {
			return handle.TensorCopyWithBackend(1, nil, desc, output, desc)
		},
	} {
		backend, err = run()
		if err == nil || backend != "" {
			t.Fatalf("invalid %s backend = %q, error = %v", name, backend, err)
		}
	}
}

func TestCuTensorDescriptorRejectsInvalidSizes(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	tests := []struct {
		dataType TensorDataType
		dims     []int
		layout   TensorLayout
	}{
		{TensorFloat32, nil, TensorLayoutRowMajor},
		{TensorFloat32, []int{2, 0}, TensorLayoutRowMajor},
		{TensorFloat32, []int{2, -1}, TensorLayoutColMajor},
		{TensorFloat64, []int{maxInt, 2}, TensorLayoutRowMajor},
		{TensorDataType(-1), []int{1}, TensorLayoutRowMajor},
		{TensorFloat32, []int{1}, TensorLayout(99)},
	}
	for _, test := range tests {
		if _, err := CreateCuTensorDescriptor(test.dataType, test.dims, test.layout); err == nil {
			t.Errorf("expected invalid descriptor %+v to fail", test)
		}
	}
}

func TestCuTensorNativeStridedDescriptorValidation(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	for _, strides := range [][]int{nil, {1}, {0, 1}, {-1, 1}, {1, 1}, {2, 1}, {maxInt, 1}} {
		if _, err := CreateNativeStridedCuTensorDescriptor(TensorFloat32, []int{2, 3}, strides); err == nil {
			t.Errorf("invalid strides %v accepted", strides)
		}
	}
	strides := []int{5, 1}
	desc, err := CreateNativeStridedCuTensorDescriptor(TensorFloat32, []int{2, 3}, strides)
	if err != nil {
		t.Fatal(err)
	}
	strides[0] = 100
	if size := tensorStorageBytes(desc); size != 32 {
		t.Fatalf("strided storage size = %d, want 32", size)
	}
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	input, err := memory.Alloc(32)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	})
	output, err := memory.Alloc(32)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := output.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := handle.TensorCopy(1, input, desc, output, desc); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("legacy handle must reject strided copy: %v", err)
	}
	reduced, err := CreateCuTensorDescriptor(TensorFloat32, []int{2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	if err := handle.TensorReduce(1, input, desc, 0, output, reduced, []int{1}, TensorReduceSum); !errors.Is(err, ErrCuTensorUnsupported) {
		t.Fatalf("legacy handle must reject strided reduction: %v", err)
	}
}

func TestCuTensorColumnMajorStatisticalReductions(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	inputDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 3}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	outputDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2}, TensorLayoutColMajor)
	if err != nil {
		t.Fatal(err)
	}
	input, err := memory.Alloc(24)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	})
	output, err := memory.Alloc(8)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := output.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := writeMathFloat32Memory(input, []float32{-3, 4, 0, -2, 4, 6}); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		name string
		op   TensorReduction
		want []float64
	}{
		{"mean", TensorReduceMean, []float64{1.0 / 3, 8.0 / 3}},
		{"norm1", TensorReduceNorm1, []float64{7, 12}},
		{"norm2", TensorReduceNorm2, []float64{5, math.Sqrt(56)}},
		{"normInf", TensorReduceNormInf, []float64{4, 6}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if err := writeMathFloat32Memory(output, []float32{1, 1}); err != nil {
				t.Fatal(err)
			}
			if err := handle.TensorReduce(2, input, inputDesc, 3, output, outputDesc, []int{1}, test.op); err != nil {
				t.Fatal(err)
			}
			got, err := readMathFloat32Memory(output, 2)
			if err != nil {
				t.Fatal(err)
			}
			for i, value := range got {
				want := 2*test.want[i] + 3
				if math.Abs(float64(value)-want) > 1e-5 {
					t.Errorf("result[%d] = %v, want %v", i, value, want)
				}
			}
		})
	}
}

func TestCuTensorRejectsInvalidOperationDescriptors(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	input, err := memory.Alloc(24)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	})
	desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 3}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	wrongShape, err := CreateCuTensorDescriptor(TensorFloat32, []int{3}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	wrongType, err := CreateCuTensorDescriptor(TensorFloat64, []int{2, 3}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		name string
		run  func() error
	}{
		{"nil elementwise descriptor", func() error {
			return handle.TensorElementwiseAdd(1, input, nil, 1, input, desc, 0, input, desc)
		}},
		{"elementwise data type", func() error {
			return handle.TensorElementwiseAdd(1, input, desc, 1, input, wrongType, 0, input, desc)
		}},
		{"nil reduction descriptor", func() error {
			return handle.TensorReduce(1, input, nil, 0, input, wrongShape, []int{0}, TensorReduceSum)
		}},
		{"duplicate reduction mode", func() error {
			return handle.TensorReduce(1, input, desc, 0, input, wrongShape, []int{0, 0}, TensorReduceSum)
		}},
		{"reduction output shape", func() error {
			return handle.TensorReduce(1, input, desc, 0, input, wrongShape, []int{1}, TensorReduceSum)
		}},
		{"invalid reduction operator", func() error {
			return handle.TensorReduce(1, input, desc, 0, input, wrongShape, []int{0}, TensorReduction(99))
		}},
		{"permutation output shape", func() error {
			return handle.TensorPermute(1, input, desc, input, desc, []int{1, 0})
		}},
		{"permutation data type", func() error {
			return handle.TensorPermute(1, input, desc, input, wrongType, []int{0, 1})
		}},
		{"copy data type", func() error {
			return handle.TensorCopy(1, input, desc, input, wrongType)
		}},
		{"copy element count", func() error {
			return handle.TensorCopy(1, input, desc, input, wrongShape)
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if err := test.run(); err == nil {
				t.Fatal("expected invalid operation to fail")
			}
		})
	}
}

func TestCuTensorContractionRejectsInvalidModes(t *testing.T) {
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
	mismatched, err := CreateCuTensorDescriptor(TensorFloat32, []int{3, 2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatal(err)
	}
	buffer, err := memory.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := buffer.Free(); err != nil {
			t.Error(err)
		}
	})
	for _, test := range []struct {
		name    string
		a, b, c []int
		descB   *CuTensorDescriptor
	}{
		{"duplicate", []int{0, 0}, []int{1, 2}, []int{0, 2}, desc},
		{"negative", []int{-1, 1}, []int{1, 2}, []int{0, 2}, desc},
		{"overflow", []int{math.MaxInt32, 1}, []int{1, 2}, []int{0, 2}, desc},
		{"mismatched extent", []int{0, 1}, []int{1, 2}, []int{0, 2}, mismatched},
		{"unknown output", []int{0, 1}, []int{1, 2}, []int{0, 3}, desc},
		{"unpaired input", []int{0, 1}, []int{3, 2}, []int{0, 2}, desc},
	} {
		t.Run(test.name, func(t *testing.T) {
			if _, err := handle.CreateContractionPlan(desc, test.a, test.descB, test.b, desc, test.c, ContractionAlgoDefault); err == nil {
				t.Error("plan accepted invalid modes")
			}
			if err := handle.TensorContraction(1, buffer, desc, test.a, buffer, test.descB, test.b, 0, buffer, desc, test.c, ContractionAlgoDefault); err == nil {
				t.Error("contraction accepted invalid modes")
			}
		})
	}
}

func TestCuTensorContractionPlanOwnership(t *testing.T) {
	first, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := first.Destroy(); err != nil {
			t.Error(err)
		}
	})
	second, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := second.Destroy(); err != nil {
			t.Error(err)
		}
	})
	buffer, err := memory.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := buffer.Free(); err != nil {
			t.Error(err)
		}
	})
	for _, layout := range []TensorLayout{TensorLayoutRowMajor, TensorLayoutColMajor} {
		desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, layout)
		if err != nil {
			t.Fatal(err)
		}
		plan, err := first.CreateContractionPlan(desc, []int{0, 1}, desc, []int{1, 2}, desc, []int{0, 2}, ContractionAlgoDefault)
		if err != nil {
			t.Fatal(err)
		}
		if err := second.ExecuteContractionPlan(plan, 1, buffer, buffer, 0, buffer); err == nil {
			t.Fatal("plan must not be used by another handle")
		}
		if err := first.ExecuteContractionPlan(plan, 1, nil, buffer, 0, buffer); err == nil {
			t.Fatal("plan must reject a nil buffer")
		}
	}
}

func TestCuTensorMatrixMultiply(t *testing.T) {
	a, err := memory.Alloc(24)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := a.Free(); err != nil {
			t.Error(err)
		}
	})
	b, err := memory.Alloc(24)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := b.Free(); err != nil {
			t.Error(err)
		}
	})
	out, err := memory.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := out.Free(); err != nil {
			t.Error(err)
		}
	})
	for _, entry := range []struct {
		buffer *memory.Memory
		values []float32
	}{{a, []float32{1, 2, 3, 4, 5, 6}}, {b, []float32{7, 8, 9, 10, 11, 12}}, {out, []float32{1, 1, 1, 1}}} {
		if err := writeMathFloat32Memory(entry.buffer, entry.values); err != nil {
			t.Fatal(err)
		}
	}
	if err := MatrixMultiply(1, a, 2, 3, b, 3, 2, 1, out); err != nil {
		t.Fatal(err)
	}
	got, err := readMathFloat32Memory(out, 4)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{59, 65, 140, 155} {
		if got[i] != want {
			t.Errorf("result[%d] = %v, want %v", i, got[i], want)
		}
	}
}

func TestCuTensorCopyReshapeAndLayout(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	for _, dataType := range []TensorDataType{TensorFloat32, TensorFloat64} {
		descA, err := CreateCuTensorDescriptor(dataType, []int{2, 3}, TensorLayoutRowMajor)
		if err != nil {
			t.Fatal(err)
		}
		descC, err := CreateCuTensorDescriptor(dataType, []int{3, 2}, TensorLayoutColMajor)
		if err != nil {
			t.Fatal(err)
		}
		alloc := func() *memory.Memory {
			t.Helper()
			buffer, err := memory.Alloc(int64(6 * getTensorDataTypeSize(dataType)))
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
		input, output, roundtrip := alloc(), alloc(), alloc()
		if dataType == TensorFloat32 {
			err = writeMathFloat32Memory(input, []float32{1, 2, 3, 4, 5, 6})
		} else {
			err = writeMathFloat64Memory(input, []float64{1, 2, 3, 4, 5, 6})
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := handle.TensorCopy(2, input, descA, output, descC); err != nil {
			t.Fatal(err)
		}
		if dataType == TensorFloat32 {
			got, err := readMathFloat32Memory(output, 6)
			if err != nil {
				t.Fatal(err)
			}
			for i, want := range []float32{2, 6, 10, 4, 8, 12} {
				if got[i] != want {
					t.Errorf("float32 output[%d] = %v, want %v", i, got[i], want)
				}
			}
		} else {
			got, err := readMathFloat64Memory(output, 6)
			if err != nil {
				t.Fatal(err)
			}
			for i, want := range []float64{2, 6, 10, 4, 8, 12} {
				if got[i] != want {
					t.Errorf("float64 output[%d] = %v, want %v", i, got[i], want)
				}
			}
		}
		if err := handle.TensorCopy(0.5, output, descC, roundtrip, descA); err != nil {
			t.Fatal(err)
		}
		if dataType == TensorFloat32 {
			got, err := readMathFloat32Memory(roundtrip, 6)
			if err != nil {
				t.Fatal(err)
			}
			for i, value := range got {
				if value != float32(i+1) {
					t.Errorf("float32 roundtrip[%d] = %v", i, value)
				}
			}
		} else {
			got, err := readMathFloat64Memory(roundtrip, 6)
			if err != nil {
				t.Fatal(err)
			}
			for i, value := range got {
				if value != float64(i+1) {
					t.Errorf("float64 roundtrip[%d] = %v", i, value)
				}
			}
		}
		if err := handle.TensorCopy(1, input, nil, output, descC); err == nil {
			t.Fatal("copy accepted a nil descriptor")
		}
	}
}

func TestCuTensorElementwiseReduceAndPermute(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatalf("CreateCuTensorHandle failed: %v", err)
	}
	defer handle.Destroy()

	desc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatalf("CreateCuTensorDescriptor failed: %v", err)
	}
	reduceDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatalf("CreateCuTensorDescriptor reduce failed: %v", err)
	}
	permDesc, err := CreateCuTensorDescriptor(TensorFloat32, []int{2, 2}, TensorLayoutRowMajor)
	if err != nil {
		t.Fatalf("CreateCuTensorDescriptor perm failed: %v", err)
	}

	a, _ := memory.Alloc(4 * 4)
	b, _ := memory.Alloc(4 * 4)
	c, _ := memory.Alloc(4 * 4)
	reduced, _ := memory.Alloc(2 * 4)
	permuted, _ := memory.Alloc(4 * 4)
	defer a.Free()
	defer b.Free()
	defer c.Free()
	defer reduced.Free()
	defer permuted.Free()

	if err := writeMathFloat32Memory(a, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("write a failed: %v", err)
	}
	if err := writeMathFloat32Memory(b, []float32{5, 6, 7, 8}); err != nil {
		t.Fatalf("write b failed: %v", err)
	}
	if err := writeMathFloat32Memory(c, []float32{0, 0, 0, 0}); err != nil {
		t.Fatalf("write c failed: %v", err)
	}

	if err := handle.TensorElementwiseAdd(1, a, desc, 1, b, desc, 0, c, desc); err != nil {
		t.Fatalf("TensorElementwiseAdd failed: %v", err)
	}
	added, err := readMathFloat32Memory(c, 4)
	if err != nil {
		t.Fatalf("read add output failed: %v", err)
	}
	expectedAdd := []float32{6, 8, 10, 12}
	for index, value := range added {
		if value != expectedAdd[index] {
			t.Fatalf("unexpected add[%d]: got %v want %v", index, value, expectedAdd[index])
		}
	}

	if err := handle.TensorReduce(1, c, desc, 0, reduced, reduceDesc, []int{1}, TensorReduceSum); err != nil {
		t.Fatalf("TensorReduce failed: %v", err)
	}
	reducedValues, err := readMathFloat32Memory(reduced, 2)
	if err != nil {
		t.Fatalf("read reduce output failed: %v", err)
	}
	if reducedValues[0] != 14 || reducedValues[1] != 22 {
		t.Fatalf("unexpected reduction result: got %v", reducedValues)
	}

	if err := handle.TensorPermute(1, c, desc, permuted, permDesc, []int{1, 0}); err != nil {
		t.Fatalf("TensorPermute failed: %v", err)
	}
	permutedValues, err := readMathFloat32Memory(permuted, 4)
	if err != nil {
		t.Fatalf("read permuted output failed: %v", err)
	}
	expectedPermute := []float32{6, 10, 8, 12}
	for index, value := range permutedValues {
		if value != expectedPermute[index] {
			t.Fatalf("unexpected permute[%d]: got %v want %v", index, value, expectedPermute[index])
		}
	}
}

func TestCuTensorContractionAndPlan(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatalf("CreateCuTensorHandle failed: %v", err)
	}
	defer handle.Destroy()

	descA, _ := CreateCuTensorDescriptor(TensorFloat64, []int{2, 3}, TensorLayoutRowMajor)
	descB, _ := CreateCuTensorDescriptor(TensorFloat64, []int{3, 2}, TensorLayoutRowMajor)
	descC, _ := CreateCuTensorDescriptor(TensorFloat64, []int{2, 2}, TensorLayoutRowMajor)

	a, _ := memory.Alloc(2 * 3 * 8)
	b, _ := memory.Alloc(3 * 2 * 8)
	c, _ := memory.Alloc(2 * 2 * 8)
	defer a.Free()
	defer b.Free()
	defer c.Free()

	writeMathFloat64Memory(a, []float64{1, 2, 3, 4, 5, 6})
	writeMathFloat64Memory(b, []float64{7, 8, 9, 10, 11, 12})
	writeMathFloat64Memory(c, []float64{0, 0, 0, 0})

	if err := handle.TensorContraction(1, a, descA, []int{0, 1}, b, descB, []int{1, 2}, 0, c, descC, []int{0, 2}, ContractionAlgoGEMM); err != nil {
		t.Fatalf("TensorContraction failed: %v", err)
	}
	values, err := readMathFloat64Memory(c, 4)
	if err != nil {
		t.Fatalf("read contraction output failed: %v", err)
	}
	expected := []float64{58, 64, 139, 154}
	for index, value := range values {
		if math.Abs(value-expected[index]) > 1e-9 {
			t.Fatalf("unexpected contraction[%d]: got %v want %v", index, value, expected[index])
		}
	}

	plan, err := handle.CreateContractionPlan(descA, []int{0, 1}, descB, []int{1, 2}, descC, []int{0, 2}, ContractionAlgoGEMM)
	if err != nil {
		t.Fatalf("CreateContractionPlan failed: %v", err)
	}
	writeMathFloat64Memory(c, []float64{1, 1, 1, 1})
	if err := handle.ExecuteContractionPlan(plan, 1, a, b, 1, c); err != nil {
		t.Fatalf("ExecuteContractionPlan failed: %v", err)
	}
	planned, err := readMathFloat64Memory(c, 4)
	if err != nil {
		t.Fatalf("read planned output failed: %v", err)
	}
	for index, value := range planned {
		if math.Abs(value-(expected[index]+1)) > 1e-9 {
			t.Fatalf("unexpected planned contraction[%d]: got %v want %v", index, value, expected[index]+1)
		}
	}
}

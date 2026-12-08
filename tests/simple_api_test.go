package tests

import (
	"errors"
	"math"
	"os"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func TestSimpleNativeOperations(t *testing.T) {
	if _, err := cuda.SimpleVectorAddNative(0, nil, nil); err == nil {
		t.Fatal("expected empty vectors to fail")
	}
	if _, err := cuda.SimpleVectorAddNative(0, []float32{1}, []float32{1, 2}); err == nil {
		t.Fatal("expected mismatched vectors to fail")
	}
	if _, err := cuda.SimpleMatrixMultiplyNative(0, [][]float32{{1}, {2, 3}}, [][]float32{{1}}); err == nil {
		t.Fatal("expected ragged input to fail")
	}
	a, b := []float32{1, 2}, []float32{3, 4}
	if !cuda.ShouldUseCuda() {
		if os.Getenv("GOCUDA_REQUIRE_NATIVE_TEST") == "1" {
			t.Fatal("native CUDA is required for this test")
		}
		if _, err := cuda.SimpleVectorAddNative(0, a, b); !errors.Is(err, streams.ErrNativeCUDAUnavailable) {
			t.Fatalf("vector error = %v, want native CUDA unavailable", err)
		}
		if _, err := cuda.SimpleMatrixMultiplyNative(0, [][]float32{{1}}, [][]float32{{2}}); !errors.Is(err, streams.ErrNativeCUDAUnavailable) {
			t.Fatalf("matrix error = %v, want native CUDA unavailable", err)
		}
		return
	}

	if _, err := cuda.SimpleVectorAddNative(-1, a, b); err == nil {
		t.Fatal("expected invalid device to fail")
	}
	allocations := memory.GetManager().GetAllocationCount()
	const count = 513
	a, b = make([]float32, count), make([]float32, count)
	for i := range a {
		a[i], b[i] = float32(i-200), float32(i%7-3)
	}
	sum, err := cuda.SimpleVectorAddNative(0, a, b)
	if err != nil {
		t.Fatal(err)
	}
	if len(sum) != count {
		t.Fatalf("vector length = %d, want %d", len(sum), count)
	}
	for i := range sum {
		if sum[i] != a[i]+b[i] {
			t.Fatalf("sum[%d] = %v, want %v", i, sum[i], a[i]+b[i])
		}
	}

	const rows, cols, common = 19, 21, 7
	left, right := make([][]float32, rows), make([][]float32, common)
	for i := range left {
		left[i] = make([]float32, common)
		for j := range left[i] {
			left[i][j] = float32((i+j)%5 - 2)
		}
	}
	for i := range right {
		right[i] = make([]float32, cols)
		for j := range right[i] {
			right[i][j] = float32((i+j)%7 - 3)
		}
	}
	product, err := cuda.SimpleMatrixMultiplyNative(0, left, right)
	if err != nil {
		t.Fatal(err)
	}
	if len(product) != rows {
		t.Fatalf("matrix rows = %d, want %d", len(product), rows)
	}
	for i := range product {
		if len(product[i]) != cols {
			t.Fatalf("matrix row %d has %d columns, want %d", i, len(product[i]), cols)
		}
		for j := range product[i] {
			var want float32
			for k := range common {
				want += left[i][k] * right[k][j]
			}
			if math.Abs(float64(product[i][j]-want)) > 1e-5 {
				t.Fatalf("product[%d][%d] = %v, want %v", i, j, product[i][j], want)
			}
		}
	}
	if got := memory.GetManager().GetAllocationCount(); got != allocations {
		t.Fatalf("allocation count after native operations = %d, want %d", got, allocations)
	}
}

func TestSimpleVectorOperationsReturnCurrentValues(t *testing.T) {
	a, err := cuda.NewVector([]float32{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Free()
	b, err := cuda.NewVector([]float32{4, 5, 6})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Free()

	sum, err := a.Add(b)
	if err != nil {
		t.Fatal(err)
	}
	defer sum.Free()
	got, err := sum.ToSlice()
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{5, 7, 9}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("sum[%d] = %v, want %v", i, got[i], want[i])
		}
	}

	scaled, err := a.Multiply(3)
	if err != nil {
		t.Fatal(err)
	}
	defer scaled.Free()
	got, err = scaled.ToSlice()
	if err != nil {
		t.Fatal(err)
	}
	want = []float32{3, 6, 9}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("scaled[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestSimpleMatrixOperationsValidateAndReturnCurrentValues(t *testing.T) {
	left, err := cuda.NewMatrix(2, 2, []float32{1, 2, 3, 4})
	if err != nil {
		t.Fatal(err)
	}
	defer left.Free()
	right, err := cuda.NewMatrix(2, 2, []float32{5, 6, 7, 8})
	if err != nil {
		t.Fatal(err)
	}
	defer right.Free()

	product, err := left.Multiply(right)
	if err != nil {
		t.Fatal(err)
	}
	defer product.Free()
	got, err := product.ToSlice()
	if err != nil {
		t.Fatal(err)
	}
	want := [][]float32{
		{19, 22},
		{43, 50},
	}
	for i := range want {
		for j := range want[i] {
			if got[i][j] != want[i][j] {
				t.Fatalf("product[%d][%d] = %v, want %v", i, j, got[i][j], want[i][j])
			}
		}
	}

	if _, err := cuda.NewVector(nil); err == nil {
		t.Fatal("expected empty vector to be rejected")
	}
	if _, err := cuda.NewMatrix(0, 2, nil); err == nil {
		t.Fatal("expected invalid matrix dimensions to be rejected")
	}
}

func TestSimpleMatrixMultiplyRejectsInvalidInputs(t *testing.T) {
	tests := []struct {
		name string
		a, b [][]float32
	}{
		{"empty", nil, [][]float32{{1}}},
		{"ragged left", [][]float32{{1, 2}, {3}}, [][]float32{{1}, {2}}},
		{"ragged right", [][]float32{{1, 2}}, [][]float32{{1, 2}, {3}}},
		{"incompatible", [][]float32{{1, 2}}, [][]float32{{1}}},
		{"zero columns", [][]float32{{1}}, [][]float32{{}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := cuda.SimpleMatrixMultiply(tt.a, tt.b); err == nil {
				t.Fatal("host multiplication accepted invalid matrices")
			}
			if _, err := cuda.SimpleMatrixMultiplyNative(0, tt.a, tt.b); err == nil {
				t.Fatal("native multiplication accepted invalid matrices")
			}
		})
	}
}

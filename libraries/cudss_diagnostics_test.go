package libraries

import (
	"errors"
	"math"
	"testing"

	"github.com/stitch1968/gocuda/memory"
)

func TestCuDSSSolutionDiagnostics(t *testing.T) {
	allocate := func(size int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.Alloc(size)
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
	rows, columns, values := allocate(12), allocate(16), allocate(16)
	rhs, output := allocate(16), allocate(16)
	for _, entry := range []struct {
		buffer *memory.Memory
		data   []int32
	}{{rows, []int32{0, 2, 4}}, {columns, []int32{0, 1, 0, 1}}} {
		if err := writeInt32Memory(entry.buffer, entry.data, len(entry.data)); err != nil {
			t.Fatal(err)
		}
	}
	if err := writeMathFloat32Memory(values, []float32{3, 1, 1, 2}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(rhs, []float32{3, 1, 1, 1}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(output, []float32{0, 0, 0, 0}); err != nil {
		t.Fatal(err)
	}
	matrix, err := CreateDSSMatrix(2, 4, rows, columns, values, DSSMatrixFormatCSR, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := matrix.Destroy(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateDSSHandle(DSSConfig{MatrixFormat: DSSMatrixFormatCSR, Factorization: DSSFactorizationLU, Refinement: DSSRefinementSingle})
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
	infos, err := handle.SolveMultiple(rhs, output, 2)
	if err != nil {
		t.Fatal(err)
	}
	got, err := readMathFloat32Memory(output, 4)
	if err != nil {
		t.Fatal(err)
	}
	if len(infos) != 2 {
		t.Fatalf("got %d diagnostic records, want 2", len(infos))
	}
	if infos[0].Residual != 0 || infos[0].BackwardError != 0 || infos[0].ComponentwiseError != 0 {
		t.Fatalf("exact solve diagnostics = %+v", infos[0])
	}
	x0, x1 := float64(got[2]), float64(got[3])
	r0, r1 := math.Abs(3*x0+x1-1), math.Abs(x0+2*x1-1)
	residual := math.Max(r0, r1)
	normwise := residual / (4*math.Max(math.Abs(x0), math.Abs(x1)) + 1)
	componentwise := math.Max(r0/(3*math.Abs(x0)+math.Abs(x1)+1), r1/(math.Abs(x0)+2*math.Abs(x1)+1))
	if residual == 0 || math.Abs(infos[1].Residual-residual) > 1e-14 ||
		math.Abs(infos[1].BackwardError-normwise) > 1e-14 ||
		math.Abs(infos[1].ComponentwiseError-componentwise) > 1e-14 {
		t.Fatalf("rounded solve diagnostics = %+v, want residual %g, backward %g, componentwise %g",
			infos[1], residual, normwise, componentwise)
	}
	if infos[1].Iterations != -1 || infos[1].InertiaAvailable ||
		!math.IsNaN(infos[1].Error) || !math.IsNaN(infos[1].PivotGrowth) || !math.IsNaN(infos[1].ConditionNumber) {
		t.Fatalf("unmeasured diagnostics must be marked unavailable: %+v", infos[1])
	}
	summary, err := handle.Solve(rhs, output, 2)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(summary.Residual-residual) > 1e-14 || math.Abs(summary.BackwardError-normwise) > 1e-14 ||
		math.Abs(summary.ComponentwiseError-componentwise) > 1e-14 {
		t.Fatalf("aggregate diagnostics = %+v", summary)
	}
}

func TestCuDSSSparseDiagnosticsMatchDense(t *testing.T) {
	values, err := memory.Alloc(5 * 8)
	if err != nil {
		t.Fatal(err)
	}
	defer values.Free()
	if err := writeMathFloat64Memory(values, []float64{2, 1, 3, 4, 5}); err != nil {
		t.Fatal(err)
	}
	offsets := []int32{0, 2, 4, 5}
	columns := []int32{1, 0, 0, 1, 2}
	for _, symmetry := range []bool{false, true} {
		matrix := &DSSMatrix{n: 3, nnz: 5, values: values, symmetry: symmetry}
		snapshot, err := newDSSSparseDiagnostics(matrix, offsets, columns)
		if err != nil {
			t.Fatal(err)
		}
		dense := []float64{1, 2, 0, 3, 4, 0, 0, 0, 5}
		if symmetry {
			dense[1] = 3
		}
		x, b := []float64{1, 2, -1}, []float64{5, 12, -4}
		want, err := dssSolutionDiagnostics(dense, 3, x, b, 7)
		if err != nil {
			t.Fatal(err)
		}
		got, err := snapshot.solutionDiagnostics(3, x, b, 7)
		if err != nil {
			t.Fatal(err)
		}
		if got.Residual != want.Residual || got.BackwardError != want.BackwardError ||
			got.ComponentwiseError != want.ComponentwiseError {
			t.Fatalf("symmetry %v: got %+v, want %+v", symmetry, got, want)
		}
		if _, err := snapshot.solutionDiagnostics(3, []float64{math.Inf(1), 0, 0}, b, 0); err == nil {
			t.Fatal("expected non-finite solution to fail")
		}
		snapshot.values[0] = math.NaN()
		if _, err := snapshot.solutionDiagnostics(3, x, b, 0); err == nil {
			t.Fatal("expected non-finite sparse matrix to fail")
		}
	}
}

func TestCuDSSSkipDeterminant(t *testing.T) {
	allocate := func(size int64) *memory.Memory {
		t.Helper()
		buffer, err := memory.Alloc(size)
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
	rows, columns, values, rhs, output := allocate(8), allocate(4), allocate(4), allocate(4), allocate(4)
	if err := writeInt32Memory(rows, []int32{0, 1}, 2); err != nil {
		t.Fatal(err)
	}
	if err := writeInt32Memory(columns, []int32{0}, 1); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(values, []float32{2}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(rhs, []float32{6}); err != nil {
		t.Fatal(err)
	}
	matrix, err := CreateDSSMatrix(1, 1, rows, columns, values, DSSMatrixFormatCSR, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := matrix.Destroy(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateDSSHandle(DSSConfig{SkipDeterminant: true})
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
	if _, err := handle.GetDeterminant(); !errors.Is(err, ErrDSSDeterminantUnavailable) {
		t.Fatalf("determinant error = %v", err)
	}
	info, err := handle.Solve(rhs, output, 1)
	if err != nil {
		t.Fatal(err)
	}
	result, err := readMathFloat32Memory(output, 1)
	if err != nil || result[0] != 3 || !math.IsNaN(info.Determinant) || info.Residual != 0 {
		t.Fatalf("solution = %v, info = %+v, error = %v", result, info, err)
	}
	if handle.native && (handle.dense != nil || handle.sparseDiagnostics == nil) {
		t.Fatal("native sparse mode must not retain a dense matrix")
	}
}
func TestCuDSSUnavailableInertiaAndNonfiniteDiagnostics(t *testing.T) {
	for _, factorization := range []DSSFactorization{DSSFactorizationLDLT, DSSFactorizationCholesky} {
		handle := &DSSHandle{factored: true, config: DSSConfig{Factorization: factorization}}
		if _, err := handle.GetInertia(); !errors.Is(err, ErrDSSInertiaUnavailable) {
			t.Fatalf("inertia error = %v, want ErrDSSInertiaUnavailable", err)
		}
	}
	if _, err := dssSolutionDiagnostics([]float64{math.NaN()}, 1, []float64{1}, []float64{1}, 0); err == nil {
		t.Fatal("expected non-finite matrix to fail")
	}
	if _, err := dssSolutionDiagnostics([]float64{1}, 1, []float64{math.Inf(1)}, []float64{1}, 0); err == nil {
		t.Fatal("expected non-finite solution to fail")
	}
	info, err := dssSolutionDiagnostics([]float64{0}, 1, []float64{0}, []float64{0}, 0)
	if err != nil || info.Residual != 0 || info.BackwardError != 0 || info.ComponentwiseError != 0 {
		t.Fatalf("zero-system diagnostics = %+v, error = %v", info, err)
	}
}

func TestCuDSSSparseDeterminant(t *testing.T) {
	for _, test := range []struct {
		name    string
		n       int
		offsets []int
		columns []int
		values  []float64
		want    float64
	}{
		{
			name:    "requires row pivot",
			n:       2,
			offsets: []int{0, 1, 3},
			columns: []int{1, 0, 1},
			values:  []float64{2, 3, 4},
			want:    -6,
		},
		{
			name:    "sparse",
			n:       3,
			offsets: []int{0, 2, 4, 6},
			columns: []int{0, 1, 0, 1, 1, 2},
			values:  []float64{4, 1, 1, 4, 1, 3},
			want:    45,
		},
		{
			name:    "fill-in",
			n:       4,
			offsets: []int{0, 3, 6, 9, 12},
			columns: []int{0, 1, 3, 0, 1, 2, 1, 2, 3, 0, 2, 3},
			values:  []float64{4, 1, 1, 1, 4, 1, 1, 4, 1, 1, 1, 4},
			want:    192,
		},
		{
			name:    "singular",
			n:       2,
			offsets: []int{0, 2, 4},
			columns: []int{0, 1, 0, 1},
			values:  []float64{1, 2, 2, 4},
			want:    0,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			snapshot := &dssSparseDiagnostics{
				offsets: test.offsets,
				columns: test.columns,
				values:  test.values,
			}
			got, err := snapshot.determinant(test.n)
			if err != nil || math.Abs(got-test.want) > 1e-12 {
				t.Fatalf("determinant = %v, error = %v, want %v", got, err, test.want)
			}
			dense := make([]float64, test.n*test.n)
			for row := range test.n {
				for i := test.offsets[row]; i < test.offsets[row+1]; i++ {
					dense[row*test.n+test.columns[i]] = test.values[i]
				}
			}
			want, err := dssDeterminant(dense, test.n)
			if err != nil || math.Abs(got-want) > 1e-12 {
				t.Fatalf("sparse determinant = %v, dense determinant = %v, error = %v", got, want, err)
			}
		})
	}
}

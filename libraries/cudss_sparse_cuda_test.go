//go:build cuda

package libraries

import (
	"errors"
	"math"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/memory"
)

func TestCuDSSNativeSparseFloat64Diagnostics(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	for _, symmetry := range []bool{false, true} {
		t.Run(map[bool]string{false: "general", true: "symmetric"}[symmetry], func(t *testing.T) {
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
			rows, columns, values := alloc(12), alloc(16), alloc(32)
			rhs, output := alloc(16), alloc(16)
			if err := writeInt32Memory(rows, []int32{0, 2, 4}, 3); err != nil {
				t.Fatal(err)
			}
			if err := writeInt32Memory(columns, []int32{0, 1, 0, 1}, 4); err != nil {
				t.Fatal(err)
			}
			if err := writeMathFloat64Memory(values, []float64{4, 1, 1, 3}); err != nil {
				t.Fatal(err)
			}
			if err := writeMathFloat64Memory(rhs, []float64{1, 2}); err != nil {
				t.Fatal(err)
			}
			matrix, err := CreateDSSMatrix(2, 4, rows, columns, values, DSSMatrixFormatCSR, symmetry)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := matrix.Destroy(); err != nil {
					t.Error(err)
				}
			})
			config := DSSConfig{SkipDeterminant: true, Symmetry: symmetry}
			if symmetry {
				config.Factorization = DSSFactorizationCholesky
			}
			handle, err := CreateNativeDSSHandleOnDevice(config, 0)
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
			info, err := handle.Solve(rhs, output, 1)
			if err != nil {
				t.Fatal(err)
			}
			result, err := readMathFloat64Memory(output, 2)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(result[0]-1.0/11) > 1e-12 || math.Abs(result[1]-7.0/11) > 1e-12 || info.Residual > 1e-12 {
				t.Fatalf("solution = %v, diagnostics = %+v", result, info)
			}
		})
	}
}

func TestCuDSSNativeSparseWithoutDeterminant(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	const n = 4096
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
	rows, columns, values := alloc(n+1), alloc(n), alloc(n)
	rhs, output := alloc(2*n), alloc(2*n)
	offsets := make([]int32, n+1)
	indices := make([]int32, n)
	diagonal := make([]float32, n)
	right := make([]float32, 2*n)
	for i := range n {
		offsets[i], indices[i], diagonal[i] = int32(i), int32(i), 2
		right[i], right[n+i] = 2, 4
	}
	offsets[n] = n
	if err := writeInt32Memory(rows, offsets, len(offsets)); err != nil {
		t.Fatal(err)
	}
	if err := writeInt32Memory(columns, indices, len(indices)); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(values, diagonal); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(rhs, right); err != nil {
		t.Fatal(err)
	}
	matrix, err := CreateDSSMatrix(n, n, rows, columns, values, DSSMatrixFormatCSR, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := matrix.Destroy(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateNativeDSSHandleOnDevice(DSSConfig{SkipDeterminant: true}, 0)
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
	if handle.dense != nil || handle.sparseDiagnostics == nil || len(handle.sparseDiagnostics.values) != n {
		t.Fatal("expected sparse diagnostics without dense host storage")
	}
	infos, err := handle.SolveMultiple(rhs, output, 2)
	if err != nil {
		t.Fatal(err)
	}
	result, err := readMathFloat32Memory(output, 2*n)
	if err != nil {
		t.Fatal(err)
	}
	for i := range n {
		if result[i] != 1 || result[n+i] != 2 {
			t.Fatalf("solution[%d] = %v, %v", i, result[i], result[n+i])
		}
	}
	for _, info := range infos {
		if info.Residual != 0 || !math.IsNaN(info.Determinant) {
			t.Fatalf("unexpected diagnostics: %+v", info)
		}
	}
	if _, err := handle.GetDeterminant(); !errors.Is(err, ErrDSSDeterminantUnavailable) {
		t.Fatalf("determinant error = %v", err)
	}
	for i := range diagonal {
		diagonal[i] = 4
	}
	if err := writeMathFloat32Memory(values, diagonal); err != nil {
		t.Fatal(err)
	}
	if err := handle.Refactor(matrix); err != nil {
		t.Fatal(err)
	}
	info, err := handle.Solve(rhs, output, 2)
	if err != nil || info.Residual != 0 {
		t.Fatalf("refactored solve: info = %+v, error = %v", info, err)
	}
	result, err = readMathFloat32Memory(output, 2*n)
	if err != nil || result[0] != 0.5 || result[n] != 1 {
		t.Fatalf("refactored solution = %v, error = %v", result, err)
	}
}

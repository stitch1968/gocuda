//go:build cuda

package libraries

import (
	"errors"
	"math"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/internal"
	"github.com/stitch1968/gocuda/kernels"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func TestCuDSSNativeMixedValueGather(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	const n = 769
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
	source, indices, destination := alloc(n*8), alloc(n*4), alloc(n*8)
	input := make([]float64, n)
	mapping := make([]int32, n)
	for i := range input {
		input[i] = float64(i) + 0.25
		mapping[i] = int32(n - 1 - i)
	}
	if err := writeMathFloat64Memory(source, input); err != nil {
		t.Fatal(err)
	}
	if err := writeInt32Memory(indices, mapping, n); err != nil {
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
	gather, err := module.Function("dss_gather_f64")
	if err != nil {
		t.Fatal(err)
	}
	if err := gather.Launch(stream, kernels.Dim3{X: 2, Y: 1, Z: 1}, kernels.Dim3{X: 256, Y: 1, Z: 1}, 0,
		kernels.BufferArg(source, 0), kernels.BufferArg(indices, 0), kernels.BufferArg(destination, 0), kernels.Uint64Arg(n)); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathFloat64Memory(destination, n)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range got {
		if value != input[mapping[i]] {
			t.Fatalf("gather[%d] = %v, want %v", i, value, input[mapping[i]])
		}
	}
}

func TestCuDSSNativeInitializeValuesAfterMatrixCreation(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	for _, width := range []int{4, 8} {
		t.Run(map[int]string{4: "float32", 8: "float64"}[width], func(t *testing.T) {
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
			rows, columns, values := alloc(12), alloc(8), alloc(int64(2*width))
			rhs, output := alloc(16), alloc(16)
			if err := writeInt32Memory(rows, []int32{0, 1, 2}, 3); err != nil {
				t.Fatal(err)
			}
			if err := writeInt32Memory(columns, []int32{0, 1}, 2); err != nil {
				t.Fatal(err)
			}
			matrix, err := CreateDSSMatrix(2, 2, rows, columns, values, DSSMatrixFormatCSR, true)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := matrix.Destroy(); err != nil {
					t.Error(err)
				}
			})
			if width == 4 {
				err = writeMathFloat32Memory(values, []float32{2, 4})
			} else {
				err = writeMathFloat64Memory(values, []float64{2, 4})
			}
			if err != nil {
				t.Fatal(err)
			}
			if err := writeMathFloat64Memory(rhs, []float64{6, 8}); err != nil {
				t.Fatal(err)
			}
			handle, err := CreateNativeDSSHandleOnDevice(DSSConfig{Factorization: DSSFactorizationCholesky, Symmetry: true}, 0)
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
			if _, err := handle.Solve(rhs, output, 1); err != nil {
				t.Fatal(err)
			}
			got, err := readMathFloat64Memory(output, 2)
			if err != nil {
				t.Fatal(err)
			}
			if math.IsNaN(got[0]) || math.IsNaN(got[1]) || math.Abs(got[0]-3) > 1e-12 || math.Abs(got[1]-2) > 1e-12 {
				t.Fatalf("solution = %v", got)
			}
		})
	}
}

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
			config := DSSConfig{Symmetry: symmetry}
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
			if handle.dense != nil || handle.sparseDiagnostics == nil {
				t.Fatal("native sparse diagnostics must not retain a dense matrix")
			}
			if determinant, err := handle.GetDeterminant(); err != nil || math.Abs(determinant-11) > 1e-12 {
				t.Fatalf("determinant = %v, error = %v, want 11", determinant, err)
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

func TestCuDSSNativeTriangularSymmetricCSR(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	for _, tc := range []struct {
		name    string
		rows    []int32
		columns []int32
		values  []float64
		updated []float64
		float32 bool
	}{
		{"upper", []int32{0, 2, 3}, []int32{0, 1, 1}, []float64{4, 1, 3}, []float64{4, 2, 3}, false},
		{"lower", []int32{0, 1, 3}, []int32{0, 0, 1}, []float64{4, 1, 3}, []float64{4, 2, 3}, false},
		{"lower-float32", []int32{0, 1, 3}, []int32{0, 0, 1}, []float64{4, 1, 3}, []float64{4, 2, 3}, true},
		{"full-conflicting-values", []int32{0, 2, 4}, []int32{0, 1, 0, 1}, []float64{4, 9, 1, 3}, []float64{4, 8, 2, 3}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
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
			nnz := len(tc.columns)
			valueSize := 8
			if tc.float32 {
				valueSize = 4
			}
			rows, columns, values := alloc(12), alloc(int64(nnz*4)), alloc(int64(nnz*valueSize))
			rhs, output := alloc(16), alloc(int64(2*valueSize))
			readOutput := func() []float64 {
				t.Helper()
				if tc.float32 {
					result, err := readMathFloat32Memory(output, 2)
					if err != nil {
						t.Fatal(err)
					}
					return []float64{float64(result[0]), float64(result[1])}
				}
				result, err := readMathFloat64Memory(output, 2)
				if err != nil {
					t.Fatal(err)
				}
				return result
			}
			tolerance := 1e-12
			if tc.float32 {
				tolerance = 1e-6
			}
			writeValues := func(data []float64) {
				t.Helper()
				if tc.float32 {
					converted := make([]float32, len(data))
					for i, value := range data {
						converted[i] = float32(value)
					}
					if err := writeMathFloat32Memory(values, converted); err != nil {
						t.Fatal(err)
					}
				} else if err := writeMathFloat64Memory(values, data); err != nil {
					t.Fatal(err)
				}
			}
			if err := writeInt32Memory(rows, tc.rows, 3); err != nil {
				t.Fatal(err)
			}
			if err := writeInt32Memory(columns, tc.columns, nnz); err != nil {
				t.Fatal(err)
			}
			writeValues(tc.values)
			if err := writeMathFloat64Memory(rhs, []float64{1, 2}); err != nil {
				t.Fatal(err)
			}
			matrix, err := CreateDSSMatrix(2, nnz, rows, columns, values, DSSMatrixFormatCSR, true)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := matrix.Destroy(); err != nil {
					t.Error(err)
				}
			})
			second, err := CreateDSSMatrix(2, nnz, rows, columns, values, DSSMatrixFormatCSR, true)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := second.Destroy(); err != nil {
					t.Error(err)
				}
			})
			handle, err := CreateNativeDSSHandleOnDevice(DSSConfig{Factorization: DSSFactorizationCholesky, Symmetry: true, SkipDeterminant: true}, 0)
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
			for phase, expected := range [][2]float64{{1.0 / 11, 7.0 / 11}, {-1.0 / 8, 3.0 / 4}} {
				if phase == 1 {
					writeValues(tc.updated)
					if err := handle.Refactor(second); err != nil {
						t.Fatal(err)
					}
				}
				info, err := handle.Solve(rhs, output, 1)
				if err != nil {
					t.Fatal(err)
				}
				result := readOutput()
				if math.IsNaN(result[0]) || math.IsNaN(result[1]) || math.Abs(result[0]-expected[0]) > tolerance || math.Abs(result[1]-expected[1]) > tolerance || info.Residual > tolerance {
					t.Fatalf("phase %d: solution = %v, diagnostics = %+v", phase, result, info)
				}
			}
			if nnz == 3 {
				newRows, newColumns := []int32{0, 2, 3}, []int32{0, 1, 1}
				if tc.name == "upper" {
					newRows, newColumns = []int32{0, 1, 3}, []int32{0, 0, 1}
				}
				if err := writeInt32Memory(rows, newRows, 3); err != nil {
					t.Fatal(err)
				}
				if err := writeInt32Memory(columns, newColumns, nnz); err != nil {
					t.Fatal(err)
				}
				writeValues(tc.values)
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
				result := readOutput()
				if math.IsNaN(result[0]) || math.IsNaN(result[1]) || math.Abs(result[0]-1.0/11) > tolerance || math.Abs(result[1]-7.0/11) > tolerance || info.Residual > tolerance {
					t.Fatalf("reanalysis: solution = %v, diagnostics = %+v", result, info)
				}
			}
		})
	}
}

func TestCuDSSNativeMixedSymmetricCSR(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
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
	rows, columns, values := alloc(16), alloc(24), alloc(48)
	rhs, output := alloc(24), alloc(24)
	if err := writeInt32Memory(rows, []int32{0, 2, 4, 6}, 4); err != nil {
		t.Fatal(err)
	}
	if err := writeInt32Memory(columns, []int32{0, 1, 1, 2, 1, 2}, 6); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat64Memory(values, []float64{4, 1, 4, 9, 1, 4}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat64Memory(rhs, []float64{6, 12, 14}); err != nil {
		t.Fatal(err)
	}
	matrix, err := CreateDSSMatrix(3, 6, rows, columns, values, DSSMatrixFormatCSR, true)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := matrix.Destroy(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateNativeDSSHandleOnDevice(DSSConfig{Factorization: DSSFactorizationCholesky, Symmetry: true}, 0)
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
	result, err := readMathFloat64Memory(output, 3)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range result {
		if math.IsNaN(value) || math.Abs(value-float64(i+1)) > 1e-12 {
			t.Fatalf("mixed layout: solution = %v, diagnostics = %+v", result, info)
		}
	}
	if info.Residual > 1e-12 {
		t.Fatalf("mixed layout: diagnostics = %+v", info)
	}
	if err := writeInt32Memory(columns, []int32{0, 2, 1, 2, 1, 2}, 6); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat64Memory(rhs, []float64{7, 11, 15}); err != nil {
		t.Fatal(err)
	}
	if err := handle.Analyze(matrix); err != nil {
		t.Fatal(err)
	}
	if err := handle.Factor(matrix); err != nil {
		t.Fatal(err)
	}
	info, err = handle.Solve(rhs, output, 1)
	if err != nil {
		t.Fatal(err)
	}
	result, err = readMathFloat64Memory(output, 3)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range result {
		if math.IsNaN(value) || math.Abs(value-float64(i+1)) > 1e-12 {
			t.Fatalf("reanalysed mixed layout: solution = %v, diagnostics = %+v", result, info)
		}
	}
	if info.Residual > 1e-12 {
		t.Fatalf("reanalysed mixed layout: diagnostics = %+v", info)
	}
	if err := writeInt32Memory(columns, []int32{0, 1, 0, 1, 1, 2}, 6); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat64Memory(values, []float64{4, 9, 1, 4, 1, 4}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat64Memory(rhs, []float64{6, 12, 14}); err != nil {
		t.Fatal(err)
	}
	if err := handle.Analyze(matrix); err != nil {
		t.Fatal(err)
	}
	if err := handle.Factor(matrix); err != nil {
		t.Fatal(err)
	}
	info, err = handle.Solve(rhs, output, 1)
	if err != nil {
		t.Fatal(err)
	}
	result, err = readMathFloat64Memory(output, 3)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range result {
		if math.IsNaN(value) || math.Abs(value-float64(i+1)) > 1e-12 {
			t.Fatalf("accepted mixed layout: solution = %v, diagnostics = %+v", result, info)
		}
	}
	if info.Residual > 1e-12 {
		t.Fatalf("accepted mixed layout: diagnostics = %+v", info)
	}
}

func TestCuDSSNativeMixedSymmetricRefactor(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	for _, tc := range []struct {
		name            string
		float32Values   bool
		skipDiagnostics bool
	}{
		{"float32", true, false},
		{"diagnostic-free-float64", false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const n = 300
			offsets := make([]int32, n+1)
			var columns []int32
			var values []float64
			var diagonal []int
			for row := 0; row < n; row++ {
				diagonal = append(diagonal, len(values))
				columns = append(columns, int32(row))
				values = append(values, 4)
				if row > 0 && ((row-1)%2 == 1 || row == 1) {
					columns = append(columns, int32(row-1))
					values = append(values, 1)
				}
				if row+1 < n && row%2 == 0 {
					columns = append(columns, int32(row+1))
					value := 1.0
					if row == 0 {
						value = 9
					}
					values = append(values, value)
				}
				offsets[row+1] = int32(len(columns))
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
			valueWidth := 8
			if tc.float32Values {
				valueWidth = 4
			}
			rowMem := alloc(int64(len(offsets) * 4))
			colMem := alloc(int64(len(columns) * 4))
			valueMem := alloc(int64(len(values) * valueWidth))
			rhs, output := alloc(n*8), alloc(n*8)
			if err := writeInt32Memory(rowMem, offsets, len(offsets)); err != nil {
				t.Fatal(err)
			}
			if err := writeInt32Memory(colMem, columns, len(columns)); err != nil {
				t.Fatal(err)
			}
			writeValues := func() {
				t.Helper()
				if tc.float32Values {
					converted := make([]float32, len(values))
					for i, value := range values {
						converted[i] = float32(value)
					}
					if err := writeMathFloat32Memory(valueMem, converted); err != nil {
						t.Fatal(err)
					}
				} else if err := writeMathFloat64Memory(valueMem, values); err != nil {
					t.Fatal(err)
				}
			}
			writeValues()
			newMatrix := func() *DSSMatrix {
				t.Helper()
				matrix, err := CreateDSSMatrix(n, len(columns), rowMem, colMem, valueMem, DSSMatrixFormatCSR, true)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() {
					if err := matrix.Destroy(); err != nil {
						t.Error(err)
					}
				})
				return matrix
			}
			first, second := newMatrix(), newMatrix()
			handle, err := CreateNativeDSSHandleOnDevice(DSSConfig{Factorization: DSSFactorizationCholesky, Symmetry: true, SkipDeterminant: true, SkipDiagnostics: tc.skipDiagnostics}, 0)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := handle.Destroy(); err != nil {
					t.Error(err)
				}
			})
			var stream *streams.NativeStream
			if tc.skipDiagnostics {
				stream, err = streams.NewNativeStream(0, streams.StreamNonBlocking)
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
			}
			if err := handle.Analyze(first); err != nil {
				t.Fatal(err)
			}
			if err := handle.Factor(first); err != nil {
				t.Fatal(err)
			}
			for phase := 0; phase < 2; phase++ {
				diag := 4.0
				if phase == 1 {
					diag = 5
					for _, i := range diagonal {
						values[i] = diag
					}
					writeValues()
					if err := handle.Refactor(second); err != nil {
						t.Fatal(err)
					}
				}
				b := make([]float64, n)
				for i := range b {
					b[i] = diag + 2
				}
				b[0], b[n-1] = diag+1, diag+1
				if err := writeMathFloat64Memory(rhs, b); err != nil {
					t.Fatal(err)
				}
				if tc.skipDiagnostics {
					if err := handle.SolveAsync(stream, rhs, output, 1); err != nil {
						t.Fatal(err)
					}
					if err := handle.Synchronize(); err != nil {
						t.Fatal(err)
					}
				} else if _, err := handle.Solve(rhs, output, 1); err != nil {
					t.Fatal(err)
				}
				got, err := readMathFloat64Memory(output, n)
				if err != nil {
					t.Fatal(err)
				}
				for i, value := range got {
					if math.IsNaN(value) || math.Abs(value-1) > 1e-10 {
						t.Fatalf("phase %d solution[%d]=%v", phase, i, value)
					}
				}
			}
		})
	}
}

func TestCuDSSNativeFactorizationDeviceErrorRecovery(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	for _, skipDiagnostics := range []bool{false, true} {
		t.Run(map[bool]string{false: "diagnostics", true: "no-diagnostics"}[skipDiagnostics], func(t *testing.T) {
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
			rows, columns, values := alloc(12), alloc(8), alloc(16)
			rhs, output := alloc(16), alloc(16)
			if err := writeInt32Memory(rows, []int32{0, 1, 2}, 3); err != nil {
				t.Fatal(err)
			}
			if err := writeInt32Memory(columns, []int32{0, 1}, 2); err != nil {
				t.Fatal(err)
			}
			if err := writeMathFloat64Memory(values, []float64{2, -1}); err != nil {
				t.Fatal(err)
			}
			matrix, err := CreateDSSMatrix(2, 2, rows, columns, values, DSSMatrixFormatCSR, true)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := matrix.Destroy(); err != nil {
					t.Error(err)
				}
			})
			handle, err := CreateNativeDSSHandleOnDevice(DSSConfig{
				Factorization: DSSFactorizationCholesky, Symmetry: true,
				SkipDeterminant: true, SkipDiagnostics: skipDiagnostics,
			}, 0)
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
			assertFactorError := func(err error) {
				t.Helper()
				var deviceErr *DSSDeviceExecutionError
				if !errors.As(err, &deviceErr) || deviceErr.Phase != "factorization" || deviceErr.Code <= 0 {
					t.Fatalf("expected positive factorization device error, got %v", err)
				}
				if handle.factored {
					t.Fatal("failed factorization must invalidate factors")
				}
			}
			assertFactorError(handle.Factor(matrix))
			if err := writeMathFloat64Memory(values, []float64{2, 4}); err != nil {
				t.Fatal(err)
			}
			if err := handle.Factor(matrix); err != nil {
				t.Fatalf("factorization after correcting values: %v", err)
			}
			if err := writeMathFloat64Memory(rhs, []float64{2, 8}); err != nil {
				t.Fatal(err)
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
			if err := handle.SolveAsync(stream, rhs, output, 1); err != nil {
				t.Fatal(err)
			}
			if err := handle.Synchronize(); err != nil {
				t.Fatal(err)
			}
			result, err := readMathFloat64Memory(output, 2)
			if err != nil {
				t.Fatal(err)
			}
			if math.IsNaN(result[0]) || math.IsNaN(result[1]) || math.Abs(result[0]-1) > 1e-12 || math.Abs(result[1]-2) > 1e-12 {
				t.Fatalf("recovered solution = %v", result)
			}
			if err := handle.SolveAsync(stream, rhs, output, 1); err != nil {
				t.Fatal(err)
			}
			if err := internal.RunOnDevice(0, func() error { return setNativeDSSInfo(handle, 17) }); err != nil {
				t.Fatal(err)
			}
			var deviceErr *DSSDeviceExecutionError
			if err := handle.Synchronize(); !errors.As(err, &deviceErr) || deviceErr.Phase != "solve" || deviceErr.Code != 17 {
				t.Fatalf("injected asynchronous device status: %v", err)
			}
			if handle.factored {
				t.Fatal("device solve failure must invalidate factors")
			}
			if err := handle.Factor(matrix); err != nil {
				t.Fatalf("factorization after solve error: %v", err)
			}
			if err := writeMathFloat64Memory(values, []float64{2, -1}); err != nil {
				t.Fatal(err)
			}
			assertFactorError(handle.Refactor(matrix))
			if err := writeMathFloat64Memory(values, []float64{2, 4}); err != nil {
				t.Fatal(err)
			}
			if err := handle.Factor(matrix); err != nil {
				t.Fatalf("factorization after failed refactor: %v", err)
			}
		})
	}
}

func TestCuDSSNativeAsyncAnalyzeFactorPipeline(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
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
	rows, columns, values := alloc(12), alloc(8), alloc(16)
	rhs, output := alloc(16), alloc(16)
	if err := writeInt32Memory(rows, []int32{0, 1, 2}, 3); err != nil {
		t.Fatal(err)
	}
	if err := writeInt32Memory(columns, []int32{0, 1}, 2); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat64Memory(values, []float64{2, 4}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat64Memory(rhs, []float64{2, 4}); err != nil {
		t.Fatal(err)
	}
	matrix, err := CreateDSSMatrix(2, 2, rows, columns, values, DSSMatrixFormatCSR, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = matrix.Destroy() })
	handle, err := CreateNativeDSSHandleOnDevice(DSSConfig{SkipDeterminant: true, MatrixFormat: DSSMatrixFormatCSR}, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = handle.Destroy() })
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = stream.Close() })
	if err := handle.AnalyzeAsync(stream, matrix); err != nil {
		t.Fatal(err)
	}
	if err := handle.FactorAsync(stream, matrix); err != nil {
		t.Fatal(err)
	}
	if err := handle.SolveAsync(stream, rhs, output, 1); err != nil {
		t.Fatal(err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got, err := readMathFloat64Memory(output, 2)
	if err != nil || math.Abs(got[0]-1) > 1e-12 || math.Abs(got[1]-1) > 1e-12 {
		t.Fatalf("solution = %v, error = %v", got, err)
	}
}

func TestCuDSSNativeAsyncWithoutDiagnostics(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !cudssNativeAvailable() {
		t.Skip("native cuDSS unavailable")
	}
	if _, err := CreateNativeDSSHandleOnDevice(DSSConfig{SkipDiagnostics: true}, 0); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("diagnostic-free handle without SkipDeterminant: %v", err)
	}
	const n, nrhs = 16384, 2
	const nnz = 3*n - 2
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
	rows, columns, values := alloc((n+1)*4), alloc(nnz*4), alloc(nnz*8)
	rhs, output := alloc(n*nrhs*8), alloc(n*nrhs*8)
	rhs32, output32 := alloc(n*nrhs*4), alloc(n*nrhs*4)
	offsets := make([]int32, n+1)
	indices := make([]int32, 0, nnz)
	coefficients := make([]float64, 0, nnz)
	for row := range n {
		offsets[row] = int32(len(indices))
		if row > 0 {
			indices = append(indices, int32(row-1))
			coefficients = append(coefficients, -1)
		}
		indices = append(indices, int32(row))
		coefficients = append(coefficients, 4)
		if row+1 < n {
			indices = append(indices, int32(row+1))
			coefficients = append(coefficients, -1)
		}
	}
	offsets[n] = int32(len(indices))
	if err := writeInt32Memory(rows, offsets, n+1); err != nil {
		t.Fatal(err)
	}
	if err := writeInt32Memory(columns, indices, nnz); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat64Memory(values, coefficients); err != nil {
		t.Fatal(err)
	}
	matrix, err := CreateDSSMatrix(n, nnz, rows, columns, values, DSSMatrixFormatCSR, true)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := matrix.Destroy(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateNativeDSSHandleOnDevice(DSSConfig{
		Factorization: DSSFactorizationCholesky, Symmetry: true, SkipDeterminant: true, SkipDiagnostics: true,
	}, 0)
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
	if handle.dense != nil || handle.sparseDiagnostics != nil {
		t.Fatal("diagnostic-free factorization retained a host value snapshot")
	}
	if _, err := handle.GetDeterminant(); !errors.Is(err, ErrDSSDeterminantUnavailable) {
		t.Fatalf("diagnostic-free determinant: %v", err)
	}
	float32Values := alloc(nnz * 4)
	coefficients32 := make([]float32, nnz)
	for i, value := range coefficients {
		coefficients32[i] = float32(value)
	}
	if err := writeMathFloat32Memory(float32Values, coefficients32); err != nil {
		t.Fatal(err)
	}
	float32Matrix, err := CreateDSSMatrix(n, nnz, rows, columns, float32Values, DSSMatrixFormatCSR, true)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := float32Matrix.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := handle.Factor(float32Matrix); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("diagnostic-free float32 matrix: %v", err)
	}
	if _, err := handle.Solve(rhs, output, nrhs); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("diagnostic-free synchronous solve: %v", err)
	}
	if _, err := handle.SolveMultiple(rhs, output, nrhs); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("diagnostic-free multiple solve: %v", err)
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
	for _, diagonal := range []float64{4, 5} {
		if diagonal != 4 {
			for row := range n {
				index := int(offsets[row])
				if row > 0 {
					index++
				}
				coefficients[index] = diagonal
			}
			if err := writeMathFloat64Memory(values, coefficients); err != nil {
				t.Fatal(err)
			}
			if err := handle.Refactor(matrix); err != nil {
				t.Fatal(err)
			}
			if handle.dense != nil || handle.sparseDiagnostics != nil {
				t.Fatal("diagnostic-free refactorization retained a host value snapshot")
			}
		}
		right := make([]float64, n*nrhs)
		for row := range n {
			value := diagonal - 2
			if row == 0 || row == n-1 {
				value++
			}
			right[row], right[n+row] = value, 2*value
		}
		if err := writeMathFloat64Memory(rhs, right); err != nil {
			t.Fatal(err)
		}
		if err := handle.SolveAsync(stream, rhs, output, nrhs); err != nil {
			t.Fatal(err)
		}
		if err := handle.Synchronize(); err != nil {
			t.Fatal(err)
		}
		result, err := readMathFloat64Memory(output, n*nrhs)
		if err != nil {
			t.Fatal(err)
		}
		for row := range n {
			if math.IsNaN(result[row]) || math.IsNaN(result[n+row]) || math.Abs(result[row]-1) > 1e-12 || math.Abs(result[n+row]-2) > 1e-12 {
				t.Fatalf("diagonal %g, solution[%d] = %g, %g", diagonal, row, result[row], result[n+row])
			}
		}
	}
	right32 := make([]float32, n*nrhs)
	for row := range n {
		value := float32(3)
		if row == 0 || row == n-1 {
			value++
		}
		right32[row], right32[n+row] = value, 2*value
	}
	if err := writeMathFloat32Memory(rhs32, right32); err != nil {
		t.Fatal(err)
	}
	if err := handle.SolveAsyncFloat32(stream, rhs32, output32, nrhs); err != nil {
		t.Fatal(err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	result32, err := readMathFloat32Memory(output32, n*nrhs)
	if err != nil {
		t.Fatal(err)
	}
	for row := range n {
		if math.IsNaN(float64(result32[row])) || math.IsNaN(float64(result32[n+row])) || math.Abs(float64(result32[row]-1)) > 1e-6 || math.Abs(float64(result32[n+row]-2)) > 1e-6 {
			t.Fatalf("float32 solution[%d] = %g, %g", row, result32[row], result32[n+row])
		}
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
	source64, rhs64, output64 := alloc(4*n), alloc(4*n), alloc(4*n)
	right64 := make([]float64, 2*n)
	for i := range n {
		right64[i], right64[n+i] = 2, 4
	}
	if err := writeMathFloat64Memory(source64, right64); err != nil {
		t.Fatal(err)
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
	if err := stream.CopyAsync(rhs64, source64, 16*n); err != nil {
		t.Fatal(err)
	}
	if err := handle.SolveAsync(stream, rhs64, output64, 2); err != nil {
		t.Fatal(err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	asyncResult, err := readMathFloat64Memory(output64, 2*n)
	if err != nil {
		t.Fatal(err)
	}
	for i := range n {
		if math.Abs(asyncResult[i]-0.5) > 1e-12 || math.IsNaN(asyncResult[i]) ||
			math.Abs(asyncResult[n+i]-1) > 1e-12 || math.IsNaN(asyncResult[n+i]) {
			t.Fatalf("async solution[%d] = %v, %v", i, asyncResult[i], asyncResult[n+i])
		}
	}
	if err := handle.SolveAsyncFloat32(stream, rhs, output, 2); err != nil {
		t.Fatal(err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	result, err = readMathFloat32Memory(output, 2*n)
	if err != nil {
		t.Fatal(err)
	}
	for i := range n {
		if result[i] != 0.5 || result[n+i] != 1 {
			t.Fatalf("async float32 solution[%d] = %v, %v", i, result[i], result[n+i])
		}
	}
}

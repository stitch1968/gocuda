package libraries

import (
	"fmt"
	"math"
	"slices"
)

type dssSparseDiagnostics struct {
	offsets []int
	columns []int
	values  []float64
}

func newDSSSparseDiagnostics(matrix *DSSMatrix, offsets, columns []int32) (*dssSparseDiagnostics, error) {
	values, err := readDSSFloatValues(matrix.values, matrix.nnz)
	if err != nil {
		return nil, err
	}
	rows := make([]map[int]float64, matrix.n)
	set := func(row, col int, value float64) {
		if rows[row] == nil {
			rows[row] = make(map[int]float64)
		}
		rows[row][col] = value
	}
	for row := range matrix.n {
		for i := offsets[row]; i < offsets[row+1]; i++ {
			col := int(columns[i])
			set(row, col, values[i])
			if matrix.symmetry && row != col {
				set(col, row, values[i])
			}
		}
	}
	snapshot := &dssSparseDiagnostics{offsets: make([]int, matrix.n+1)}
	for row, entries := range rows {
		cols := make([]int, 0, len(entries))
		for col := range entries {
			cols = append(cols, col)
		}
		slices.Sort(cols)
		for _, col := range cols {
			snapshot.columns = append(snapshot.columns, col)
			snapshot.values = append(snapshot.values, entries[col])
		}
		snapshot.offsets[row+1] = len(snapshot.columns)
	}
	return snapshot, nil
}

func (snapshot *dssSparseDiagnostics) determinant(n int) (float64, error) {
	if n <= 0 || len(snapshot.offsets) != n+1 || snapshot.offsets[0] != 0 ||
		snapshot.offsets[n] != len(snapshot.columns) || len(snapshot.columns) != len(snapshot.values) {
		return 0, fmt.Errorf("invalid cuDSS sparse determinant dimensions")
	}
	rows := make([]map[int]float64, n)
	for row := range n {
		start, end := snapshot.offsets[row], snapshot.offsets[row+1]
		if start < 0 || end < start || end > len(snapshot.columns) {
			return 0, fmt.Errorf("invalid cuDSS sparse determinant row offsets")
		}
		for i := start; i < end; i++ {
			col := snapshot.columns[i]
			if col < 0 || col >= n {
				return 0, fmt.Errorf("invalid cuDSS sparse determinant column index")
			}
			if snapshot.values[i] != 0 {
				if rows[row] == nil {
					rows[row] = make(map[int]float64)
				}
				rows[row][col] = snapshot.values[i]
			}
		}
	}

	sign := 1.0
	for pivot := range n {
		maxRow := pivot
		maxValue := math.Abs(rows[pivot][pivot])
		for row := pivot + 1; row < n; row++ {
			if candidate := math.Abs(rows[row][pivot]); candidate > maxValue {
				maxValue = candidate
				maxRow = row
			}
		}
		if maxValue == 0 {
			return 0, nil
		}
		if maxRow != pivot {
			rows[pivot], rows[maxRow] = rows[maxRow], rows[pivot]
			sign = -sign
		}

		pivotValue := rows[pivot][pivot]
		for row := pivot + 1; row < n; row++ {
			rowPivot := rows[row][pivot]
			if rowPivot == 0 {
				continue
			}
			factor := rowPivot / pivotValue
			for col, value := range rows[pivot] {
				if col < pivot {
					continue
				}
				updated := rows[row][col] - factor*value
				if updated == 0 {
					delete(rows[row], col)
				} else {
					if rows[row] == nil {
						rows[row] = make(map[int]float64)
					}
					rows[row][col] = updated
				}
			}
			delete(rows[row], pivot)
		}
	}

	result := sign
	for i := range n {
		result *= rows[i][i]
	}
	return result, nil
}

func (handle *DSSHandle) solutionDiagnostics(x, b []float64) (*DSSSolutionInfo, error) {
	if handle.sparseDiagnostics == nil {
		return dssSolutionDiagnostics(handle.dense, handle.n, x, b, handle.det)
	}
	return handle.sparseDiagnostics.solutionDiagnostics(handle.n, x, b, handle.det)
}

func (snapshot *dssSparseDiagnostics) solutionDiagnostics(n int, x, b []float64, determinant float64) (*DSSSolutionInfo, error) {
	if n <= 0 || len(x) != n || len(b) != n || len(snapshot.offsets) != n+1 {
		return nil, fmt.Errorf("invalid cuDSS diagnostic dimensions")
	}
	normX, normB, err := dssDiagnosticVectorNorms(x, b)
	if err != nil {
		return nil, err
	}
	normA, maxResidual, componentwise := 0.0, 0.0, 0.0
	for row := range n {
		sum, rowNorm, denominator := 0.0, 0.0, math.Abs(b[row])
		for i := snapshot.offsets[row]; i < snapshot.offsets[row+1]; i++ {
			value := snapshot.values[i]
			if !dssFinite(value) {
				return nil, fmt.Errorf("cuDSS matrix contains non-finite values")
			}
			product := value * x[snapshot.columns[i]]
			sum += product
			rowNorm += math.Abs(value)
			denominator += math.Abs(product)
		}
		residual := math.Abs(sum - b[row])
		if !dssFinite(sum) || !dssFinite(rowNorm) || !dssFinite(denominator) || !dssFinite(residual) {
			return nil, fmt.Errorf("cuDSS diagnostic computation overflowed")
		}
		normA = math.Max(normA, rowNorm)
		maxResidual = math.Max(maxResidual, residual)
		if denominator != 0 {
			componentwise = math.Max(componentwise, residual/denominator)
		}
	}
	return dssDiagnosticResult(normA, normX, normB, maxResidual, componentwise, determinant)
}

//go:build !cuda

package libraries

import (
	"fmt"

	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func cudssNativeAvailable() bool {
	return false
}

func createNativeDSSHandle(config DSSConfig) (*DSSHandle, error) {
	return nil, fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func createNativeDSSMatrix(n, nnz int, rowPtr, colInd, values *memory.Memory, format DSSMatrixFormat, symmetry bool) (*DSSMatrix, error) {
	return nil, fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func analyzeNativeDSS(handle *DSSHandle, matrix *DSSMatrix) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func factorNativeDSS(handle *DSSHandle, matrix *DSSMatrix) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func setNativeDSSMatrixViewAsync(matrix *DSSMatrix, view dssNativeMatrixView, pattern *dssNativeCSRPattern) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func analyzeNativeDSSAsync(handle *DSSHandle, stream *streams.NativeStream, matrix *DSSMatrix) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func factorNativeDSSAsync(handle *DSSHandle, stream *streams.NativeStream, matrix *DSSMatrix) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

type dssNativeMixedCSR struct{}

func setNativeDSSMatrixView(matrix *DSSMatrix, view dssNativeMatrixView, pattern *dssNativeCSRPattern) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func resetNativeDSSInfo(handle *DSSHandle) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func setNativeDSSInfo(handle *DSSHandle, code int) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func checkNativeDSSInfo(handle *DSSHandle, phase string) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func refreshNativeDSSValues(matrix *DSSMatrix) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func solveNativeDSS(handle *DSSHandle, b, x *memory.Memory, nrhs int, retained []*memory.Retention) (*DSSSolutionInfo, bool, error) {
	return nil, false, fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func solveNativeDSSAsync(handle *DSSHandle, stream *streams.NativeStream, b, x *memory.Memory, nrhs, width int, retained []*memory.Retention, streamRetention *streams.NativeStreamRetention, transferred *bool) error {
	return fmt.Errorf("native cuDSS backend requires a CUDA-tagged build")
}

func destroyNativeDSSHandle(handle *DSSHandle) error {
	return nil
}

func destroyNativeDSSMatrix(matrix *DSSMatrix) error {
	return nil
}

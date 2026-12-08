package libraries

import (
	"errors"
	"sync"
	"testing"

	"github.com/stitch1968/gocuda/memory"
)

func TestCuDSSMatrixRetentionAndOwnership(t *testing.T) {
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
	first, err := CreateDSSHandle(DSSConfig{MatrixFormat: DSSMatrixFormatCSR})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := first.Destroy(); err != nil {
			t.Error(err)
		}
	})
	second, err := CreateDSSHandle(DSSConfig{MatrixFormat: DSSMatrixFormatCSR})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := second.Destroy(); err != nil {
			t.Error(err)
		}
	})
	for _, buffer := range []*memory.Memory{rows, columns, values} {
		if err := buffer.Free(); err == nil {
			t.Fatal("matrix must retain its input buffers")
		}
	}
	if err := first.Analyze(matrix); err != nil {
		t.Fatal(err)
	}
	if err := first.Factor(matrix); err != nil {
		t.Fatal(err)
	}
	if got, err := first.SolveBackend(); err != nil || got != first.Backend() {
		t.Fatalf("solve backend = %q, error = %v, handle backend = %q", got, err, first.Backend())
	}
	if err := matrix.Destroy(); !errors.Is(err, ErrDSSMatrixInUse) {
		t.Fatalf("destroy attached matrix error = %v", err)
	}
	if err := second.Analyze(matrix); !errors.Is(err, ErrDSSMatrixInUse) {
		t.Fatalf("shared matrix error = %v", err)
	}
	var wg sync.WaitGroup
	errs := make(chan error, 2)
	wg.Add(2)
	go func() {
		defer wg.Done()
		for range 4 {
			if err := first.Analyze(matrix); err != nil {
				errs <- err
				return
			}
		}
	}()
	go func() {
		defer wg.Done()
		for range 4 {
			if err := matrix.Destroy(); !errors.Is(err, ErrDSSMatrixInUse) {
				errs <- errors.New("matrix destruction was not blocked while attached")
				return
			}
		}
	}()
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if err := first.Destroy(); err != nil {
		t.Fatal(err)
	}
	if err := second.Analyze(matrix); err != nil {
		t.Fatalf("matrix must be reusable after handle destruction: %v", err)
	}
	if err := second.Destroy(); err != nil {
		t.Fatal(err)
	}
	if err := matrix.Destroy(); err != nil {
		t.Fatal(err)
	}
	for _, buffer := range []*memory.Memory{rows, columns, values} {
		if err := buffer.Free(); err != nil {
			t.Fatalf("destroy must release matrix buffers: %v", err)
		}
	}
}

func TestCuDSSPendingCleanupRetry(t *testing.T) {
	buffer, err := memory.Alloc(8)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := buffer.Free(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateDSSHandle(DSSConfig{MatrixFormat: DSSMatrixFormatCSR})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	retained, err := retainLibraryBuffers(buffer)
	if err != nil {
		t.Fatal(err)
	}
	want := errors.New("injected cleanup failure")
	fail := true
	handle.pendingOperations = append(handle.pendingOperations, dssPendingOperation{
		retentions: retained,
		cleanup: func() error {
			if fail {
				return want
			}
			return nil
		},
	})
	if err := handle.Synchronize(); !errors.Is(err, want) {
		t.Fatalf("synchronization error = %v", err)
	}
	if err := buffer.Free(); err == nil {
		t.Fatal("failed cleanup must retain its buffers")
	}
	if err := handle.Destroy(); !errors.Is(err, want) {
		t.Fatalf("destruction error = %v", err)
	}
	fail = false
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	if err := buffer.Free(); err != nil {
		t.Fatalf("successful cleanup must release its buffers: %v", err)
	}
}

func TestCuDSSPendingStreamSynchronizationRetry(t *testing.T) {
	buffer, err := memory.Alloc(8)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := buffer.Free(); err != nil {
			t.Error(err)
		}
	})
	handle, err := CreateDSSHandle(DSSConfig{MatrixFormat: DSSMatrixFormatCSR})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	retained, err := retainLibraryBuffers(buffer)
	if err != nil {
		t.Fatal(err)
	}
	syncErr := errors.New("injected stream synchronization failure")
	cleanupErr := errors.New("injected cleanup failure")
	syncCalls, cleanupCalls := 0, 0
	handle.pendingOperations = append(handle.pendingOperations, dssPendingOperation{
		retentions: retained,
		synchronize: func() error {
			syncCalls++
			if syncCalls == 1 {
				return syncErr
			}
			return nil
		},
		cleanup: func() error {
			cleanupCalls++
			if cleanupCalls == 1 {
				return cleanupErr
			}
			return nil
		},
	})
	if err := handle.Synchronize(); !errors.Is(err, syncErr) || cleanupCalls != 0 {
		t.Fatalf("sync failure = %v, cleanup calls = %d", err, cleanupCalls)
	}
	if err := handle.Synchronize(); !errors.Is(err, cleanupErr) {
		t.Fatalf("cleanup failure = %v", err)
	}
	if err := buffer.Free(); err == nil {
		t.Fatal("buffer must remain retained after failed cleanup")
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	if syncCalls != 2 || cleanupCalls != 2 {
		t.Fatalf("sync calls = %d, cleanup calls = %d", syncCalls, cleanupCalls)
	}
	if err := buffer.Free(); err != nil {
		t.Fatal(err)
	}
}

func TestCuDSSPendingDeviceStatusAndCleanup(t *testing.T) {
	handle, err := CreateDSSHandle(DSSConfig{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	deviceErr := &DSSDeviceExecutionError{Phase: "solve", Code: 3}
	queryErr := errors.New("injected status query failure")
	cleanupErr := errors.New("injected cleanup failure")
	checks, cleanups := 0, 0
	handle.pendingOperations = append(handle.pendingOperations, dssPendingOperation{
		check: func() error {
			checks++
			if checks == 1 {
				return queryErr
			}
			return deviceErr
		},
		cleanup: func() error {
			cleanups++
			if cleanups == 1 {
				return cleanupErr
			}
			return nil
		},
	})
	err = handle.Synchronize()
	if !errors.Is(err, queryErr) || cleanups != 0 {
		t.Fatalf("status query failure = %v, cleanup attempts = %d", err, cleanups)
	}
	err = handle.Synchronize()
	if !errors.Is(err, deviceErr) || !errors.Is(err, cleanupErr) {
		t.Fatalf("synchronization must report execution and cleanup errors: %v", err)
	}
	if err := handle.Synchronize(); err != nil {
		t.Fatal(err)
	}
	if checks != 2 || cleanups != 2 {
		t.Fatalf("status checks = %d, cleanup attempts = %d", checks, cleanups)
	}
}

func TestCuDSSAsyncRequiresStrictNativeHandle(t *testing.T) {
	if _, err := CreateDSSHandle(DSSConfig{SkipDeterminant: true, SkipDiagnostics: true}); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("diagnostic-free non-strict handle: %v", err)
	}
	handle, err := createDeterministicDSSHandle(DSSConfig{MatrixFormat: DSSMatrixFormatCSR})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if err := handle.SolveAsync(nil, nil, nil, 1); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("async fallback error = %v", err)
	}
	if err := handle.SolveAsyncFloat32(nil, nil, nil, 1); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("async float32 fallback error = %v", err)
	}
	matrix := &DSSMatrix{}
	if err := handle.AnalyzeAsync(nil, matrix); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("async analysis fallback error = %v", err)
	}
	if err := handle.FactorAsync(nil, matrix); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatalf("async factorization fallback error = %v", err)
	}
	if err := handle.RefactorAsync(nil, matrix); !errors.Is(err, ErrDSSNativeOperationUnsupported) {
		t.Fatal("async refactorization fallback must fail")
	}
}

func TestCuDSSConvenienceReleasesBuffers(t *testing.T) {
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
	rows, columns, values, rhs, output := allocate(12), allocate(8), allocate(8), allocate(8), allocate(8)
	if err := writeInt32Memory(rows, []int32{0, 1, 2}, 3); err != nil {
		t.Fatal(err)
	}
	if err := writeInt32Memory(columns, []int32{0, 1}, 2); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(values, []float32{2, 4}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(rhs, []float32{2, 4}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(output, []float32{0, 0}); err != nil {
		t.Fatal(err)
	}
	if _, err := SolveDirect(2, 2, rows, columns, values, rhs, output); err != nil {
		t.Fatal(err)
	}
	for _, buffer := range []*memory.Memory{rows, columns, values, rhs, output} {
		if err := buffer.Free(); err != nil {
			t.Fatalf("convenience solve leaked a buffer retention: %v", err)
		}
	}
	badRows, badColumns, badValues, badRHS, badOutput := allocate(12), allocate(8), allocate(8), allocate(8), allocate(8)
	if err := writeInt32Memory(badRows, []int32{0, 1, 2}, 3); err != nil {
		t.Fatal(err)
	}
	if err := writeInt32Memory(badColumns, []int32{0, 2}, 2); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(badValues, []float32{2, 4}); err != nil {
		t.Fatal(err)
	}
	if _, err := SolveDirect(2, 2, badRows, badColumns, badValues, badRHS, badOutput); err == nil {
		t.Fatal("expected invalid CSR to fail")
	}
	for _, buffer := range []*memory.Memory{badRows, badColumns, badValues, badRHS, badOutput} {
		if err := buffer.Free(); err != nil {
			t.Fatalf("failed convenience solve leaked a buffer retention: %v", err)
		}
	}
}

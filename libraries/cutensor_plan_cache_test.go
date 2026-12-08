package libraries

import (
	"errors"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/stitch1968/gocuda/memory"
)

func TestCuTensorPendingWorkRetriesBeforeDestroy(t *testing.T) {
	if err := ensureCudaReady(); err != nil {
		t.Fatal(err)
	}
	handle, err := createDeterministicCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	buffer, err := memory.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
		if err := buffer.Free(); err != nil {
			t.Error(err)
		}
	})
	syncErr := errors.New("synchronization failed")
	cleanupErr := errors.New("cleanup failed")
	syncCalls := 0
	var cleanupCalls []string
	work := &cuTensorNativeWork{
		needsSync: true,
		synchronize: func() error {
			syncCalls++
			if syncCalls == 1 {
				return syncErr
			}
			return nil
		},
	}
	work.cleanup = []func() error{
		func() error {
			cleanupCalls = append(cleanupCalls, "first")
			return nil
		},
		func() error {
			cleanupCalls = append(cleanupCalls, "second")
			if len(cleanupCalls) == 1 {
				return cleanupErr
			}
			return nil
		},
	}
	if err := work.retain(buffer); err != nil {
		t.Fatal(err)
	}
	handle.pending = work
	if err := handle.Destroy(); !errors.Is(err, syncErr) {
		t.Fatalf("first destroy error = %v", err)
	}
	if err := buffer.Free(); err == nil || len(cleanupCalls) != 0 {
		t.Fatalf("buffer or resources released after synchronization failure: %v, %v", err, cleanupCalls)
	}
	if err := handle.Synchronize(); !errors.Is(err, cleanupErr) {
		t.Fatalf("cleanup retry error = %v", err)
	}
	if err := buffer.Free(); err == nil {
		t.Fatal("buffer released before cleanup completed")
	}
	if err := handle.Destroy(); err != nil {
		t.Fatal(err)
	}
	if syncCalls != 2 || !reflect.DeepEqual(cleanupCalls, []string{"second", "second", "first"}) {
		t.Fatalf("sync calls = %d, cleanup calls = %v", syncCalls, cleanupCalls)
	}
	if err := buffer.Free(); err != nil {
		t.Fatalf("buffer remained retained after cleanup: %v", err)
	}
}

func TestCuTensorDestroyRetriesRetainedWorkspace(t *testing.T) {
	if err := ensureCudaReady(); err != nil {
		t.Fatal(err)
	}
	handle, err := createDeterministicCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	retention, err := handle.workspace.Retain()
	if err != nil {
		t.Fatal(err)
	}
	defer retention.Release()
	if err := handle.Destroy(); err == nil {
		t.Fatal("destroy must report retained workspace")
	}
	if handle.workspace == nil {
		t.Fatal("failed cleanup lost the workspace")
	}
	retention.Release()
	if err := handle.Destroy(); err != nil {
		t.Fatal(err)
	}
}

func TestCuTensorConcurrentPlanLifecycle(t *testing.T) {
	if err := ensureCudaReady(); err != nil {
		t.Fatal(err)
	}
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
	alloc := func() *memory.Memory {
		t.Helper()
		buf, err := memory.Alloc(16)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := buf.Free(); err != nil {
				t.Error(err)
			}
		})
		return buf
	}
	a, b, c := alloc(), alloc(), alloc()
	if err := writeMathFloat32Memory(a, []float32{1, 2, 3, 4}); err != nil {
		t.Fatal(err)
	}
	if err := writeMathFloat32Memory(b, []float32{1, 0, 0, 1}); err != nil {
		t.Fatal(err)
	}

	const workers = 16
	type result struct {
		plan *TensorPlan
		err  error
	}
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
			t.Fatal("concurrent plan creation did not reuse the cached plan")
		}
		plan = result.plan
	}

	backend, err := handle.ExecuteContractionPlanWithBackend(plan, 1, a, b, 0, c)
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("simulated contraction backend = %q, error = %v", backend, err)
	}
	backend, err = handle.TensorContractionWithBackend(1, a, desc, []int{0, 1}, b, desc, []int{1, 2}, 0, c, desc, []int{0, 2}, ContractionAlgoDefault)
	if err != nil || backend != ImplementationModeValidatedGo {
		t.Fatalf("simulated direct contraction backend = %q, error = %v", backend, err)
	}
	backend, err = handle.TensorContractionWithBackend(1, nil, desc, []int{0, 1}, b, desc, []int{1, 2}, 0, c, desc, []int{0, 2}, ContractionAlgoDefault)
	if err == nil || backend != "" {
		t.Fatalf("invalid direct contraction backend = %q, error = %v", backend, err)
	}
	backend, err = handle.ExecuteContractionPlanWithBackend(nil, 1, a, b, 0, c)
	if err == nil || backend != "" {
		t.Fatalf("invalid contraction backend = %q, error = %v", backend, err)
	}

	start := make(chan struct{})
	errors := make(chan error, workers+1)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			errors <- handle.ExecuteContractionPlan(plan, 1, a, b, 0, c)
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		<-start
		errors <- plan.Destroy()
	}()
	close(start)
	wg.Wait()
	close(errors)
	for err := range errors {
		if err != nil && !strings.Contains(err.Error(), "invalid or destroyed plan") {
			t.Errorf("concurrent plan operation: %v", err)
		}
	}
}
func TestCuTensorPlanCacheDistinguishesDescriptors(t *testing.T) {
	handle, err := CreateCuTensorHandle()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := handle.Destroy(); err != nil {
			t.Error(err)
		}
	})
	makePlan := func(dataType TensorDataType, layout TensorLayout) *TensorPlan {
		t.Helper()
		desc, err := CreateCuTensorDescriptor(dataType, []int{2, 2}, layout)
		if err != nil {
			t.Fatal(err)
		}
		plan, err := handle.CreateContractionPlan(desc, []int{0, 1}, desc, []int{1, 2}, desc, []int{0, 2}, ContractionAlgoDefault)
		if err != nil {
			t.Fatal(err)
		}
		return plan
	}
	first := makePlan(TensorFloat32, TensorLayoutRowMajor)
	if same := makePlan(TensorFloat32, TensorLayoutRowMajor); same != first {
		t.Fatal("identical descriptors should reuse the plan")
	}
	if other := makePlan(TensorFloat64, TensorLayoutRowMajor); other == first || other.descA.dataType != TensorFloat64 {
		t.Fatal("different data types must not share a plan")
	}
	if other := makePlan(TensorFloat32, TensorLayoutColMajor); other == first || other.descA.layout != TensorLayoutColMajor {
		t.Fatal("different layouts must not share a plan")
	}
	if other := makePlan(TensorFloat64, TensorLayoutColMajor); other == first || other.descA.dataType != TensorFloat64 {
		t.Fatal("column-major float64 must have its own plan")
	}
	if err := first.Destroy(); err != nil {
		t.Fatal(err)
	}
	if replacement := makePlan(TensorFloat32, TensorLayoutRowMajor); replacement == first || (replacement.handle == nil && replacement.nativeHandle == 0) {
		t.Fatal("destroyed plan must be replaced")
	}
	if _, err := handle.CreateContractionPlan(nil, nil, nil, nil, nil, nil, ContractionAlgoDefault); err == nil {
		t.Fatal("nil descriptors must fail")
	}
}

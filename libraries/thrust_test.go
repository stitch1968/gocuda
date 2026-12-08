package libraries

import (
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/stitch1968/gocuda/memory"
)

func TestThrustStrictCudaPolicyRejectsHostFallback(t *testing.T) {
	data, err := memory.Alloc(3 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer data.Free()
	ctx := &ThrustContext{}
	if err := writeMathFloat32Memory(data, []float32{3, 1, 2}); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Sort(data, 3, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict sort error = %v, want native-context requirement", err)
	}
	if err := ctx.SortByKey(data, data, 3, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict sort-by-key error = %v, want native-context requirement", err)
	}
	if err := ctx.Copy(data, data, 3, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict copy error = %v, want native-context requirement", err)
	}
	if err := ctx.Merge(data, data, data, 3, 3, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict merge error = %v, want native-context requirement", err)
	}
	if _, err := ctx.SetUnion(data, data, data, 3, 3, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict set-union error = %v, want native-context requirement", err)
	}
	if _, err := ctx.SetIntersection(data, data, data, 3, 3, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict set-intersection error = %v, want native-context requirement", err)
	}
	if err := ctx.Fill(data, 3, 0, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict fill error = %v, want native-context requirement", err)
	}
	if err := ctx.Generate(data, 3, "zeros", PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict generate error = %v, want native-context requirement", err)
	}
	if _, err := ctx.Unique(data, 3, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict unique error = %v, want native-context requirement", err)
	}
	if _, err := ctx.Find(data, 3, 1, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict find error = %v, want native-context requirement", err)
	}
	if _, err := ctx.Count(data, 3, 1, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict count error = %v, want native-context requirement", err)
	}
	if err := ctx.TransformBinary(data, data, data, 3, "add", PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict binary transform error = %v, want native-context requirement", err)
	}
	if err := ctx.Transform(data, data, 3, "abs", PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict unary transform error = %v, want native-context requirement", err)
	}
	if err := ctx.Scan(data, data, 3, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict scan error = %v, want native-context requirement", err)
	}
	if err := ctx.ExclusiveScan(data, data, 3, 0, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict exclusive scan error = %v, want native-context requirement", err)
	}
	if _, err := ctx.Reduce(data, 3, 0, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict reduce error = %v, want native-context requirement", err)
	}
	if _, _, err := ctx.MinElement(data, 3, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict min-element error = %v, want native-context requirement", err)
	}
	if _, _, err := ctx.MaxElement(data, 3, PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict max-element error = %v, want native-context requirement", err)
	}
	if _, err := ctx.Partition(data, 3, "positive", PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict partition error = %v, want native-context requirement", err)
	}
	if _, err := ctx.CopyIf(data, data, 3, "positive", PolicyCudaStrict); !errors.Is(err, errStrictNativeThrustRequired) {
		t.Fatalf("strict copy-if error = %v, want native-context requirement", err)
	}
	got, err := readMathFloat32Memory(data, 3)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, []float32{3, 1, 2}) {
		t.Fatalf("strict fallback mutated data: got %v", got)
	}
	if err := strictThrustFallbackError(&ThrustContext{native: true}, PolicyCudaStrict); !errors.Is(err, errThrustUnsupported) {
		t.Fatalf("native strict fallback error = %v, want unsupported-operation error", err)
	}
}

func TestThrustCopyRespectsCount(t *testing.T) {
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyContext()
	for _, kind := range []memory.Type{memory.TypeDevice, memory.TypeDeviceOnly} {
		src, err := memory.AllocWithTypeAndStream(nil, 5*4, kind)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := src.Free(); err != nil {
				t.Error(err)
			}
		})
		dst, err := memory.AllocWithTypeAndStream(nil, 5*4, kind)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := dst.Free(); err != nil {
				t.Error(err)
			}
		})
		for _, policy := range []ExecutionPolicy{PolicyDevice, PolicyHost} {
			if err := writeMathFloat32Memory(src, []float32{1, 2, 3, 4, 5}); err != nil {
				t.Fatal(err)
			}
			if err := writeMathFloat32Memory(dst, []float32{9, 9, 9, 9, 9}); err != nil {
				t.Fatal(err)
			}
			if err := ctx.Copy(src, dst, 2, policy); err != nil {
				t.Fatalf("type %d policy %d: %v", kind, policy, err)
			}
			got, err := readMathFloat32Memory(dst, 5)
			if err != nil {
				t.Fatal(err)
			}
			if want := []float32{1, 2, 9, 9, 9}; !slices.Equal(got, want) {
				t.Fatalf("type %d policy %d: got %v, want %v", kind, policy, got, want)
			}
		}
	}
}

func TestThrustFillMemoryKindsAndSignedZero(t *testing.T) {
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyContext()
	for _, kind := range []memory.Type{memory.TypeHost, memory.TypePinned, memory.TypeDevice, memory.TypeDeviceOnly} {
		data, err := memory.AllocWithTypeAndStream(nil, 3*4, kind)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := data.Free(); err != nil {
				t.Error(err)
			}
		})
		for _, policy := range []ExecutionPolicy{PolicyDevice, PolicyHost} {
			for _, value := range []float32{0, math.Float32frombits(0x80000000)} {
				if err := writeMathFloat32Memory(data, []float32{1, 2, 3}); err != nil {
					t.Fatal(err)
				}
				if err := ctx.Fill(data, 2, value, policy); err != nil {
					t.Errorf("type %d policy %d value %08x: %v", kind, policy, math.Float32bits(value), err)
					continue
				}
				got, err := readMathFloat32Memory(data, 3)
				if err != nil {
					t.Fatal(err)
				}
				if math.Float32bits(got[0]) != math.Float32bits(value) || math.Float32bits(got[1]) != math.Float32bits(value) || got[2] != 3 {
					t.Errorf("type %d policy %d value %08x: got %08x %08x %v", kind, policy, math.Float32bits(value), math.Float32bits(got[0]), math.Float32bits(got[1]), got[2])
				}
			}
			if err := writeMathFloat32Memory(data, []float32{1, 2, 3}); err != nil {
				t.Fatal(err)
			}
			if err := ctx.Generate(data, 2, "zeros", policy); err != nil {
				t.Errorf("type %d policy %d generate zeros: %v", kind, policy, err)
				continue
			}
			got, err := readMathFloat32Memory(data, 3)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, []float32{0, 0, 3}) {
				t.Errorf("type %d policy %d generate zeros: got %v", kind, policy, got)
			}
		}
	}
}

func TestThrustFillGenerateRejectInvalidCounts(t *testing.T) {
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyContext()
	data, err := memory.Alloc(8)
	if err != nil {
		t.Fatal(err)
	}
	defer data.Free()
	for _, policy := range []ExecutionPolicy{PolicyDevice, PolicyHost} {
		for _, n := range []int{-1, 3, int(^uint(0) >> 1)} {
			if err := ctx.Fill(data, n, 0, policy); err == nil {
				t.Errorf("Fill with count %d and policy %d should fail", n, policy)
			}
			if err := ctx.Generate(data, n, "sequence", policy); err == nil {
				t.Errorf("Generate with count %d and policy %d should fail", n, policy)
			}
		}
	}
	if err := data.Free(); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Fill(data, 1, 0, PolicyDevice); err == nil {
		t.Fatal("Fill on freed memory should fail")
	}
}

func TestThrustDeterministicAlgorithms(t *testing.T) {
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatalf("CreateThrustContext failed: %v", err)
	}
	defer ctx.DestroyContext()

	data, err := memory.Alloc(5 * 4)
	if err != nil {
		t.Fatalf("alloc data failed: %v", err)
	}
	defer data.Free()
	if err := writeMathFloat32Memory(data, []float32{3, 1, 2, 2, 5}); err != nil {
		t.Fatalf("write data failed: %v", err)
	}

	if err := ctx.Sort(data, 5, PolicyDevice); err != nil {
		t.Fatalf("Sort failed: %v", err)
	}
	values, err := readMathFloat32Memory(data, 5)
	if err != nil {
		t.Fatalf("read sorted data failed: %v", err)
	}
	expectedSorted := []float32{1, 2, 2, 3, 5}
	for index, value := range values {
		if value != expectedSorted[index] {
			t.Fatalf("unexpected sorted value[%d]: got %v want %v", index, value, expectedSorted[index])
		}
	}

	newLen, err := ctx.Unique(data, 5, PolicyDevice)
	if err != nil {
		t.Fatalf("Unique failed: %v", err)
	}
	if newLen != 4 {
		t.Fatalf("unexpected unique length: got %d want 4", newLen)
	}
}

func TestThrustTransformScanAndReduce(t *testing.T) {
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatalf("CreateThrustContext failed: %v", err)
	}
	defer ctx.DestroyContext()

	in, err := memory.Alloc(4 * 4)
	if err != nil {
		t.Fatalf("alloc in failed: %v", err)
	}
	defer in.Free()
	out, err := memory.Alloc(4 * 4)
	if err != nil {
		t.Fatalf("alloc out failed: %v", err)
	}
	defer out.Free()

	if err := writeMathFloat32Memory(in, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("write in failed: %v", err)
	}
	if err := ctx.Transform(in, out, 4, "square", PolicyDevice); err != nil {
		t.Fatalf("Transform failed: %v", err)
	}
	transformed, err := readMathFloat32Memory(out, 4)
	if err != nil {
		t.Fatalf("read transform output failed: %v", err)
	}
	expectedTransform := []float32{1, 4, 9, 16}
	for index, value := range transformed {
		if value != expectedTransform[index] {
			t.Fatalf("unexpected transformed[%d]: got %v want %v", index, value, expectedTransform[index])
		}
	}

	if err := ctx.Scan(in, out, 4, PolicyDevice); err != nil {
		t.Fatalf("Scan failed: %v", err)
	}
	scanned, err := readMathFloat32Memory(out, 4)
	if err != nil {
		t.Fatalf("read scan output failed: %v", err)
	}
	expectedScan := []float32{1, 3, 6, 10}
	for index, value := range scanned {
		if value != expectedScan[index] {
			t.Fatalf("unexpected scan[%d]: got %v want %v", index, value, expectedScan[index])
		}
	}

	reduced, err := ctx.Reduce(in, 4, 10, PolicyDevice)
	if err != nil {
		t.Fatalf("Reduce failed: %v", err)
	}
	if reduced != 20 {
		t.Fatalf("unexpected reduce result: got %v want 20", reduced)
	}
}

func TestThrustSelectionAndSetOps(t *testing.T) {
	ctx, err := CreateThrustContext()
	if err != nil {
		t.Fatalf("CreateThrustContext failed: %v", err)
	}
	defer ctx.DestroyContext()

	data, err := memory.Alloc(6 * 4)
	if err != nil {
		t.Fatalf("alloc data failed: %v", err)
	}
	defer data.Free()
	copyDst, err := memory.Alloc(6 * 4)
	if err != nil {
		t.Fatalf("alloc copyDst failed: %v", err)
	}
	defer copyDst.Free()
	left, err := memory.Alloc(4 * 4)
	if err != nil {
		t.Fatalf("alloc left failed: %v", err)
	}
	defer left.Free()
	right, err := memory.Alloc(4 * 4)
	if err != nil {
		t.Fatalf("alloc right failed: %v", err)
	}
	defer right.Free()
	setOut, err := memory.Alloc(8 * 4)
	if err != nil {
		t.Fatalf("alloc setOut failed: %v", err)
	}
	defer setOut.Free()

	if err := writeMathFloat32Memory(data, []float32{-2, -1, 0, 1, 2, 3}); err != nil {
		t.Fatalf("write data failed: %v", err)
	}
	partitionIndex, err := ctx.Partition(data, 6, "positive", PolicyDevice)
	if err != nil {
		t.Fatalf("Partition failed: %v", err)
	}
	if partitionIndex != 3 {
		t.Fatalf("unexpected partition index: got %d want 3", partitionIndex)
	}

	count, err := ctx.CopyIf(data, copyDst, 6, "positive", PolicyDevice)
	if err != nil {
		t.Fatalf("CopyIf failed: %v", err)
	}
	if count != 3 {
		t.Fatalf("unexpected copy count: got %d want 3", count)
	}
	copied, err := readMathFloat32Memory(copyDst, 3)
	if err != nil {
		t.Fatalf("read copyIf output failed: %v", err)
	}
	for index, value := range copied {
		if value != float32(index+1) {
			t.Fatalf("unexpected copied[%d]: got %v want %d", index, value, index+1)
		}
	}

	if err := writeMathFloat32Memory(left, []float32{1, 2, 4, 4}); err != nil {
		t.Fatalf("write left failed: %v", err)
	}
	if err := writeMathFloat32Memory(right, []float32{2, 3, 4, 5}); err != nil {
		t.Fatalf("write right failed: %v", err)
	}
	unionCount, err := ctx.SetUnion(left, right, setOut, 4, 4, PolicyDevice)
	if err != nil {
		t.Fatalf("SetUnion failed: %v", err)
	}
	if unionCount != 5 {
		t.Fatalf("unexpected union count: got %d want 5", unionCount)
	}
	unionValues, err := readMathFloat32Memory(setOut, unionCount)
	if err != nil {
		t.Fatalf("read union output failed: %v", err)
	}
	expectedUnion := []float32{1, 2, 3, 4, 5}
	for index, value := range unionValues {
		if value != expectedUnion[index] {
			t.Fatalf("unexpected union[%d]: got %v want %v", index, value, expectedUnion[index])
		}
	}

	intersectionCount, err := ctx.SetIntersection(left, right, setOut, 4, 4, PolicyDevice)
	if err != nil {
		t.Fatalf("SetIntersection failed: %v", err)
	}
	if intersectionCount != 2 {
		t.Fatalf("unexpected intersection count: got %d want 2", intersectionCount)
	}
	intersectionValues, err := readMathFloat32Memory(setOut, intersectionCount)
	if err != nil {
		t.Fatalf("read intersection output failed: %v", err)
	}
	expectedIntersection := []float32{2, 4}
	for index, value := range intersectionValues {
		if math.Abs(float64(value-expectedIntersection[index])) > 1e-6 {
			t.Fatalf("unexpected intersection[%d]: got %v want %v", index, value, expectedIntersection[index])
		}
	}
}

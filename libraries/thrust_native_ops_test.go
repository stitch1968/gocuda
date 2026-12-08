package libraries

import (
	"errors"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/streams"
)

func TestNativeThrustRequiresCUDA(t *testing.T) {
	if !cuda.ShouldUseCuda() {
		if _, err := CreateNativeThrustContextOnDevice(0); !errors.Is(err, streams.ErrNativeCUDAUnavailable) {
			t.Fatalf("native constructor error = %v", err)
		}
	}
	var ctx *NativeThrustContext
	if err := ctx.TransformAdd(nil, nil, nil, nil, 1); err == nil {
		t.Fatal("nil context must fail")
	}
	if err := ctx.TransformMultiply(nil, nil, nil, nil, 1); err == nil {
		t.Fatal("nil multiply context must fail")
	}
	if err := ctx.TransformScale(nil, nil, nil, 1, 2); err == nil {
		t.Fatal("nil scale context must fail")
	}
	if err := ctx.TransformAffine(nil, nil, nil, 1, 2, 3); err == nil {
		t.Fatal("expected affine transform to require native context")
	}
	if err := ctx.TransformClamp(nil, nil, nil, 1, -1, 1); err == nil {
		t.Fatal("nil clamp context must fail")
	}
	if err := ctx.TransformDivide(nil, nil, nil, nil, 1); err == nil {
		t.Fatal("nil divide context must fail")
	}
	if err := ctx.TransformAbs(nil, nil, nil, 1); err == nil {
		t.Fatal("nil absolute-value context must fail")
	}
	if err := ctx.TransformNegate(nil, nil, nil, 1); err == nil {
		t.Fatal("nil negate context must fail")
	}
	if err := ctx.Fill(nil, nil, 1, 0); err == nil {
		t.Fatal("nil fill context must fail")
	}
	if err := ctx.Sequence(nil, nil, 1, 0, 1); err == nil {
		t.Fatal("nil sequence context must fail")
	}
	if err := ctx.TransformSAXPY(nil, 1, nil, nil, 1); err == nil {
		t.Fatal("nil SAXPY context must fail")
	}
	if err := ctx.InclusiveScan(nil, nil, nil, nil, 1); err == nil {
		t.Fatal("nil scan context must fail")
	}
	if err := ctx.ExclusiveScan(nil, nil, nil, nil, 1); err == nil {
		t.Fatal("nil exclusive scan context must fail")
	}
	if err := ctx.Sort(nil, nil, nil, nil, 1); err == nil {
		t.Fatal("nil sort context must fail")
	}
	if err := ctx.CountEqual(nil, nil, nil, 1, 0); err == nil {
		t.Fatal("nil count context must fail")
	}
	if err := ctx.FindFirst(nil, nil, nil, 1, 0); err == nil {
		t.Fatal("nil find context must fail")
	}
	if err := ctx.ArgMin(nil, nil, nil, nil, 1); err == nil {
		t.Fatal("nil argmin context must fail")
	}
	if err := ctx.ArgMax(nil, nil, nil, nil, 1); err == nil {
		t.Fatal("nil argmax context must fail")
	}
	if err := ctx.MinElement(nil, nil, nil, nil, nil, 1); err == nil {
		t.Fatal("nil minimum context must fail")
	}
	if err := ctx.MaxElement(nil, nil, nil, nil, nil, 1); err == nil {
		t.Fatal("nil maximum context must fail")
	}
	if err := ctx.SelectEqual(nil, nil, nil, nil, nil, nil, 1, 0); err == nil {
		t.Fatal("nil select context must fail")
	}
	if err := ctx.PartitionEqual(nil, nil, nil, nil, nil, nil, 1, 0); err == nil {
		t.Fatal("nil partition context must fail")
	}
	if err := ctx.SetIntersectionUint32(nil, nil, nil, nil, nil, nil, nil, 1, 1); err == nil {
		t.Fatal("nil intersection context must fail")
	}
	if err := ctx.SetUnionUint32(nil, nil, nil, nil, nil, nil, nil, nil, 1, 1); err == nil {
		t.Fatal("nil union context must fail")
	}
	if err := ctx.SetSymmetricDifferenceUint32(nil, nil, nil, nil, nil, nil, nil, nil, 1, 1); err == nil {
		t.Fatal("nil symmetric difference context must fail")
	}
	if err := ctx.SetDifferenceUint32(nil, nil, nil, nil, nil, nil, nil, 1, 1); err == nil {
		t.Fatal("nil difference context must fail")
	}
}

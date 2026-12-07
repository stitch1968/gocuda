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
	if err := ctx.SelectEqual(nil, nil, nil, nil, nil, nil, 1, 0); err == nil {
		t.Fatal("nil select context must fail")
	}
	if err := ctx.PartitionEqual(nil, nil, nil, nil, nil, nil, 1, 0); err == nil {
		t.Fatal("nil partition context must fail")
	}
	if err := ctx.SetIntersectionUint32(nil, nil, nil, nil, nil, nil, nil, 1, 1); err == nil {
		t.Fatal("nil intersection context must fail")
	}
	if err := ctx.SetDifferenceUint32(nil, nil, nil, nil, nil, nil, nil, 1, 1); err == nil {
		t.Fatal("nil difference context must fail")
	}
}

package streams

import (
	"errors"
	"testing"
	"unsafe"
)

func TestNativeStreamRetention(t *testing.T) {
	var zero NativeStreamRetention
	zero.Release()
	var nilStream *NativeStream
	if _, err := nilStream.Retain(); err == nil {
		t.Fatal("nil stream must not be retained")
	}
	if _, err := (&NativeStream{}).Retain(); !errors.Is(err, ErrNativeStreamClosed) {
		t.Fatalf("closed stream retention error = %v", err)
	}
	value := byte(1)
	stream := &NativeStream{handle: unsafe.Pointer(&value)}
	first, err := stream.Retain()
	if err != nil {
		t.Fatal(err)
	}
	second, err := stream.Retain()
	if err != nil {
		t.Fatal(err)
	}
	firstCopy := *first
	first.Release()
	firstCopy.Release()
	if err := stream.Close(); !errors.Is(err, ErrNativeStreamInUse) {
		t.Fatalf("stream with another retention must remain open: %v", err)
	}
	second.Release()
}

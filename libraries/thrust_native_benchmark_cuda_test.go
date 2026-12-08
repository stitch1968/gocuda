//go:build cuda

package libraries

import (
	"fmt"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func BenchmarkNativeThrustAlgorithms(b *testing.B) {
	if err := cuda.Initialize(); err != nil {
		b.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		b.Skip("CUDA unavailable")
	}
	for _, n := range []int{1024, 65536} {
		for _, operation := range []string{"add", "sum", "count", "find", "argmin", "argmax", "scan", "sort", "select"} {
			b.Run(fmt.Sprintf("%s/%d", operation, n), func(b *testing.B) {
				alloc := func() *memory.Memory {
					b.Helper()
					buffer, err := memory.AllocDeviceOnlyOnDevice(int64(n)*4, 0)
					if err != nil {
						b.Fatal(err)
					}
					b.Cleanup(func() {
						if err := buffer.Free(); err != nil {
							b.Error(err)
						}
					})
					return buffer
				}
				input, output, scratch := alloc(), alloc(), alloc()
				var scratchB, count *memory.Memory
				if operation == "select" {
					scratchB, count = alloc(), alloc()
				}
				values := make([]float32, n)
				for i := range values {
					values[i] = float32((n - i) % 97)
					if operation == "count" || operation == "find" {
						values[i] = 0
					}
				}
				if err := writeMathTypedMemory(input, values); err != nil {
					b.Fatal(err)
				}
				stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
				if err != nil {
					b.Fatal(err)
				}
				b.Cleanup(func() {
					if err := stream.Close(); err != nil {
						b.Error(err)
					}
				})
				ctx, err := CreateNativeThrustContextOnDevice(0)
				if err != nil {
					b.Fatal(err)
				}
				b.Cleanup(func() {
					if err := ctx.Close(); err != nil {
						b.Error(err)
					}
				})
				run := func() error {
					switch operation {
					case "add":
						return ctx.TransformAdd(stream, input, input, output, n)
					case "sum":
						return ctx.Sum(stream, input, output, n)
					case "count":
						return ctx.CountEqual(stream, input, output, n, 0)
					case "find":
						return ctx.FindFirst(stream, input, output, n, 0)
					case "argmin":
						return ctx.ArgMin(stream, input, output, scratch, n)
					case "argmax":
						return ctx.ArgMax(stream, input, output, scratch, n)
					case "scan":
						return ctx.InclusiveScan(stream, input, output, scratch, n)
					case "select":
						return ctx.SelectEqual(stream, input, output, scratch, scratchB, count, n, 0)
					default:
						return ctx.Sort(stream, input, output, scratch, n)
					}
				}
				if err := run(); err != nil {
					b.Fatal(err)
				}
				if err := stream.Synchronize(); err != nil {
					b.Fatal(err)
				}
				b.ResetTimer()
				for range b.N {
					if err := run(); err != nil {
						b.Fatal(err)
					}
					if err := stream.Synchronize(); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

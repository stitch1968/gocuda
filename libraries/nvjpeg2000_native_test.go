//go:build cuda

package libraries

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/internal"
	"github.com/stitch1968/gocuda/memory"
)

func TestNVJPEG2000NativeDeviceAffinity(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if internal.GetCudaDeviceCount() < 2 {
		if os.Getenv("GOCUDA_REQUIRE_MULTI_GPU") == "1" {
			t.Fatal("multi-GPU validation requires at least two CUDA devices")
		}
		t.Skip("requires two CUDA devices")
	}
	var encoder *Jpeg2000EncoderState
	var decoder *Jpeg2000DecoderState
	if err := internal.RunOnDevice(0, func() error {
		var err error
		encoder, err = CreateNativeJpeg2000EncoderOnDevice(Jpeg2000CodecJ2K, 1)
		if err != nil {
			return err
		}
		decoder, err = CreateNativeJpeg2000DecoderOnDevice(Jpeg2000CodecJ2K, 1)
		return err
	}); err != nil {
		if encoder != nil {
			if destroyErr := encoder.Destroy(); destroyErr != nil {
				t.Error(destroyErr)
			}
		}
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := encoder.Destroy(); err != nil {
			t.Error(err)
		}
		if err := decoder.Destroy(); err != nil {
			t.Error(err)
		}
	})
	if !encoder.native || !decoder.native || encoder.deviceID != 1 || decoder.deviceID != 1 {
		t.Fatal("expected native encoder and decoder bound to device 1")
	}
	input, err := memory.AllocDeviceOnlyOnDevice(8*8*3, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	})
	other, err := memory.AllocDeviceOnlyOnDevice(8*8*3, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := other.Free(); err != nil {
			t.Error(err)
		}
	})
	pixels := make([]byte, 8*8*3)
	for i := range pixels {
		pixels[i] = byte(i * 11)
	}
	if err := memory.CopyHostToDevice(input, pixels); err != nil {
		t.Fatal(err)
	}
	params := Jpeg2000EnodeParams{InputFormat: Jpeg2000FormatRGB, Codec: Jpeg2000CodecJ2K, Lossless: true, NumLevels: 1}
	if err := internal.RunOnDevice(0, func() error {
		if _, mode, err := encoder.EncodeJpeg2000WithBackend(other, 8, 8, params); err == nil || mode != "" {
			return fmt.Errorf("wrong-device input accepted: mode %q, error %v", mode, err)
		}
		encoded, mode, err := encoder.EncodeJpeg2000WithBackend(input, 8, 8, params)
		if err != nil || mode != ImplementationModeNativeCUDA {
			return fmt.Errorf("encode: mode %q, error %v", mode, err)
		}
		info, err := GetNativeJpeg2000ImageInfoOnDevice(encoded, 1)
		if err != nil || info.Width != 8 || info.Height != 8 {
			return fmt.Errorf("probe: info %+v, error %v", info, err)
		}
		output, width, height, mode, err := decoder.DecodeJpeg2000WithBackend(encoded, Jpeg2000DecodeParams{OutputFormat: Jpeg2000FormatRGB})
		if err != nil || mode != ImplementationModeNativeCUDA {
			return fmt.Errorf("decode: mode %q, error %v", mode, err)
		}
		result := make([]byte, len(pixels))
		copyErr := memory.CopyDeviceToHost(result, output)
		deviceID := output.GetDeviceID()
		freeErr := output.Free()
		if copyErr != nil || freeErr != nil || width != 8 || height != 8 || deviceID != 1 || !bytes.Equal(result, pixels) {
			return fmt.Errorf("decode %dx%d on device %d: copy %v, free %v, pixels match %t", width, height, deviceID, copyErr, freeErr, bytes.Equal(result, pixels))
		}
		deviceID, err = internal.CurrentDevice()
		if err != nil || deviceID != 0 {
			return fmt.Errorf("caller device = %d, error = %v", deviceID, err)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestNVJPEG2000NativeSharedStateConcurrency(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !nvjpeg2000NativeAvailable() {
		t.Skip("native nvJPEG2000 unavailable")
	}
	const width, height = 16, 16
	pixels := make([]byte, width*height*3)
	for i := range pixels {
		pixels[i] = byte(i * 19)
	}
	input, err := memory.Alloc(int64(len(pixels)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := memory.CopyHostToDevice(input, pixels); err != nil {
		t.Fatal(err)
	}
	encoder, err := CreateJpeg2000Encoder(Jpeg2000CodecJ2K)
	if err != nil || !encoder.native {
		t.Fatalf("native encoder: %v", err)
	}
	t.Cleanup(func() {
		if err := encoder.Destroy(); err != nil {
			t.Error(err)
		}
	})
	decoder, err := CreateJpeg2000Decoder(Jpeg2000CodecJ2K)
	if err != nil || !decoder.native {
		t.Fatalf("native decoder: %v", err)
	}
	t.Cleanup(func() {
		if err := decoder.Destroy(); err != nil {
			t.Error(err)
		}
	})
	const workers = 4
	errors := make(chan error, workers)
	var wg sync.WaitGroup
	for worker := 0; worker < workers; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for iteration := 0; iteration < 3; iteration++ {
				encoded, mode, err := encoder.EncodeJpeg2000WithBackend(input, width, height, Jpeg2000EnodeParams{
					InputFormat: Jpeg2000FormatRGB, Codec: Jpeg2000CodecJ2K, Lossless: true, NumLevels: 1,
				})
				if err != nil || mode != ImplementationModeNativeCUDA {
					errors <- fmt.Errorf("encode: mode %q, error %v", mode, err)
					return
				}
				x, y := worker, iteration
				output, w, h, mode, err := decoder.DecodeJpeg2000WithBackend(encoded, Jpeg2000DecodeParams{
					OutputFormat: Jpeg2000FormatRGB, CropX: x, CropY: y, CropWidth: 3, CropHeight: 2,
				})
				if err != nil || mode != ImplementationModeNativeCUDA {
					errors <- fmt.Errorf("decode: mode %q, error %v", mode, err)
					return
				}
				result := make([]byte, 3*2*3)
				copyErr := memory.CopyDeviceToHost(result, output)
				freeErr := output.Free()
				if copyErr != nil || freeErr != nil || w != 3 || h != 2 {
					errors <- fmt.Errorf("crop %dx%d: copy %v, free %v", w, h, copyErr, freeErr)
					return
				}
				for row := 0; row < h; row++ {
					want := pixels[((y+row)*width+x)*3 : ((y+row)*width+x+3)*3]
					if !bytes.Equal(result[row*9:(row+1)*9], want) {
						errors <- fmt.Errorf("worker %d iteration %d crop row %d differs", worker, iteration, row)
						return
					}
				}
			}
		}(worker)
	}
	wg.Wait()
	close(errors)
	for err := range errors {
		t.Error(err)
	}
}

func TestNVJPEG2000NativeEncodeInvalidBuffers(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !nvjpeg2000NativeAvailable() {
		t.Skip("native nvJPEG2000 unavailable")
	}
	encoder, err := createNativeJpeg2000Encoder(Jpeg2000CodecJ2K)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := encoder.Destroy(); err != nil {
			t.Error(err)
		}
	})
	device, err := memory.AllocDeviceOnly(12)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := device.Free(); err != nil {
			t.Error(err)
		}
	})
	host, err := memory.AllocWithTypeAndStream(nil, 12, memory.TypeHost)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := host.Free(); err != nil {
			t.Error(err)
		}
	})
	freed, err := memory.AllocDeviceOnly(12)
	if err != nil {
		t.Fatal(err)
	}
	if err := freed.Free(); err != nil {
		t.Fatal(err)
	}
	params := Jpeg2000EnodeParams{InputFormat: Jpeg2000FormatRGB, Codec: Jpeg2000CodecJ2K}
	cases := []struct {
		name          string
		input         *memory.Memory
		width, height int
		want          string
	}{
		{"undersized", device, 3, 2, "too small"},
		{"host", host, 2, 2, "device or managed"},
		{"freed", freed, 2, 2, "freed"},
		{"overflow", device, math.MaxInt32, math.MaxInt32, "dimensions exceed"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, backend, err := encoder.EncodeJpeg2000WithBackend(tc.input, tc.width, tc.height, params)
			if err == nil || !strings.Contains(err.Error(), tc.want) || backend != "" {
				t.Fatalf("backend = %q, error = %v; want error containing %q", backend, err, tc.want)
			}
		})
	}
}

func TestNVJPEG2000NativeEncoderPendingCleanupRetry(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !nvjpeg2000NativeAvailable() {
		t.Skip("native nvJPEG2000 unavailable")
	}
	encoder, err := CreateJpeg2000Encoder(Jpeg2000CodecJ2K)
	if err != nil || !encoder.native {
		t.Fatalf("native encoder: %v", err)
	}
	input, err := memory.AllocDeviceOnlyOnDevice(12, encoder.deviceID)
	if err != nil {
		t.Fatal(err)
	}
	inputRetention, err := input.Retain()
	if err != nil {
		t.Fatal(err)
	}
	staging, err := memory.AllocWithTypeAndStream(nil, 16, memory.TypePinned)
	if err != nil {
		inputRetention.Release()
		t.Fatal(err)
	}
	stagingRetention, err := staging.Retain()
	if err != nil {
		inputRetention.Release()
		t.Fatal(err)
	}
	encoder.retentions = append(encoder.retentions, inputRetention)
	encoder.pending = append(encoder.pending, staging)
	t.Cleanup(func() {
		stagingRetention.Release()
		if err := encoder.Destroy(); err != nil {
			t.Error(err)
		}
		if err := input.Free(); err != nil {
			t.Error(err)
		}
		if err := staging.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := input.Free(); err == nil {
		t.Fatal("pending encoder input was not retained")
	}
	deviceID := encoder.deviceID
	encoder.deviceID = -1
	syncErr := encoder.Synchronize()
	encoder.deviceID = deviceID
	if syncErr == nil {
		t.Fatal("expected synchronization failure for an invalid device")
	}
	if len(encoder.retentions) != 1 || len(encoder.pending) != 1 || staging.Ptr() == nil {
		t.Fatal("failed synchronization must retain input and staging")
	}
	if err := input.Free(); err == nil {
		t.Fatal("failed synchronization released encoder input")
	}
	if err := encoder.Destroy(); err == nil {
		t.Fatal("destroy succeeded with retained staging")
	}
	if len(encoder.retentions) != 0 || len(encoder.pending) != 1 || staging.Ptr() == nil {
		t.Fatal("failed cleanup must retain the staging buffer for retry")
	}
	if _, mode, err := encoder.EncodeJpeg2000WithBackend(input, 2, 2, Jpeg2000EnodeParams{}); err == nil || mode != "" {
		t.Fatalf("encode during failed destruction: mode %q, error %v", mode, err)
	}
	stagingRetention.Release()
	if err := encoder.Synchronize(); err != nil {
		t.Fatal(err)
	}
	if len(encoder.pending) != 0 || staging.Ptr() != nil {
		t.Fatal("successful retry must release staging")
	}
	if err := encoder.Destroy(); err != nil {
		t.Fatal(err)
	}
}

func TestNVJPEG2000NativeDecoderPendingCleanupRetry(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !nvjpeg2000NativeAvailable() {
		t.Skip("native nvJPEG2000 unavailable")
	}
	decoder, err := CreateJpeg2000Decoder(Jpeg2000CodecJ2K)
	if err != nil || !decoder.native {
		t.Fatalf("native decoder: %v", err)
	}
	output, err := memory.AllocDeviceOnlyOnDevice(12, decoder.deviceID)
	if err != nil {
		t.Fatal(err)
	}
	staging, err := memory.AllocWithTypeAndStream(nil, 16, memory.TypePinned)
	if err != nil {
		t.Fatal(err)
	}
	retention, err := staging.Retain()
	if err != nil {
		t.Fatal(err)
	}
	decoder.pending = append(decoder.pending, output, staging)
	t.Cleanup(func() {
		retention.Release()
		if err := decoder.Destroy(); err != nil {
			t.Error(err)
		}
		if err := output.Free(); err != nil {
			t.Error(err)
		}
		if err := staging.Free(); err != nil {
			t.Error(err)
		}
	})
	deviceID := decoder.deviceID
	decoder.deviceID = -1
	syncErr := decoder.Synchronize()
	decoder.deviceID = deviceID
	if syncErr == nil {
		t.Fatal("expected synchronization failure for an invalid device")
	}
	if len(decoder.pending) != 2 || output.Ptr() == nil || staging.Ptr() == nil {
		t.Fatal("failed synchronization must retain output and staging")
	}
	if err := decoder.synchronizeLocked(output); err == nil {
		t.Fatal("expected cleanup failure for retained staging")
	}
	if len(decoder.pending) != 2 || output.Ptr() == nil || staging.Ptr() == nil {
		t.Fatal("failed cleanup must retain the undelivered output and staging")
	}
	if err := decoder.Destroy(); err == nil {
		t.Fatal("destroy succeeded with retained staging")
	}
	if _, _, _, mode, err := decoder.DecodeJpeg2000WithBackend(nil, Jpeg2000DecodeParams{}); err == nil || mode != "" {
		t.Fatalf("decode during failed destruction: mode %q, error %v", mode, err)
	}
	retention.Release()
	if err := decoder.Synchronize(); err != nil {
		t.Fatal(err)
	}
	if len(decoder.pending) != 0 || output.Ptr() != nil || staging.Ptr() != nil {
		t.Fatal("retry must release undelivered output and staging")
	}
	if err := decoder.Destroy(); err != nil {
		t.Fatal(err)
	}
}

func TestNVJPEG2000NativeBackendSelection(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatalf("Initialize failed: %v", err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA runtime not available")
	}
	if !nvjpeg2000NativeAvailable() {
		t.Skip("nvJPEG2000 native backend not available")
	}

	decoder, err := CreateJpeg2000Decoder(Jpeg2000CodecJ2K)
	if err != nil {
		t.Fatalf("CreateJpeg2000Decoder failed: %v", err)
	}
	defer decoder.Destroy()
	if !decoder.native {
		t.Fatal("expected native nvJPEG2000 decoder in CUDA build")
	}

	encoder, err := CreateJpeg2000Encoder(Jpeg2000CodecJ2K)
	if err != nil {
		t.Fatalf("CreateJpeg2000Encoder failed: %v", err)
	}
	defer encoder.Destroy()
	if !encoder.native {
		t.Fatal("expected native nvJPEG2000 encoder in CUDA build")
	}
	if _, err := CreateNativeJpeg2000DecoderOnDevice(Jpeg2000CodecJ2K, -1); err == nil {
		t.Fatal("native decoder accepted an invalid device")
	}
	if _, err := CreateNativeJpeg2000EncoderOnDevice(Jpeg2000CodecJ2K, cuda.GetCudaDeviceCount()); err == nil {
		t.Fatal("native encoder accepted an invalid device")
	}
	if _, err := CreateNativeJpeg2000EncoderOnDevice(Jpeg2000CodecJPT, 0); !errors.Is(err, ErrNVJPEG2000NativeOperationUnsupported) {
		t.Fatalf("unsupported native encoder codec: %v", err)
	}
}

func TestNVJPEG2000NativeMultilayerInfo(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !nvjpeg2000NativeAvailable() {
		t.Skip("native nvJPEG2000 unavailable")
	}
	for _, format := range []string{"j2k", "jp2"} {
		t.Run(format, func(t *testing.T) {
			data := jpeg2000MultilayerFixture(t, format)
			info, backend, err := GetJpeg2000ImageInfoWithBackend(data)
			if err != nil || backend != ImplementationModeNativeCUDA || info.NumLayers != 3 || info.NumLevels != 6 {
				t.Fatalf("native probe = %+v, backend %q, error %v", info, backend, err)
			}
			info, err = GetNativeJpeg2000ImageInfoOnDevice(data, 0)
			if err != nil || info.NumLayers != 3 || info.NumLevels != 6 {
				t.Fatalf("strict native probe = %+v, error %v", info, err)
			}
			if _, err := GetNativeJpeg2000ImageInfoOnDevice(data, -1); err == nil {
				t.Fatal("strict native probe accepted an invalid device")
			}
		})
	}
	if _, err := GetNativeJpeg2000ImageInfoOnDevice([]byte{1}, 0); err == nil {
		t.Fatal("strict native probe accepted malformed data")
	}
}

func TestNVJPEG2000NativeLosslessNumerical(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !nvjpeg2000NativeAvailable() {
		t.Skip("native nvJPEG2000 unavailable")
	}
	const width, height = 32, 32
	pixels := make([]byte, width*height*3)
	for i := range pixels {
		pixels[i] = byte((i*37 + i/7) % 256)
	}
	input, err := memory.Alloc(int64(len(pixels)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := memory.CopyHostToDevice(input, pixels); err != nil {
		t.Fatal(err)
	}
	encoder, err := CreateNativeJpeg2000EncoderOnDevice(Jpeg2000CodecJ2K, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := encoder.Destroy(); err != nil {
			t.Error(err)
		}
	})
	encoded, err := encoder.EncodeJpeg2000Native(input, width, height, Jpeg2000EnodeParams{
		InputFormat: Jpeg2000FormatRGB, Codec: Jpeg2000CodecJ2K, Lossless: true, NumLevels: 1,
	})
	if err != nil {
		t.Fatalf("native encode: %v", err)
	}
	siz := bytes.Index(encoded, []byte{0xff, 0x51})
	if siz < 0 || siz+48 >= len(encoded) {
		t.Fatal("encoded stream has no complete SIZ marker")
	}
	for _, tc := range []struct {
		name   string
		offset int
		value  byte
	}{
		{"second component precision", 43, 8},
		{"second component signed", 43, 0x87},
	} {
		t.Run(tc.name, func(t *testing.T) {
			modified := bytes.Clone(encoded)
			modified[siz+tc.offset] = tc.value
			decoder, err := CreateNativeJpeg2000DecoderOnDevice(Jpeg2000CodecJ2K, 0)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := decoder.Destroy(); err != nil {
					t.Error(err)
				}
			})
			output, _, _, err := decoder.DecodeJpeg2000Native(modified, Jpeg2000DecodeParams{OutputFormat: Jpeg2000FormatRGB})
			if output != nil {
				if freeErr := output.Free(); freeErr != nil {
					t.Error(freeErr)
				}
			}
			if !errors.Is(err, ErrNVJPEG2000NativeOperationUnsupported) {
				t.Fatalf("unsupported component: %v", err)
			}
		})
	}
	if _, err := encoder.EncodeJpeg2000Native(input, width, height, Jpeg2000EnodeParams{
		InputFormat: Jpeg2000FormatRGB, Codec: Jpeg2000CodecJ2K, NumLayers: 2,
	}); !errors.Is(err, ErrNVJPEG2000NativeOperationUnsupported) {
		t.Fatalf("unsupported native encode: %v", err)
	}
	for _, tc := range []struct {
		name   string
		params Jpeg2000EnodeParams
	}{
		{"non-square codeblock", Jpeg2000EnodeParams{CodeblockWidth: 32, CodeblockHeight: 64}},
		{"unsupported codeblock", Jpeg2000EnodeParams{CodeblockWidth: 16, CodeblockHeight: 16}},
		{"height without matching width", Jpeg2000EnodeParams{CodeblockHeight: 64}},
		{"invalid progression", Jpeg2000EnodeParams{ProgressionOrder: 99}},
		{"excess resolutions", Jpeg2000EnodeParams{NumLevels: 6}},
		{"negative resolutions", Jpeg2000EnodeParams{NumLevels: -1}},
		{"negative layers", Jpeg2000EnodeParams{NumLayers: -1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := encoder.EncodeJpeg2000Native(input, width, height, tc.params)
			if !errors.Is(err, ErrNVJPEG2000NativeOperationUnsupported) {
				t.Fatalf("unsupported native encode: %v", err)
			}
		})
	}
	decoder, err := CreateNativeJpeg2000DecoderOnDevice(Jpeg2000CodecJ2K, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := decoder.Destroy(); err != nil {
			t.Error(err)
		}
	})
	output, gotWidth, gotHeight, err := decoder.DecodeJpeg2000Native(encoded, Jpeg2000DecodeParams{OutputFormat: Jpeg2000FormatRGB})
	if err != nil {
		t.Fatalf("native decode: %v", err)
	}
	if _, _, _, err := decoder.DecodeJpeg2000Native(encoded, Jpeg2000DecodeParams{OutputFormat: Jpeg2000FormatRGB, ReduceFactor: 1}); !errors.Is(err, ErrNVJPEG2000NativeOperationUnsupported) {
		t.Fatalf("unsupported native decode: %v", err)
	}
	for _, params := range []Jpeg2000DecodeParams{
		{CropWidth: -1, CropHeight: -1},
		{CropX: 1},
		{CropY: -1},
		{DecodeLayer: -2},
		{DecodeLevel: -2},
		{ReduceFactor: -1},
	} {
		if _, _, _, err := decoder.DecodeJpeg2000Native(encoded, params); !errors.Is(err, ErrNVJPEG2000NativeOperationUnsupported) {
			t.Fatalf("unsupported crop %+v: %v", params, err)
		}
	}
	t.Cleanup(func() {
		if err := output.Free(); err != nil {
			t.Error(err)
		}
	})
	if gotWidth != width || gotHeight != height {
		t.Fatalf("decoded dimensions = %dx%d", gotWidth, gotHeight)
	}
	result := make([]byte, len(pixels))
	if err := memory.CopyDeviceToHost(result, output); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(result, pixels) {
		t.Fatal("lossless JPEG 2000 round trip changed pixels")
	}
	cropped, cropWidth, cropHeight, backend, err := decoder.DecodeJpeg2000WithBackend(encoded, Jpeg2000DecodeParams{
		OutputFormat: Jpeg2000FormatRGB, CropX: 11, CropY: 9, CropWidth: 7, CropHeight: 13,
	})
	if err != nil || backend != ImplementationModeNativeCUDA {
		t.Fatalf("crop backend = %q, error = %v", backend, err)
	}
	t.Cleanup(func() {
		if err := cropped.Free(); err != nil {
			t.Error(err)
		}
	})
	if cropWidth != 7 || cropHeight != 13 || cropped.Size() != 7*13*3 {
		t.Fatalf("crop dimensions = %dx%d, size = %d", cropWidth, cropHeight, cropped.Size())
	}
	cropBytes := make([]byte, 7*13*3)
	if err := memory.CopyDeviceToHost(cropBytes, cropped); err != nil {
		t.Fatal(err)
	}
	for row := 0; row < cropHeight; row++ {
		want := pixels[((row+9)*width+11)*3 : ((row+9)*width+18)*3]
		if !bytes.Equal(cropBytes[row*7*3:(row+1)*7*3], want) {
			t.Fatalf("crop row %d differs from original", row)
		}
	}
}

func TestNVJPEG2000NativeEncodeProbeDecode(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatalf("Initialize failed: %v", err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA runtime not available")
	}
	if !nvjpeg2000NativeAvailable() {
		t.Skip("nvJPEG2000 native backend not available")
	}

	input, err := memory.Alloc(2 * 2 * 3)
	if err != nil {
		t.Fatalf("alloc input failed: %v", err)
	}
	defer input.Free()
	if err := memory.CopyHostToDevice(input, []byte{
		255, 0, 0,
		0, 255, 0,
		0, 0, 255,
		255, 255, 0,
	}); err != nil {
		t.Fatalf("CopyHostToDevice failed: %v", err)
	}

	encoder, err := CreateJpeg2000Encoder(Jpeg2000CodecJ2K)
	if err != nil {
		t.Fatalf("CreateJpeg2000Encoder failed: %v", err)
	}
	defer encoder.Destroy()

	encoded, backend, err := encoder.EncodeJpeg2000WithBackend(input, 2, 2, Jpeg2000EnodeParams{
		InputFormat:      Jpeg2000FormatRGB,
		Codec:            Jpeg2000CodecJ2K,
		CompressionRatio: 1,
		Lossless:         true,
		NumLayers:        1,
		NumLevels:        1,
		ProgressionOrder: Jpeg2000ProgressionLRCP,
		CodeblockWidth:   32,
		CodeblockHeight:  32,
	})
	if err != nil {
		t.Fatalf("EncodeJpeg2000 failed: %v", err)
	}
	if len(encoded) == 0 || backend != ImplementationModeNativeCUDA {
		t.Fatalf("encoded bytes = %d, backend = %q", len(encoded), backend)
	}

	info, backend, err := GetJpeg2000ImageInfoWithBackend(encoded)
	if err != nil {
		t.Fatalf("GetJpeg2000ImageInfo failed: %v", err)
	}
	if info.Width != 2 || info.Height != 2 || backend != ImplementationModeNativeCUDA {
		t.Fatalf("unexpected probe: %+v, backend = %q", info, backend)
	}

	decoder, err := CreateJpeg2000Decoder(Jpeg2000CodecJ2K)
	if err != nil {
		t.Fatalf("CreateJpeg2000Decoder failed: %v", err)
	}
	defer decoder.Destroy()

	decoded, width, height, backend, err := decoder.DecodeJpeg2000WithBackend(encoded, Jpeg2000DecodeParams{OutputFormat: Jpeg2000FormatRGB, Codec: Jpeg2000CodecJ2K})
	if err != nil {
		t.Fatalf("DecodeJpeg2000 failed: %v", err)
	}
	defer decoded.Free()
	if width != 2 || height != 2 || backend != ImplementationModeNativeCUDA {
		t.Fatalf("unexpected decode: %dx%d, backend = %q", width, height, backend)
	}

	host := make([]byte, width*height*3)
	if err := memory.CopyDeviceToHost(host, decoded); err != nil {
		t.Fatalf("CopyDeviceToHost failed: %v", err)
	}
	allZero := true
	for _, value := range host {
		if value != 0 {
			allZero = false
			break
		}
	}
	if allZero {
		t.Fatal("expected non-zero decoded image data")
	}
	cropped, cropWidth, cropHeight, cropBackend, err := decoder.DecodeJpeg2000WithBackend(encoded, Jpeg2000DecodeParams{
		OutputFormat: Jpeg2000FormatRGB, CropX: 1, CropY: 0, CropWidth: 1, CropHeight: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer cropped.Free()
	if cropWidth != 1 || cropHeight != 2 || cropBackend != ImplementationModeNativeCUDA || cropped.Size() != 6 {
		t.Fatalf("crop = %dx%d, size %d, backend %q", cropWidth, cropHeight, cropped.Size(), cropBackend)
	}
	cropBytes := make([]byte, 6)
	if err := memory.CopyDeviceToHost(cropBytes, cropped); err != nil {
		t.Fatal(err)
	}
	wantCrop := append(append([]byte(nil), host[3:6]...), host[9:12]...)
	if !bytes.Equal(cropBytes, wantCrop) {
		t.Fatalf("crop pixels = %v, want %v", cropBytes, wantCrop)
	}
	for _, invalid := range []Jpeg2000DecodeParams{
		{OutputFormat: Jpeg2000FormatRGB, CropX: -1, CropWidth: 1, CropHeight: 1},
		{OutputFormat: Jpeg2000FormatRGB, CropY: 2, CropWidth: 1, CropHeight: 1},
		{OutputFormat: Jpeg2000FormatRGB, CropX: 1, CropWidth: 2, CropHeight: 1},
	} {
		if output, _, _, backend, err := decoder.DecodeJpeg2000WithBackend(encoded, invalid); err == nil || backend != "" {
			if output != nil {
				output.Free()
			}
			t.Fatalf("invalid crop %+v: backend %q, error %v", invalid, backend, err)
		}
	}
	again, againWidth, againHeight, againBackend, err := decoder.DecodeJpeg2000WithBackend(encoded, Jpeg2000DecodeParams{OutputFormat: Jpeg2000FormatRGB})
	if err != nil {
		t.Fatal(err)
	}
	defer again.Free()
	if againWidth != 2 || againHeight != 2 || againBackend != ImplementationModeNativeCUDA {
		t.Fatalf("decode after crop = %dx%d, backend %q", againWidth, againHeight, againBackend)
	}
	againBytes := make([]byte, 12)
	if err := memory.CopyDeviceToHost(againBytes, again); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(againBytes, host) {
		t.Fatalf("decode after crop = %v, want %v", againBytes, host)
	}
	if _, backend, err := encoder.EncodeJpeg2000WithBackend(nil, 2, 2, Jpeg2000EnodeParams{}); err == nil || backend != "" {
		t.Fatalf("encode error backend = %q, error = %v", backend, err)
	}
	if _, _, _, backend, err := decoder.DecodeJpeg2000WithBackend(nil, Jpeg2000DecodeParams{}); err == nil || backend != "" {
		t.Fatalf("decode error backend = %q, error = %v", backend, err)
	}
	t.Run("external-fallback", func(t *testing.T) {
		if err := requireJpeg2000Tooling(); err != nil {
			t.Skip(err)
		}
		fallback, backend, err := encoder.EncodeJpeg2000WithBackend(input, 2, 2, Jpeg2000EnodeParams{
			InputFormat: Jpeg2000FormatBGR, Codec: Jpeg2000CodecJ2K, Lossless: true,
		})
		if err != nil || backend != ImplementationModeExternalTool || len(fallback) == 0 {
			t.Fatalf("fallback encode backend = %q, bytes = %d, error = %v", backend, len(fallback), err)
		}
		output, width, height, backend, err := decoder.DecodeJpeg2000WithBackend(encoded, Jpeg2000DecodeParams{OutputFormat: Jpeg2000FormatBGR})
		if err != nil || backend != ImplementationModeExternalTool || width != 2 || height != 2 {
			t.Fatalf("fallback decode = %dx%d, backend = %q, error = %v", width, height, backend, err)
		}
		if err := output.Free(); err != nil {
			t.Fatal(err)
		}
	})
}

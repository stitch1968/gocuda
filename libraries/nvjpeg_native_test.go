//go:build cuda

package libraries

import (
	"bytes"
	"errors"
	"image"
	"image/color"
	"image/jpeg"
	"strings"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/memory"
)

func TestNVJPEGNativeBackendSelection(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatalf("Initialize failed: %v", err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA runtime not available")
	}
	if !nvjpegNativeAvailable() {
		t.Skip("nvJPEG native backend not available")
	}

	decoder, err := CreateJpegDecoder(JpegBackendDefault)
	if err != nil {
		t.Fatalf("CreateJpegDecoder failed: %v", err)
	}
	defer decoder.Destroy()
	if !decoder.native {
		t.Fatal("expected native nvJPEG decoder in CUDA build")
	}

	encoder, err := CreateJpegEncoder(JpegBackendDefault)
	if err != nil {
		t.Fatalf("CreateJpegEncoder failed: %v", err)
	}
	defer encoder.Destroy()
	if !encoder.native {
		t.Fatal("expected native nvJPEG encoder in CUDA build")
	}
}

func TestNVJPEGNativeEncodeOptions(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() || !nvjpegNativeAvailable() {
		t.Skip("native nvJPEG unavailable")
	}
	encoder, err := CreateJpegEncoder(JpegBackendDefault)
	if err != nil {
		t.Fatal(err)
	}
	defer encoder.Destroy()
	const size = 32
	input, err := memory.AllocDeviceOnlyOnDevice(size*size*3, encoder.deviceID)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Free()
	pixels := make([]byte, size*size*3)
	for y := range size {
		for x := range size {
			offset := (y*size + x) * 3
			pixels[offset] = byte(x * 7)
			pixels[offset+1] = byte(y * 7)
			pixels[offset+2] = byte((x*y + x*3) % 256)
		}
	}
	if err := memory.CopyHostToDevice(input, pixels); err != nil {
		t.Fatal(err)
	}
	markers := func(data []byte) ([]byte, int) {
		t.Helper()
		if len(data) < 2 || data[0] != 0xff || data[1] != 0xd8 {
			t.Fatal("invalid JPEG header")
		}
		var huffman []byte
		restart := 0
		for pos := 2; pos+4 <= len(data); {
			if data[pos] != 0xff {
				t.Fatal("invalid JPEG marker")
			}
			marker := data[pos+1]
			if marker == 0xda {
				break
			}
			length := int(data[pos+2])<<8 | int(data[pos+3])
			if length < 2 || pos+2+length > len(data) {
				t.Fatal("invalid JPEG marker length")
			}
			payload := data[pos+4 : pos+2+length]
			if marker == 0xc4 {
				huffman = append(huffman, payload...)
			}
			if marker == 0xdd {
				if len(payload) != 2 {
					t.Fatal("invalid JPEG restart interval")
				}
				restart = int(payload[0])<<8 | int(payload[1])
			}
			pos += 2 + length
		}
		return huffman, restart
	}
	encode := func(params JpegEncodeParams, native bool) ([]byte, int) {
		t.Helper()
		var encoded []byte
		var err error
		if native {
			encoded, err = encoder.EncodeJpegNative(input, size, size, params)
		} else {
			encoded, err = encoder.EncodeJpeg(input, size, size, params)
		}
		if err != nil {
			t.Fatal(err)
		}
		if _, err := jpeg.Decode(bytes.NewReader(encoded)); err != nil {
			t.Fatal(err)
		}
		return markers(encoded)
	}
	defaults := JpegEncodeParams{InputFormat: JpegFormatRGB, Quality: 90}
	standardTables, restart := encode(defaults, true)
	if restart != 0 || len(standardTables) == 0 {
		t.Fatalf("default restart = %d, Huffman bytes = %d", restart, len(standardTables))
	}
	options := JpegEncodeParams{InputFormat: JpegFormatRGB, Quality: 90, OptimizedHuffman: true}
	optimizedTables, restart := encode(options, true)
	if restart != 0 {
		t.Fatalf("restart interval = %d, want 0", restart)
	}
	if bytes.Equal(optimizedTables, standardTables) {
		t.Fatal("optimized encoding did not change Huffman tables")
	}
	legacyTables, restart := encode(options, false)
	if restart != 0 || !bytes.Equal(legacyTables, standardTables) {
		t.Fatal("legacy encode must ignore options and reset native encoder state")
	}
	if _, err := encoder.EncodeJpegNative(input, size, size, JpegEncodeParams{InputFormat: JpegFormatRGB, RestartInterval: 2}); !errors.Is(err, ErrNVJPEGNativeOperationUnsupported) {
		t.Fatalf("native-only restart interval error = %v", err)
	}
	if _, err := encoder.EncodeJpeg(input, size, size, JpegEncodeParams{InputFormat: JpegFormatRGB, RestartInterval: 2}); !errors.Is(err, ErrNVJPEGNativeOperationUnsupported) {
		t.Fatalf("legacy restart interval error = %v", err)
	}

	t.Run("hardware restart interval", func(t *testing.T) {
		hardwareEncoder, err := CreateJpegEncoder(JpegBackendHardware)
		if err != nil {
			if strings.Contains(err.Error(), "architecture mismatch (7)") {
				t.Skipf("nvJPEG hardware encoder unavailable on this GPU: %v", err)
			}
			t.Fatalf("CreateJpegEncoder(hardware) failed: %v", err)
		}
		defer hardwareEncoder.Destroy()
		restarted, err := hardwareEncoder.EncodeJpegNative(input, size, size, JpegEncodeParams{
			InputFormat:     JpegFormatRGB,
			Quality:         90,
			RestartInterval: 2,
		})
		if err != nil {
			t.Fatalf("hardware encode with restart interval failed: %v", err)
		}
		if _, err := jpeg.Decode(bytes.NewReader(restarted)); err != nil {
			t.Fatalf("hardware restart-interval JPEG did not decode: %v", err)
		}
		if _, restart := markers(restarted); restart != 2 {
			t.Fatalf("hardware restart interval = %d, want 2", restart)
		}
		reset, err := hardwareEncoder.EncodeJpegNative(input, size, size, JpegEncodeParams{InputFormat: JpegFormatRGB, Quality: 90})
		if err != nil {
			t.Fatalf("hardware encode after restart interval failed: %v", err)
		}
		if _, restart := markers(reset); restart != 0 {
			t.Fatalf("hardware restart interval persisted across calls: got %d", restart)
		}
	})
}

func TestNVJPEGNativeDecodeAndEncode(t *testing.T) {
	if err := cuda.Initialize(); err != nil {
		t.Fatalf("Initialize failed: %v", err)
	}
	if !cuda.ShouldUseCuda() {
		t.Skip("CUDA runtime not available")
	}
	if !nvjpegNativeAvailable() {
		t.Skip("nvJPEG native backend not available")
	}

	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	img.SetRGBA(0, 0, color.RGBA{R: 255, A: 255})
	img.SetRGBA(1, 0, color.RGBA{G: 255, A: 255})
	img.SetRGBA(0, 1, color.RGBA{B: 255, A: 255})
	img.SetRGBA(1, 1, color.RGBA{R: 255, G: 255, B: 255, A: 255})

	var encoded bytes.Buffer
	if err := jpeg.Encode(&encoded, img, &jpeg.Options{Quality: 100}); err != nil {
		t.Fatalf("jpeg.Encode failed: %v", err)
	}

	decoder, err := CreateJpegDecoder(JpegBackendDefault)
	if err != nil {
		t.Fatalf("CreateJpegDecoder failed: %v", err)
	}
	defer decoder.Destroy()

	decoded, width, height, backend, err := decoder.DecodeJpegWithBackend(encoded.Bytes(), JpegDecodeParams{OutputFormat: JpegFormatRGB})
	if err != nil {
		t.Fatalf("DecodeJpeg failed: %v", err)
	}
	defer decoded.Free()
	if width != 2 || height != 2 || backend != ImplementationModeNativeCUDA {
		t.Fatalf("unexpected decode: %dx%d using %q", width, height, backend)
	}
	cropped, width, height, backend, err := decoder.DecodeJpegWithBackend(encoded.Bytes(), JpegDecodeParams{OutputFormat: JpegFormatRGB, CropWidth: 1, CropHeight: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer cropped.Free()
	if width != 1 || height != 1 || backend != ImplementationModeValidatedGo {
		t.Fatalf("unexpected cropped decode: %dx%d using %q", width, height, backend)
	}
	if _, _, _, backend, err := decoder.DecodeJpegWithBackend(nil, JpegDecodeParams{}); err == nil || backend != "" {
		t.Fatalf("invalid decode backend = %q, error = %v", backend, err)
	}
	if _, _, _, err := decoder.DecodeJpegNative(encoded.Bytes(), JpegDecodeParams{OutputFormat: JpegFormatRGB, CropWidth: 1, CropHeight: 1}); !errors.Is(err, ErrNVJPEGNativeOperationUnsupported) {
		t.Fatalf("native-only crop error = %v", err)
	}
	strict, strictWidth, strictHeight, err := decoder.DecodeJpegNative(encoded.Bytes(), JpegDecodeParams{OutputFormat: JpegFormatRGB})
	if err != nil {
		t.Fatal(err)
	}
	defer strict.Free()
	if strictWidth != 2 || strictHeight != 2 {
		t.Fatalf("native-only decode = %dx%d", strictWidth, strictHeight)
	}
	width, height = 2, 2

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

	encoder, err := CreateJpegEncoder(JpegBackendDefault)
	if err != nil {
		t.Fatalf("CreateJpegEncoder failed: %v", err)
	}
	defer encoder.Destroy()

	reencoded, encodeBackend, err := encoder.EncodeJpegWithBackend(decoded, width, height, JpegEncodeParams{InputFormat: JpegFormatRGB, Quality: 90})
	if err != nil {
		t.Fatalf("EncodeJpeg failed: %v", err)
	}
	if encodeBackend != ImplementationModeNativeCUDA {
		t.Fatalf("encode backend = %q", encodeBackend)
	}
	if len(reencoded) == 0 {
		t.Fatal("expected encoded JPEG output")
	}
	if _, err := jpeg.Decode(bytes.NewReader(reencoded)); err != nil {
		t.Fatalf("jpeg.Decode failed for encoded output: %v", err)
	}
	strictEncoded, err := encoder.EncodeJpegNative(decoded, width, height, JpegEncodeParams{InputFormat: JpegFormatRGB})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := jpeg.Decode(bytes.NewReader(strictEncoded)); err != nil {
		t.Fatal(err)
	}
	gray, err := memory.AllocOnDevice(4, encoder.deviceID)
	if err != nil {
		t.Fatal(err)
	}
	defer gray.Free()
	if err := memory.CopyHostToDevice(gray, []byte{32, 64, 128, 255}); err != nil {
		t.Fatal(err)
	}
	fallback, encodeBackend, err := encoder.EncodeJpegWithBackend(gray, 2, 2, JpegEncodeParams{InputFormat: JpegFormatGrayscale})
	if err != nil || encodeBackend != ImplementationModeValidatedGo {
		t.Fatalf("grayscale encode backend = %q, error = %v", encodeBackend, err)
	}
	if _, err := jpeg.Decode(bytes.NewReader(fallback)); err != nil {
		t.Fatal(err)
	}
	if _, err := encoder.EncodeJpegNative(gray, 2, 2, JpegEncodeParams{InputFormat: JpegFormatGrayscale}); !errors.Is(err, ErrNVJPEGNativeOperationUnsupported) {
		t.Fatalf("native-only grayscale error = %v", err)
	}
	for _, interval := range []int{-1, 65536} {
		if _, err := encoder.EncodeJpegNative(decoded, 2, 2, JpegEncodeParams{InputFormat: JpegFormatRGB, RestartInterval: interval}); err == nil {
			t.Fatalf("native-only restart interval %d accepted", interval)
		}
	}
	if _, backend, err := encoder.EncodeJpegWithBackend(decoded, 3, 3, JpegEncodeParams{InputFormat: JpegFormatRGB}); err == nil || backend != "" {
		t.Fatalf("oversized input encode backend = %q, error = %v", backend, err)
	}
	hostInput, err := memory.AllocWithTypeAndStream(nil, 12, memory.TypeHost)
	if err != nil {
		t.Fatal(err)
	}
	defer hostInput.Free()
	if _, backend, err := encoder.EncodeJpegWithBackend(hostInput, 2, 2, JpegEncodeParams{InputFormat: JpegFormatRGB}); err == nil || backend != "" {
		t.Fatalf("host input encode backend = %q, error = %v", backend, err)
	}
}

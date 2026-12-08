package libraries

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"testing"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func jpeg2000MultilayerFixture(t *testing.T, format string) []byte {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not available")
	}
	cmd := exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=32x32:rate=1",
		"-frames:v", "1", "-c:v", "jpeg2000", "-layer_rates", "20,10,1",
		"-format", format, "-f", "image2pipe", "pipe:1")
	data, err := cmd.Output()
	if err != nil {
		t.Fatalf("create JPEG2000 fixture: %v", err)
	}
	return data
}

func TestJPEG2000CodingStyle(t *testing.T) {
	raw := jpeg2000MultilayerFixture(t, "j2k")
	jp2 := jpeg2000MultilayerFixture(t, "jp2")
	for name, data := range map[string][]byte{"codestream": raw, "jp2": jp2} {
		t.Run(name, func(t *testing.T) {
			header, err := jpeg2000MainHeader(data)
			if err != nil || header.layers != 3 || header.levels != 6 || header.components != 3 || header.bitDepth != 8 {
				t.Fatalf("JPEG2000 header = %+v, error %v", header, err)
			}
		})
	}
	if _, err := exec.LookPath("ffprobe"); err == nil {
		for _, data := range [][]byte{raw, jp2} {
			info, err := runJpeg2000Probe(data)
			if err != nil || info.NumLayers != 3 || info.NumLevels != 6 {
				t.Fatalf("external probe = %+v, error %v", info, err)
			}
		}
	}
}

func TestJPEG2000CodingStyleBounds(t *testing.T) {
	siz := make([]byte, 43)
	siz[0], siz[1], siz[3] = 0xff, 0x51, 41
	siz[39], siz[40], siz[41], siz[42] = 1, 7, 1, 1
	raw := append([]byte{0xff, 0x4f}, siz...)
	raw = append(raw, 0xff, 0x52, 0, 12, 0, 0, 0, 3, 0, 6, 0, 0, 0, 1)
	extended := append([]byte{0, 0, 0, 12, 'j', 'P', ' ', ' ', 13, 10, 0x87, 10,
		0, 0, 0, 1, 'j', 'p', '2', 'c', 0, 0, 0, 0, 0, 0, 0, 0}, raw...)
	binary.BigEndian.PutUint64(extended[20:28], uint64(len(raw)+16))
	if header, err := jpeg2000MainHeader(extended); err != nil || header.layers != 3 || header.levels != 6 || header.components != 1 || header.bitDepth != 8 {
		t.Fatalf("extended box = %+v, error %v", header, err)
	}
	for end := 0; end < len(raw); end++ {
		if _, err := jpeg2000MainHeader(raw[:end]); err == nil {
			t.Fatalf("accepted codestream truncated at %d bytes", end)
		}
	}
	for end := 0; end < len(extended); end++ {
		if _, err := jpeg2000MainHeader(extended[:end]); err == nil {
			t.Fatalf("accepted extended box truncated at %d bytes", end)
		}
	}
	missingComponents := append([]byte(nil), raw...)
	missingComponents[41] = 0
	tooManyComponents := append([]byte(nil), raw...)
	tooManyComponents[41] = 2
	for _, data := range [][]byte{
		nil,
		raw[:3],
		{0xff, 0x4f, 0xff, 0x52, 0, 1},
		{0xff, 0x4f, 0xff, 0x90},
		{0, 0, 0, 12, 'j', 'P', ' ', ' ', 13, 10, 0x87, 10, 0, 0, 0, 1},
		missingComponents,
		tooManyComponents,
	} {
		if _, err := jpeg2000MainHeader(data); err == nil {
			t.Fatalf("accepted malformed JPEG2000 header %x", data)
		}
	}
}

func TestJPEG2000ExternalHighBitDepthInfo(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not available")
	}
	if _, err := exec.LookPath("ffprobe"); err != nil {
		t.Skip("ffprobe not available")
	}
	for _, tc := range []struct {
		pixelFormat string
		bitDepth    int
		components  int
	}{
		{"gray12le", 12, 1},
		{"rgba64le", 16, 4},
	} {
		t.Run(tc.pixelFormat, func(t *testing.T) {
			cmd := exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=32x32:rate=1",
				"-frames:v", "1", "-c:v", "jpeg2000", "-pix_fmt", tc.pixelFormat,
				"-format", "j2k", "-f", "image2pipe", "pipe:1")
			data, err := cmd.Output()
			if err != nil {
				t.Fatalf("create JPEG2000 fixture: %v", err)
			}
			info, err := runJpeg2000Probe(data)
			if err != nil || info.BitDepth != tc.bitDepth || info.Components != tc.components {
				t.Fatalf("external probe = %+v, error %v", info, err)
			}
		})
	}
}

func TestJPEG2000ExternalReducedCrop(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not available")
	}
	if _, err := exec.LookPath("ffprobe"); err != nil {
		t.Skip("ffprobe not available")
	}
	cmd := exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=9x7:rate=1",
		"-frames:v", "1", "-c:v", "jpeg2000", "-pred", "1",
		"-format", "j2k", "-f", "image2pipe", "pipe:1")
	data, err := cmd.Output()
	if err != nil {
		t.Fatalf("create JPEG2000 fixture: %v", err)
	}
	decode := func(params Jpeg2000DecodeParams) ([]byte, int, int) {
		t.Helper()
		buffer, width, height, err := decodeJpeg2000Deterministic(data, params)
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := buffer.Free(); err != nil {
				t.Error(err)
			}
		}()
		pixels := make([]byte, buffer.Size())
		if err := memory.CopyDeviceToHost(pixels, buffer); err != nil {
			t.Fatal(err)
		}
		return pixels, width, height
	}
	full, width, height := decode(Jpeg2000DecodeParams{OutputFormat: Jpeg2000FormatRGB, ReduceFactor: 1})
	if width != 4 || height != 3 || len(full) != width*height*3 {
		t.Fatalf("reduced output = %dx%d with %d bytes", width, height, len(full))
	}
	cropped, width, height := decode(Jpeg2000DecodeParams{
		OutputFormat: Jpeg2000FormatRGB, ReduceFactor: 1, CropX: 1, CropY: 1, CropWidth: 2, CropHeight: 2,
	})
	if width != 2 || height != 2 || len(cropped) != width*height*3 {
		t.Fatalf("cropped output = %dx%d with %d bytes", width, height, len(cropped))
	}
	for row := 0; row < height; row++ {
		if !bytes.Equal(cropped[row*6:(row+1)*6], full[((row+1)*4+1)*3:((row+1)*4+3)*3]) {
			t.Fatalf("reduced crop row %d differs from reduced image", row)
		}
	}
	tiny, width, height := decode(Jpeg2000DecodeParams{OutputFormat: Jpeg2000FormatRGB, ReduceFactor: 1000})
	if width != 1 || height != 1 || len(tiny) != 3 {
		t.Fatalf("large reduction output = %dx%d with %d bytes", width, height, len(tiny))
	}
	for _, params := range []Jpeg2000DecodeParams{
		{ReduceFactor: -1},
		{ReduceFactor: 1, CropWidth: 2},
		{ReduceFactor: 1, CropX: 3, CropWidth: 2, CropHeight: 2},
	} {
		if output, _, _, err := decodeJpeg2000Deterministic(data, params); err == nil {
			output.Free()
			t.Fatalf("accepted invalid decode parameters %+v", params)
		}
	}
}

func TestJPEG2000ExternalOddYUVEncode(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not available")
	}
	if _, err := exec.LookPath("ffprobe"); err != nil {
		t.Skip("ffprobe not available")
	}
	for _, tc := range []struct {
		format Jpeg2000Format
		size   int
	}{
		{Jpeg2000FormatYUV420, 103},
		{Jpeg2000FormatYUV422, 133},
	} {
		t.Run(fmt.Sprint(tc.format), func(t *testing.T) {
			pixels := bytes.Repeat([]byte{128}, tc.size)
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
			encoded, err := encodeJpeg2000Deterministic(input, 9, 7, Jpeg2000EnodeParams{
				InputFormat: tc.format, Codec: Jpeg2000CodecJ2K, Lossless: true,
			})
			if err != nil {
				t.Fatalf("encode odd YUV image: %v", err)
			}
			output, width, height, err := decodeJpeg2000Deterministic(encoded, Jpeg2000DecodeParams{OutputFormat: tc.format})
			if err != nil {
				t.Fatalf("decode odd YUV image: %v", err)
			}
			t.Cleanup(func() {
				if err := output.Free(); err != nil {
					t.Error(err)
				}
			})
			if width != 9 || height != 7 || output.Size() != int64(tc.size) {
				t.Fatalf("decoded image = %dx%d, size %d, want 9x7, size %d", width, height, output.Size(), tc.size)
			}
			decoded := make([]byte, tc.size)
			if err := memory.CopyDeviceToHost(decoded, output); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(decoded, pixels) {
				t.Fatal("lossless YUV round trip changed pixels")
			}
			cropped, width, height, err := decodeJpeg2000Deterministic(encoded, Jpeg2000DecodeParams{
				OutputFormat: Jpeg2000FormatRGB, CropX: 1, CropY: 1, CropWidth: 3, CropHeight: 3,
			})
			if err != nil {
				t.Fatalf("crop odd YUV image: %v", err)
			}
			t.Cleanup(func() {
				if err := cropped.Free(); err != nil {
					t.Error(err)
				}
			})
			if width != 3 || height != 3 || cropped.Size() != 27 {
				t.Fatalf("cropped image = %dx%d, size %d", width, height, cropped.Size())
			}
		})
	}
}

func TestJPEG2000RawImageSizeBounds(t *testing.T) {
	for _, tc := range []struct {
		width, height int
		format        Jpeg2000Format
		size          int
	}{
		{9, 7, Jpeg2000FormatYUV420, 103},
		{9, 7, Jpeg2000FormatYUV422, 133},
		{2, 2, Jpeg2000FormatYUV420, 6},
		{2, 2, Jpeg2000FormatRGBA, 16},
	} {
		size, err := jpeg2000RawImageSize(tc.width, tc.height, tc.format)
		if err != nil || size != tc.size {
			t.Fatalf("size for %+v = %d, error %v", tc, size, err)
		}
	}
	maxInt := int(^uint(0) >> 1)
	for _, tc := range []struct {
		width, height int
		format        Jpeg2000Format
	}{
		{0, 1, Jpeg2000FormatRGB},
		{1, 1, -1},
		{maxInt, 2, Jpeg2000FormatGrayscale},
		{maxInt / 2, 1, Jpeg2000FormatRGBA},
		{maxInt / 2, 1, Jpeg2000FormatYUV420},
	} {
		if _, err := jpeg2000RawImageSize(tc.width, tc.height, tc.format); err == nil {
			t.Fatalf("accepted invalid image size %+v", tc)
		}
	}
}

func TestJPEG2000OutputSize(t *testing.T) {
	pitch, size, err := jpeg2000OutputSize(7, 13, 3)
	if err != nil || pitch != 21 || size != 273 {
		t.Fatalf("output size = pitch %d, size %d, error %v", pitch, size, err)
	}
	limit := uint64(^uint(0)>>1) - 255
	if _, size, err := jpeg2000OutputSize(limit, 1, 1); err != nil || uint64(size) != limit {
		t.Fatalf("maximum output size = %d, error %v", size, err)
	}
	for _, dims := range [][3]uint64{
		{0, 1, 3},
		{1, 0, 3},
		{1, 1, 0},
		{^uint64(0), 1, 3},
		{1 << 32, 1 << 32, 3},
		{limit + 1, 1, 1},
	} {
		if _, _, err := jpeg2000OutputSize(dims[0], dims[1], dims[2]); err == nil {
			t.Fatalf("accepted dimensions %v", dims)
		}
	}
}

func TestJPEG2000NativeOnlyRejectsExternalStates(t *testing.T) {
	encoder := &Jpeg2000EncoderState{}
	if _, err := encoder.EncodeJpeg2000Native(nil, 1, 1, Jpeg2000EnodeParams{}); !errors.Is(err, ErrNVJPEG2000NativeOperationUnsupported) {
		t.Fatalf("native encode with external state: %v", err)
	}
	decoder := &Jpeg2000DecoderState{}
	if _, _, _, err := decoder.DecodeJpeg2000Native(nil, Jpeg2000DecodeParams{}); !errors.Is(err, ErrNVJPEG2000NativeOperationUnsupported) {
		t.Fatalf("native decode with external state: %v", err)
	}
	if err := cuda.Initialize(); err != nil {
		t.Fatal(err)
	}
	if !cuda.ShouldUseCuda() {
		if _, err := CreateNativeJpeg2000DecoderOnDevice(Jpeg2000CodecJ2K, 0); !errors.Is(err, streams.ErrNativeCUDAUnavailable) {
			t.Fatalf("native decoder without CUDA: %v", err)
		}
		if _, err := CreateNativeJpeg2000EncoderOnDevice(Jpeg2000CodecJ2K, 0); !errors.Is(err, streams.ErrNativeCUDAUnavailable) {
			t.Fatalf("native encoder without CUDA: %v", err)
		}
		if _, err := GetNativeJpeg2000ImageInfoOnDevice([]byte{1}, 0); !errors.Is(err, streams.ErrNativeCUDAUnavailable) {
			t.Fatalf("native probe without CUDA: %v", err)
		}
	}
}

func TestJPEG2000DestroyRetryAndClosedState(t *testing.T) {
	buffer, err := memory.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	retention, err := buffer.Retain()
	if err != nil {
		t.Fatal(err)
	}
	encoder := &Jpeg2000EncoderState{handle: buffer}
	if err := encoder.Destroy(); err == nil {
		retention.Release()
		t.Fatal("destroy succeeded while memory was retained")
	}
	if _, mode, err := encoder.EncodeJpeg2000WithBackend(nil, 1, 1, Jpeg2000EnodeParams{}); err == nil || mode != "" {
		t.Fatalf("encode during failed destroy: mode = %q, err = %v", mode, err)
	}
	retention.Release()
	if err := encoder.Destroy(); err != nil {
		t.Fatal(err)
	}
	if err := encoder.Destroy(); err != nil {
		t.Fatal(err)
	}
	if err := encoder.SetNumLevels(1); err == nil || !strings.Contains(err.Error(), "closed") {
		t.Fatalf("set levels after destroy: %v", err)
	}
	decoderBuffer, err := memory.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	decoderRetention, err := decoderBuffer.Retain()
	if err != nil {
		t.Fatal(err)
	}
	decoder := &Jpeg2000DecoderState{handle: decoderBuffer}
	if err := decoder.Destroy(); err == nil {
		decoderRetention.Release()
		t.Fatal("decoder destroy succeeded while memory was retained")
	}
	if _, _, _, mode, err := decoder.DecodeJpeg2000WithBackend(nil, Jpeg2000DecodeParams{}); err == nil || mode != "" {
		t.Fatalf("decode during failed destroy: mode = %q, err = %v", mode, err)
	}
	decoderRetention.Release()
	if err := decoder.Destroy(); err != nil {
		t.Fatal(err)
	}
	if _, _, _, mode, err := decoder.DecodeJpeg2000WithBackend(nil, Jpeg2000DecodeParams{}); err == nil || mode != "" {
		t.Fatalf("decode after destroy: mode = %q, err = %v", mode, err)
	}
}

func TestNVJPEG2000ExternalBackendReporting(t *testing.T) {
	if err := requireJpeg2000Tooling(); err != nil {
		t.Skip(err)
	}
	input, err := memory.Alloc(12)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := input.Free(); err != nil {
			t.Error(err)
		}
	})
	if err := memory.CopyHostToDevice(input, []byte{255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0}); err != nil {
		t.Fatal(err)
	}
	encoder, err := createDeterministicJpeg2000Encoder(Jpeg2000CodecJ2K)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := encoder.Destroy(); err != nil {
			t.Error(err)
		}
	})
	encoded, backend, err := encoder.EncodeJpeg2000WithBackend(input, 2, 2, Jpeg2000EnodeParams{InputFormat: Jpeg2000FormatRGB, Codec: Jpeg2000CodecJ2K, Lossless: true})
	if err != nil || backend != ImplementationModeExternalTool || len(encoded) == 0 {
		t.Fatalf("encode backend = %q, bytes = %d, error = %v", backend, len(encoded), err)
	}
	if _, backend, err := encoder.EncodeJpeg2000WithBackend(nil, 2, 2, Jpeg2000EnodeParams{}); err == nil || backend != "" {
		t.Fatalf("encode error backend = %q, error = %v", backend, err)
	}
	decoder, err := createDeterministicJpeg2000Decoder(Jpeg2000CodecJ2K)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := decoder.Destroy(); err != nil {
			t.Error(err)
		}
	})
	decoded, width, height, backend, err := decoder.DecodeJpeg2000WithBackend(encoded, Jpeg2000DecodeParams{OutputFormat: Jpeg2000FormatRGB})
	if err != nil || backend != ImplementationModeExternalTool || width != 2 || height != 2 {
		t.Fatalf("decode = %dx%d, backend = %q, error = %v", width, height, backend, err)
	}
	t.Cleanup(func() {
		if err := decoded.Free(); err != nil {
			t.Error(err)
		}
	})
	if _, _, _, backend, err := decoder.DecodeJpeg2000WithBackend(nil, Jpeg2000DecodeParams{}); err == nil || backend != "" {
		t.Fatalf("decode error backend = %q, error = %v", backend, err)
	}
	if !cuda.ShouldUseCuda() {
		info, backend, err := GetJpeg2000ImageInfoWithBackend(encoded)
		if err != nil || backend != ImplementationModeExternalTool || info.Width != 2 || info.Height != 2 {
			t.Fatalf("probe = %+v, backend = %q, error = %v", info, backend, err)
		}
	}
	if _, backend, err := GetJpeg2000ImageInfoWithBackend(nil); err == nil || backend != "" {
		t.Fatalf("probe error backend = %q, error = %v", backend, err)
	}
}

func TestNvJPEG2000EncodeProbeDecode(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not available")
	}
	if _, err := exec.LookPath("ffprobe"); err != nil {
		t.Skip("ffprobe not available")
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

	encoded, err := EncodeJpeg2000Lossless(input, 2, 2, Jpeg2000FormatRGB)
	if err != nil {
		t.Fatalf("EncodeJpeg2000Lossless failed: %v", err)
	}
	if len(encoded) == 0 {
		t.Fatal("expected encoded JPEG2000 output")
	}

	info, err := GetJpeg2000ImageInfo(encoded)
	if err != nil {
		t.Fatalf("GetJpeg2000ImageInfo failed: %v", err)
	}
	if info.Width != 2 || info.Height != 2 {
		t.Fatalf("unexpected probed dimensions: %+v", info)
	}

	decoded, width, height, err := DecodeJpeg2000Quick(encoded, Jpeg2000FormatRGB)
	if err != nil {
		t.Fatalf("DecodeJpeg2000Quick failed: %v", err)
	}
	defer decoded.Free()
	if width != 2 || height != 2 {
		t.Fatalf("unexpected decoded dimensions: %dx%d", width, height)
	}
	host := make([]byte, 2*2*3)
	if err := memory.CopyDeviceToHost(host, decoded); err != nil {
		t.Fatalf("CopyDeviceToHost failed: %v", err)
	}
	if len(host) != 12 {
		t.Fatalf("unexpected decoded byte count: %d", len(host))
	}
}

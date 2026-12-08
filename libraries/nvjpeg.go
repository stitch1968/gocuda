// Package libraries provides CUDA runtime library bindings for GoCUDA
// This implements nvJPEG functionality for JPEG encoding/decoding
package libraries

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"math"
	"runtime"
	"sync"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/internal"
	"github.com/stitch1968/gocuda/memory"
)

// nvJPEG - High-Performance JPEG Encoder/Decoder Library

// JpegFormat formats and configurations
type JpegFormat int

const (
	JpegFormatRGB JpegFormat = iota
	JpegFormatBGR
	JpegFormatRGBI
	JpegFormatBGRI
	JpegFormatGrayscale
	JpegFormatYUV420
	JpegFormatYUV422
	JpegFormatYUV444
)

// JpegBackend decoder backend types
type JpegBackend int

const (
	JpegBackendDefault JpegBackend = iota
	JpegBackendHybrid
	JpegBackendGPUHybrid
	JpegBackendHardware
)

// JpegDecoderState decoder state
type JpegDecoderState struct {
	mu           sync.Mutex
	handle       *memory.Memory
	backend      JpegBackend
	stream       *memory.Memory
	deviceID     int
	destroyed    bool
	pending      []*memory.Memory
	nativeHandle uintptr
	nativeState  uintptr
	native       bool
}

// JpegEncoderState encoder state
type JpegEncoderState struct {
	mu           sync.Mutex
	handle       *memory.Memory
	backend      JpegBackend
	stream       *memory.Memory
	quality      int
	deviceID     int
	destroyed    bool
	closing      bool
	pending      []*memory.Memory
	retentions   []*memory.Retention
	nativeHandle uintptr
	nativeState  uintptr
	nativeParams uintptr
	native       bool
}

var errNVJPEGUnsupported = errors.New("nvjpeg native path unsupported for requested parameters")

// ErrNVJPEGNativeOperationUnsupported indicates that a native-only JPEG
// operation cannot run with the state or parameters supplied.
var ErrNVJPEGNativeOperationUnsupported = errors.New("nvjpeg native operation unsupported")

// JpegDecodeParams decode parameters
type JpegDecodeParams struct {
	OutputFormat JpegFormat
	Backend      JpegBackend
	CropX        int
	CropY        int
	CropWidth    int
	CropHeight   int
	ScaleWidth   int
	ScaleHeight  int
}

// JpegEncodeParams encode parameters
type JpegEncodeParams struct {
	InputFormat      JpegFormat
	Quality          int
	OptimizedHuffman bool
	RestartInterval  int // Nonzero intervals require a native hardware encoder; unsupported backends return an error.
}

// CreateJpegDecoder creates a new JPEG decoder
func CreateJpegDecoder(backend JpegBackend) (*JpegDecoderState, error) {
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}
	switch backend {
	case JpegBackendDefault, JpegBackendHybrid, JpegBackendGPUHybrid, JpegBackendHardware:
	default:
		return nil, fmt.Errorf("invalid JPEG decoder backend %d", backend)
	}
	if cuda.ShouldUseCuda() && nvjpegNativeAvailable() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		deviceID, err := internal.CurrentDevice()
		if err != nil {
			return nil, err
		}
		var decoder *JpegDecoderState
		err = internal.RunOnDevice(deviceID, func() error {
			var createErr error
			decoder, createErr = createNativeJpegDecoder(backend)
			return createErr
		})
		if err != nil {
			if decoder != nil {
				err = errors.Join(err, internal.RunOnDevice(deviceID, func() error { return destroyNativeJpegDecoder(decoder) }))
			}
			return nil, err
		}
		decoder.deviceID = deviceID
		return decoder, nil
	}
	return createDeterministicJpegDecoder(backend)
}

func createDeterministicJpegDecoder(backend JpegBackend) (*JpegDecoderState, error) {
	decoder := &JpegDecoderState{backend: backend}

	var err error
	decoder.handle, err = memory.Alloc(2048)
	if err != nil {
		return nil, fmt.Errorf("failed to allocate decoder handle: %v", err)
	}

	decoder.stream, err = memory.Alloc(1024)
	if err != nil {
		_ = decoder.handle.Free()
		return nil, fmt.Errorf("failed to allocate stream memory: %v", err)
	}

	return decoder, nil
}

// CreateJpegEncoder creates a new JPEG encoder
func CreateJpegEncoder(backend JpegBackend) (*JpegEncoderState, error) {
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}
	defaultQuality := 90
	if cuda.ShouldUseCuda() && nvjpegNativeAvailable() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		deviceID, err := internal.CurrentDevice()
		if err != nil {
			return nil, err
		}
		var encoder *JpegEncoderState
		err = internal.RunOnDevice(deviceID, func() error {
			var createErr error
			encoder, createErr = createNativeJpegEncoder(backend, defaultQuality)
			return createErr
		})
		if err != nil {
			if encoder != nil {
				err = errors.Join(err, internal.RunOnDevice(deviceID, func() error { return destroyNativeJpegEncoder(encoder) }))
			}
			return nil, err
		}
		encoder.deviceID = deviceID
		return encoder, nil
	}
	return createDeterministicJpegEncoder(backend, defaultQuality)
}

func createDeterministicJpegEncoder(backend JpegBackend, quality int) (*JpegEncoderState, error) {
	encoder := &JpegEncoderState{
		backend: backend,
		quality: quality,
	}

	var err error
	encoder.handle, err = memory.Alloc(2048)
	if err != nil {
		return nil, fmt.Errorf("failed to allocate encoder handle: %v", err)
	}

	encoder.stream, err = memory.Alloc(1024)
	if err != nil {
		_ = encoder.handle.Free()
		return nil, fmt.Errorf("failed to allocate stream memory: %v", err)
	}

	return encoder, nil
}

// DecodeJpeg decodes a JPEG image from byte data
func (decoder *JpegDecoderState) DecodeJpeg(jpegData []byte, params JpegDecodeParams) (*memory.Memory, int, int, error) {
	output, width, height, _, err := decoder.DecodeJpegWithBackend(jpegData, params)
	return output, width, height, err
}

// DecodeJpegWithBackend reports the implementation used for a successful
// decode. Crop, scale and unsupported native formats can use the Go fallback.
// On error, the implementation mode is empty.
func (decoder *JpegDecoderState) DecodeJpegWithBackend(jpegData []byte, params JpegDecodeParams) (*memory.Memory, int, int, LibraryImplementationMode, error) {
	return decoder.decodeJpeg(jpegData, params, false)
}

// DecodeJpegNative decodes using nvJPEG without falling back to Go.
// The decoder must be native and the requested parameters must be supported
// by its native path. Unsupported requests return ErrNVJPEGNativeOperationUnsupported.
func (decoder *JpegDecoderState) DecodeJpegNative(jpegData []byte, params JpegDecodeParams) (*memory.Memory, int, int, error) {
	output, width, height, _, err := decoder.decodeJpeg(jpegData, params, true)
	return output, width, height, err
}

func (decoder *JpegDecoderState) decodeJpeg(jpegData []byte, params JpegDecodeParams, nativeOnly bool) (*memory.Memory, int, int, LibraryImplementationMode, error) {
	if decoder == nil {
		return nil, 0, 0, "", fmt.Errorf("nil JPEG decoder")
	}
	decoder.mu.Lock()
	defer decoder.mu.Unlock()
	if decoder.destroyed {
		return nil, 0, 0, "", fmt.Errorf("JPEG decoder has been destroyed")
	}
	if nativeOnly && !decoder.native {
		return nil, 0, 0, "", fmt.Errorf("%w: decoder has no native backend", ErrNVJPEGNativeOperationUnsupported)
	}
	if decoder.native {
		if err := decoder.synchronizeLocked(); err != nil {
			return nil, 0, 0, "", err
		}
		var output *memory.Memory
		var width, height int
		err := internal.RunOnDevice(decoder.deviceID, func() error {
			var decodeErr error
			output, width, height, decodeErr = decodeNativeJpeg(decoder, jpegData, params)
			return decodeErr
		})
		if err == nil {
			return output, width, height, ImplementationModeNativeCUDA, nil
		}
		if output != nil {
			if freeErr := output.Free(); freeErr != nil {
				decoder.pending = append(decoder.pending, output)
				err = errors.Join(err, freeErr)
			}
		}
		if err != errNVJPEGUnsupported {
			return nil, 0, 0, "", err
		}
		if nativeOnly {
			return nil, 0, 0, "", fmt.Errorf("%w: requested parameters", ErrNVJPEGNativeOperationUnsupported)
		}
	}
	output, width, height, err := decodeJpegDeterministic(jpegData, params)
	if err != nil {
		return nil, 0, 0, "", err
	}
	return output, width, height, ImplementationModeValidatedGo, nil
}

func decodeJpegDeterministic(jpegData []byte, params JpegDecodeParams) (*memory.Memory, int, int, error) {
	if len(jpegData) == 0 {
		return nil, 0, 0, fmt.Errorf("empty JPEG data")
	}

	reader := bytes.NewReader(jpegData)
	img, err := jpeg.Decode(reader)
	if err != nil {
		return nil, 0, 0, fmt.Errorf("failed to decode JPEG: %v", err)
	}

	bounds := img.Bounds()
	cropRect := resolveJpegCrop(bounds, params)
	width := cropRect.Dx()
	height := cropRect.Dy()
	if params.ScaleWidth > 0 {
		width = params.ScaleWidth
	}
	if params.ScaleHeight > 0 {
		height = params.ScaleHeight
	}

	var channels int
	switch params.OutputFormat {
	case JpegFormatGrayscale:
		channels = 1
	case JpegFormatRGB, JpegFormatBGR:
		channels = 3
	case JpegFormatRGBI, JpegFormatBGRI:
		channels = 4
	default:
		channels = 3
	}

	outputSize := width * height * channels
	outputMem, err := memory.Alloc(int64(outputSize))
	if err != nil {
		return nil, 0, 0, fmt.Errorf("failed to allocate output memory: %v", err)
	}

	outputBytes := convertImageToJpegFormat(img, cropRect, width, height, params.OutputFormat)
	if err := memory.CopyHostToDevice(outputMem, outputBytes); err != nil {
		outputMem.Free()
		return nil, 0, 0, err
	}

	return outputMem, width, height, nil
}

// DecodeJpegBatch decodes multiple JPEG images in batch
func (decoder *JpegDecoderState) DecodeJpegBatch(jpegDataList [][]byte, params JpegDecodeParams) ([]*memory.Memory, []int, []int, error) {
	if len(jpegDataList) == 0 {
		return nil, nil, nil, fmt.Errorf("empty JPEG data list")
	}

	outputs := make([]*memory.Memory, len(jpegDataList))
	widths := make([]int, len(jpegDataList))
	heights := make([]int, len(jpegDataList))

	for i, jpegData := range jpegDataList {
		output, width, height, err := decoder.DecodeJpeg(jpegData, params)
		if err != nil {
			// Clean up previously allocated memory
			for j := range i {
				if outputs[j] != nil {
					outputs[j].Free()
				}
			}
			return nil, nil, nil, fmt.Errorf("failed to decode JPEG %d: %v", i, err)
		}
		outputs[i] = output
		widths[i] = width
		heights[i] = height
	}

	return outputs, widths, heights, nil
}

// EncodeJpeg encodes image data to JPEG format
func (encoder *JpegEncoderState) EncodeJpeg(imageData *memory.Memory, width, height int, params JpegEncodeParams) ([]byte, error) {
	encoded, _, err := encoder.EncodeJpegWithBackend(imageData, width, height, params)
	return encoded, err
}

// EncodeJpegWithBackend reports the implementation used on success. On
// error, the implementation mode is empty.
func (encoder *JpegEncoderState) EncodeJpegWithBackend(imageData *memory.Memory, width, height int, params JpegEncodeParams) ([]byte, LibraryImplementationMode, error) {
	return encoder.encodeJpeg(imageData, width, height, params, false)
}

// EncodeJpegNative encodes using nvJPEG without falling back to Go. It applies
// optimized Huffman and supports restart intervals with the hardware encoder.
// Unsupported requests return ErrNVJPEGNativeOperationUnsupported.
func (encoder *JpegEncoderState) EncodeJpegNative(imageData *memory.Memory, width, height int, params JpegEncodeParams) ([]byte, error) {
	encoded, _, err := encoder.encodeJpeg(imageData, width, height, params, true)
	return encoded, err
}

func (encoder *JpegEncoderState) encodeJpeg(imageData *memory.Memory, width, height int, params JpegEncodeParams, nativeOnly bool) ([]byte, LibraryImplementationMode, error) {
	if encoder == nil {
		return nil, "", fmt.Errorf("nil JPEG encoder")
	}
	encoder.mu.Lock()
	defer encoder.mu.Unlock()
	if encoder.destroyed || encoder.closing {
		return nil, "", fmt.Errorf("JPEG encoder is closing or has been destroyed")
	}
	if nativeOnly && !encoder.native {
		return nil, "", fmt.Errorf("%w: encoder has no native backend", ErrNVJPEGNativeOperationUnsupported)
	}
	if params.RestartInterval < 0 || params.RestartInterval > 65535 {
		return nil, "", fmt.Errorf("JPEG restart interval must be between 0 and 65535")
	}
	if params.RestartInterval != 0 && (!encoder.native || encoder.backend != JpegBackendHardware) {
		return nil, "", fmt.Errorf("%w: restart intervals require native hardware encoding", ErrNVJPEGNativeOperationUnsupported)
	}
	if encoder.native {
		if err := encoder.synchronizeLocked(); err != nil {
			return nil, "", err
		}
		retention, err := imageData.Retain()
		if err != nil {
			return nil, "", err
		}
		encoder.retentions = append(encoder.retentions, retention)
		var encoded []byte
		err = internal.RunOnDevice(encoder.deviceID, func() error {
			var encodeErr error
			encoded, encodeErr = encodeNativeJpeg(encoder, imageData, width, height, params, nativeOnly)
			return encodeErr
		})
		syncErr := encoder.synchronizeLocked()
		if syncErr != nil {
			return nil, "", errors.Join(err, syncErr)
		}
		if err == nil {
			return encoded, ImplementationModeNativeCUDA, nil
		}
		if !errors.Is(err, errNVJPEGUnsupported) {
			return nil, "", err
		}
		if nativeOnly {
			return nil, "", fmt.Errorf("%w: requested parameters", ErrNVJPEGNativeOperationUnsupported)
		}
	}
	encoded, err := encodeJpegDeterministic(imageData, width, height, params, encoder.quality)
	if err != nil {
		return nil, "", err
	}
	return encoded, ImplementationModeValidatedGo, nil
}

func encodeJpegDeterministic(imageData *memory.Memory, width, height int, params JpegEncodeParams, defaultQuality int) ([]byte, error) {
	if imageData == nil {
		return nil, fmt.Errorf("image data cannot be nil")
	}
	if width <= 0 || height <= 0 {
		return nil, fmt.Errorf("invalid image dimensions: %dx%d", width, height)
	}

	var channels int
	switch params.InputFormat {
	case JpegFormatGrayscale:
		channels = 1
	case JpegFormatRGB, JpegFormatBGR:
		channels = 3
	case JpegFormatRGBI, JpegFormatBGRI:
		channels = 4
	default:
		channels = 3
	}

	if width > math.MaxInt/channels/height {
		return nil, fmt.Errorf("JPEG dimensions exceed supported input size")
	}
	expectedSize := width * height * channels
	if imageData.Size() < int64(expectedSize) {
		return nil, fmt.Errorf("JPEG input buffer is too small")
	}

	hostBytes := make([]byte, expectedSize)
	if err := memory.CopyDeviceToHost(hostBytes, imageData); err != nil {
		return nil, err
	}

	var buf bytes.Buffer
	img, err := buildImageFromJpegBytes(hostBytes, width, height, params.InputFormat)
	if err != nil {
		return nil, err
	}

	quality := params.Quality
	if quality == 0 {
		quality = defaultQuality
	}
	options := &jpeg.Options{Quality: quality}
	err = jpeg.Encode(&buf, img, options)
	if err != nil {
		return nil, fmt.Errorf("failed to encode JPEG: %v", err)
	}

	return buf.Bytes(), nil
}

// SetQuality sets the JPEG encoding quality (0-100)
func (encoder *JpegEncoderState) SetQuality(quality int) error {
	if encoder == nil {
		return fmt.Errorf("nil JPEG encoder")
	}
	encoder.mu.Lock()
	defer encoder.mu.Unlock()
	if encoder.destroyed || encoder.closing {
		return fmt.Errorf("JPEG encoder is closing or has been destroyed")
	}
	if quality < 0 || quality > 100 {
		return fmt.Errorf("quality must be between 0 and 100, got %d", quality)
	}
	encoder.quality = quality
	return nil
}

// GetJpegImageInfo extracts basic information from JPEG data without full decoding
func GetJpegImageInfo(jpegData []byte) (width, height, channels int, err error) {
	if len(jpegData) == 0 {
		return 0, 0, 0, fmt.Errorf("empty JPEG data")
	}
	if cuda.ShouldUseCuda() && nvjpegNativeAvailable() {
		width, height, channels, err = getNativeJpegImageInfo(jpegData)
		if err == nil {
			return width, height, channels, nil
		}
	}

	reader := bytes.NewReader(jpegData)
	config, err := jpeg.DecodeConfig(reader)
	if err != nil {
		return 0, 0, 0, fmt.Errorf("failed to decode JPEG config: %v", err)
	}

	// Most JPEG images are RGB (3 channels) or Grayscale (1 channel)
	channels = 3
	if config.ColorModel != nil {
		// This is a simplified check - real nvJPEG would provide more detailed info
		channels = 3
	}

	return config.Width, config.Height, channels, nil
}

// Synchronize retries cleanup retained after a failed native decode
// synchronization. Successful DecodeJpeg calls already complete before return.
func (decoder *JpegDecoderState) Synchronize() error {
	if decoder == nil {
		return fmt.Errorf("nil JPEG decoder")
	}
	decoder.mu.Lock()
	defer decoder.mu.Unlock()
	if decoder.destroyed {
		return fmt.Errorf("JPEG decoder has been destroyed")
	}
	return decoder.synchronizeLocked()
}

func (decoder *JpegDecoderState) synchronizeLocked() error {
	if !decoder.native || len(decoder.pending) == 0 {
		return nil
	}
	if err := internal.CudaDefaultStreamSynchronizeOnDevice(decoder.deviceID); err != nil {
		return err
	}
	var errs []error
	remaining := decoder.pending[:0]
	for _, buffer := range decoder.pending {
		if err := buffer.Free(); err != nil {
			remaining = append(remaining, buffer)
			errs = append(errs, err)
		}
	}
	decoder.pending = remaining
	return errors.Join(errs...)
}

// Destroy cleans up decoder resources
func (decoder *JpegDecoderState) Destroy() error {
	if decoder == nil {
		return fmt.Errorf("nil JPEG decoder")
	}
	decoder.mu.Lock()
	defer decoder.mu.Unlock()
	if decoder.destroyed {
		return nil
	}
	if decoder.native {
		if err := decoder.synchronizeLocked(); err != nil {
			return err
		}
		destroyed := false
		err := internal.RunOnDevice(decoder.deviceID, func() error {
			if err := destroyNativeJpegDecoder(decoder); err != nil {
				return err
			}
			destroyed = true
			return nil
		})
		if destroyed {
			decoder.destroyed = true
		}
		return err
	}
	if decoder.handle != nil {
		if err := decoder.handle.Free(); err != nil {
			return err
		}
		decoder.handle = nil
	}
	if decoder.stream != nil {
		if err := decoder.stream.Free(); err != nil {
			return err
		}
		decoder.stream = nil
	}
	decoder.destroyed = true
	return nil
}

// Synchronize retries cleanup retained after a failed native encode
// synchronization. Successful EncodeJpeg calls already complete before return.
func (encoder *JpegEncoderState) Synchronize() error {
	if encoder == nil {
		return fmt.Errorf("nil JPEG encoder")
	}
	encoder.mu.Lock()
	defer encoder.mu.Unlock()
	if encoder.destroyed {
		return fmt.Errorf("JPEG encoder has been destroyed")
	}
	return encoder.synchronizeLocked()
}

func (encoder *JpegEncoderState) synchronizeLocked() error {
	if !encoder.native || len(encoder.retentions)+len(encoder.pending) == 0 {
		return nil
	}
	if err := internal.CudaDefaultStreamSynchronizeOnDevice(encoder.deviceID); err != nil {
		return err
	}
	for _, retention := range encoder.retentions {
		retention.Release()
	}
	encoder.retentions = nil
	var errs []error
	remaining := encoder.pending[:0]
	for _, buffer := range encoder.pending {
		if err := buffer.Free(); err != nil {
			remaining = append(remaining, buffer)
			errs = append(errs, err)
		}
	}
	encoder.pending = remaining
	return errors.Join(errs...)
}

// Destroy cleans up encoder resources
func (encoder *JpegEncoderState) Destroy() error {
	if encoder == nil {
		return fmt.Errorf("nil JPEG encoder")
	}
	encoder.mu.Lock()
	defer encoder.mu.Unlock()
	if encoder.destroyed {
		return nil
	}
	encoder.closing = true
	if encoder.native {
		if err := encoder.synchronizeLocked(); err != nil {
			return err
		}
		destroyed := false
		err := internal.RunOnDevice(encoder.deviceID, func() error {
			if err := destroyNativeJpegEncoder(encoder); err != nil {
				return err
			}
			destroyed = true
			return nil
		})
		if destroyed {
			encoder.destroyed = true
		}
		return err
	}
	if encoder.handle != nil {
		if err := encoder.handle.Free(); err != nil {
			return err
		}
		encoder.handle = nil
	}
	if encoder.stream != nil {
		if err := encoder.stream.Free(); err != nil {
			return err
		}
		encoder.stream = nil
	}
	encoder.destroyed = true
	return nil
}

// Convenience functions for quick operations

// DecodeJpegQuick provides a simple interface for JPEG decoding
func DecodeJpegQuick(jpegData []byte, outputFormat JpegFormat) (*memory.Memory, int, int, error) {
	decoder, err := CreateJpegDecoder(JpegBackendDefault)
	if err != nil {
		return nil, 0, 0, err
	}
	defer decoder.Destroy()

	params := JpegDecodeParams{
		OutputFormat: outputFormat,
		Backend:      JpegBackendDefault,
	}

	return decoder.DecodeJpeg(jpegData, params)
}

// EncodeJpegQuick provides a simple interface for JPEG encoding
func EncodeJpegQuick(imageData *memory.Memory, width, height int, inputFormat JpegFormat, quality int) ([]byte, error) {
	encoder, err := CreateJpegEncoder(JpegBackendDefault)
	if err != nil {
		return nil, err
	}
	defer encoder.Destroy()

	params := JpegEncodeParams{
		InputFormat: inputFormat,
		Quality:     quality,
	}

	return encoder.EncodeJpeg(imageData, width, height, params)
}

func resolveJpegCrop(bounds image.Rectangle, params JpegDecodeParams) image.Rectangle {
	if params.CropWidth <= 0 || params.CropHeight <= 0 {
		return bounds
	}
	minX := clampInt(bounds.Min.X+params.CropX, bounds.Min.X, bounds.Max.X)
	minY := clampInt(bounds.Min.Y+params.CropY, bounds.Min.Y, bounds.Max.Y)
	maxX := clampInt(minX+params.CropWidth, minX, bounds.Max.X)
	maxY := clampInt(minY+params.CropHeight, minY, bounds.Max.Y)
	return image.Rect(minX, minY, maxX, maxY)
}

func convertImageToJpegFormat(img image.Image, cropRect image.Rectangle, width, height int, format JpegFormat) []byte {
	channels := jpegChannelCount(format)
	output := make([]byte, width*height*channels)
	for y := range height {
		sourceY := cropRect.Min.Y + (y*cropRect.Dy())/height
		for x := range width {
			sourceX := cropRect.Min.X + (x*cropRect.Dx())/width
			r, g, b, _ := img.At(sourceX, sourceY).RGBA()
			r8 := byte(r >> 8)
			g8 := byte(g >> 8)
			b8 := byte(b >> 8)
			offset := (y*width + x) * channels
			switch format {
			case JpegFormatGrayscale:
				output[offset] = byte((299*uint16(r8) + 587*uint16(g8) + 114*uint16(b8)) / 1000)
			case JpegFormatBGR:
				output[offset], output[offset+1], output[offset+2] = b8, g8, r8
			case JpegFormatRGBI:
				output[offset], output[offset+1], output[offset+2], output[offset+3] = r8, g8, b8, 255
			case JpegFormatBGRI:
				output[offset], output[offset+1], output[offset+2], output[offset+3] = b8, g8, r8, 255
			default:
				output[offset], output[offset+1], output[offset+2] = r8, g8, b8
			}
		}
	}
	return output
}

func buildImageFromJpegBytes(data []byte, width, height int, format JpegFormat) (image.Image, error) {
	channels := jpegChannelCount(format)
	if len(data) < width*height*channels {
		return nil, fmt.Errorf("image buffer too small: need %d bytes, have %d", width*height*channels, len(data))
	}
	if format == JpegFormatGrayscale {
		img := image.NewGray(image.Rect(0, 0, width, height))
		copy(img.Pix, data[:width*height])
		return img, nil
	}
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := range height {
		for x := range width {
			source := (y*width + x) * channels
			var r, g, b byte
			switch format {
			case JpegFormatBGR:
				b, g, r = data[source], data[source+1], data[source+2]
			case JpegFormatRGBI:
				r, g, b = data[source], data[source+1], data[source+2]
			case JpegFormatBGRI:
				b, g, r = data[source], data[source+1], data[source+2]
			default:
				r, g, b = data[source], data[source+1], data[source+2]
			}
			img.SetRGBA(x, y, color.RGBA{R: r, G: g, B: b, A: 255})
		}
	}
	return img, nil
}

func jpegChannelCount(format JpegFormat) int {
	switch format {
	case JpegFormatGrayscale:
		return 1
	case JpegFormatRGBI, JpegFormatBGRI:
		return 4
	default:
		return 3
	}
}

func clampInt(value, minValue, maxValue int) int {
	if value < minValue {
		return minValue
	}
	if value > maxValue {
		return maxValue
	}
	return value
}

// Package libraries provides CUDA runtime library bindings for GoCUDA
// This implements nvJPEG2000 functionality for JPEG2000 encoding/decoding
package libraries

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sync"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/internal"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

// nvJPEG2000 - High-Performance JPEG2000 Encoder/Decoder Library

// Jpeg2000Format formats and configurations
type Jpeg2000Format int

const (
	Jpeg2000FormatRGB Jpeg2000Format = iota
	Jpeg2000FormatBGR
	Jpeg2000FormatRGBA
	Jpeg2000FormatBGRA
	Jpeg2000FormatGrayscale
	Jpeg2000FormatYUV420
	Jpeg2000FormatYUV422
	Jpeg2000FormatYUV444
)

// Jpeg2000Codec codec types
type Jpeg2000Codec int

const (
	Jpeg2000CodecJ2K Jpeg2000Codec = iota // Raw JPEG2000 codestream
	Jpeg2000CodecJP2                      // JPEG2000 with JP2 container
	Jpeg2000CodecJPT                      // JPEG2000 with JPT container
	Jpeg2000CodecJPX                      // JPEG2000 with JPX container
)

// Jpeg2000ProgressionOrder progression orders
type Jpeg2000ProgressionOrder int

const (
	Jpeg2000ProgressionLRCP Jpeg2000ProgressionOrder = iota // Layer-Resolution-Component-Position
	Jpeg2000ProgressionRLCP                                 // Resolution-Layer-Component-Position
	Jpeg2000ProgressionRPCL                                 // Resolution-Position-Component-Layer
	Jpeg2000ProgressionPCRL                                 // Position-Component-Resolution-Layer
	Jpeg2000ProgressionCPRL                                 // Component-Position-Resolution-Layer
)

// Jpeg2000DecoderState serializes decoder operations and destruction.
type Jpeg2000DecoderState struct {
	mu           sync.Mutex
	closing      bool
	destroyed    bool
	handle       *memory.Memory
	stream       *memory.Memory
	codec        Jpeg2000Codec
	nativeHandle uintptr
	nativeState  uintptr
	nativeStream uintptr
	nativeParams uintptr
	native       bool
	deviceID     int
	pending      []*memory.Memory
}

// Jpeg2000EncoderState serializes encoder operations, setters and destruction.
type Jpeg2000EncoderState struct {
	mu               sync.Mutex
	closing          bool
	destroyed        bool
	handle           *memory.Memory
	stream           *memory.Memory
	codec            Jpeg2000Codec
	compressionRatio float32
	numLayers        int
	numLevels        int
	nativeHandle     uintptr
	nativeState      uintptr
	nativeParams     uintptr
	native           bool
	deviceID         int
	retentions       []*memory.Retention
	pending          []*memory.Memory
}

var errNVJPEG2000Unsupported = errors.New("nvjpeg2000 native path unsupported for requested parameters")

// ErrNVJPEG2000NativeOperationUnsupported indicates that a native-only JPEG
// 2000 operation cannot run with the state or parameters supplied.
var ErrNVJPEG2000NativeOperationUnsupported = errors.New("nvjpeg2000 native operation unsupported")

// Jpeg2000DecodeParams decode parameters
type Jpeg2000DecodeParams struct {
	OutputFormat Jpeg2000Format
	Codec        Jpeg2000Codec
	DecodeLayer  int // Decode up to this layer (-1 for all)
	DecodeLevel  int // Decode up to this resolution level (-1 for all)
	CropX        int
	CropY        int
	CropWidth    int
	CropHeight   int
	ReduceFactor int // Reduce image by 2^reduce_factor
}

// Jpeg2000EnodeParams encode parameters
type Jpeg2000EnodeParams struct {
	InputFormat      Jpeg2000Format
	Codec            Jpeg2000Codec
	CompressionRatio float32
	Lossless         bool
	NumLayers        int
	NumLevels        int
	ProgressionOrder Jpeg2000ProgressionOrder
	CodeblockWidth   int
	CodeblockHeight  int
	PrecinctWidth    []int
	PrecinctHeight   []int
}

// Jpeg2000ImageInfo image information
type Jpeg2000ImageInfo struct {
	Width      int
	Height     int
	Components int
	BitDepth   int
	NumLayers  int // Default quality-layer count from the main codestream header.
	NumLevels  int // Default decomposition levels, or tile 0's value on native probing.
	Codec      Jpeg2000Codec
}

// CreateJpeg2000Decoder creates a new JPEG2000 decoder
func CreateJpeg2000Decoder(codec Jpeg2000Codec) (*Jpeg2000DecoderState, error) {
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}
	if cuda.ShouldUseCuda() && nvjpeg2000NativeAvailable() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		deviceID, err := internal.CurrentDevice()
		if err != nil {
			return nil, err
		}
		var decoder *Jpeg2000DecoderState
		var createErr error
		err = internal.RunOnDevice(deviceID, func() error {
			decoder, createErr = createNativeJpeg2000Decoder(codec)
			return nil
		})
		if err != nil {
			if decoder != nil {
				err = errors.Join(err, internal.RunOnDevice(deviceID, func() error { return destroyNativeJpeg2000Decoder(decoder) }))
			}
			return nil, err
		}
		if createErr == nil {
			decoder.deviceID = deviceID
			return decoder, nil
		}
	}
	return createDeterministicJpeg2000Decoder(codec)
}

// CreateNativeJpeg2000DecoderOnDevice creates a device-bound decoder without
// falling back to external tools.
func CreateNativeJpeg2000DecoderOnDevice(codec Jpeg2000Codec, deviceID int) (*Jpeg2000DecoderState, error) {
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}
	if !cuda.ShouldUseCuda() || !nvjpeg2000NativeAvailable() {
		return nil, streams.ErrNativeCUDAUnavailable
	}
	if deviceID < 0 || deviceID >= cuda.GetCudaDeviceCount() {
		return nil, fmt.Errorf("device ID %d out of range", deviceID)
	}
	var decoder *Jpeg2000DecoderState
	err := internal.RunOnDevice(deviceID, func() error {
		var createErr error
		decoder, createErr = createNativeJpeg2000Decoder(codec)
		return createErr
	})
	if err != nil {
		if decoder != nil {
			err = errors.Join(err, internal.RunOnDevice(deviceID, func() error { return destroyNativeJpeg2000Decoder(decoder) }))
		}
		return nil, err
	}
	decoder.deviceID = deviceID
	return decoder, nil
}

func createDeterministicJpeg2000Decoder(codec Jpeg2000Codec) (*Jpeg2000DecoderState, error) {
	if err := requireJpeg2000Tooling(); err != nil {
		return nil, err
	}

	decoder := &Jpeg2000DecoderState{
		codec: codec,
	}

	// Allocate decoder handle (simulated)
	var err error
	decoder.handle, err = memory.Alloc(4096) // JPEG2000 decoder needs more state memory
	if err != nil {
		return nil, fmt.Errorf("failed to allocate decoder handle: %v", err)
	}

	// Allocate stream memory
	decoder.stream, err = memory.Alloc(2048)
	if err != nil {
		decoder.handle.Free()
		return nil, fmt.Errorf("failed to allocate stream memory: %v", err)
	}

	return decoder, nil
}

// CreateJpeg2000Encoder creates a new JPEG2000 encoder
func CreateJpeg2000Encoder(codec Jpeg2000Codec) (*Jpeg2000EncoderState, error) {
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}
	if cuda.ShouldUseCuda() && nvjpeg2000NativeAvailable() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		deviceID, err := internal.CurrentDevice()
		if err != nil {
			return nil, err
		}
		var encoder *Jpeg2000EncoderState
		var createErr error
		err = internal.RunOnDevice(deviceID, func() error {
			encoder, createErr = createNativeJpeg2000Encoder(codec)
			return nil
		})
		if err != nil {
			if encoder != nil {
				err = errors.Join(err, internal.RunOnDevice(deviceID, func() error { return destroyNativeJpeg2000Encoder(encoder) }))
			}
			return nil, err
		}
		if createErr == nil {
			encoder.deviceID = deviceID
			return encoder, nil
		}
	}
	return createDeterministicJpeg2000Encoder(codec)
}

// CreateNativeJpeg2000EncoderOnDevice creates a device-bound encoder without
// falling back to external tools.
func CreateNativeJpeg2000EncoderOnDevice(codec Jpeg2000Codec, deviceID int) (*Jpeg2000EncoderState, error) {
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}
	if !cuda.ShouldUseCuda() || !nvjpeg2000NativeAvailable() {
		return nil, streams.ErrNativeCUDAUnavailable
	}
	if deviceID < 0 || deviceID >= cuda.GetCudaDeviceCount() {
		return nil, fmt.Errorf("device ID %d out of range", deviceID)
	}
	var encoder *Jpeg2000EncoderState
	err := internal.RunOnDevice(deviceID, func() error {
		var createErr error
		encoder, createErr = createNativeJpeg2000Encoder(codec)
		return createErr
	})
	if err != nil {
		if encoder != nil {
			err = errors.Join(err, internal.RunOnDevice(deviceID, func() error { return destroyNativeJpeg2000Encoder(encoder) }))
		}
		if errors.Is(err, errNVJPEG2000Unsupported) {
			return nil, fmt.Errorf("%w: codec %d: %w", ErrNVJPEG2000NativeOperationUnsupported, codec, err)
		}
		return nil, err
	}
	encoder.deviceID = deviceID
	return encoder, nil
}

func createDeterministicJpeg2000Encoder(codec Jpeg2000Codec) (*Jpeg2000EncoderState, error) {
	if err := requireJpeg2000Tooling(); err != nil {
		return nil, err
	}

	encoder := &Jpeg2000EncoderState{
		codec:            codec,
		compressionRatio: 10.0, // Default 10:1 compression
		numLayers:        1,    // Default single layer
		numLevels:        5,    // Default 5 decomposition levels
	}

	// Allocate encoder handle (simulated)
	var err error
	encoder.handle, err = memory.Alloc(4096) // JPEG2000 encoder needs more state memory
	if err != nil {
		return nil, fmt.Errorf("failed to allocate encoder handle: %v", err)
	}

	// Allocate stream memory
	encoder.stream, err = memory.Alloc(2048)
	if err != nil {
		encoder.handle.Free()
		return nil, fmt.Errorf("failed to allocate stream memory: %v", err)
	}

	return encoder, nil
}

// DecodeJpeg2000 decodes a JPEG2000 image from byte data
func (decoder *Jpeg2000DecoderState) DecodeJpeg2000(j2kData []byte, params Jpeg2000DecodeParams) (*memory.Memory, int, int, error) {
	output, width, height, _, err := decoder.DecodeJpeg2000WithBackend(j2kData, params)
	return output, width, height, err
}

// DecodeJpeg2000WithBackend reports the implementation used on success.
// Unsupported native requests can fall back to ffmpeg and ffprobe. On error
// the implementation mode is empty.
func (decoder *Jpeg2000DecoderState) DecodeJpeg2000WithBackend(j2kData []byte, params Jpeg2000DecodeParams) (*memory.Memory, int, int, LibraryImplementationMode, error) {
	return decoder.decodeJpeg2000(j2kData, params, false)
}

// DecodeJpeg2000Native decodes with nvJPEG2000 without external-tool fallback.
// Unsupported native requests return ErrNVJPEG2000NativeOperationUnsupported.
func (decoder *Jpeg2000DecoderState) DecodeJpeg2000Native(j2kData []byte, params Jpeg2000DecodeParams) (*memory.Memory, int, int, error) {
	output, width, height, _, err := decoder.decodeJpeg2000(j2kData, params, true)
	return output, width, height, err
}

func (decoder *Jpeg2000DecoderState) decodeJpeg2000(j2kData []byte, params Jpeg2000DecodeParams, nativeOnly bool) (*memory.Memory, int, int, LibraryImplementationMode, error) {
	if decoder == nil {
		return nil, 0, 0, "", fmt.Errorf("nil JPEG2000 decoder")
	}
	decoder.mu.Lock()
	defer decoder.mu.Unlock()
	if decoder.closing || decoder.destroyed {
		return nil, 0, 0, "", fmt.Errorf("JPEG2000 decoder is closed")
	}
	if nativeOnly && !decoder.native {
		return nil, 0, 0, "", fmt.Errorf("%w: decoder has no native backend", ErrNVJPEG2000NativeOperationUnsupported)
	}
	if nativeOnly {
		if params.DecodeLayer < -1 || params.DecodeLevel < -1 || params.ReduceFactor < 0 {
			return nil, 0, 0, "", fmt.Errorf("%w: invalid decode level, layer or reduction", ErrNVJPEG2000NativeOperationUnsupported)
		}
		if params.CropWidth < 0 || params.CropHeight < 0 ||
			(params.CropWidth == 0 && params.CropHeight == 0 && (params.CropX != 0 || params.CropY != 0)) {
			return nil, 0, 0, "", fmt.Errorf("%w: invalid crop", ErrNVJPEG2000NativeOperationUnsupported)
		}
	}
	if decoder.native {
		if err := decoder.synchronizeLocked(nil); err != nil {
			return nil, 0, 0, "", err
		}
		var output *memory.Memory
		var width, height int
		var err error
		runErr := internal.RunOnDevice(decoder.deviceID, func() error {
			output, width, height, err = decodeNativeJpeg2000(decoder, j2kData, params)
			return nil
		})
		if runErr != nil || err != nil {
			if syncErr := decoder.synchronizeLocked(nil); syncErr != nil {
				return nil, 0, 0, "", errors.Join(err, runErr, syncErr)
			}
		} else if syncErr := decoder.synchronizeLocked(output); syncErr != nil {
			return nil, 0, 0, "", syncErr
		}
		if runErr != nil {
			return nil, 0, 0, "", errors.Join(err, runErr)
		}
		if err == nil {
			return output, width, height, ImplementationModeNativeCUDA, nil
		}
		if !errors.Is(err, errNVJPEG2000Unsupported) {
			return nil, 0, 0, "", err
		}
		if nativeOnly {
			return nil, 0, 0, "", fmt.Errorf("%w: requested parameters", ErrNVJPEG2000NativeOperationUnsupported)
		}
	}
	output, width, height, err := decodeJpeg2000Deterministic(j2kData, params)
	if err != nil {
		return nil, 0, 0, "", err
	}
	return output, width, height, ImplementationModeExternalTool, nil
}

// Synchronize retries cleanup after a native decode synchronization or cleanup
// failure. Successful decoding has already synchronized before returning.
func (decoder *Jpeg2000DecoderState) Synchronize() error {
	if decoder == nil {
		return fmt.Errorf("nil JPEG2000 decoder")
	}
	decoder.mu.Lock()
	defer decoder.mu.Unlock()
	if decoder.destroyed {
		return fmt.Errorf("JPEG2000 decoder is closed")
	}
	return decoder.synchronizeLocked(nil)
}

func (decoder *Jpeg2000DecoderState) synchronizeLocked(keep *memory.Memory) error {
	if !decoder.native || len(decoder.pending) == 0 {
		return nil
	}
	if err := internal.CudaDefaultStreamSynchronizeOnDevice(decoder.deviceID); err != nil {
		return err
	}
	var errs []error
	remaining := decoder.pending[:0]
	for _, buffer := range decoder.pending {
		if buffer == keep {
			remaining = append(remaining, buffer)
		} else if err := buffer.Free(); err != nil {
			remaining = append(remaining, buffer)
			errs = append(errs, err)
		}
	}
	decoder.pending = remaining
	if len(errs) == 0 && keep != nil {
		decoder.pending = decoder.pending[:0]
	}
	return errors.Join(errs...)
}

func decodeJpeg2000Deterministic(j2kData []byte, params Jpeg2000DecodeParams) (*memory.Memory, int, int, error) {
	if len(j2kData) == 0 {
		return nil, 0, 0, fmt.Errorf("empty JPEG2000 data")
	}
	if params.ReduceFactor < 0 {
		return nil, 0, 0, fmt.Errorf("JPEG2000 reduce factor must be non-negative")
	}
	if params.CropX < 0 || params.CropY < 0 || params.CropWidth < 0 || params.CropHeight < 0 ||
		(params.CropWidth == 0) != (params.CropHeight == 0) ||
		(params.CropWidth == 0 && (params.CropX != 0 || params.CropY != 0)) {
		return nil, 0, 0, fmt.Errorf("invalid JPEG2000 crop")
	}

	info, err := parseJpeg2000Header(j2kData)
	if err != nil {
		return nil, 0, 0, fmt.Errorf("failed to parse JPEG2000 header: %v", err)
	}

	reducedWidth := info.Width
	reducedHeight := info.Height
	if reducedWidth <= 0 || reducedHeight <= 0 {
		return nil, 0, 0, fmt.Errorf("invalid JPEG2000 image dimensions")
	}

	for i := 0; i < params.ReduceFactor && (reducedWidth > 1 || reducedHeight > 1); i++ {
		reducedWidth = max(reducedWidth/2, 1)
		reducedHeight = max(reducedHeight/2, 1)
	}

	width, height := reducedWidth, reducedHeight
	if params.CropWidth > 0 && params.CropHeight > 0 {
		if params.CropX >= reducedWidth || params.CropY >= reducedHeight ||
			params.CropWidth > reducedWidth-params.CropX || params.CropHeight > reducedHeight-params.CropY {
			return nil, 0, 0, fmt.Errorf("JPEG2000 crop is outside image bounds")
		}
		width = params.CropWidth
		height = params.CropHeight
	}

	pixelFormat, err := jpeg2000PixelFormat(params.OutputFormat)
	if err != nil {
		return nil, 0, 0, err
	}
	expectedSize, err := jpeg2000RawImageSize(width, height, params.OutputFormat)
	if err != nil {
		return nil, 0, 0, err
	}
	rawData, err := runJpeg2000Decode(j2kData, reducedWidth, reducedHeight, pixelFormat, params)
	if err != nil {
		return nil, 0, 0, err
	}
	if len(rawData) != expectedSize {
		return nil, 0, 0, fmt.Errorf("JPEG2000 decoded %d bytes, expected %d", len(rawData), expectedSize)
	}
	outputMem, err := memory.Alloc(int64(len(rawData)))
	if err != nil {
		return nil, 0, 0, fmt.Errorf("failed to allocate output memory: %v", err)
	}
	if err := memory.CopyHostToDevice(outputMem, rawData); err != nil {
		outputMem.Free()
		return nil, 0, 0, err
	}

	return outputMem, width, height, nil
}

// DecodeJpeg2000Batch decodes multiple JPEG2000 images in batch
func (decoder *Jpeg2000DecoderState) DecodeJpeg2000Batch(j2kDataList [][]byte, params Jpeg2000DecodeParams) ([]*memory.Memory, []int, []int, error) {
	if len(j2kDataList) == 0 {
		return nil, nil, nil, fmt.Errorf("empty JPEG2000 data list")
	}

	outputs := make([]*memory.Memory, len(j2kDataList))
	widths := make([]int, len(j2kDataList))
	heights := make([]int, len(j2kDataList))

	for i, j2kData := range j2kDataList {
		output, width, height, err := decoder.DecodeJpeg2000(j2kData, params)
		if err != nil {
			// Clean up previously allocated memory
			for j := range i {
				if outputs[j] != nil {
					outputs[j].Free()
				}
			}
			return nil, nil, nil, fmt.Errorf("failed to decode JPEG2000 %d: %v", i, err)
		}
		outputs[i] = output
		widths[i] = width
		heights[i] = height
	}

	return outputs, widths, heights, nil
}

// EncodeJpeg2000 encodes image data to JPEG2000 format
func (encoder *Jpeg2000EncoderState) EncodeJpeg2000(imageData *memory.Memory, width, height int, params Jpeg2000EnodeParams) ([]byte, error) {
	encoded, _, err := encoder.EncodeJpeg2000WithBackend(imageData, width, height, params)
	return encoded, err
}

// EncodeJpeg2000WithBackend reports the implementation used on success.
// Unsupported native requests can fall back to ffmpeg. On error the
// implementation mode is empty.
func (encoder *Jpeg2000EncoderState) EncodeJpeg2000WithBackend(imageData *memory.Memory, width, height int, params Jpeg2000EnodeParams) ([]byte, LibraryImplementationMode, error) {
	return encoder.encodeJpeg2000(imageData, width, height, params, false)
}

// EncodeJpeg2000Native encodes with nvJPEG2000 without external-tool fallback.
// Unsupported native requests return ErrNVJPEG2000NativeOperationUnsupported.
func (encoder *Jpeg2000EncoderState) EncodeJpeg2000Native(imageData *memory.Memory, width, height int, params Jpeg2000EnodeParams) ([]byte, error) {
	encoded, _, err := encoder.encodeJpeg2000(imageData, width, height, params, true)
	return encoded, err
}

func (encoder *Jpeg2000EncoderState) encodeJpeg2000(imageData *memory.Memory, width, height int, params Jpeg2000EnodeParams, nativeOnly bool) ([]byte, LibraryImplementationMode, error) {
	if encoder == nil {
		return nil, "", fmt.Errorf("nil JPEG2000 encoder")
	}
	encoder.mu.Lock()
	defer encoder.mu.Unlock()
	if encoder.closing || encoder.destroyed {
		return nil, "", fmt.Errorf("JPEG2000 encoder is closed")
	}
	if nativeOnly && !encoder.native {
		return nil, "", fmt.Errorf("%w: encoder has no native backend", ErrNVJPEG2000NativeOperationUnsupported)
	}
	if nativeOnly {
		if err := validateNativeJpeg2000EncodeParams(width, height, params); err != nil {
			return nil, "", err
		}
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
		var encodeErr error
		runErr := internal.RunOnDevice(encoder.deviceID, func() error {
			encoded, encodeErr = encodeNativeJpeg2000(encoder, imageData, width, height, params)
			return nil
		})
		if syncErr := encoder.synchronizeLocked(); syncErr != nil {
			return nil, "", errors.Join(encodeErr, runErr, syncErr)
		}
		if runErr != nil {
			return nil, "", errors.Join(encodeErr, runErr)
		}
		if encodeErr == nil {
			return encoded, ImplementationModeNativeCUDA, nil
		}
		if !errors.Is(encodeErr, errNVJPEG2000Unsupported) {
			return nil, "", encodeErr
		}
		if nativeOnly {
			return nil, "", fmt.Errorf("%w: requested parameters", ErrNVJPEG2000NativeOperationUnsupported)
		}
	}
	encoded, err := encodeJpeg2000Deterministic(imageData, width, height, params)
	if err != nil {
		return nil, "", err
	}
	return encoded, ImplementationModeExternalTool, nil
}

func validateNativeJpeg2000EncodeParams(width, height int, params Jpeg2000EnodeParams) error {
	if params.ProgressionOrder < Jpeg2000ProgressionLRCP || params.ProgressionOrder > Jpeg2000ProgressionCPRL {
		return fmt.Errorf("%w: invalid progression order", ErrNVJPEG2000NativeOperationUnsupported)
	}
	blockWidth := params.CodeblockWidth
	if blockWidth == 0 {
		blockWidth = 32
	}
	if (blockWidth != 32 && blockWidth != 64) || (params.CodeblockHeight != 0 && params.CodeblockHeight != blockWidth) {
		return fmt.Errorf("%w: unsupported codeblock dimensions", ErrNVJPEG2000NativeOperationUnsupported)
	}
	if params.NumLayers < 0 || params.NumLevels < 0 {
		return fmt.Errorf("%w: negative layer or resolution count", ErrNVJPEG2000NativeOperationUnsupported)
	}
	if width > 0 && height > 0 {
		dimension := min(width, height)
		maxLevels := 0
		for dimension > 1 {
			dimension = dimension/2 + dimension%2
			maxLevels++
		}
		if params.NumLevels > maxLevels {
			return fmt.Errorf("%w: resolution count exceeds image dimensions", ErrNVJPEG2000NativeOperationUnsupported)
		}
	}
	return nil
}

func jpeg2000OutputSize(width, height, channels uint64) (int, int64, error) {
	maxInt := uint64(^uint(0) >> 1)
	if width == 0 || height == 0 || channels == 0 || width > maxInt/channels {
		return 0, 0, fmt.Errorf("invalid JPEG2000 output dimensions")
	}
	pitch := width * channels
	if height > (maxInt-255)/pitch {
		return 0, 0, fmt.Errorf("JPEG2000 output dimensions exceed supported allocation size")
	}
	return int(pitch), int64(pitch * height), nil
}

// Synchronize retries cleanup after a native encode synchronization or cleanup
// failure. Successful encoding has already synchronized before returning.
func (encoder *Jpeg2000EncoderState) Synchronize() error {
	if encoder == nil {
		return fmt.Errorf("nil JPEG2000 encoder")
	}
	encoder.mu.Lock()
	defer encoder.mu.Unlock()
	if encoder.destroyed {
		return fmt.Errorf("JPEG2000 encoder is closed")
	}
	return encoder.synchronizeLocked()
}

func (encoder *Jpeg2000EncoderState) synchronizeLocked() error {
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

func encodeJpeg2000Deterministic(imageData *memory.Memory, width, height int, params Jpeg2000EnodeParams) ([]byte, error) {
	if imageData == nil {
		return nil, fmt.Errorf("image data cannot be nil")
	}
	if width <= 0 || height <= 0 {
		return nil, fmt.Errorf("invalid image dimensions: %dx%d", width, height)
	}

	pixelFormat, err := jpeg2000PixelFormat(params.InputFormat)
	if err != nil {
		return nil, err
	}
	expectedSize, err := jpeg2000RawImageSize(width, height, params.InputFormat)
	if err != nil {
		return nil, err
	}
	if imageData.Size() < int64(expectedSize) {
		return nil, fmt.Errorf("JPEG2000 input buffer is too small: %d bytes, need %d", imageData.Size(), expectedSize)
	}
	hostData := make([]byte, expectedSize)
	if err := memory.CopyDeviceToHost(hostData, imageData); err != nil {
		return nil, err
	}
	return runJpeg2000Encode(hostData, width, height, pixelFormat, params)
}

// SetCompressionRatio sets the JPEG2000 compression ratio
func (encoder *Jpeg2000EncoderState) SetCompressionRatio(ratio float32) error {
	if encoder == nil {
		return fmt.Errorf("nil JPEG2000 encoder")
	}
	encoder.mu.Lock()
	defer encoder.mu.Unlock()
	if encoder.closing || encoder.destroyed {
		return fmt.Errorf("JPEG2000 encoder is closed")
	}
	if ratio <= 0 {
		return fmt.Errorf("compression ratio must be positive, got %f", ratio)
	}
	encoder.compressionRatio = ratio
	return nil
}

// SetNumLayers sets the number of quality layers
func (encoder *Jpeg2000EncoderState) SetNumLayers(layers int) error {
	if encoder == nil {
		return fmt.Errorf("nil JPEG2000 encoder")
	}
	encoder.mu.Lock()
	defer encoder.mu.Unlock()
	if encoder.closing || encoder.destroyed {
		return fmt.Errorf("JPEG2000 encoder is closed")
	}
	if layers <= 0 {
		return fmt.Errorf("number of layers must be positive, got %d", layers)
	}
	encoder.numLayers = layers
	return nil
}

// SetNumLevels sets the number of wavelet decomposition levels
func (encoder *Jpeg2000EncoderState) SetNumLevels(levels int) error {
	if encoder == nil {
		return fmt.Errorf("nil JPEG2000 encoder")
	}
	encoder.mu.Lock()
	defer encoder.mu.Unlock()
	if encoder.closing || encoder.destroyed {
		return fmt.Errorf("JPEG2000 encoder is closed")
	}
	if levels < 0 || levels > 10 {
		return fmt.Errorf("number of levels must be between 0 and 10, got %d", levels)
	}
	encoder.numLevels = levels
	return nil
}

// GetJpeg2000ImageInfo extracts detailed information from JPEG2000 data
func GetJpeg2000ImageInfo(j2kData []byte) (*Jpeg2000ImageInfo, error) {
	info, _, err := GetJpeg2000ImageInfoWithBackend(j2kData)
	return info, err
}

// GetNativeJpeg2000ImageInfoOnDevice probes a JPEG2000 image with nvJPEG2000
// on deviceID without falling back to external tools.
func GetNativeJpeg2000ImageInfoOnDevice(j2kData []byte, deviceID int) (*Jpeg2000ImageInfo, error) {
	if len(j2kData) == 0 {
		return nil, fmt.Errorf("empty JPEG2000 data")
	}
	if err := ensureCudaReady(); err != nil {
		return nil, err
	}
	if !cuda.ShouldUseCuda() || !nvjpeg2000NativeAvailable() {
		return nil, streams.ErrNativeCUDAUnavailable
	}
	if deviceID < 0 || deviceID >= cuda.GetCudaDeviceCount() {
		return nil, fmt.Errorf("device ID %d out of range", deviceID)
	}
	var info *Jpeg2000ImageInfo
	err := internal.RunOnDevice(deviceID, func() error {
		var probeErr error
		info, probeErr = getNativeJpeg2000ImageInfo(j2kData)
		return probeErr
	})
	if err != nil {
		return nil, err
	}
	return info, nil
}

// GetJpeg2000ImageInfoWithBackend reports the implementation used on success.
// Native probing errors may fall back to ffprobe. On error the mode is empty.
func GetJpeg2000ImageInfoWithBackend(j2kData []byte) (*Jpeg2000ImageInfo, LibraryImplementationMode, error) {
	if len(j2kData) == 0 {
		return nil, "", fmt.Errorf("empty JPEG2000 data")
	}
	if cuda.ShouldUseCuda() && nvjpeg2000NativeAvailable() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		deviceID, err := internal.CurrentDevice()
		if err != nil {
			return nil, "", err
		}
		var info *Jpeg2000ImageInfo
		var probeErr error
		runErr := internal.RunOnDevice(deviceID, func() error {
			info, probeErr = getNativeJpeg2000ImageInfo(j2kData)
			return nil
		})
		if runErr != nil {
			return nil, "", errors.Join(probeErr, runErr)
		}
		if probeErr == nil {
			return info, ImplementationModeNativeCUDA, nil
		}
	}

	info, err := parseJpeg2000Header(j2kData)
	if err != nil {
		return nil, "", err
	}
	return info, ImplementationModeExternalTool, nil
}

// parseJpeg2000Header is a helper function to parse JPEG2000 headers
func parseJpeg2000Header(j2kData []byte) (*Jpeg2000ImageInfo, error) {
	if len(j2kData) < 12 {
		return nil, fmt.Errorf("invalid JPEG2000 data: too short")
	}
	if err := requireJpeg2000Tooling(); err != nil {
		return nil, err
	}
	return runJpeg2000Probe(j2kData)
}

type jpeg2000ProbeResponse struct {
	Streams []struct {
		Width  int `json:"width"`
		Height int `json:"height"`
	} `json:"streams"`
}

func requireJpeg2000Tooling() error {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		return fmt.Errorf("ffmpeg is required for nvJPEG2000 operations: %w", err)
	}
	if _, err := exec.LookPath("ffprobe"); err != nil {
		return fmt.Errorf("ffprobe is required for nvJPEG2000 operations: %w", err)
	}
	return nil
}

func runJpeg2000Probe(j2kData []byte) (*Jpeg2000ImageInfo, error) {
	header, err := jpeg2000MainHeader(j2kData)
	if err != nil {
		return nil, err
	}
	inputPath, cleanup, err := writeJpeg2000TempFile(j2kData, codecExtensionFromBytes(j2kData))
	if err != nil {
		return nil, err
	}
	defer cleanup()
	cmd := exec.Command("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", inputPath)
	output, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("ffprobe failed: %w", err)
	}
	var response jpeg2000ProbeResponse
	if err := json.Unmarshal(output, &response); err != nil {
		return nil, err
	}
	if len(response.Streams) == 0 {
		return nil, fmt.Errorf("ffprobe returned no video streams")
	}
	stream := response.Streams[0]
	return &Jpeg2000ImageInfo{
		Width:      stream.Width,
		Height:     stream.Height,
		Components: header.components,
		BitDepth:   header.bitDepth,
		NumLayers:  header.layers,
		NumLevels:  header.levels,
		Codec:      codecFromBytes(j2kData),
	}, nil
}

type jpeg2000HeaderInfo struct {
	components int
	bitDepth   int
	layers     int
	levels     int
}

func jpeg2000MainHeader(data []byte) (jpeg2000HeaderInfo, error) {
	var header jpeg2000HeaderInfo
	if len(data) >= 12 && string(data[4:8]) == "jP  " {
		var codestream []byte
		for offset := 0; offset < len(data); {
			remaining := data[offset:]
			if len(remaining) < 8 {
				return header, fmt.Errorf("truncated JPEG2000 box")
			}
			length := uint64(binary.BigEndian.Uint32(remaining))
			headerSize := 8
			switch length {
			case 0:
				length = uint64(len(remaining))
			case 1:
				if len(remaining) < 16 {
					return header, fmt.Errorf("truncated JPEG2000 extended box")
				}
				length = binary.BigEndian.Uint64(remaining[8:16])
				headerSize = 16
			}
			if length < uint64(headerSize) || length > uint64(len(remaining)) {
				return header, fmt.Errorf("invalid JPEG2000 box length")
			}
			if string(remaining[4:8]) == "jp2c" {
				codestream = remaining[headerSize:int(length)]
				break
			}
			offset += int(length)
		}
		if codestream == nil {
			return header, fmt.Errorf("JPEG2000 codestream box not found")
		}
		data = codestream
	}
	if len(data) < 2 || data[0] != 0xff || data[1] != 0x4f {
		return header, fmt.Errorf("invalid JPEG2000 codestream start")
	}
	for offset := 2; offset < len(data); {
		if data[offset] != 0xff {
			return header, fmt.Errorf("invalid JPEG2000 main header marker")
		}
		for offset < len(data) && data[offset] == 0xff {
			offset++
		}
		if offset >= len(data) {
			break
		}
		marker := data[offset]
		offset++
		if marker == 0x90 || marker == 0xd9 {
			break
		}
		if marker == 0x01 {
			continue
		}
		if len(data)-offset < 2 {
			return header, fmt.Errorf("truncated JPEG2000 marker length")
		}
		length := int(binary.BigEndian.Uint16(data[offset : offset+2]))
		if length < 2 || length > len(data)-offset {
			return header, fmt.Errorf("invalid JPEG2000 marker length")
		}
		if marker == 0x51 {
			if length < 41 {
				return header, fmt.Errorf("truncated JPEG2000 image and tile size")
			}
			header.components = int(binary.BigEndian.Uint16(data[offset+36 : offset+38]))
			if header.components == 0 || length < 38+3*header.components {
				return header, fmt.Errorf("invalid JPEG2000 component count")
			}
			header.bitDepth = int(data[offset+38]&0x7f) + 1
		}
		if marker == 0x52 {
			if length < 12 {
				return header, fmt.Errorf("truncated JPEG2000 coding style")
			}
			header.layers = int(binary.BigEndian.Uint16(data[offset+4 : offset+6]))
			if header.layers == 0 || header.components == 0 {
				return header, fmt.Errorf("invalid JPEG2000 quality-layer or component count")
			}
			header.levels = int(data[offset+7])
			return header, nil
		}
		offset += length
	}
	return header, fmt.Errorf("JPEG2000 coding style not found in main header")
}

func runJpeg2000Decode(j2kData []byte, width, height int, pixelFormat string, params Jpeg2000DecodeParams) ([]byte, error) {
	inputPath, cleanup, err := writeJpeg2000TempFile(j2kData, codecExtensionFromBytes(j2kData))
	if err != nil {
		return nil, err
	}
	defer cleanup()
	args := []string{"-v", "error", "-i", inputPath}
	filter := jpeg2000Filter(params, width, height)
	if filter != "" {
		args = append(args, "-vf", filter)
	}
	args = append(args, "-frames:v", "1", "-pix_fmt", pixelFormat, "-f", "rawvideo", "pipe:1")
	cmd := exec.Command("ffmpeg", args...)
	var stdout bytes.Buffer
	var stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("ffmpeg decode failed: %s: %w", stderr.String(), err)
	}
	return stdout.Bytes(), nil
}

func runJpeg2000Encode(rawData []byte, width, height int, pixelFormat string, params Jpeg2000EnodeParams) ([]byte, error) {
	inputFile, err := os.CreateTemp("", "gocuda-j2k-input-*.raw")
	if err != nil {
		return nil, err
	}
	inputPath := inputFile.Name()
	defer os.Remove(inputPath)
	defer inputFile.Close()
	if _, err := inputFile.Write(rawData); err != nil {
		return nil, err
	}
	outputFile, err := os.CreateTemp("", "gocuda-j2k-output-*"+codecExtension(params.Codec))
	if err != nil {
		return nil, err
	}
	outputPath := outputFile.Name()
	outputFile.Close()
	defer os.Remove(outputPath)
	args := []string{"-v", "error", "-y", "-f", "rawvideo", "-pixel_format", pixelFormat, "-video_size", fmt.Sprintf("%dx%d", width, height), "-i", inputPath, "-frames:v", "1", "-c:v", "jpeg2000"}
	if params.Lossless {
		args = append(args, "-pred", "1")
	}
	if params.CompressionRatio > 0 {
		args = append(args, "-q:v", fmt.Sprintf("%.2f", params.CompressionRatio))
	}
	args = append(args, outputPath)
	cmd := exec.Command("ffmpeg", args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("ffmpeg encode failed: %s: %w", stderr.String(), err)
	}
	return os.ReadFile(outputPath)
}

func writeJpeg2000TempFile(data []byte, extension string) (string, func(), error) {
	file, err := os.CreateTemp("", "gocuda-j2k-*"+extension)
	if err != nil {
		return "", nil, err
	}
	if _, err := file.Write(data); err != nil {
		file.Close()
		os.Remove(file.Name())
		return "", nil, err
	}
	if err := file.Close(); err != nil {
		os.Remove(file.Name())
		return "", nil, err
	}
	return file.Name(), func() { _ = os.Remove(file.Name()) }, nil
}

func jpeg2000Filter(params Jpeg2000DecodeParams, width, height int) string {
	filters := make([]string, 0, 2)
	if params.ReduceFactor > 0 {
		filters = append(filters, fmt.Sprintf("scale=%d:%d", width, height))
	}
	if params.CropWidth > 0 && params.CropHeight > 0 {
		filters = append(filters, fmt.Sprintf("crop=%d:%d:%d:%d:exact=1", params.CropWidth, params.CropHeight, params.CropX, params.CropY))
	}
	if len(filters) == 0 {
		return ""
	}
	return filepath.ToSlash(filters[0] + func() string {
		if len(filters) == 1 {
			return ""
		}
		return "," + filters[1]
	}())
}

func jpeg2000PixelFormat(format Jpeg2000Format) (string, error) {
	switch format {
	case Jpeg2000FormatRGB:
		return "rgb24", nil
	case Jpeg2000FormatBGR:
		return "bgr24", nil
	case Jpeg2000FormatRGBA:
		return "rgba", nil
	case Jpeg2000FormatBGRA:
		return "bgra", nil
	case Jpeg2000FormatGrayscale:
		return "gray", nil
	case Jpeg2000FormatYUV420:
		return "yuv420p", nil
	case Jpeg2000FormatYUV422:
		return "yuv422p", nil
	case Jpeg2000FormatYUV444:
		return "yuv444p", nil
	default:
		return "", fmt.Errorf("unsupported JPEG2000 format: %d", format)
	}
}

func jpeg2000RawImageSize(width, height int, format Jpeg2000Format) (int, error) {
	if width <= 0 || height <= 0 {
		return 0, fmt.Errorf("invalid JPEG2000 image dimensions: %dx%d", width, height)
	}
	limit := uint64(^uint(0)>>1) - 255
	w, h := uint64(width), uint64(height)
	if w > limit/h {
		return 0, fmt.Errorf("JPEG2000 image dimensions exceed supported allocation size")
	}
	pixels := w * h
	var size uint64
	switch format {
	case Jpeg2000FormatGrayscale:
		size = pixels
	case Jpeg2000FormatRGB, Jpeg2000FormatBGR:
		if pixels > limit/3 {
			return 0, fmt.Errorf("JPEG2000 image dimensions exceed supported allocation size")
		}
		size = pixels * 3
	case Jpeg2000FormatRGBA, Jpeg2000FormatBGRA:
		if pixels > limit/4 {
			return 0, fmt.Errorf("JPEG2000 image dimensions exceed supported allocation size")
		}
		size = pixels * 4
	case Jpeg2000FormatYUV420:
		chroma := (w/2 + w%2) * (h/2 + h%2)
		if chroma > (limit-pixels)/2 {
			return 0, fmt.Errorf("JPEG2000 image dimensions exceed supported allocation size")
		}
		size = pixels + 2*chroma
	case Jpeg2000FormatYUV422:
		chroma := (w/2 + w%2) * h
		if chroma > (limit-pixels)/2 {
			return 0, fmt.Errorf("JPEG2000 image dimensions exceed supported allocation size")
		}
		size = pixels + 2*chroma
	case Jpeg2000FormatYUV444:
		if pixels > limit/3 {
			return 0, fmt.Errorf("JPEG2000 image dimensions exceed supported allocation size")
		}
		size = pixels * 3
	default:
		return 0, fmt.Errorf("unsupported JPEG2000 format: %d", format)
	}
	return int(size), nil
}

func codecFromBytes(j2kData []byte) Jpeg2000Codec {
	if len(j2kData) >= 12 && string(j2kData[4:8]) == "jP  " {
		return Jpeg2000CodecJP2
	}
	return Jpeg2000CodecJ2K
}

func codecExtension(codec Jpeg2000Codec) string {
	switch codec {
	case Jpeg2000CodecJP2:
		return ".jp2"
	case Jpeg2000CodecJPT:
		return ".jpt"
	case Jpeg2000CodecJPX:
		return ".jpx"
	default:
		return ".j2k"
	}
}

func codecExtensionFromBytes(j2kData []byte) string {
	return codecExtension(codecFromBytes(j2kData))
}

// Destroy cleans up decoder resources
func (decoder *Jpeg2000DecoderState) Destroy() error {
	if decoder == nil {
		return fmt.Errorf("nil JPEG2000 decoder")
	}
	decoder.mu.Lock()
	defer decoder.mu.Unlock()
	if decoder.destroyed {
		return nil
	}
	decoder.closing = true
	if decoder.native {
		if err := decoder.synchronizeLocked(nil); err != nil {
			return err
		}
		var destroyed bool
		err := internal.RunOnDevice(decoder.deviceID, func() error {
			if err := destroyNativeJpeg2000Decoder(decoder); err != nil {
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

// Destroy cleans up encoder resources
func (encoder *Jpeg2000EncoderState) Destroy() error {
	if encoder == nil {
		return fmt.Errorf("nil JPEG2000 encoder")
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
		var destroyed bool
		err := internal.RunOnDevice(encoder.deviceID, func() error {
			if err := destroyNativeJpeg2000Encoder(encoder); err != nil {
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

// DecodeJpeg2000Quick provides a simple interface for JPEG2000 decoding
func DecodeJpeg2000Quick(j2kData []byte, outputFormat Jpeg2000Format) (*memory.Memory, int, int, error) {
	decoder, err := CreateJpeg2000Decoder(Jpeg2000CodecJ2K)
	if err != nil {
		return nil, 0, 0, err
	}
	defer decoder.Destroy()

	params := Jpeg2000DecodeParams{
		OutputFormat: outputFormat,
		Codec:        Jpeg2000CodecJ2K,
		DecodeLayer:  -1, // All layers
		DecodeLevel:  -1, // All levels
	}

	return decoder.DecodeJpeg2000(j2kData, params)
}

// EncodeJpeg2000Quick provides a simple interface for JPEG2000 encoding
func EncodeJpeg2000Quick(imageData *memory.Memory, width, height int, inputFormat Jpeg2000Format, compressionRatio float32) ([]byte, error) {
	encoder, err := CreateJpeg2000Encoder(Jpeg2000CodecJ2K)
	if err != nil {
		return nil, err
	}
	defer encoder.Destroy()

	params := Jpeg2000EnodeParams{
		InputFormat:      inputFormat,
		Codec:            Jpeg2000CodecJ2K,
		CompressionRatio: compressionRatio,
		Lossless:         false,
		NumLayers:        1,
		NumLevels:        5,
		ProgressionOrder: Jpeg2000ProgressionLRCP,
		CodeblockWidth:   64,
		CodeblockHeight:  64,
	}

	return encoder.EncodeJpeg2000(imageData, width, height, params)
}

// EncodeJpeg2000Lossless provides lossless JPEG2000 encoding
func EncodeJpeg2000Lossless(imageData *memory.Memory, width, height int, inputFormat Jpeg2000Format) ([]byte, error) {
	encoder, err := CreateJpeg2000Encoder(Jpeg2000CodecJ2K)
	if err != nil {
		return nil, err
	}
	defer encoder.Destroy()

	params := Jpeg2000EnodeParams{
		InputFormat:      inputFormat,
		Codec:            Jpeg2000CodecJ2K,
		CompressionRatio: 1.0, // Lossless
		Lossless:         true,
		NumLayers:        1,
		NumLevels:        5,
		ProgressionOrder: Jpeg2000ProgressionLRCP,
		CodeblockWidth:   64,
		CodeblockHeight:  64,
	}

	return encoder.EncodeJpeg2000(imageData, width, height, params)
}

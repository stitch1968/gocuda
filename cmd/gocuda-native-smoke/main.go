package main

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"math"
	"os"
	"unsafe"

	cuda "github.com/stitch1968/gocuda"
	"github.com/stitch1968/gocuda/libraries"
	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

func main() {
	if err := cuda.Initialize(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if !cuda.ShouldUseCuda() {
		fmt.Fprintln(os.Stderr, "native smoke requires CUDA runtime mode")
		os.Exit(1)
	}

	if err := smokeCuFFT(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if err := smokeCuRAND(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if err := smokeCuSPARSE(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if err := smokeCuSOLVER(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if err := smokeCuBLAS(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if err := smokeCuDNN(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if err := smokeCuDSS(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if err := smokeCuTensor(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if err := smokeNVJPEG(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if err := smokeNVJPEG2000(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}
	if err := smokeNativeAlgorithms(); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(1)
	}

	fmt.Println("GoCUDA native smoke passed")
}

func smokeNVJPEG2000() (err error) {
	defer func() {
		if err != nil {
			err = fmt.Errorf("nvJPEG2000 smoke: %w", err)
		}
	}()
	const width, height = 8, 8
	pixels := make([]byte, width*height*3)
	for i := range pixels {
		pixels[i] = byte(i * 37)
	}
	input, err := memory.Alloc(int64(len(pixels)))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, input.Free()) }()
	if err := memory.CopyHostToDevice(input, pixels); err != nil {
		return err
	}
	encoder, err := libraries.CreateJpeg2000Encoder(libraries.Jpeg2000CodecJ2K)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, encoder.Destroy()) }()
	encoded, backend, err := encoder.EncodeJpeg2000WithBackend(input, width, height, libraries.Jpeg2000EnodeParams{
		InputFormat: libraries.Jpeg2000FormatRGB, Codec: libraries.Jpeg2000CodecJ2K, Lossless: true, NumLevels: 1,
	})
	if err != nil {
		return err
	}
	if backend != libraries.ImplementationModeNativeCUDA || len(encoded) == 0 {
		return fmt.Errorf("encode backend = %q, bytes = %d, want native CUDA", backend, len(encoded))
	}
	decoder, err := libraries.CreateJpeg2000Decoder(libraries.Jpeg2000CodecJ2K)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, decoder.Destroy()) }()
	output, gotWidth, gotHeight, backend, err := decoder.DecodeJpeg2000WithBackend(encoded, libraries.Jpeg2000DecodeParams{
		OutputFormat: libraries.Jpeg2000FormatRGB, CropX: 2, CropY: 3, CropWidth: 3, CropHeight: 2,
	})
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, output.Free()) }()
	if backend != libraries.ImplementationModeNativeCUDA || gotWidth != 3 || gotHeight != 2 {
		return fmt.Errorf("crop = %dx%d using %q, want 3x2 using native CUDA", gotWidth, gotHeight, backend)
	}
	result := make([]byte, gotWidth*gotHeight*3)
	if err := memory.CopyDeviceToHost(result, output); err != nil {
		return err
	}
	for row := 0; row < gotHeight; row++ {
		want := pixels[((row+3)*width+2)*3 : ((row+3)*width+5)*3]
		if !bytes.Equal(result[row*gotWidth*3:(row+1)*gotWidth*3], want) {
			return fmt.Errorf("lossless crop row %d differs from input", row)
		}
	}
	return nil
}

func smokeNVJPEG() (err error) {
	defer func() {
		if err != nil {
			err = fmt.Errorf("nvJPEG smoke: %w", err)
		}
	}()
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			img.SetRGBA(x, y, color.RGBA{R: 200, G: 100, B: 50, A: 255})
		}
	}
	var encoded bytes.Buffer
	if err := jpeg.Encode(&encoded, img, &jpeg.Options{Quality: 100}); err != nil {
		return err
	}
	decoder, err := libraries.CreateJpegDecoder(libraries.JpegBackendDefault)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, decoder.Destroy()) }()
	output, width, height, backend, err := decoder.DecodeJpegWithBackend(encoded.Bytes(), libraries.JpegDecodeParams{OutputFormat: libraries.JpegFormatRGB})
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, output.Free()) }()
	if backend != libraries.ImplementationModeNativeCUDA || width != 8 || height != 8 {
		return fmt.Errorf("decode = %dx%d using %q, want 8x8 using native CUDA", width, height, backend)
	}
	pixels := make([]byte, width*height*3)
	if err := memory.CopyDeviceToHost(pixels, output); err != nil {
		return err
	}
	for i, pixel := range pixels {
		want := []int{200, 100, 50}[i%3]
		if delta := int(pixel) - want; delta < -3 || delta > 3 {
			return fmt.Errorf("decoded channel %d = %d, want approximately %d", i, pixel, want)
		}
	}
	encoder, err := libraries.CreateJpegEncoder(libraries.JpegBackendDefault)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, encoder.Destroy()) }()
	reencoded, err := encoder.EncodeJpegNative(output, width, height, libraries.JpegEncodeParams{InputFormat: libraries.JpegFormatRGB, Quality: 100})
	if err != nil {
		return err
	}
	roundTrip, err := jpeg.Decode(bytes.NewReader(reencoded))
	if err != nil {
		return err
	}
	if roundTrip.Bounds().Dx() != width || roundTrip.Bounds().Dy() != height {
		return fmt.Errorf("encoded dimensions = %v, want %dx%d", roundTrip.Bounds(), width, height)
	}
	r, g, b, _ := roundTrip.At(0, 0).RGBA()
	for i, component := range []uint32{r >> 8, g >> 8, b >> 8} {
		want := []int{200, 100, 50}[i]
		if delta := int(component) - want; delta < -5 || delta > 5 {
			return fmt.Errorf("encoded channel %d = %d, want approximately %d", i, component, want)
		}
	}
	return nil
}

func smokeCuBLAS() (err error) {
	defer func() {
		if err != nil {
			err = fmt.Errorf("cuBLAS smoke: %w", err)
		}
	}()
	a, err := memory.AllocDeviceOnlyOnDevice(24, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, a.Free()) }()
	b, err := memory.AllocDeviceOnlyOnDevice(24, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, b.Free()) }()
	output, err := memory.AllocDeviceOnlyOnDevice(16, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, output.Free()) }()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, stream.Close()) }()
	blas, err := libraries.NewNativeBLAS(stream)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, blas.Close()) }()
	if err := copyFloat32ToDevice(a, []float32{1, 2, 3, 4, 5, 6}); err != nil {
		return err
	}
	if err := copyFloat32ToDevice(b, []float32{7, 8, 9, 10, 11, 12}); err != nil {
		return err
	}
	if err := copyFloat32ToDevice(output, []float32{1, 1, 1, 1}); err != nil {
		return err
	}
	if err := blas.SGEMM(a, b, output, 2, 2, 3, 2, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	result, err := copyFloat32FromDevice(output, 4)
	if err != nil {
		return err
	}
	for i, want := range []float32{119, 131, 281, 311} {
		if result[i] != want {
			return fmt.Errorf("SGEMM[%d] = %v, want %v", i, result[i], want)
		}
	}
	return nil
}

func smokeCuDNN() (err error) {
	defer func() {
		if err != nil {
			err = fmt.Errorf("cuDNN smoke: %w", err)
		}
	}()
	input, err := memory.AllocDeviceOnlyOnDevice(16, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, input.Free()) }()
	output, err := memory.AllocDeviceOnlyOnDevice(16, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, output.Free()) }()
	tensor, err := libraries.CreateTensorDescriptor()
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, tensor.DestroyTensorDescriptor()) }()
	if err := tensor.SetTensor4dDescriptor(libraries.DNNTensorNCHW, libraries.DNNDataFloat, 1, 1, 1, 4); err != nil {
		return err
	}
	activation, err := libraries.CreateActivationDescriptor()
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, activation.DestroyActivationDescriptor()) }()
	if err := activation.SetActivationDescriptor(libraries.DNNActivationRelu, libraries.DNNPropagateNaN, 0); err != nil {
		return err
	}
	handle, err := libraries.CreateNativeDNNHandleOnDevice(0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, handle.DestroyHandle()) }()
	if err := copyFloat32ToDevice(input, []float32{-2, 1, -3, 4}); err != nil {
		return err
	}
	if err := handle.ActivationForward(activation, 1, tensor, input, 0, tensor, output); err != nil {
		return err
	}
	result, err := copyFloat32FromDevice(output, 4)
	if err != nil {
		return err
	}
	for i, want := range []float32{0, 1, 0, 4} {
		if result[i] != want {
			return fmt.Errorf("ReLU[%d] = %v, want %v", i, result[i], want)
		}
	}
	return nil
}

func smokeCuSOLVER() (err error) {
	defer func() {
		if err != nil {
			err = fmt.Errorf("cuSOLVER smoke: %w", err)
		}
	}()
	matrix, err := memory.AllocDeviceOnlyOnDevice(16, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, matrix.Free()) }()
	ctx, err := libraries.CreateNativeSolverContextOnDevice(0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, ctx.DestroyContext()) }()
	if err := copyFloat32ToDevice(matrix, []float32{4, 2, 2, 5}); err != nil {
		return err
	}
	if err := ctx.CholeskyFactorization(matrix, 2); err != nil {
		return err
	}
	result, err := copyFloat32FromDevice(matrix, 4)
	if err != nil {
		return err
	}
	for _, entry := range []struct {
		index int
		want  float32
	}{{0, 2}, {2, 1}, {3, 2}} {
		got := result[entry.index]
		if math.IsNaN(float64(got)) || math.Abs(float64(got-entry.want)) > 1e-6 {
			return fmt.Errorf("Cholesky factor[%d] = %v, want %v", entry.index, got, entry.want)
		}
	}
	return nil
}

func smokeCuDSS() (err error) {
	defer func() {
		if err != nil {
			err = fmt.Errorf("cuDSS smoke: %w", err)
		}
	}()
	buffers := make([]*memory.Memory, 6)
	defer func() {
		for i := len(buffers) - 1; i >= 0; i-- {
			if buffers[i] != nil {
				err = errors.Join(err, buffers[i].Free())
			}
		}
	}()
	for i, size := range []int64{12, 8, 16, 16, 16, 16} {
		buffers[i], err = memory.AllocDeviceOnlyOnDevice(size, 0)
		if err != nil {
			return err
		}
	}
	rows, columns, values, source, rhs, output := buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5]
	rowData, columnData := []int32{0, 1, 2}, []int32{0, 1}
	valueData, rhsData := []float64{2, 4}, []float64{6, 8}
	for _, entry := range []struct {
		dst  *memory.Memory
		data []byte
	}{
		{rows, unsafe.Slice((*byte)(unsafe.Pointer(&rowData[0])), len(rowData)*4)},
		{columns, unsafe.Slice((*byte)(unsafe.Pointer(&columnData[0])), len(columnData)*4)},
		{values, unsafe.Slice((*byte)(unsafe.Pointer(&valueData[0])), len(valueData)*8)},
		{source, unsafe.Slice((*byte)(unsafe.Pointer(&rhsData[0])), len(rhsData)*8)},
	} {
		if err := memory.CopyHostToDevice(entry.dst, entry.data); err != nil {
			return err
		}
	}
	matrix, err := libraries.CreateDSSMatrix(2, 2, rows, columns, values, libraries.DSSMatrixFormatCSR, false)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, matrix.Destroy()) }()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, stream.Close()) }()
	handle, err := libraries.CreateNativeDSSHandleOnDevice(libraries.DSSConfig{
		MatrixFormat: libraries.DSSMatrixFormatCSR, SkipDeterminant: true,
	}, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, handle.Destroy()) }()
	if err := handle.Analyze(matrix); err != nil {
		return err
	}
	if err := handle.Factor(matrix); err != nil {
		return err
	}
	if err := stream.CopyAsync(rhs, source, 16); err != nil {
		return err
	}
	if err := handle.SolveAsync(stream, rhs, output, 1); err != nil {
		return err
	}
	if err := handle.Synchronize(); err != nil {
		return err
	}
	result := make([]float64, 2)
	if err := memory.CopyDeviceToHost(unsafe.Slice((*byte)(unsafe.Pointer(&result[0])), len(result)*8), output); err != nil {
		return err
	}
	for i, want := range []float64{3, 2} {
		if math.IsNaN(result[i]) || math.Abs(result[i]-want) > 1e-10 {
			return fmt.Errorf("solution[%d] = %v, want %v", i, result[i], want)
		}
	}
	rhsFloat32 := []float32{6.5, -8.25, 2.25, 12.5}
	if err := memory.CopyHostToDevice(source, unsafe.Slice((*byte)(unsafe.Pointer(&rhsFloat32[0])), len(rhsFloat32)*4)); err != nil {
		return err
	}
	if err := stream.CopyAsync(rhs, source, 16); err != nil {
		return err
	}
	if err := handle.SolveAsyncFloat32(stream, rhs, output, 2); err != nil {
		return err
	}
	if err := stream.CopyAsync(source, output, 16); err != nil {
		return err
	}
	if err := handle.Synchronize(); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	resultFloat32 := make([]float32, 4)
	if err := memory.CopyDeviceToHost(unsafe.Slice((*byte)(unsafe.Pointer(&resultFloat32[0])), len(resultFloat32)*4), source); err != nil {
		return err
	}
	for i, want := range []float32{3.25, -2.0625, 1.125, 3.125} {
		if math.IsNaN(float64(resultFloat32[i])) || math.Abs(float64(resultFloat32[i]-want)) > 1e-6 {
			return fmt.Errorf("float32 solution[%d] = %v, want %v", i, resultFloat32[i], want)
		}
	}
	return nil
}

func smokeCuTensor() (err error) {
	defer func() {
		if err != nil {
			err = fmt.Errorf("cuTENSOR smoke: %w", err)
		}
	}()
	input, err := memory.AllocDeviceOnlyOnDevice(4*4, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, input.Free()) }()
	output, err := memory.AllocDeviceOnlyOnDevice(4, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, output.Free()) }()
	product, err := memory.AllocDeviceOnlyOnDevice(4*4, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, product.Free()) }()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, stream.Close()) }()
	handle, err := libraries.CreateNativeCuTensorHandleOnDevice(0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, handle.Destroy()) }()
	inputDesc, err := libraries.CreateCuTensorDescriptor(libraries.TensorFloat32, []int{2, 2}, libraries.TensorLayoutRowMajor)
	if err != nil {
		return err
	}
	outputDesc, err := libraries.CreateCuTensorDescriptor(libraries.TensorFloat32, []int{1}, libraries.TensorLayoutRowMajor)
	if err != nil {
		return err
	}
	if err := copyFloat32ToDevice(input, []float32{3, 4, 0, 0}); err != nil {
		return err
	}
	if err := copyFloat32ToDevice(product, []float32{0, 0, 0, 0}); err != nil {
		return err
	}
	if err := handle.TensorReduce(1, input, inputDesc, 0, output, outputDesc, []int{0, 1}, libraries.TensorReduceSum); err != nil {
		return err
	}
	result, err := copyFloat32FromDevice(output, 1)
	if err != nil {
		return err
	}
	if result[0] != 7 {
		return fmt.Errorf("full sum = %v, want 7", result[0])
	}
	if err := handle.TensorReduce(1, input, inputDesc, 0, output, outputDesc, []int{0, 1}, libraries.TensorReduceNorm2); err != nil {
		return err
	}
	result, err = copyFloat32FromDevice(output, 1)
	if err != nil {
		return err
	}
	if math.IsNaN(float64(result[0])) || math.Abs(float64(result[0]-5)) > 1e-6 {
		return fmt.Errorf("full L2 = %v, want 5", result[0])
	}
	plan, err := handle.CreateContractionPlan(inputDesc, []int{0, 1}, inputDesc, []int{1, 2}, inputDesc, []int{0, 2}, libraries.ContractionAlgoDefault)
	if err != nil {
		return err
	}
	if err := handle.ExecuteContractionPlanAsync(stream, plan, 1, input, input, 0, product); err != nil {
		return err
	}
	if err := handle.TensorReduceAsync(stream, 1, product, inputDesc, 0, output, outputDesc, []int{0, 1}, libraries.TensorReduceNorm2); err != nil {
		return err
	}
	if err := handle.Synchronize(); err != nil {
		return err
	}
	result, err = copyFloat32FromDevice(output, 1)
	if err != nil {
		return err
	}
	if math.IsNaN(float64(result[0])) || math.Abs(float64(result[0]-15)) > 1e-6 {
		return fmt.Errorf("async contraction L2 = %v, want 15", result[0])
	}
	return nil
}

func smokeNativeAlgorithms() (err error) {
	defer func() {
		if err != nil {
			err = fmt.Errorf("native algorithm smoke: %w", err)
		}
	}()
	a, err := memory.AllocDeviceOnlyOnDevice(12, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, a.Free()) }()
	b, err := memory.AllocDeviceOnlyOnDevice(12, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, b.Free()) }()
	output, err := memory.AllocDeviceOnlyOnDevice(12, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, output.Free()) }()
	mergeOutput, err := memory.AllocDeviceOnlyOnDevice(24, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, mergeOutput.Free()) }()
	index, err := memory.AllocDeviceOnlyOnDevice(4, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, index.Free()) }()
	scratch, err := memory.AllocDeviceOnlyOnDevice(16, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, scratch.Free()) }()
	float64A, err := memory.AllocDeviceOnlyOnDevice(24, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, float64A.Free()) }()
	float64B, err := memory.AllocDeviceOnlyOnDevice(24, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, float64B.Free()) }()
	float64Output, err := memory.AllocDeviceOnlyOnDevice(32, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, float64Output.Free()) }()
	float64FlagsA, err := memory.AllocDeviceOnlyOnDevice(12, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, float64FlagsA.Free()) }()
	float64FlagsB, err := memory.AllocDeviceOnlyOnDevice(12, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, float64FlagsB.Free()) }()
	float64Count, err := memory.AllocDeviceOnlyOnDevice(4, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, float64Count.Free()) }()
	stream, err := streams.NewNativeStream(0, streams.StreamNonBlocking)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, stream.Close()) }()
	ctx, err := libraries.CreateNativeThrustContextOnDevice(0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, ctx.Close()) }()
	if err := copyFloat64ToDevice(float64A, []float64{1, 1, 2}); err != nil {
		return err
	}
	if err := ctx.UniqueFloat64(stream, float64A, float64Output, float64FlagsA, float64FlagsB, float64Count, 3); err != nil {
		return fmt.Errorf("float64 unique: %w", err)
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	uniqueCount, err := copyUint32FromDevice(float64Count)
	if err != nil {
		return err
	}
	if uniqueCount != 2 {
		return fmt.Errorf("float64 unique count = %d, want 2", uniqueCount)
	}
	uniqueValues, err := copyFloat64FromDevice(float64Output, 2)
	if err != nil {
		return err
	}
	if len(uniqueValues) != 2 || uniqueValues[0] != 1 || uniqueValues[1] != 2 {
		return fmt.Errorf("float64 unique = %v (count %d), want [1 2]", uniqueValues, uniqueCount)
	}
	if err := copyFloat32ToDevice(a, []float32{1, 1, 2}); err != nil {
		return err
	}
	if err := ctx.Unique(stream, a, output, float64FlagsA, float64FlagsB, index, 3); err != nil {
		return fmt.Errorf("float32 unique: %w", err)
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	uniqueCount, err = copyUint32FromDevice(index)
	if err != nil {
		return err
	}
	if uniqueCount != 2 {
		return fmt.Errorf("float32 unique count = %d, want 2", uniqueCount)
	}
	uniqueFloat32, err := copyFloat32FromDevice(output, 2)
	if err != nil {
		return err
	}
	if len(uniqueFloat32) != 2 || uniqueFloat32[0] != 1 || uniqueFloat32[1] != 2 {
		return fmt.Errorf("float32 unique = %v, want [1 2]", uniqueFloat32)
	}
	strictCtx, err := libraries.CreateThrustContext()
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, strictCtx.DestroyContext()) }()
	first, err := strictCtx.Find(a, 3, 2, libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	matches, err := strictCtx.Count(a, 3, 2, libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	if first != 2 || matches != 1 {
		return fmt.Errorf("strict find/count = %d/%d, want 2/1", first, matches)
	}
	strictUniqueCount, err := strictCtx.Unique(a, 3, libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	if strictUniqueCount != 2 {
		return fmt.Errorf("strict unique count = %d, want 2", strictUniqueCount)
	}
	strictUnique, err := copyFloat32FromDevice(a, strictUniqueCount)
	if err != nil {
		return err
	}
	if strictUnique[0] != 1 || strictUnique[1] != 2 {
		return fmt.Errorf("strict unique = %v, want [1 2]", strictUnique)
	}
	negativeZero := math.Float32frombits(0x80000000)
	if err := strictCtx.Fill(a, 3, negativeZero, libraries.PolicyCudaStrict); err != nil {
		return err
	}
	strictFilled, err := copyFloat32FromDevice(a, 3)
	if err != nil {
		return err
	}
	for i, value := range strictFilled {
		if math.Float32bits(value) != math.Float32bits(negativeZero) {
			return fmt.Errorf("strict fill[%d] = %#x, want negative zero", i, math.Float32bits(value))
		}
	}
	if err := strictCtx.Generate(a, 3, "sequence", libraries.PolicyCudaStrict); err != nil {
		return err
	}
	strictSequence, err := copyFloat32FromDevice(a, 3)
	if err != nil {
		return err
	}
	for i, value := range strictSequence {
		if value != float32(i) {
			return fmt.Errorf("strict sequence[%d] = %v, want %d", i, value, i)
		}
	}
	if err := copyFloat32ToDevice(a, []float32{-1, 0, 2}); err != nil {
		return err
	}
	strictSelectedCount, err := strictCtx.CopyIf(a, output, 3, "positive", libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	if strictSelectedCount != 1 {
		return fmt.Errorf("strict positive copy-if count = %d, want 1", strictSelectedCount)
	}
	strictSelected, err := copyFloat32FromDevice(output, strictSelectedCount)
	if err != nil {
		return err
	}
	if strictSelected[0] != 2 {
		return fmt.Errorf("strict positive copy-if = %v, want [2]", strictSelected)
	}
	strictEvenCount, err := strictCtx.CopyIf(a, output, 3, "even", libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	if strictEvenCount != 2 {
		return fmt.Errorf("strict even copy-if count = %d, want 2", strictEvenCount)
	}
	strictEven, err := copyFloat32FromDevice(output, strictEvenCount)
	if err != nil {
		return err
	}
	if strictEven[0] != 0 || strictEven[1] != 2 {
		return fmt.Errorf("strict even copy-if = %v, want [0 2]", strictEven)
	}
	if err := copyFloat32ToDevice(a, []float32{-1, 0, 2}); err != nil {
		return err
	}
	strictPartition, err := strictCtx.Partition(a, 3, "positive", libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	strictPartitioned, err := copyFloat32FromDevice(a, 3)
	if err != nil {
		return err
	}
	if strictPartition != 1 || strictPartitioned[0] != 2 || strictPartitioned[1] != -1 || strictPartitioned[2] != 0 {
		return fmt.Errorf("strict positive partition = (%d, %v), want (1, [2 -1 0])", strictPartition, strictPartitioned)
	}
	if err := copyFloat32ToDevice(a, []float32{0, 1, 2}); err != nil {
		return err
	}
	if err := copyFloat32ToDevice(b, []float32{2, 3, 4}); err != nil {
		return err
	}
	if err := strictCtx.TransformBinary(a, b, output, 3, "add", libraries.PolicyCudaStrict); err != nil {
		return err
	}
	strictSum, err := copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, value := range strictSum {
		if value != float32(2*(i+1)) {
			return fmt.Errorf("strict binary addition[%d] = %v, want %d", i, value, 2*(i+1))
		}
	}
	if err := strictCtx.Transform(a, output, 3, "square", libraries.PolicyCudaStrict); err != nil {
		return err
	}
	strictSquare, err := copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, value := range strictSquare {
		want := float32(i * i)
		if value != want {
			return fmt.Errorf("strict square[%d] = %v, want %v", i, value, want)
		}
	}
	if err := copyFloat32ToDevice(a, []float32{3, 1, 2}); err != nil {
		return err
	}
	if err := strictCtx.Sort(a, 3, libraries.PolicyCudaStrict); err != nil {
		return err
	}
	strictSorted, err := copyFloat32FromDevice(a, 3)
	if err != nil {
		return err
	}
	for i, value := range strictSorted {
		if value != float32(i+1) {
			return fmt.Errorf("strict sort[%d] = %v, want %d", i, value, i+1)
		}
	}
	if err := copyFloat32ToDevice(a, []float32{2, 1, 1}); err != nil {
		return err
	}
	if err := copyFloat32ToDevice(b, []float32{20, 10, 11}); err != nil {
		return err
	}
	if err := strictCtx.SortByKey(a, b, 3, libraries.PolicyCudaStrict); err != nil {
		return err
	}
	strictSortedKeys, err := copyFloat32FromDevice(a, 3)
	if err != nil {
		return err
	}
	strictSortedValues, err := copyFloat32FromDevice(b, 3)
	if err != nil {
		return err
	}
	for i, want := range []float32{1, 1, 2} {
		if strictSortedKeys[i] != want {
			return fmt.Errorf("strict sort-by-key key[%d] = %v, want %v", i, strictSortedKeys[i], want)
		}
	}
	for i, want := range []float32{10, 11, 20} {
		if strictSortedValues[i] != want {
			return fmt.Errorf("strict sort-by-key value[%d] = %v, want %v", i, strictSortedValues[i], want)
		}
	}
	if err := copyFloat32ToDevice(a, []float32{1, 2, 3}); err != nil {
		return err
	}
	if err := strictCtx.Scan(a, output, 3, libraries.PolicyCudaStrict); err != nil {
		return err
	}
	strictScan, err := copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, want := range []float32{1, 3, 6} {
		if strictScan[i] != want {
			return fmt.Errorf("strict inclusive scan[%d] = %v, want %v", i, strictScan[i], want)
		}
	}
	if err := strictCtx.ExclusiveScan(a, output, 3, 0, libraries.PolicyCudaStrict); err != nil {
		return err
	}
	strictScan, err = copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, want := range []float32{0, 1, 3} {
		if strictScan[i] != want {
			return fmt.Errorf("strict exclusive scan[%d] = %v, want %v", i, strictScan[i], want)
		}
	}
	if err := strictCtx.ExclusiveScan(a, output, 3, 5, libraries.PolicyCudaStrict); err != nil {
		return err
	}
	strictScan, err = copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, want := range []float32{5, 6, 8} {
		if strictScan[i] != want {
			return fmt.Errorf("strict seeded exclusive scan[%d] = %v, want %v", i, strictScan[i], want)
		}
	}
	strictReduceValue, err := strictCtx.Reduce(a, 3, 2, libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	if strictReduceValue != 8 {
		return fmt.Errorf("strict reduce = %v, want 8", strictReduceValue)
	}
	strictMinimum, strictMinimumIndex, err := strictCtx.MinElement(a, 3, libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	if strictMinimum != 1 || strictMinimumIndex != 0 {
		return fmt.Errorf("strict minimum = (%v, %d), want (1, 0)", strictMinimum, strictMinimumIndex)
	}
	strictMaximum, strictMaximumIndex, err := strictCtx.MaxElement(a, 3, libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	if strictMaximum != 3 || strictMaximumIndex != 2 {
		return fmt.Errorf("strict maximum = (%v, %d), want (3, 2)", strictMaximum, strictMaximumIndex)
	}
	if err := copyFloat32ToDevice(a, []float32{1, 2, 3}); err != nil {
		return err
	}
	if err := copyFloat32ToDevice(b, []float32{2, 3, 4}); err != nil {
		return err
	}
	if err := strictCtx.Merge(a, b, mergeOutput, 3, 3, libraries.PolicyCudaStrict); err != nil {
		return err
	}
	strictMerged, err := copyFloat32FromDevice(mergeOutput, 6)
	if err != nil {
		return err
	}
	for i, want := range []float32{1, 2, 2, 3, 3, 4} {
		if strictMerged[i] != want {
			return fmt.Errorf("strict merge[%d] = %v, want %v", i, strictMerged[i], want)
		}
	}
	strictUnionCount, err := strictCtx.SetUnion(a, b, mergeOutput, 3, 3, libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	if strictUnionCount != 4 {
		return fmt.Errorf("strict set-union count = %d, want 4", strictUnionCount)
	}
	strictUnion, err := copyFloat32FromDevice(mergeOutput, strictUnionCount)
	if err != nil {
		return err
	}
	for i, want := range []float32{1, 2, 3, 4} {
		if strictUnion[i] != want {
			return fmt.Errorf("strict set-union[%d] = %v, want %v", i, strictUnion[i], want)
		}
	}
	strictIntersectionCount, err := strictCtx.SetIntersection(a, b, mergeOutput, 3, 3, libraries.PolicyCudaStrict)
	if err != nil {
		return err
	}
	if strictIntersectionCount != 2 {
		return fmt.Errorf("strict set-intersection count = %d, want 2", strictIntersectionCount)
	}
	strictIntersection, err := copyFloat32FromDevice(mergeOutput, strictIntersectionCount)
	if err != nil {
		return err
	}
	for i, want := range []float32{2, 3} {
		if strictIntersection[i] != want {
			return fmt.Errorf("strict set-intersection[%d] = %v, want %v", i, strictIntersection[i], want)
		}
	}
	float64Left := []float64{math.Ldexp(1, 53), math.SmallestNonzeroFloat64, -3.25}
	float64Right := []float64{1, math.SmallestNonzeroFloat64, 1.5}
	if err := copyFloat64ToDevice(float64A, float64Left); err != nil {
		return err
	}
	if err := copyFloat64ToDevice(float64B, float64Right); err != nil {
		return err
	}
	for _, operation := range []struct {
		name string
		run  func() error
		want func(float64, float64) float64
	}{
		{"addition", func() error {
			return ctx.TransformAddFloat64(stream, float64A, float64B, float64Output, len(float64Left))
		}, func(x, y float64) float64 { return x + y }},
		{"subtraction", func() error {
			return ctx.TransformSubtractFloat64(stream, float64A, float64B, float64Output, len(float64Left))
		}, func(x, y float64) float64 { return x - y }},
		{"multiplication", func() error {
			return ctx.TransformMultiplyFloat64(stream, float64A, float64B, float64Output, len(float64Left))
		}, func(x, y float64) float64 { return x * y }},
		{"division", func() error {
			return ctx.TransformDivideFloat64(stream, float64A, float64B, float64Output, len(float64Left))
		}, func(x, y float64) float64 { return x / y }},
	} {
		if err := operation.run(); err != nil {
			return fmt.Errorf("float64 %s: %w", operation.name, err)
		}
		if err := stream.Synchronize(); err != nil {
			return err
		}
		float64Result, err := copyFloat64FromDevice(float64Output, len(float64Left))
		if err != nil {
			return err
		}
		for i, value := range float64Result {
			want := operation.want(float64Left[i], float64Right[i])
			if math.Float64bits(value) != math.Float64bits(want) {
				return fmt.Errorf("float64 %s[%d] = %v, want %v", operation.name, i, value, want)
			}
		}
	}
	scaleFactor := math.Nextafter(1, 2)
	if err := ctx.TransformScaleFloat64(stream, float64A, float64Output, len(float64Left), scaleFactor); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Result, err := copyFloat64FromDevice(float64Output, len(float64Left))
	if err != nil {
		return err
	}
	for i, value := range float64Result {
		if want := float64Left[i] * scaleFactor; math.Float64bits(value) != math.Float64bits(want) {
			return fmt.Errorf("float64 scale[%d] = %v, want %v", i, value, want)
		}
	}
	const affineFactor, affineOffset = 0.1, -0.3
	if err := ctx.TransformAffineFloat64(stream, float64A, float64Output, len(float64Left), affineFactor, affineOffset); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Result, err = copyFloat64FromDevice(float64Output, len(float64Left))
	if err != nil {
		return err
	}
	for i, value := range float64Result {
		if want := math.FMA(float64Left[i], affineFactor, affineOffset); math.Float64bits(value) != math.Float64bits(want) {
			return fmt.Errorf("float64 affine[%d] = %v, want %v", i, value, want)
		}
	}
	fillValue := math.Float64frombits(0xfff8000000001234)
	if err := ctx.FillFloat64(stream, float64Output, len(float64Left), fillValue); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Result, err = copyFloat64FromDevice(float64Output, len(float64Left))
	if err != nil {
		return err
	}
	for i, value := range float64Result {
		if math.Float64bits(value) != math.Float64bits(fillValue) {
			return fmt.Errorf("float64 fill[%d] = %#x, want %#x", i, math.Float64bits(value), math.Float64bits(fillValue))
		}
	}
	const float64Start, float64Step = 0.1, -0.2
	if err := ctx.SequenceFloat64(stream, float64Output, len(float64Left), float64Start, float64Step); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Result, err = copyFloat64FromDevice(float64Output, len(float64Left))
	if err != nil {
		return err
	}
	for i, value := range float64Result {
		if want := math.FMA(float64(i), float64Step, float64Start); math.Float64bits(value) != math.Float64bits(want) {
			return fmt.Errorf("float64 sequence[%d] = %v, want %v", i, value, want)
		}
	}
	float64SignBits := []uint64{0x8000000000000000, 0xfff8000000005678, 0x8000000000000001}
	float64SignInput := make([]float64, len(float64SignBits))
	for i, bits := range float64SignBits {
		float64SignInput[i] = math.Float64frombits(bits)
	}
	if err := copyFloat64ToDevice(float64A, float64SignInput); err != nil {
		return err
	}
	if err := ctx.TransformAbsFloat64(stream, float64A, float64Output, len(float64SignInput)); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Result, err = copyFloat64FromDevice(float64Output, len(float64SignInput))
	if err != nil {
		return err
	}
	for i, value := range float64Result {
		if want := float64SignBits[i] & 0x7fffffffffffffff; math.Float64bits(value) != want {
			return fmt.Errorf("float64 abs[%d] = %#x, want %#x", i, math.Float64bits(value), want)
		}
	}
	if err := ctx.TransformNegateFloat64(stream, float64A, float64A, len(float64SignInput)); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Result, err = copyFloat64FromDevice(float64A, len(float64SignInput))
	if err != nil {
		return err
	}
	for i, value := range float64Result {
		if want := float64SignBits[i] ^ 0x8000000000000000; math.Float64bits(value) != want {
			return fmt.Errorf("float64 negate[%d] = %#x, want %#x", i, math.Float64bits(value), want)
		}
	}
	float64ClampInput := []float64{-2, math.Copysign(0, -1), math.Float64frombits(0xfff8000000004321)}
	if err := copyFloat64ToDevice(float64A, float64ClampInput); err != nil {
		return err
	}
	if err := ctx.TransformClampFloat64(stream, float64A, float64Output, len(float64ClampInput), -1, 1); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Result, err = copyFloat64FromDevice(float64Output, len(float64ClampInput))
	if err != nil {
		return err
	}
	for i, value := range float64Result {
		want := float64ClampInput[i]
		if want < -1 {
			want = -1
		} else if want > 1 {
			want = 1
		}
		if math.Float64bits(value) != math.Float64bits(want) {
			return fmt.Errorf("float64 clamp[%d] = %#x, want %#x", i, math.Float64bits(value), math.Float64bits(want))
		}
	}
	if err := copyFloat64ToDevice(float64A, float64Left); err != nil {
		return err
	}
	if err := copyFloat64ToDevice(float64B, float64Right); err != nil {
		return err
	}
	const float64Alpha = 0.125
	if err := ctx.TransformSAXPYFloat64(stream, float64Alpha, float64A, float64B, len(float64Left)); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Result, err = copyFloat64FromDevice(float64B, len(float64Left))
	if err != nil {
		return err
	}
	for i, value := range float64Result {
		if want := math.FMA(float64Alpha, float64Left[i], float64Right[i]); math.Float64bits(value) != math.Float64bits(want) {
			return fmt.Errorf("float64 SAXPY[%d] = %v, want %v", i, value, want)
		}
	}
	if err := ctx.FillFloat64(stream, float64A, len(float64Left), 2); err != nil {
		return err
	}
	if err := ctx.SumFloat64(stream, float64A, float64Output, len(float64Left)); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Sum, err := copyFloat64FromDevice(float64Output, 1)
	if err != nil {
		return err
	}
	if float64Sum[0] != 2*float64(len(float64Left)) {
		return fmt.Errorf("float64 sum = %v, want %v", float64Sum[0], 2*float64(len(float64Left)))
	}
	float64MatchInput := []float64{math.Copysign(0, -1), 0, math.NaN()}
	if err := copyFloat64ToDevice(float64A, float64MatchInput); err != nil {
		return err
	}
	if err := ctx.CountEqualFloat64(stream, float64A, float64Output, len(float64MatchInput), 0); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64MatchCount, err := copyUint32FromDevice(float64Output)
	if err != nil {
		return err
	}
	if float64MatchCount != 2 {
		return fmt.Errorf("float64 zero count = %d, want 2", float64MatchCount)
	}
	if err := ctx.FindFirstFloat64(stream, float64A, float64Output, len(float64MatchInput), 0); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Index, err := copyUint32FromDevice(float64Output)
	if err != nil {
		return err
	}
	if float64Index != 0 {
		return fmt.Errorf("float64 first zero index = %d, want 0", float64Index)
	}
	float64ExtremaInput := []float64{4.5, -2, 7}
	if err := copyFloat64ToDevice(float64A, float64ExtremaInput); err != nil {
		return err
	}
	if err := ctx.MinElementFloat64(stream, float64A, float64B, index, scratch, len(float64ExtremaInput)); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Minimum, err := copyFloat64FromDevice(float64B, 1)
	if err != nil {
		return err
	}
	float64Index, err = copyUint32FromDevice(index)
	if err != nil {
		return err
	}
	if float64Minimum[0] != -2 || float64Index != 1 {
		return fmt.Errorf("float64 minimum = (%v, %d), want (-2, 1)", float64Minimum[0], float64Index)
	}
	if err := ctx.MaxElementFloat64(stream, float64A, float64B, index, scratch, len(float64ExtremaInput)); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Maximum, err := copyFloat64FromDevice(float64B, 1)
	if err != nil {
		return err
	}
	float64Index, err = copyUint32FromDevice(index)
	if err != nil {
		return err
	}
	if float64Maximum[0] != 7 || float64Index != 2 {
		return fmt.Errorf("float64 maximum = (%v, %d), want (7, 2)", float64Maximum[0], float64Index)
	}
	if err := copyFloat64ToDevice(float64A, []float64{1, 2, 3}); err != nil {
		return err
	}
	if err := ctx.InclusiveScanFloat64(stream, float64A, float64B, float64Output, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Inclusive, err := copyFloat64FromDevice(float64B, 3)
	if err != nil {
		return err
	}
	for i, want := range []float64{1, 3, 6} {
		if float64Inclusive[i] != want {
			return fmt.Errorf("float64 inclusive scan[%d] = %v, want %v", i, float64Inclusive[i], want)
		}
	}
	if err := ctx.ExclusiveScanFloat64(stream, float64A, float64B, float64Output, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Exclusive, err := copyFloat64FromDevice(float64B, 3)
	if err != nil {
		return err
	}
	for i, want := range []float64{0, 1, 3} {
		if float64Exclusive[i] != want {
			return fmt.Errorf("float64 exclusive scan[%d] = %v, want %v", i, float64Exclusive[i], want)
		}
	}
	if err := copyFloat64ToDevice(float64A, []float64{3, -1, 2}); err != nil {
		return err
	}
	if err := ctx.SortFloat64(stream, float64A, float64B, float64Output, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Sorted, err := copyFloat64FromDevice(float64B, 3)
	if err != nil {
		return err
	}
	for i, want := range []float64{-1, 2, 3} {
		if float64Sorted[i] != want {
			return fmt.Errorf("float64 sort[%d] = %v, want %v", i, float64Sorted[i], want)
		}
	}
	if err := copyFloat64ToDevice(float64A, []float64{math.Copysign(0, -1), 0, math.NaN()}); err != nil {
		return err
	}
	if err := ctx.SelectEqualFloat64(stream, float64A, float64B, float64FlagsA, float64FlagsB, float64Count, 3, 0); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Selected, err := copyFloat64FromDevice(float64B, 2)
	if err != nil {
		return err
	}
	float64SelectedCount, err := copyUint32FromDevice(float64Count)
	if err != nil {
		return err
	}
	if float64SelectedCount != 2 || math.Float64bits(float64Selected[0]) != 1<<63 || float64Selected[1] != 0 {
		return fmt.Errorf("float64 selection = %v, count %d; want signed zeros and count 2", float64Selected, float64SelectedCount)
	}
	if err := ctx.PartitionEqualFloat64(stream, float64A, float64B, float64FlagsA, float64FlagsB, float64Count, 3, 0); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	float64Partitioned, err := copyFloat64FromDevice(float64B, 3)
	if err != nil {
		return err
	}
	float64PartitionCount, err := copyUint32FromDevice(float64Count)
	if err != nil {
		return err
	}
	if float64PartitionCount != 2 || math.Float64bits(float64Partitioned[0]) != 1<<63 || float64Partitioned[1] != 0 || !math.IsNaN(float64Partitioned[2]) {
		return fmt.Errorf("float64 partition = %v, count %d; want signed zeros then NaN and count 2", float64Partitioned, float64PartitionCount)
	}
	if err := copyFloat32ToDevice(a, []float32{1, 2, 3}); err != nil {
		return err
	}
	if err := copyFloat32ToDevice(b, []float32{4, 5, 6}); err != nil {
		return err
	}
	if err := ctx.TransformAdd(stream, a, b, output, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	result, err := copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, want := range []float32{5, 7, 9} {
		if result[i] != want {
			return fmt.Errorf("addition[%d] = %v, want %v", i, result[i], want)
		}
	}
	if err := ctx.TransformSubtract(stream, output, a, output, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	result, err = copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, want := range []float32{4, 5, 6} {
		if result[i] != want {
			return fmt.Errorf("subtraction[%d] = %v, want %v", i, result[i], want)
		}
	}
	if err := ctx.Sequence(stream, a, 3, 2, 2); err != nil {
		return err
	}
	if err := ctx.Fill(stream, b, 3, 2); err != nil {
		return err
	}
	if err := ctx.TransformDivide(stream, a, b, output, 3); err != nil {
		return err
	}
	if err := ctx.Sum(stream, output, a, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	result, err = copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, want := range []float32{1, 2, 3} {
		if result[i] != want {
			return fmt.Errorf("division[%d] = %v, want %v", i, result[i], want)
		}
	}
	sum, err := copyFloat32FromDevice(a, 1)
	if err != nil {
		return err
	}
	if sum[0] != 6 {
		return fmt.Errorf("sum = %v, want 6", sum[0])
	}
	if err := ctx.MinElement(stream, output, a, index, b, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	minimum, err := copyFloat32FromDevice(a, 1)
	if err != nil {
		return err
	}
	minimumIndex, err := copyUint32FromDevice(index)
	if err != nil {
		return err
	}
	if minimum[0] != 1 || minimumIndex != 0 {
		return fmt.Errorf("minimum = %v at %d, want 1 at 0", minimum[0], minimumIndex)
	}
	if err := ctx.MaxElement(stream, output, a, index, b, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	maximum, err := copyFloat32FromDevice(a, 1)
	if err != nil {
		return err
	}
	maximumIndex, err := copyUint32FromDevice(index)
	if err != nil {
		return err
	}
	if maximum[0] != 3 || maximumIndex != 2 {
		return fmt.Errorf("maximum = %v at %d, want 3 at 2", maximum[0], maximumIndex)
	}
	if err := ctx.TransformNegate(stream, output, a, 3); err != nil {
		return err
	}
	if err := ctx.TransformAbs(stream, a, b, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	negative, err := copyFloat32FromDevice(a, 3)
	if err != nil {
		return err
	}
	absolute, err := copyFloat32FromDevice(b, 3)
	if err != nil {
		return err
	}
	for i := range negative {
		want := float32(i + 1)
		if negative[i] != -want || absolute[i] != want {
			return fmt.Errorf("sign transform[%d] = %v, abs = %v, want %v and %v", i, negative[i], absolute[i], -want, want)
		}
	}
	if err := ctx.InclusiveScan(stream, output, a, b, 3); err != nil {
		return err
	}
	if err := ctx.CountEqual(stream, output, b, 3, 3); err != nil {
		return err
	}
	if err := ctx.FindFirst(stream, output, index, 3, 3); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	scan, err := copyFloat32FromDevice(a, 3)
	if err != nil {
		return err
	}
	for i, want := range []float32{1, 3, 6} {
		if scan[i] != want {
			return fmt.Errorf("scan[%d] = %v, want %v", i, scan[i], want)
		}
	}
	count, err := copyUint32FromDevice(b)
	if err != nil {
		return err
	}
	found, err := copyUint32FromDevice(index)
	if err != nil {
		return err
	}
	if count != 1 || found != 2 {
		return fmt.Errorf("matching count = %d, first index = %d, want 1 and 2", count, found)
	}
	if err := copyFloat32ToDevice(output, []float32{3, 1, 2}); err != nil {
		return err
	}
	if err := ctx.Sort(stream, output, a, scratch, 3); err != nil {
		return err
	}
	if err := ctx.SelectEqual(stream, a, b, output, scratch, index, 3, 2); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	sorted, err := copyFloat32FromDevice(a, 3)
	if err != nil {
		return err
	}
	for i, value := range sorted {
		if value != float32(i+1) {
			return fmt.Errorf("sort[%d] = %v, want %d", i, value, i+1)
		}
	}
	selected, err := copyFloat32FromDevice(b, 1)
	if err != nil {
		return err
	}
	count, err = copyUint32FromDevice(index)
	if err != nil {
		return err
	}
	if count != 1 || selected[0] != 2 {
		return fmt.Errorf("selection = %v, count = %d, want 2 and 1", selected[0], count)
	}
	if err := ctx.TransformScale(stream, a, output, 3, 2); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	scaled, err := copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, value := range scaled {
		want := float32((i + 1) * 2)
		if value != want {
			return fmt.Errorf("scale[%d] = %v, want %v", i, value, want)
		}
	}
	if err := ctx.TransformAffine(stream, a, output, 3, 2, 1); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	affine, err := copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, value := range affine {
		want := float32((i+1)*2 + 1)
		if value != want {
			return fmt.Errorf("affine[%d] = %v, want %v", i, value, want)
		}
	}
	if err := ctx.TransformClamp(stream, a, output, 3, 1.5, 2.5); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}
	clamped, err := copyFloat32FromDevice(output, 3)
	if err != nil {
		return err
	}
	for i, want := range []float32{1.5, 2, 2.5} {
		if clamped[i] != want {
			return fmt.Errorf("clamp[%d] = %v, want %v", i, clamped[i], want)
		}
	}
	return smokeNativeSortedSets(ctx, stream)
}

func smokeNativeSortedSets(ctx *libraries.NativeThrustContext, stream *streams.NativeStream) (err error) {
	buffers := make([]*memory.Memory, 7)
	for i := range buffers {
		buffers[i], err = memory.AllocDeviceOnlyOnDevice(32, 0)
		if err != nil {
			return err
		}
		buffer := buffers[i]
		defer func() { err = errors.Join(err, buffer.Free()) }()
	}
	defer func() { err = errors.Join(err, stream.Synchronize()) }()
	a, b, output, merged, scratchA, scratchB, count := buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5], buffers[6]
	left, right := []uint32{1, 1, 2, 4}, []uint32{1, 2, 2, 3}
	for _, input := range []struct {
		buffer *memory.Memory
		values []uint32
	}{{a, left}, {b, right}} {
		data := unsafe.Slice((*byte)(unsafe.Pointer(&input.values[0])), len(input.values)*4)
		if err := memory.CopyHostToDevice(input.buffer, data); err != nil {
			return err
		}
	}
	cases := []struct {
		name string
		want []uint32
		run  func() error
	}{
		{"union", []uint32{1, 1, 2, 2, 3, 4}, func() error {
			return ctx.SetUnionUint32(stream, a, b, output, merged, scratchA, scratchB, count, 4, 4)
		}},
		{"intersection", []uint32{1, 2}, func() error {
			return ctx.SetIntersectionUint32(stream, a, b, output, scratchA, scratchB, count, 4, 4)
		}},
		{"difference", []uint32{1, 4}, func() error {
			return ctx.SetDifferenceUint32(stream, a, b, output, scratchA, scratchB, count, 4, 4)
		}},
		{"symmetric difference", []uint32{1, 2, 3, 4}, func() error {
			return ctx.SetSymmetricDifferenceUint32(stream, a, b, output, merged, scratchA, scratchB, count, 4, 4)
		}},
	}
	for _, tc := range cases {
		if err := tc.run(); err != nil {
			return fmt.Errorf("%s: %w", tc.name, err)
		}
		if err := stream.Synchronize(); err != nil {
			return err
		}
		n, err := copyUint32FromDevice(count)
		if err != nil {
			return err
		}
		if n != uint32(len(tc.want)) {
			return fmt.Errorf("%s count = %d, want %d", tc.name, n, len(tc.want))
		}
		got := make([]uint32, len(tc.want))
		data := unsafe.Slice((*byte)(unsafe.Pointer(&got[0])), len(got)*4)
		if err := memory.CopyDeviceToHost(data, output); err != nil {
			return err
		}
		for i, want := range tc.want {
			if got[i] != want {
				return fmt.Errorf("%s[%d] = %d, want %d", tc.name, i, got[i], want)
			}
		}
	}
	return nil
}

func smokeCuFFT() (err error) {
	ctx, err := libraries.CreateNativeFFTContextOnDevice(0)
	if err != nil {
		return fmt.Errorf("cuFFT smoke create context: %w", err)
	}
	defer func() { err = errors.Join(err, ctx.DestroyContext()) }()

	input, err := memory.AllocDeviceOnlyOnDevice(8*8, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, input.Free()) }()

	output, err := memory.AllocDeviceOnlyOnDevice(8*8, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, output.Free()) }()

	hostInput := make([]libraries.Complex64, 8)
	for i := range hostInput {
		hostInput[i] = libraries.Complex64{Real: float32(i + 1)}
	}
	if err := copyComplex64ToDevice(input, hostInput); err != nil {
		return err
	}

	plan, err := ctx.CreatePlan1D(8, libraries.FFTTypeC2C, 1)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, plan.DestroyPlan()) }()

	if err := ctx.ExecC2C(plan, input, output, libraries.FFTForward); err != nil {
		return err
	}

	result, err := copyComplex64FromDevice(output, 8)
	if err != nil {
		return err
	}
	if math.IsNaN(float64(result[0].Real)) || math.IsNaN(float64(result[0].Imag)) ||
		math.Abs(float64(result[0].Real-36)) > 1e-5 || math.Abs(float64(result[0].Imag)) > 1e-5 {
		return fmt.Errorf("cuFFT smoke DC component = %v, want 36+0i", result[0])
	}
	return nil
}

func smokeCuRAND() (err error) {
	rng, err := libraries.CreateNativeRandomGeneratorOnDevice(0, libraries.RngTypeXorwow)
	if err != nil {
		return fmt.Errorf("cuRAND smoke create generator: %w", err)
	}
	defer func() { err = errors.Join(err, rng.Destroy()) }()
	if err := rng.SetSeed(42); err != nil {
		return fmt.Errorf("cuRAND smoke seed generator: %w", err)
	}

	output, err := memory.AllocDeviceOnlyOnDevice(16*4, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, output.Free()) }()

	if err := rng.GenerateUniform(output, 16); err != nil {
		return err
	}

	values, err := copyFloat32FromDevice(output, 16)
	if err != nil {
		return err
	}
	for i, value := range values {
		if !(value > 0 && value <= 1) {
			return fmt.Errorf("cuRAND smoke uniform[%d] = %v, want (0, 1]", i, value)
		}
	}

	poisson, err := memory.AllocDeviceOnlyOnDevice(16*int64(unsafe.Sizeof(uint32(0))), 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, poisson.Free()) }()
	if err := rng.GeneratePoisson(poisson, 16, 4.0); err != nil {
		return err
	}
	return nil
}

func smokeCuSPARSE() (err error) {
	ctx, err := libraries.CreateNativeSparseContextOnDevice(0)
	if err != nil {
		return fmt.Errorf("cuSPARSE smoke create context: %w", err)
	}
	defer func() { err = errors.Join(err, ctx.DestroyContext()) }()

	denseA, err := memory.AllocDeviceOnlyOnDevice(9*4, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, denseA.Free()) }()
	if err := copyFloat32ToDevice(denseA, []float32{
		1, 0, 2,
		0, 3, 0,
		4, 0, 5,
	}); err != nil {
		return err
	}

	A, err := ctx.DenseToSparse(denseA, 3, 3, libraries.MatrixFormatCSR)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, A.Destroy()) }()

	x, err := memory.AllocDeviceOnlyOnDevice(3*4, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, x.Free()) }()
	if err := copyFloat32ToDevice(x, []float32{1, 2, 3}); err != nil {
		return err
	}

	y, err := memory.AllocDeviceOnlyOnDevice(3*4, 0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, y.Free()) }()
	if err := ctx.SpMV(1, A, x, 0, y); err != nil {
		return err
	}
	yValues, err := copyFloat32FromDevice(y, 3)
	if err != nil {
		return err
	}
	for i, want := range []float32{7, 6, 19} {
		if yValues[i] != want {
			return fmt.Errorf("cuSPARSE smoke SpMV[%d] = %v, want %v", i, yValues[i], want)
		}
	}

	roundTrip, err := ctx.SparseToDense(A)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, roundTrip.Free()) }()
	roundTripValues, err := copyFloat32FromDevice(roundTrip, 9)
	if err != nil {
		return err
	}
	for i, want := range []float32{1, 0, 2, 0, 3, 0, 4, 0, 5} {
		if roundTripValues[i] != want {
			return fmt.Errorf("cuSPARSE smoke round-trip[%d] = %v, want %v", i, roundTripValues[i], want)
		}
	}
	return nil
}

func copyFloat32ToDevice(dst *memory.Memory, values []float32) error {
	if len(values) == 0 {
		return nil
	}
	hostBytes := unsafe.Slice((*byte)(unsafe.Pointer(&values[0])), len(values)*4)
	return memory.CopyHostToDevice(dst, hostBytes)
}

func copyFloat32FromDevice(src *memory.Memory, length int) ([]float32, error) {
	host := make([]float32, length)
	if length == 0 {
		return host, nil
	}
	hostBytes := unsafe.Slice((*byte)(unsafe.Pointer(&host[0])), length*4)
	if err := memory.CopyDeviceToHost(hostBytes, src); err != nil {
		return nil, err
	}
	return host, nil
}

func copyFloat64ToDevice(dst *memory.Memory, values []float64) error {
	if len(values) == 0 {
		return nil
	}
	hostBytes := unsafe.Slice((*byte)(unsafe.Pointer(&values[0])), len(values)*8)
	return memory.CopyHostToDevice(dst, hostBytes)
}

func copyFloat64FromDevice(src *memory.Memory, length int) ([]float64, error) {
	host := make([]float64, length)
	if length == 0 {
		return host, nil
	}
	hostBytes := unsafe.Slice((*byte)(unsafe.Pointer(&host[0])), length*8)
	if err := memory.CopyDeviceToHost(hostBytes, src); err != nil {
		return nil, err
	}
	return host, nil
}

func copyUint32FromDevice(src *memory.Memory) (uint32, error) {
	var value uint32
	hostBytes := unsafe.Slice((*byte)(unsafe.Pointer(&value)), 4)
	if err := memory.CopyDeviceToHost(hostBytes, src); err != nil {
		return 0, err
	}
	return value, nil
}

func copyComplex64ToDevice(dst *memory.Memory, values []libraries.Complex64) error {
	if len(values) == 0 {
		return nil
	}
	hostBytes := unsafe.Slice((*byte)(unsafe.Pointer(&values[0])), len(values)*8)
	return memory.CopyHostToDevice(dst, hostBytes)
}

func copyComplex64FromDevice(src *memory.Memory, length int) ([]libraries.Complex64, error) {
	host := make([]libraries.Complex64, length)
	if length == 0 {
		return host, nil
	}
	hostBytes := unsafe.Slice((*byte)(unsafe.Pointer(&host[0])), length*8)
	if err := memory.CopyDeviceToHost(hostBytes, src); err != nil {
		return nil, err
	}
	return host, nil
}

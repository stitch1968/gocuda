package kernels

import (
	"errors"
	"fmt"
	"math"

	"github.com/stitch1968/gocuda/memory"
	"github.com/stitch1968/gocuda/streams"
)

const nativeOpsPTX = `
.version 7.0
.target sm_70
.address_size 64

.visible .entry gocuda_vector_add(
	.param .u64 a, .param .u64 b, .param .u64 output, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd2, [b];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra VADD_DONE;
	mul.wide.u32 %rd4, %r2, 4;
	add.u64 %rd5, %rd1, %rd4;
	add.u64 %rd6, %rd2, %rd4;
	add.u64 %rd7, %rd3, %rd4;
	ld.global.f32 %f1, [%rd5];
	ld.global.f32 %f2, [%rd6];
	add.f32 %f3, %f1, %f2;
	st.global.f32 [%rd7], %f3;
VADD_DONE:
	ret;
}

.visible .entry gocuda_vector_add_f64(
	.param .u64 a, .param .u64 b, .param .u64 output, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<8>;
	.reg .f64 %fd<4>;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd2, [b];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra VADD_F64_DONE;
	mul.wide.u32 %rd4, %r2, 8;
	add.u64 %rd5, %rd1, %rd4;
	add.u64 %rd6, %rd2, %rd4;
	add.u64 %rd7, %rd3, %rd4;
	ld.global.f64 %fd1, [%rd5];
	ld.global.f64 %fd2, [%rd6];
	add.rn.f64 %fd3, %fd1, %fd2;
	st.global.f64 [%rd7], %fd3;
VADD_F64_DONE:
	ret;
}

.visible .entry gocuda_vector_subtract_f64(
	.param .u64 a, .param .u64 b, .param .u64 output, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<8>;
	.reg .f64 %fd<4>;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd2, [b];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra VSUB_F64_DONE;
	mul.wide.u32 %rd4, %r2, 8;
	add.u64 %rd5, %rd1, %rd4;
	add.u64 %rd6, %rd2, %rd4;
	add.u64 %rd7, %rd3, %rd4;
	ld.global.f64 %fd1, [%rd5];
	ld.global.f64 %fd2, [%rd6];
	sub.rn.f64 %fd3, %fd1, %fd2;
	st.global.f64 [%rd7], %fd3;
VSUB_F64_DONE:
	ret;
}

.visible .entry gocuda_vector_multiply_f64(
	.param .u64 a, .param .u64 b, .param .u64 output, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<8>;
	.reg .f64 %fd<4>;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd2, [b];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra VMUL_F64_DONE;
	mul.wide.u32 %rd4, %r2, 8;
	add.u64 %rd5, %rd1, %rd4;
	add.u64 %rd6, %rd2, %rd4;
	add.u64 %rd7, %rd3, %rd4;
	ld.global.f64 %fd1, [%rd5];
	ld.global.f64 %fd2, [%rd6];
	mul.rn.f64 %fd3, %fd1, %fd2;
	st.global.f64 [%rd7], %fd3;
VMUL_F64_DONE:
	ret;
}

.visible .entry gocuda_vector_divide_f64(
	.param .u64 a, .param .u64 b, .param .u64 output, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<8>;
	.reg .f64 %fd<4>;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd2, [b];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra VDIV_F64_DONE;
	mul.wide.u32 %rd4, %r2, 8;
	add.u64 %rd5, %rd1, %rd4;
	add.u64 %rd6, %rd2, %rd4;
	add.u64 %rd7, %rd3, %rd4;
	ld.global.f64 %fd1, [%rd5];
	ld.global.f64 %fd2, [%rd6];
	div.rn.f64 %fd3, %fd1, %fd2;
	st.global.f64 [%rd7], %fd3;
VDIV_F64_DONE:
	ret;
}

.visible .entry gocuda_vector_subtract(
	.param .u64 a, .param .u64 b, .param .u64 output, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd2, [b];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra VSUB_DONE;
	mul.wide.u32 %rd4, %r2, 4;
	add.u64 %rd5, %rd1, %rd4;
	add.u64 %rd6, %rd2, %rd4;
	add.u64 %rd7, %rd3, %rd4;
	ld.global.f32 %f1, [%rd5];
	ld.global.f32 %f2, [%rd6];
	sub.rn.f32 %f3, %f1, %f2;
	st.global.f32 [%rd7], %f3;
VSUB_DONE:
	ret;
}

.visible .entry gocuda_vector_multiply(
	.param .u64 a, .param .u64 b, .param .u64 output, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd2, [b];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra VMUL_DONE;
	mul.wide.u32 %rd4, %r2, 4;
	add.u64 %rd5, %rd1, %rd4;
	add.u64 %rd6, %rd2, %rd4;
	add.u64 %rd7, %rd3, %rd4;
	ld.global.f32 %f1, [%rd5];
	ld.global.f32 %f2, [%rd6];
	mul.rn.f32 %f3, %f1, %f2;
	st.global.f32 [%rd7], %f3;
VMUL_DONE:
	ret;
}

.visible .entry gocuda_vector_scale(
	.param .u64 input, .param .u64 output, .param .u32 n, .param .f32 factor
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<6>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.f32 %f1, [factor];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra SCALE_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.f32 %f2, [%rd4];
	mul.rn.f32 %f3, %f2, %f1;
	st.global.f32 [%rd5], %f3;
SCALE_DONE:
	ret;
}

.visible .entry gocuda_vector_affine(
	.param .u64 input, .param .u64 output, .param .u32 n,
	.param .f32 factor, .param .f32 offset
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<6>;
	.reg .f32 %f<5>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.f32 %f1, [factor];
	ld.param.f32 %f2, [offset];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra AFFINE_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.f32 %f3, [%rd4];
	fma.rn.f32 %f4, %f3, %f1, %f2;
	st.global.f32 [%rd5], %f4;
AFFINE_DONE:
	ret;
}

.visible .entry gocuda_vector_scale_f64(
	.param .u64 input, .param .u64 output, .param .u32 n, .param .f64 factor
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<6>;
	.reg .f64 %fd<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.f64 %fd1, [factor];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra SCALE_F64_DONE;
	mul.wide.u32 %rd3, %r2, 8;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.f64 %fd2, [%rd4];
	mul.rn.f64 %fd3, %fd2, %fd1;
	st.global.f64 [%rd5], %fd3;
SCALE_F64_DONE:
	ret;
}

.visible .entry gocuda_vector_affine_f64(
	.param .u64 input, .param .u64 output, .param .u32 n,
	.param .f64 factor, .param .f64 offset
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<6>;
	.reg .f64 %fd<5>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.f64 %fd1, [factor];
	ld.param.f64 %fd2, [offset];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra AFFINE_F64_DONE;
	mul.wide.u32 %rd3, %r2, 8;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.f64 %fd3, [%rd4];
	fma.rn.f64 %fd4, %fd3, %fd1, %fd2;
	st.global.f64 [%rd5], %fd4;
AFFINE_F64_DONE:
	ret;
}

.visible .entry gocuda_vector_clamp_f64(
	.param .u64 input, .param .u64 output, .param .u32 n,
	.param .f64 lower, .param .f64 upper
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<9>;
	.reg .f64 %fd<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.b64 %rd7, [lower];
	ld.param.b64 %rd8, [upper];
	mov.b64 %fd1, %rd7;
	mov.b64 %fd2, %rd8;
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra CLAMP_F64_DONE;
	mul.wide.u32 %rd3, %r2, 8;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.b64 %rd6, [%rd4];
	mov.b64 %fd3, %rd6;
	setp.lt.f64 %p, %fd3, %fd1;
	selp.b64 %rd6, %rd7, %rd6, %p;
	mov.b64 %fd3, %rd6;
	setp.gt.f64 %p, %fd3, %fd2;
	selp.b64 %rd6, %rd8, %rd6, %p;
	st.global.b64 [%rd5], %rd6;
CLAMP_F64_DONE:
	ret;
}

.visible .entry gocuda_vector_clamp(
	.param .u64 input, .param .u64 output, .param .u32 n,
	.param .f32 lower, .param .f32 upper
) {
	.reg .pred %p;
	.reg .b32 %r<8>;
	.reg .b64 %rd<6>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.b32 %r5, [lower];
	ld.param.b32 %r6, [upper];
	mov.b32 %f1, %r5;
	mov.b32 %f2, %r6;
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra CLAMP_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.b32 %r7, [%rd4];
	mov.b32 %f3, %r7;
	setp.lt.f32 %p, %f3, %f1;
	selp.b32 %r7, %r5, %r7, %p;
	setp.gt.f32 %p, %f3, %f2;
	selp.b32 %r7, %r6, %r7, %p;
	st.global.b32 [%rd5], %r7;
CLAMP_DONE:
	ret;
}

.visible .entry gocuda_vector_divide(
	.param .u64 a, .param .u64 b, .param .u64 output, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd2, [b];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra VDIV_DONE;
	mul.wide.u32 %rd4, %r2, 4;
	add.u64 %rd5, %rd1, %rd4;
	add.u64 %rd6, %rd2, %rd4;
	add.u64 %rd7, %rd3, %rd4;
	ld.global.f32 %f1, [%rd5];
	ld.global.f32 %f2, [%rd6];
	div.rn.f32 %f3, %f1, %f2;
	st.global.f32 [%rd7], %f3;
VDIV_DONE:
	ret;
}

.visible .entry gocuda_vector_sign_bits(
	.param .u64 input, .param .u64 output, .param .u32 n,
	.param .u32 and_mask, .param .u32 xor_mask
) {
	.reg .pred %p;
	.reg .b32 %r<8>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r5, [and_mask];
	ld.param.u32 %r6, [xor_mask];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra SIGN_BITS_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.b32 %r7, [%rd4];
	and.b32 %r7, %r7, %r5;
	xor.b32 %r7, %r7, %r6;
	st.global.b32 [%rd5], %r7;
SIGN_BITS_DONE:
	ret;
}

.visible .entry gocuda_vector_sign_bits_f64(
	.param .u64 input, .param .u64 output, .param .u32 n,
	.param .u64 and_mask, .param .u64 xor_mask
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<9>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.u64 %rd7, [and_mask];
	ld.param.u64 %rd8, [xor_mask];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra SIGN_BITS_F64_DONE;
	mul.wide.u32 %rd3, %r2, 8;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.b64 %rd6, [%rd4];
	and.b64 %rd6, %rd6, %rd7;
	xor.b64 %rd6, %rd6, %rd8;
	st.global.b64 [%rd5], %rd6;
SIGN_BITS_F64_DONE:
	ret;
}

.visible .entry gocuda_fill_float32(
	.param .u64 output, .param .u32 n, .param .b32 value
) {
	.reg .pred %p;
	.reg .b32 %r<6>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [output];
	ld.param.u32 %r1, [n];
	ld.param.b32 %r5, [value];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra FILL_DONE;
	mul.wide.u32 %rd2, %r2, 4;
	add.u64 %rd3, %rd1, %rd2;
	st.global.b32 [%rd3], %r5;
FILL_DONE:
	ret;
}

.visible .entry gocuda_sequence_float32(
	.param .u64 output, .param .u32 n, .param .f32 start, .param .f32 step
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<4>;
	.reg .f32 %f<5>;
	ld.param.u64 %rd1, [output];
	ld.param.u32 %r1, [n];
	ld.param.f32 %f1, [start];
	ld.param.f32 %f2, [step];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra SEQUENCE_DONE;
	cvt.rn.f32.u32 %f3, %r2;
	fma.rn.f32 %f4, %f3, %f2, %f1;
	mul.wide.u32 %rd2, %r2, 4;
	add.u64 %rd3, %rd1, %rd2;
	st.global.f32 [%rd3], %f4;
SEQUENCE_DONE:
	ret;
}

.visible .entry gocuda_fill_float64(
	.param .u64 output, .param .u32 n, .param .f64 value
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<4>;
	.reg .f64 %fd1;
	ld.param.u64 %rd1, [output];
	ld.param.u32 %r1, [n];
	ld.param.f64 %fd1, [value];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra FILL_F64_DONE;
	mul.wide.u32 %rd2, %r2, 8;
	add.u64 %rd3, %rd1, %rd2;
	st.global.f64 [%rd3], %fd1;
FILL_F64_DONE:
	ret;
}

.visible .entry gocuda_sequence_float64(
	.param .u64 output, .param .u32 n, .param .f64 start, .param .f64 step
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<4>;
	.reg .f64 %fd<5>;
	ld.param.u64 %rd1, [output];
	ld.param.u32 %r1, [n];
	ld.param.f64 %fd1, [start];
	ld.param.f64 %fd2, [step];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra SEQUENCE_F64_DONE;
	cvt.rn.f64.u32 %fd3, %r2;
	fma.rn.f64 %fd4, %fd3, %fd2, %fd1;
	mul.wide.u32 %rd2, %r2, 8;
	add.u64 %rd3, %rd1, %rd2;
	st.global.f64 [%rd3], %fd4;
SEQUENCE_F64_DONE:
	ret;
}

.visible .entry gocuda_saxpy(
	.param .f32 alpha, .param .u64 x, .param .u64 y, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<6>;
	.reg .f32 %f<5>;
	ld.param.f32 %f1, [alpha];
	ld.param.u64 %rd1, [x];
	ld.param.u64 %rd2, [y];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra SAXPY_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.f32 %f2, [%rd4];
	ld.global.f32 %f3, [%rd5];
	fma.rn.f32 %f4, %f1, %f2, %f3;
	st.global.f32 [%rd5], %f4;
SAXPY_DONE:
	ret;
}

.visible .entry gocuda_saxpy_f64(
	.param .f64 alpha, .param .u64 x, .param .u64 y, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<6>;
	.reg .f64 %fd<5>;
	ld.param.f64 %fd1, [alpha];
	ld.param.u64 %rd1, [x];
	ld.param.u64 %rd2, [y];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra SAXPY_F64_DONE;
	mul.wide.u32 %rd3, %r2, 8;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.f64 %fd2, [%rd4];
	ld.global.f64 %fd3, [%rd5];
	fma.rn.f64 %fd4, %fd1, %fd2, %fd3;
	st.global.f64 [%rd5], %fd4;
SAXPY_F64_DONE:
	ret;
}

.visible .entry gocuda_matmul(
	.param .u64 a, .param .u64 b, .param .u64 output,
	.param .u32 m, .param .u32 n, .param .u32 k
) {
	.reg .pred %p<4>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<9>;
	.reg .f32 %f<5>;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd2, [b];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [m];
	ld.param.u32 %r2, [n];
	ld.param.u32 %r3, [k];
	mov.u32 %r4, %tid.x;
	mov.u32 %r5, %ctaid.x;
	mov.u32 %r6, %ntid.x;
	mad.lo.u32 %r4, %r5, %r6, %r4;
	mov.u32 %r5, %tid.y;
	mov.u32 %r6, %ctaid.y;
	mov.u32 %r7, %ntid.y;
	mad.lo.u32 %r5, %r6, %r7, %r5;
	setp.ge.u32 %p1, %r5, %r1;
	setp.ge.u32 %p2, %r4, %r2;
	or.pred %p3, %p1, %p2;
	@%p3 bra MATMUL_DONE;
	mov.f32 %f1, 0f00000000;
	mov.u32 %r8, 0;
MATMUL_LOOP:
	setp.ge.u32 %p1, %r8, %r3;
	@%p1 bra MATMUL_STORE;
	mad.lo.u32 %r9, %r5, %r3, %r8;
	mad.lo.u32 %r10, %r8, %r2, %r4;
	mul.wide.u32 %rd4, %r9, 4;
	mul.wide.u32 %rd5, %r10, 4;
	add.u64 %rd6, %rd1, %rd4;
	add.u64 %rd7, %rd2, %rd5;
	ld.global.f32 %f2, [%rd6];
	ld.global.f32 %f3, [%rd7];
	fma.rn.f32 %f1, %f2, %f3, %f1;
	add.u32 %r8, %r8, 1;
	bra MATMUL_LOOP;
MATMUL_STORE:
	mad.lo.u32 %r11, %r5, %r2, %r4;
	mul.wide.u32 %rd4, %r11, 4;
	add.u64 %rd8, %rd3, %rd4;
	st.global.f32 [%rd8], %f1;
MATMUL_DONE:
	ret;
}

.visible .entry gocuda_zero(.param .u64 output) {
	.reg .b64 %rd;
	ld.param.u64 %rd, [output];
	st.global.u32 [%rd], 0;
	ret;
}

.visible .entry gocuda_set_u32(.param .u64 output, .param .u32 value) {
	.reg .b64 %rd;
	.reg .b32 %r;
	ld.param.u64 %rd, [output];
	ld.param.u32 %r, [value];
	st.global.u32 [%rd], %r;
	ret;
}

.visible .entry gocuda_set_u64(.param .u64 output, .param .u64 value) {
	.reg .b64 %rd<3>;
	ld.param.u64 %rd1, [output];
	ld.param.u64 %rd2, [value];
	st.global.u64 [%rd1], %rd2;
	ret;
}

.visible .entry gocuda_argextreme_float32(
	.param .u64 input, .param .u64 scratch, .param .u32 n, .param .u32 maximum
) {
	.shared .align 8 .b8 arg_shared[2048];
	.reg .pred %p<5>;
	.reg .b32 %r<12>;
	.reg .b64 %rd<13>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [scratch];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r6, [maximum];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r5, %r3, %r4, %r2;
	cvt.u64.u32 %rd3, %r5;
	cvt.u64.u32 %rd4, %r1;
	mov.u32 %r5, %nctaid.x;
	mul.wide.u32 %rd5, %r5, %r4;
	mov.u64 %rd6, 0xffffffffffffffff;
ARG_LOAD:
	setp.ge.u64 %p1, %rd3, %rd4;
	@%p1 bra ARG_STORE;
	mul.lo.u64 %rd7, %rd3, 4;
	add.u64 %rd8, %rd1, %rd7;
	ld.global.u32 %r7, [%rd8];
	and.b32 %r8, %r7, 0x7fffffff;
	// Numbers sort ahead of NaNs; both zero signs share a key.
	setp.gt.u32 %p1, %r8, 0x7f800000;
	@%p1 bra ARG_NAN;
	setp.eq.u32 %p2, %r8, 0;
	@%p2 mov.u32 %r7, 0;
	and.b32 %r9, %r7, 0x80000000;
	setp.ne.u32 %p2, %r9, 0;
	@%p2 not.b32 %r7, %r7;
	@!%p2 xor.b32 %r7, %r7, 0x80000000;
	setp.ne.u32 %p2, %r6, 0;
	@%p2 not.b32 %r7, %r7;
	bra ARG_KEY;
ARG_NAN:
	mov.u32 %r7, 0xffffffff;
ARG_KEY:
	// The low index bits make the first equal value win.
	cvt.u64.u32 %rd7, %r7;
	shl.b64 %rd7, %rd7, 32;
	or.b64 %rd7, %rd7, %rd3;
	min.u64 %rd6, %rd6, %rd7;
	add.u64 %rd3, %rd3, %rd5;
	bra ARG_LOAD;
ARG_STORE:
	mov.u64 %rd8, arg_shared;
	mul.wide.u32 %rd9, %r2, 8;
	add.u64 %rd9, %rd8, %rd9;
	st.shared.u64 [%rd9], %rd6;
	bar.sync 0;
	mov.u32 %r10, 128;
ARG_REDUCE:
	setp.ge.u32 %p1, %r2, %r10;
	@%p1 bra ARG_SKIP;
	mul.wide.u32 %rd10, %r10, 8;
	add.u64 %rd10, %rd9, %rd10;
	ld.shared.u64 %rd11, [%rd9];
	ld.shared.u64 %rd12, [%rd10];
	min.u64 %rd11, %rd11, %rd12;
	st.shared.u64 [%rd9], %rd11;
ARG_SKIP:
	bar.sync 0;
	shr.u32 %r10, %r10, 1;
	setp.ne.u32 %p1, %r10, 0;
	@%p1 bra ARG_REDUCE;
	setp.ne.u32 %p1, %r2, 0;
	@%p1 bra ARG_DONE;
	ld.shared.u64 %rd11, [%rd9];
	atom.global.min.u64 %rd12, [%rd2], %rd11;
ARG_DONE:
	ret;
}

.visible .entry gocuda_argextreme_float64(
	.param .u64 input, .param .u64 scratch, .param .u32 n, .param .u32 maximum
) {
	.shared .align 8 .b8 arg64_shared[2048];
	.reg .pred %p<8>;
	.reg .b32 %r<12>;
	.reg .b64 %rd<17>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [scratch];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r6, [maximum];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r5, %r3, %r4, %r2;
	cvt.u64.u32 %rd3, %r5;
	cvt.u64.u32 %rd4, %r1;
	mov.u32 %r5, %nctaid.x;
	mul.wide.u32 %rd5, %r5, %r4;
	mov.u64 %rd6, 0xffffffffffffffff;
ARG64_LOAD:
	setp.ge.u64 %p1, %rd3, %rd4;
	@%p1 bra ARG64_STORE;
	mul.lo.u64 %rd7, %rd3, 8;
	add.u64 %rd8, %rd1, %rd7;
	ld.global.u64 %rd9, [%rd8];
	and.b64 %rd10, %rd9, 0x7fffffffffffffff;
	setp.gt.u64 %p2, %rd10, 0x7ff0000000000000;
	@%p2 bra ARG64_NAN;
	setp.eq.u64 %p3, %rd10, 0;
	@%p3 mov.u64 %rd9, 0;
	and.b64 %rd11, %rd9, 0x8000000000000000;
	setp.ne.u64 %p3, %rd11, 0;
	@%p3 not.b64 %rd9, %rd9;
	@!%p3 xor.b64 %rd9, %rd9, 0x8000000000000000;
	setp.ne.u32 %p3, %r6, 0;
	@%p3 not.b64 %rd9, %rd9;
	bra ARG64_KEY;
ARG64_NAN:
	mov.u64 %rd9, 0xffffffffffffffff;
ARG64_KEY:
	min.u64 %rd6, %rd6, %rd9;
	add.u64 %rd3, %rd3, %rd5;
	bra ARG64_LOAD;
ARG64_STORE:
	mov.u64 %rd12, arg64_shared;
	mul.wide.u32 %rd13, %r2, 8;
	add.u64 %rd13, %rd12, %rd13;
	st.shared.u64 [%rd13], %rd6;
	bar.sync 0;
	mov.u32 %r10, 128;
ARG64_REDUCE:
	setp.ge.u32 %p4, %r2, %r10;
	@%p4 bra ARG64_SKIP;
	mul.wide.u32 %rd14, %r10, 8;
	add.u64 %rd14, %rd13, %rd14;
	ld.shared.u64 %rd15, [%rd13];
	ld.shared.u64 %rd16, [%rd14];
	min.u64 %rd15, %rd15, %rd16;
	st.shared.u64 [%rd13], %rd15;
ARG64_SKIP:
	bar.sync 0;
	shr.u32 %r10, %r10, 1;
	setp.ne.u32 %p4, %r10, 0;
	@%p4 bra ARG64_REDUCE;
	setp.ne.u32 %p4, %r2, 0;
	@%p4 bra ARG64_DONE;
	ld.shared.u64 %rd15, [%rd13];
	atom.global.min.u64 %rd16, [%rd2], %rd15;
ARG64_DONE:
	ret;
}

.visible .entry gocuda_argextreme_index_f64(
	.param .u64 input, .param .u64 scratch, .param .u64 output,
	.param .u32 n, .param .u32 maximum
) {
	.reg .pred %p<7>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<12>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [scratch];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r6, [maximum];
	ld.global.u64 %rd4, [%rd2];
	setp.eq.u64 %p1, %rd4, 0xffffffffffffffff;
	@%p1 bra ARG64_ALL_NAN;
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r5, %r3, %r4, %r2;
	cvt.u64.u32 %rd5, %r5;
	cvt.u64.u32 %rd6, %r1;
	mov.u32 %r5, %nctaid.x;
	mul.wide.u32 %rd7, %r5, %r4;
ARG64_FIND:
	setp.ge.u64 %p2, %rd5, %rd6;
	@%p2 bra ARG64_INDEX_DONE;
	mul.lo.u64 %rd8, %rd5, 8;
	add.u64 %rd8, %rd1, %rd8;
	ld.global.u64 %rd9, [%rd8];
	and.b64 %rd10, %rd9, 0x7fffffffffffffff;
	setp.gt.u64 %p3, %rd10, 0x7ff0000000000000;
	@%p3 bra ARG64_FIND_NAN;
	setp.eq.u64 %p4, %rd10, 0;
	@%p4 mov.u64 %rd9, 0;
	and.b64 %rd11, %rd9, 0x8000000000000000;
	setp.ne.u64 %p4, %rd11, 0;
	@%p4 not.b64 %rd9, %rd9;
	@!%p4 xor.b64 %rd9, %rd9, 0x8000000000000000;
	setp.ne.u32 %p4, %r6, 0;
	@%p4 not.b64 %rd9, %rd9;
	bra ARG64_FIND_COMPARE;
ARG64_FIND_NAN:
	mov.u64 %rd9, 0xffffffffffffffff;
ARG64_FIND_COMPARE:
	setp.ne.u64 %p5, %rd9, %rd4;
	@%p5 bra ARG64_FIND_NEXT;
	cvt.u32.u64 %r7, %rd5;
	atom.global.min.u32 %r7, [%rd3], %r7;
ARG64_FIND_NEXT:
	add.u64 %rd5, %rd5, %rd7;
	bra ARG64_FIND;
ARG64_ALL_NAN:
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	setp.eq.u32 %p6, %r2, 0;
	@!%p6 bra ARG64_INDEX_DONE;
	setp.ne.u32 %p6, %r3, 0;
	@!%p6 st.global.u32 [%rd3], 0;
ARG64_INDEX_DONE:
	ret;
}

.visible .entry gocuda_argextreme_index(.param .u64 scratch, .param .u64 output) {
	.reg .b32 %r;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [scratch];
	ld.param.u64 %rd2, [output];
	ld.global.u64 %rd3, [%rd1];
	cvt.u32.u64 %r, %rd3;
	st.global.u32 [%rd2], %r;
	ret;
}

.visible .entry gocuda_argextreme_value(
	.param .u64 input, .param .u64 index, .param .u64 value
) {
	.reg .b32 %r<3>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [index];
	ld.param.u64 %rd3, [value];
	ld.global.u32 %r1, [%rd2];
	mul.wide.u32 %rd4, %r1, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.u32 %r2, [%rd5];
	st.global.u32 [%rd3], %r2;
	ret;
}

.visible .entry gocuda_argextreme_value_f64(
	.param .u64 input, .param .u64 index, .param .u64 value
) {
	.reg .b32 %r;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [index];
	ld.param.u64 %rd3, [value];
	ld.global.u32 %r, [%rd2];
	mul.wide.u32 %rd4, %r, 8;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.u64 %rd5, [%rd5];
	st.global.u64 [%rd3], %rd5;
	ret;
}

.visible .entry gocuda_match_float32(
	.param .u64 input, .param .u64 output, .param .u32 n,
	.param .f32 value, .param .u32 find_first
) {
	.reg .pred %p<4>;
	.reg .b32 %r<7>;
	.reg .b64 %rd<5>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.f32 %f1, [value];
	ld.param.u32 %r5, [find_first];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra MATCH_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f2, [%rd4];
	setp.eq.f32 %p2, %f1, %f2;
	@!%p2 bra MATCH_DONE;
	setp.ne.u32 %p3, %r5, 0;
	@%p3 bra MATCH_FIRST;
	atom.global.add.u32 %r6, [%rd2], 1;
	bra MATCH_DONE;
MATCH_FIRST:
	atom.global.min.u32 %r6, [%rd2], %r2;
MATCH_DONE:
	ret;
}

.visible .entry gocuda_match_float64(
	.param .u64 input, .param .u64 output, .param .u32 n,
	.param .f64 value, .param .u32 find_first
) {
	.reg .pred %p<4>;
	.reg .b32 %r<7>;
	.reg .b64 %rd<5>;
	.reg .f64 %fd<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.f64 %fd1, [value];
	ld.param.u32 %r5, [find_first];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra MATCH_F64_DONE;
	mul.wide.u32 %rd3, %r2, 8;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f64 %fd2, [%rd4];
	setp.eq.f64 %p2, %fd1, %fd2;
	@!%p2 bra MATCH_F64_DONE;
	setp.ne.u32 %p3, %r5, 0;
	@%p3 bra MATCH_F64_FIRST;
	atom.global.add.u32 %r6, [%rd2], 1;
	bra MATCH_F64_DONE;
MATCH_F64_FIRST:
	atom.global.min.u32 %r6, [%rd2], %r2;
MATCH_F64_DONE:
	ret;
}

.visible .entry gocuda_mark_equal(
	.param .u64 input, .param .u64 flags, .param .u32 n, .param .f32 value
) {
	.reg .pred %p<3>;
	.reg .b32 %r<7>;
	.reg .b64 %rd<6>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [flags];
	ld.param.u32 %r1, [n];
	ld.param.f32 %f1, [value];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra MARK_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.f32 %f2, [%rd4];
	setp.eq.f32 %p2, %f1, %f2;
	selp.u32 %r5, 1, 0, %p2;
	st.global.u32 [%rd5], %r5;
MARK_DONE:
	ret;
}

.visible .entry gocuda_mark_predicate(
	.param .u64 input, .param .u64 flags, .param .u32 n, .param .u32 mode
) {
	.reg .pred %p<6>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<7>;
	.reg .f32 %f<2>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [flags];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r5, [mode];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra PREDICATE_MARK_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	setp.eq.u32 %p2, %r5, 3;
	@%p2 bra PREDICATE_INDEX_EVEN;
	setp.eq.u32 %p3, %r5, 4;
	@%p3 bra PREDICATE_INTEGER_PARITY;
	setp.eq.u32 %p3, %r5, 5;
	@%p3 bra PREDICATE_INTEGER_PARITY;
	ld.global.f32 %f1, [%rd4];
	setp.eq.u32 %p3, %r5, 1;
	@%p3 bra PREDICATE_POSITIVE;
	setp.eq.u32 %p3, %r5, 2;
	@%p3 bra PREDICATE_NEGATIVE;
	setp.neu.f32 %p4, %f1, 0f00000000;
	bra PREDICATE_STORE;
PREDICATE_POSITIVE:
	setp.gt.f32 %p4, %f1, 0f00000000;
	bra PREDICATE_STORE;
PREDICATE_NEGATIVE:
	setp.lt.f32 %p4, %f1, 0f00000000;
	bra PREDICATE_STORE;
PREDICATE_INDEX_EVEN:
	and.b32 %r6, %r2, 1;
	setp.eq.u32 %p4, %r6, 0;
	bra PREDICATE_STORE;
PREDICATE_INTEGER_PARITY:
	ld.global.f32 %f1, [%rd4];
	setp.neu.f32 %p5, %f1, %f1;
	@%p5 bra PREDICATE_INTEGER_EVEN;
	setp.lt.f32 %p5, %f1, 0fdf000000;
	@%p5 bra PREDICATE_INTEGER_EVEN;
	setp.ge.f32 %p5, %f1, 0f5f000000;
	@%p5 bra PREDICATE_INTEGER_EVEN;
	cvt.rzi.s64.f32 %rd6, %f1;
	and.b64 %rd6, %rd6, 1;
	setp.eq.u64 %p4, %rd6, 0;
	bra PREDICATE_INTEGER_MODE;
PREDICATE_INTEGER_EVEN:
	setp.eq.u32 %p4, 0, 0;
PREDICATE_INTEGER_MODE:
	setp.eq.u32 %p3, %r5, 4;
	@%p3 bra PREDICATE_STORE;
	not.pred %p4, %p4;
PREDICATE_STORE:
	selp.u32 %r7, 1, 0, %p4;
	st.global.u32 [%rd5], %r7;
PREDICATE_MARK_DONE:
	ret;
}

.visible .entry gocuda_mark_unique(
	.param .u64 input, .param .u64 flags, .param .u32 n
) {
	.reg .pred %p<4>;
	.reg .b32 %r<6>;
	.reg .b64 %rd<7>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [flags];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra UNIQUE_DONE;
	mov.u32 %r5, 1;
	setp.eq.u32 %p2, %r2, 0;
	@%p2 bra UNIQUE_STORE;
	sub.u32 %r3, %r2, 1;
	mul.wide.u32 %rd3, %r2, 4;
	mul.wide.u32 %rd4, %r3, 4;
	add.u64 %rd5, %rd1, %rd3;
	add.u64 %rd6, %rd1, %rd4;
	ld.global.f32 %f1, [%rd5];
	ld.global.f32 %f2, [%rd6];
	setp.neu.f32 %p3, %f1, %f2;
	selp.u32 %r5, 1, 0, %p3;
UNIQUE_STORE:
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd2, %rd3;
	st.global.u32 [%rd4], %r5;
UNIQUE_DONE:
	ret;
}

.visible .entry gocuda_mark_intersection_f32(
	.param .u64 input_a, .param .u64 input_b, .param .u64 flags,
	.param .u32 n, .param .u32 m
) {
	.reg .pred %p<5>;
	.reg .b32 %r<10>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [input_a];
	ld.param.u64 %rd2, [input_b];
	ld.param.u64 %rd3, [flags];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r2, [m];
	mov.u32 %r3, %tid.x;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ntid.x;
	mad.lo.u32 %r3, %r4, %r5, %r3;
	setp.ge.u32 %p1, %r3, %r1;
	@%p1 bra INTERSECTION_DONE;
	mul.wide.u32 %rd4, %r3, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.f32 %f1, [%rd5];
	setp.eq.u32 %p2, %r3, 0;
	@%p2 bra INTERSECTION_SEARCH_INIT;
	sub.u32 %r6, %r3, 1;
	mul.wide.u32 %rd6, %r6, 4;
	add.u64 %rd6, %rd1, %rd6;
	ld.global.f32 %f2, [%rd6];
	setp.eq.f32 %p3, %f1, %f2;
	@%p3 bra INTERSECTION_STORE_ZERO;
INTERSECTION_SEARCH_INIT:
	mov.u32 %r6, 0;
	mov.u32 %r7, %r2;
INTERSECTION_SEARCH:
	setp.ge.u32 %p2, %r6, %r7;
	@%p2 bra INTERSECTION_SEARCH_DONE;
	sub.u32 %r8, %r7, %r6;
	shr.u32 %r8, %r8, 1;
	add.u32 %r8, %r8, %r6;
	mul.wide.u32 %rd6, %r8, 4;
	add.u64 %rd6, %rd2, %rd6;
	ld.global.f32 %f2, [%rd6];
	setp.lt.f32 %p3, %f2, %f1;
	@%p3 bra INTERSECTION_SEARCH_RIGHT;
	mov.u32 %r7, %r8;
	bra INTERSECTION_SEARCH;
INTERSECTION_SEARCH_RIGHT:
	add.u32 %r6, %r8, 1;
	bra INTERSECTION_SEARCH;
INTERSECTION_SEARCH_DONE:
	mov.u32 %r9, 0;
	setp.ge.u32 %p2, %r6, %r2;
	@%p2 bra INTERSECTION_STORE;
	mul.wide.u32 %rd6, %r6, 4;
	add.u64 %rd6, %rd2, %rd6;
	ld.global.f32 %f2, [%rd6];
	setp.eq.f32 %p3, %f1, %f2;
	selp.u32 %r9, 1, 0, %p3;
	bra INTERSECTION_STORE;
INTERSECTION_STORE_ZERO:
	mov.u32 %r9, 0;
INTERSECTION_STORE:
	add.u64 %rd7, %rd3, %rd4;
	st.global.u32 [%rd7], %r9;
INTERSECTION_DONE:
	ret;
}

.visible .entry gocuda_mark_equal_f64(
	.param .u64 input, .param .u64 flags, .param .u32 n, .param .f64 value
) {
	.reg .pred %p<3>;
	.reg .b32 %r<6>;
	.reg .b64 %rd<7>;
	.reg .f64 %fd<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [flags];
	ld.param.u32 %r1, [n];
	ld.param.f64 %fd1, [value];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra MARK_F64_DONE;
	mul.wide.u32 %rd3, %r2, 8;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f64 %fd2, [%rd4];
	setp.eq.f64 %p2, %fd1, %fd2;
	selp.u32 %r5, 1, 0, %p2;
	mul.wide.u32 %rd5, %r2, 4;
	add.u64 %rd6, %rd2, %rd5;
	st.global.u32 [%rd6], %r5;
MARK_F64_DONE:
	ret;
}

.visible .entry gocuda_mark_unique_f64(
	.param .u64 input, .param .u64 flags, .param .u32 n
) {
	.reg .pred %p<4>;
	.reg .b32 %r<6>;
	.reg .b64 %rd<7>;
	.reg .f64 %fd<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [flags];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra UNIQUE_F64_DONE;
	mov.u32 %r5, 1;
	setp.eq.u32 %p2, %r2, 0;
	@%p2 bra UNIQUE_F64_STORE;
	sub.u32 %r3, %r2, 1;
	mul.wide.u32 %rd3, %r2, 8;
	mul.wide.u32 %rd4, %r3, 8;
	add.u64 %rd5, %rd1, %rd3;
	add.u64 %rd6, %rd1, %rd4;
	ld.global.f64 %fd1, [%rd5];
	ld.global.f64 %fd2, [%rd6];
	setp.neu.f64 %p3, %fd1, %fd2;
	selp.u32 %r5, 1, 0, %p3;
UNIQUE_F64_STORE:
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd2, %rd3;
	st.global.u32 [%rd4], %r5;
UNIQUE_F64_DONE:
	ret;
}

.visible .entry gocuda_scan_block_u32(
	.param .u64 input, .param .u64 output, .param .u32 n,
	.param .u32 gather, .param .u32 source_length
) {
	.shared .align 4 .b8 data[4096];
	.reg .pred %p<4>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r2, [gather];
	ld.param.u32 %r13, [source_length];
	mov.u32 %r3, %tid.x;
	mov.u32 %r9, %ctaid.x;
	mul.lo.u32 %r10, %r9, 1024;
	add.u32 %r11, %r10, %r3;
	sub.u32 %r12, %r1, %r10;
	min.u32 %r12, %r12, 1024;
	mul.lo.u32 %r4, %r3, 4;
	mov.u32 %r5, data;
	add.u32 %r5, %r5, %r4;
	mov.u32 %r14, %r11;
	setp.eq.u32 %p2, %r2, 0;
	@%p2 bra UINT_SCAN_SOURCE;
	add.u32 %r14, %r11, 1;
	mul.lo.u32 %r14, %r14, 1024;
	sub.u32 %r14, %r14, 1;
	sub.u32 %r15, %r13, 1;
	min.u32 %r14, %r14, %r15;
UINT_SCAN_SOURCE:
	mov.u32 %r8, 0;
	setp.lt.u32 %p1, %r3, %r12;
	mul.wide.u32 %rd3, %r14, 4;
	add.u64 %rd4, %rd1, %rd3;
	@%p1 ld.global.u32 %r8, [%rd4];
	st.shared.u32 [%r5], %r8;
	bar.sync 0;
	mov.u32 %r6, 1;
UINT_SCAN_LOOP:
	setp.ge.u32 %p2, %r6, %r12;
	@%p2 bra UINT_SCAN_END;
	ld.shared.u32 %r8, [%r5];
	setp.lt.u32 %p2, %r3, %r6;
	@%p2 bra UINT_SCAN_NEXT;
	mul.lo.u32 %r7, %r6, 4;
	sub.u32 %r7, %r5, %r7;
	ld.shared.u32 %r14, [%r7];
	add.u32 %r8, %r8, %r14;
UINT_SCAN_NEXT:
	bar.sync 0;
	st.shared.u32 [%r5], %r8;
	bar.sync 0;
	shl.b32 %r6, %r6, 1;
	bra UINT_SCAN_LOOP;
UINT_SCAN_END:
	@!%p1 bra UINT_SCAN_DONE;
	ld.shared.u32 %r8, [%r5];
	mul.wide.u32 %rd3, %r11, 4;
	add.u64 %rd5, %rd2, %rd3;
	st.global.u32 [%rd5], %r8;
UINT_SCAN_DONE:
	ret;
}

.visible .entry gocuda_scan_add_offsets_u32(
	.param .u64 output, .param .u64 offsets, .param .u32 n
) {
	.reg .pred %p<3>;
	.reg .b32 %r<7>;
	.reg .b64 %rd<7>;
	ld.param.u64 %rd1, [output];
	ld.param.u64 %rd2, [offsets];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %ctaid.x;
	setp.eq.u32 %p1, %r2, 0;
	@%p1 bra UINT_OFFSET_DONE;
	mov.u32 %r3, %tid.x;
	mad.lo.u32 %r3, %r2, 1024, %r3;
	setp.ge.u32 %p2, %r3, %r1;
	@%p2 bra UINT_OFFSET_DONE;
	sub.u32 %r4, %r2, 1;
	mul.wide.u32 %rd3, %r3, 4;
	mul.wide.u32 %rd4, %r4, 4;
	add.u64 %rd5, %rd1, %rd3;
	add.u64 %rd6, %rd2, %rd4;
	ld.global.u32 %r5, [%rd5];
	ld.global.u32 %r6, [%rd6];
	add.u32 %r5, %r5, %r6;
	st.global.u32 [%rd5], %r5;
UINT_OFFSET_DONE:
	ret;
}

.visible .entry gocuda_scan_u32(
	.param .u64 input, .param .u64 output, .param .u32 n, .param .u32 offset
) {
	.reg .pred %p<3>;
	.reg .b32 %r<9>;
	.reg .b64 %rd<7>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r5, [offset];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra USCAN_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.u32 %r6, [%rd4];
	setp.lt.u32 %p2, %r2, %r5;
	@%p2 bra USCAN_STORE;
	sub.u32 %r7, %r2, %r5;
	mul.wide.u32 %rd5, %r7, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.u32 %r8, [%rd6];
	add.u32 %r6, %r6, %r8;
USCAN_STORE:
	add.u64 %rd4, %rd2, %rd3;
	st.global.u32 [%rd4], %r6;
USCAN_DONE:
	ret;
}

.visible .entry gocuda_scatter_equal(
	.param .u64 input, .param .u64 prefix, .param .u64 output,
	.param .u64 count, .param .u32 n, .param .f32 value, .param .u32 partition
) {
	.reg .pred %p<5>;
	.reg .b32 %r<12>;
	.reg .b64 %rd<11>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [prefix];
	ld.param.u64 %rd3, [output];
	ld.param.u64 %rd4, [count];
	ld.param.u32 %r1, [n];
	ld.param.f32 %f1, [value];
	ld.param.u32 %r5, [partition];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SCATTER_DONE;
	mul.wide.u32 %rd5, %r2, 4;
	add.u64 %rd6, %rd1, %rd5;
	add.u64 %rd7, %rd2, %rd5;
	ld.global.u32 %r6, [%rd6];
	ld.global.u32 %r7, [%rd7];
	sub.u32 %r8, %r1, 1;
	mul.wide.u32 %rd8, %r8, 4;
	add.u64 %rd9, %rd2, %rd8;
	ld.global.u32 %r9, [%rd9];
	setp.eq.u32 %p2, %r2, %r8;
	@%p2 st.global.u32 [%rd4], %r9;
	mov.b32 %f2, %r6;
	setp.eq.f32 %p3, %f1, %f2;
	@%p3 bra SCATTER_MATCH;
	setp.eq.u32 %p4, %r5, 0;
	@%p4 bra SCATTER_DONE;
	sub.u32 %r10, %r2, %r7;
	add.u32 %r10, %r10, %r9;
	bra SCATTER_STORE;
SCATTER_MATCH:
	sub.u32 %r10, %r7, 1;
SCATTER_STORE:
	mul.wide.u32 %rd10, %r10, 4;
	add.u64 %rd10, %rd3, %rd10;
	st.global.u32 [%rd10], %r6;
SCATTER_DONE:
	ret;
}

.visible .entry gocuda_scatter_predicate(
	.param .u64 input, .param .u64 prefix, .param .u64 output,
	.param .u64 count, .param .u32 n, .param .u32 partition
) {
	.reg .pred %p<6>;
	.reg .b32 %r<14>;
	.reg .b64 %rd<13>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [prefix];
	ld.param.u64 %rd3, [output];
	ld.param.u64 %rd4, [count];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r5, [partition];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra PREDICATE_SCATTER_DONE;
	mul.wide.u32 %rd5, %r2, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.global.u32 %r6, [%rd6];
	sub.u32 %r7, %r1, 1;
	mul.wide.u32 %rd7, %r7, 4;
	add.u64 %rd8, %rd2, %rd7;
	ld.global.u32 %r9, [%rd8];
	setp.eq.u32 %p2, %r2, %r7;
	@%p2 st.global.u32 [%rd4], %r9;
	setp.eq.u32 %p3, %r2, 0;
	@%p3 bra PREDICATE_PREVIOUS_ZERO;
	sub.u32 %r8, %r2, 1;
	mul.wide.u32 %rd9, %r8, 4;
	add.u64 %rd10, %rd2, %rd9;
	ld.global.u32 %r10, [%rd10];
	bra PREDICATE_CLASSIFY;
PREDICATE_PREVIOUS_ZERO:
	mov.u32 %r10, 0;
PREDICATE_CLASSIFY:
	setp.gt.u32 %p4, %r6, %r10;
	@%p4 bra PREDICATE_SELECTED;
	setp.eq.u32 %p5, %r5, 0;
	@%p5 bra PREDICATE_SCATTER_DONE;
	sub.u32 %r11, %r2, %r6;
	add.u32 %r11, %r11, %r9;
	bra PREDICATE_SCATTER_STORE;
PREDICATE_SELECTED:
	sub.u32 %r11, %r6, 1;
PREDICATE_SCATTER_STORE:
	mul.wide.u32 %rd11, %r11, 4;
	add.u64 %rd11, %rd3, %rd11;
	add.u64 %rd12, %rd1, %rd5;
	ld.global.u32 %r12, [%rd12];
	st.global.u32 [%rd11], %r12;
PREDICATE_SCATTER_DONE:
	ret;
}

.visible .entry gocuda_merge_rank_f32(
	.param .u64 input_a, .param .u64 input_b, .param .u64 output,
	.param .u32 n_a, .param .u32 n_b, .param .u32 total
) {
	.reg .pred %p<5>;
	.reg .b32 %r<12>;
	.reg .b64 %rd<7>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [input_a];
	ld.param.u64 %rd2, [input_b];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [n_a];
	ld.param.u32 %r2, [n_b];
	ld.param.u32 %r3, [total];
	mov.u32 %r4, %tid.x;
	mov.u32 %r10, %ctaid.x;
	mov.u32 %r11, %ntid.x;
	mad.lo.u32 %r4, %r10, %r11, %r4;
	setp.ge.u32 %p1, %r4, %r3;
	@%p1 bra MERGE_RANK_DONE;
	setp.lt.u32 %p2, %r4, %r1;
	@%p2 bra MERGE_RANK_LEFT;
	sub.u32 %r8, %r4, %r1;
	mul.wide.u32 %rd4, %r8, 4;
	add.u64 %rd5, %rd2, %rd4;
	ld.global.f32 %f1, [%rd5];
	mov.u32 %r5, 0;
	mov.u32 %r6, %r1;
MERGE_RANK_RIGHT_SEARCH:
	setp.ge.u32 %p3, %r5, %r6;
	@%p3 bra MERGE_RANK_RIGHT_STORE;
	add.u32 %r7, %r5, %r6;
	shr.u32 %r7, %r7, 1;
	mul.wide.u32 %rd6, %r7, 4;
	add.u64 %rd6, %rd1, %rd6;
	ld.global.f32 %f2, [%rd6];
	setp.lt.f32 %p4, %f1, %f2;
	@%p4 bra MERGE_RANK_RIGHT_LOWER;
	add.u32 %r5, %r7, 1;
	bra MERGE_RANK_RIGHT_SEARCH;
MERGE_RANK_RIGHT_LOWER:
	mov.u32 %r6, %r7;
	bra MERGE_RANK_RIGHT_SEARCH;
MERGE_RANK_RIGHT_STORE:
	add.u32 %r9, %r8, %r5;
	mul.wide.u32 %rd6, %r9, 4;
	add.u64 %rd6, %rd3, %rd6;
	ld.global.b32 %r10, [%rd5];
	st.global.b32 [%rd6], %r10;
	bra MERGE_RANK_DONE;
MERGE_RANK_LEFT:
	mul.wide.u32 %rd4, %r4, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.f32 %f1, [%rd5];
	mov.u32 %r5, 0;
	mov.u32 %r6, %r2;
MERGE_RANK_LEFT_SEARCH:
	setp.ge.u32 %p3, %r5, %r6;
	@%p3 bra MERGE_RANK_LEFT_STORE;
	add.u32 %r7, %r5, %r6;
	shr.u32 %r7, %r7, 1;
	mul.wide.u32 %rd6, %r7, 4;
	add.u64 %rd6, %rd2, %rd6;
	ld.global.f32 %f2, [%rd6];
	setp.lt.f32 %p4, %f2, %f1;
	@%p4 bra MERGE_RANK_LEFT_UPPER;
	mov.u32 %r6, %r7;
	bra MERGE_RANK_LEFT_SEARCH;
MERGE_RANK_LEFT_UPPER:
	add.u32 %r5, %r7, 1;
	bra MERGE_RANK_LEFT_SEARCH;
MERGE_RANK_LEFT_STORE:
	add.u32 %r9, %r4, %r5;
	mul.wide.u32 %rd6, %r9, 4;
	add.u64 %rd6, %rd3, %rd6;
	ld.global.b32 %r10, [%rd5];
	st.global.b32 [%rd6], %r10;
MERGE_RANK_DONE:
	ret;
}

.visible .entry gocuda_scatter_equal_f64(
	.param .u64 input, .param .u64 prefix, .param .u64 output,
	.param .u64 count, .param .u32 n, .param .f64 value, .param .u32 partition
) {
	.reg .pred %p<5>;
	.reg .b32 %r<11>;
	.reg .b64 %rd<12>;
	.reg .f64 %fd<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [prefix];
	ld.param.u64 %rd3, [output];
	ld.param.u64 %rd4, [count];
	ld.param.u32 %r1, [n];
	ld.param.f64 %fd1, [value];
	ld.param.u32 %r5, [partition];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SCATTER_F64_DONE;
	mul.wide.u32 %rd5, %r2, 8;
	mul.wide.u32 %rd6, %r2, 4;
	add.u64 %rd7, %rd1, %rd5;
	add.u64 %rd8, %rd2, %rd6;
	ld.global.f64 %fd2, [%rd7];
	ld.global.u32 %r6, [%rd8];
	sub.u32 %r8, %r1, 1;
	mul.wide.u32 %rd9, %r8, 4;
	add.u64 %rd10, %rd2, %rd9;
	ld.global.u32 %r9, [%rd10];
	setp.eq.u32 %p2, %r2, %r8;
	@%p2 st.global.u32 [%rd4], %r9;
	setp.eq.f64 %p3, %fd1, %fd2;
	@%p3 bra SCATTER_F64_MATCH;
	setp.eq.u32 %p4, %r5, 0;
	@%p4 bra SCATTER_F64_DONE;
	sub.u32 %r10, %r2, %r6;
	add.u32 %r10, %r10, %r9;
	bra SCATTER_F64_STORE;
SCATTER_F64_MATCH:
	sub.u32 %r10, %r6, 1;
SCATTER_F64_STORE:
	mul.wide.u32 %rd11, %r10, 8;
	add.u64 %rd11, %rd3, %rd11;
	st.global.f64 [%rd11], %fd2;
SCATTER_F64_DONE:
	ret;
}

.visible .entry gocuda_set_union_u32(
	.param .u64 input_a, .param .u64 input_b, .param .u64 merged,
	.param .u64 flags, .param .u32 n, .param .u32 m, .param .u32 symmetric
) {
	.reg .pred %p<4>;
	.reg .b32 %r<20>;
	.reg .b64 %rd<10>;
	ld.param.u64 %rd1, [input_a];
	ld.param.u64 %rd2, [input_b];
	ld.param.u64 %rd3, [merged];
	ld.param.u64 %rd4, [flags];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r2, [m];
	ld.param.u32 %r19, [symmetric];
	mov.u32 %r3, %tid.x;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ntid.x;
	mad.lo.u32 %r3, %r4, %r5, %r3;
	add.u32 %r4, %r1, %r2;
	setp.ge.u32 %p1, %r3, %r4;
	@%p1 bra UNION_DONE;
	setp.ge.u32 %p1, %r3, %r1;
	@%p1 bra UNION_B;
	mul.wide.u32 %rd5, %r3, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.u32 %r6, [%rd6];
	mov.u32 %r7, 0;
	mov.u32 %r8, %r2;
UNION_A_LOWER_B:
	setp.ge.u32 %p1, %r7, %r8;
	@%p1 bra UNION_A_STORE;
	sub.u32 %r9, %r8, %r7;
	shr.u32 %r9, %r9, 1;
	add.u32 %r9, %r9, %r7;
	mul.wide.u32 %rd7, %r9, 4;
	add.u64 %rd8, %rd2, %rd7;
	ld.global.u32 %r10, [%rd8];
	setp.lt.u32 %p2, %r10, %r6;
	add.u32 %r11, %r9, 1;
	selp.u32 %r7, %r11, %r7, %p2;
	selp.u32 %r8, %r8, %r9, %p2;
	bra UNION_A_LOWER_B;
UNION_A_STORE:
	add.u32 %r12, %r3, %r7;
	mul.wide.u32 %rd7, %r12, 4;
	add.u64 %rd8, %rd3, %rd7;
	st.global.u32 [%rd8], %r6;
	mov.u32 %r17, 1;
	setp.eq.u32 %p1, %r19, 0;
	@%p1 bra UNION_A_FLAG;
	mov.u32 %r14, %r7;
	mov.u32 %r8, %r2;
UNION_A_UPPER_B:
	setp.ge.u32 %p1, %r7, %r8;
	@%p1 bra UNION_A_UPPER_B_DONE;
	sub.u32 %r9, %r8, %r7;
	shr.u32 %r9, %r9, 1;
	add.u32 %r9, %r9, %r7;
	mul.wide.u32 %rd5, %r9, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.global.u32 %r10, [%rd6];
	setp.le.u32 %p2, %r10, %r6;
	add.u32 %r11, %r9, 1;
	selp.u32 %r7, %r11, %r7, %p2;
	selp.u32 %r8, %r8, %r9, %p2;
	bra UNION_A_UPPER_B;
UNION_A_UPPER_B_DONE:
	sub.u32 %r15, %r7, %r14;
	mov.u32 %r7, 0;
	mov.u32 %r8, %r3;
UNION_A_LOWER_A:
	setp.ge.u32 %p1, %r7, %r8;
	@%p1 bra UNION_A_LOWER_A_DONE;
	sub.u32 %r9, %r8, %r7;
	shr.u32 %r9, %r9, 1;
	add.u32 %r9, %r9, %r7;
	mul.wide.u32 %rd5, %r9, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.u32 %r10, [%rd6];
	setp.lt.u32 %p2, %r10, %r6;
	add.u32 %r11, %r9, 1;
	selp.u32 %r7, %r11, %r7, %p2;
	selp.u32 %r8, %r8, %r9, %p2;
	bra UNION_A_LOWER_A;
UNION_A_LOWER_A_DONE:
	sub.u32 %r16, %r3, %r7;
	setp.ge.u32 %p1, %r16, %r15;
	selp.u32 %r17, 1, 0, %p1;
UNION_A_FLAG:
	add.u64 %rd9, %rd4, %rd7;
	st.global.u32 [%rd9], %r17;
	bra UNION_DONE;
UNION_B:
	sub.u32 %r3, %r3, %r1;
	mul.wide.u32 %rd5, %r3, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.global.u32 %r6, [%rd6];
	mov.u32 %r7, 0;
	mov.u32 %r8, %r1;
UNION_B_LOWER_A:
	setp.ge.u32 %p1, %r7, %r8;
	@%p1 bra UNION_B_LOWER_A_DONE;
	sub.u32 %r9, %r8, %r7;
	shr.u32 %r9, %r9, 1;
	add.u32 %r9, %r9, %r7;
	mul.wide.u32 %rd7, %r9, 4;
	add.u64 %rd8, %rd1, %rd7;
	ld.global.u32 %r10, [%rd8];
	setp.lt.u32 %p2, %r10, %r6;
	add.u32 %r11, %r9, 1;
	selp.u32 %r7, %r11, %r7, %p2;
	selp.u32 %r8, %r8, %r9, %p2;
	bra UNION_B_LOWER_A;
UNION_B_LOWER_A_DONE:
	mov.u32 %r14, %r7;
	mov.u32 %r8, %r1;
UNION_B_UPPER_A:
	setp.ge.u32 %p1, %r7, %r8;
	@%p1 bra UNION_B_UPPER_A_DONE;
	sub.u32 %r9, %r8, %r7;
	shr.u32 %r9, %r9, 1;
	add.u32 %r9, %r9, %r7;
	mul.wide.u32 %rd7, %r9, 4;
	add.u64 %rd8, %rd1, %rd7;
	ld.global.u32 %r10, [%rd8];
	setp.le.u32 %p2, %r10, %r6;
	add.u32 %r11, %r9, 1;
	selp.u32 %r7, %r11, %r7, %p2;
	selp.u32 %r8, %r8, %r9, %p2;
	bra UNION_B_UPPER_A;
UNION_B_UPPER_A_DONE:
	sub.u32 %r15, %r7, %r14;
	mov.u32 %r18, %r7;
	mov.u32 %r7, 0;
	mov.u32 %r8, %r3;
UNION_B_LOWER_B:
	setp.ge.u32 %p1, %r7, %r8;
	@%p1 bra UNION_B_LOWER_B_DONE;
	sub.u32 %r9, %r8, %r7;
	shr.u32 %r9, %r9, 1;
	add.u32 %r9, %r9, %r7;
	mul.wide.u32 %rd7, %r9, 4;
	add.u64 %rd8, %rd2, %rd7;
	ld.global.u32 %r10, [%rd8];
	setp.lt.u32 %p2, %r10, %r6;
	add.u32 %r11, %r9, 1;
	selp.u32 %r7, %r11, %r7, %p2;
	selp.u32 %r8, %r8, %r9, %p2;
	bra UNION_B_LOWER_B;
UNION_B_LOWER_B_DONE:
	sub.u32 %r16, %r3, %r7;
	setp.ge.u32 %p1, %r16, %r15;
	selp.u32 %r17, 1, 0, %p1;
	add.u32 %r12, %r18, %r3;
	mul.wide.u32 %rd7, %r12, 4;
	add.u64 %rd8, %rd3, %rd7;
	st.global.u32 [%rd8], %r6;
	add.u64 %rd9, %rd4, %rd7;
	st.global.u32 [%rd9], %r17;
UNION_DONE:
	ret;
}

.visible .entry gocuda_set_mark_u32(
	.param .u64 input_a, .param .u64 input_b, .param .u64 flags,
	.param .u32 n, .param .u32 m, .param .u32 difference
) {
	.reg .pred %p<4>;
	.reg .b32 %r<19>;
	.reg .b64 %rd<9>;
	ld.param.u64 %rd1, [input_a];
	ld.param.u64 %rd2, [input_b];
	ld.param.u64 %rd3, [flags];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r5, [m];
	ld.param.u32 %r6, [difference];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SET_MARK_DONE;
	mul.wide.u32 %rd4, %r2, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.u32 %r7, [%rd5];
	mov.u32 %r8, 0;
	mov.u32 %r9, %r2;
SET_LOWER_A:
	setp.ge.u32 %p1, %r8, %r9;
	@%p1 bra SET_LOWER_A_DONE;
	sub.u32 %r10, %r9, %r8;
	shr.u32 %r10, %r10, 1;
	add.u32 %r10, %r10, %r8;
	mul.wide.u32 %rd6, %r10, 4;
	add.u64 %rd7, %rd1, %rd6;
	ld.global.u32 %r11, [%rd7];
	setp.lt.u32 %p2, %r11, %r7;
	add.u32 %r12, %r10, 1;
	selp.u32 %r8, %r12, %r8, %p2;
	selp.u32 %r9, %r9, %r10, %p2;
	bra SET_LOWER_A;
SET_LOWER_A_DONE:
	sub.u32 %r13, %r2, %r8;
	mov.u32 %r8, 0;
	mov.u32 %r9, %r5;
SET_LOWER_B:
	setp.ge.u32 %p1, %r8, %r9;
	@%p1 bra SET_LOWER_B_DONE;
	sub.u32 %r10, %r9, %r8;
	shr.u32 %r10, %r10, 1;
	add.u32 %r10, %r10, %r8;
	mul.wide.u32 %rd6, %r10, 4;
	add.u64 %rd7, %rd2, %rd6;
	ld.global.u32 %r11, [%rd7];
	setp.lt.u32 %p2, %r11, %r7;
	add.u32 %r12, %r10, 1;
	selp.u32 %r8, %r12, %r8, %p2;
	selp.u32 %r9, %r9, %r10, %p2;
	bra SET_LOWER_B;
SET_LOWER_B_DONE:
	mov.u32 %r14, %r8;
	mov.u32 %r9, %r5;
SET_UPPER_B:
	setp.ge.u32 %p1, %r8, %r9;
	@%p1 bra SET_UPPER_B_DONE;
	sub.u32 %r10, %r9, %r8;
	shr.u32 %r10, %r10, 1;
	add.u32 %r10, %r10, %r8;
	mul.wide.u32 %rd6, %r10, 4;
	add.u64 %rd7, %rd2, %rd6;
	ld.global.u32 %r11, [%rd7];
	setp.le.u32 %p2, %r11, %r7;
	add.u32 %r12, %r10, 1;
	selp.u32 %r8, %r12, %r8, %p2;
	selp.u32 %r9, %r9, %r10, %p2;
	bra SET_UPPER_B;
SET_UPPER_B_DONE:
	sub.u32 %r15, %r8, %r14;
	setp.lt.u32 %p2, %r13, %r15;
	selp.u32 %r16, 1, 0, %p2;
	xor.b32 %r16, %r16, %r6;
	add.u64 %rd8, %rd3, %rd4;
	st.global.u32 [%rd8], %r16;
SET_MARK_DONE:
	ret;
}

.visible .entry gocuda_scatter_marked_u32(
	.param .u64 input, .param .u64 prefix, .param .u64 output,
	.param .u64 count, .param .u32 n
) {
	.reg .pred %p<4>;
	.reg .b32 %r<10>;
	.reg .b64 %rd<10>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [prefix];
	ld.param.u64 %rd3, [output];
	ld.param.u64 %rd4, [count];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SET_SCATTER_DONE;
	mul.wide.u32 %rd5, %r2, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.global.u32 %r5, [%rd6];
	sub.u32 %r6, %r1, 1;
	setp.eq.u32 %p2, %r2, %r6;
	@%p2 st.global.u32 [%rd4], %r5;
	mov.u32 %r7, 0;
	setp.eq.u32 %p2, %r2, 0;
	@%p2 bra SET_SCATTER_COMPARE;
	sub.u64 %rd7, %rd6, 4;
	ld.global.u32 %r7, [%rd7];
SET_SCATTER_COMPARE:
	setp.eq.u32 %p3, %r5, %r7;
	@%p3 bra SET_SCATTER_DONE;
	add.u64 %rd8, %rd1, %rd5;
	ld.global.u32 %r8, [%rd8];
	sub.u32 %r9, %r5, 1;
	mul.wide.u32 %rd9, %r9, 4;
	add.u64 %rd9, %rd3, %rd9;
	st.global.u32 [%rd9], %r8;
SET_SCATTER_DONE:
	ret;
}

.visible .entry gocuda_scatter_unique(
	.param .u64 input, .param .u64 prefix, .param .u64 output,
	.param .u64 count, .param .u32 n
) {
	.reg .pred %p<4>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<9>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [prefix];
	ld.param.u64 %rd3, [output];
	ld.param.u64 %rd4, [count];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra UNIQUE_SCATTER_DONE_F32;
	mul.wide.u32 %rd5, %r2, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.global.u32 %r5, [%rd6];
	mul.wide.u32 %rd7, %r2, 4;
	add.u64 %rd8, %rd1, %rd7;
	ld.global.f32 %f1, [%rd8];
	sub.u32 %r6, %r1, 1;
	setp.eq.u32 %p2, %r2, %r6;
	@%p2 st.global.u32 [%rd4], %r5;
	setp.eq.u32 %p2, %r2, 0;
	@%p2 bra UNIQUE_SCATTER_STORE_F32;
	sub.u32 %r7, %r2, 1;
	mul.wide.u32 %rd7, %r7, 4;
	add.u64 %rd8, %rd1, %rd7;
	ld.global.f32 %f2, [%rd8];
	setp.eq.f32 %p3, %f1, %f2;
	@%p3 bra UNIQUE_SCATTER_DONE_F32;
UNIQUE_SCATTER_STORE_F32:
	sub.u32 %r6, %r5, 1;
	mul.wide.u32 %rd7, %r6, 4;
	add.u64 %rd7, %rd3, %rd7;
	st.global.f32 [%rd7], %f1;
UNIQUE_SCATTER_DONE_F32:
	ret;
}

.visible .entry gocuda_scatter_unique_f64(
	.param .u64 input, .param .u64 prefix, .param .u64 output,
	.param .u64 count, .param .u32 n
) {
	.reg .pred %p<4>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<9>;
	.reg .f64 %fd<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [prefix];
	ld.param.u64 %rd3, [output];
	ld.param.u64 %rd4, [count];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra UNIQUE_SCATTER_DONE;
	mul.wide.u32 %rd5, %r2, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.global.u32 %r5, [%rd6];
	mul.wide.u32 %rd7, %r2, 8;
	add.u64 %rd8, %rd1, %rd7;
	ld.global.f64 %fd1, [%rd8];
	sub.u32 %r6, %r1, 1;
	setp.eq.u32 %p2, %r2, %r6;
	@%p2 st.global.u32 [%rd4], %r5;
	setp.eq.u32 %p2, %r2, 0;
	@%p2 bra UNIQUE_SCATTER_STORE;
	sub.u32 %r7, %r2, 1;
	mul.wide.u32 %rd7, %r7, 8;
	add.u64 %rd8, %rd1, %rd7;
	ld.global.f64 %fd2, [%rd8];
	setp.eq.f64 %p3, %fd1, %fd2;
	@%p3 bra UNIQUE_SCATTER_DONE;
UNIQUE_SCATTER_STORE:
	sub.u32 %r6, %r5, 1;
	mul.wide.u32 %rd7, %r6, 8;
	add.u64 %rd7, %rd3, %rd7;
	st.global.f64 [%rd7], %fd1;
UNIQUE_SCATTER_DONE:
	ret;
}

.visible .entry gocuda_sum(
	.param .u64 input, .param .u64 output, .param .u32 n
) {
	.shared .align 4 .b8 sum_shared[1024];
	.reg .pred %p;
	.reg .b32 %r<10>;
	.reg .b64 %rd<11>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r5, %r3, %r4, %r2;
	cvt.u64.u32 %rd10, %r5;
	cvt.u64.u32 %rd8, %r1;
	mov.u32 %r5, %nctaid.x;
	mul.wide.u32 %rd9, %r5, %r4;
	mov.f32 %f1, 0f00000000;
SUM_LOAD:
	setp.ge.u64 %p, %rd10, %rd8;
	@%p bra SUM_STORE;
	mul.lo.u64 %rd3, %rd10, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f2, [%rd4];
	add.rn.f32 %f1, %f1, %f2;
	add.u64 %rd10, %rd10, %rd9;
	bra SUM_LOAD;
SUM_STORE:
	mov.u64 %rd5, sum_shared;
	mul.wide.u32 %rd6, %r2, 4;
	add.u64 %rd6, %rd5, %rd6;
	st.shared.f32 [%rd6], %f1;
	bar.sync 0;
	mov.u32 %r6, 128;
SUM_LOOP:
	setp.ge.u32 %p, %r2, %r6;
	@%p bra SUM_SKIP;
	mul.wide.u32 %rd7, %r6, 4;
	add.u64 %rd7, %rd6, %rd7;
	ld.shared.f32 %f1, [%rd6];
	ld.shared.f32 %f2, [%rd7];
	add.rn.f32 %f1, %f1, %f2;
	st.shared.f32 [%rd6], %f1;
SUM_SKIP:
	bar.sync 0;
	shr.u32 %r6, %r6, 1;
	setp.ne.u32 %p, %r6, 0;
	@%p bra SUM_LOOP;
	setp.ne.u32 %p, %r2, 0;
	@%p bra SUM_DONE;
	ld.shared.f32 %f1, [%rd6];
	// A CAS loop preserves subnormals, unlike global float32 atomic add.
	atom.global.cas.b32 %r7, [%rd2], 0, 0;
SUM_ATOMIC:
	mov.b32 %f2, %r7;
	add.rn.f32 %f3, %f2, %f1;
	mov.b32 %r8, %f3;
	atom.global.cas.b32 %r9, [%rd2], %r7, %r8;
	setp.ne.u32 %p, %r9, %r7;
	mov.b32 %r7, %r9;
	@%p bra SUM_ATOMIC;
SUM_DONE:
	ret;
}

.visible .entry gocuda_sum_f64(
	.param .u64 input, .param .u64 output, .param .u32 n
) {
	.shared .align 8 .b8 sum_shared_f64[2048];
	.reg .pred %p;
	.reg .b32 %r<10>;
	.reg .b64 %rd<10>;
	.reg .f64 %fd<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r5, %r3, %r4, %r2;
	cvt.u64.u32 %rd9, %r5;
	cvt.u64.u32 %rd7, %r1;
	mov.u32 %r5, %nctaid.x;
	mul.wide.u32 %rd8, %r5, %r4;
	mov.f64 %fd1, 0d0000000000000000;
SUM_F64_LOAD:
	setp.ge.u64 %p, %rd9, %rd7;
	@%p bra SUM_F64_STORE;
	mul.lo.u64 %rd3, %rd9, 8;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f64 %fd2, [%rd4];
	add.rn.f64 %fd1, %fd1, %fd2;
	add.u64 %rd9, %rd9, %rd8;
	bra SUM_F64_LOAD;
SUM_F64_STORE:
	mov.u64 %rd5, sum_shared_f64;
	mul.wide.u32 %rd6, %r2, 8;
	add.u64 %rd6, %rd5, %rd6;
	st.shared.f64 [%rd6], %fd1;
	bar.sync 0;
	mov.u32 %r6, 128;
SUM_F64_LOOP:
	setp.ge.u32 %p, %r2, %r6;
	@%p bra SUM_F64_SKIP;
	mul.wide.u32 %rd5, %r6, 8;
	add.u64 %rd5, %rd6, %rd5;
	ld.shared.f64 %fd1, [%rd6];
	ld.shared.f64 %fd2, [%rd5];
	add.rn.f64 %fd1, %fd1, %fd2;
	st.shared.f64 [%rd6], %fd1;
SUM_F64_SKIP:
	bar.sync 0;
	shr.u32 %r6, %r6, 1;
	setp.ne.u32 %p, %r6, 0;
	@%p bra SUM_F64_LOOP;
	setp.ne.u32 %p, %r2, 0;
	@%p bra SUM_F64_DONE;
	ld.shared.f64 %fd1, [%rd6];
	atom.global.cas.b64 %rd5, [%rd2], 0, 0;
SUM_F64_ATOMIC:
	mov.b64 %fd2, %rd5;
	add.rn.f64 %fd3, %fd2, %fd1;
	mov.b64 %rd4, %fd3;
	atom.global.cas.b64 %rd6, [%rd2], %rd5, %rd4;
	setp.ne.u64 %p, %rd6, %rd5;
	mov.b64 %rd5, %rd6;
	@%p bra SUM_F64_ATOMIC;
SUM_F64_DONE:
	ret;
}

// The largest negative NaN is also the padding value, so padding cannot
// displace a distinct input value from the sorted output.
.visible .entry gocuda_sort_init(
	.param .u64 input, .param .u64 scratch, .param .u32 n, .param .u32 padded
) {
	.reg .pred %p<3>;
	.reg .b32 %r<7>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [scratch];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r5, [padded];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r5;
	@%p1 bra SORT_INIT_DONE;
	mov.u32 %r6, 0xffffffff;
	setp.ge.u32 %p2, %r2, %r1;
	@%p2 bra SORT_INIT_STORE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.u32 %r6, [%rd4];
SORT_INIT_STORE:
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd5, %rd2, %rd3;
	st.global.u32 [%rd5], %r6;
SORT_INIT_DONE:
	ret;
}

.visible .entry gocuda_sort_step(
	.param .u64 scratch, .param .u32 padded, .param .u32 width, .param .u32 stride
) {
	.reg .pred %p<8>;
	.reg .b32 %r<17>;
	.reg .b64 %rd<7>;
	ld.param.u64 %rd1, [scratch];
	ld.param.u32 %r1, [padded];
	ld.param.u32 %r5, [width];
	ld.param.u32 %r6, [stride];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SORT_STEP_DONE;
	xor.b32 %r7, %r2, %r6;
	setp.le.u32 %p1, %r7, %r2;
	@%p1 bra SORT_STEP_DONE;
	mul.wide.u32 %rd2, %r2, 4;
	mul.wide.u32 %rd3, %r7, 4;
	add.u64 %rd4, %rd1, %rd2;
	add.u64 %rd5, %rd1, %rd3;
	ld.global.u32 %r8, [%rd4];
	ld.global.u32 %r9, [%rd5];
	and.b32 %r12, %r8, 0x7fffffff;
	setp.gt.u32 %p2, %r12, 0x7f800000;
	@%p2 bra SORT_A_NAN;
	setp.lt.s32 %p3, %r8, 0;
	not.b32 %r10, %r8;
	xor.b32 %r13, %r8, 0x80000000;
	selp.u32 %r10, %r10, %r13, %p3;
	sub.u32 %r10, %r10, 0x007fffff;
	bra SORT_B_KEY;
SORT_A_NAN:
	and.b32 %r10, %r8, 0x007fffff;
	setp.lt.s32 %p3, %r8, 0;
	selp.u32 %r13, 0x007fffff, 0, %p3;
	add.u32 %r10, %r10, %r13;
	add.u32 %r10, %r10, 0xff000001;
SORT_B_KEY:
	and.b32 %r12, %r9, 0x7fffffff;
	setp.gt.u32 %p2, %r12, 0x7f800000;
	@%p2 bra SORT_B_NAN;
	setp.lt.s32 %p3, %r9, 0;
	not.b32 %r11, %r9;
	xor.b32 %r13, %r9, 0x80000000;
	selp.u32 %r11, %r11, %r13, %p3;
	sub.u32 %r11, %r11, 0x007fffff;
	bra SORT_COMPARE;
SORT_B_NAN:
	and.b32 %r11, %r9, 0x007fffff;
	setp.lt.s32 %p3, %r9, 0;
	selp.u32 %r13, 0x007fffff, 0, %p3;
	add.u32 %r11, %r11, %r13;
	add.u32 %r11, %r11, 0xff000001;
SORT_COMPARE:
	and.b32 %r14, %r2, %r5;
	setp.eq.u32 %p4, %r14, 0;
	setp.gt.u32 %p5, %r10, %r11;
	setp.lt.u32 %p6, %r10, %r11;
	selp.u32 %r15, 1, 0, %p5;
	selp.u32 %r16, 1, 0, %p6;
	selp.u32 %r15, %r15, %r16, %p4;
	setp.eq.u32 %p7, %r15, 0;
	@%p7 bra SORT_STEP_DONE;
	st.global.u32 [%rd4], %r9;
	st.global.u32 [%rd5], %r8;
SORT_STEP_DONE:
	ret;
}

.visible .entry gocuda_sort_by_key_init(
	.param .u64 keys, .param .u64 values, .param .u64 scratch_keys,
	.param .u64 scratch_values, .param .u64 scratch_indices,
	.param .u32 n, .param .u32 padded
) {
	.reg .pred %p<3>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<10>;
	.reg .f32 %f<2>;
	ld.param.u64 %rd1, [keys];
	ld.param.u64 %rd2, [values];
	ld.param.u64 %rd3, [scratch_keys];
	ld.param.u64 %rd4, [scratch_values];
	ld.param.u64 %rd5, [scratch_indices];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r6, [padded];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r6;
	@%p1 bra SORT_BY_KEY_INIT_DONE;
	mul.wide.u32 %rd6, %r2, 4;
	add.u64 %rd7, %rd3, %rd6;
	add.u64 %rd8, %rd4, %rd6;
	add.u64 %rd9, %rd5, %rd6;
	setp.ge.u32 %p2, %r2, %r1;
	@%p2 bra SORT_BY_KEY_INIT_PADDING;
	add.u64 %rd6, %rd1, %rd6;
	ld.global.f32 %f1, [%rd6];
	st.global.f32 [%rd7], %f1;
	mul.wide.u32 %rd6, %r2, 4;
	add.u64 %rd6, %rd2, %rd6;
	ld.global.b32 %r5, [%rd6];
	st.global.b32 [%rd8], %r5;
	st.global.u32 [%rd9], %r2;
	bra SORT_BY_KEY_INIT_DONE;
SORT_BY_KEY_INIT_PADDING:
	mov.f32 %f1, 0f7f800000;
	st.global.f32 [%rd7], %f1;
	mov.u32 %r5, 0;
	st.global.u32 [%rd8], %r5;
	mov.u32 %r5, 0xffffffff;
	st.global.u32 [%rd9], %r5;
SORT_BY_KEY_INIT_DONE:
	ret;
}

.visible .entry gocuda_sort_by_key_step(
	.param .u64 keys, .param .u64 values, .param .u64 indices,
	.param .u32 padded, .param .u32 width, .param .u32 stride
) {
	.reg .pred %p<9>;
	.reg .b32 %r<14>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [keys];
	ld.param.u64 %rd2, [values];
	ld.param.u64 %rd3, [indices];
	ld.param.u32 %r1, [padded];
	ld.param.u32 %r5, [width];
	ld.param.u32 %r6, [stride];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SORT_BY_KEY_STEP_DONE;
	xor.b32 %r7, %r2, %r6;
	setp.le.u32 %p1, %r7, %r2;
	@%p1 bra SORT_BY_KEY_STEP_DONE;
	mul.wide.u32 %rd4, %r2, 4;
	mul.wide.u32 %rd5, %r7, 4;
	add.u64 %rd6, %rd1, %rd4;
	add.u64 %rd7, %rd1, %rd5;
	ld.global.f32 %f1, [%rd6];
	ld.global.f32 %f2, [%rd7];
	add.u64 %rd6, %rd3, %rd4;
	add.u64 %rd7, %rd3, %rd5;
	ld.global.u32 %r8, [%rd6];
	ld.global.u32 %r9, [%rd7];
	setp.lt.f32 %p2, %f2, %f1;
	setp.eq.f32 %p3, %f1, %f2;
	setp.lt.u32 %p4, %r9, %r8;
	and.pred %p5, %p3, %p4;
	or.pred %p6, %p2, %p5;
	and.b32 %r10, %r2, %r5;
	setp.eq.u32 %p7, %r10, 0;
	@%p7 bra SORT_BY_KEY_ASCENDING;
	setp.lt.f32 %p2, %f1, %f2;
	setp.lt.u32 %p4, %r8, %r9;
	and.pred %p5, %p3, %p4;
	or.pred %p6, %p2, %p5;
	@%p6 bra SORT_BY_KEY_SWAP;
	bra SORT_BY_KEY_STEP_DONE;
SORT_BY_KEY_ASCENDING:
	@%p6 bra SORT_BY_KEY_SWAP;
	bra SORT_BY_KEY_STEP_DONE;
SORT_BY_KEY_SWAP:
	add.u64 %rd6, %rd2, %rd4;
	add.u64 %rd7, %rd2, %rd5;
	ld.global.b32 %r10, [%rd6];
	ld.global.b32 %r11, [%rd7];
	st.global.b32 [%rd6], %r11;
	st.global.b32 [%rd7], %r10;
	add.u64 %rd6, %rd1, %rd4;
	add.u64 %rd7, %rd1, %rd5;
	st.global.f32 [%rd6], %f2;
	st.global.f32 [%rd7], %f1;
	add.u64 %rd6, %rd3, %rd4;
	add.u64 %rd7, %rd3, %rd5;
	st.global.u32 [%rd6], %r9;
	st.global.u32 [%rd7], %r8;
SORT_BY_KEY_STEP_DONE:
	ret;
}

.visible .entry gocuda_sort_by_key_copy(
	.param .u64 keys, .param .u64 values, .param .u64 scratch_keys,
	.param .u64 scratch_values, .param .u32 n
) {
	.reg .pred %p<2>;
	.reg .b32 %r<6>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [keys];
	ld.param.u64 %rd2, [values];
	ld.param.u64 %rd3, [scratch_keys];
	ld.param.u64 %rd4, [scratch_values];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SORT_BY_KEY_COPY_DONE;
	mul.wide.u32 %rd5, %r2, 4;
	add.u64 %rd6, %rd1, %rd5;
	add.u64 %rd7, %rd3, %rd5;
	ld.global.b32 %r5, [%rd7];
	st.global.b32 [%rd6], %r5;
	add.u64 %rd6, %rd2, %rd5;
	add.u64 %rd7, %rd4, %rd5;
	ld.global.b32 %r5, [%rd7];
	st.global.b32 [%rd6], %r5;
SORT_BY_KEY_COPY_DONE:
	ret;
}

.visible .entry gocuda_sort_init_f64(
	.param .u64 input, .param .u64 scratch, .param .u32 n, .param .u32 padded
) {
	.reg .pred %p<3>;
	.reg .b32 %r<7>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [scratch];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r5, [padded];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r5;
	@%p1 bra SORT64_INIT_DONE;
	mov.u64 %rd3, 0xffffffffffffffff;
	setp.ge.u32 %p2, %r2, %r1;
	@%p2 bra SORT64_INIT_STORE;
	mul.wide.u32 %rd4, %r2, 8;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.u64 %rd3, [%rd5];
SORT64_INIT_STORE:
	mul.wide.u32 %rd4, %r2, 8;
	add.u64 %rd5, %rd2, %rd4;
	st.global.u64 [%rd5], %rd3;
SORT64_INIT_DONE:
	ret;
}

.visible .entry gocuda_sort_step_f64(
	.param .u64 scratch, .param .u32 padded, .param .u32 width, .param .u32 stride
) {
	.reg .pred %p<9>;
	.reg .b32 %r<9>;
	.reg .b64 %rd<12>;
	ld.param.u64 %rd1, [scratch];
	ld.param.u32 %r1, [padded];
	ld.param.u32 %r5, [width];
	ld.param.u32 %r6, [stride];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SORT64_STEP_DONE;
	xor.b32 %r7, %r2, %r6;
	setp.le.u32 %p1, %r7, %r2;
	@%p1 bra SORT64_STEP_DONE;
	mul.wide.u32 %rd2, %r2, 8;
	mul.wide.u32 %rd3, %r7, 8;
	add.u64 %rd4, %rd1, %rd2;
	add.u64 %rd5, %rd1, %rd3;
	ld.global.u64 %rd6, [%rd4];
	ld.global.u64 %rd7, [%rd5];
	and.b64 %rd8, %rd6, 0x7fffffffffffffff;
	setp.gt.u64 %p2, %rd8, 0x7ff0000000000000;
	@%p2 bra SORT64_A_NAN;
	and.b64 %rd10, %rd6, 0x8000000000000000;
	setp.ne.u64 %p3, %rd10, 0;
	@%p3 not.b64 %rd9, %rd6;
	@!%p3 xor.b64 %rd9, %rd6, 0x8000000000000000;
	bra SORT64_B_KEY;
SORT64_A_NAN:
	and.b64 %rd9, %rd6, 0x0007ffffffffffff;
	and.b64 %rd10, %rd6, 0x8000000000000000;
	setp.ne.u64 %p3, %rd10, 0;
	@%p3 or.b64 %rd9, %rd9, 0x0008000000000000;
	or.b64 %rd9, %rd9, 0xfff0000000000000;
SORT64_B_KEY:
	and.b64 %rd8, %rd7, 0x7fffffffffffffff;
	setp.gt.u64 %p2, %rd8, 0x7ff0000000000000;
	@%p2 bra SORT64_B_NAN;
	and.b64 %rd10, %rd7, 0x8000000000000000;
	setp.ne.u64 %p3, %rd10, 0;
	@%p3 not.b64 %rd11, %rd7;
	@!%p3 xor.b64 %rd11, %rd7, 0x8000000000000000;
	bra SORT64_COMPARE;
SORT64_B_NAN:
	and.b64 %rd11, %rd7, 0x0007ffffffffffff;
	and.b64 %rd10, %rd7, 0x8000000000000000;
	setp.ne.u64 %p3, %rd10, 0;
	@%p3 or.b64 %rd11, %rd11, 0x0008000000000000;
	or.b64 %rd11, %rd11, 0xfff0000000000000;
SORT64_COMPARE:
	and.b32 %r7, %r2, %r5;
	setp.eq.u32 %p4, %r7, 0;
	setp.eq.u64 %p7, %rd9, %rd11;
	@%p7 bra SORT64_TIE_BREAK;
	setp.gt.u64 %p5, %rd9, %rd11;
	setp.lt.u64 %p6, %rd9, %rd11;
	bra SORT64_SWAP_DECIDE;
SORT64_TIE_BREAK:
	setp.gt.u64 %p5, %rd6, %rd7;
	setp.lt.u64 %p6, %rd6, %rd7;
SORT64_SWAP_DECIDE:
	selp.u32 %r7, 1, 0, %p5;
	selp.u32 %r8, 1, 0, %p6;
	selp.u32 %r7, %r7, %r8, %p4;
	setp.ne.u32 %p8, %r7, 0;
	@!%p8 bra SORT64_STEP_DONE;
	st.global.u64 [%rd4], %rd7;
	st.global.u64 [%rd5], %rd6;
SORT64_STEP_DONE:
	ret;
}

.visible .entry gocuda_scan_block(
	.param .u64 input, .param .u64 output, .param .u64 scratch,
	.param .u32 n, .param .u32 exclusive, .param .f32 initial
) {
	.shared .align 4 .b8 data[4096];
	.reg .pred %p<4>;
	.reg .b32 %r<14>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u64 %rd5, [scratch];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r2, [exclusive];
	ld.param.f32 %f3, [initial];
	mov.u32 %r3, %tid.x;
	mov.u32 %r9, %ctaid.x;
	mul.lo.u32 %r10, %r9, 1024;
	add.u32 %r11, %r10, %r3;
	sub.u32 %r12, %r1, %r10;
	min.u32 %r12, %r12, 1024;
	mul.lo.u32 %r4, %r3, 4;
	mov.u32 %r5, data;
	add.u32 %r5, %r5, %r4;
	mov.f32 %f1, 0f00000000;
	setp.lt.u32 %p1, %r3, %r12;
	mul.wide.u32 %rd3, %r11, 4;
	add.u64 %rd4, %rd1, %rd3;
	@%p1 ld.global.f32 %f1, [%rd4];
	setp.eq.u32 %p2, %r2, 1;
	@!%p2 bra BLOCK_SCAN_INPUT_READY;
	setp.eq.u32 %p3, %r3, 0;
	@!%p3 bra BLOCK_SCAN_INPUT_READY;
	setp.eq.u32 %p2, %r9, 0;
	@!%p2 bra BLOCK_SCAN_INPUT_READY;
	add.f32 %f1, %f1, %f3;
BLOCK_SCAN_INPUT_READY:
	st.shared.f32 [%r5], %f1;
	bar.sync 0;
	mov.u32 %r6, 1;
BLOCK_SCAN_LOOP:
	setp.ge.u32 %p2, %r6, %r12;
	@%p2 bra BLOCK_SCAN_END;
	ld.shared.f32 %f1, [%r5];
	setp.lt.u32 %p2, %r3, %r6;
	@%p2 bra BLOCK_SCAN_NEXT;
	mul.lo.u32 %r7, %r6, 4;
	sub.u32 %r7, %r5, %r7;
	ld.shared.f32 %f2, [%r7];
	add.f32 %f1, %f1, %f2;
BLOCK_SCAN_NEXT:
	bar.sync 0;
	st.shared.f32 [%r5], %f1;
	bar.sync 0;
	shl.b32 %r6, %r6, 1;
	bra BLOCK_SCAN_LOOP;
BLOCK_SCAN_END:
	sub.u32 %r13, %r12, 1;
	setp.eq.u32 %p2, %r3, %r13;
	@!%p2 bra BLOCK_SCAN_OUTPUT;
	ld.shared.f32 %f1, [%r5];
	mul.wide.u32 %rd6, %r9, 4;
	add.u64 %rd7, %rd5, %rd6;
	st.global.f32 [%rd7], %f1;
BLOCK_SCAN_OUTPUT:
	@!%p1 bra BLOCK_SCAN_DONE;
	setp.eq.u32 %p2, %r2, 0;
	@%p2 bra BLOCK_SCAN_INCLUSIVE;
	mov.f32 %f1, 0f00000000;
	setp.eq.u32 %p3, %r3, 0;
	@%p3 bra BLOCK_SCAN_SEED;
	sub.u32 %r8, %r5, 4;
	ld.shared.f32 %f1, [%r8];
	bra BLOCK_SCAN_STORE;
BLOCK_SCAN_SEED:
	setp.eq.u32 %p3, %r9, 0;
	@!%p3 bra BLOCK_SCAN_STORE;
	mov.f32 %f1, %f3;
	bra BLOCK_SCAN_STORE;
BLOCK_SCAN_INCLUSIVE:
	ld.shared.f32 %f1, [%r5];
BLOCK_SCAN_STORE:
	add.u64 %rd4, %rd2, %rd3;
	st.global.f32 [%rd4], %f1;
BLOCK_SCAN_DONE:
	ret;
}

.visible .entry gocuda_scan_block_f64(
	.param .u64 input, .param .u64 output, .param .u64 scratch,
	.param .u32 n, .param .u32 exclusive
) {
	.shared .align 8 .b8 data64[8192];
	.reg .pred %p<5>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<11>;
	.reg .f64 %fd<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u64 %rd3, [scratch];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r14, [exclusive];
	mov.u32 %r2, %tid.x;
	mov.u32 %r9, %ctaid.x;
	mul.lo.u32 %r10, %r9, 1024;
	add.u32 %r11, %r10, %r2;
	sub.u32 %r12, %r1, %r10;
	min.u32 %r12, %r12, 1024;
	mov.u64 %rd6, data64;
	mul.wide.u32 %rd7, %r2, 8;
	add.u64 %rd7, %rd6, %rd7;
	mov.f64 %fd1, 0d0000000000000000;
	setp.lt.u32 %p1, %r2, %r12;
	mul.wide.u32 %rd4, %r11, 8;
	add.u64 %rd5, %rd1, %rd4;
	@%p1 ld.global.f64 %fd1, [%rd5];
	st.shared.f64 [%rd7], %fd1;
	bar.sync 0;
	mov.u32 %r6, 1;
SCAN64_BLOCK_LOOP:
	setp.ge.u32 %p2, %r6, %r12;
	@%p2 bra SCAN64_BLOCK_END;
	ld.shared.f64 %fd1, [%rd7];
	setp.lt.u32 %p2, %r2, %r6;
	@%p2 bra SCAN64_BLOCK_NEXT;
	mul.wide.u32 %rd8, %r6, 8;
	sub.u64 %rd8, %rd7, %rd8;
	ld.shared.f64 %fd2, [%rd8];
	add.rn.f64 %fd1, %fd1, %fd2;
SCAN64_BLOCK_NEXT:
	bar.sync 0;
	st.shared.f64 [%rd7], %fd1;
	bar.sync 0;
	shl.b32 %r6, %r6, 1;
	bra SCAN64_BLOCK_LOOP;
SCAN64_BLOCK_END:
	sub.u32 %r13, %r12, 1;
	setp.eq.u32 %p2, %r2, %r13;
	@!%p2 bra SCAN64_BLOCK_OUTPUT;
	ld.shared.f64 %fd1, [%rd7];
	mul.wide.u32 %rd9, %r9, 8;
	add.u64 %rd10, %rd3, %rd9;
	st.global.f64 [%rd10], %fd1;
SCAN64_BLOCK_OUTPUT:
	@!%p1 bra SCAN64_BLOCK_DONE;
	setp.eq.u32 %p2, %r14, 0;
	@%p2 bra SCAN64_BLOCK_INCLUSIVE;
	mov.f64 %fd1, 0d0000000000000000;
	setp.eq.u32 %p3, %r2, 0;
	@%p3 bra SCAN64_BLOCK_STORE;
	mul.wide.u32 %rd8, %r2, 8;
	sub.u64 %rd8, %rd7, 8;
	ld.shared.f64 %fd1, [%rd8];
	bra SCAN64_BLOCK_STORE;
SCAN64_BLOCK_INCLUSIVE:
	ld.shared.f64 %fd1, [%rd7];
SCAN64_BLOCK_STORE:
	add.u64 %rd5, %rd2, %rd4;
	st.global.f64 [%rd5], %fd1;
SCAN64_BLOCK_DONE:
	ret;
}

.visible .entry gocuda_scan_add_offsets(
	.param .u64 output, .param .u64 offsets, .param .u32 n
) {
	.reg .pred %p<3>;
	.reg .b32 %r<5>;
	.reg .b64 %rd<7>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [output];
	ld.param.u64 %rd2, [offsets];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %ctaid.x;
	setp.eq.u32 %p1, %r2, 0;
	@%p1 bra OFFSET_DONE;
	mov.u32 %r3, %tid.x;
	mad.lo.u32 %r3, %r2, 1024, %r3;
	setp.ge.u32 %p2, %r3, %r1;
	@%p2 bra OFFSET_DONE;
	sub.u32 %r4, %r2, 1;
	mul.wide.u32 %rd3, %r3, 4;
	mul.wide.u32 %rd4, %r4, 4;
	add.u64 %rd5, %rd1, %rd3;
	add.u64 %rd6, %rd2, %rd4;
	ld.global.f32 %f1, [%rd5];
	ld.global.f32 %f2, [%rd6];
	add.f32 %f1, %f1, %f2;
	st.global.f32 [%rd5], %f1;
OFFSET_DONE:
	ret;
}

.visible .entry gocuda_scan_add_offsets_f64(
	.param .u64 output, .param .u64 offsets, .param .u32 n
) {
	.reg .pred %p<3>;
	.reg .b32 %r<5>;
	.reg .b64 %rd<7>;
	.reg .f64 %fd<3>;
	ld.param.u64 %rd1, [output];
	ld.param.u64 %rd2, [offsets];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %ctaid.x;
	setp.eq.u32 %p1, %r2, 0;
	@%p1 bra OFFSET64_DONE;
	mov.u32 %r3, %tid.x;
	mad.lo.u32 %r3, %r2, 1024, %r3;
	setp.ge.u32 %p2, %r3, %r1;
	@%p2 bra OFFSET64_DONE;
	sub.u32 %r4, %r2, 1;
	mul.wide.u32 %rd3, %r3, 8;
	mul.wide.u32 %rd4, %r4, 8;
	add.u64 %rd5, %rd1, %rd3;
	add.u64 %rd6, %rd2, %rd4;
	ld.global.f64 %fd1, [%rd5];
	ld.global.f64 %fd2, [%rd6];
	add.rn.f64 %fd1, %fd1, %fd2;
	st.global.f64 [%rd5], %fd1;
OFFSET64_DONE:
	ret;
}

.visible .entry gocuda_scan_step(
	.param .u64 input, .param .u64 output, .param .u32 n, .param .u32 offset
) {
	.reg .pred %p<3>;
	.reg .b32 %r<7>;
	.reg .b64 %rd<7>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r5, [offset];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SCAN_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f1, [%rd4];
	setp.eq.u32 %p2, %r5, 0;
	@%p2 bra SCAN_STORE;
	setp.lt.u32 %p2, %r2, %r5;
	@%p2 bra SCAN_STORE;
	sub.u32 %r6, %r2, %r5;
	mul.wide.u32 %rd5, %r6, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f32 %f2, [%rd6];
	add.f32 %f1, %f1, %f2;
SCAN_STORE:
	add.u64 %rd4, %rd2, %rd3;
	st.global.f32 [%rd4], %f1;
SCAN_DONE:
	ret;
}

.visible .entry gocuda_scan_step_f64(
	.param .u64 input, .param .u64 output, .param .u32 n, .param .u32 offset
) {
	.reg .pred %p<3>;
	.reg .b32 %r<7>;
	.reg .b64 %rd<7>;
	.reg .f64 %fd<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.u32 %r5, [offset];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SCAN64_DONE;
	mul.wide.u32 %rd3, %r2, 8;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f64 %fd1, [%rd4];
	setp.eq.u32 %p2, %r5, 0;
	@%p2 bra SCAN64_STORE;
	setp.lt.u32 %p2, %r2, %r5;
	@%p2 bra SCAN64_STORE;
	sub.u32 %r6, %r2, %r5;
	mul.wide.u32 %rd5, %r6, 8;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f64 %fd2, [%rd6];
	add.rn.f64 %fd1, %fd1, %fd2;
SCAN64_STORE:
	add.u64 %rd4, %rd2, %rd3;
	st.global.f64 [%rd4], %fd1;
SCAN64_DONE:
	ret;
}

.visible .entry gocuda_scan_shift(
	.param .u64 input, .param .u64 output, .param .u32 n, .param .f32 initial
) {
	.reg .pred %p<3>;
	.reg .b32 %r<6>;
	.reg .b64 %rd<6>;
	.reg .f32 %f;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	ld.param.f32 %f, [initial];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SHIFT_DONE;
	setp.eq.u32 %p2, %r2, 0;
	@%p2 bra SHIFT_STORE;
	sub.u32 %r5, %r2, 1;
	mul.wide.u32 %rd3, %r5, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f, [%rd4];
SHIFT_STORE:
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd5, %rd2, %rd3;
	st.global.f32 [%rd5], %f;
SHIFT_DONE:
	ret;
}

.visible .entry gocuda_scan_shift_f64(
	.param .u64 input, .param .u64 output, .param .u32 n
) {
	.reg .pred %p<3>;
	.reg .b32 %r<6>;
	.reg .b64 %rd<6>;
	.reg .f64 %fd;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SHIFT64_DONE;
	mov.f64 %fd, 0d0000000000000000;
	setp.eq.u32 %p2, %r2, 0;
	@%p2 bra SHIFT64_STORE;
	sub.u32 %r5, %r2, 1;
	mul.wide.u32 %rd3, %r5, 8;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f64 %fd, [%rd4];
SHIFT64_STORE:
	mul.wide.u32 %rd3, %r2, 8;
	add.u64 %rd5, %rd2, %rd3;
	st.global.f64 [%rd5], %fd;
SHIFT64_DONE:
	ret;
}

.visible .entry gocuda_conv2d(
	.param .u64 input, .param .u64 filter, .param .u64 output,
	.param .u32 iw, .param .u32 ih, .param .u32 fw, .param .u32 fh,
	.param .u32 ow, .param .u32 oh
) {
	.reg .pred %p<3>;
	.reg .b32 %r<24>;
	.reg .b64 %rd<10>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [filter];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [iw];
	ld.param.u32 %r2, [ih];
	ld.param.u32 %r3, [fw];
	ld.param.u32 %r4, [fh];
	ld.param.u32 %r5, [ow];
	ld.param.u32 %r6, [oh];
	mov.u32 %r7, %tid.x;
	mov.u32 %r8, %ctaid.x;
	mov.u32 %r9, %ntid.x;
	mad.lo.u32 %r7, %r8, %r9, %r7;
	mul.lo.u32 %r8, %r5, %r6;
	setp.ge.u32 %p1, %r7, %r8;
	@%p1 bra CONV_DONE;
	rem.u32 %r9, %r7, %r5;
	div.u32 %r10, %r7, %r5;
	mov.f32 %f1, 0f00000000;
	mov.u32 %r11, 0;
CONV_Y:
	setp.ge.u32 %p1, %r11, %r4;
	@%p1 bra CONV_STORE;
	add.u32 %r13, %r10, %r11;
	setp.ge.u32 %p1, %r13, %r2;
	@%p1 bra CONV_NEXT_Y;
	mov.u32 %r12, 0;
CONV_X:
	setp.ge.u32 %p1, %r12, %r3;
	@%p1 bra CONV_NEXT_Y;
	add.u32 %r14, %r9, %r12;
	setp.ge.u32 %p2, %r14, %r1;
	@%p2 bra CONV_NEXT_X;
	mad.lo.u32 %r15, %r13, %r1, %r14;
	mad.lo.u32 %r16, %r11, %r3, %r12;
	mul.wide.u32 %rd4, %r15, 4;
	mul.wide.u32 %rd5, %r16, 4;
	add.u64 %rd6, %rd1, %rd4;
	add.u64 %rd7, %rd2, %rd5;
	ld.global.f32 %f2, [%rd6];
	ld.global.f32 %f3, [%rd7];
	fma.rn.f32 %f1, %f2, %f3, %f1;
CONV_NEXT_X:
	add.u32 %r12, %r12, 1;
	bra CONV_X;
CONV_NEXT_Y:
	add.u32 %r11, %r11, 1;
	bra CONV_Y;
CONV_STORE:
	mul.wide.u32 %rd8, %r7, 4;
	add.u64 %rd9, %rd3, %rd8;
	st.global.f32 [%rd9], %f1;
CONV_DONE:
	ret;
}
`

// NativeOps provides GPU implementations of selected float32 and float64 operations.
// The PTX requires a GPU with compute capability 7.0 or newer.
type NativeOps struct {
	module              *NativeModule
	vectorAdd           *NativeFunction
	vectorAddF64        *NativeFunction
	vectorSubtractF64   *NativeFunction
	vectorMultiplyF64   *NativeFunction
	vectorDivideF64     *NativeFunction
	vectorSubtract      *NativeFunction
	vectorMultiply      *NativeFunction
	vectorScale         *NativeFunction
	vectorAffine        *NativeFunction
	vectorScaleF64      *NativeFunction
	vectorAffineF64     *NativeFunction
	vectorClamp         *NativeFunction
	vectorClampF64      *NativeFunction
	vectorDivide        *NativeFunction
	vectorSignBits      *NativeFunction
	vectorSignBitsF64   *NativeFunction
	fillFloat32         *NativeFunction
	fillFloat64         *NativeFunction
	sequenceFloat32     *NativeFunction
	sequenceFloat64     *NativeFunction
	saxpy               *NativeFunction
	saxpyF64            *NativeFunction
	matrixMultiply      *NativeFunction
	zero                *NativeFunction
	setUint32           *NativeFunction
	setUint64           *NativeFunction
	argExtreme          *NativeFunction
	argExtremeF64       *NativeFunction
	argExtremeIndex     *NativeFunction
	argExtremeIndexF64  *NativeFunction
	argExtremeValue     *NativeFunction
	argExtremeValueF64  *NativeFunction
	matchFloat32        *NativeFunction
	matchFloat64        *NativeFunction
	markEqual           *NativeFunction
	markEqualF64        *NativeFunction
	markPredicate       *NativeFunction
	markIntersectionF32 *NativeFunction
	markUnique          *NativeFunction
	markUniqueF64       *NativeFunction
	scanUint32          *NativeFunction
	scanUintBlock       *NativeFunction
	scanUintOffsets     *NativeFunction
	scatterEqual        *NativeFunction
	scatterEqualF64     *NativeFunction
	scatterPredicate    *NativeFunction
	mergeFloat32        *NativeFunction
	setUnionUint32      *NativeFunction
	setMarkUint32       *NativeFunction
	scatterMarked       *NativeFunction
	scatterUnique       *NativeFunction
	scatterUniqueF64    *NativeFunction
	sum                 *NativeFunction
	sumFloat64          *NativeFunction
	scanBlock           *NativeFunction
	scanBlockF64        *NativeFunction
	scanOffsets         *NativeFunction
	scanOffsetsF64      *NativeFunction
	scanStep            *NativeFunction
	scanStepF64         *NativeFunction
	scanShift           *NativeFunction
	scanShiftF64        *NativeFunction
	sortInit            *NativeFunction
	sortInitF64         *NativeFunction
	sortStep            *NativeFunction
	sortStepF64         *NativeFunction
	sortByKeyInit       *NativeFunction
	sortByKeyStep       *NativeFunction
	sortByKeyCopy       *NativeFunction
	convolution         *NativeFunction
}

const (
	nativeFloat64Add = iota
	nativeFloat64Subtract
	nativeFloat64Multiply
	nativeFloat64Divide
)

// NewNativeOps loads the built-in GPU kernels on deviceID.
func NewNativeOps(deviceID int) (*NativeOps, error) {
	module, err := LoadPTX(deviceID, nativeOpsPTX)
	if err != nil {
		return nil, err
	}
	ops := &NativeOps{module: module}
	for _, entry := range []struct {
		name string
		dest **NativeFunction
	}{
		{"gocuda_vector_add", &ops.vectorAdd},
		{"gocuda_vector_add_f64", &ops.vectorAddF64},
		{"gocuda_vector_subtract_f64", &ops.vectorSubtractF64},
		{"gocuda_vector_multiply_f64", &ops.vectorMultiplyF64},
		{"gocuda_vector_divide_f64", &ops.vectorDivideF64},
		{"gocuda_vector_subtract", &ops.vectorSubtract},
		{"gocuda_vector_multiply", &ops.vectorMultiply},
		{"gocuda_vector_scale", &ops.vectorScale},
		{"gocuda_vector_affine", &ops.vectorAffine},
		{"gocuda_vector_scale_f64", &ops.vectorScaleF64},
		{"gocuda_vector_affine_f64", &ops.vectorAffineF64},
		{"gocuda_vector_clamp", &ops.vectorClamp},
		{"gocuda_vector_clamp_f64", &ops.vectorClampF64},
		{"gocuda_vector_divide", &ops.vectorDivide},
		{"gocuda_vector_sign_bits", &ops.vectorSignBits},
		{"gocuda_vector_sign_bits_f64", &ops.vectorSignBitsF64},
		{"gocuda_fill_float32", &ops.fillFloat32},
		{"gocuda_fill_float64", &ops.fillFloat64},
		{"gocuda_sequence_float32", &ops.sequenceFloat32},
		{"gocuda_sequence_float64", &ops.sequenceFloat64},
		{"gocuda_saxpy", &ops.saxpy},
		{"gocuda_saxpy_f64", &ops.saxpyF64},
		{"gocuda_matmul", &ops.matrixMultiply},
		{"gocuda_zero", &ops.zero},
		{"gocuda_set_u32", &ops.setUint32},
		{"gocuda_set_u64", &ops.setUint64},
		{"gocuda_argextreme_float32", &ops.argExtreme},
		{"gocuda_argextreme_float64", &ops.argExtremeF64},
		{"gocuda_argextreme_index", &ops.argExtremeIndex},
		{"gocuda_argextreme_index_f64", &ops.argExtremeIndexF64},
		{"gocuda_argextreme_value", &ops.argExtremeValue},
		{"gocuda_argextreme_value_f64", &ops.argExtremeValueF64},
		{"gocuda_match_float32", &ops.matchFloat32},
		{"gocuda_match_float64", &ops.matchFloat64},
		{"gocuda_mark_equal", &ops.markEqual},
		{"gocuda_mark_equal_f64", &ops.markEqualF64},
		{"gocuda_mark_predicate", &ops.markPredicate},
		{"gocuda_mark_intersection_f32", &ops.markIntersectionF32},
		{"gocuda_mark_unique", &ops.markUnique},
		{"gocuda_mark_unique_f64", &ops.markUniqueF64},
		{"gocuda_scan_u32", &ops.scanUint32},
		{"gocuda_scan_block_u32", &ops.scanUintBlock},
		{"gocuda_scan_add_offsets_u32", &ops.scanUintOffsets},
		{"gocuda_scatter_equal", &ops.scatterEqual},
		{"gocuda_scatter_equal_f64", &ops.scatterEqualF64},
		{"gocuda_scatter_predicate", &ops.scatterPredicate},
		{"gocuda_merge_rank_f32", &ops.mergeFloat32},
		{"gocuda_set_union_u32", &ops.setUnionUint32},
		{"gocuda_set_mark_u32", &ops.setMarkUint32},
		{"gocuda_scatter_marked_u32", &ops.scatterMarked},
		{"gocuda_scatter_unique", &ops.scatterUnique},
		{"gocuda_scatter_unique_f64", &ops.scatterUniqueF64},
		{"gocuda_sum", &ops.sum},
		{"gocuda_sum_f64", &ops.sumFloat64},
		{"gocuda_scan_block", &ops.scanBlock},
		{"gocuda_scan_block_f64", &ops.scanBlockF64},
		{"gocuda_scan_add_offsets", &ops.scanOffsets},
		{"gocuda_scan_add_offsets_f64", &ops.scanOffsetsF64},
		{"gocuda_scan_step", &ops.scanStep},
		{"gocuda_scan_step_f64", &ops.scanStepF64},
		{"gocuda_scan_shift", &ops.scanShift},
		{"gocuda_scan_shift_f64", &ops.scanShiftF64},
		{"gocuda_sort_init", &ops.sortInit},
		{"gocuda_sort_init_f64", &ops.sortInitF64},
		{"gocuda_sort_step", &ops.sortStep},
		{"gocuda_sort_step_f64", &ops.sortStepF64},
		{"gocuda_sort_by_key_init", &ops.sortByKeyInit},
		{"gocuda_sort_by_key_step", &ops.sortByKeyStep},
		{"gocuda_sort_by_key_copy", &ops.sortByKeyCopy},
		{"gocuda_conv2d", &ops.convolution},
	} {
		*entry.dest, err = module.Function(entry.name)
		if err != nil {
			return nil, errors.Join(err, module.Close())
		}
	}
	return ops, nil
}

func (ops *NativeOps) validate(stream *streams.NativeStream, count uint64, buffers ...*memory.Memory) error {
	return ops.validateElementSize(stream, count, 4, "float32", buffers...)
}

func (ops *NativeOps) validateElementSize(stream *streams.NativeStream, count, elementSize uint64, elementType string, buffers ...*memory.Memory) error {
	if ops == nil || ops.module == nil || stream == nil {
		return fmt.Errorf("native operations and stream are required")
	}
	if stream.DeviceID() != ops.module.deviceID {
		return fmt.Errorf("stream device does not match native operations device")
	}
	if count == 0 || count > math.MaxUint32 {
		return fmt.Errorf("element count must be between 1 and %d", uint64(math.MaxUint32))
	}
	for _, buffer := range buffers {
		if buffer == nil || buffer.Ptr() == nil || uint64(buffer.Size())/elementSize < count {
			return fmt.Errorf("buffer is nil, freed, or too small for %d %s elements", count, elementType)
		}
		switch buffer.GetType() {
		case memory.TypeDevice, memory.TypeDeviceOnly, memory.TypeUnified:
		default:
			return fmt.Errorf("native operation requires device or managed memory")
		}
		if buffer.GetDeviceID() != ops.module.deviceID {
			return fmt.Errorf("buffer device does not match native operations device")
		}
	}
	return nil
}

// VectorAddFloat64 enqueues output[i] = a[i] + b[i] on the GPU.
func (ops *NativeOps) VectorAddFloat64(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	return ops.vectorBinaryFloat64(stream, a, b, output, n, nativeFloat64Add)
}

// VectorSubtractFloat64 enqueues output[i] = a[i] - b[i] on the GPU.
func (ops *NativeOps) VectorSubtractFloat64(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	return ops.vectorBinaryFloat64(stream, a, b, output, n, nativeFloat64Subtract)
}

// VectorMultiplyFloat64 enqueues output[i] = a[i] * b[i] on the GPU.
func (ops *NativeOps) VectorMultiplyFloat64(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	return ops.vectorBinaryFloat64(stream, a, b, output, n, nativeFloat64Multiply)
}

// VectorDivideFloat64 enqueues output[i] = a[i] / b[i] on the GPU.
func (ops *NativeOps) VectorDivideFloat64(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	return ops.vectorBinaryFloat64(stream, a, b, output, n, nativeFloat64Divide)
}

func (ops *NativeOps) vectorBinaryFloat64(stream *streams.NativeStream, a, b, output *memory.Memory, n, operation int) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", a, b, output); err != nil {
		return err
	}
	var function *NativeFunction
	switch operation {
	case nativeFloat64Add:
		function = ops.vectorAddF64
	case nativeFloat64Subtract:
		function = ops.vectorSubtractF64
	case nativeFloat64Multiply:
		function = ops.vectorMultiplyF64
	case nativeFloat64Divide:
		function = ops.vectorDivideF64
	default:
		return fmt.Errorf("invalid float64 binary operation %d", operation)
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return function.Launch(stream, grid, block, 0, BufferArg(a, 0), BufferArg(b, 0), BufferArg(output, 0), Uint32Arg(uint32(n)))
}

// VectorAdd enqueues output[i] = a[i] + b[i] on the GPU.
func (ops *NativeOps) VectorAdd(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), a, b, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorAdd.Launch(stream, grid, block, 0, BufferArg(a, 0), BufferArg(b, 0), BufferArg(output, 0), Uint32Arg(uint32(n)))
}

// VectorSubtract enqueues output[i] = a[i] - b[i] on the GPU.
func (ops *NativeOps) VectorSubtract(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), a, b, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorSubtract.Launch(stream, grid, block, 0, BufferArg(a, 0), BufferArg(b, 0), BufferArg(output, 0), Uint32Arg(uint32(n)))
}

// VectorMultiply enqueues output[i] = a[i] * b[i] on the GPU.
func (ops *NativeOps) VectorMultiply(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), a, b, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorMultiply.Launch(stream, grid, block, 0, BufferArg(a, 0), BufferArg(b, 0), BufferArg(output, 0), Uint32Arg(uint32(n)))
}

// ScaleFloat32 enqueues output[i] = input[i] * factor on the GPU.
func (ops *NativeOps) ScaleFloat32(stream *streams.NativeStream, input, output *memory.Memory, n int, factor float32) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), input, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorScale.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Float32Arg(factor))
}

// AffineFloat32 enqueues output[i] = fma(input[i], factor, offset) on the GPU.
func (ops *NativeOps) AffineFloat32(stream *streams.NativeStream, input, output *memory.Memory, n int, factor, offset float32) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), input, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorAffine.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Float32Arg(factor), Float32Arg(offset))
}

// ScaleFloat64 enqueues output[i] = input[i] * factor on the GPU.
func (ops *NativeOps) ScaleFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int, factor float64) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorScaleF64.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Float64Arg(factor))
}

// AffineFloat64 enqueues output[i] = fma(input[i], factor, offset) on the GPU.
func (ops *NativeOps) AffineFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int, factor, offset float64) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorAffineF64.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Float64Arg(factor), Float64Arg(offset))
}

// ClampFloat32 enqueues a bit-preserving float32 clamp on the GPU.
func (ops *NativeOps) ClampFloat32(stream *streams.NativeStream, input, output *memory.Memory, n int, lower, upper float32) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if math.IsNaN(float64(lower)) || math.IsNaN(float64(upper)) || lower > upper {
		return fmt.Errorf("clamp bounds must be ordered and not NaN")
	}
	if err := ops.validate(stream, uint64(n), input, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorClamp.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Float32Arg(lower), Float32Arg(upper))
}

// ClampFloat64 enqueues a bit-preserving float64 clamp on the GPU.
func (ops *NativeOps) ClampFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int, lower, upper float64) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if math.IsNaN(lower) || math.IsNaN(upper) || lower > upper {
		return fmt.Errorf("clamp bounds must be ordered and not NaN")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorClampF64.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Float64Arg(lower), Float64Arg(upper))
}

// VectorDivide enqueues output[i] = a[i] / b[i] on the GPU.
func (ops *NativeOps) VectorDivide(stream *streams.NativeStream, a, b, output *memory.Memory, n int) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), a, b, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorDivide.Launch(stream, grid, block, 0, BufferArg(a, 0), BufferArg(b, 0), BufferArg(output, 0), Uint32Arg(uint32(n)))
}

// AbsFloat32 clears each input's sign bit on the GPU.
func (ops *NativeOps) AbsFloat32(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	return ops.float32SignBits(stream, input, output, n, 0x7fffffff, 0)
}

// NegateFloat32 flips each input's sign bit on the GPU.
func (ops *NativeOps) NegateFloat32(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	return ops.float32SignBits(stream, input, output, n, 0xffffffff, 0x80000000)
}

// AbsFloat64 clears each input's sign bit on the GPU.
func (ops *NativeOps) AbsFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	return ops.float64SignBits(stream, input, output, n, 0x7fffffffffffffff, 0)
}

// NegateFloat64 flips each input's sign bit on the GPU.
func (ops *NativeOps) NegateFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	return ops.float64SignBits(stream, input, output, n, math.MaxUint64, 0x8000000000000000)
}

func (ops *NativeOps) float32SignBits(stream *streams.NativeStream, input, output *memory.Memory, n int, andMask, xorMask uint32) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), input, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorSignBits.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Uint32Arg(andMask), Uint32Arg(xorMask))
}

func (ops *NativeOps) float64SignBits(stream *streams.NativeStream, input, output *memory.Memory, n int, andMask, xorMask uint64) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input, output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.vectorSignBitsF64.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Uint64Arg(andMask), Uint64Arg(xorMask))
}

// FillFloat32 enqueues a bit-preserving float32 fill on the GPU.
func (ops *NativeOps) FillFloat32(stream *streams.NativeStream, output *memory.Memory, n int, value float32) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.fillFloat32.Launch(stream, grid, block, 0, BufferArg(output, 0), Uint32Arg(uint32(n)), Float32Arg(value))
}

// FillFloat64 enqueues a bit-preserving float64 fill on the GPU.
func (ops *NativeOps) FillFloat64(stream *streams.NativeStream, output *memory.Memory, n int, value float64) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.fillFloat64.Launch(stream, grid, block, 0, BufferArg(output, 0), Uint32Arg(uint32(n)), Float64Arg(value))
}

// SequenceFloat32 enqueues a float32 arithmetic sequence on the GPU.
func (ops *NativeOps) SequenceFloat32(stream *streams.NativeStream, output *memory.Memory, n int, start, step float32) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.sequenceFloat32.Launch(stream, grid, block, 0, BufferArg(output, 0), Uint32Arg(uint32(n)), Float32Arg(start), Float32Arg(step))
}

// SequenceFloat64 enqueues output[i] = fma(float64(i), step, start) on the GPU.
func (ops *NativeOps) SequenceFloat64(stream *streams.NativeStream, output *memory.Memory, n int, start, step float64) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", output); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.sequenceFloat64.Launch(stream, grid, block, 0, BufferArg(output, 0), Uint32Arg(uint32(n)), Float64Arg(start), Float64Arg(step))
}

// SAXPY enqueues y[i] = alpha*x[i] + y[i] on the GPU.
func (ops *NativeOps) SAXPY(stream *streams.NativeStream, alpha float32, x, y *memory.Memory, n int) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), x, y); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.saxpy.Launch(stream, grid, block, 0, Float32Arg(alpha), BufferArg(x, 0), BufferArg(y, 0), Uint32Arg(uint32(n)))
}

// SAXPYFloat64 enqueues y[i] = fma(alpha, x[i], y[i]) on the GPU.
func (ops *NativeOps) SAXPYFloat64(stream *streams.NativeStream, alpha float64, x, y *memory.Memory, n int) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", x, y); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.saxpyF64.Launch(stream, grid, block, 0, Float64Arg(alpha), BufferArg(x, 0), BufferArg(y, 0), Uint32Arg(uint32(n)))
}

// MatrixMultiply enqueues row-major output = a*b for m-by-k and k-by-n inputs.
// This baseline kernel is not an optimized replacement for cuBLAS GEMM.
func (ops *NativeOps) MatrixMultiply(stream *streams.NativeStream, a, b, output *memory.Memory, m, n, k int) error {
	if m <= 0 || n <= 0 || k <= 0 || uint64(m) > math.MaxUint32 || uint64(n) > math.MaxUint32 || uint64(k) > math.MaxUint32 {
		return fmt.Errorf("matrix dimensions must be positive 32-bit values")
	}
	if err := ops.validate(stream, uint64(m)*uint64(k), a); err != nil {
		return err
	}
	if err := ops.validate(stream, uint64(k)*uint64(n), b); err != nil {
		return err
	}
	if err := ops.validate(stream, uint64(m)*uint64(n), output); err != nil {
		return err
	}
	if output.Ptr() == a.Ptr() || output.Ptr() == b.Ptr() {
		return fmt.Errorf("matrix output cannot alias an input")
	}
	grid := Dim3{X: int((uint64(n) + 15) / 16), Y: int((uint64(m) + 15) / 16), Z: 1}
	block := Dim3{X: 16, Y: 16, Z: 1}
	return ops.matrixMultiply.Launch(stream, grid, block, 0,
		BufferArg(a, 0), BufferArg(b, 0), BufferArg(output, 0), Uint32Arg(uint32(m)), Uint32Arg(uint32(n)), Uint32Arg(uint32(k)))
}

// Sum enqueues a float32 reduction into output[0]. Atomic accumulation order
// is nondeterministic, so rounding can differ from a serial sum.
func (ops *NativeOps) Sum(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), input); err != nil {
		return err
	}
	if err := ops.validate(stream, 1, output); err != nil {
		return err
	}
	if input.Ptr() == output.Ptr() {
		return fmt.Errorf("reduction output cannot alias input")
	}
	one := Dim3{X: 1, Y: 1, Z: 1}
	if err := ops.zero.Launch(stream, one, one, 0, BufferArg(output, 0)); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	if grid.X > 128 {
		grid.X = 128
	}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.sum.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)))
}

// SumFloat64 enqueues a float64 reduction into output[0]. Atomic accumulation
// order is nondeterministic, so rounding can differ from a serial sum.
func (ops *NativeOps) SumFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int) error {
	if n <= 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("vector length must be a positive 32-bit value")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, 1, 8, "float64", output); err != nil {
		return err
	}
	if input.Ptr() == output.Ptr() {
		return fmt.Errorf("reduction output cannot alias input")
	}
	if err := ops.FillFloat64(stream, output, 1, 0); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	if grid.X > 128 {
		grid.X = 128
	}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.sumFloat64.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)))
}

// CountEqualFloat32 counts values equal to target into a device uint32.
func (ops *NativeOps) CountEqualFloat32(stream *streams.NativeStream, input, output *memory.Memory, n int, target float32) error {
	return ops.matchFloat32Value(stream, input, output, n, target, false)
}

// FindFirstFloat32 writes the first matching index, or n if absent, as uint32.
func (ops *NativeOps) FindFirstFloat32(stream *streams.NativeStream, input, output *memory.Memory, n int, target float32) error {
	return ops.matchFloat32Value(stream, input, output, n, target, true)
}

// CountEqualFloat64 counts values equal to target into a device uint32.
func (ops *NativeOps) CountEqualFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int, target float64) error {
	return ops.matchFloat64Value(stream, input, output, n, target, false)
}

// FindFirstFloat64 writes the first matching index, or n if absent, as uint32.
func (ops *NativeOps) FindFirstFloat64(stream *streams.NativeStream, input, output *memory.Memory, n int, target float64) error {
	return ops.matchFloat64Value(stream, input, output, n, target, true)
}

// ArgMinFloat32 writes the index of the first minimum into a device uint32.
func (ops *NativeOps) ArgMinFloat32(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	return ops.argExtremeFloat32(stream, input, output, scratch, n, false)
}

// ArgMaxFloat32 writes the index of the first maximum into a device uint32.
func (ops *NativeOps) ArgMaxFloat32(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	return ops.argExtremeFloat32(stream, input, output, scratch, n, true)
}

// MinElementFloat32 writes the first minimum's value and index on the device.
func (ops *NativeOps) MinElementFloat32(stream *streams.NativeStream, input, value, index, scratch *memory.Memory, n int) error {
	return ops.extremeElementFloat32(stream, input, value, index, scratch, n, false)
}

// MaxElementFloat32 writes the first maximum's value and index on the device.
func (ops *NativeOps) MaxElementFloat32(stream *streams.NativeStream, input, value, index, scratch *memory.Memory, n int) error {
	return ops.extremeElementFloat32(stream, input, value, index, scratch, n, true)
}

// ArgMinFloat64 writes the index of the first minimum into a device uint32.
func (ops *NativeOps) ArgMinFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	return ops.argExtremeFloat64(stream, input, output, scratch, n, false)
}

// ArgMaxFloat64 writes the index of the first maximum into a device uint32.
func (ops *NativeOps) ArgMaxFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	return ops.argExtremeFloat64(stream, input, output, scratch, n, true)
}

// MinElementFloat64 writes the first minimum's value and index on the device.
func (ops *NativeOps) MinElementFloat64(stream *streams.NativeStream, input, value, index, scratch *memory.Memory, n int) error {
	return ops.extremeElementFloat64(stream, input, value, index, scratch, n, false)
}

// MaxElementFloat64 writes the first maximum's value and index on the device.
func (ops *NativeOps) MaxElementFloat64(stream *streams.NativeStream, input, value, index, scratch *memory.Memory, n int) error {
	return ops.extremeElementFloat64(stream, input, value, index, scratch, n, true)
}

func (ops *NativeOps) extremeElementFloat32(stream *streams.NativeStream, input, value, index, scratch *memory.Memory, n int, maximum bool) error {
	if err := ops.validate(stream, 1, value); err != nil {
		return err
	}
	for _, buffer := range []*memory.Memory{input, index, scratch} {
		if buffer != nil && value.Ptr() == buffer.Ptr() {
			return fmt.Errorf("arg reduction value output must be distinct from input, index and scratch")
		}
	}
	if err := ops.argExtremeFloat32(stream, input, index, scratch, n, maximum); err != nil {
		return err
	}
	one := Dim3{X: 1, Y: 1, Z: 1}
	return ops.argExtremeValue.Launch(stream, one, one, 0, BufferArg(input, 0), BufferArg(index, 0), BufferArg(value, 0))
}

func (ops *NativeOps) extremeElementFloat64(stream *streams.NativeStream, input, value, index, scratch *memory.Memory, n int, maximum bool) error {
	if err := ops.validateElementSize(stream, 1, 8, "float64", value); err != nil {
		return err
	}
	for _, buffer := range []*memory.Memory{input, index, scratch} {
		if buffer != nil && value.Ptr() == buffer.Ptr() {
			return fmt.Errorf("arg reduction value output must be distinct from input, index and scratch")
		}
	}
	if err := ops.argExtremeFloat64(stream, input, index, scratch, n, maximum); err != nil {
		return err
	}
	one := Dim3{X: 1, Y: 1, Z: 1}
	return ops.argExtremeValueF64.Launch(stream, one, one, 0, BufferArg(input, 0), BufferArg(index, 0), BufferArg(value, 0))
}

func (ops *NativeOps) argExtremeFloat32(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int, maximum bool) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), input); err != nil {
		return err
	}
	if err := ops.validate(stream, 1, output); err != nil {
		return err
	}
	if err := ops.validate(stream, 2, scratch); err != nil {
		return err
	}
	if uintptr(scratch.Ptr())%8 != 0 {
		return fmt.Errorf("arg reduction scratch must be eight-byte aligned")
	}
	if input.Ptr() == output.Ptr() || input.Ptr() == scratch.Ptr() || output.Ptr() == scratch.Ptr() {
		return fmt.Errorf("arg reduction input, output and scratch must be distinct")
	}
	one := Dim3{X: 1, Y: 1, Z: 1}
	if err := ops.setUint64.Launch(stream, one, one, 0, BufferArg(scratch, 0), Uint64Arg(math.MaxUint64)); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	if grid.X > 128 {
		grid.X = 128
	}
	block := Dim3{X: 256, Y: 1, Z: 1}
	mode := uint32(0)
	if maximum {
		mode = 1
	}
	if err := ops.argExtreme.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(scratch, 0), Uint32Arg(uint32(n)), Uint32Arg(mode)); err != nil {
		return err
	}
	return ops.argExtremeIndex.Launch(stream, one, one, 0, BufferArg(scratch, 0), BufferArg(output, 0))
}

func (ops *NativeOps) argExtremeFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int, maximum bool) error {
	if n <= 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("vector length must be a positive 32-bit value")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input); err != nil {
		return err
	}
	if err := ops.validate(stream, 1, output); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, 1, 8, "float64 arg reduction scratch", scratch); err != nil {
		return err
	}
	if uintptr(scratch.Ptr())%8 != 0 {
		return fmt.Errorf("arg reduction scratch must be eight-byte aligned")
	}
	if input.Ptr() == output.Ptr() || input.Ptr() == scratch.Ptr() || output.Ptr() == scratch.Ptr() {
		return fmt.Errorf("arg reduction input, output and scratch must be distinct")
	}
	one := Dim3{X: 1, Y: 1, Z: 1}
	if err := ops.setUint64.Launch(stream, one, one, 0, BufferArg(scratch, 0), Uint64Arg(math.MaxUint64)); err != nil {
		return err
	}
	if err := ops.setUint32.Launch(stream, one, one, 0, BufferArg(output, 0), Uint32Arg(uint32(n))); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	if grid.X > 128 {
		grid.X = 128
	}
	block := Dim3{X: 256, Y: 1, Z: 1}
	mode := uint32(0)
	if maximum {
		mode = 1
	}
	if err := ops.argExtremeF64.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(scratch, 0), Uint32Arg(uint32(n)), Uint32Arg(mode)); err != nil {
		return err
	}
	return ops.argExtremeIndexF64.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(scratch, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Uint32Arg(mode))
}

func (ops *NativeOps) matchFloat32Value(stream *streams.NativeStream, input, output *memory.Memory, n int, target float32, findFirst bool) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	if err := ops.validate(stream, uint64(n), input); err != nil {
		return err
	}
	if err := ops.validate(stream, 1, output); err != nil {
		return err
	}
	if input.Ptr() == output.Ptr() {
		return fmt.Errorf("match output cannot alias input")
	}
	initial, mode := uint32(0), uint32(0)
	if findFirst {
		initial, mode = uint32(n), 1
	}
	one := Dim3{X: 1, Y: 1, Z: 1}
	if err := ops.setUint32.Launch(stream, one, one, 0, BufferArg(output, 0), Uint32Arg(initial)); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.matchFloat32.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Float32Arg(target), Uint32Arg(mode))
}

func (ops *NativeOps) matchFloat64Value(stream *streams.NativeStream, input, output *memory.Memory, n int, target float64, findFirst bool) error {
	if n <= 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("vector length must be a positive 32-bit value")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input); err != nil {
		return err
	}
	if err := ops.validate(stream, 1, output); err != nil {
		return err
	}
	if input.Ptr() == output.Ptr() {
		return fmt.Errorf("match output cannot alias input")
	}
	initial, mode := uint32(0), uint32(0)
	if findFirst {
		initial, mode = uint32(n), 1
	}
	one := Dim3{X: 1, Y: 1, Z: 1}
	if err := ops.setUint32.Launch(stream, one, one, 0, BufferArg(output, 0), Uint32Arg(initial)); err != nil {
		return err
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.matchFloat64.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Float64Arg(target), Uint32Arg(mode))
}

// SelectEqualFloat32 stably compacts matching values and writes their count.
func (ops *NativeOps) SelectEqualFloat32(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float32) error {
	return ops.compactEqualFloat32(stream, input, output, scratchA, scratchB, count, n, target, false)
}

// PartitionEqualFloat32 stably groups matching values before other values.
func (ops *NativeOps) PartitionEqualFloat32(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float32) error {
	return ops.compactEqualFloat32(stream, input, output, scratchA, scratchB, count, n, target, true)
}

// SelectPredicateFloat32 stably compacts values matching a supported predicate.
// Predicate modes are 0=nonzero, 1=positive, 2=negative, 3=even index,
// 4=even integer conversion, and 5=odd integer conversion.
func (ops *NativeOps) SelectPredicateFloat32(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, predicate uint32) error {
	return ops.compactPredicateFloat32(stream, input, output, scratchA, scratchB, count, n, predicate, false)
}

// PartitionPredicateFloat32 stably groups matching values before other values.
// Predicate modes are 0=nonzero, 1=positive, 2=negative, 3=even index,
// 4=even integer conversion, and 5=odd integer conversion.
func (ops *NativeOps) PartitionPredicateFloat32(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, predicate uint32) error {
	return ops.compactPredicateFloat32(stream, input, output, scratchA, scratchB, count, n, predicate, true)
}

// SelectEqualFloat64 stably compacts matching values and writes their count.
func (ops *NativeOps) SelectEqualFloat64(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float64) error {
	return ops.compactEqualFloat64(stream, input, output, scratchA, scratchB, count, n, target, false)
}

// PartitionEqualFloat64 stably groups matching values before other values.
func (ops *NativeOps) PartitionEqualFloat64(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float64) error {
	return ops.compactEqualFloat64(stream, input, output, scratchA, scratchB, count, n, target, true)
}

// UniqueFloat32 stably removes adjacent values equal under IEEE float32 equality.
func (ops *NativeOps) UniqueFloat32(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int) error {
	if n <= 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("vector length must be a positive 32-bit value")
	}
	buffers := []*memory.Memory{input, output, scratchA, scratchB}
	if err := ops.validate(stream, uint64(n), buffers...); err != nil {
		return err
	}
	if err := ops.validate(stream, 1, count); err != nil {
		return err
	}
	buffers = append(buffers, count)
	for i := range buffers {
		for j := 0; j < i; j++ {
			if buffers[i].Ptr() == buffers[j].Ptr() {
				return fmt.Errorf("unique input, output, scratch and count buffers must be distinct")
			}
		}
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if err := ops.markUnique.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(scratchA, 0), Uint32Arg(uint32(n))); err != nil {
		return err
	}
	prefix, err := ops.scanFlags(stream, scratchA, scratchB, n, grid, block)
	if err != nil {
		return err
	}
	return ops.scatterUnique.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(prefix, 0), BufferArg(output, 0), BufferArg(count, 0), Uint32Arg(uint32(n)))
}

// UniqueFloat64 stably removes adjacent values equal under IEEE float64 equality.
func (ops *NativeOps) UniqueFloat64(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int) error {
	if n <= 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("vector length must be a positive 32-bit value")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input, output); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, uint64(n), 4, "unique flags", scratchA, scratchB); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, 1, 4, "unique count", count); err != nil {
		return err
	}
	buffers := []*memory.Memory{input, output, scratchA, scratchB, count}
	for i := range buffers {
		for j := 0; j < i; j++ {
			if buffers[i].Ptr() == buffers[j].Ptr() {
				return fmt.Errorf("unique input, output, scratch and count buffers must be distinct")
			}
		}
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if err := ops.markUniqueF64.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(scratchA, 0), Uint32Arg(uint32(n))); err != nil {
		return err
	}
	prefix, err := ops.scanFlags(stream, scratchA, scratchB, n, grid, block)
	if err != nil {
		return err
	}
	return ops.scatterUniqueF64.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(prefix, 0), BufferArg(output, 0), BufferArg(count, 0), Uint32Arg(uint32(n)))
}

func (ops *NativeOps) compactEqualFloat32(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float32, partition bool) error {
	if n <= 0 {
		return fmt.Errorf("vector length must be positive")
	}
	buffers := []*memory.Memory{input, output, scratchA, scratchB}
	if err := ops.validate(stream, uint64(n), buffers...); err != nil {
		return err
	}
	if err := ops.validate(stream, 1, count); err != nil {
		return err
	}
	buffers = append(buffers, count)
	for i := range buffers {
		for j := 0; j < i; j++ {
			if buffers[i].Ptr() == buffers[j].Ptr() {
				return fmt.Errorf("selection buffers must be distinct")
			}
		}
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if err := ops.markEqual.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(scratchA, 0), Uint32Arg(uint32(n)), Float32Arg(target)); err != nil {
		return err
	}
	src, err := ops.scanFlags(stream, scratchA, scratchB, n, grid, block)
	if err != nil {
		return err
	}
	mode := uint32(0)
	if partition {
		mode = 1
	}
	return ops.scatterEqual.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(src, 0), BufferArg(output, 0), BufferArg(count, 0),
		Uint32Arg(uint32(n)), Float32Arg(target), Uint32Arg(mode))
}

func (ops *NativeOps) compactPredicateFloat32(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, predicate uint32, partition bool) error {
	if n <= 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("vector length must be a positive 32-bit value")
	}
	if predicate > 5 {
		return fmt.Errorf("unsupported float32 predicate mode: %d", predicate)
	}
	if err := ops.validateElementSize(stream, uint64(n), 4, "float32", input, output); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, uint64(n), 4, "selection flags", scratchA, scratchB); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, 1, 4, "selection count", count); err != nil {
		return err
	}
	buffers := []*memory.Memory{input, output, scratchA, scratchB, count}
	for i := range buffers {
		for j := 0; j < i; j++ {
			if buffers[i].Ptr() == buffers[j].Ptr() {
				return fmt.Errorf("selection buffers must be distinct")
			}
		}
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if err := ops.markPredicate.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(scratchA, 0), Uint32Arg(uint32(n)), Uint32Arg(predicate)); err != nil {
		return err
	}
	prefix, err := ops.scanFlags(stream, scratchA, scratchB, n, grid, block)
	if err != nil {
		return err
	}
	mode := uint32(0)
	if partition {
		mode = 1
	}
	return ops.scatterPredicate.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(prefix, 0), BufferArg(output, 0), BufferArg(count, 0),
		Uint32Arg(uint32(n)), Uint32Arg(mode))
}

func (ops *NativeOps) compactEqualFloat64(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float64, partition bool) error {
	if n <= 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("vector length must be a positive 32-bit value")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input, output); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, uint64(n), 4, "selection flags", scratchA, scratchB); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, 1, 4, "selection count", count); err != nil {
		return err
	}
	buffers := []*memory.Memory{input, output, scratchA, scratchB, count}
	for i := range buffers {
		for j := 0; j < i; j++ {
			if buffers[i].Ptr() == buffers[j].Ptr() {
				return fmt.Errorf("selection buffers must be distinct")
			}
		}
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if err := ops.markEqualF64.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(scratchA, 0), Uint32Arg(uint32(n)), Float64Arg(target)); err != nil {
		return err
	}
	src, err := ops.scanFlags(stream, scratchA, scratchB, n, grid, block)
	if err != nil {
		return err
	}
	mode := uint32(0)
	if partition {
		mode = 1
	}
	return ops.scatterEqualF64.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(src, 0), BufferArg(output, 0), BufferArg(count, 0),
		Uint32Arg(uint32(n)), Float64Arg(target), Uint32Arg(mode))
}

func (ops *NativeOps) scanFlags(stream *streams.NativeStream, scratchA, scratchB *memory.Memory, n int, grid, block Dim3) (*memory.Memory, error) {
	if n <= 1024*1024 {
		blocks := (n + 1023) / 1024
		scanGrid := Dim3{X: blocks, Y: 1, Z: 1}
		scanBlock := Dim3{X: 1024, Y: 1, Z: 1}
		if err := ops.scanUintBlock.Launch(stream, scanGrid, scanBlock, 0,
			BufferArg(scratchA, 0), BufferArg(scratchB, 0), Uint32Arg(uint32(n)), Uint32Arg(0), Uint32Arg(uint32(n))); err != nil {
			return nil, err
		}
		if blocks > 1 {
			if err := ops.scanUintBlock.Launch(stream, Dim3{X: 1, Y: 1, Z: 1}, scanBlock, 0,
				BufferArg(scratchB, 0), BufferArg(scratchA, 0), Uint32Arg(uint32(blocks)), Uint32Arg(1), Uint32Arg(uint32(n))); err != nil {
				return nil, err
			}
			if err := ops.scanUintOffsets.Launch(stream, scanGrid, scanBlock, 0,
				BufferArg(scratchB, 0), BufferArg(scratchA, 0), Uint32Arg(uint32(n))); err != nil {
				return nil, err
			}
		}
		return scratchB, nil
	}
	src, dst := scratchA, scratchB
	for offset := uint64(1); offset < uint64(n); offset *= 2 {
		if err := ops.scanUint32.Launch(stream, grid, block, 0,
			BufferArg(src, 0), BufferArg(dst, 0), Uint32Arg(uint32(n)), Uint32Arg(uint32(offset))); err != nil {
			return nil, err
		}
		src, dst = dst, src
	}
	return src, nil
}

// SetUnionUint32 enqueues a sorted multiset union.
func (ops *NativeOps) SetUnionUint32(stream *streams.NativeStream, a, b, output, merged, scratchA, scratchB, count *memory.Memory, n, m int) error {
	return ops.setMergeUint32(stream, a, b, output, merged, scratchA, scratchB, count, n, m, false)
}

// SetSymmetricDifferenceUint32 enqueues a sorted multiset symmetric difference.
func (ops *NativeOps) SetSymmetricDifferenceUint32(stream *streams.NativeStream, a, b, output, merged, scratchA, scratchB, count *memory.Memory, n, m int) error {
	return ops.setMergeUint32(stream, a, b, output, merged, scratchA, scratchB, count, n, m, true)
}

func (ops *NativeOps) setMergeUint32(stream *streams.NativeStream, a, b, output, merged, scratchA, scratchB, count *memory.Memory, n, m int, symmetric bool) error {
	if n <= 0 || m <= 0 || uint64(n)+uint64(m) > math.MaxUint32 || uint64(n)+uint64(m) > uint64(^uint(0)>>1) {
		return fmt.Errorf("set input lengths must be positive with a 32-bit total")
	}
	if err := ops.validate(stream, uint64(n), a); err != nil {
		return err
	}
	if err := ops.validate(stream, uint64(m), b); err != nil {
		return err
	}
	buffers := []*memory.Memory{output, merged, scratchA, scratchB}
	if err := ops.validate(stream, uint64(n)+uint64(m), buffers...); err != nil {
		return err
	}
	if err := ops.validate(stream, 1, count); err != nil {
		return err
	}
	buffers = append(buffers, count)
	for i, buffer := range buffers {
		if buffer.Ptr() == a.Ptr() || buffer.Ptr() == b.Ptr() {
			return fmt.Errorf("set output, scratch and count must not alias inputs")
		}
		for j := 0; j < i; j++ {
			if buffer.Ptr() == buffers[j].Ptr() {
				return fmt.Errorf("set output, scratch and count must be distinct")
			}
		}
	}
	grid := Dim3{X: int((uint64(n) + uint64(m) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	mode := uint32(0)
	if symmetric {
		mode = 1
	}
	if err := ops.setUnionUint32.Launch(stream, grid, block, 0,
		BufferArg(a, 0), BufferArg(b, 0), BufferArg(merged, 0), BufferArg(scratchA, 0),
		Uint32Arg(uint32(n)), Uint32Arg(uint32(m)), Uint32Arg(mode)); err != nil {
		return err
	}
	total := n + m
	prefix, err := ops.scanFlags(stream, scratchA, scratchB, total, grid, block)
	if err != nil {
		return err
	}
	return ops.scatterMarked.Launch(stream, grid, block, 0,
		BufferArg(merged, 0), BufferArg(prefix, 0), BufferArg(output, 0), BufferArg(count, 0), Uint32Arg(uint32(total)))
}

// SetIntersectionUint32 enqueues a sorted multiset intersection.
func (ops *NativeOps) SetIntersectionUint32(stream *streams.NativeStream, a, b, output, scratchA, scratchB, count *memory.Memory, n, m int) error {
	return ops.setOperationUint32(stream, a, b, output, scratchA, scratchB, count, n, m, false)
}

// SetDifferenceUint32 enqueues a sorted multiset difference A minus B.
func (ops *NativeOps) SetDifferenceUint32(stream *streams.NativeStream, a, b, output, scratchA, scratchB, count *memory.Memory, n, m int) error {
	return ops.setOperationUint32(stream, a, b, output, scratchA, scratchB, count, n, m, true)
}

func (ops *NativeOps) setOperationUint32(stream *streams.NativeStream, a, b, output, scratchA, scratchB, count *memory.Memory, n, m int, difference bool) error {
	if n <= 0 || m <= 0 {
		return fmt.Errorf("set input lengths must be positive")
	}
	buffers := []*memory.Memory{a, output, scratchA, scratchB}
	if err := ops.validate(stream, uint64(n), buffers...); err != nil {
		return err
	}
	if err := ops.validate(stream, uint64(m), b); err != nil {
		return err
	}
	if err := ops.validate(stream, 1, count); err != nil {
		return err
	}
	buffers = append(buffers, count)
	for i := 1; i < len(buffers); i++ {
		if buffers[i].Ptr() == b.Ptr() {
			return fmt.Errorf("set output, scratch and count buffers must not alias an input")
		}
		for j := 0; j < i; j++ {
			if buffers[i].Ptr() == buffers[j].Ptr() {
				return fmt.Errorf("set output, scratch and count buffers must be distinct")
			}
		}
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	mode := uint32(0)
	if difference {
		mode = 1
	}
	if err := ops.setMarkUint32.Launch(stream, grid, block, 0,
		BufferArg(a, 0), BufferArg(b, 0), BufferArg(scratchA, 0),
		Uint32Arg(uint32(n)), Uint32Arg(uint32(m)), Uint32Arg(mode)); err != nil {
		return err
	}
	src, err := ops.scanFlags(stream, scratchA, scratchB, n, grid, block)
	if err != nil {
		return err
	}
	return ops.scatterMarked.Launch(stream, grid, block, 0,
		BufferArg(a, 0), BufferArg(src, 0), BufferArg(output, 0), BufferArg(count, 0), Uint32Arg(uint32(n)))
}

// InclusiveScan enqueues a parallel float32 prefix sum using caller-provided
// scratch space. All three buffers must be distinct and contain n elements.
// Up to 1024 elements use one shared-memory block. Up to 1048576 elements use
// a hierarchical block scan; larger inputs use O(n log n) multi-pass scans.
// Accumulation order is parallel and varies with input size.
func (ops *NativeOps) InclusiveScan(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	return ops.scan(stream, input, output, scratch, n, false)
}

// ExclusiveScan enqueues a parallel float32 prefix sum excluding each element,
// initialized to zero. The buffers have the same requirements and complexity
// as InclusiveScan.
func (ops *NativeOps) ExclusiveScan(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	return ops.scanWithInitial(stream, input, output, scratch, n, true, 0)
}

// ExclusiveScanWithInit enqueues an exclusive float32 prefix sum starting at
// initial. Buffer requirements match ExclusiveScan.
func (ops *NativeOps) ExclusiveScanWithInit(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int, initial float32) error {
	return ops.scanWithInitial(stream, input, output, scratch, n, true, initial)
}

func (ops *NativeOps) scan(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int, exclusive bool) error {
	return ops.scanWithInitial(stream, input, output, scratch, n, exclusive, 0)
}

func (ops *NativeOps) scanWithInitial(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int, exclusive bool, initial float32) error {
	if n <= 0 {
		return fmt.Errorf("scan length must be positive")
	}
	if err := ops.validate(stream, uint64(n), input, output, scratch); err != nil {
		return err
	}
	if input.Ptr() == output.Ptr() || input.Ptr() == scratch.Ptr() || output.Ptr() == scratch.Ptr() {
		return fmt.Errorf("scan input, output and scratch must be distinct")
	}
	if n <= 1024*1024 {
		var shift uint32
		if exclusive {
			shift = 1
		}
		blocks := (n + 1023) / 1024
		grid := Dim3{X: blocks, Y: 1, Z: 1}
		block := Dim3{X: 1024, Y: 1, Z: 1}
		if err := ops.scanBlock.Launch(stream, grid, block, 0,
			BufferArg(input, 0), BufferArg(output, 0), BufferArg(scratch, 0), Uint32Arg(uint32(n)), Uint32Arg(shift), Float32Arg(initial)); err != nil {
			return err
		}
		if blocks == 1 {
			return nil
		}
		offset := int64(blocks * 4)
		if err := ops.scanBlock.Launch(stream, Dim3{X: 1, Y: 1, Z: 1}, block, 0,
			BufferArg(scratch, 0), BufferArg(scratch, offset), BufferArg(scratch, 0), Uint32Arg(uint32(blocks)), Uint32Arg(0), Float32Arg(0)); err != nil {
			return err
		}
		return ops.scanOffsets.Launch(stream, grid, block, 0, BufferArg(output, 0), BufferArg(scratch, offset), Uint32Arg(uint32(n)))
	}
	passes := 0
	for offset := uint64(1); offset < uint64(n); offset *= 2 {
		passes++
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if passes == 0 && !exclusive {
		return ops.scanStep.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Uint32Arg(0))
	}
	src, dst := input, output
	if (!exclusive && passes%2 == 0) || (exclusive && passes%2 != 0) {
		dst = scratch
	}
	if exclusive {
		if err := ops.scanShift.Launch(stream, grid, block, 0, BufferArg(src, 0), BufferArg(dst, 0), Uint32Arg(uint32(n)), Float32Arg(initial)); err != nil {
			return err
		}
		src = dst
		if dst == output {
			dst = scratch
		} else {
			dst = output
		}
	}
	for offset := uint64(1); offset < uint64(n); offset *= 2 {
		if err := ops.scanStep.Launch(stream, grid, block, 0, BufferArg(src, 0), BufferArg(dst, 0), Uint32Arg(uint32(n)), Uint32Arg(uint32(offset))); err != nil {
			return err
		}
		src = dst
		if dst == output {
			dst = scratch
		} else {
			dst = output
		}
	}
	return nil
}

// InclusiveScanFloat64 enqueues a parallel float64 prefix sum. Input, output
// and scratch must be distinct and contain n elements.
func (ops *NativeOps) InclusiveScanFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	return ops.scanFloat64(stream, input, output, scratch, n, false)
}

// ExclusiveScanFloat64 enqueues a parallel float64 prefix sum excluding each
// input element. Buffer requirements match InclusiveScanFloat64.
func (ops *NativeOps) ExclusiveScanFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	return ops.scanFloat64(stream, input, output, scratch, n, true)
}

func (ops *NativeOps) scanFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int, exclusive bool) error {
	if n <= 0 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("scan length must be a positive 32-bit value")
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input, output, scratch); err != nil {
		return err
	}
	if input.Ptr() == output.Ptr() || input.Ptr() == scratch.Ptr() || output.Ptr() == scratch.Ptr() {
		return fmt.Errorf("scan input, output and scratch must be distinct")
	}
	if n <= 1024*1024 {
		var shift uint32
		if exclusive {
			shift = 1
		}
		blocks := (n + 1023) / 1024
		grid := Dim3{X: blocks, Y: 1, Z: 1}
		block := Dim3{X: 1024, Y: 1, Z: 1}
		if err := ops.scanBlockF64.Launch(stream, grid, block, 0,
			BufferArg(input, 0), BufferArg(output, 0), BufferArg(scratch, 0), Uint32Arg(uint32(n)), Uint32Arg(shift)); err != nil {
			return err
		}
		if blocks == 1 {
			return nil
		}
		offset := int64(blocks * 8)
		if err := ops.scanBlockF64.Launch(stream, Dim3{X: 1, Y: 1, Z: 1}, block, 0,
			BufferArg(scratch, 0), BufferArg(scratch, offset), BufferArg(scratch, 0), Uint32Arg(uint32(blocks)), Uint32Arg(0)); err != nil {
			return err
		}
		return ops.scanOffsetsF64.Launch(stream, grid, block, 0, BufferArg(output, 0), BufferArg(scratch, offset), Uint32Arg(uint32(n)))
	}
	passes := 0
	for offset := uint64(1); offset < uint64(n); offset *= 2 {
		passes++
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if passes == 0 && !exclusive {
		return ops.scanStepF64.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Uint32Arg(0))
	}
	src, dst := input, output
	if (!exclusive && passes%2 == 0) || (exclusive && passes%2 != 0) {
		dst = scratch
	}
	if exclusive {
		if err := ops.scanShiftF64.Launch(stream, grid, block, 0, BufferArg(src, 0), BufferArg(dst, 0), Uint32Arg(uint32(n))); err != nil {
			return err
		}
		src = dst
		if dst == output {
			dst = scratch
		} else {
			dst = output
		}
	}
	for offset := uint64(1); offset < uint64(n); offset *= 2 {
		if err := ops.scanStepF64.Launch(stream, grid, block, 0, BufferArg(src, 0), BufferArg(dst, 0), Uint32Arg(uint32(n)), Uint32Arg(uint32(offset))); err != nil {
			return err
		}
		src = dst
		if dst == output {
			dst = scratch
		} else {
			dst = output
		}
	}
	return nil
}

// SetIntersectionFloat32 compacts the distinct values from ascending inputA
// that also occur in ascending inputB. Inputs must be finite; output must be
// distinct from the inputs and contain at least min(n,m) elements.
func (ops *NativeOps) SetIntersectionFloat32(stream *streams.NativeStream, inputA, inputB, output, scratchA, scratchB, count *memory.Memory, n, m int) error {
	if n <= 0 || m <= 0 || uint64(n) > math.MaxUint32 || uint64(m) > math.MaxUint32 {
		return fmt.Errorf("set intersection lengths must be positive 32-bit values")
	}
	outputCount := min(uint64(n), uint64(m))
	if err := ops.validateElementSize(stream, uint64(n), 4, "float32", inputA); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, uint64(m), 4, "float32", inputB); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, outputCount, 4, "set intersection output", output); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, uint64(n), 4, "set intersection scratch", scratchA, scratchB); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, 1, 4, "set intersection count", count); err != nil {
		return err
	}
	buffers := []*memory.Memory{inputA, inputB, output, scratchA, scratchB, count}
	for i := 2; i < len(buffers); i++ {
		for j := 0; j < i; j++ {
			if buffers[i].Ptr() == buffers[j].Ptr() {
				return fmt.Errorf("set intersection output, scratch and count buffers must be distinct from inputs and each other")
			}
		}
	}
	grid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if err := ops.markIntersectionF32.Launch(stream, grid, block, 0,
		BufferArg(inputA, 0), BufferArg(inputB, 0), BufferArg(scratchA, 0), Uint32Arg(uint32(n)), Uint32Arg(uint32(m))); err != nil {
		return err
	}
	prefix, err := ops.scanFlags(stream, scratchA, scratchB, n, grid, block)
	if err != nil {
		return err
	}
	return ops.scatterMarked.Launch(stream, grid, block, 0,
		BufferArg(inputA, 0), BufferArg(prefix, 0), BufferArg(output, 0), BufferArg(count, 0), Uint32Arg(uint32(n)))
}

// MergeFloat32 enqueues a stable merge of two finite, ascending float32 inputs.
// Equal values from inputA precede equal values from inputB. Output must be
// distinct from both inputs and contain n+m elements.
func (ops *NativeOps) MergeFloat32(stream *streams.NativeStream, inputA, inputB, output *memory.Memory, n, m int) error {
	if n < 0 || m < 0 || uint64(n)+uint64(m) > math.MaxUint32 || uint64(n)+uint64(m) > uint64(^uint(0)>>1) {
		return fmt.Errorf("merge lengths must be nonnegative and total at most %d", uint64(math.MaxUint32))
	}
	total := uint64(n) + uint64(m)
	if total == 0 {
		return nil
	}
	if n == 0 {
		inputA = inputB
	}
	if m == 0 {
		inputB = inputA
	}
	if err := ops.validateElementSize(stream, max(uint64(n), 1), 4, "float32", inputA); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, max(uint64(m), 1), 4, "float32", inputB); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, total, 4, "float32", output); err != nil {
		return err
	}
	if output.Ptr() == inputA.Ptr() || output.Ptr() == inputB.Ptr() {
		return fmt.Errorf("merge output must be distinct from both inputs")
	}
	grid := Dim3{X: int((total + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.mergeFloat32.Launch(stream, grid, block, 0,
		BufferArg(inputA, 0), BufferArg(inputB, 0), BufferArg(output, 0),
		Uint32Arg(uint32(n)), Uint32Arg(uint32(m)), Uint32Arg(uint32(total)))
}

// SortByKeyFloat32 enqueues a stable ascending sort of finite float32 keys,
// carrying the corresponding float32 values. Scratch buffers must be distinct
// and contain at least the next power of two elements.
func (ops *NativeOps) SortByKeyFloat32(stream *streams.NativeStream, keys, values, scratchKeys, scratchValues, scratchIndices *memory.Memory, n int) error {
	if n <= 0 || uint64(n) > 1<<31 {
		return fmt.Errorf("sort-by-key length must be between 1 and %d", uint64(1)<<31)
	}
	padded := uint64(1)
	for padded < uint64(n) {
		padded *= 2
	}
	if err := ops.validateElementSize(stream, uint64(n), 4, "float32 keys", keys); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, uint64(n), 4, "float32 values", values); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, padded, 4, "sort-by-key scratch", scratchKeys, scratchValues, scratchIndices); err != nil {
		return err
	}
	buffers := []*memory.Memory{keys, values, scratchKeys, scratchValues, scratchIndices}
	for i := range buffers {
		for j := 0; j < i; j++ {
			if buffers[i].Ptr() == buffers[j].Ptr() {
				return fmt.Errorf("sort-by-key buffers must be distinct")
			}
		}
	}
	grid := Dim3{X: int((padded + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if err := ops.sortByKeyInit.Launch(stream, grid, block, 0,
		BufferArg(keys, 0), BufferArg(values, 0), BufferArg(scratchKeys, 0),
		BufferArg(scratchValues, 0), BufferArg(scratchIndices, 0),
		Uint32Arg(uint32(n)), Uint32Arg(uint32(padded))); err != nil {
		return err
	}
	for width := uint64(2); width <= padded; width *= 2 {
		for stride := width / 2; stride > 0; stride /= 2 {
			if err := ops.sortByKeyStep.Launch(stream, grid, block, 0,
				BufferArg(scratchKeys, 0), BufferArg(scratchValues, 0), BufferArg(scratchIndices, 0),
				Uint32Arg(uint32(padded)), Uint32Arg(uint32(width)), Uint32Arg(uint32(stride))); err != nil {
				return err
			}
		}
	}
	outputGrid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	return ops.sortByKeyCopy.Launch(stream, outputGrid, block, 0,
		BufferArg(keys, 0), BufferArg(values, 0), BufferArg(scratchKeys, 0), BufferArg(scratchValues, 0), Uint32Arg(uint32(n)))
}

// SortFloat32 enqueues a baseline bitonic sort into output. Scratch must be
// distinct and contain at least the next power of two elements. Numeric values
// sort ascending with -0 before +0; NaNs follow numbers, ordered by sign and
// payload. The algorithm performs O(n log^2 n) work and is not stable.
func (ops *NativeOps) SortFloat32(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if n <= 0 || uint64(n) > 1<<31 {
		return fmt.Errorf("sort length must be between 1 and %d", uint64(1)<<31)
	}
	padded := uint64(1)
	for padded < uint64(n) {
		padded *= 2
	}
	if err := ops.validate(stream, uint64(n), input, output); err != nil {
		return err
	}
	if err := ops.validate(stream, padded, scratch); err != nil {
		return err
	}
	if scratch.Ptr() == input.Ptr() || scratch.Ptr() == output.Ptr() {
		return fmt.Errorf("sort scratch must be distinct from input and output")
	}
	grid := Dim3{X: int((padded + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if err := ops.sortInit.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(scratch, 0), Uint32Arg(uint32(n)), Uint32Arg(uint32(padded))); err != nil {
		return err
	}
	for width := uint64(2); width <= padded; width *= 2 {
		for stride := width / 2; stride > 0; stride /= 2 {
			if err := ops.sortStep.Launch(stream, grid, block, 0,
				BufferArg(scratch, 0), Uint32Arg(uint32(padded)), Uint32Arg(uint32(width)), Uint32Arg(uint32(stride))); err != nil {
				return err
			}
		}
	}
	outputGrid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	return ops.scanStep.Launch(stream, outputGrid, block, 0,
		BufferArg(scratch, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Uint32Arg(0))
}

// SortFloat64 enqueues a baseline bitonic sort into output. Scratch must be
// distinct and contain at least the next power of two elements. Numeric values
// sort ascending with -0 before +0; NaNs follow numbers, ordered by sign and
// payload. The algorithm performs O(n log^2 n) work and is not stable.
func (ops *NativeOps) SortFloat64(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	if n <= 0 || uint64(n) > 1<<31 {
		return fmt.Errorf("sort length must be between 1 and %d", uint64(1)<<31)
	}
	padded := uint64(1)
	for padded < uint64(n) {
		padded *= 2
	}
	if err := ops.validateElementSize(stream, uint64(n), 8, "float64", input, output); err != nil {
		return err
	}
	if err := ops.validateElementSize(stream, padded, 8, "float64 scratch", scratch); err != nil {
		return err
	}
	if scratch.Ptr() == input.Ptr() || scratch.Ptr() == output.Ptr() {
		return fmt.Errorf("sort scratch must be distinct from input and output")
	}
	grid := Dim3{X: int((padded + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	if err := ops.sortInitF64.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(scratch, 0), Uint32Arg(uint32(n)), Uint32Arg(uint32(padded))); err != nil {
		return err
	}
	for width := uint64(2); width <= padded; width *= 2 {
		for stride := width / 2; stride > 0; stride /= 2 {
			if err := ops.sortStepF64.Launch(stream, grid, block, 0,
				BufferArg(scratch, 0), Uint32Arg(uint32(padded)), Uint32Arg(uint32(width)), Uint32Arg(uint32(stride))); err != nil {
				return err
			}
		}
	}
	outputGrid := Dim3{X: int((uint64(n) + 255) / 256), Y: 1, Z: 1}
	return ops.scanStepF64.Launch(stream, outputGrid, block, 0,
		BufferArg(scratch, 0), BufferArg(output, 0), Uint32Arg(uint32(n)), Uint32Arg(0))
}

// Convolution2D enqueues valid-position cross-correlation with zero padding
// outside the right and bottom input boundaries.
func (ops *NativeOps) Convolution2D(stream *streams.NativeStream, input, filter, output *memory.Memory, inputWidth, inputHeight, filterWidth, filterHeight, outputWidth, outputHeight int) error {
	for _, dim := range []int{inputWidth, inputHeight, filterWidth, filterHeight, outputWidth, outputHeight} {
		if dim <= 0 || uint64(dim) > math.MaxUint32 {
			return fmt.Errorf("convolution dimensions must be positive 32-bit values")
		}
	}
	if uint64(outputWidth)+uint64(filterWidth)-2 > math.MaxUint32 || uint64(outputHeight)+uint64(filterHeight)-2 > math.MaxUint32 {
		return fmt.Errorf("convolution coordinates exceed the supported range")
	}
	if err := ops.validate(stream, uint64(inputWidth)*uint64(inputHeight), input); err != nil {
		return err
	}
	if err := ops.validate(stream, uint64(filterWidth)*uint64(filterHeight), filter); err != nil {
		return err
	}
	count := uint64(outputWidth) * uint64(outputHeight)
	if err := ops.validate(stream, count, output); err != nil {
		return err
	}
	if output.Ptr() == input.Ptr() || output.Ptr() == filter.Ptr() {
		return fmt.Errorf("convolution output cannot alias an input")
	}
	grid := Dim3{X: int((count + 255) / 256), Y: 1, Z: 1}
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.convolution.Launch(stream, grid, block, 0,
		BufferArg(input, 0), BufferArg(filter, 0), BufferArg(output, 0),
		Uint32Arg(uint32(inputWidth)), Uint32Arg(uint32(inputHeight)),
		Uint32Arg(uint32(filterWidth)), Uint32Arg(uint32(filterHeight)),
		Uint32Arg(uint32(outputWidth)), Uint32Arg(uint32(outputHeight)))
}

// Close synchronizes outstanding operations and unloads the GPU kernels.
func (ops *NativeOps) Close() error {
	if ops == nil || ops.module == nil {
		return nil
	}
	return ops.module.Close()
}

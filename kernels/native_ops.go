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

.visible .entry gocuda_sum(
	.param .u64 input, .param .u64 output, .param .u32 n
) {
	.reg .pred %p;
	.reg .b32 %r<5>;
	.reg .b64 %rd<5>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p, %r2, %r1;
	@%p bra SUM_DONE;
	mul.wide.u32 %rd3, %r2, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f1, [%rd4];
	atom.global.add.f32 %f2, [%rd2], %f1;
SUM_DONE:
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

.visible .entry gocuda_scan_shift(
	.param .u64 input, .param .u64 output, .param .u32 n
) {
	.reg .pred %p<3>;
	.reg .b32 %r<6>;
	.reg .b64 %rd<6>;
	.reg .f32 %f;
	ld.param.u64 %rd1, [input];
	ld.param.u64 %rd2, [output];
	ld.param.u32 %r1, [n];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mad.lo.u32 %r2, %r3, %r4, %r2;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra SHIFT_DONE;
	mov.f32 %f, 0f00000000;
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

// NativeOps provides GPU implementations of selected float32 operations.
// The PTX requires a GPU with compute capability 7.0 or newer.
type NativeOps struct {
	module         *NativeModule
	vectorAdd      *NativeFunction
	saxpy          *NativeFunction
	matrixMultiply *NativeFunction
	zero           *NativeFunction
	setUint32      *NativeFunction
	matchFloat32   *NativeFunction
	markEqual      *NativeFunction
	scanUint32     *NativeFunction
	scatterEqual   *NativeFunction
	setMarkUint32  *NativeFunction
	scatterMarked  *NativeFunction
	sum            *NativeFunction
	scanStep       *NativeFunction
	scanShift      *NativeFunction
	sortInit       *NativeFunction
	sortStep       *NativeFunction
	convolution    *NativeFunction
}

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
		{"gocuda_saxpy", &ops.saxpy},
		{"gocuda_matmul", &ops.matrixMultiply},
		{"gocuda_zero", &ops.zero},
		{"gocuda_set_u32", &ops.setUint32},
		{"gocuda_match_float32", &ops.matchFloat32},
		{"gocuda_mark_equal", &ops.markEqual},
		{"gocuda_scan_u32", &ops.scanUint32},
		{"gocuda_scatter_equal", &ops.scatterEqual},
		{"gocuda_set_mark_u32", &ops.setMarkUint32},
		{"gocuda_scatter_marked_u32", &ops.scatterMarked},
		{"gocuda_sum", &ops.sum},
		{"gocuda_scan_step", &ops.scanStep},
		{"gocuda_scan_shift", &ops.scanShift},
		{"gocuda_sort_init", &ops.sortInit},
		{"gocuda_sort_step", &ops.sortStep},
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
		if buffer == nil || buffer.Ptr() == nil || uint64(buffer.Size())/4 < count {
			return fmt.Errorf("buffer is nil, freed, or too small for %d float32 elements", count)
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
	block := Dim3{X: 256, Y: 1, Z: 1}
	return ops.sum.Launch(stream, grid, block, 0, BufferArg(input, 0), BufferArg(output, 0), Uint32Arg(uint32(n)))
}

// CountEqualFloat32 counts values equal to target into a device uint32.
func (ops *NativeOps) CountEqualFloat32(stream *streams.NativeStream, input, output *memory.Memory, n int, target float32) error {
	return ops.matchFloat32Value(stream, input, output, n, target, false)
}

// FindFirstFloat32 writes the first matching index, or n if absent, as uint32.
func (ops *NativeOps) FindFirstFloat32(stream *streams.NativeStream, input, output *memory.Memory, n int, target float32) error {
	return ops.matchFloat32Value(stream, input, output, n, target, true)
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

// SelectEqualFloat32 stably compacts matching values and writes their count.
func (ops *NativeOps) SelectEqualFloat32(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float32) error {
	return ops.compactEqualFloat32(stream, input, output, scratchA, scratchB, count, n, target, false)
}

// PartitionEqualFloat32 stably groups matching values before other values.
func (ops *NativeOps) PartitionEqualFloat32(stream *streams.NativeStream, input, output, scratchA, scratchB, count *memory.Memory, n int, target float32) error {
	return ops.compactEqualFloat32(stream, input, output, scratchA, scratchB, count, n, target, true)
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

func (ops *NativeOps) scanFlags(stream *streams.NativeStream, scratchA, scratchB *memory.Memory, n int, grid, block Dim3) (*memory.Memory, error) {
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
// The scan performs O(n log n) work and uses a parallel accumulation order.
func (ops *NativeOps) InclusiveScan(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	return ops.scan(stream, input, output, scratch, n, false)
}

// ExclusiveScan enqueues a parallel float32 prefix sum excluding each element.
// The buffers have the same requirements and complexity as InclusiveScan.
func (ops *NativeOps) ExclusiveScan(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int) error {
	return ops.scan(stream, input, output, scratch, n, true)
}

func (ops *NativeOps) scan(stream *streams.NativeStream, input, output, scratch *memory.Memory, n int, exclusive bool) error {
	if n <= 0 {
		return fmt.Errorf("scan length must be positive")
	}
	if err := ops.validate(stream, uint64(n), input, output, scratch); err != nil {
		return err
	}
	if input.Ptr() == output.Ptr() || input.Ptr() == scratch.Ptr() || output.Ptr() == scratch.Ptr() {
		return fmt.Errorf("scan input, output and scratch must be distinct")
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
		if err := ops.scanShift.Launch(stream, grid, block, 0, BufferArg(src, 0), BufferArg(dst, 0), Uint32Arg(uint32(n))); err != nil {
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

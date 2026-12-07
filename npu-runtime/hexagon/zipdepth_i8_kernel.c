/* ZipDepth Native INT8 HMX (W8A8 body + FP16 final head) 3-worker Hexagon v75 kernel.
 *
 * Linked at 0xf1ff0000 (cached execution at 0x87ff0000 via framenpu's
 * teacher_link_loader.fjob, 20 KiB reservation 0x1ff0000..0x1ff4f80).
 *
 * Uses hardware-verified SM8650 INT8 HMX instructions:
 *   fnpu_i8_clear: 0xa6e0c011
 *   fnpu_i8_load:  0x920041e0 (act 2KiB = [16 m4, 32 K, 4 m0] u8)
 *                  0x9202e1e0 (wei 1KiB = [8 k4, 32 N, 4 k0] s8, 1 KiB aligned)
 *   fnpu_i8_store: 0x9200c3fe (bias 256B = w0_fp16[32] | w1_i32[32])
 *                  0xa6e0d710 (cvt.ub = acc(0): clamp(floor((acc+w1)*w0/512), 0, 255))
 *                  0xa6e0c118 (out 2KiB = [16 m4, 32 N, 4 m0] u8)
 */

#include "framenpu.h"
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

typedef HVX_Vector zd_uv __attribute__((aligned(1)));

#define I8_MAGIC         0x5A444938u /* 'ZDI8' */
#define I8_OPCODE        111u
#define ZD_STATUS_OK     0x5A444F4Bu /* 'ZDOK' */
#define ZD_STATUS_RELOAD 0x52454C44u /* 'RELD' */
#define ZD_STATUS_BAD    0x42414421u /* 'BAD!' */

/* Hardware memory bounds (SM8650 Steam Frame CDSP ABI 9) */
#define ZD_WIN_LO        0xF1A28000u
#define ZD_WIN_HI        0xF1FF0000u
#define ZD_VTCM_LO       0x31002000u
#define ZD_VTCM_HI       0x311E0000u
#define ZD_BLOB_TAG_ADDR 0x311E0000u
#define ZD_BLOB_LO       0x311E0800u
#define ZD_BLOB_HI       0x316EEA80u
#define ZD_BLOB_FLAG     ((volatile fnpu_u32 *)0xF0B12014u)

/* Saved 8 KiB VTCM scratch layout (0x31000000..0x31001FFF) — strictly disjoint! */
#define ZD_VTCM_TMP      0x31000000u /* 4 KiB: HMX bias blocks (<= 3072 B) or stage2_dw_ca (4048 B) */
#define RS_MB            ((volatile fnpu_u32 *)0x31001400u)
#define RS_WSTACK_TOP(w) (0x31001400u + 0x400u * ((w) - 1u))
#define RS_SEQ           (*(const volatile fnpu_u32 *)0xF0A93000u)
#define RS_W0_SAVED      (*(const volatile fnpu_u32 *)0xF0A93424u)
#define RS_W0_DONE       (*(const volatile fnpu_u32 *)0xF0A93400u)
#define RS_POOL_TICKS    192000u

#define ZD_DESC_VTCM     0x31001800u /* 64 B current desc */
#define ZD_PARGS         ((volatile fnpu_u32 *)0x31001840u) /* 64 B pool args */
#define ZD_W_SCR(w)      ((volatile fnpu_u32 *)(0x31001900u + 256u * (w))) /* 3 x 256 B */

enum { MB_OPEN = 0, MB_OPEN2 = 1, MB_JOB = 2, MB_FN = 3, MB_ARG = 4, MB_DONE = 4, MB_EXIT = 8, MB_ACK = 8, MB_FAIL = 11 };

#define ZD_BUDGET_TICKS  537600u /* 28 ms at 19.2 MHz */

/* Op kinds (must match zipdepth_i8_plan.py) */
#define I8_OP_STEM_RGB          1u
#define I8_OP_CONV3X3_S1        2u
#define I8_OP_CONV3X3_S2        3u
#define I8_OP_CONV1X1           4u
#define I8_OP_COPY              5u
#define I8_OP_STAGE2_DW_CA      6u
#define I8_OP_STAGE3_SE_CTX     7u
#define I8_OP_SPP_POOL          8u
#define I8_OP_AVGPOOL2X2        9u
#define I8_OP_UP2X_NEAR_ADD    10u
#define I8_OP_ADD_U8           11u
#define I8_OP_UP2X_LIN_ADD_RELU 12u
#define I8_OP_HEAD_CONVEX      13u

/* Pool parallel slice IDs */
#define PFN_COPY           1u
#define PFN_FILL_HALO      2u
#define PFN_GATHER_S1      3u
#define PFN_GATHER_S2      4u
#define PFN_GATHER_1X1     5u
#define PFN_GATHER_STEM    6u
#define PFN_STAGE2_DW_CA   7u
#define PFN_SE_GAP         8u
#define PFN_SE_MLP1        9u
#define PFN_SE_MLP2       10u
#define PFN_SE_APPLY      11u
#define PFN_SPP_POOL      12u
#define PFN_AVGPOOL2X2    13u
#define PFN_UP2X_NEAR_ADD 14u
#define PFN_ADD_U8        15u
#define PFN_UP2X_LIN_ADD  16u
#define PFN_HEAD_CONVEX   17u
#define PFN_WC3_WC6       18u
#define PFN_CONVEX_BLEND  19u
#define PFN_STORE_DDR     20u

typedef struct {
    fnpu_u32 kind;
    fnpu_u32 flags;    /* bits 0..7 in_zp, bits 8..15 out_zp, bit 16 w_in_ddr */
    fnpu_u32 in_addr;
    fnpu_u32 out_addr;
    fnpu_u32 res_addr;
    fnpu_u32 w_addr;
    fnpu_u32 b_addr;
    fnpu_u32 scr_addr;
    fnpu_u32 cblk_in;
    fnpu_u32 no_out;
    fnpu_u32 h_in;
    fnpu_u32 w_in;
    fnpu_u32 h_out;
    fnpu_u32 w_out;
    fnpu_u32 nk;
    fnpu_u32 g_max;
} i8_desc;

/* -------------------------------------------------------------------------
 * Inline SM8650 INT8 HMX primitives & cycle counter
 * ------------------------------------------------------------------------- */

static inline fnpu_u32 zd_ticks(void) {
    fnpu_u32 t;
    __asm__ volatile("%0 = c30" : "=r"(t) :: "memory");
    return t;
}

static inline __attribute__((always_inline)) void zd_i8_clear(void) {
    __asm__ volatile(".word 0xa6e0c011" ::: "memory");
}

static inline __attribute__((always_inline)) void zd_i8_load(const void *act, const void *wei) {
    __asm__ volatile(
        "{ r0 = %0 }\n\t{ r2 = %1 }\n\t{ r1 = #2047 }\n\t"
        ".word 0x920041e0\n\t.word 0x9202e1e0"
        :: "r"(act), "r"(wei) : "r0", "r1", "r2", "memory");
}

static inline __attribute__((always_inline)) void zd_i8_store(void *out, const void *bias) {
    __asm__ volatile(
        "{ r3 = %0 }\n\t{ r0 = %1 }\n\t.word 0x9200c3fe\n\t"
        "{ r0 = #0 }\n\t.word 0xa6e0d710\n\t{ r0 = r3 }\n\t{ r1 = #0 }\n\t"
        ".word 0xa6e0c118\n\t{ barrier }"
        :: "r"(out), "r"(bias) : "r0", "r1", "r3", "memory");
}

/* -------------------------------------------------------------------------
 * Helpers: range checks, 3-way split, 8-way pipelined copy, scalar math
 * ------------------------------------------------------------------------- */

static inline int zd_in_range(fnpu_u32 addr, fnpu_u32 bytes, fnpu_u32 lo, fnpu_u32 hi) {
    return addr >= lo && bytes <= hi - lo && addr <= hi - bytes;
}

static inline void zd_split3(fnpu_u32 n, fnpu_u32 w, fnpu_u32 *s, fnpu_u32 *e) {
    fnpu_u32 q = (fnpu_u32)(((unsigned long long)n * 0xAAAAAAABull) >> 33);
    fnpu_u32 r = n - 3u * q;
    fnpu_u32 c0 = q + (r > 0u ? 1u : 0u);
    fnpu_u32 c1 = q + (r > 1u ? 1u : 0u);
    if (w == 0u) { *s = 0u; *e = c0; }
    else if (w == 1u) { *s = c0; *e = c0 + c1; }
    else { *s = c0 + c1; *e = n; }
}

static __attribute__((noinline)) void zd_copy_u8(void *dst, const void *src, fnpu_u32 count) {
    HVX_Vector *d = (HVX_Vector *)dst;
    const HVX_Vector *s = (const HVX_Vector *)src;
    fnpu_u32 i = 0;
#pragma clang loop unroll(disable)
    for (; i + 8u <= count; i += 8u) {
        HVX_Vector v0 = s[i], v1 = s[i + 1u], v2 = s[i + 2u], v3 = s[i + 3u];
        HVX_Vector v4 = s[i + 4u], v5 = s[i + 5u], v6 = s[i + 6u], v7 = s[i + 7u];
        d[i] = v0; d[i + 1u] = v1; d[i + 2u] = v2; d[i + 3u] = v3;
        d[i + 4u] = v4; d[i + 5u] = v5; d[i + 6u] = v6; d[i + 7u] = v7;
    }
#pragma clang loop unroll(disable)
    for (; i < count; i++) d[i] = s[i];
}

static inline fnpu_u16 fp32_to_fp16(float x) {
    union { float f; fnpu_u32 u; } u = { x };
    fnpu_u32 bits = u.u;
    fnpu_u32 s = (bits >> 16) & 0x8000u;
    int e = (int)((bits >> 23) & 0xFFu) - 127 + 15;
    fnpu_u32 m = bits & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (fnpu_u16)s;
        m |= 0x00800000u;
        fnpu_u32 sh = (fnpu_u32)(14 - e);
        return (fnpu_u16)(s | ((m >> sh) + ((m >> (sh - 1u)) & 1u)));
    }
    if (e >= 31) return (fnpu_u16)(s | 0x7BFFu);
    fnpu_u32 half = s | ((fnpu_u32)e << 10) | (m >> 13);
    if ((m & 0x1000u) && ((m & 0x0FFFu) || (half & 1u))) half++;
    return (fnpu_u16)half;
}

static __attribute__((noinline)) float zd_recipf(float x) {
    union { float f; fnpu_u32 u; } u = { x };
    u.u = 0x7EF127EAu - u.u;
    float r = u.f;
    r = r * (2.0f - x * r);
    r = r * (2.0f - x * r);
    r = r * (2.0f - x * r);
    return r;
}

/* Pure-HVX FP16 sigmoid (64 lanes in parallel, max err < 0.0018 across [-15, 15]) */
static inline HVX_Vector zd_sigmoid_hf(HVX_Vector x) {
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7FFF7FFFu);
    const HVX_Vector nine = Q6_V_vsplat_R(0x48804880u);
    const HVX_Vector eighth = Q6_V_vsplat_R(0x30003000u);
    const HVX_Vector one = Q6_V_vsplat_R(0x3C003C00u);
    const HVX_Vector two = Q6_V_vsplat_R(0x40004000u);
    const HVX_Vector half = Q6_V_vsplat_R(0x38003800u);
    const HVX_Vector sixth = Q6_V_vsplat_R(0x31553155u);
    const HVX_Vector rseed = Q6_V_vsplat_R(0x77BA77BAu);

    HVX_Vector a = Q6_Vhf_vmin_VhfVhf(Q6_V_vand_VV(x, abs_mask), nine);
    HVX_Vector u = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, eighth));
    HVX_Vector e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(u, sixth), half));
    e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(u, e), one));
    e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(u, e), one));
    e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(e, e));
    e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(e, e));
    e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(e, e));
    HVX_Vector y = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(one, e));

    HVX_Vector r = Q6_Vh_vsub_VhVh(rseed, y);
    r = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(r, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(two, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(y, r))))));
    r = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(r, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(two, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(y, r))))));
    r = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(r, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(two, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(y, r))))));

    HVX_Vector pos = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(one, r));
    HVX_VectorPred is_pos = Q6_Q_vcmp_gt_VhfVhf(x, Q6_V_vzero());
    return Q6_V_vmux_QVV(is_pos, pos, r);
}

/* Sum 4 consecutive FP16 lanes within every 64-bit group [p0,p1,p2,p3] -> [s,s,s,s] */
static inline HVX_Vector hvx_sum4_hf(HVX_Vector v) {
    /* Swap adjacent halfwords inside each 32-bit word -> (p0+p1, p0+p1, p2+p3, p2+p3) */
    HVX_Vector sw16 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(v, 16), Q6_Vuw_vlsr_VuwR(v, 16));
    HVX_Vector s2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, sw16));
    /* Swap adjacent 32-bit words via vdeal/vshuff: lo=even words (p0+p1), hi=odd words (p2+p3) */
    HVX_VectorPair d = Q6_W_vdeal_VVR(s2, s2, -4);
    HVX_Vector s4 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_V_lo_W(d), Q6_V_hi_W(d)));
    HVX_VectorPair dup = Q6_W_vshuff_VVR(s4, s4, -4);
    return Q6_V_lo_W(dup);
}

/* Sum all 16 channel groups of 4 FP16 pixels in v -> lanes 0..3 hold (sum_px0..sum_px3) */
static inline HVX_Vector hvx_reduce16_ch4_hf(HVX_Vector v) {
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 64)));
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 32)));
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 16)));
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 8)));
    return v;
}

static inline fnpu_u32 zd_splat_u8(fnpu_u32 zp) {
    fnpu_u32 b = zp & 0xFFu;
    return b | (b << 8) | (b << 16) | (b << 24);
}

/* -------------------------------------------------------------------------
 * 3-Worker Pool Infrastructure (matches teacher_link_loader.fjob RS_MB)
 * ------------------------------------------------------------------------- */

static void zd_pool_slice(fnpu_u32 fn, fnpu_u32 arg, fnpu_u32 w);

static __attribute__((noinline)) void zd_pool_open(void) {
    const fnpu_u32 seq = RS_SEQ;
    for (fnpu_u32 k = 2u; k < 14u; k++) RS_MB[k] = 0u;
    __asm__ volatile("barrier" ::: "memory");
    RS_MB[MB_OPEN2] = ~seq;
    RS_MB[MB_OPEN] = seq;
    __asm__ volatile("barrier" ::: "memory");
}

static __attribute__((noinline)) fnpu_u32 zd_pool_wait(fnpu_u32 base, fnpu_u32 want) {
    const fnpu_u32 t0 = zd_ticks();
    while (RS_MB[base + 1u] != want || RS_MB[base + 2u] != want) {
        if (zd_ticks() - t0 > RS_POOL_TICKS) { RS_MB[MB_FAIL] = 1u; return 0u; }
        __asm__ volatile("pause(#4)" ::: "memory");
    }
    __asm__ volatile("barrier" ::: "memory");
    return 1u;
}

static __attribute__((noinline)) void zd_pool_close(void) {
    const fnpu_u32 seq = RS_SEQ;
    if (RS_MB[MB_OPEN] != seq || RS_MB[MB_OPEN2] != ~seq) return;
    __asm__ volatile("barrier" ::: "memory");
    RS_MB[MB_EXIT] = seq;
    __asm__ volatile("barrier" ::: "memory");
    zd_pool_wait(MB_ACK, seq);
}

static __attribute__((noinline)) void zd_pool_run(fnpu_u32 fn, fnpu_u32 arg) {
    const fnpu_u32 job = RS_MB[MB_JOB] + 1u;
    RS_MB[MB_FN] = fn;
    RS_MB[MB_ARG] = arg;
    __asm__ volatile("barrier" ::: "memory");
    RS_MB[MB_JOB] = job;
    __asm__ volatile("barrier" ::: "memory");
    zd_pool_slice(fn, arg, 0u);
    __asm__ volatile("barrier" ::: "memory");
    zd_pool_wait(MB_DONE, job);
}

fnpu_u32 zd_on_vtcm(fnpu_u32 w, fnpu_u32 sp);
static __attribute__((used, noinline)) fnpu_u32 zd_pool_worker_body(fnpu_u32 w);
__asm__(
    ".text\n"
    ".p2align 4\n"
    "zd_on_vtcm:\n"
    " { allocframe(#8) }\n"
    " { memw(r29+#0) = r16 }\n"
    " { r16 = r29 }\n"
    " { r29 = r1 }\n"
    " { call zd_pool_worker_body }\n"
    " { r29 = r16 }\n"
    " { r16 = memw(r29+#0) }\n"
    " { dealloc_return }\n");

static __attribute__((used, noinline)) fnpu_u32 zd_pool_worker_body(fnpu_u32 w) {
    const fnpu_u32 seq = RS_SEQ;
    while (RS_W0_SAVED != 1u) {
        if (RS_W0_DONE == seq) return 0u;
        __asm__ volatile("pause(#128)" ::: "memory");
    }
    fnpu_u32 last = 0u;
    for (;;) {
        if (RS_MB[MB_OPEN] != seq || RS_MB[MB_OPEN2] != ~seq) {
            if (RS_W0_DONE == seq) return 0u;
            __asm__ volatile("pause(#128)" ::: "memory");
            continue;
        }
        const fnpu_u32 job = RS_MB[MB_JOB];
        if (job != last) {
            zd_pool_slice(RS_MB[MB_FN], RS_MB[MB_ARG], w);
            __asm__ volatile("barrier" ::: "memory");
            RS_MB[MB_DONE + w] = job;
            last = job;
            continue;
        }
        if (RS_MB[MB_EXIT] == seq) {
            __asm__ volatile("barrier" ::: "memory");
            RS_MB[MB_ACK + w] = seq;
            __asm__ volatile("barrier" ::: "memory");
            return 0u;
        }
        __asm__ volatile("pause(#4)" ::: "memory");
    }
}

/* -------------------------------------------------------------------------
 * Native INT8 HMX Gather & Copy Slices (all 3 workers parallel!)
 * ------------------------------------------------------------------------- */

static __attribute__((noinline)) void slice_copy(fnpu_u32 w) {
    const fnpu_u32 dst = ZD_PARGS[0], src = ZD_PARGS[1], count = ZD_PARGS[2];
    fnpu_u32 s, e;
    zd_split3(count, w, &s, &e);
    if (s < e) zd_copy_u8((HVX_Vector *)dst + s, (const HVX_Vector *)src + s, e - s);
}

static __attribute__((noinline)) void slice_fill_halo(fnpu_u32 w) {
    const fnpu_u32 base_addr = ZD_PARGS[0], cblk = ZD_PARGS[1], h = ZD_PARGS[2], ww = ZD_PARGS[3], zp = ZD_PARGS[4];
    fnpu_u32 c0, c1;
    zd_split3(cblk, w, &c0, &c1);
    HVX_Vector *base = (HVX_Vector *)base_addr;
    const fnpu_u32 rv = (ww >> 2) + 1u;
    const fnpu_u32 pv = (h + 4u) * rv + 1u;
    const HVX_Vector z = Q6_V_vsplat_R(zd_splat_u8(zp));
#pragma clang loop unroll(disable)
    for (fnpu_u32 cb = c0; cb < c1; cb++) {
        HVX_Vector *pl = base + cb * pv;
        for (fnpu_u32 i = 0; i < 2u * rv; i++) pl[i] = z;
        for (fnpu_u32 y = 0; y < h; y++) pl[(y + 2u) * rv] = z;
        for (fnpu_u32 i = (h + 2u) * rv; i < pv; i++) pl[i] = z;
    }
}

/* Pack 4 even-indexed pixels (b0,b2,b4,b6) across all 32 channels from 2 adjacent [32ch,4px] vectors */
static inline HVX_Vector pack_even_px(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector m_ev = Q6_V_vsplat_R(0x00FF00FFu);
    const HVX_Vector m_lo = Q6_V_vsplat_R(0x0000FFFFu);
    HVX_Vector a = Q6_V_vand_VV(v0, m_ev);
    a = Q6_V_vand_VV(Q6_V_vor_VV(a, Q6_Vuw_vlsr_VuwR(a, 8)), m_lo);
    HVX_Vector b = Q6_V_vand_VV(v1, m_ev);
    b = Q6_V_vand_VV(Q6_V_vor_VV(b, Q6_Vuw_vlsr_VuwR(b, 8)), m_lo);
    return Q6_V_vor_VV(a, Q6_Vw_vasl_VwR(b, 16));
}

/* Gather G tiles of 3x3 stride-1 into scr_act[G][nk][16] across 3 workers! */
static __attribute__((noinline)) void slice_gather_s1(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 cblk = d->cblk_in, nk = d->nk;
    const fnpu_u32 h = d->h_in, w4 = d->w_in >> 2, rv = w4 + 1u, pv = (h + 4u) * rv + 1u;
    const HVX_Vector *in_base = (const HVX_Vector *)d->in_addr;
    HVX_Vector *scr_act = (HVX_Vector *)ZD_PARGS[0];
    const fnpu_u32 t0 = ZD_PARGS[1], g = ZD_PARGS[2];
    const HVX_Vector zv = Q6_V_vsplat_R(zd_splat_u8(d->flags & 0xFFu));

    /* Split (g * 3 * cblk) work items = (jj, dy, cb) across 3 workers! */
    const fnpu_u32 total = g * 3u * cblk;
    fnpu_u32 s, e;
    zd_split3(total, w, &s, &e);
    const fnpu_u32 per_jj = 3u * cblk;

#pragma clang loop unroll(disable)
    for (fnpu_u32 work = s; work < e; work++) {
        fnpu_u32 jj = 0, rem = work;
        while (rem >= per_jj) { rem -= per_jj; jj++; }
        fnpu_u32 dy = 0;
        while (rem >= cblk) { rem -= cblk; dy++; }
        fnpu_u32 cb = rem;

        const fnpu_u32 tile = t0 + jj;
        HVX_Vector *act_t = scr_act + jj * nk * 16u;
        HVX_Vector *d_left  = act_t + ((dy * 3u + 0u) * cblk + cb) * 16u;
        HVX_Vector *d_mid   = act_t + ((dy * 3u + 1u) * cblk + cb) * 16u;
        HVX_Vector *d_right = act_t + ((dy * 3u + 2u) * cblk + cb) * 16u;
        const HVX_Vector *pl = in_base + cb * pv;

        if (w4 >= 16u) {
            const fnpu_u32 tpr = w4 >> 4; /* 4, 2, or 1 */
            fnpu_u32 y = 0, tx = tile;
            while (tx >= tpr) { tx -= tpr; y++; }
            const HVX_Vector *src = pl + (y + 1u + dy) * rv + 1u + (tx << 4);
#pragma clang loop unroll(disable)
            for (fnpu_u32 i = 0; i < 16u; i++) {
                HVX_Vector prev = src[(int)i - 1], cur = src[i], next = src[i + 1u];
                d_left[i]  = Q6_V_vor_VV(Q6_Vw_vasl_VwR(cur, 8), Q6_Vuw_vlsr_VuwR(prev, 24));
                d_mid[i]   = cur;
                d_right[i] = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(cur, 8), Q6_Vw_vasl_VwR(next, 24));
            }
        } else {
            /* w4 = 8 (2 rows/tile) or w4 = 4 (4 rows/tile) */
            const fnpu_u32 rpt = (w4 == 8u) ? 2u : 4u;
            const fnpu_u32 y0 = tile * rpt;
            fnpu_u32 dst_i = 0;
            for (fnpu_u32 r = 0; r < rpt; r++) {
                const fnpu_u32 y = y0 + r;
                if (y < h) {
                    const HVX_Vector *src = pl + (y + 1u + dy) * rv + 1u;
                    for (fnpu_u32 i = 0; i < w4; i++, dst_i++) {
                        HVX_Vector prev = src[(int)i - 1], cur = src[i], next = src[i + 1u];
                        d_left[dst_i]  = Q6_V_vor_VV(Q6_Vw_vasl_VwR(cur, 8), Q6_Vuw_vlsr_VuwR(prev, 24));
                        d_mid[dst_i]   = cur;
                        d_right[dst_i] = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(cur, 8), Q6_Vw_vasl_VwR(next, 24));
                    }
                } else {
                    for (fnpu_u32 i = 0; i < w4; i++, dst_i++) {
                        d_left[dst_i] = zv; d_mid[dst_i] = zv; d_right[dst_i] = zv;
                    }
                }
            }
        }
    }
}

/* Gather G tiles of 3x3 stride-2 into scr_act[G][nk][16] across 3 workers! */
static __attribute__((noinline)) void slice_gather_s2(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 cblk = d->cblk_in, nk = d->nk;
    const fnpu_u32 in_w4 = d->w_in >> 2, in_rv = in_w4 + 1u, in_pv = (d->h_in + 4u) * in_rv + 1u;
    const fnpu_u32 out_w4 = d->w_out >> 2, ho = d->h_out;
    const HVX_Vector *in_base = (const HVX_Vector *)d->in_addr;
    HVX_Vector *scr_act = (HVX_Vector *)ZD_PARGS[0];
    const fnpu_u32 t0 = ZD_PARGS[1], g = ZD_PARGS[2];
    const HVX_Vector zv = Q6_V_vsplat_R(zd_splat_u8(d->flags & 0xFFu));

    const fnpu_u32 total = g * 3u * cblk;
    fnpu_u32 s, e;
    zd_split3(total, w, &s, &e);
    const fnpu_u32 per_jj = 3u * cblk;

#pragma clang loop unroll(disable)
    for (fnpu_u32 work = s; work < e; work++) {
        fnpu_u32 jj = 0, rem = work;
        while (rem >= per_jj) { rem -= per_jj; jj++; }
        fnpu_u32 dy = 0;
        while (rem >= cblk) { rem -= cblk; dy++; }
        fnpu_u32 cb = rem;

        const fnpu_u32 tile = t0 + jj;
        HVX_Vector *act_t = scr_act + jj * nk * 16u;
        HVX_Vector *d_left  = act_t + ((dy * 3u + 0u) * cblk + cb) * 16u;
        HVX_Vector *d_mid   = act_t + ((dy * 3u + 1u) * cblk + cb) * 16u;
        HVX_Vector *d_right = act_t + ((dy * 3u + 2u) * cblk + cb) * 16u;
        const HVX_Vector *pl = in_base + cb * in_pv;

        if (out_w4 >= 16u) {
            const fnpu_u32 tpr = out_w4 >> 4;
            fnpu_u32 oy = 0, tx = tile;
            while (tx >= tpr) { tx -= tpr; oy++; }
            const HVX_Vector *src = pl + (2u * oy + 1u + dy) * in_rv + 1u + (tx << 5);
#pragma clang loop unroll(disable)
            for (fnpu_u32 i = 0; i < 16u; i++) {
                HVX_Vector vp = src[(int)(2u * i) - 1], v0 = src[2u * i], v1 = src[2u * i + 1u];
                HVX_Vector v0_l = Q6_V_vor_VV(Q6_Vw_vasl_VwR(v0, 8), Q6_Vuw_vlsr_VuwR(vp, 24));
                HVX_Vector v1_l = Q6_V_vor_VV(Q6_Vw_vasl_VwR(v1, 8), Q6_Vuw_vlsr_VuwR(v0, 24));
                d_left[i]  = pack_even_px(v0_l, v1_l);
                d_mid[i]   = pack_even_px(v0, v1);
                d_right[i] = pack_even_px(Q6_Vuw_vlsr_VuwR(v0, 8), Q6_Vuw_vlsr_VuwR(v1, 8));
            }
        } else {
            const fnpu_u32 rpt = (out_w4 == 8u) ? 2u : 4u;
            const fnpu_u32 y0 = tile * rpt;
            fnpu_u32 dst_i = 0;
            for (fnpu_u32 r = 0; r < rpt; r++) {
                const fnpu_u32 oy = y0 + r;
                if (oy < ho) {
                    const HVX_Vector *src = pl + (2u * oy + 1u + dy) * in_rv + 1u;
                    for (fnpu_u32 i = 0; i < out_w4; i++, dst_i++) {
                        HVX_Vector vp = src[(int)(2u * i) - 1], v0 = src[2u * i], v1 = src[2u * i + 1u];
                        HVX_Vector v0_l = Q6_V_vor_VV(Q6_Vw_vasl_VwR(v0, 8), Q6_Vuw_vlsr_VuwR(vp, 24));
                        HVX_Vector v1_l = Q6_V_vor_VV(Q6_Vw_vasl_VwR(v1, 8), Q6_Vuw_vlsr_VuwR(v0, 24));
                        d_left[dst_i]  = pack_even_px(v0_l, v1_l);
                        d_mid[dst_i]   = pack_even_px(v0, v1);
                        d_right[dst_i] = pack_even_px(Q6_Vuw_vlsr_VuwR(v0, 8), Q6_Vuw_vlsr_VuwR(v1, 8));
                    }
                } else {
                    for (fnpu_u32 i = 0; i < out_w4; i++, dst_i++) {
                        d_left[dst_i] = zv; d_mid[dst_i] = zv; d_right[dst_i] = zv;
                    }
                }
            }
        }
    }
}

/* Gather G tiles of 1x1 into scr_act[G][nk][16] across 3 workers! */
static __attribute__((noinline)) void slice_gather_1x1(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 cblk = d->cblk_in, nk = d->nk;
    const fnpu_u32 h = d->h_in, w4 = d->w_in >> 2, rv = w4 + 1u, pv = (h + 4u) * rv + 1u;
    const HVX_Vector *in_base = (const HVX_Vector *)d->in_addr;
    HVX_Vector *scr_act = (HVX_Vector *)ZD_PARGS[0];
    const fnpu_u32 t0 = ZD_PARGS[1], g = ZD_PARGS[2];
    const HVX_Vector zv = Q6_V_vsplat_R(zd_splat_u8(d->flags & 0xFFu));

    const fnpu_u32 total = g * cblk;
    fnpu_u32 s, e;
    zd_split3(total, w, &s, &e);
#pragma clang loop unroll(disable)
    for (fnpu_u32 work = s; work < e; work++) {
        fnpu_u32 jj = 0, cb = work;
        while (cb >= cblk) { cb -= cblk; jj++; }
        const fnpu_u32 tile = t0 + jj;
        HVX_Vector *dst = scr_act + (jj * nk + cb) * 16u;
        const HVX_Vector *pl = in_base + cb * pv;
        if (w4 >= 16u) {
            const fnpu_u32 tpr = w4 >> 4;
            fnpu_u32 y = 0, tx = tile;
            while (tx >= tpr) { tx -= tpr; y++; }
            const HVX_Vector *src = pl + (y + 2u) * rv + 1u + (tx << 4);
            for (fnpu_u32 i = 0; i < 16u; i++) dst[i] = src[i];
        } else {
            const fnpu_u32 rpt = (w4 == 8u) ? 2u : 4u;
            const fnpu_u32 y0 = tile * rpt;
            fnpu_u32 di = 0;
            for (fnpu_u32 r = 0; r < rpt; r++) {
                const fnpu_u32 y = y0 + r;
                if (y < h) {
                    const HVX_Vector *src = pl + (y + 2u) * rv + 1u;
                    for (fnpu_u32 i = 0; i < w4; i++, di++) dst[di] = src[i];
                } else {
                    for (fnpu_u32 i = 0; i < w4; i++, di++) dst[di] = zv;
                }
            }
        }
    }
}

/* Expand 2 packed vectors v0, v1 (16 chunks of 16B = [R4,G4,B4,0]) into 16 HMX act vectors (ZERO scalar ops!) */
static inline void hvx_expand_stem_tile(HVX_Vector *dst, HVX_Vector v0, HVX_Vector v1, HVX_Vector mask12) {
    dst[0]  = Q6_V_vand_VV(v0, mask12);
    dst[1]  = Q6_V_vand_VV(Q6_V_vror_VR(v0, 16),  mask12);
    dst[2]  = Q6_V_vand_VV(Q6_V_vror_VR(v0, 32),  mask12);
    dst[3]  = Q6_V_vand_VV(Q6_V_vror_VR(v0, 48),  mask12);
    dst[4]  = Q6_V_vand_VV(Q6_V_vror_VR(v0, 64),  mask12);
    dst[5]  = Q6_V_vand_VV(Q6_V_vror_VR(v0, 80),  mask12);
    dst[6]  = Q6_V_vand_VV(Q6_V_vror_VR(v0, 96),  mask12);
    dst[7]  = Q6_V_vand_VV(Q6_V_vror_VR(v0, 112), mask12);
    dst[8]  = Q6_V_vand_VV(v1, mask12);
    dst[9]  = Q6_V_vand_VV(Q6_V_vror_VR(v1, 16),  mask12);
    dst[10] = Q6_V_vand_VV(Q6_V_vror_VR(v1, 32),  mask12);
    dst[11] = Q6_V_vand_VV(Q6_V_vror_VR(v1, 48),  mask12);
    dst[12] = Q6_V_vand_VV(Q6_V_vror_VR(v1, 64),  mask12);
    dst[13] = Q6_V_vand_VV(Q6_V_vror_VR(v1, 80),  mask12);
    dst[14] = Q6_V_vand_VV(Q6_V_vror_VR(v1, 96),  mask12);
    dst[15] = Q6_V_vand_VV(Q6_V_vror_VR(v1, 112), mask12);
}

/* 100% PURE-HVX 3-worker batched stem gather: gathers n_rows (up to 4) output rows in ONE pool call!
 * rgb_chunk holds input rows starting at row_base (with row -1/hi pre-padded with zp at start/end of chunk!).
 * ZD_PARGS[0]=scr_act, [3]=rgb_chunk, [4]=oy_start_in_chunk, [5]=n_rows_batch. */
static __attribute__((noinline)) void slice_gather_stem(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 tpr = (d->w_out >> 2) >> 4;
    const fnpu_u32 half_v = tpr * 2u; /* 8 vecs for W=512 */
    const fnpu_u32 row_v  = tpr * 4u; /* 16 vecs for W=512 */
    const HVX_Vector *rgb_chunk = (const HVX_Vector *)ZD_PARGS[3];
    HVX_Vector *scr_act = (HVX_Vector *)ZD_PARGS[0];
    const fnpu_u32 oy_off = ZD_PARGS[4], n_rows = ZD_PARGS[5];
    const HVX_Vector zp_v = Q6_V_vsplat_R(zd_splat_u8(d->flags & 0xFFu));
    const HVX_Vector mask12 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(12), Q6_V_vsplat_R(0xFFFFFFFFu), Q6_V_vzero());

    /* Worker w handles vertical tap dy = w (0, 1, 2) across ALL n_rows output rows! */
    const fnpu_u32 dy = w;
    for (fnpu_u32 r = 0; r < n_rows; r++) {
        /* rgb_chunk[0] = input row (2*oy_chunk_start - 1), so for local row (oy_off + r) and tap dy:
         * local input row index = 2 * (oy_off + r) + dy! */
        const fnpu_u32 ridx = 2u * (oy_off + r) + dy;
        const HVX_Vector *ev = rgb_chunk + ridx * row_v;
        const HVX_Vector *od = ev + half_v;
        HVX_Vector *row_act = scr_act + r * tpr * 9u * 16u;
        for (fnpu_u32 tx = 0; tx < tpr; tx++) {
            HVX_Vector e0 = ev[tx * 2u], e1 = ev[tx * 2u + 1u];
            HVX_Vector o0 = od[tx * 2u], o1 = od[tx * 2u + 1u];
            HVX_Vector op = (tx == 0u) ? zp_v : od[tx * 2u - 1u];
            HVX_Vector p0 = Q6_V_vlalign_VVR(o0, op, 16);
            HVX_Vector p1 = Q6_V_vlalign_VVR(o1, o0, 16);
            HVX_Vector s0 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(o0, 8), Q6_Vuw_vlsr_VuwR(p0, 24));
            HVX_Vector s1 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(o1, 8), Q6_Vuw_vlsr_VuwR(p1, 24));

            hvx_expand_stem_tile(row_act + (tx * 9u + dy * 3u + 0u) * 16u, s0, s1, mask12);
            hvx_expand_stem_tile(row_act + (tx * 9u + dy * 3u + 1u) * 16u, e0, e1, mask12);
            hvx_expand_stem_tile(row_act + (tx * 9u + dy * 3u + 2u) * 16u, o0, o1, mask12);
        }
    }
}

static __attribute__((noinline)) void zd_store_out_tile(
    const HVX_Vector *src, HVX_Vector *out_base, fnpu_u32 o, fnpu_u32 ho, fnpu_u32 out_w4,
    fnpu_u32 out_rv, fnpu_u32 out_pv, fnpu_u32 tile) {
    HVX_Vector *pl = out_base + o * out_pv;
    if (out_w4 >= 16u) {
        const fnpu_u32 tpr = out_w4 >> 4;
        fnpu_u32 y = 0, tx = tile;
        while (tx >= tpr) { tx -= tpr; y++; }
        HVX_Vector *dst = pl + (y + 2u) * out_rv + 1u + (tx << 4);
        for (fnpu_u32 i = 0; i < 16u; i++) dst[i] = src[i];
    } else {
        const fnpu_u32 rpt = (out_w4 == 8u) ? 2u : 4u;
        const fnpu_u32 y0 = tile * rpt;
        fnpu_u32 si = 0;
        for (fnpu_u32 r = 0; r < rpt; r++) {
            const fnpu_u32 y = y0 + r;
            if (y < ho) {
                HVX_Vector *dst = pl + (y + 2u) * out_rv + 1u;
                for (fnpu_u32 i = 0; i < out_w4; i++, si++) dst[i] = src[si];
            }
        }
    }
}

/* 3-worker 8-way pipelined DDR store for g output tiles (used when out_addr is in DDR, e.g. fuse_half.high!) */
static __attribute__((noinline)) void slice_store_ddr(const i8_desc *d, fnpu_u32 w) {
    const HVX_Vector *scr_out = (const HVX_Vector *)ZD_PARGS[0];
    const fnpu_u32 t0 = ZD_PARGS[1], g = ZD_PARGS[2], o = ZD_PARGS[3];
    const fnpu_u32 ho = d->h_out, out_w4 = d->w_out >> 2, out_rv = out_w4 + 1u;
    const fnpu_u32 out_pv = (ho + 4u) * out_rv + 1u, tpr = out_w4 >> 4;
    HVX_Vector *pl = (HVX_Vector *)d->out_addr + o * out_pv;
    fnpu_u32 s, e;
    zd_split3(g, w, &s, &e);
    for (fnpu_u32 jj = s; jj < e; jj++) {
        fnpu_u32 tile = t0 + jj, y = 0, tx = tile;
        while (tx >= tpr) { tx -= tpr; y++; }
        HVX_Vector *dst = pl + (y + 2u) * out_rv + 1u + (tx << 4);
        zd_copy_u8(dst, scr_out + jj * 16u, 16u);
    }
}

static __attribute__((noinline)) void zd_fill_vecs(HVX_Vector *dst, fnpu_u32 n, fnpu_u32 word) {
    const HVX_Vector v = Q6_V_vsplat_R(word);
    for (fnpu_u32 i = 0; i < n; i++) dst[i] = v;
}

static __attribute__((noinline)) void zd_run_i8_conv(const i8_desc *d) {
    const fnpu_u32 no = d->no_out, nk = d->nk;
    const fnpu_u32 ho = d->h_out, out_w4 = d->w_out >> 2, out_rv = out_w4 + 1u;
    const fnpu_u32 out_pv = (ho + 4u) * out_rv + 1u;
    const fnpu_u32 out_zp = (d->flags >> 8) & 0xFFu;
    const int w_in_ddr = (d->flags >> 16) & 1u;
    const int skip_halo = (d->flags >> 17) & 1u;
    const int out_in_ddr = (d->out_addr >= 0x88000000u) && (out_w4 >= 16u);

    /* Fill output halo with out_zp across 3 workers (skip if DDR output never needs halo!) */
    if (!skip_halo) {
        ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = no; ZD_PARGS[2] = ho; ZD_PARGS[3] = d->w_out; ZD_PARGS[4] = out_zp;
        zd_pool_run(PFN_FILL_HALO, 0u);
    }

    /* Copy all no 256-byte HMX bias blocks (no * 2 vecs <= 24 vecs) into ZD_VTCM_TMP (256B aligned!) */
    zd_copy_u8((void *)ZD_VTCM_TMP, (const void *)d->b_addr, no * 2u);
    __asm__ volatile("barrier" ::: "memory");

    /* Scratch layout (all 2 KiB aligned in VTCM):
     *   scr_out: (out_in_ddr ? g_max : 1) * 16 vecs
     *   scr_wei: (w_in_ddr ? align16(nk * 8) : 0) vecs
     *   scr_act: g_max * nk * 16 vecs */
    HVX_Vector *scr_out = (HVX_Vector *)d->scr_addr;
    HVX_Vector *scr_wei = scr_out + (out_in_ddr ? (d->g_max * 16u) : 16u);
    const fnpu_u32 wei_vecs = w_in_ddr ? ((nk * 8u + 15u) & ~15u) : 0u;
    HVX_Vector *scr_act = scr_wei + wei_vecs;
    HVX_Vector *out_base = (HVX_Vector *)d->out_addr;
    const HVX_Vector *w_base = (const HVX_Vector *)d->w_addr;

    if (d->kind == I8_OP_STEM_RGB) {
        /* Copy packed RGB in big 3-worker chunks (36 output rows = 74 input rows = 148 KiB at a time)
         * and batch 4 output rows (16 tiles = 288 KiB scr_act) per zd_pool_run!
         * Total VTCM scratch = 2 + 10 + 288 + 148 = 448 KiB (709 KiB available!). */
        const fnpu_u32 tpr = out_w4 >> 4;
        const fnpu_u32 hi = d->h_in, wi = d->w_in;
        const fnpu_u32 row_vecs_rgb = (wi * 4u) >> 7; /* 16 vecs for W=512 */
        const fnpu_u32 batch_r = 4u;                  /* 4 output rows = 16 tiles per gather */
        const fnpu_u32 chunk_r = 36u;                 /* 36 output rows = 72+2 input rows per DDR copy */
        HVX_Vector *rgb_chunk = scr_act + batch_r * tpr * nk * 16u;
        const HVX_Vector *rgb_ddr = (const HVX_Vector *)d->in_addr;
        const fnpu_u32 zword = zd_splat_u8(d->flags & 0xFFu);

        const HVX_Vector *w_ptr = w_base;
        if (w_in_ddr) {
            zd_copy_u8(scr_wei, w_base, nk * 8u);
            w_ptr = scr_wei;
            __asm__ volatile("barrier" ::: "memory");
        }

        for (fnpu_u32 oy0 = 0; oy0 < ho; oy0 += chunk_r) {
            const fnpu_u32 ch_rows = (ho - oy0 < chunk_r) ? (ho - oy0) : chunk_r;
            /* Need input rows [2*oy0 - 1 .. 2*(oy0 + ch_rows - 1) + 1] = (2 * ch_rows + 1) rows */
            const int iy_first = (int)(2u * oy0) - 1;
            const int iy_last  = (int)(2u * (oy0 + ch_rows) - 1u);
            const fnpu_u32 copy_start_iy = (iy_first < 0) ? 0u : (fnpu_u32)iy_first;
            const fnpu_u32 copy_end_iy   = (iy_last >= (int)hi) ? (hi - 1u) : (fnpu_u32)iy_last;
            const fnpu_u32 dst_slot0     = (iy_first < 0) ? 1u : 0u;
            if (iy_first < 0) zd_fill_vecs(rgb_chunk, row_vecs_rgb, zword);
            if (iy_last >= (int)hi) zd_fill_vecs(rgb_chunk + (2u * ch_rows) * row_vecs_rgb, row_vecs_rgb, zword);
            ZD_PARGS[0] = (fnpu_u32)(rgb_chunk + dst_slot0 * row_vecs_rgb);
            ZD_PARGS[1] = (fnpu_u32)(rgb_ddr + copy_start_iy * row_vecs_rgb);
            ZD_PARGS[2] = (copy_end_iy - copy_start_iy + 1u) * row_vecs_rgb;
            zd_pool_run(PFN_COPY, 0u);

            for (fnpu_u32 r0 = 0; r0 < ch_rows; r0 += batch_r) {
                const fnpu_u32 nr = (ch_rows - r0 < batch_r) ? (ch_rows - r0) : batch_r;
                ZD_PARGS[0] = (fnpu_u32)scr_act;
                ZD_PARGS[3] = (fnpu_u32)rgb_chunk;
                ZD_PARGS[4] = r0;
                ZD_PARGS[5] = nr;
                zd_pool_run(PFN_GATHER_STEM, 0u);
                for (fnpu_u32 r = 0; r < nr; r++) {
                    const fnpu_u32 oy = oy0 + r0 + r;
                    for (fnpu_u32 tx = 0; tx < tpr; tx++) {
                        const HVX_Vector *at = scr_act + (r * tpr + tx) * nk * 16u;
                        zd_i8_clear();
                        for (fnpu_u32 k = 0; k < nk; k++) zd_i8_load(at + k * 16u, w_ptr + k * 8u);
                        zd_i8_store(scr_out, (const void *)ZD_VTCM_TMP);
                        zd_store_out_tile(scr_out, out_base, 0u, ho, out_w4, out_rv, out_pv, oy * tpr + tx);
                    }
                }
            }
        }
        return;
    }

    const fnpu_u32 n_tiles = (out_w4 >= 16u) ? (ho * (out_w4 >> 4))
                           : ((out_w4 == 8u) ? ((ho + 1u) >> 1) : ((ho + 3u) >> 2));
    const fnpu_u32 g_max = d->g_max;
    const fnpu_u32 gfn = (d->kind == I8_OP_CONV1X1) ? PFN_GATHER_1X1
                       : (d->kind == I8_OP_CONV3X3_S1) ? PFN_GATHER_S1 : PFN_GATHER_S2;

    if (!w_in_ddr) {
        /* Fast path: weights already live in on-chip VTCM blob! Loop tile-group outer, o inner! */
        for (fnpu_u32 t0 = 0; t0 < n_tiles; t0 += g_max) {
            const fnpu_u32 g = (n_tiles - t0 < g_max) ? (n_tiles - t0) : g_max;
            ZD_PARGS[0] = (fnpu_u32)scr_act; ZD_PARGS[1] = t0; ZD_PARGS[2] = g;
            zd_pool_run(gfn, 0u);
            for (fnpu_u32 o = 0; o < no; o++) {
                const HVX_Vector *wo = w_base + o * nk * 8u;
                const void *bo = (const void *)(ZD_VTCM_TMP + o * 256u);
                for (fnpu_u32 jj = 0; jj < g; jj++) {
                    const HVX_Vector *at = scr_act + jj * nk * 16u;
                    HVX_Vector *so = out_in_ddr ? (scr_out + jj * 16u) : scr_out;
                    zd_i8_clear();
#pragma clang loop unroll(disable)
                    for (fnpu_u32 k = 0; k < nk; k++) zd_i8_load(at + k * 16u, wo + k * 8u);
                    zd_i8_store(so, bo);
                    if (!out_in_ddr) zd_store_out_tile(so, out_base, o, ho, out_w4, out_rv, out_pv, t0 + jj);
                }
                if (out_in_ddr) {
                    ZD_PARGS[0] = (fnpu_u32)scr_out; ZD_PARGS[1] = t0; ZD_PARGS[2] = g; ZD_PARGS[3] = o;
                    zd_pool_run(PFN_STORE_DDR, 0u);
                }
            }
        }
    } else {
        /* DDR-weight path (small 1x1 convs): copy each o's weights ONCE into scr_wei, reuse across all tiles! */
        for (fnpu_u32 o = 0; o < no; o++) {
            ZD_PARGS[0] = (fnpu_u32)scr_wei; ZD_PARGS[1] = (fnpu_u32)(w_base + o * nk * 8u); ZD_PARGS[2] = nk * 8u;
            zd_pool_run(PFN_COPY, 0u);
            const void *bo = (const void *)(ZD_VTCM_TMP + o * 256u);
            for (fnpu_u32 t0 = 0; t0 < n_tiles; t0 += g_max) {
                const fnpu_u32 g = (n_tiles - t0 < g_max) ? (n_tiles - t0) : g_max;
                ZD_PARGS[0] = (fnpu_u32)scr_act; ZD_PARGS[1] = t0; ZD_PARGS[2] = g;
                zd_pool_run(gfn, 0u);
                for (fnpu_u32 jj = 0; jj < g; jj++) {
                    const HVX_Vector *at = scr_act + jj * nk * 16u;
                    HVX_Vector *so = out_in_ddr ? (scr_out + jj * 16u) : scr_out;
                    zd_i8_clear();
#pragma clang loop unroll(disable)
                    for (fnpu_u32 k = 0; k < nk; k++) zd_i8_load(at + k * 16u, scr_wei + k * 8u);
                    zd_i8_store(so, bo);
                    if (!out_in_ddr) zd_store_out_tile(so, out_base, o, ho, out_w4, out_rv, out_pv, t0 + jj);
                }
                if (out_in_ddr) {
                    ZD_PARGS[0] = (fnpu_u32)scr_out; ZD_PARGS[1] = t0; ZD_PARGS[2] = g; ZD_PARGS[3] = o;
                    zd_pool_run(PFN_STORE_DDR, 0u);
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * 3-Worker Auxiliary Operators (operating natively on [cblk, H+4, rv] u8!)
 * ------------------------------------------------------------------------- */

/* I8_OP_STAGE2_DW_CA: 100% PURE-HVX 3-worker stage2.2 (DW3 d=1+d=2+res) + stage2.3 (CoordAttn)!
 * Worker w processes cblk = w (0, 1, 2) -> exact 3-way parallelism, ~0.4 ms total at 512x288! */
static __attribute__((noinline)) void slice_stage2_dw_ca(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 h = d->h_in, ww = d->w_in, w4 = ww >> 2, rv = w4 + 1u, pv = (h + 4u) * rv + 1u;
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    /* Params copied to d->scr_addr (127 vectors = 16,256 B):
     *   [0]: meta (4 floats: s_in, z_in, inv_so, z_out)
     *   [1..54]: w_d1 [9 taps][3 cblk][2 lo/hi]
     *   [55..108]: w_d2 [9 taps][3 cblk][2 lo/hi]
     *   [109..114]: bias [3 cblk][2]
     *   [115..120]: ca_w [3 cblk][2]
     *   [121..126]: ca_b [3 cblk][2] */
    const HVX_Vector *pbase = (const HVX_Vector *)d->scr_addr;
    const float *meta = (const float *)pbase;
    const fnpu_u16 s_in_h  = fp32_to_fp16(meta[0]);
    const fnpu_u16 z_in_h  = fp32_to_fp16(meta[1]);
    const fnpu_u16 iso_h   = fp32_to_fp16(meta[2]);
    const fnpu_u16 z_out_h = fp32_to_fp16(meta[3]);
    const fnpu_u16 inv_h_h = fp32_to_fp16(zd_recipf((float)h));
    const fnpu_u16 inv_w_h = fp32_to_fp16(zd_recipf((float)ww));

    const HVX_Vector v_sin  = Q6_V_vsplat_R((fnpu_u32)s_in_h  | ((fnpu_u32)s_in_h  << 16));
    const HVX_Vector v_zin  = Q6_V_vsplat_R((fnpu_u32)z_in_h  | ((fnpu_u32)z_in_h  << 16));
    const HVX_Vector v_iso  = Q6_V_vsplat_R((fnpu_u32)iso_h   | ((fnpu_u32)iso_h   << 16));
    const HVX_Vector v_zout = Q6_V_vsplat_R((fnpu_u32)z_out_h | ((fnpu_u32)z_out_h << 16));
    const HVX_Vector v_invh = Q6_V_vsplat_R((fnpu_u32)inv_h_h | ((fnpu_u32)inv_h_h << 16));
    const HVX_Vector v_invw = Q6_V_vsplat_R((fnpu_u32)inv_w_h | ((fnpu_u32)inv_w_h << 16));

    const fnpu_u32 cb = w; /* 3 cblks = 3 workers! */
    const HVX_Vector *wd1_b = pbase + 1u;
    const HVX_Vector *wd2_b = pbase + 55u;
    const HVX_Vector bi_lo  = pbase[109u + cb * 2u], bi_hi  = pbase[110u + cb * 2u];
    const HVX_Vector caw_lo = pbase[115u + cb * 2u], caw_hi = pbase[116u + cb * 2u];
    const HVX_Vector cab_lo = pbase[121u + cb * 2u], cab_hi = pbase[122u + cb * 2u];

    /* Per-worker FP16 scratch after params (128 vecs):
     *   dw_buf: h * w4 * 2 vecs (1152 vecs = 144 KiB/worker)
     *   col_lo[w4], col_hi[w4]: 32 vecs */
    const fnpu_u32 per_w = h * w4 * 2u + w4 * 2u;
    HVX_Vector *dw_buf = (HVX_Vector *)d->scr_addr + 128u + w * per_w;
    HVX_Vector *col_lo = dw_buf + h * w4 * 2u;
    HVX_Vector *col_hi = col_lo + w4;
    for (fnpu_u32 bx = 0; bx < w4; bx++) { col_lo[bx] = Q6_V_vzero(); col_hi[bx] = Q6_V_vzero(); }

    const HVX_Vector *ipl = in_v + cb * pv;
    HVX_Vector *opl = out_v + cb * pv;

    /* Pass 1: DW3x3 (d=1 + d=2) + bias + residual -> dw_buf (FP16) & accumulate col_avg! */
    for (fnpu_u32 y = 0; y < h; y++) {
        for (fnpu_u32 bx = 0; bx < w4; bx++) {
            HVX_Vector acc_lo = Q6_V_vzero(), acc_hi = Q6_V_vzero();
            /* d = 1 */
            for (int dy = -1; dy <= 1; dy++) {
                const HVX_Vector *r = ipl + (fnpu_u32)((int)y + 2 + dy) * rv + 1u + bx;
                HVX_Vector vp = r[-1], vc = r[0], vn = r[1];
                HVX_Vector t0 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(vc, 8), Q6_Vuw_vlsr_VuwR(vp, 24));
                HVX_Vector t2 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(vc, 8), Q6_Vw_vasl_VwR(vn, 24));
                fnpu_u32 bt = (fnpu_u32)(dy + 1) * 3u;
                {
                    HVX_VectorPair p = Q6_Wuh_vunpack_Vub(t0);
                    HVX_Vector xl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), v_zin)), v_sin));
                    HVX_Vector xh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), v_zin)), v_sin));
                    acc_lo = Q6_Vqf16_vadd_Vqf16Vqf16(acc_lo, Q6_Vqf16_vmpy_VhfVhf(xl, wd1_b[(bt + 0u) * 6u + cb * 2u]));
                    acc_hi = Q6_Vqf16_vadd_Vqf16Vqf16(acc_hi, Q6_Vqf16_vmpy_VhfVhf(xh, wd1_b[(bt + 0u) * 6u + cb * 2u + 1u]));
                }
                {
                    HVX_VectorPair p = Q6_Wuh_vunpack_Vub(vc);
                    HVX_Vector xl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), v_zin)), v_sin));
                    HVX_Vector xh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), v_zin)), v_sin));
                    acc_lo = Q6_Vqf16_vadd_Vqf16Vqf16(acc_lo, Q6_Vqf16_vmpy_VhfVhf(xl, wd1_b[(bt + 1u) * 6u + cb * 2u]));
                    acc_hi = Q6_Vqf16_vadd_Vqf16Vqf16(acc_hi, Q6_Vqf16_vmpy_VhfVhf(xh, wd1_b[(bt + 1u) * 6u + cb * 2u + 1u]));
                }
                {
                    HVX_VectorPair p = Q6_Wuh_vunpack_Vub(t2);
                    HVX_Vector xl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), v_zin)), v_sin));
                    HVX_Vector xh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), v_zin)), v_sin));
                    acc_lo = Q6_Vqf16_vadd_Vqf16Vqf16(acc_lo, Q6_Vqf16_vmpy_VhfVhf(xl, wd1_b[(bt + 2u) * 6u + cb * 2u]));
                    acc_hi = Q6_Vqf16_vadd_Vqf16Vqf16(acc_hi, Q6_Vqf16_vmpy_VhfVhf(xh, wd1_b[(bt + 2u) * 6u + cb * 2u + 1u]));
                }
            }
            /* d = 2 */
            for (int dy = -1; dy <= 1; dy++) {
                const HVX_Vector *r = ipl + (fnpu_u32)((int)y + 2 + 2 * dy) * rv + 1u + bx;
                HVX_Vector vp = r[-1], vc = r[0], vn = r[1];
                HVX_Vector t0 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(vc, 16), Q6_Vuw_vlsr_VuwR(vp, 16));
                HVX_Vector t2 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(vc, 16), Q6_Vw_vasl_VwR(vn, 16));
                fnpu_u32 bt = (fnpu_u32)(dy + 1) * 3u;
                {
                    HVX_VectorPair p = Q6_Wuh_vunpack_Vub(t0);
                    HVX_Vector xl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), v_zin)), v_sin));
                    HVX_Vector xh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), v_zin)), v_sin));
                    acc_lo = Q6_Vqf16_vadd_Vqf16Vqf16(acc_lo, Q6_Vqf16_vmpy_VhfVhf(xl, wd2_b[(bt + 0u) * 6u + cb * 2u]));
                    acc_hi = Q6_Vqf16_vadd_Vqf16Vqf16(acc_hi, Q6_Vqf16_vmpy_VhfVhf(xh, wd2_b[(bt + 0u) * 6u + cb * 2u + 1u]));
                }
                {
                    HVX_VectorPair p = Q6_Wuh_vunpack_Vub(vc);
                    HVX_Vector xl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), v_zin)), v_sin));
                    HVX_Vector xh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), v_zin)), v_sin));
                    acc_lo = Q6_Vqf16_vadd_Vqf16Vqf16(acc_lo, Q6_Vqf16_vmpy_VhfVhf(xl, wd2_b[(bt + 1u) * 6u + cb * 2u]));
                    acc_hi = Q6_Vqf16_vadd_Vqf16Vqf16(acc_hi, Q6_Vqf16_vmpy_VhfVhf(xh, wd2_b[(bt + 1u) * 6u + cb * 2u + 1u]));
                }
                {
                    HVX_VectorPair p = Q6_Wuh_vunpack_Vub(t2);
                    HVX_Vector xl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), v_zin)), v_sin));
                    HVX_Vector xh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), v_zin)), v_sin));
                    acc_lo = Q6_Vqf16_vadd_Vqf16Vqf16(acc_lo, Q6_Vqf16_vmpy_VhfVhf(xl, wd2_b[(bt + 2u) * 6u + cb * 2u]));
                    acc_hi = Q6_Vqf16_vadd_Vqf16Vqf16(acc_hi, Q6_Vqf16_vmpy_VhfVhf(xh, wd2_b[(bt + 2u) * 6u + cb * 2u + 1u]));
                }
            }
            /* + bias + residual */
            HVX_VectorPair pc = Q6_Wuh_vunpack_Vub(ipl[(y + 2u) * rv + 1u + bx]);
            HVX_Vector rl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(pc)), v_zin)), v_sin));
            HVX_Vector rh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(pc)), v_zin)), v_sin));
            HVX_Vector vl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(acc_lo, bi_lo)), rl));
            HVX_Vector vh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(acc_hi, bi_hi)), rh));
            dw_buf[(y * w4 + bx) * 2u]      = vl;
            dw_buf[(y * w4 + bx) * 2u + 1u] = vh;
            col_lo[bx] = Q6_Vqf16_vadd_Vqf16Vhf(col_lo[bx], vl);
            col_hi[bx] = Q6_Vqf16_vadd_Vqf16Vhf(col_hi[bx], vh);
        }
    }
    for (fnpu_u32 bx = 0; bx < w4; bx++) {
        col_lo[bx] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(col_lo[bx]), v_invh));
        col_hi[bx] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(col_hi[bx]), v_invh));
    }

    /* Pass 2: CoordAttn (row_avg + col_avg -> HVX sigmoid -> mul -> requantize u8!) */
    for (fnpu_u32 y = 0; y < h; y++) {
        HVX_Vector rsl = Q6_V_vzero(), rsh = Q6_V_vzero();
        for (fnpu_u32 bx = 0; bx < w4; bx++) {
            rsl = Q6_Vqf16_vadd_Vqf16Vhf(rsl, dw_buf[(y * w4 + bx) * 2u]);
            rsh = Q6_Vqf16_vadd_Vqf16Vhf(rsh, dw_buf[(y * w4 + bx) * 2u + 1u]);
        }
        HVX_Vector ryl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hvx_sum4_hf(Q6_Vhf_equals_Vqf16(rsl)), v_invw));
        HVX_Vector ryh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hvx_sum4_hf(Q6_Vhf_equals_Vqf16(rsh)), v_invw));
        for (fnpu_u32 bx = 0; bx < w4; bx++) {
            HVX_Vector vl = dw_buf[(y * w4 + bx) * 2u], vh = dw_buf[(y * w4 + bx) * 2u + 1u];
            HVX_Vector gl = zd_sigmoid_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
                Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(ryl, col_lo[bx])), caw_lo), cab_lo)));
            HVX_Vector gh = zd_sigmoid_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
                Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(ryh, col_hi[bx])), caw_hi), cab_hi)));
            HVX_Vector ol = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
                Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vl, gl)), v_iso), v_zout));
            HVX_Vector oh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
                Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh, gh)), v_iso), v_zout));
            opl[(y + 2u) * rv + 1u + bx] = Q6_Vb_vdeal_Vb(Q6_Vub_vsat_VhVh(Q6_Vh_equals_Vhf(oh), Q6_Vh_equals_Vhf(ol)));
        }
    }
}

/* I8_OP_STAGE3_SE_CTX: 100% PURE-HVX FP16 GAP + MLP + Apply (~0.12 ms total!) */
static inline HVX_Vector hvx_reduce64_hf(HVX_Vector v) {
    v = hvx_reduce16_ch4_hf(v);
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 4)));
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 2)));
    return v;
}

static __attribute__((noinline)) void slice_se_gap(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 h = d->h_in, ww = d->w_in, w4 = ww >> 2, rv = w4 + 1u, pv = (h + 4u) * rv + 1u;
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    const float *meta = (const float *)d->scr_addr;
    const float s_in = meta[0], z_in = meta[1], inv_hw = zd_recipf((float)(h * ww));
    fnpu_u16 *gap_h = (fnpu_u16 *)(ZD_VTCM_TMP + 0x000u); /* 3 HVX vecs = 192 fp16 */
    HVX_Vector *wtmp = (HVX_Vector *)(d->scr_addr + 0x10000u + w * 256u);
    const HVX_Vector zero = Q6_V_vzero();

    for (fnpu_u32 cb = w * 2u; cb < w * 2u + 2u; cb++) {
        const HVX_Vector *ipl = in_v + cb * pv;
        HVX_Vector slo = zero, shi = zero;
        for (fnpu_u32 y = 0; y < h; y++) {
            const HVX_Vector *ir = ipl + (y + 2u) * rv + 1u;
            for (fnpu_u32 bx = 0; bx < w4; bx++) {
                HVX_VectorPair p = Q6_Wuh_vunpack_Vub(ir[bx]);
                slo = Q6_Vh_vadd_VhVh(slo, Q6_V_lo_W(p));
                shi = Q6_Vh_vadd_VhVh(shi, Q6_V_hi_W(p));
            }
        }
        wtmp[0] = slo; wtmp[1] = shi;
        __asm__ volatile("barrier" ::: "memory");
        const fnpu_u16 *hptr = (const fnpu_u16 *)wtmp;
        for (fnpu_u32 cl = 0; cl < 32u; cl++) {
            const fnpu_u16 *p = hptr + cl * 4u;
            fnpu_u32 sum = (fnpu_u32)p[0] + (fnpu_u32)p[1] + (fnpu_u32)p[2] + (fnpu_u32)p[3];
            gap_h[(cb << 5) + cl] = fp32_to_fp16(((float)sum * inv_hw - z_in) * s_in);
        }
    }
}

static __attribute__((noinline)) void slice_se_mlp1(const i8_desc *d, fnpu_u32 w) {
    const HVX_Vector *pbase = (const HVX_Vector *)d->scr_addr;
    const HVX_Vector *gap_v = (const HVX_Vector *)(ZD_VTCM_TMP + 0x000u); /* 3 vecs */
    fnpu_u16 *mid_h = (fnpu_u16 *)(ZD_VTCM_TMP + 0x200u);
    HVX_Vector *se_s = (HVX_Vector *)(ZD_VTCM_TMP + 0x300u); /* 3 vecs */
    const HVX_Vector zero = Q6_V_vzero();
    if (ZD_PARGS[0] == 0u) {
        const fnpu_u16 *se_b0 = (const fnpu_u16 *)(pbase + 1u);
        const HVX_Vector *se_w0 = pbase + 9u; /* [24][3] */
        const HVX_Vector g0 = gap_v[0], g1 = gap_v[1], g2 = gap_v[2];
        volatile fnpu_u16 *wscr = (volatile fnpu_u16 *)ZD_W_SCR(w);
        fnpu_u32 i0, i1; zd_split3(24u, w, &i0, &i1);
        for (fnpu_u32 i = i0; i < i1; i++) {
            const HVX_Vector *wr = se_w0 + i * 3u;
            HVX_Vector s = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(g0, wr[0]), Q6_Vqf16_vmpy_VhfVhf(g1, wr[1])),
                Q6_Vqf16_vmpy_VhfVhf(g2, wr[2])));
            HVX_Vector b = Q6_V_vsplat_R((fnpu_u32)se_b0[i] | ((fnpu_u32)se_b0[i] << 16));
            *(volatile HVX_Vector *)wscr = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(hvx_reduce64_hf(s), b)), zero);
            __asm__ volatile("barrier" ::: "memory");
            mid_h[i] = wscr[0];
        }
    } else {
        /* Worker w (0,1,2) computes se_s[w] (64 channels) directly in 1 HVX accumulator! */
        const HVX_Vector *se_b2 = pbase + 3u;
        const HVX_Vector *se_w2t = pbase + 81u; /* [24][3] */
        HVX_Vector acc = Q6_Vqf16_vadd_VhfVhf(se_b2[w], zero);
        for (fnpu_u32 j = 0; j < 24u; j++) {
            fnpu_u16 mj = mid_h[j];
            HVX_Vector vm = Q6_V_vsplat_R((fnpu_u32)mj | ((fnpu_u32)mj << 16));
            acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(vm, se_w2t[j * 3u + w]));
        }
        se_s[w] = zd_sigmoid_hf(Q6_Vhf_equals_Vqf16(acc));
    }
}

static __attribute__((noinline)) void slice_se_mlp2(const i8_desc *d, fnpu_u32 w) {
    const HVX_Vector *pbase = (const HVX_Vector *)d->scr_addr;
    const HVX_Vector *gap_v = (const HVX_Vector *)(ZD_VTCM_TMP + 0x000u);
    fnpu_u16 *mid_h = (fnpu_u16 *)(ZD_VTCM_TMP + 0x200u);
    const HVX_Vector *se_s = (const HVX_Vector *)(ZD_VTCM_TMP + 0x300u);
    HVX_Vector *ctx_a = (HVX_Vector *)(ZD_VTCM_TMP + 0x500u); /* 3 vecs */
    const HVX_Vector zero = Q6_V_vzero();
    if (ZD_PARGS[0] == 0u) {
        const fnpu_u16 *ct_b0 = (const fnpu_u16 *)(pbase + 2u);
        const HVX_Vector *ct_w0 = pbase + 153u; /* [48][3] */
        const HVX_Vector g0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(gap_v[0], se_s[0]));
        const HVX_Vector g1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(gap_v[1], se_s[1]));
        const HVX_Vector g2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(gap_v[2], se_s[2]));
        volatile fnpu_u16 *wscr = (volatile fnpu_u16 *)ZD_W_SCR(w);
        fnpu_u32 i0, i1; zd_split3(48u, w, &i0, &i1);
        for (fnpu_u32 i = i0; i < i1; i++) {
            const HVX_Vector *wr = ct_w0 + i * 3u;
            HVX_Vector s = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(g0, wr[0]), Q6_Vqf16_vmpy_VhfVhf(g1, wr[1])),
                Q6_Vqf16_vmpy_VhfVhf(g2, wr[2])));
            HVX_Vector b = Q6_V_vsplat_R((fnpu_u32)ct_b0[i] | ((fnpu_u32)ct_b0[i] << 16));
            *(volatile HVX_Vector *)wscr = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(hvx_reduce64_hf(s), b)), zero);
            __asm__ volatile("barrier" ::: "memory");
            mid_h[i] = wscr[0];
        }
    } else {
        const HVX_Vector *ct_b3 = pbase + 6u;
        const HVX_Vector *ct_w3t = pbase + 297u; /* [48][3] */
        HVX_Vector acc = Q6_Vqf16_vadd_VhfVhf(ct_b3[w], zero);
        for (fnpu_u32 j = 0; j < 48u; j++) {
            fnpu_u16 mj = mid_h[j];
            HVX_Vector vm = Q6_V_vsplat_R((fnpu_u32)mj | ((fnpu_u32)mj << 16));
            acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(vm, ct_w3t[j * 3u + w]));
        }
        ctx_a[w] = Q6_Vhf_equals_Vqf16(acc);
    }
}

static __attribute__((noinline)) void slice_se_apply(const i8_desc *d, fnpu_u32 w) {
    /* 100% PURE-HVX 3-worker SE_CTX apply (worker w handles 2 cblks = 64 ch = 1 vector of se_s[w]/ctx_a[w]!) */
    const fnpu_u32 h = d->h_in, ww = d->w_in, w4 = ww >> 2, rv = w4 + 1u, pv = (h + 4u) * rv + 1u;
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const float *meta = (const float *)d->scr_addr;
    const fnpu_u16 s_iso_h = fp32_to_fp16(meta[0] * meta[2]);
    const fnpu_u16 z_s_h   = fp32_to_fp16(meta[0] * meta[1]);
    const fnpu_u16 iso_h   = fp32_to_fp16(meta[2]);
    const fnpu_u16 zout_h  = fp32_to_fp16(meta[3]);
    const HVX_Vector v_siso = Q6_V_vsplat_R((fnpu_u32)s_iso_h | ((fnpu_u32)s_iso_h << 16));
    const HVX_Vector v_zs   = Q6_V_vsplat_R((fnpu_u32)z_s_h   | ((fnpu_u32)z_s_h   << 16));
    const HVX_Vector v_iso  = Q6_V_vsplat_R((fnpu_u32)iso_h   | ((fnpu_u32)iso_h   << 16));
    const HVX_Vector v_zout = Q6_V_vsplat_R((fnpu_u32)zout_h  | ((fnpu_u32)zout_h  << 16));

    const HVX_Vector sw = ((const HVX_Vector *)(ZD_VTCM_TMP + 0x300u))[w];
    const HVX_Vector cw = ((const HVX_Vector *)(ZD_VTCM_TMP + 0x500u))[w];
    const HVX_Vector mul64 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sw, v_siso));
    const HVX_Vector add64 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
        Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(cw, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sw, v_zs)))), v_iso), v_zout));

    /* Expand 64 ch -> 4 vectors [c0x4..c15x4], [c16x4..c31x4], [c32x4..c47x4], [c48x4..c63x4] in 6 HVX ops! */
    HVX_VectorPair m2 = Q6_W_vshuff_VVR(mul64, mul64, -2);
    HVX_VectorPair m4l = Q6_W_vshuff_VVR(Q6_V_lo_W(m2), Q6_V_lo_W(m2), -4);
    HVX_VectorPair m4h = Q6_W_vshuff_VVR(Q6_V_hi_W(m2), Q6_V_hi_W(m2), -4);
    HVX_VectorPair a2 = Q6_W_vshuff_VVR(add64, add64, -2);
    HVX_VectorPair a4l = Q6_W_vshuff_VVR(Q6_V_lo_W(a2), Q6_V_lo_W(a2), -4);
    HVX_VectorPair a4h = Q6_W_vshuff_VVR(Q6_V_hi_W(a2), Q6_V_hi_W(a2), -4);

    for (fnpu_u32 k = 0; k < 2u; k++) {
        const fnpu_u32 cb = w * 2u + k;
        const HVX_Vector ml = (k == 0u) ? Q6_V_lo_W(m4l) : Q6_V_lo_W(m4h);
        const HVX_Vector mh = (k == 0u) ? Q6_V_hi_W(m4l) : Q6_V_hi_W(m4h);
        const HVX_Vector al = (k == 0u) ? Q6_V_lo_W(a4l) : Q6_V_lo_W(a4h);
        const HVX_Vector ah = (k == 0u) ? Q6_V_hi_W(a4l) : Q6_V_hi_W(a4h);
        const HVX_Vector *ipl = in_v + cb * pv;
        HVX_Vector *opl = out_v + cb * pv;
        for (fnpu_u32 y = 0; y < h; y++) {
            const HVX_Vector *ir = ipl + (y + 2u) * rv + 1u;
            HVX_Vector *or_ = opl + (y + 2u) * rv + 1u;
            for (fnpu_u32 bx = 0; bx < w4; bx++) {
                HVX_VectorPair p = Q6_Wuh_vunpack_Vub(ir[bx]);
                HVX_Vector ol = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), ml), al));
                HVX_Vector oh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), mh), ah));
                or_[bx] = Q6_Vb_vdeal_Vb(Q6_Vub_vsat_VhVh(Q6_Vh_equals_Vhf(oh), Q6_Vh_equals_Vhf(ol)));
            }
        }
    }
}

/* I8_OP_SPP_POOL: 3x chained 5x5 MaxPool on uint8 (HVX Q6_Vub_vmax_VubVub!) */
static __attribute__((noinline)) void zd_run_spp_pool_i8(const i8_desc *d) {
    const fnpu_u32 cblk = d->cblk_in; /* 3 */
    const fnpu_u32 h = d->h_in, ww = d->w_in, w4 = ww >> 2, rv = w4 + 1u, pv = (h + 4u) * rv + 1u;
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    zd_copy_u8(out_v, in_v, cblk * pv);
    for (fnpu_u32 seg = 1u; seg < 4u; seg++) {
        const HVX_Vector *src = out_v + (seg - 1u) * cblk * pv;
        HVX_Vector *dst = out_v + seg * cblk * pv;
        ZD_PARGS[0] = (fnpu_u32)dst; ZD_PARGS[1] = cblk; ZD_PARGS[2] = h; ZD_PARGS[3] = ww; ZD_PARGS[4] = 0u;
        zd_pool_run(PFN_FILL_HALO, 0u);
        for (fnpu_u32 cb = 0; cb < cblk; cb++) {
            const HVX_Vector *spl = src + cb * pv;
            HVX_Vector *dpl = dst + cb * pv;
            for (fnpu_u32 y = 0; y < h; y++) {
                for (fnpu_u32 bx = 0; bx < w4; bx++) {
                    HVX_Vector mx = spl[(y + 2u) * rv + 1u + bx];
                    for (int dy = -2; dy <= 2; dy++) {
                        const HVX_Vector *r = spl + (y + 2u + dy) * rv + 1u + bx;
                        HVX_Vector vp = r[-1], vc = r[0], vn = r[1];
                        HVX_Vector xm2 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(vc, 16), Q6_Vuw_vlsr_VuwR(vp, 16));
                        HVX_Vector xm1 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(vc, 8),  Q6_Vuw_vlsr_VuwR(vp, 24));
                        HVX_Vector xp1 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(vc, 8),  Q6_Vw_vasl_VwR(vn, 24));
                        HVX_Vector xp2 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(vc, 16), Q6_Vw_vasl_VwR(vn, 16));
                        mx = Q6_Vub_vmax_VubVub(mx, vc);
                        mx = Q6_Vub_vmax_VubVub(mx, Q6_Vub_vmax_VubVub(xm2, xm1));
                        mx = Q6_Vub_vmax_VubVub(mx, Q6_Vub_vmax_VubVub(xp1, xp2));
                    }
                    dpl[(y + 2u) * rv + 1u + bx] = mx;
                }
            }
        }
    }
}

/* I8_OP_AVGPOOL2X2: 2x2 stride-2 AvgPool on uint8 */
static __attribute__((noinline)) void slice_avgpool2x2(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 cblk = d->cblk_in, hi = d->h_in, wi = d->w_in, ho = d->h_out, wo = d->w_out;
    const fnpu_u32 in_w4 = wi >> 2, in_rv = in_w4 + 1u, in_pv = (hi + 4u) * in_rv + 1u;
    const fnpu_u32 out_w4 = wo >> 2, out_rv = out_w4 + 1u, out_pv = (ho + 4u) * out_rv + 1u;
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    fnpu_u32 c0, c1;
    zd_split3(cblk, w, &c0, &c1);
    for (fnpu_u32 cb = c0; cb < c1; cb++) {
        const HVX_Vector *ipl = in_v + cb * in_pv;
        HVX_Vector *opl = out_v + cb * out_pv;
        for (fnpu_u32 oy = 0; oy < ho; oy++) {
            const HVX_Vector *r0 = ipl + (2u * oy + 2u) * in_rv + 1u;
            const HVX_Vector *r1 = ipl + (2u * oy + 3u) * in_rv + 1u;
            HVX_Vector *orow = opl + (oy + 2u) * out_rv + 1u;
            for (fnpu_u32 bx = 0; bx < out_w4; bx++) {
                HVX_Vector e0 = pack_even_px(r0[2u * bx], r0[2u * bx + 1u]);
                HVX_Vector o0 = pack_even_px(Q6_Vuw_vlsr_VuwR(r0[2u * bx], 8), Q6_Vuw_vlsr_VuwR(r0[2u * bx + 1u], 8));
                HVX_Vector e1 = pack_even_px(r1[2u * bx], r1[2u * bx + 1u]);
                HVX_Vector o1 = pack_even_px(Q6_Vuw_vlsr_VuwR(r1[2u * bx], 8), Q6_Vuw_vlsr_VuwR(r1[2u * bx + 1u], 8));
                orow[bx] = Q6_Vub_vavg_VubVub_rnd(Q6_Vub_vavg_VubVub_rnd(e0, o0), Q6_Vub_vavg_VubVub_rnd(e1, o1));
            }
        }
    }
}

/* Pure-HVX Q12 scaled add helper: out = clamp_u8((a_q12 * a + b_q12 * b + bias_q12) >> 12) */
static inline HVX_Vector hvx_q8_add(HVX_Vector va, HVX_Vector vb, HVX_Vector ma, HVX_Vector mb, HVX_Vector bias) {
    HVX_VectorPair pa = Q6_Wuh_vunpack_Vub(va);
    HVX_VectorPair pb = Q6_Wuh_vunpack_Vub(vb);
    HVX_VectorPair a0 = Q6_Ww_vmpy_VhVh(Q6_V_lo_W(pa), ma);
    HVX_VectorPair b0 = Q6_Ww_vmpy_VhVh(Q6_V_lo_W(pb), mb);
    HVX_Vector s0_lo = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(a0), Q6_V_lo_W(b0)), bias), 12);
    HVX_Vector s0_hi = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_V_hi_W(a0), Q6_V_hi_W(b0)), bias), 12);
    HVX_Vector h0 = Q6_Vh_vsat_VwVw(s0_hi, s0_lo);

    HVX_VectorPair a1 = Q6_Ww_vmpy_VhVh(Q6_V_hi_W(pa), ma);
    HVX_VectorPair b1 = Q6_Ww_vmpy_VhVh(Q6_V_hi_W(pb), mb);
    HVX_Vector s1_lo = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(a1), Q6_V_lo_W(b1)), bias), 12);
    HVX_Vector s1_hi = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_V_hi_W(a1), Q6_V_hi_W(b1)), bias), 12);
    HVX_Vector h1 = Q6_Vh_vsat_VwVw(s1_hi, s1_lo);

    return Q6_Vb_vdeal_Vb(Q6_Vub_vsat_VhVh(h1, h0));
}

/* Precompute Q12 int16/int32 params from 6 floats (s_a, z_a, s_b, z_b, inv_so, z_o) -> ZD_PARGS[0..2] */
static __attribute__((noinline)) void zd_prep_q8(const float *q) {
    float sa = q[0], za = q[1], sb = q[2], zb = q[3], iso = q[4], zo = q[5];
    int ma = (int)(sa * iso * 4096.0f + 0.5f);
    int mb = (int)(sb * iso * 4096.0f + 0.5f);
    int za_i = (int)(za + 0.5f), zb_i = (int)(zb + 0.5f);
    int bi = (int)(zo * 4096.0f + 2048.0f) - ma * za_i - mb * zb_i;
    ZD_PARGS[0] = (fnpu_u32)((ma & 0xFFFF) | ((ma & 0xFFFF) << 16));
    ZD_PARGS[1] = (fnpu_u32)((mb & 0xFFFF) | ((mb & 0xFFFF) << 16));
    ZD_PARGS[2] = (fnpu_u32)bi;
}

/* Duplicate 4 bytes [b0,b1,b2,b3] in each 32-bit word -> lo=[b0,b0,b1,b1], hi=[b2,b2,b3,b3] */
static inline void hvx_dup2_px(HVX_Vector v, HVX_Vector *lo, HVX_Vector *hi) {
    const HVX_Vector m0 = Q6_V_vsplat_R(0x000000FFu);
    const HVX_Vector m1 = Q6_V_vsplat_R(0x0000FF00u);
    HVX_Vector b0 = Q6_V_vand_VV(v, m0);
    HVX_Vector b1 = Q6_V_vand_VV(v, m1);
    *lo = Q6_V_vor_VV(Q6_V_vor_VV(b0, Q6_Vw_vasl_VwR(b0, 8)),
                      Q6_V_vor_VV(Q6_Vw_vasl_VwR(b1, 8), Q6_Vw_vasl_VwR(b1, 16)));
    HVX_Vector vh = Q6_Vuw_vlsr_VuwR(v, 16);
    HVX_Vector b2 = Q6_V_vand_VV(vh, m0);
    HVX_Vector b3 = Q6_V_vand_VV(vh, m1);
    *hi = Q6_V_vor_VV(Q6_V_vor_VV(b2, Q6_Vw_vasl_VwR(b2, 8)),
                      Q6_V_vor_VV(Q6_Vw_vasl_VwR(b3, 8), Q6_Vw_vasl_VwR(b3, 16)));
}

/* Interleave veven=[e0,e1,e2,e3] and vodd=[o0,o1,o2,o3] -> lo=[e0,o0,e1,o1], hi=[e2,o2,e3,o3] */
static inline void hvx_interleave_px(HVX_Vector ve, HVX_Vector vo, HVX_Vector *lo, HVX_Vector *hi) {
    const HVX_Vector m0 = Q6_V_vsplat_R(0x000000FFu);
    const HVX_Vector m1 = Q6_V_vsplat_R(0x0000FF00u);
    HVX_Vector e0 = Q6_V_vand_VV(ve, m0), o0 = Q6_V_vand_VV(vo, m0);
    HVX_Vector e1 = Q6_V_vand_VV(ve, m1), o1 = Q6_V_vand_VV(vo, m1);
    *lo = Q6_V_vor_VV(Q6_V_vor_VV(e0, Q6_Vw_vasl_VwR(o0, 8)),
                      Q6_V_vor_VV(Q6_Vw_vasl_VwR(e1, 8), Q6_Vw_vasl_VwR(o1, 16)));
    HVX_Vector veh = Q6_Vuw_vlsr_VuwR(ve, 16), voh = Q6_Vuw_vlsr_VuwR(vo, 16);
    HVX_Vector e2 = Q6_V_vand_VV(veh, m0), o2 = Q6_V_vand_VV(voh, m0);
    HVX_Vector e3 = Q6_V_vand_VV(veh, m1), o3 = Q6_V_vand_VV(voh, m1);
    *hi = Q6_V_vor_VV(Q6_V_vor_VV(e2, Q6_Vw_vasl_VwR(o2, 8)),
                      Q6_V_vor_VV(Q6_Vw_vasl_VwR(e3, 8), Q6_Vw_vasl_VwR(o3, 16)));
}

static __attribute__((noinline)) void slice_up2x_near_add(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 cblk = d->cblk_in, hi = d->h_in, wi = d->w_in, ho = d->h_out, wo = d->w_out;
    const fnpu_u32 in_w4 = wi >> 2, in_rv = in_w4 + 1u, in_pv = (hi + 4u) * in_rv + 1u;
    const fnpu_u32 out_w4 = wo >> 2, out_rv = out_w4 + 1u, out_pv = (ho + 4u) * out_rv + 1u;
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    const HVX_Vector *res_v = (const HVX_Vector *)d->res_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const HVX_Vector ma = Q6_V_vsplat_R(ZD_PARGS[0]), mb = Q6_V_vsplat_R(ZD_PARGS[1]), bi = Q6_V_vsplat_R(ZD_PARGS[2]);

    fnpu_u32 c0, c1;
    zd_split3(cblk, w, &c0, &c1);
    for (fnpu_u32 cb = c0; cb < c1; cb++) {
        const HVX_Vector *ipl = in_v + cb * in_pv;
        const HVX_Vector *rpl = res_v + cb * out_pv;
        HVX_Vector *opl = out_v + cb * out_pv;
        for (fnpu_u32 iy = 0; iy < hi; iy++) {
            const HVX_Vector *ir = ipl + (iy + 2u) * in_rv + 1u;
            for (fnpu_u32 bx = 0; bx < in_w4; bx++) {
                HVX_Vector lo, hi_v;
                hvx_dup2_px(ir[bx], &lo, &hi_v);
                for (fnpu_u32 dy = 0; dy < 2u; dy++) {
                    fnpu_u32 idx = (2u * iy + dy + 2u) * out_rv + 1u + 2u * bx;
                    opl[idx]      = hvx_q8_add(lo,   rpl[idx],      ma, mb, bi);
                    opl[idx + 1u] = hvx_q8_add(hi_v, rpl[idx + 1u], ma, mb, bi);
                }
            }
        }
    }
}

static __attribute__((noinline)) void slice_add_u8(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 cblk = d->cblk_in, h = d->h_in, ww = d->w_in, w4 = ww >> 2, rv = w4 + 1u, pv = (h + 4u) * rv + 1u;
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    const HVX_Vector *res_v = (const HVX_Vector *)d->res_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const HVX_Vector ma = Q6_V_vsplat_R(ZD_PARGS[0]), mb = Q6_V_vsplat_R(ZD_PARGS[1]), bi = Q6_V_vsplat_R(ZD_PARGS[2]);

    fnpu_u32 c0, c1;
    zd_split3(cblk, w, &c0, &c1);
    for (fnpu_u32 cb = c0; cb < c1; cb++) {
        const HVX_Vector *ipl = in_v + cb * pv, *rpl = res_v + cb * pv;
        HVX_Vector *opl = out_v + cb * pv;
        for (fnpu_u32 y = 0; y < h; y++) {
            for (fnpu_u32 bx = 0; bx < w4; bx++) {
                fnpu_u32 idx = (y + 2u) * rv + 1u + bx;
                opl[idx] = hvx_q8_add(ipl[idx], rpl[idx], ma, mb, bi);
            }
        }
    }
}

/* Fused 2x half_pixel bilinear upsample (lo) + scaled add (hi) + ReLU -> uint8! (100% pure HVX!)
 * arg == 0: res_addr in VTCM (full ho rows).
 * arg == 1: res_addr chunk [y0..y0+ny-1] pre-staged in d->scr_addr (ZD_PARGS[3]=y0, ZD_PARGS[4]=ny)! */
static __attribute__((noinline)) void slice_up2x_lin_add(const i8_desc *d, fnpu_u32 w, fnpu_u32 arg) {
    const fnpu_u32 cblk = d->cblk_in, hi = d->h_in, wi = d->w_in, ho = d->h_out, wo = d->w_out;
    const fnpu_u32 in_w4 = wi >> 2, in_rv = in_w4 + 1u, in_pv = (hi + 4u) * in_rv + 1u;
    const fnpu_u32 out_w4 = wo >> 2, out_rv = out_w4 + 1u, out_pv = (ho + 4u) * out_rv + 1u;
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    const HVX_Vector *res_v = (const HVX_Vector *)d->res_addr;
    const HVX_Vector *scr_v = (const HVX_Vector *)d->scr_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const HVX_Vector ma = Q6_V_vsplat_R(ZD_PARGS[0]), mb = Q6_V_vsplat_R(ZD_PARGS[1]), bi = Q6_V_vsplat_R(ZD_PARGS[2]);
    const HVX_Vector m_b0 = Q6_V_vsplat_R(0x000000FFu);
    const HVX_Vector m_b3 = Q6_V_vsplat_R(0xFF000000u);
    const fnpu_u32 y_base = arg ? ZD_PARGS[3] : 0u;
    const fnpu_u32 n_rows = arg ? ZD_PARGS[4] : ho;

    const fnpu_u32 total = cblk * n_rows;
    fnpu_u32 s, e;
    zd_split3(total, w, &s, &e);
#pragma clang loop unroll(disable)
    for (fnpu_u32 work = s; work < e; work++) {
        fnpu_u32 cb = 0, ry = work;
        while (ry >= n_rows) { ry -= n_rows; cb++; }
        const fnpu_u32 oy = y_base + ry;
        const HVX_Vector *ipl = in_v + cb * in_pv;
        HVX_Vector *opl = out_v + cb * out_pv;

        fnpu_u32 yn = oy >> 1;
        fnpu_u32 yf = (oy == 0u) ? 0u : (oy == ho - 1u) ? (hi - 1u) : ((oy & 1u) ? (yn + 1u) : (yn - 1u));
        const HVX_Vector *rn = ipl + (yn + 2u) * in_rv + 1u;
        const HVX_Vector *rf = ipl + (yf + 2u) * in_rv + 1u;
        const HVX_Vector *rr = arg ? (scr_v + ry * out_rv + 1u) : (res_v + cb * out_pv + (oy + 2u) * out_rv + 1u);
        HVX_Vector *orow = opl + (oy + 2u) * out_rv + 1u;

        for (fnpu_u32 bx = 0; bx < in_w4; bx++) {
            /* Zero-bias 2D bilinear: vertical avg_rnd(rn, avg_trunc(rn, rf)) (+0.125) + horizontal avg_trunc(vc, avg_rnd(vc, vl)) (-0.125) = 0.000 bias! */
            HVX_Vector vc = Q6_Vub_vavg_VubVub_rnd(rn[bx], Q6_Vub_vavg_VubVub(rn[bx], rf[bx]));
            HVX_Vector vp = (bx == 0u) ? Q6_V_vzero() : Q6_Vub_vavg_VubVub_rnd(rn[bx - 1u], Q6_Vub_vavg_VubVub(rn[bx - 1u], rf[bx - 1u]));
            HVX_Vector vn = (bx + 1u == in_w4) ? Q6_V_vzero() : Q6_Vub_vavg_VubVub_rnd(rn[bx + 1u], Q6_Vub_vavg_VubVub(rn[bx + 1u], rf[bx + 1u]));

            HVX_Vector vl = Q6_V_vor_VV(Q6_Vw_vasl_VwR(vc, 8),
                                        (bx == 0u) ? Q6_V_vand_VV(vc, m_b0) : Q6_Vuw_vlsr_VuwR(vp, 24));
            HVX_Vector vr = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(vc, 8),
                                        (bx + 1u == in_w4) ? Q6_V_vand_VV(vc, m_b3) : Q6_Vw_vasl_VwR(vn, 24));

            HVX_Vector veven = Q6_Vub_vavg_VubVub(vc, Q6_Vub_vavg_VubVub_rnd(vc, vl));
            HVX_Vector vodd  = Q6_Vub_vavg_VubVub(vc, Q6_Vub_vavg_VubVub_rnd(vc, vr));
            HVX_Vector u_lo, u_hi;
            hvx_interleave_px(veven, vodd, &u_lo, &u_hi);

            orow[2u * bx]      = hvx_q8_add(u_lo, rr[2u * bx],      ma, mb, bi);
            orow[2u * bx + 1u] = hvx_q8_add(u_hi, rr[2u * bx + 1u], ma, mb, bi);
        }
    }
}

/* -------------------------------------------------------------------------
 * I8_OP_HEAD_CONVEX: Final FP32/FP16 head_half (32->1) + convex_up (wc0+wc3+wc6+blend)
 * Runs 100% in VTCM across 3 workers (~1.5 ms total for 512x288!)
 * ------------------------------------------------------------------------- */

/* Step 1 of HEAD_CONVEX: 3-worker pure-HVX scale-folded head_half (32->1 3x3, ~0.19 ms!)
 * Reads dh [1 cblk, H2+4, rv] uint8 (z_dh==0, s_dh folded into head_w!) -> writes d_half [H2, w64] fp16! */
static __attribute__((noinline)) void slice_head_convex(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 h2 = d->h_in, w2 = d->w_in, w4 = w2 >> 2, rv = w4 + 1u, w64 = w2 >> 6;
    const HVX_Vector *dh_v = (const HVX_Vector *)d->in_addr;
    const HVX_Vector *pbase = (const HVX_Vector *)d->scr_addr;
    const fnpu_u16 head_b_h = *(const fnpu_u16 *)pbase;
    const HVX_Vector *head_w = pbase + 16u; /* 18 vecs: head_w * s_dh */
    const HVX_Vector v_hb = Q6_V_vsplat_R((fnpu_u32)head_b_h | ((fnpu_u32)head_b_h << 16));
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector *d_half = (HVX_Vector *)(d->scr_addr + 0x02000u);

    fnpu_u32 y0, y1;
    zd_split3(h2, w, &y0, &y1);
    for (fnpu_u32 y = y0; y < y1; y++) {
        HVX_Vector *dh_row = d_half + y * w64;
        for (fnpu_u32 v64 = 0; v64 < w64; v64++) {
            HVX_Vector pack = zero;
            for (fnpu_u32 k = 0; k < 16u; k++) {
                const fnpu_u32 bx = (v64 << 4) + k;
                HVX_Vector acc = zero;
                for (int dy = -1; dy <= 1; dy++) {
                    const HVX_Vector *r = dh_v + (fnpu_u32)((int)y + 2 + dy) * rv + 1u + bx;
                    HVX_Vector vp = r[-1], vc = r[0], vn = r[1];
                    fnpu_u32 bt = (fnpu_u32)(dy + 1) * 3u;
                    {
                        HVX_VectorPair p = Q6_Wuh_vunpack_Vub(Q6_V_vor_VV(Q6_Vw_vasl_VwR(vc, 8), Q6_Vuw_vlsr_VuwR(vp, 24)));
                        acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), head_w[(bt + 0u) * 2u]));
                        acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), head_w[(bt + 0u) * 2u + 1u]));
                    }
                    {
                        HVX_VectorPair p = Q6_Wuh_vunpack_Vub(vc);
                        acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), head_w[(bt + 1u) * 2u]));
                        acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), head_w[(bt + 1u) * 2u + 1u]));
                    }
                    {
                        HVX_VectorPair p = Q6_Wuh_vunpack_Vub(Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(vc, 8), Q6_Vw_vasl_VwR(vn, 24)));
                        acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), head_w[(bt + 2u) * 2u]));
                        acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), head_w[(bt + 2u) * 2u + 1u]));
                    }
                }
                pack = Q6_V_valign_VVR(hvx_reduce16_ch4_hf(Q6_Vhf_equals_Vqf16(acc)), pack, 8);
            }
            dh_row[v64] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack, v_hb));
        }
    }
}

/* Step 3 of HEAD_CONVEX: 3-worker pure-HVX scale-folded wc3 (16ch 5x5 DW) + ReLU + wc6 (16->1, ~0.30 ms!)
 * Reads in-place HMX wc0 output from d->in_addr (lo 64B = all 16ch x 4px, halo==0!) -> w_logit [H2, w64] fp16! */
static __attribute__((noinline)) void slice_wc3_wc6(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 h2 = d->h_in, w2 = d->w_in, w4 = w2 >> 2, rv = w4 + 1u, w64 = w2 >> 6;
    const HVX_Vector *wc0_v = (const HVX_Vector *)d->in_addr;
    const HVX_Vector *pbase = (const HVX_Vector *)d->scr_addr;
    const fnpu_u16 wc6_b_h = ((const fnpu_u16 *)pbase)[1];
    const HVX_Vector wc3_b = pbase[1];
    const HVX_Vector wc6_w = pbase[2];
    const HVX_Vector *wc3_w = pbase + 34u; /* 25 taps x 1 vec [16ch, 4px] (pre-scaled by s_wc0!) */
    const HVX_Vector v_w6b = Q6_V_vsplat_R((fnpu_u32)wc6_b_h | ((fnpu_u32)wc6_b_h << 16));
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector *w_logit = (HVX_Vector *)(d->scr_addr + 0x14000u);

    fnpu_u32 y0, y1;
    zd_split3(h2, w, &y0, &y1);
    for (fnpu_u32 y = y0; y < y1; y++) {
        HVX_Vector *wl_row = w_logit + y * w64;
        for (fnpu_u32 v64 = 0; v64 < w64; v64++) {
            HVX_Vector pack = zero;
            for (fnpu_u32 k = 0; k < 16u; k++) {
                const fnpu_u32 bx = (v64 << 4) + k;
                HVX_Vector dw_acc = zero;
                for (int dy = -2; dy <= 2; dy++) {
                    const HVX_Vector *r = wc0_v + (fnpu_u32)((int)y + 2 + dy) * rv + 1u + bx;
                    HVX_Vector vp = r[-1], vc = r[0], vn = r[1];
                    fnpu_u32 bt = (fnpu_u32)(dy + 2) * 5u;
                    {
                        HVX_Vector t = Q6_V_vor_VV(Q6_Vw_vasl_VwR(vc, 16), Q6_Vuw_vlsr_VuwR(vp, 16));
                        dw_acc = Q6_Vqf16_vadd_Vqf16Vqf16(dw_acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(t))), wc3_w[bt + 0u]));
                    }
                    {
                        HVX_Vector t = Q6_V_vor_VV(Q6_Vw_vasl_VwR(vc, 8), Q6_Vuw_vlsr_VuwR(vp, 24));
                        dw_acc = Q6_Vqf16_vadd_Vqf16Vqf16(dw_acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(t))), wc3_w[bt + 1u]));
                    }
                    {
                        dw_acc = Q6_Vqf16_vadd_Vqf16Vqf16(dw_acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(vc))), wc3_w[bt + 2u]));
                    }
                    {
                        HVX_Vector t = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(vc, 8), Q6_Vw_vasl_VwR(vn, 24));
                        dw_acc = Q6_Vqf16_vadd_Vqf16Vqf16(dw_acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(t))), wc3_w[bt + 3u]));
                    }
                    {
                        HVX_Vector t = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(vc, 16), Q6_Vw_vasl_VwR(vn, 16));
                        dw_acc = Q6_Vqf16_vadd_Vqf16Vqf16(dw_acc, Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(t))), wc3_w[bt + 4u]));
                    }
                }
                HVX_Vector wc_v = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(dw_acc, wc3_b)), zero);
                HVX_Vector red = hvx_reduce16_ch4_hf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(wc_v, wc6_w)));
                pack = Q6_V_valign_VVR(red, pack, 8);
            }
            wl_row[v64] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack, v_w6b));
        }
    }
}

/* Final 3-worker pure-HVX convex upsample blend: VTCM d_half + w_logit (FP16) -> DDR [ho, wo] FP16! */
static inline HVX_VectorPair hvx_lin2x_f16_row(
    const HVX_Vector *rn, const HVX_Vector *rf, fnpu_u32 v64, fnpu_u32 w64) {
    const HVX_Vector w75 = Q6_V_vsplat_R(0x3A003A00u);
    const HVX_Vector w25 = Q6_V_vsplat_R(0x34003400u);
    HVX_Vector vc = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(rn[v64], w75), Q6_Vqf16_vmpy_VhfVhf(rf[v64], w25)));
    HVX_Vector vp = (v64 == 0u) ? vc : Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(rn[v64 - 1u], w75), Q6_Vqf16_vmpy_VhfVhf(rf[v64 - 1u], w25)));
    HVX_Vector vn = (v64 + 1u == w64) ? vc : Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(rn[v64 + 1u], w75), Q6_Vqf16_vmpy_VhfVhf(rf[v64 + 1u], w25)));
    HVX_Vector vl = Q6_V_vlalign_VVR(vc, vp, 2);
    HVX_Vector vr = Q6_V_valign_VVR(vn, vc, 2);
    if (v64 == 0u)        vl = Q6_V_vmux_QVV(Q6_Q_vsetq_R(2), vc, vl);
    if (v64 + 1u == w64)  vr = Q6_V_vmux_QVV(Q6_Q_vsetq_R(126), vr, vc);
    HVX_Vector veven = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(vc, w75), Q6_Vqf16_vmpy_VhfVhf(vl, w25)));
    HVX_Vector vodd = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(vc, w75), Q6_Vqf16_vmpy_VhfVhf(vr, w25)));
    return Q6_W_vshuff_VVR(vodd, veven, -2); /* interleave 16-bit halfwords: lo = px 0..63, hi = px 64..127! */
}

static __attribute__((noinline)) void slice_convex_blend(const i8_desc *d, fnpu_u32 w) {
    const fnpu_u32 hi = d->h_in, wi = d->w_in, ho = d->h_out, wo = d->w_out;
    const fnpu_u32 w64 = wi >> 6; /* 4 vecs for wi=256 */
    const HVX_Vector *d_half  = (const HVX_Vector *)(d->scr_addr + 0x02000u);
    const HVX_Vector *w_logit = (const HVX_Vector *)(d->scr_addr + 0x14000u);
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const fnpu_u32 out_row_hvx = wo >> 6; /* 8 vecs for wo=512 */
    const HVX_Vector one = Q6_V_vsplat_R(0x3C003C00u), zero = Q6_V_vzero();

    fnpu_u32 y0, y1;
    zd_split3(ho, w, &y0, &y1);
    for (fnpu_u32 oy = y0; oy < y1; oy++) {
        fnpu_u32 yn = oy >> 1;
        fnpu_u32 yf = (oy == 0u) ? 0u : (oy == ho - 1u) ? (hi - 1u) : ((oy & 1u) ? (yn + 1u) : (yn - 1u));
        const HVX_Vector *dn = d_half + yn * w64, *df = d_half + yf * w64;
        const HVX_Vector *wn = w_logit + yn * w64, *wf = w_logit + yf * w64;
        HVX_Vector *orow = out_v + oy * out_row_hvx;
        for (fnpu_u32 v64 = 0; v64 < w64; v64++) {
            HVX_VectorPair d_near = Q6_W_vshuff_VVR(dn[v64], dn[v64], -2);
            HVX_VectorPair d_lin  = hvx_lin2x_f16_row(dn, df, v64, w64);
            HVX_VectorPair w_lin  = hvx_lin2x_f16_row(wn, wf, v64, w64);
            HVX_Vector s_lo = zd_sigmoid_hf(Q6_V_lo_W(w_lin));
            HVX_Vector s_hi = zd_sigmoid_hf(Q6_V_hi_W(w_lin));
            HVX_Vector om_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(one, s_lo));
            HVX_Vector om_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(one, s_hi));
            orow[2u * v64] = Q6_Vhf_vmax_VhfVhf(
                Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                    Q6_Vqf16_vmpy_VhfVhf(s_lo, Q6_V_lo_W(d_near)),
                    Q6_Vqf16_vmpy_VhfVhf(om_lo, Q6_V_lo_W(d_lin)))), zero);
            orow[2u * v64 + 1u] = Q6_Vhf_vmax_VhfVhf(
                Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                    Q6_Vqf16_vmpy_VhfVhf(s_hi, Q6_V_hi_W(d_near)),
                    Q6_Vqf16_vmpy_VhfVhf(om_hi, Q6_V_hi_W(d_lin)))), zero);
        }
    }
}

static __attribute__((noinline)) void zd_pool_slice(fnpu_u32 fn, fnpu_u32 arg, fnpu_u32 w) {
    const i8_desc *d = (const i8_desc *)ZD_DESC_VTCM;
    switch (fn) {
        case PFN_COPY:          slice_copy(w); break;
        case PFN_FILL_HALO:     slice_fill_halo(w); break;
        case PFN_GATHER_S1:     slice_gather_s1(d, w); break;
        case PFN_GATHER_S2:     slice_gather_s2(d, w); break;
        case PFN_GATHER_1X1:    slice_gather_1x1(d, w); break;
        case PFN_GATHER_STEM:   slice_gather_stem(d, w); break;
        case PFN_STAGE2_DW_CA:  slice_stage2_dw_ca(d, w); break;
        case PFN_SE_GAP:        slice_se_gap(d, w); break;
        case PFN_SE_MLP1:       slice_se_mlp1(d, w); break;
        case PFN_SE_MLP2:       slice_se_mlp2(d, w); break;
        case PFN_SE_APPLY:      slice_se_apply(d, w); break;
        case PFN_AVGPOOL2X2:    slice_avgpool2x2(d, w); break;
        case PFN_UP2X_NEAR_ADD: slice_up2x_near_add(d, w); break;
        case PFN_ADD_U8:        slice_add_u8(d, w); break;
        case PFN_UP2X_LIN_ADD:  slice_up2x_lin_add(d, w, arg); break;
        case PFN_HEAD_CONVEX:   slice_head_convex(d, w); break;
        case PFN_WC3_WC6:       slice_wc3_wc6(d, w); break;
        case PFN_CONVEX_BLEND:  slice_convex_blend(d, w); break;
        case PFN_STORE_DDR:     slice_store_ddr(d, w); break;
        default: break;
    }
}

/* -------------------------------------------------------------------------
 * Linked Entry Point (offset 0 of zipdepth_i8_link.bin)
 * ------------------------------------------------------------------------- */

static fnpu_u32 zd_dispatch(const fnpu_context *c) {
    if (c->magic != FNPU_MAGIC || c->abi != FNPU_ABI || c->opcode != I8_OPCODE ||
        c->flags != (FNPU_FLAG_HMX | FNPU_FLAG_DIRECT) ||
        c->input_bytes < 64u || c->output_bytes < 1024u)
        return FNPU_BAD_ARGUMENT;

    const volatile fnpu_u32 *in = (const volatile fnpu_u32 *)fnpu_input(c);
    volatile fnpu_u32 *meta = (volatile fnpu_u32 *)fnpu_output(c);
    if (in[0] != I8_MAGIC) return FNPU_BAD_ARGUMENT;

    fnpu_u32 pc;
    __asm__ volatile("%0 = pc" : "=r"(pc) :: "memory");
    for (fnpu_u32 i = 0; i < 256u; i++) meta[i] = 0u;
    meta[1] = pc;

    const fnpu_u32 t0 = zd_ticks();
    const fnpu_u32 mode = in[8];
    zd_pool_open();

    /* Mode 1: Admin upload chunk DDR -> VTCM resident blob */
    if (mode == 1u) {
        const fnpu_u32 src = in[1], dst = in[2], vecs = in[3], commit = in[9];
        const fnpu_u32 bytes = vecs * 128u;
        if (!zd_in_range(src, bytes, ZD_WIN_LO, ZD_WIN_HI) ||
            !zd_in_range(dst, bytes, ZD_BLOB_LO, ZD_BLOB_HI)) {
            meta[0] = ZD_STATUS_BAD;
            zd_pool_close();
            return FNPU_OK;
        }
        ZD_PARGS[0] = dst; ZD_PARGS[1] = src; ZD_PARGS[2] = vecs;
        zd_pool_run(PFN_COPY, 0u);
        if (commit) {
            volatile fnpu_u32 *tag = (volatile fnpu_u32 *)ZD_BLOB_TAG_ADDR;
            for (fnpu_u32 i = 0; i < 4u; i++) tag[i] = in[4u + i];
            __asm__ volatile("barrier" ::: "memory");
            *ZD_BLOB_FLAG = 0u;
            __asm__ volatile("barrier" ::: "memory");
        }
        meta[0] = ZD_STATUS_OK; meta[2] = vecs; meta[3] = zd_ticks() - t0;
        zd_pool_close();
        return FNPU_OK;
    }

    /* Mode 0: Normal graph execution */
    if (*ZD_BLOB_FLAG != 0u) {
        meta[0] = ZD_STATUS_RELOAD; meta[3] = zd_ticks() - t0;
        zd_pool_close();
        return FNPU_OK;
    }
    const volatile fnpu_u32 *tag = (const volatile fnpu_u32 *)ZD_BLOB_TAG_ADDR;
    for (fnpu_u32 i = 0; i < 4u; i++) {
        if (tag[i] != in[4u + i]) {
            meta[0] = ZD_STATUS_RELOAD; meta[3] = zd_ticks() - t0;
            zd_pool_close();
            return FNPU_OK;
        }
    }

    const fnpu_u32 table_addr = in[1], first_op = in[2], end_op = in[3];
    if (first_op > end_op || end_op > 96u || !zd_in_range(table_addr, end_op * 64u, ZD_WIN_LO, ZD_WIN_HI)) {
        meta[0] = ZD_STATUS_BAD;
        zd_pool_close();
        return FNPU_OK;
    }

    const i8_desc *table = (const i8_desc *)table_addr;
    fnpu_u32 op = first_op;
#pragma clang loop unroll(disable)
    for (; op < end_op; op++) {
        volatile fnpu_u32 *dc = (volatile fnpu_u32 *)ZD_DESC_VTCM;
        const volatile fnpu_u32 *ds = (const volatile fnpu_u32 *)&table[op];
        for (fnpu_u32 w = 0; w < 16u; w++) dc[w] = ds[w];
        __asm__ volatile("barrier" ::: "memory");
        const i8_desc *d = (const i8_desc *)ZD_DESC_VTCM;

        switch (d->kind) {
            case I8_OP_STEM_RGB:
            case I8_OP_CONV3X3_S1:
            case I8_OP_CONV3X3_S2:
            case I8_OP_CONV1X1:
                zd_run_i8_conv(d);
                break;
            case I8_OP_COPY:
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->in_addr; ZD_PARGS[2] = d->h_in;
                zd_pool_run(PFN_COPY, 0u);
                break;
            case I8_OP_STAGE2_DW_CA:
                ZD_PARGS[0] = d->scr_addr; ZD_PARGS[1] = d->w_addr; ZD_PARGS[2] = 127u;
                zd_pool_run(PFN_COPY, 0u);
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->no_out; ZD_PARGS[2] = d->h_out; ZD_PARGS[3] = d->w_out;
                ZD_PARGS[4] = (d->flags >> 8) & 0xFFu;
                zd_pool_run(PFN_FILL_HALO, 0u);
                zd_pool_run(PFN_STAGE2_DW_CA, 0u);
                break;
            case I8_OP_STAGE3_SE_CTX: {
                ZD_PARGS[0] = d->scr_addr; ZD_PARGS[1] = d->w_addr; ZD_PARGS[2] = 441u;
                zd_pool_run(PFN_COPY, 0u);
                zd_pool_run(PFN_SE_GAP, 0u);
                ZD_PARGS[0] = 0u; zd_pool_run(PFN_SE_MLP1, 0u);
                ZD_PARGS[0] = 1u; zd_pool_run(PFN_SE_MLP1, 0u);
                ZD_PARGS[0] = 0u; zd_pool_run(PFN_SE_MLP2, 0u);
                ZD_PARGS[0] = 1u; zd_pool_run(PFN_SE_MLP2, 0u);
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->no_out; ZD_PARGS[2] = d->h_out; ZD_PARGS[3] = d->w_out;
                ZD_PARGS[4] = (d->flags >> 8) & 0xFFu;
                zd_pool_run(PFN_FILL_HALO, 0u);
                zd_pool_run(PFN_SE_APPLY, 0u);
                break;
            }
            case I8_OP_SPP_POOL:
                zd_run_spp_pool_i8(d);
                break;
            case I8_OP_AVGPOOL2X2:
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->no_out; ZD_PARGS[2] = d->h_out; ZD_PARGS[3] = d->w_out;
                ZD_PARGS[4] = (d->flags >> 8) & 0xFFu;
                zd_pool_run(PFN_FILL_HALO, 0u);
                zd_pool_run(PFN_AVGPOOL2X2, 0u);
                break;
            case I8_OP_UP2X_NEAR_ADD:
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->no_out; ZD_PARGS[2] = d->h_out; ZD_PARGS[3] = d->w_out;
                ZD_PARGS[4] = (d->flags >> 8) & 0xFFu;
                zd_pool_run(PFN_FILL_HALO, 0u);
                zd_copy_u8((void *)ZD_VTCM_TMP, (const void *)d->w_addr, 1u);
                zd_prep_q8((const float *)ZD_VTCM_TMP);
                zd_pool_run(PFN_UP2X_NEAR_ADD, 0u);
                break;
            case I8_OP_ADD_U8:
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->no_out; ZD_PARGS[2] = d->h_out; ZD_PARGS[3] = d->w_out;
                ZD_PARGS[4] = (d->flags >> 8) & 0xFFu;
                zd_pool_run(PFN_FILL_HALO, 0u);
                zd_copy_u8((void *)ZD_VTCM_TMP, (const void *)d->w_addr, 1u);
                zd_prep_q8((const float *)ZD_VTCM_TMP);
                zd_pool_run(PFN_ADD_U8, 0u);
                break;
            case I8_OP_UP2X_LIN_ADD_RELU:
                /* ALWAYS zero-fill halo (even when out_addr == res_addr, since res_addr had non-zero zp!) */
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->no_out; ZD_PARGS[2] = d->h_out; ZD_PARGS[3] = d->w_out;
                ZD_PARGS[4] = 0u;
                zd_pool_run(PFN_FILL_HALO, 0u);
                zd_copy_u8((void *)ZD_VTCM_TMP, (const void *)d->w_addr, 1u);
                if (d->scr_addr != 0u) {
                    /* Stream res_addr from DDR in 36-row 8-way pipelined chunks into VTCM scratch! */
                    const fnpu_u32 out_rv = (d->w_out >> 2) + 1u;
                    for (fnpu_u32 y0 = 0; y0 < d->h_out; y0 += 36u) {
                        const fnpu_u32 ny = (d->h_out - y0 < 36u) ? (d->h_out - y0) : 36u;
                        ZD_PARGS[0] = d->scr_addr;
                        ZD_PARGS[1] = d->res_addr + (y0 + 2u) * out_rv * 128u;
                        ZD_PARGS[2] = ny * out_rv;
                        zd_pool_run(PFN_COPY, 0u);
                        zd_prep_q8((const float *)ZD_VTCM_TMP);
                        ZD_PARGS[3] = y0; ZD_PARGS[4] = ny;
                        zd_pool_run(PFN_UP2X_LIN_ADD, 1u);
                    }
                } else {
                    zd_prep_q8((const float *)ZD_VTCM_TMP);
                    zd_pool_run(PFN_UP2X_LIN_ADD, 0u);
                }
                break;
            case I8_OP_HEAD_CONVEX: {
                /* 1) Copy 59-vec params (head_w, HMX wc0 tile+bias, wc3_w, wc6) to d->scr_addr (2KiB aligned!) */
                ZD_PARGS[0] = d->scr_addr; ZD_PARGS[1] = d->w_addr; ZD_PARGS[2] = 59u;
                zd_pool_run(PFN_COPY, 0u);
                /* 2) Pure-HVX 3-worker head_half (32->1 3x3) -> d_half (+0x02000) */
                zd_pool_run(PFN_HEAD_CONVEX, 0u);
                /* 3) In-place INT8 HMX wc0 (32->16 1x1 + ReLU) directly over dh in VTCM! (~0.16 ms!) */
                const fnpu_u32 h2 = d->h_in, w4 = d->w_in >> 2, rv = w4 + 1u, tpr = w4 >> 4;
                HVX_Vector *dh_v = (HVX_Vector *)d->in_addr;
                HVX_Vector *s_act = (HVX_Vector *)(d->scr_addr + 0x26000u);
                HVX_Vector *s_out = (HVX_Vector *)(d->scr_addr + 0x26800u);
                const void *wc0_b = (const void *)(d->scr_addr + 0x300u);
                const void *wc0_w = (const void *)(d->scr_addr + 0x400u);
                for (fnpu_u32 oy = 0; oy < h2; oy++) {
                    HVX_Vector *row = dh_v + (oy + 2u) * rv + 1u;
                    for (fnpu_u32 tx = 0; tx < tpr; tx++) {
                        HVX_Vector *t = row + (tx << 4);
                        for (fnpu_u32 i = 0; i < 16u; i++) s_act[i] = t[i];
                        zd_i8_clear();
                        zd_i8_load(s_act, wc0_w);
                        zd_i8_store(s_out, wc0_b);
                        for (fnpu_u32 i = 0; i < 16u; i++) t[i] = s_out[i];
                    }
                }
                __asm__ volatile("barrier" ::: "memory");
                /* 4) Pure-HVX 3-worker wc3 (16ch 5x5 DW) + ReLU + wc6 (16->1) -> w_logit (+0x14000) */
                zd_pool_run(PFN_WC3_WC6, 0u);
                /* 5) Pure-HVX 3-worker convex upsample blend -> DDR [H, W] FP16 */
                zd_pool_run(PFN_CONVEX_BLEND, 0u);
                break;
            }
            default:
                meta[0] = ZD_STATUS_BAD; meta[4] = op; meta[5] = d->kind;
                zd_pool_close();
                return FNPU_OK;
        }
        const fnpu_u32 elapsed = zd_ticks() - t0;
        if (op < 128u) meta[16u + op] = elapsed;
        if (elapsed >= ZD_BUDGET_TICKS && (op + 1u) < end_op) {
            op++;
            break;
        }
    }

    meta[0] = ZD_STATUS_OK; meta[2] = op; meta[3] = zd_ticks() - t0;
    zd_pool_close();
    return FNPU_OK;
}

__attribute__((section(".text.rg_entry"))) fnpu_u32 tl_entry(const fnpu_context *c) {
    fnpu_u32 w;
    __asm__ volatile("%0 = htid" : "=r"(w));
    if (w) return (w <= 2u && c->opcode == I8_OPCODE) ? zd_on_vtcm(w, RS_WSTACK_TOP(w)) : 0u;
    return zd_dispatch(c);
}

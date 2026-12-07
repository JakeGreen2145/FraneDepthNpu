/* ZipDepth W8A16 3-worker parallel Hexagon v75 HVX+HMX operator image.
 *
 * Linked at 0xf1ff0000 (executed cached at 0x87ff0000 via framenpu's
 * teacher_link_loader.fjob, 20 KiB reservation 0x1ff0000..0x1ff4f80).
 *
 * Uses all 3 Hexagon hardware threads (htid 0, 1, 2) via teacher_link_loader's
 * RS_MB mailbox at LV(40) = 0x31001400, 8-way unrolled non-volatile DDR bursts,
 * pure-HVX vror tree reductions, barrier-free vmux clamping, and HMX FP16.
 */

#include "framenpu.h"
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

typedef HVX_Vector zd_uv __attribute__((aligned(1)));

#define ZD_MAGIC         0x5A444E50u /* 'ZDNP' */
#define ZD_OPCODE        111u
#define ZD_STATUS_OK     0x5A444F4Bu /* 'ZDOK' */
#define ZD_STATUS_RELOAD 0x52454C44u /* 'RELD' */
#define ZD_STATUS_BAD    0x42414421u /* 'BAD!' */

/* Hardware memory bounds (SM8650 Steam Frame CDSP ABI 9) */
#define ZD_WIN_LO        0xF1A28000u
#define ZD_WIN_HI        0xF1FF0000u
#define ZD_CACHED_DELTA  0x69000000u
#define ZD_CWIN_LO       (ZD_WIN_LO - ZD_CACHED_DELTA) /* 0x88A28000 */
#define ZD_CWIN_HI       (ZD_WIN_HI - ZD_CACHED_DELTA) /* 0x88FF0000 */
#define ZD_VTCM_LO       0x31002000u
#define ZD_VTCM_HI       0x311E0000u
#define ZD_BLOB_TAG_ADDR 0x311E0000u
#define ZD_BLOB_LO       0x311E0800u
#define ZD_BLOB_HI       0x316EEA80u
#define ZD_BLOB_FLAG     ((volatile fnpu_u32 *)0xF0B12014u)

/* Saved 8 KiB VTCM scratch layout (0x31000000..0x31001FFF) — strictly disjoint!
 *   0x31000000..0x31000FFF (4 KiB): ZD_VTCM_TMP (scales/biases, DW3/DW5/CA weights, SE scalars)
 *   0x31001000..0x310013FF (1 KiB): Worker 1 VTCM stack (top = 0x31001400)
 *   0x31001400..0x3100147F (128 B): RS_MB mailbox (LV(40), exact loader contract!)
 *   0x31001480..0x310017FF (896 B): Worker 2 VTCM stack (top = 0x31001800)
 *   0x31001800..0x310018FF (256 B): ZD_HMX_SCALE
 *   0x31001900..0x3100197F (128 B): ZD_FULL_MASK
 *   0x31001980..0x310019FF (128 B): ZD_TAIL_MASK
 *   0x31001A00..0x31001AFF (256 B): ZD_LANE0_MASK, ZD_LAST_MASK
 *   0x31001B00..0x31001B7F (128 B): ZD_DESC_VTCM (current 64B zd_desc + 64B pool args)
 *   0x31001B80..0x31001E7F (768 B): Per-worker scratch vectors (w=0,1,2: 256 B each)
 */
#define ZD_VTCM_TMP      0x31000000u
#define RS_MB            ((volatile fnpu_u32 *)0x31001400u)
#define RS_WSTACK_TOP(w) (0x31001400u + 0x400u * ((w) - 1u))
#define RS_SEQ           (*(const volatile fnpu_u32 *)0xF0A93000u)
#define RS_W0_SAVED      (*(const volatile fnpu_u32 *)0xF0A93424u)
#define RS_W0_DONE       (*(const volatile fnpu_u32 *)0xF0A93400u)
#define RS_POOL_TICKS    192000u /* 10 ms bound per wait */

#define ZD_HMX_SCALE     ((volatile fnpu_u32 *)0x31001800u)
#define ZD_FULL_MASK     ((volatile fnpu_u32 *)0x31001900u)
#define ZD_TAIL_MASK     ((volatile fnpu_u32 *)0x31001980u)
#define ZD_LANE0_MASK    ((volatile fnpu_u32 *)0x31001A00u)
#define ZD_LAST_MASK     ((volatile fnpu_u32 *)0x31001A80u)
#define ZD_DESC_VTCM     0x31001B00u
#define ZD_PARGS         ((volatile fnpu_u32 *)0x31001B40u)
#define ZD_W_SCR(w)      ((volatile fnpu_u32 *)(0x31001B80u + 256u * (w)))

/* RS_MB word indices (matches teacher_link_loader.fjob: 0,1,8,9,10 + 14,15 untouched!) */
enum { MB_OPEN = 0, MB_OPEN2 = 1, MB_JOB = 2, MB_FN = 3, MB_ARG = 4, MB_DONE = 4, MB_EXIT = 8, MB_ACK = 8, MB_FAIL = 11 };

/* Cooperative budget: 28 ms at 19.2 MHz (safely below 40 ms host timeout) */
#define ZD_BUDGET_TICKS  537600u

/* Op kinds (must match zipdepth_plan.py) */
#define ZD_OP_CONV3X3_S1   1u
#define ZD_OP_CONV3X3_S2   2u
#define ZD_OP_CONV1X1      3u
#define ZD_OP_COPY         4u
#define ZD_OP_DW3X3_D12    5u
#define ZD_OP_COORD_ATTN   6u
#define ZD_OP_SE_CTX       7u
#define ZD_OP_SPP_POOL     8u
#define ZD_OP_AVGPOOL2X2   9u
#define ZD_OP_UP2X_NEAR   10u
#define ZD_OP_UP2X_LIN    11u
#define ZD_OP_DW5X5       12u
#define ZD_OP_CONVEX_UP   13u

/* Pool parallel slice IDs */
#define PFN_COPY           1u
#define PFN_ZERO_HALO      2u
#define PFN_UNPACK_W8      3u
#define PFN_GATHER_CONV    4u
#define PFN_POST_CONV      5u
#define PFN_DW3_D12        6u
#define PFN_COORD_ATTN     7u
#define PFN_SE_GAP         8u
#define PFN_SE_APPLY       9u
#define PFN_UP2X_NEAR     10u
#define PFN_UP2X_LIN      11u
#define PFN_DW5X5         12u
#define PFN_CONVEX_UP     13u
#define PFN_CACHE_INV     14u
#define PFN_SE_MLP1       15u
#define PFN_SE_MLP2       16u

#define FLAG_RELU          1u
#define FLAG_HAS_RES       2u
#define FLAG_ROW_CACHE     4u

typedef struct {
    fnpu_u32 kind;
    fnpu_u32 flags;
    fnpu_u32 in_addr;
    fnpu_u32 out_addr;
    fnpu_u32 res_addr;
    fnpu_u32 w_addr;
    fnpu_u32 sb_addr;
    fnpu_u32 scr_addr;
    fnpu_u32 cin;
    fnpu_u32 cout;
    fnpu_u32 h_in;
    fnpu_u32 w_in;
    fnpu_u32 h_out;
    fnpu_u32 w_out;
    fnpu_u32 o_chunk;
    fnpu_u32 j_chunk;
} zd_desc;

/* -------------------------------------------------------------------------
 * Inline HMX FP16 primitives & cycle counter
 * ------------------------------------------------------------------------- */

static inline fnpu_u32 zd_ticks(void) {
    fnpu_u32 t;
    __asm__ volatile("%0 = c30" : "=r"(t) :: "memory");
    return t;
}

static inline __attribute__((always_inline)) void zd_hmx_clear(void) {
    __asm__ volatile(".word 0xa6e0c013" ::: "memory");
}

static inline __attribute__((always_inline)) void zd_hmx_load(const void *a, const void *b) {
    __asm__ volatile(
        "{ r0 = %0 }\n\t{ r2 = %1 }\n\t{ r1 = #2047 }\n\t"
        ".word 0x920041e2\n\t.word 0x9202e1ef"
        :: "r"(a), "r"(b) : "r0", "r1", "r2", "memory");
}

static inline __attribute__((always_inline)) void zd_hmx_store(void *out, const void *scale) {
    __asm__ volatile(
        "{ r0 = %1 }\n\t.word 0x9200c3fe\n\t{ r0 = #2 }\n\t.word 0xa6e0da10\n\t"
        "{ r0 = %0 }\n\t{ r1 = #0 }\n\t.word 0xa6e0c118\n\t{ barrier }"
        :: "r"(out), "r"(scale) : "r0", "r1", "memory");
}

/* -------------------------------------------------------------------------
 * Address validation, 3-way split helper, 8-way pipelined vector copy
 * ------------------------------------------------------------------------- */

static inline int zd_in_range(fnpu_u32 addr, fnpu_u32 bytes, fnpu_u32 lo, fnpu_u32 hi) {
    return addr >= lo && bytes <= hi - lo && addr <= hi - bytes;
}

static inline int zd_rw_ok(fnpu_u32 addr, fnpu_u32 bytes) {
    if ((addr & 127u) || (bytes & 127u)) return 0;
    return zd_in_range(addr, bytes, ZD_VTCM_LO, ZD_VTCM_HI) ||
           zd_in_range(addr, bytes, ZD_WIN_LO, ZD_WIN_HI) ||
           zd_in_range(addr, bytes, ZD_CWIN_LO, ZD_CWIN_HI);
}

static inline int zd_ro_ok(fnpu_u32 addr, fnpu_u32 bytes) {
    if ((addr & 127u) || (bytes & 127u)) return 0;
    return zd_in_range(addr, bytes, ZD_VTCM_LO, ZD_VTCM_HI) ||
           zd_in_range(addr, bytes, ZD_BLOB_LO, ZD_BLOB_HI) ||
           zd_in_range(addr, bytes, ZD_WIN_LO, ZD_WIN_HI) ||
           zd_in_range(addr, bytes, ZD_CWIN_LO, ZD_CWIN_HI);
}

static inline fnpu_u32 zd_w_blocks(fnpu_u32 w) { return (w + 31u) >> 5; }
static inline fnpu_u32 zd_row_pad(fnpu_u32 w) {
    /* Need 1 leading zero vector per row ONLY when trailing masked zeros < 2 words (i.e. w%32 == 0 or 31). */
    fnpu_u32 rem = w & 31u;
    return (rem == 0u || rem == 31u) ? 1u : 0u;
}
static inline fnpu_u32 zd_row_vecs(fnpu_u32 w) { return zd_w_blocks(w) + zd_row_pad(w); }
static inline fnpu_u32 zd_plane_vecs(fnpu_u32 h, fnpu_u32 w) { return (h + 4u) * zd_row_vecs(w) + 1u; }

/* Exact 3-way split of [0, n) for worker w in {0, 1, 2} without integer division! */
static inline void zd_split3(fnpu_u32 n, fnpu_u32 w, fnpu_u32 *s, fnpu_u32 *e) {
    /* n / 3 via exact multiply-shift for n < 2^20: (n * 0x555556) >> 24 */
    fnpu_u32 q = (fnpu_u32)(((unsigned long long)n * 0xAAAAAAABull) >> 33);
    fnpu_u32 r = n - 3u * q;
    fnpu_u32 c0 = q + (r > 0u ? 1u : 0u);
    fnpu_u32 c1 = q + (r > 1u ? 1u : 0u);
    if (w == 0u) { *s = 0u; *e = c0; }
    else if (w == 1u) { *s = c0; *e = c0 + c1; }
    else { *s = c0 + c1; *e = n; }
}

/* 8-way pipelined non-volatile vector copy (saturates LPDDR5X read/write queues!) */
static __attribute__((noinline)) void zd_copy_u8(void *dst, const void *src, fnpu_u32 count) {
    HVX_Vector *d = (HVX_Vector *)dst;
    const HVX_Vector *s = (const HVX_Vector *)src;
    fnpu_u32 i = 0;
#pragma clang loop unroll(disable)
    for (; i + 8u <= count; i += 8u) {
        HVX_Vector v0 = s[i + 0u], v1 = s[i + 1u], v2 = s[i + 2u], v3 = s[i + 3u];
        HVX_Vector v4 = s[i + 4u], v5 = s[i + 5u], v6 = s[i + 6u], v7 = s[i + 7u];
        d[i + 0u] = v0; d[i + 1u] = v1; d[i + 2u] = v2; d[i + 3u] = v3;
        d[i + 4u] = v4; d[i + 5u] = v5; d[i + 6u] = v6; d[i + 7u] = v7;
    }
#pragma clang loop unroll(disable)
    for (; i < count; i++) d[i] = s[i];
}

static __attribute__((noinline)) void zd_init_masks(fnpu_u32 w) {
    const fnpu_u32 rem = w & 31u;
    *(volatile HVX_Vector *)ZD_FULL_MASK = Q6_V_vsplat_R(0xFFFFFFFFu);
    if (!rem) {
        *(volatile HVX_Vector *)ZD_TAIL_MASK = Q6_V_vsplat_R(0xFFFFFFFFu);
    } else {
        for (fnpu_u32 i = 0; i < 32u; i++) ZD_TAIL_MASK[i] = i < rem ? 0xFFFFFFFFu : 0u;
    }
    __asm__ volatile("barrier" ::: "memory");
}

static __attribute__((noinline)) void zd_init_clamp_masks(fnpu_u32 wi) {
    const fnpu_u32 last_lane = (wi - 1u) & 31u;
    for (fnpu_u32 i = 0; i < 32u; i++) {
        ZD_LANE0_MASK[i] = (i == 0u) ? 0xFFFFFFFFu : 0u;
        ZD_LAST_MASK[i] = (i == last_lane) ? 0xFFFFFFFFu : 0u;
    }
    __asm__ volatile("barrier" ::: "memory");
}

/* -------------------------------------------------------------------------
 * IEEE FP16 <-> FP32 scalar helpers & HVX sigmoid / vror tree reduction
 * ------------------------------------------------------------------------- */

static inline float fp16_to_fp32(fnpu_u16 h) {
    fnpu_u32 s = ((fnpu_u32)h & 0x8000u) << 16;
    fnpu_u32 e = (h >> 10) & 0x1Fu;
    fnpu_u32 m = h & 0x03FFu;
    fnpu_u32 bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            e = 127u - 14u;
            while (!(m & 0x0400u)) { m <<= 1; e--; }
            m &= 0x03FFu;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    union { fnpu_u32 u; float f; } u = { bits };
    return u.f;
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
        fnpu_u32 shift = (fnpu_u32)(14 - e);
        fnpu_u32 round = (m >> (shift - 1u)) & 1u;
        return (fnpu_u16)(s | ((m >> shift) + round));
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

static __attribute__((noinline)) float zd_sigmoidf(float x) {
    if (x > 16.0f) return 1.0f;
    if (x < -16.0f) return 0.0f;
    float z = -x * 1.4426950408889634f;
    int k = (int)z;
    if (z < (float)k) k--;
    float f = z - (float)k;
    float p = 1.0f + f * (0.69314718f + f * (0.24022651f + f * (0.05550411f + f * 0.00961813f)));
    if (k < -126) return 1.0f;
    if (k > 127) return 0.0f;
    union { int i; float f; } scale = { (k + 127) << 23 };
    return zd_recipf(1.0f + p * scale.f);
}

/* Sum all 32 channel-pair words in v across lanes -> every lane holds (sum_ch0, sum_ch1)! */
static inline HVX_Vector zd_hvx_sum32_hf(HVX_Vector v) {
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 64)));
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 32)));
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 16)));
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 8)));
    v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, Q6_V_vror_VR(v, 4)));
    return v;
}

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
        if (zd_ticks() - t0 > RS_POOL_TICKS) {
            RS_MB[MB_FAIL] = 1u;
            return 0u;
        }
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
 * Parallel Slice Implementations (called concurrently on w = 0, 1, 2!)
 * ------------------------------------------------------------------------- */

static __attribute__((noinline)) void slice_copy(fnpu_u32 w) {
    const fnpu_u32 dst = ZD_PARGS[0], src = ZD_PARGS[1], count = ZD_PARGS[2];
    fnpu_u32 s, e;
    zd_split3(count, w, &s, &e);
    if (s < e) zd_copy_u8((HVX_Vector *)dst + s, (const HVX_Vector *)src + s, e - s);
}

static __attribute__((noinline)) void slice_zero_halo(fnpu_u32 w) {
    const fnpu_u32 base_addr = ZD_PARGS[0], cp = ZD_PARGS[1], h = ZD_PARGS[2], ww = ZD_PARGS[3];
    fnpu_u32 p0, p1;
    zd_split3(cp, w, &p0, &p1);
    HVX_Vector *base = (HVX_Vector *)base_addr;
    const fnpu_u32 rv = zd_row_vecs(ww);
    const fnpu_u32 rp = zd_row_pad(ww);
    const fnpu_u32 pv = zd_plane_vecs(h, ww);
    const HVX_Vector z = Q6_V_vzero();
#pragma clang loop unroll(disable)
    for (fnpu_u32 p = p0; p < p1; p++) {
        HVX_Vector *pl = base + p * pv;
        for (fnpu_u32 i = 0; i < 2u * rv; i++) pl[i] = z;
        if (rp) {
            for (fnpu_u32 y = 0; y < h; y++) pl[(y + 2u) * rv] = z;
        }
        for (fnpu_u32 i = (h + 2u) * rv; i < pv; i++) pl[i] = z;
    }
}

static __attribute__((noinline)) void slice_unpack_w8(fnpu_u32 w) {
    HVX_Vector *a_dst = (HVX_Vector *)ZD_PARGS[0];
    const HVX_Vector *w_src = (const HVX_Vector *)ZD_PARGS[1];
    const fnpu_u32 tiles = ZD_PARGS[2];
    fnpu_u32 t0, t1;
    zd_split3(tiles, w, &t0, &t1);
    const HVX_Vector inv128 = Q6_V_vsplat_R(0x20002000u);
#pragma clang loop unroll(disable)
    for (fnpu_u32 t = t0; t < t1; t++) {
        const HVX_Vector *ws = w_src + t * 8u;
        HVX_Vector *ad = a_dst + t * 16u;
#pragma clang loop unroll(disable)
        for (fnpu_u32 v = 0; v < 8u; v++) {
            HVX_VectorPair p = Q6_Wh_vunpack_Vb(ws[v]);
            HVX_Vector lo = Q6_Vhf_equals_Vh(Q6_V_lo_W(p));
            HVX_Vector hi = Q6_Vhf_equals_Vh(Q6_V_hi_W(p));
            ad[2u * v]      = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(lo, inv128));
            ad[2u * v + 1u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hi, inv128));
        }
    }
}

static __attribute__((noinline)) void zd_gather_3x3_s1(
    HVX_Vector *b_dst, const HVX_Vector *in_base, fnpu_u32 cpi, fnpu_u32 nk,
    fnpu_u32 in_pv, fnpu_u32 in_rv, fnpu_u32 in_rp, fnpu_u32 y, fnpu_u32 bx) {
    const HVX_Vector *center = in_base + (y + 2u) * in_rv + in_rp + bx;
    fnpu_u32 row = 0;
#pragma clang loop unroll(disable)
    for (fnpu_u32 t = 0; t < 9u; t++) {
        const int dy = (int)(t / 3u) - 1;
        const int dx = (int)(t % 3u) - 1;
        const char *s = (const char *)(center + dy * (int)in_rv) + 4 * dx;
#pragma clang loop unroll(disable)
        for (fnpu_u32 p = 0; p < cpi; p++, row++) {
            b_dst[row] = *(const zd_uv *)(s + 128u * in_pv * p);
        }
    }
    const HVX_Vector z = Q6_V_vzero();
#pragma clang loop unroll(disable)
    for (; row < nk * 16u; row++) b_dst[row] = z;
}

static __attribute__((noinline)) void zd_gather_3x3_s1_rc(
    HVX_Vector *b_dst, const HVX_Vector *r0, const HVX_Vector *r1, const HVX_Vector *r2,
    fnpu_u32 cpi, fnpu_u32 nk, fnpu_u32 slot_v, fnpu_u32 in_rp, fnpu_u32 bx) {
    const HVX_Vector *rows[3] = { r0 + 1u + in_rp + bx, r1 + 1u + in_rp + bx, r2 + 1u + in_rp + bx };
    fnpu_u32 row = 0;
#pragma clang loop unroll(disable)
    for (fnpu_u32 dy = 0; dy < 3u; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            const char *s = (const char *)rows[dy] + 4 * dx;
#pragma clang loop unroll(disable)
            for (fnpu_u32 p = 0; p < cpi; p++, row++) {
                b_dst[row] = *(const zd_uv *)(s + 128u * slot_v * p);
            }
        }
    }
    const HVX_Vector z = Q6_V_vzero();
#pragma clang loop unroll(disable)
    for (; row < nk * 16u; row++) b_dst[row] = z;
}

static __attribute__((noinline)) void zd_gather_3x3_s2_rc(
    HVX_Vector *b_dst, const HVX_Vector *r0, const HVX_Vector *r1, const HVX_Vector *r2,
    fnpu_u32 cpi, fnpu_u32 nk, fnpu_u32 slot_v, fnpu_u32 in_rp, fnpu_u32 bx) {
    const HVX_Vector *rows[3] = { r0 + 1u + in_rp + 2u * bx, r1 + 1u + in_rp + 2u * bx, r2 + 1u + in_rp + 2u * bx };
#pragma clang loop unroll(disable)
    for (fnpu_u32 dy = 0; dy < 3u; dy++) {
        const char *rptr = (const char *)rows[dy];
        HVX_Vector *dst0 = b_dst + (dy * 3u + 0u) * cpi;
        HVX_Vector *dst1 = b_dst + (dy * 3u + 1u) * cpi;
        HVX_Vector *dst2 = b_dst + (dy * 3u + 2u) * cpi;
#pragma clang loop unroll(disable)
        for (fnpu_u32 p = 0; p < cpi; p++) {
            const char *pp = rptr + 128u * slot_v * p;
            HVX_VectorPair e = Q6_W_vdeal_VVR(*(const zd_uv *)(pp - 4 + 128), *(const zd_uv *)(pp - 4), -4);
            HVX_VectorPair f = Q6_W_vdeal_VVR(*(const zd_uv *)(pp + 4 + 128), *(const zd_uv *)(pp + 4), -4);
            dst0[p] = Q6_V_lo_W(e);
            dst1[p] = Q6_V_hi_W(e);
            dst2[p] = Q6_V_lo_W(f);
        }
    }
    const HVX_Vector z = Q6_V_vzero();
#pragma clang loop unroll(disable)
    for (fnpu_u32 row = 9u * cpi; row < nk * 16u; row++) b_dst[row] = z;
}

static __attribute__((noinline)) void zd_gather_3x3_s2(
    HVX_Vector *b_dst, const HVX_Vector *in_base, fnpu_u32 cpi, fnpu_u32 nk,
    fnpu_u32 in_pv, fnpu_u32 in_rv, fnpu_u32 in_rp, fnpu_u32 oy, fnpu_u32 bx) {
    const HVX_Vector *row_base = in_base + (2u * oy + 1u) * in_rv + in_rp + 2u * bx;
#pragma clang loop unroll(disable)
    for (fnpu_u32 dy = 0; dy < 3u; dy++) {
        const char *rptr = (const char *)(row_base + dy * in_rv);
        HVX_Vector *dst0 = b_dst + (dy * 3u + 0u) * cpi;
        HVX_Vector *dst1 = b_dst + (dy * 3u + 1u) * cpi;
        HVX_Vector *dst2 = b_dst + (dy * 3u + 2u) * cpi;
#pragma clang loop unroll(disable)
        for (fnpu_u32 p = 0; p < cpi; p++) {
            const char *pp = rptr + 128u * in_pv * p;
            HVX_VectorPair e = Q6_W_vdeal_VVR(*(const zd_uv *)(pp - 4 + 128), *(const zd_uv *)(pp - 4), -4);
            HVX_VectorPair f = Q6_W_vdeal_VVR(*(const zd_uv *)(pp + 4 + 128), *(const zd_uv *)(pp + 4), -4);
            dst0[p] = Q6_V_lo_W(e);
            dst1[p] = Q6_V_hi_W(e);
            dst2[p] = Q6_V_lo_W(f);
        }
    }
    const HVX_Vector z = Q6_V_vzero();
#pragma clang loop unroll(disable)
    for (fnpu_u32 row = 9u * cpi; row < nk * 16u; row++) b_dst[row] = z;
}

static __attribute__((noinline)) void zd_load_row_ddr(
    HVX_Vector *dst, const HVX_Vector *in_base, fnpu_u32 cpi, fnpu_u32 in_pv,
    fnpu_u32 in_rv, fnpu_u32 slot_v, fnpu_u32 pad_y) {
    const HVX_Vector z = Q6_V_vzero();
#pragma clang loop unroll(disable)
    for (fnpu_u32 p = 0; p < cpi; p++) {
        const HVX_Vector *src = in_base + p * in_pv + pad_y * in_rv;
        HVX_Vector *dp = dst + p * slot_v;
        dp[0] = z; /* guaranteed left zero guard vector even when in_rp == 0! */
        HVX_Vector *d1 = dp + 1u;
        fnpu_u32 k = 0;
        for (; k + 4u <= in_rv; k += 4u) {
            HVX_Vector v0 = src[k], v1 = src[k + 1u], v2 = src[k + 2u], v3 = src[k + 3u];
            d1[k] = v0; d1[k + 1u] = v1; d1[k + 2u] = v2; d1[k + 3u] = v3;
        }
        for (; k < in_rv; k++) d1[k] = src[k];
        d1[in_rv] = z;
    }
}

/* Parallel gather slice for CONV1X1 / CONV3X3_S1 / CONV3X3_S2 (non-rc) across 3 workers! */
static __attribute__((noinline)) void slice_gather_conv(const zd_desc *d, fnpu_u32 w) {
    const fnpu_u32 cpi = d->cin >> 1;
    const fnpu_u32 nk = ZD_PARGS[0];
    HVX_Vector *scr_b = (HVX_Vector *)ZD_PARGS[1];
    const fnpu_u32 cur_y = ZD_PARGS[2], cur_bx = ZD_PARGS[3], g = ZD_PARGS[4];
    const fnpu_u32 in_rv = zd_row_vecs(d->w_in);
    const fnpu_u32 in_rp = zd_row_pad(d->w_in);
    const fnpu_u32 in_pv = zd_plane_vecs(d->h_in, d->w_in);
    const fnpu_u32 out_wb = zd_w_blocks(d->w_out);
    const HVX_Vector *in_base = (const HVX_Vector *)d->in_addr;
    const fnpu_u32 b_stride = nk * 16u;

    if (d->kind == ZD_OP_CONV1X1) {
        /* Split channel pairs p across 3 workers — each worker streams sequential DDR blocks! */
        fnpu_u32 p0, p1;
        zd_split3(cpi, w, &p0, &p1);
#pragma clang loop unroll(disable)
        for (fnpu_u32 p = p0; p < p1; p++) {
            const HVX_Vector *pl = in_base + p * in_pv;
            fnpu_u32 y = cur_y, bx = cur_bx;
            HVX_Vector *dst = scr_b + p;
#pragma clang loop unroll(disable)
            for (fnpu_u32 jj = 0; jj < g; jj++, dst += b_stride) {
                *dst = pl[(y + 2u) * in_rv + in_rp + bx];
                if (++bx == out_wb) { bx = 0; y++; }
            }
        }
        if (cpi < b_stride && w == 0u) {
            const HVX_Vector z = Q6_V_vzero();
#pragma clang loop unroll(disable)
            for (fnpu_u32 jj = 0; jj < g; jj++) {
                HVX_Vector *bt = scr_b + jj * b_stride;
                for (fnpu_u32 p = cpi; p < b_stride; p++) bt[p] = z;
            }
        }
    } else {
        /* Split spatial blocks jj = 0..g-1 across 3 workers! */
        fnpu_u32 j_s, j_e;
        zd_split3(g, w, &j_s, &j_e);
        fnpu_u32 y = cur_y, bx = cur_bx;
        for (fnpu_u32 k = 0; k < j_s; k++) {
            if (++bx == out_wb) { bx = 0; y++; }
        }
#pragma clang loop unroll(disable)
        for (fnpu_u32 jj = j_s; jj < j_e; jj++) {
            HVX_Vector *bt = scr_b + jj * b_stride;
            if (d->kind == ZD_OP_CONV3X3_S1)
                zd_gather_3x3_s1(bt, in_base, cpi, nk, in_pv, in_rv, in_rp, y, bx);
            else
                zd_gather_3x3_s2(bt, in_base, cpi, nk, in_pv, in_rv, in_rp, y, bx);
            if (++bx == out_wb) { bx = 0; y++; }
        }
    }
}

/* Parallel post slice: splits output channel pairs [0..tot_pairs) across 3 workers! */
static __attribute__((noinline)) void slice_post_conv(const zd_desc *d, fnpu_u32 w) {
    const HVX_Vector *scr_out = (const HVX_Vector *)ZD_PARGS[0];
    const fnpu_u32 o0 = ZD_PARGS[1], oc = ZD_PARGS[2];
    const fnpu_u32 cur_y = ZD_PARGS[3], cur_bx = ZD_PARGS[4], g = ZD_PARGS[5];
    const fnpu_u32 cpo = d->cout >> 1;
    const fnpu_u32 no = (cpo + 15u) >> 4;
    const fnpu_u32 out_wb = zd_w_blocks(d->w_out);
    const fnpu_u32 out_rp = zd_row_pad(d->w_out);
    const fnpu_u32 out_rv = out_wb + out_rp;
    const fnpu_u32 out_pv = zd_plane_vecs(d->h_out, d->w_out);
    HVX_Vector *out_base = (HVX_Vector *)d->out_addr;
    const HVX_Vector *res_base = (const HVX_Vector *)d->res_addr;
    const fnpu_u32 *scales = (const fnpu_u32 *)ZD_VTCM_TMP;
    const fnpu_u32 *biases = scales + no * 16u;

    fnpu_u32 p_base = 16u * o0;
    fnpu_u32 p_cnt = cpo - p_base;
    if (p_cnt > 16u * oc) p_cnt = 16u * oc;

    fnpu_u32 i0, i1;
    zd_split3(p_cnt, w, &i0, &i1);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector full_mask = *(const volatile HVX_Vector *)ZD_FULL_MASK;
    const HVX_Vector tail_mask = *(const volatile HVX_Vector *)ZD_TAIL_MASK;
    const int do_relu = (d->flags & FLAG_RELU) != 0;
    const int has_res = (d->flags & FLAG_HAS_RES) != 0;
    const fnpu_u32 o_stride = oc * 16u;

#pragma clang loop unroll(disable)
    for (fnpu_u32 idx_p = i0; idx_p < i1; idx_p++) {
        const fnpu_u32 gp = p_base + idx_p;
        HVX_Vector *opl = out_base + gp * out_pv;
        const HVX_Vector *rpl = has_res ? (res_base + gp * out_pv) : 0;
        const HVX_Vector s = Q6_V_vsplat_R(scales[gp]);
        const HVX_Vector b = Q6_V_vsplat_R(biases[gp]);
        const HVX_Vector *ot = scr_out + idx_p;
        fnpu_u32 y = cur_y, bx = cur_bx;
#pragma clang loop unroll(disable)
        for (fnpu_u32 jj = 0; jj < g; jj++, ot += o_stride) {
            const fnpu_u32 idx = (y + 2u) * out_rv + out_rp + bx;
            HVX_Vector v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(*ot, s), b));
            if (rpl) v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, rpl[idx]));
            if (do_relu) v = Q6_Vhf_vmax_VhfVhf(v, zero);
            const HVX_Vector mask = (bx + 1u == out_wb) ? tail_mask : full_mask;
            opl[idx] = Q6_V_vand_VV(v, mask);
            if (++bx == out_wb) { bx = 0; y++; }
        }
    }
}

static __attribute__((noinline)) void zd_run_conv(const zd_desc *d) {
    const fnpu_u32 cpi = d->cin >> 1;
    const fnpu_u32 cpo = d->cout >> 1;
    const fnpu_u32 no = (cpo + 15u) >> 4;
    const fnpu_u32 K = (d->kind == ZD_OP_CONV1X1) ? d->cin : (9u * d->cin);
    const fnpu_u32 nk = (K + 31u) >> 5;
    const fnpu_u32 in_rv = zd_row_vecs(d->w_in);
    const fnpu_u32 in_rp = zd_row_pad(d->w_in);
    const fnpu_u32 in_pv = zd_plane_vecs(d->h_in, d->w_in);
    const fnpu_u32 out_wb = zd_w_blocks(d->w_out);
    const fnpu_u32 nj = d->h_out * out_wb;
    const fnpu_u32 oc_max = d->o_chunk;
    const fnpu_u32 jc_max = d->j_chunk;

    const HVX_Vector *in_base = (const HVX_Vector *)d->in_addr;
    const HVX_Vector *w_base = (const HVX_Vector *)d->w_addr;
    /* Copy scales + biases (<= 1536 B) into ZD_VTCM_TMP */
    zd_copy_u8((void *)ZD_VTCM_TMP, (const void *)d->sb_addr, no);

    HVX_Vector *scr_a = (HVX_Vector *)d->scr_addr;
    HVX_Vector *scr_b = scr_a + oc_max * nk * 16u;
    HVX_Vector *scr_out = scr_b + jc_max * nk * 16u;

    /* Skip zero_halo when overwriting in-place (out_addr == res_addr OR out_addr == in_addr)! */
    if (d->out_addr != d->res_addr && d->out_addr != d->in_addr) {
        ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = cpo; ZD_PARGS[2] = d->h_out; ZD_PARGS[3] = d->w_out;
        zd_pool_run(PFN_ZERO_HALO, 0u);
    }
    zd_init_masks(d->w_out);
    const int all_w_fit = (oc_max >= no);

    if (all_w_fit) {
        ZD_PARGS[0] = (fnpu_u32)scr_a; ZD_PARGS[1] = (fnpu_u32)w_base; ZD_PARGS[2] = no * nk;
        zd_pool_run(PFN_UNPACK_W8, 0u);
    }

    const int use_rc = (d->kind != ZD_OP_CONV1X1) && ((d->flags & FLAG_ROW_CACHE) != 0);
    const fnpu_u32 rc_slot_v = in_rv + 2u; /* leading zero guard + in_rv + trailing zero guard */
    const fnpu_u32 rc_row_vecs = cpi * rc_slot_v;
    HVX_Vector *rc_base = scr_out + jc_max * oc_max * 16u;
    fnpu_u32 rc_loaded_y = 0xFFFFFFFFu;
    if (use_rc && d->kind == ZD_OP_CONV3X3_S1) {
        zd_load_row_ddr(rc_base + 1u * rc_row_vecs, in_base, cpi, in_pv, in_rv, rc_slot_v, 1u);
        zd_load_row_ddr(rc_base + 2u * rc_row_vecs, in_base, cpi, in_pv, in_rv, rc_slot_v, 2u);
    }

    fnpu_u32 cur_y = 0, cur_bx = 0;
#pragma clang loop unroll(disable)
    for (fnpu_u32 j0 = 0; j0 < nj; j0 += jc_max) {
        const fnpu_u32 g = (nj - j0 < jc_max) ? (nj - j0) : jc_max;
        fnpu_u32 gy = cur_y, gbx = cur_bx;
        if (!use_rc) {
            /* Parallel 3-worker gather! */
            ZD_PARGS[0] = nk; ZD_PARGS[1] = (fnpu_u32)scr_b;
            ZD_PARGS[2] = cur_y; ZD_PARGS[3] = cur_bx; ZD_PARGS[4] = g;
            zd_pool_run(PFN_GATHER_CONV, 0u);
            for (fnpu_u32 jj = 0; jj < g; jj++) {
                if (++gbx == out_wb) { gbx = 0; gy++; }
            }
        } else {
#pragma clang loop unroll(disable)
            for (fnpu_u32 jj = 0; jj < g; jj++) {
                HVX_Vector *bt = scr_b + jj * nk * 16u;
                if (d->kind == ZD_OP_CONV3X3_S1) {
                    if (rc_loaded_y != gy) {
                        fnpu_u32 snew = gy + 3u; while (snew >= 3u) snew -= 3u;
                        zd_load_row_ddr(rc_base + snew * rc_row_vecs, in_base, cpi, in_pv, in_rv, rc_slot_v, gy + 3u);
                        rc_loaded_y = gy;
                    }
                    fnpu_u32 s0 = gy + 1u; while (s0 >= 3u) s0 -= 3u;
                    fnpu_u32 s1 = (s0 + 1u >= 3u) ? (s0 - 2u) : (s0 + 1u);
                    fnpu_u32 s2 = (s1 + 1u >= 3u) ? (s1 - 2u) : (s1 + 1u);
                    zd_gather_3x3_s1_rc(bt, rc_base + s0 * rc_row_vecs, rc_base + s1 * rc_row_vecs,
                                        rc_base + s2 * rc_row_vecs, cpi, nk, rc_slot_v, in_rp, gbx);
                } else {
                    if (rc_loaded_y != gy) {
                        fnpu_u32 base_r = 2u * gy + 1u;
                        fnpu_u32 s1 = base_r; while (s1 >= 3u) s1 -= 3u;
                        fnpu_u32 s2 = (s1 + 1u >= 3u) ? (s1 - 2u) : (s1 + 1u);
                        fnpu_u32 s3 = (s2 + 1u >= 3u) ? (s2 - 2u) : (s2 + 1u);
                        if (gy == 0u) zd_load_row_ddr(rc_base + s1 * rc_row_vecs, in_base, cpi, in_pv, in_rv, rc_slot_v, base_r);
                        zd_load_row_ddr(rc_base + s2 * rc_row_vecs, in_base, cpi, in_pv, in_rv, rc_slot_v, base_r + 1u);
                        zd_load_row_ddr(rc_base + s3 * rc_row_vecs, in_base, cpi, in_pv, in_rv, rc_slot_v, base_r + 2u);
                        rc_loaded_y = gy;
                    }
                    fnpu_u32 s0 = 2u * gy + 1u; while (s0 >= 3u) s0 -= 3u;
                    fnpu_u32 s1 = (s0 + 1u >= 3u) ? (s0 - 2u) : (s0 + 1u);
                    fnpu_u32 s2 = (s1 + 1u >= 3u) ? (s1 - 2u) : (s1 + 1u);
                    zd_gather_3x3_s2_rc(bt, rc_base + s0 * rc_row_vecs, rc_base + s1 * rc_row_vecs,
                                        rc_base + s2 * rc_row_vecs, cpi, nk, rc_slot_v, in_rp, gbx);
                }
                if (++gbx == out_wb) { gbx = 0; gy++; }
            }
            __asm__ volatile("barrier" ::: "memory");
        }

#pragma clang loop unroll(disable)
        for (fnpu_u32 o0 = 0; o0 < no; o0 += oc_max) {
            const fnpu_u32 oc = (no - o0 < oc_max) ? (no - o0) : oc_max;
            if (!all_w_fit) {
                ZD_PARGS[0] = (fnpu_u32)scr_a;
                ZD_PARGS[1] = (fnpu_u32)(w_base + o0 * nk * 8u);
                ZD_PARGS[2] = oc * nk;
                zd_pool_run(PFN_UNPACK_W8, 0u);
            }
            /* Worker 0 runs all HMX tiles */
#pragma clang loop unroll(disable)
            for (fnpu_u32 jj = 0; jj < g; jj++) {
                const HVX_Vector *bt = scr_b + jj * nk * 16u;
#pragma clang loop unroll(disable)
                for (fnpu_u32 oo = 0; oo < oc; oo++) {
                    const HVX_Vector *at = scr_a + oo * nk * 16u;
                    zd_hmx_clear();
#pragma clang loop unroll(disable)
                    for (fnpu_u32 k = 0; k < nk; k++) {
                        zd_hmx_load(at + k * 16u, bt + k * 16u);
                    }
                    zd_hmx_store(scr_out + (jj * oc + oo) * 16u, (const void *)ZD_HMX_SCALE);
                }
            }
            /* Parallel 3-worker post! */
            ZD_PARGS[0] = (fnpu_u32)scr_out; ZD_PARGS[1] = o0; ZD_PARGS[2] = oc;
            ZD_PARGS[3] = cur_y; ZD_PARGS[4] = cur_bx; ZD_PARGS[5] = g;
            zd_pool_run(PFN_POST_CONV, 0u);
        }
        cur_y = gy;
        cur_bx = gbx;
    }
}

/* -------------------------------------------------------------------------
 * 3-Worker Parallel Auxiliary HVX Operators
 * ------------------------------------------------------------------------- */

/* PFN_DW3_D12: pre-splatted weights per worker in d->scr_addr (18 vecs/worker) */
static __attribute__((noinline)) void slice_dw3_d12(const zd_desc *d, fnpu_u32 w) {
    const fnpu_u32 cp = d->cin >> 1;
    const fnpu_u32 h = d->h_in, ww = d->w_in;
    const fnpu_u32 wb = zd_w_blocks(ww);
    const fnpu_u32 rp = zd_row_pad(ww);
    const fnpu_u32 rv = wb + rp;
    const fnpu_u32 pv = zd_plane_vecs(h, ww);
    const HVX_Vector *in_base = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_base = (HVX_Vector *)d->out_addr;
    const fnpu_u32 *w_d1 = (const fnpu_u32 *)ZD_VTCM_TMP;
    const fnpu_u32 *w_d2 = w_d1 + 9u * cp;
    const fnpu_u32 *bias = w_d2 + 9u * cp;
    HVX_Vector *wv = (HVX_Vector *)d->scr_addr + w * 18u;
    const HVX_Vector full_mask = *(const volatile HVX_Vector *)ZD_FULL_MASK;
    const HVX_Vector tail_mask = *(const volatile HVX_Vector *)ZD_TAIL_MASK;

    fnpu_u32 p0, p1;
    zd_split3(cp, w, &p0, &p1);
#pragma clang loop unroll(disable)
    for (fnpu_u32 p = p0; p < p1; p++) {
        const HVX_Vector *in_pl = in_base + p * pv;
        HVX_Vector *out_pl = out_base + p * pv;
        const HVX_Vector bv = Q6_V_vsplat_R(bias[p]);
        for (fnpu_u32 t = 0; t < 9u; t++) {
            wv[t] = Q6_V_vsplat_R(w_d1[t * cp + p]);
            wv[9u + t] = Q6_V_vsplat_R(w_d2[t * cp + p]);
        }
        for (fnpu_u32 y = 0; y < h; y++) {
            for (fnpu_u32 bx = 0; bx < wb; bx++) {
                const HVX_Vector *cptr = in_pl + (y + 2u) * rv + rp + bx;
                HVX_Vector acc = Q6_V_vzero();
                /* d = 1 */
                for (fnpu_u32 dy = 0; dy < 3u; dy++) {
                    const char *rp_ptr = (const char *)(cptr + ((int)dy - 1) * (int)rv);
                    const HVX_Vector *wr = wv + dy * 3u;
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)(rp_ptr - 4), wr[0]));
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *)rp_ptr, wr[1]));
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)(rp_ptr + 4), wr[2]));
                }
                /* d = 2 */
                for (fnpu_u32 dy = 0; dy < 3u; dy++) {
                    const char *rp_ptr = (const char *)(cptr + ((int)dy - 1) * 2 * (int)rv);
                    const HVX_Vector *wr = wv + 9u + dy * 3u;
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)(rp_ptr - 8), wr[0]));
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *)rp_ptr, wr[1]));
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)(rp_ptr + 8), wr[2]));
                }
                HVX_Vector v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(acc, bv));
                v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, cptr[0]));
                const HVX_Vector mask = (bx + 1u == wb) ? tail_mask : full_mask;
                out_pl[(y + 2u) * rv + rp + bx] = Q6_V_vand_VV(v, mask);
            }
        }
    }
}

/* PFN_COORD_ATTN: 100% pure-HVX (vror tree-reduce row_avg + col_avg + HVX sigmoid)! */
static __attribute__((noinline)) void slice_coord_attn(const zd_desc *d, fnpu_u32 w) {
    const fnpu_u32 cp = d->cin >> 1;
    const fnpu_u32 h = d->h_in, ww = d->w_in;
    const fnpu_u32 wb = zd_w_blocks(ww);
    const fnpu_u32 rp = zd_row_pad(ww);
    const fnpu_u32 rv = wb + rp;
    const fnpu_u32 pv = zd_plane_vecs(h, ww);
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const fnpu_u32 *ca_w = (const fnpu_u32 *)ZD_VTCM_TMP;
    const fnpu_u32 *ca_b = ca_w + cp;
    HVX_Vector *col_avg = (HVX_Vector *)d->scr_addr + w * 4u;
    const HVX_Vector inv_h_v = Q6_V_vsplat_R(ZD_PARGS[0]);
    const HVX_Vector inv_w_v = Q6_V_vsplat_R(ZD_PARGS[1]);
    const HVX_Vector full_mask = *(const volatile HVX_Vector *)ZD_FULL_MASK;
    const HVX_Vector tail_mask = *(const volatile HVX_Vector *)ZD_TAIL_MASK;

    fnpu_u32 p0, p1;
    zd_split3(cp, w, &p0, &p1);
#pragma clang loop unroll(disable)
    for (fnpu_u32 p = p0; p < p1; p++) {
        const HVX_Vector *ipl = in_v + p * pv;
        HVX_Vector *opl = out_v + p * pv;
        const HVX_Vector wv = Q6_V_vsplat_R(ca_w[p]);
        const HVX_Vector bv = Q6_V_vsplat_R(ca_b[p]);

        /* 1. Column averages in HVX */
        for (fnpu_u32 bx = 0; bx < wb; bx++) {
            HVX_Vector acc = Q6_V_vzero();
            for (fnpu_u32 y = 0; y < h; y++) {
                acc = Q6_Vqf16_vadd_Vqf16Vhf(acc, ipl[(y + 2u) * rv + rp + bx]);
            }
            col_avg[bx] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(acc), inv_h_v));
        }

        /* 2. Row average via HVX vror tree-reduce + gate + mul (ZERO scalar ops!) */
        for (fnpu_u32 y = 0; y < h; y++) {
            const HVX_Vector *r = ipl + (y + 2u) * rv + rp;
            HVX_Vector rsum = Q6_V_vzero();
            for (fnpu_u32 bx = 0; bx < wb; bx++) {
                rsum = Q6_Vqf16_vadd_Vqf16Vhf(rsum, r[bx]);
            }
            HVX_Vector ry = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(zd_hvx_sum32_hf(Q6_Vhf_equals_Vqf16(rsum)), inv_w_v));
            for (fnpu_u32 bx = 0; bx < wb; bx++) {
                const fnpu_u32 idx = (y + 2u) * rv + rp + bx;
                HVX_Vector s = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(ry, col_avg[bx]));
                HVX_Vector lin = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(s, wv), bv));
                HVX_Vector g = zd_sigmoid_hf(lin);
                HVX_Vector v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ipl[idx], g));
                const HVX_Vector mask = (bx + 1u == wb) ? tail_mask : full_mask;
                opl[idx] = Q6_V_vand_VV(v, mask);
            }
        }
    }
}

/* PFN_SE_GAP & PFN_SE_APPLY: 3-worker HVX GAP + apply */
static __attribute__((noinline)) void slice_se_gap(const zd_desc *d, fnpu_u32 w) {
    const fnpu_u32 cp = d->cin >> 1;
    const fnpu_u32 h = d->h_in, ww = d->w_in;
    const fnpu_u32 wb = zd_w_blocks(ww);
    const fnpu_u32 rp = zd_row_pad(ww);
    const fnpu_u32 rv = wb + rp;
    const fnpu_u32 pv = zd_plane_vecs(h, ww);
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    float *gap = (float *)ZD_VTCM_TMP;
    const float inv_hw = zd_recipf((float)(h * ww));
    volatile fnpu_u32 *wscr = ZD_W_SCR(w);

    fnpu_u32 p0, p1;
    zd_split3(cp, w, &p0, &p1);
    for (fnpu_u32 p = p0; p < p1; p++) {
        const HVX_Vector *pl = in_v + p * pv;
        HVX_Vector acc = Q6_V_vzero();
        for (fnpu_u32 y = 0; y < h; y++) {
            for (fnpu_u32 bx = 0; bx < wb; bx++) {
                acc = Q6_Vqf16_vadd_Vqf16Vhf(acc, pl[(y + 2u) * rv + rp + bx]);
            }
        }
        HVX_Vector red = zd_hvx_sum32_hf(Q6_Vhf_equals_Vqf16(acc));
        *(volatile HVX_Vector *)wscr = red;
        __asm__ volatile("barrier" ::: "memory");
        fnpu_u32 word = wscr[0];
        gap[2u * p]      = fp16_to_fp32((fnpu_u16)(word & 0xFFFFu)) * inv_hw;
        gap[2u * p + 1u] = fp16_to_fp32((fnpu_u16)(word >> 16)) * inv_hw;
    }
}

static __attribute__((noinline)) void slice_se_apply(const zd_desc *d, fnpu_u32 w) {
    const fnpu_u32 cp = d->cin >> 1;
    const fnpu_u32 h = d->h_in, ww = d->w_in;
    const fnpu_u32 wb = zd_w_blocks(ww);
    const fnpu_u32 rp = zd_row_pad(ww);
    const fnpu_u32 rv = wb + rp;
    const fnpu_u32 pv = zd_plane_vecs(h, ww);
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const float *se_s = (const float *)(ZD_VTCM_TMP + 0x600u);
    const float *ctx_a = (const float *)(ZD_VTCM_TMP + 0x900u);
    const HVX_Vector full_mask = *(const volatile HVX_Vector *)ZD_FULL_MASK;
    const HVX_Vector tail_mask = *(const volatile HVX_Vector *)ZD_TAIL_MASK;

    fnpu_u32 p0, p1;
    zd_split3(cp, w, &p0, &p1);
#pragma clang loop unroll(disable)
    for (fnpu_u32 p = p0; p < p1; p++) {
        fnpu_u32 sw = (fnpu_u32)fp32_to_fp16(se_s[2u * p]) | ((fnpu_u32)fp32_to_fp16(se_s[2u * p + 1u]) << 16);
        fnpu_u32 aw = (fnpu_u32)fp32_to_fp16(ctx_a[2u * p]) | ((fnpu_u32)fp32_to_fp16(ctx_a[2u * p + 1u]) << 16);
        HVX_Vector sv = Q6_V_vsplat_R(sw);
        HVX_Vector av = Q6_V_vsplat_R(aw);
        const HVX_Vector *ipl = in_v + p * pv;
        HVX_Vector *opl = out_v + p * pv;
        for (fnpu_u32 y = 0; y < h; y++) {
            for (fnpu_u32 bx = 0; bx < wb; bx++) {
                fnpu_u32 idx = (y + 2u) * rv + rp + bx;
                HVX_Vector v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(ipl[idx], sv), av));
                const HVX_Vector mask = (bx + 1u == wb) ? tail_mask : full_mask;
                opl[idx] = Q6_V_vand_VV(v, mask);
            }
        }
    }
}

static __attribute__((noinline)) void slice_cache_inv(fnpu_u32 w) {
    /* Clean & invalidate [base .. base + bytes) in 32-byte L2 cache lines across 3 workers! */
    const fnpu_u32 base = ZD_PARGS[0], lines = ZD_PARGS[1], clean = ZD_PARGS[2];
    fnpu_u32 l0, l1;
    zd_split3(lines, w, &l0, &l1);
    if (clean) {
#pragma clang loop unroll(disable)
        for (fnpu_u32 i = l0; i < l1; i++) {
            fnpu_u32 addr = base + (i << 5);
            __asm__ volatile("dccleaninva(%0)" :: "r"(addr) : "memory");
        }
    } else {
#pragma clang loop unroll(disable)
        for (fnpu_u32 i = l0; i < l1; i++) {
            fnpu_u32 addr = base + (i << 5);
            __asm__ volatile("dcinva(%0)" :: "r"(addr) : "memory");
        }
    }
    __asm__ volatile("syncht" ::: "memory");
}

static __attribute__((noinline)) void slice_se_mlp1(const zd_desc *d, fnpu_u32 w) {
    /* SE MLP: 192->24->192 + sigmoid from VTCM d->scr_addr, parallelized across 3 workers */
    const float *se_w0 = (const float *)d->scr_addr;
    const float *se_b0 = se_w0 + 24u * 192u;
    const float *se_w2 = se_b0 + 24u;
    const float *se_b2 = se_w2 + 192u * 24u;
    const float *gap = (const float *)(ZD_VTCM_TMP + 0x000u);
    float *mid = (float *)(ZD_VTCM_TMP + 0x400u);
    float *se_s = (float *)(ZD_VTCM_TMP + 0x600u);
    if (ZD_PARGS[0] == 0u) {
        fnpu_u32 i0, i1;
        zd_split3(24u, w, &i0, &i1);
        for (fnpu_u32 i = i0; i < i1; i++) {
            float acc = se_b0[i];
            const float *row = se_w0 + i * 192u;
            for (fnpu_u32 j = 0; j < 192u; j += 4u)
                acc += row[j] * gap[j] + row[j + 1u] * gap[j + 1u] + row[j + 2u] * gap[j + 2u] + row[j + 3u] * gap[j + 3u];
            mid[i] = acc > 0.0f ? acc : 0.0f;
        }
    } else {
        fnpu_u32 i0, i1;
        zd_split3(192u, w, &i0, &i1);
        for (fnpu_u32 i = i0; i < i1; i++) {
            float acc = se_b2[i];
            const float *row = se_w2 + i * 24u;
            for (fnpu_u32 j = 0; j < 24u; j += 4u)
                acc += row[j] * mid[j] + row[j + 1u] * mid[j + 1u] + row[j + 2u] * mid[j + 2u] + row[j + 3u] * mid[j + 3u];
            se_s[i] = zd_sigmoidf(acc);
        }
    }
}

static __attribute__((noinline)) void slice_se_mlp2(const zd_desc *d, fnpu_u32 w) {
    /* Context MLP: 192->48->192 from VTCM d->scr_addr, parallelized across 3 workers */
    const float *ct_w0 = (const float *)d->scr_addr + (24u * 192u + 24u + 192u * 24u + 192u);
    const float *ct_b0 = ct_w0 + 48u * 192u;
    const float *ct_w3 = ct_b0 + 48u;
    const float *ct_b3 = ct_w3 + 192u * 48u;
    const float *gap = (const float *)(ZD_VTCM_TMP + 0x000u);
    float *mid = (float *)(ZD_VTCM_TMP + 0x400u);
    const float *se_s = (const float *)(ZD_VTCM_TMP + 0x600u);
    float *ctx_a = (float *)(ZD_VTCM_TMP + 0x900u);
    if (ZD_PARGS[0] == 0u) {
        fnpu_u32 i0, i1;
        zd_split3(48u, w, &i0, &i1);
        for (fnpu_u32 i = i0; i < i1; i++) {
            float acc = ct_b0[i];
            const float *row = ct_w0 + i * 192u;
            for (fnpu_u32 j = 0; j < 192u; j += 4u)
                acc += row[j] * (gap[j] * se_s[j]) + row[j + 1u] * (gap[j + 1u] * se_s[j + 1u])
                     + row[j + 2u] * (gap[j + 2u] * se_s[j + 2u]) + row[j + 3u] * (gap[j + 3u] * se_s[j + 3u]);
            mid[i] = acc > 0.0f ? acc : 0.0f;
        }
    } else {
        fnpu_u32 i0, i1;
        zd_split3(192u, w, &i0, &i1);
        for (fnpu_u32 i = i0; i < i1; i++) {
            float acc = ct_b3[i];
            const float *row = ct_w3 + i * 48u;
            for (fnpu_u32 j = 0; j < 48u; j += 4u)
                acc += row[j] * mid[j] + row[j + 1u] * mid[j + 1u] + row[j + 2u] * mid[j + 2u] + row[j + 3u] * mid[j + 3u];
            ctx_a[i] = acc;
        }
    }
}

static __attribute__((noinline)) void zd_run_se_ctx(const zd_desc *d) {
    /* 1. Parallel 3-worker copy of 112 KiB MLP weights DDR -> VTCM d->scr_addr (~0.09 ms!) */
    const fnpu_u32 se_vecs = ((24u * 192u + 24u + 192u * 24u + 192u + 48u * 192u + 48u + 192u * 48u + 192u) * 4u + 127u) >> 7;
    ZD_PARGS[0] = d->scr_addr; ZD_PARGS[1] = d->w_addr; ZD_PARGS[2] = se_vecs;
    zd_pool_run(PFN_COPY, 0u);
    /* 2. Parallel 3-worker HVX GAP -> ZD_VTCM_TMP */
    zd_pool_run(PFN_SE_GAP, 0u);
    /* 3. Parallel 3-worker SE & Context MLPs from VTCM (~0.10 ms!) */
    ZD_PARGS[0] = 0u; zd_pool_run(PFN_SE_MLP1, 0u);
    ZD_PARGS[0] = 1u; zd_pool_run(PFN_SE_MLP1, 0u);
    ZD_PARGS[0] = 0u; zd_pool_run(PFN_SE_MLP2, 0u);
    ZD_PARGS[0] = 1u; zd_pool_run(PFN_SE_MLP2, 0u);
    /* 4. Parallel 3-worker zero_halo + apply */
    ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->cin >> 1; ZD_PARGS[2] = d->h_in; ZD_PARGS[3] = d->w_in;
    zd_pool_run(PFN_ZERO_HALO, 0u);
    zd_init_masks(d->w_in);
    zd_pool_run(PFN_SE_APPLY, 0u);
}

/* ZD_OP_SPP_POOL: tiny 7x12 / 9x16 (0.09 ms on worker 0) */
static __attribute__((noinline)) void zd_run_spp_pool(const zd_desc *d) {
    const fnpu_u32 cp = d->cin >> 1;
    const fnpu_u32 h = d->h_in, w = d->w_in;
    const fnpu_u32 wb = zd_w_blocks(w);
    const fnpu_u32 rp = zd_row_pad(w);
    const fnpu_u32 rv = wb + rp;
    const fnpu_u32 pv = zd_plane_vecs(h, w);
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    zd_copy_u8(out_v, in_v, cp * pv);
    zd_init_masks(w);
    for (fnpu_u32 seg = 1u; seg < 4u; seg++) {
        const HVX_Vector *src = out_v + (seg - 1u) * cp * pv;
        HVX_Vector *dst = out_v + seg * cp * pv;
        ZD_PARGS[0] = (fnpu_u32)dst; ZD_PARGS[1] = cp; ZD_PARGS[2] = h; ZD_PARGS[3] = w;
        zd_pool_run(PFN_ZERO_HALO, 0u);
        const HVX_Vector full_mask = *(const volatile HVX_Vector *)ZD_FULL_MASK;
        const HVX_Vector tail_mask = *(const volatile HVX_Vector *)ZD_TAIL_MASK;
        for (fnpu_u32 p = 0; p < cp; p++) {
            const HVX_Vector *spl = src + p * pv;
            HVX_Vector *dpl = dst + p * pv;
            for (fnpu_u32 y = 0; y < h; y++) {
                for (fnpu_u32 bx = 0; bx < wb; bx++) {
                    const HVX_Vector *cptr = spl + (y + 2u) * rv + rp + bx;
                    HVX_Vector mx = cptr[0];
#pragma clang loop unroll(disable)
                    for (int dy = -2; dy <= 2; dy++) {
                        const char *rptr = (const char *)(cptr + dy * (int)rv);
                        for (int dx = -2; dx <= 2; dx++) {
                            mx = Q6_Vhf_vmax_VhfVhf(mx, *(const zd_uv *)(rptr + 4 * dx));
                        }
                    }
                    const HVX_Vector mask = (bx + 1u == wb) ? tail_mask : full_mask;
                    dpl[(y + 2u) * rv + rp + bx] = Q6_V_vand_VV(mx, mask);
                }
            }
        }
    }
}

/* ZD_OP_AVGPOOL2X2 (0.037 ms on worker 0) */
static __attribute__((noinline)) void zd_run_avgpool2x2(const zd_desc *d) {
    const fnpu_u32 cp = d->cin >> 1;
    const fnpu_u32 hi = d->h_in, wi = d->w_in, ho = d->h_out, wo = d->w_out;
    const fnpu_u32 in_rp = zd_row_pad(wi), in_rv = zd_row_vecs(wi), in_pv = zd_plane_vecs(hi, wi);
    const fnpu_u32 out_wb = zd_w_blocks(wo), out_rp = zd_row_pad(wo), out_rv = out_wb + out_rp, out_pv = zd_plane_vecs(ho, wo);
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = cp; ZD_PARGS[2] = ho; ZD_PARGS[3] = wo;
    zd_pool_run(PFN_ZERO_HALO, 0u);
    zd_init_masks(wo);
    const HVX_Vector qtr = Q6_V_vsplat_R(0x34003400u);
    const HVX_Vector full_mask = *(const volatile HVX_Vector *)ZD_FULL_MASK;
    const HVX_Vector tail_mask = *(const volatile HVX_Vector *)ZD_TAIL_MASK;

#pragma clang loop unroll(disable)
    for (fnpu_u32 p = 0; p < cp; p++) {
        const HVX_Vector *ipl = in_v + p * in_pv;
        HVX_Vector *opl = out_v + p * out_pv;
        for (fnpu_u32 oy = 0; oy < ho; oy++) {
            const HVX_Vector *r0 = ipl + (2u * oy + 2u) * in_rv + in_rp;
            const HVX_Vector *r1 = ipl + (2u * oy + 3u) * in_rv + in_rp;
            for (fnpu_u32 bx = 0; bx < out_wb; bx++) {
                HVX_VectorPair e0 = Q6_W_vdeal_VVR(r0[2u * bx + 1u], r0[2u * bx], -4);
                HVX_VectorPair e1 = Q6_W_vdeal_VVR(r1[2u * bx + 1u], r1[2u * bx], -4);
                HVX_Vector s0 = Q6_Vqf16_vadd_VhfVhf(Q6_V_lo_W(e0), Q6_V_hi_W(e0));
                HVX_Vector s1 = Q6_Vqf16_vadd_VhfVhf(Q6_V_lo_W(e1), Q6_V_hi_W(e1));
                HVX_Vector sum = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(s0, s1));
                HVX_Vector avg = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sum, qtr));
                const HVX_Vector mask = (bx + 1u == out_wb) ? tail_mask : full_mask;
                opl[(oy + 2u) * out_rv + out_rp + bx] = Q6_V_vand_VV(avg, mask);
            }
        }
    }
}

/* PFN_UP2X_NEAR: 3-worker nearest 2x (+ optional residual add) */
static __attribute__((noinline)) void slice_up2x_near(const zd_desc *d, fnpu_u32 w) {
    const fnpu_u32 cp = d->cin >> 1;
    const fnpu_u32 hi = d->h_in, wi = d->w_in, ho = d->h_out, wo = d->w_out;
    const fnpu_u32 in_wb = zd_w_blocks(wi), in_rp = zd_row_pad(wi), in_rv = in_wb + in_rp, in_pv = zd_plane_vecs(hi, wi);
    const fnpu_u32 out_wb = zd_w_blocks(wo), out_rp = zd_row_pad(wo), out_rv = out_wb + out_rp, out_pv = zd_plane_vecs(ho, wo);
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const HVX_Vector *res_v = (d->flags & FLAG_HAS_RES) ? (const HVX_Vector *)d->res_addr : 0;
    const HVX_Vector full_mask = *(const volatile HVX_Vector *)ZD_FULL_MASK;
    const HVX_Vector tail_mask = *(const volatile HVX_Vector *)ZD_TAIL_MASK;

    fnpu_u32 p0, p1;
    zd_split3(cp, w, &p0, &p1);
#pragma clang loop unroll(disable)
    for (fnpu_u32 p = p0; p < p1; p++) {
        const HVX_Vector *ipl = in_v + p * in_pv;
        HVX_Vector *opl = out_v + p * out_pv;
        const HVX_Vector *rpl = res_v ? (res_v + p * out_pv) : 0;
        for (fnpu_u32 iy = 0; iy < hi; iy++) {
            const HVX_Vector *ir = ipl + (iy + 2u) * in_rv + in_rp;
            for (fnpu_u32 bx = 0; bx < in_wb; bx++) {
                HVX_Vector v = ir[bx];
                HVX_VectorPair dup = Q6_W_vshuff_VVR(v, v, -4);
                HVX_Vector v_lo = Q6_V_lo_W(dup), v_hi = Q6_V_hi_W(dup);
                fnpu_u32 obx0 = 2u * bx, obx1 = 2u * bx + 1u;
                for (fnpu_u32 dy = 0; dy < 2u; dy++) {
                    fnpu_u32 idx0 = (2u * iy + dy + 2u) * out_rv + out_rp + obx0;
                    HVX_Vector a0 = v_lo;
                    if (rpl) a0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a0, rpl[idx0]));
                    opl[idx0] = Q6_V_vand_VV(a0, (obx0 + 1u == out_wb) ? tail_mask : full_mask);
                    if (obx1 < out_wb) {
                        fnpu_u32 idx1 = idx0 + 1u;
                        HVX_Vector a1 = v_hi;
                        if (rpl) a1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a1, rpl[idx1]));
                        opl[idx1] = Q6_V_vand_VV(a1, (obx1 + 1u == out_wb) ? tail_mask : full_mask);
                    }
                }
            }
        }
    }
}

/* PFN_UP2X_LIN: 3-worker half_pixel bilinear 2x with per-worker 2-row cache + barrier-free vmux! */
static __attribute__((noinline)) void slice_up2x_lin(const zd_desc *d, fnpu_u32 w) {
    const fnpu_u32 cp = d->cin >> 1;
    const fnpu_u32 hi = d->h_in, wi = d->w_in, ho = d->h_out, wo = d->w_out;
    const fnpu_u32 in_wb = zd_w_blocks(wi), in_rp = zd_row_pad(wi), in_rv = in_wb + in_rp, in_pv = zd_plane_vecs(hi, wi);
    const fnpu_u32 out_wb = zd_w_blocks(wo), out_rp = zd_row_pad(wo), out_rv = out_wb + out_rp, out_pv = zd_plane_vecs(ho, wo);
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const HVX_Vector w75 = Q6_V_vsplat_R(0x3A003A00u);
    const HVX_Vector w25 = Q6_V_vsplat_R(0x34003400u);
    const HVX_Vector full_mask = *(const volatile HVX_Vector *)ZD_FULL_MASK;
    const HVX_Vector tail_mask = *(const volatile HVX_Vector *)ZD_TAIL_MASK;
    const HVX_VectorPred q_lane0 = Q6_Q_vcmp_eq_VwVw(*(const volatile HVX_Vector *)ZD_LANE0_MASK, full_mask);
    const HVX_VectorPred q_last  = Q6_Q_vcmp_eq_VwVw(*(const volatile HVX_Vector *)ZD_LAST_MASK, full_mask);

    const int in_is_ddr = (d->in_addr >= 0xF0000000u);
    const fnpu_u32 slot_v = in_rv + 2u; /* leading zero guard + in_rv + trailing zero guard */
    HVX_Vector *buf0 = in_is_ddr ? ((HVX_Vector *)d->scr_addr + w * 2u * slot_v) : 0;
    HVX_Vector *buf1 = buf0 + slot_v;

    fnpu_u32 p0, p1;
    zd_split3(cp, w, &p0, &p1);
#pragma clang loop unroll(disable)
    for (fnpu_u32 p = p0; p < p1; p++) {
        const HVX_Vector *ipl = in_v + p * in_pv;
        HVX_Vector *opl = out_v + p * out_pv;
        fnpu_u32 cached0 = 0xFFFFFFFFu, cached1 = 0xFFFFFFFFu;
        for (fnpu_u32 oy = 0; oy < ho; oy++) {
            fnpu_u32 y_near = oy >> 1;
            fnpu_u32 y_far = (oy == 0u) ? 0u : (oy == ho - 1u) ? (hi - 1u) : ((oy & 1u) ? (y_near + 1u) : (y_near - 1u));
            const HVX_Vector *rn, *rf;
            if (!in_is_ddr) {
                rn = ipl + (y_near + 2u) * in_rv + in_rp;
                rf = ipl + (y_far + 2u) * in_rv + in_rp;
            } else {
                if ((y_near & 1u) == 0u) {
                    if (cached0 != y_near) {
                        const HVX_Vector *s = ipl + (y_near + 2u) * in_rv;
                        buf0[0] = Q6_V_vzero();
                        for (fnpu_u32 k = 0; k < in_rv; k++) buf0[1u + k] = s[k];
                        buf0[1u + in_rv] = Q6_V_vzero();
                        cached0 = y_near;
                    }
                    rn = buf0 + 1u + in_rp;
                } else {
                    if (cached1 != y_near) {
                        const HVX_Vector *s = ipl + (y_near + 2u) * in_rv;
                        buf1[0] = Q6_V_vzero();
                        for (fnpu_u32 k = 0; k < in_rv; k++) buf1[1u + k] = s[k];
                        buf1[1u + in_rv] = Q6_V_vzero();
                        cached1 = y_near;
                    }
                    rn = buf1 + 1u + in_rp;
                }
                if (y_far == y_near) rf = rn;
                else if ((y_far & 1u) == 0u) {
                    if (cached0 != y_far) {
                        const HVX_Vector *s = ipl + (y_far + 2u) * in_rv;
                        buf0[0] = Q6_V_vzero();
                        for (fnpu_u32 k = 0; k < in_rv; k++) buf0[1u + k] = s[k];
                        buf0[1u + in_rv] = Q6_V_vzero();
                        cached0 = y_far;
                    }
                    rf = buf0 + 1u + in_rp;
                } else {
                    if (cached1 != y_far) {
                        const HVX_Vector *s = ipl + (y_far + 2u) * in_rv;
                        buf1[0] = Q6_V_vzero();
                        for (fnpu_u32 k = 0; k < in_rv; k++) buf1[1u + k] = s[k];
                        buf1[1u + in_rv] = Q6_V_vzero();
                        cached1 = y_far;
                    }
                    rf = buf1 + 1u + in_rp;
                }
            }
            HVX_Vector *orow = opl + (oy + 2u) * out_rv + out_rp;
            for (fnpu_u32 bx = 0; bx < in_wb; bx++) {
                HVX_Vector vc = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                    Q6_Vqf16_vmpy_VhfVhf(rn[bx], w75), Q6_Vqf16_vmpy_VhfVhf(rf[bx], w25)));
                HVX_Vector vl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                    Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)((const char *)(rn + bx) - 4), w75),
                    Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)((const char *)(rf + bx) - 4), w25)));
                HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                    Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)((const char *)(rn + bx) + 4), w75),
                    Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)((const char *)(rf + bx) + 4), w25)));
                if (bx == 0u) vl = Q6_V_vmux_QVV(q_lane0, vc, vl);
                if (bx + 1u == in_wb) vr = Q6_V_vmux_QVV(q_last, vc, vr);

                HVX_Vector veven = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                    Q6_Vqf16_vmpy_VhfVhf(vc, w75), Q6_Vqf16_vmpy_VhfVhf(vl, w25)));
                HVX_Vector vodd = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                    Q6_Vqf16_vmpy_VhfVhf(vc, w75), Q6_Vqf16_vmpy_VhfVhf(vr, w25)));
                HVX_VectorPair interleaved = Q6_W_vshuff_VVR(vodd, veven, -4);
                fnpu_u32 obx0 = 2u * bx, obx1 = 2u * bx + 1u;
                orow[obx0] = Q6_V_vand_VV(Q6_V_lo_W(interleaved), (obx0 + 1u == out_wb) ? tail_mask : full_mask);
                if (obx1 < out_wb) {
                    orow[obx1] = Q6_V_vand_VV(Q6_V_hi_W(interleaved), (obx1 + 1u == out_wb) ? tail_mask : full_mask);
                }
            }
        }
    }
}

/* PFN_DW5X5: 3-worker 5x5 DW with per-worker pre-splatted weights + 5-row ring cache */
static __attribute__((noinline)) void slice_dw5x5(const zd_desc *d, fnpu_u32 w) {
    const fnpu_u32 cp = d->cin >> 1;
    const fnpu_u32 h = d->h_in, ww = d->w_in;
    const fnpu_u32 wb = zd_w_blocks(ww);
    const fnpu_u32 rp = zd_row_pad(ww);
    const fnpu_u32 rv = wb + rp;
    const fnpu_u32 pv = zd_plane_vecs(h, ww);
    const HVX_Vector *in_v = (const HVX_Vector *)d->in_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const fnpu_u32 *wt = (const fnpu_u32 *)ZD_VTCM_TMP;
    const fnpu_u32 *bias = wt + 25u * cp;
    const fnpu_u32 slot_v = rv + 2u;
    const fnpu_u32 per_worker = 25u + 5u * slot_v;
    HVX_Vector *wvec = (HVX_Vector *)d->scr_addr + w * per_worker;
    HVX_Vector *rcache = wvec + 25u;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector full_mask = *(const volatile HVX_Vector *)ZD_FULL_MASK;
    const HVX_Vector tail_mask = *(const volatile HVX_Vector *)ZD_TAIL_MASK;
    const int do_relu = (d->flags & FLAG_RELU) != 0;
    const int in_is_ddr = (d->in_addr >= 0xF0000000u);

    fnpu_u32 p0, p1;
    zd_split3(cp, w, &p0, &p1);
#pragma clang loop unroll(disable)
    for (fnpu_u32 p = p0; p < p1; p++) {
        const HVX_Vector *ipl = in_v + p * pv;
        HVX_Vector *opl = out_v + p * pv;
        const HVX_Vector bv = Q6_V_vsplat_R(bias[p]);
        for (fnpu_u32 t = 0; t < 25u; t++) wvec[t] = Q6_V_vsplat_R(wt[t * cp + p]);
        if (in_is_ddr) {
            for (fnpu_u32 r = 0; r < 4u; r++) {
                HVX_Vector *dst = rcache + r * slot_v;
                const HVX_Vector *src = ipl + r * rv;
                dst[0] = zero;
                for (fnpu_u32 k = 0; k < rv; k++) dst[1u + k] = src[k];
                dst[1u + rv] = zero;
            }
        }
        for (fnpu_u32 y = 0; y < h; y++) {
            const HVX_Vector *rows[5];
            if (in_is_ddr) {
                const fnpu_u32 load_r = y + 4u;
                fnpu_u32 slot_new = load_r; while (slot_new >= 5u) slot_new -= 5u;
                HVX_Vector *dst = rcache + slot_new * slot_v;
                const HVX_Vector *src = ipl + load_r * rv;
                dst[0] = zero;
                for (fnpu_u32 k = 0; k < rv; k++) dst[1u + k] = src[k];
                dst[1u + rv] = zero;
                fnpu_u32 s0 = y; while (s0 >= 5u) s0 -= 5u;
                for (fnpu_u32 r = 0; r < 5u; r++) {
                    fnpu_u32 sr = s0 + r; if (sr >= 5u) sr -= 5u;
                    rows[r] = rcache + sr * slot_v + 1u + rp;
                }
            } else {
                for (fnpu_u32 r = 0; r < 5u; r++) rows[r] = ipl + (y + r) * rv + rp;
            }
            for (fnpu_u32 bx = 0; bx < wb; bx++) {
                HVX_Vector acc = zero;
#pragma clang loop unroll(disable)
                for (fnpu_u32 dy = 0; dy < 5u; dy++) {
                    const char *rptr = (const char *)(rows[dy] + bx);
                    const HVX_Vector *wr = wvec + dy * 5u;
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)(rptr - 8), wr[0]));
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)(rptr - 4), wr[1]));
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *)rptr, wr[2]));
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)(rptr + 4), wr[3]));
                    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)(rptr + 8), wr[4]));
                }
                HVX_Vector v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(acc, bv));
                if (do_relu) v = Q6_Vhf_vmax_VhfVhf(v, zero);
                const HVX_Vector mask = (bx + 1u == wb) ? tail_mask : full_mask;
                opl[(y + 2u) * rv + rp + bx] = Q6_V_vand_VV(v, mask);
            }
        }
    }
}

/* PFN_CONVEX_UP: 3-worker pure-HVX convex upsample blend (barrier-free vmux clamping!) */
static inline HVX_VectorPair zd_hvx_lin2x_pair_q(
    const HVX_Vector *rn, const HVX_Vector *rf, fnpu_u32 bx, fnpu_u32 in_wb,
    HVX_VectorPred q_lane0, HVX_VectorPred q_last) {
    const HVX_Vector w75 = Q6_V_vsplat_R(0x3A003A00u);
    const HVX_Vector w25 = Q6_V_vsplat_R(0x34003400u);
    HVX_Vector vc = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(rn[bx], w75), Q6_Vqf16_vmpy_VhfVhf(rf[bx], w25)));
    HVX_Vector vl = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)((const char *)(rn + bx) - 4), w75),
        Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)((const char *)(rf + bx) - 4), w25)));
    HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)((const char *)(rn + bx) + 4), w75),
        Q6_Vqf16_vmpy_VhfVhf(*(const zd_uv *)((const char *)(rf + bx) + 4), w25)));
    if (bx == 0u) vl = Q6_V_vmux_QVV(q_lane0, vc, vl);
    if (bx + 1u == in_wb) vr = Q6_V_vmux_QVV(q_last, vc, vr);
    HVX_Vector veven = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(vc, w75), Q6_Vqf16_vmpy_VhfVhf(vl, w25)));
    HVX_Vector vodd = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(vc, w75), Q6_Vqf16_vmpy_VhfVhf(vr, w25)));
    return Q6_W_vshuff_VVR(vodd, veven, -4);
}

static __attribute__((noinline)) void slice_convex_up(const zd_desc *d, fnpu_u32 w) {
    const fnpu_u32 hi = d->h_in, wi = d->w_in, ho = d->h_out, wo = d->w_out;
    const fnpu_u32 in_wb = zd_w_blocks(wi), in_rp = zd_row_pad(wi), in_rv = in_wb + in_rp;
    const HVX_Vector *dh_v = (const HVX_Vector *)d->in_addr;
    const HVX_Vector *wl_v = (const HVX_Vector *)d->res_addr;
    HVX_Vector *out_v = (HVX_Vector *)d->out_addr;
    const fnpu_u32 out_row_hvx = (wo * 2u) >> 7;
    const HVX_Vector one = Q6_V_vsplat_R(0x3C003C00u);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector full_mask = *(const volatile HVX_Vector *)ZD_FULL_MASK;
    const HVX_VectorPred q_lane0 = Q6_Q_vcmp_eq_VwVw(*(const volatile HVX_Vector *)ZD_LANE0_MASK, full_mask);
    const HVX_VectorPred q_last  = Q6_Q_vcmp_eq_VwVw(*(const volatile HVX_Vector *)ZD_LAST_MASK, full_mask);

    fnpu_u32 y0, y1;
    zd_split3(ho, w, &y0, &y1);
#pragma clang loop unroll(disable)
    for (fnpu_u32 oy = y0; oy < y1; oy++) {
        fnpu_u32 yn = oy >> 1;
        fnpu_u32 yf = (oy == 0u) ? 0u : (oy == ho - 1u) ? (hi - 1u) : ((oy & 1u) ? (yn + 1u) : (yn - 1u));
        const HVX_Vector *dn = dh_v + (yn + 2u) * in_rv + in_rp;
        const HVX_Vector *df = dh_v + (yf + 2u) * in_rv + in_rp;
        const HVX_Vector *wn = wl_v + (yn + 2u) * in_rv + in_rp;
        const HVX_Vector *wf = wl_v + (yf + 2u) * in_rv + in_rp;
        HVX_Vector *orow = out_v + oy * out_row_hvx;

#pragma clang loop unroll(disable)
        for (fnpu_u32 bx = 0; bx < in_wb; bx++) {
            HVX_VectorPair d_near = Q6_W_vshuff_VVR(dn[bx], dn[bx], -4);
            HVX_VectorPair d_lin = zd_hvx_lin2x_pair_q(dn, df, bx, in_wb, q_lane0, q_last);
            HVX_VectorPair w_lin = zd_hvx_lin2x_pair_q(wn, wf, bx, in_wb, q_lane0, q_last);
            HVX_Vector s_lo = zd_sigmoid_hf(Q6_V_lo_W(w_lin));
            HVX_Vector s_hi = zd_sigmoid_hf(Q6_V_hi_W(w_lin));
            HVX_Vector om_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(one, s_lo));
            HVX_Vector om_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(one, s_hi));
            HVX_Vector v_lo = Q6_Vhf_vmax_VhfVhf(
                Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                    Q6_Vqf16_vmpy_VhfVhf(s_lo, Q6_V_lo_W(d_near)),
                    Q6_Vqf16_vmpy_VhfVhf(om_lo, Q6_V_lo_W(d_lin)))),
                zero);
            HVX_Vector v_hi = Q6_Vhf_vmax_VhfVhf(
                Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                    Q6_Vqf16_vmpy_VhfVhf(s_hi, Q6_V_hi_W(d_near)),
                    Q6_Vqf16_vmpy_VhfVhf(om_hi, Q6_V_hi_W(d_lin)))),
                zero);
            orow[bx] = Q6_Vh_vpacke_VwVw(v_hi, v_lo);
        }
    }
}

static __attribute__((noinline)) void zd_pool_slice(fnpu_u32 fn, fnpu_u32 arg, fnpu_u32 w) {
    (void)arg;
    const zd_desc *d = (const zd_desc *)ZD_DESC_VTCM;
    switch (fn) {
        case PFN_COPY:        slice_copy(w); break;
        case PFN_ZERO_HALO:   slice_zero_halo(w); break;
        case PFN_UNPACK_W8:   slice_unpack_w8(w); break;
        case PFN_GATHER_CONV: slice_gather_conv(d, w); break;
        case PFN_POST_CONV:   slice_post_conv(d, w); break;
        case PFN_DW3_D12:     slice_dw3_d12(d, w); break;
        case PFN_COORD_ATTN:  slice_coord_attn(d, w); break;
        case PFN_SE_GAP:      slice_se_gap(d, w); break;
        case PFN_SE_APPLY:    slice_se_apply(d, w); break;
        case PFN_UP2X_NEAR:   slice_up2x_near(d, w); break;
        case PFN_UP2X_LIN:    slice_up2x_lin(d, w); break;
        case PFN_DW5X5:       slice_dw5x5(d, w); break;
        case PFN_CONVEX_UP:   slice_convex_up(d, w); break;
        case PFN_CACHE_INV:   slice_cache_inv(w); break;
        case PFN_SE_MLP1:     slice_se_mlp1(d, w); break;
        case PFN_SE_MLP2:     slice_se_mlp2(d, w); break;
        default: break;
    }
}

/* -------------------------------------------------------------------------
 * Linked Entry Point (offset 0 of zipdepth_link.bin, called by loader)
 * ------------------------------------------------------------------------- */

static fnpu_u32 zd_dispatch(const fnpu_context *c) {
    if (c->magic != FNPU_MAGIC || c->abi != FNPU_ABI || c->opcode != ZD_OPCODE ||
        c->flags != (FNPU_FLAG_HMX | FNPU_FLAG_DIRECT) ||
        c->input_bytes < 64u || c->output_bytes < 1024u)
        return FNPU_BAD_ARGUMENT;

    const volatile fnpu_u32 *in = (const volatile fnpu_u32 *)fnpu_input(c);
    volatile fnpu_u32 *meta = (volatile fnpu_u32 *)fnpu_output(c);
    if (in[0] != ZD_MAGIC) return FNPU_BAD_ARGUMENT;

    fnpu_u32 pc;
    __asm__ volatile("%0 = pc" : "=r"(pc) :: "memory");
    for (fnpu_u32 i = 0; i < 256u; i++) meta[i] = 0u;
    meta[1] = pc;

    const fnpu_u32 t0 = zd_ticks();
    const fnpu_u32 mode = in[8];

    /* Open 3-worker pool for this request (ALWAYS closed before returning!) */
    zd_pool_open();

    /* Mode 1: Admin upload chunk from DDR window -> VTCM resident blob (3-worker parallel!) */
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
        meta[0] = ZD_STATUS_OK;
        meta[2] = vecs;
        meta[3] = zd_ticks() - t0;
        zd_pool_close();
        return FNPU_OK;
    }

    /* Mode 2: Admin cache maintenance over cached DDR window [0x88A28000..0x88FF0000]
     * in[1] = addr (must be in [ZD_CWIN_LO..ZD_CWIN_HI]), in[2] = bytes, in[3] = clean (0=inva, 1=cleaninva) */
    if (mode == 2u) {
        const fnpu_u32 addr = in[1], bytes = in[2], clean = in[3];
        if ((addr & 31u) || (bytes & 31u) || !zd_in_range(addr, bytes, ZD_CWIN_LO, ZD_CWIN_HI)) {
            meta[0] = ZD_STATUS_BAD;
            zd_pool_close();
            return FNPU_OK;
        }
        ZD_PARGS[0] = addr; ZD_PARGS[1] = bytes >> 5; ZD_PARGS[2] = clean;
        zd_pool_run(PFN_CACHE_INV, 0u);
        meta[0] = ZD_STATUS_OK;
        meta[2] = bytes >> 5;
        meta[3] = zd_ticks() - t0;
        zd_pool_close();
        return FNPU_OK;
    }

    /* Mode 0: Normal graph execution */
    if (*ZD_BLOB_FLAG != 0u) {
        meta[0] = ZD_STATUS_RELOAD;
        meta[3] = zd_ticks() - t0;
        zd_pool_close();
        return FNPU_OK;
    }
    const volatile fnpu_u32 *tag = (const volatile fnpu_u32 *)ZD_BLOB_TAG_ADDR;
    for (fnpu_u32 i = 0; i < 4u; i++) {
        if (tag[i] != in[4u + i]) {
            meta[0] = ZD_STATUS_RELOAD;
            meta[3] = zd_ticks() - t0;
            zd_pool_close();
            return FNPU_OK;
        }
    }

    const fnpu_u32 table_addr = in[1];
    const fnpu_u32 first_op = in[2];
    const fnpu_u32 end_op = in[3];
    if (first_op > end_op || end_op > 96u ||
        !zd_in_range(table_addr, end_op * 64u, ZD_WIN_LO, ZD_WIN_HI)) {
        meta[0] = ZD_STATUS_BAD;
        zd_pool_close();
        return FNPU_OK;
    }

    /* If host wrote new input RGB (first_op == 0), invalidate its L2 lines before reading via cached alias! */
    const fnpu_u32 rgb_addr = in[10], rgb_bytes = in[11];
    if (first_op == 0u && rgb_bytes > 0u && zd_in_range(rgb_addr, rgb_bytes, ZD_CWIN_LO, ZD_CWIN_HI)) {
        ZD_PARGS[0] = rgb_addr; ZD_PARGS[1] = (rgb_bytes + 31u) >> 5; ZD_PARGS[2] = 0u;
        zd_pool_run(PFN_CACHE_INV, 0u);
    }

    for (fnpu_u32 i = 0; i < 64u; i++) ZD_HMX_SCALE[i] = (i < 32u) ? 0x3C00u : 0u;
    __asm__ volatile("barrier" ::: "memory");

    const zd_desc *table = (const zd_desc *)table_addr;
    fnpu_u32 op = first_op;
#pragma clang loop unroll(disable)
    for (; op < end_op; op++) {
        volatile fnpu_u32 *dc = (volatile fnpu_u32 *)ZD_DESC_VTCM;
        const volatile fnpu_u32 *ds = (const volatile fnpu_u32 *)&table[op];
#pragma clang loop unroll(disable)
        for (fnpu_u32 w = 0; w < 16u; w++) dc[w] = ds[w];
        __asm__ volatile("barrier" ::: "memory");
        const zd_desc *d = (const zd_desc *)ZD_DESC_VTCM;

        switch (d->kind) {
            case ZD_OP_CONV3X3_S1:
            case ZD_OP_CONV3X3_S2:
            case ZD_OP_CONV1X1:
                if (!zd_ro_ok(d->in_addr, 128u) || !zd_rw_ok(d->out_addr, 128u) ||
                    !zd_ro_ok(d->w_addr, 128u) || !zd_ro_ok(d->sb_addr, 128u) ||
                    !zd_in_range(d->scr_addr, 2048u, ZD_VTCM_LO, ZD_VTCM_HI)) {
                    meta[0] = ZD_STATUS_BAD; meta[4] = op; meta[5] = d->kind;
                    zd_pool_close();
                    return FNPU_OK;
                }
                zd_run_conv(d);
                break;
            case ZD_OP_COPY:
                if (!zd_ro_ok(d->in_addr, d->h_in * 128u) || !zd_rw_ok(d->out_addr, d->h_in * 128u)) {
                    meta[0] = ZD_STATUS_BAD; meta[4] = op; meta[5] = d->kind;
                    zd_pool_close();
                    return FNPU_OK;
                }
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->in_addr; ZD_PARGS[2] = d->h_in;
                zd_pool_run(PFN_COPY, 0u);
                break;
            case ZD_OP_DW3X3_D12:
                zd_copy_u8((void *)ZD_VTCM_TMP, (const void *)d->w_addr, ((19u * (d->cin >> 1) * 4u) + 127u) >> 7);
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->cin >> 1; ZD_PARGS[2] = d->h_in; ZD_PARGS[3] = d->w_in;
                zd_pool_run(PFN_ZERO_HALO, 0u);
                zd_init_masks(d->w_in);
                zd_pool_run(PFN_DW3_D12, 0u);
                break;
            case ZD_OP_COORD_ATTN: {
                zd_copy_u8((void *)ZD_VTCM_TMP, (const void *)d->w_addr, ((d->cin * 4u) + 127u) >> 7);
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->cin >> 1; ZD_PARGS[2] = d->h_in; ZD_PARGS[3] = d->w_in;
                zd_pool_run(PFN_ZERO_HALO, 0u);
                zd_init_masks(d->w_in);
                fnpu_u16 ih = fp32_to_fp16(zd_recipf((float)d->h_in));
                fnpu_u16 iw = fp32_to_fp16(zd_recipf((float)d->w_in));
                ZD_PARGS[0] = (fnpu_u32)ih | ((fnpu_u32)ih << 16);
                ZD_PARGS[1] = (fnpu_u32)iw | ((fnpu_u32)iw << 16);
                zd_pool_run(PFN_COORD_ATTN, 0u);
                break;
            }
            case ZD_OP_SE_CTX:
                zd_run_se_ctx(d);
                break;
            case ZD_OP_SPP_POOL:
                zd_run_spp_pool(d);
                break;
            case ZD_OP_AVGPOOL2X2:
                zd_run_avgpool2x2(d);
                break;
            case ZD_OP_UP2X_NEAR:
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->cin >> 1; ZD_PARGS[2] = d->h_out; ZD_PARGS[3] = d->w_out;
                zd_pool_run(PFN_ZERO_HALO, 0u);
                zd_init_masks(d->w_out);
                zd_pool_run(PFN_UP2X_NEAR, 0u);
                break;
            case ZD_OP_UP2X_LIN:
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->cin >> 1; ZD_PARGS[2] = d->h_out; ZD_PARGS[3] = d->w_out;
                zd_pool_run(PFN_ZERO_HALO, 0u);
                zd_init_masks(d->w_out);
                zd_init_clamp_masks(d->w_in);
                zd_pool_run(PFN_UP2X_LIN, 0u);
                break;
            case ZD_OP_DW5X5:
                zd_copy_u8((void *)ZD_VTCM_TMP, (const void *)d->w_addr, ((26u * (d->cin >> 1) * 4u) + 127u) >> 7);
                ZD_PARGS[0] = d->out_addr; ZD_PARGS[1] = d->cin >> 1; ZD_PARGS[2] = d->h_in; ZD_PARGS[3] = d->w_in;
                zd_pool_run(PFN_ZERO_HALO, 0u);
                zd_init_masks(d->w_in);
                zd_pool_run(PFN_DW5X5, 0u);
                break;
            case ZD_OP_CONVEX_UP:
                zd_init_masks(d->w_out);
                zd_init_clamp_masks(d->w_in);
                zd_pool_run(PFN_CONVEX_UP, 0u);
                break;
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

    /* When final op completes, clean+invalidate depth_out so ARM64 host reads coherent DRAM! */
    const fnpu_u32 out_addr = in[12], out_bytes = in[13];
    if (op == end_op && out_bytes > 0u && zd_in_range(out_addr, out_bytes, ZD_CWIN_LO, ZD_CWIN_HI)) {
        ZD_PARGS[0] = out_addr; ZD_PARGS[1] = (out_bytes + 31u) >> 5; ZD_PARGS[2] = 1u;
        zd_pool_run(PFN_CACHE_INV, 0u);
    }

    meta[0] = ZD_STATUS_OK;
    meta[2] = op;
    meta[3] = zd_ticks() - t0;
    zd_pool_close();
    return FNPU_OK;
}

__attribute__((section(".text.rg_entry"))) fnpu_u32 tl_entry(const fnpu_context *c) {
    fnpu_u32 w;
    __asm__ volatile("%0 = htid" : "=r"(w));
    if (w) return (w <= 2u && c->opcode == ZD_OPCODE) ? zd_on_vtcm(w, RS_WSTACK_TOP(w)) : 0u;
    return zd_dispatch(c);
}

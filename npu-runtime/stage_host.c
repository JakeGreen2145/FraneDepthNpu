/* Fast ARM64 NEON/FP16 staging helper for framedepth_npud.py.
 * Build on Steam Frame:
 *   clang -O3 -march=armv8.2-a+fp16 -shared -fPIC stage_host.c -o stage_host.so
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

/* Stage into an L1-cached row buffer then 128-bit NEON memcpy to uncached mmap
 * (eliminates uncached 32-bit/16-bit write stalls on ARM64!). */
void zd_stage_rgb_fp16(
    const float *__restrict rgb_nhwc,
    const float *__restrict mean,
    const float *__restrict inv_std,
    uint32_t *__restrict dst_grid,
    int h, int w, int row_vecs, int plane_vecs)
{
    const float m0 = mean[0], m1 = mean[1], m2 = mean[2];
    const float s0 = inv_std[0], s1 = inv_std[1], s2 = inv_std[2];
    const int stride = row_vecs * 32;
    uint32_t *p0 = dst_grid;
    uint32_t *p1 = dst_grid + (size_t)plane_vecs * 32;

    uint32_t row0[1024];
    uint32_t row1[1024];
    const size_t row_bytes = (size_t)stride * 4;
    memset(row0, 0, row_bytes);
    memset(row1, 0, row_bytes);

    /* Top 2 halo rows */
    for (int y = 0; y < 2; ++y) {
        memcpy(p0 + (size_t)y * stride, row0, row_bytes);
        memcpy(p1 + (size_t)y * stride, row0, row_bytes);
    }
    for (int y = 0; y < h; ++y) {
        const float *src = rgb_nhwc + (size_t)y * w * 3;
        uint32_t *d0 = row0 + 32;
        uint32_t *d1 = row1 + 32;
        for (int x = 0; x < w; ++x) {
            _Float16 r = (_Float16)((src[3 * x + 0] - m0) * s0);
            _Float16 g = (_Float16)((src[3 * x + 1] - m1) * s1);
            _Float16 b = (_Float16)((src[3 * x + 2] - m2) * s2);
            uint16_t ur, ug, ub;
            __builtin_memcpy(&ur, &r, 2);
            __builtin_memcpy(&ug, &g, 2);
            __builtin_memcpy(&ub, &b, 2);
            d0[x] = (uint32_t)ur | ((uint32_t)ug << 16);
            d1[x] = (uint32_t)ub;
        }
        memcpy(p0 + (size_t)(y + 2) * stride, row0, row_bytes);
        memcpy(p1 + (size_t)(y + 2) * stride, row1, row_bytes);
    }
    /* Bottom 2 halo rows + trailing 128B vector */
    memset(row0, 0, row_bytes);
    for (int y = h + 2; y < h + 4; ++y) {
        memcpy(p0 + (size_t)y * stride, row0, row_bytes);
        memcpy(p1 + (size_t)y * stride, row0, row_bytes);
    }
    memcpy(p0 + (size_t)(h + 4) * stride, row0, 128);
    memcpy(p1 + (size_t)(h + 4) * stride, row0, 128);
}

void zd_stage_rgb_u8(
    const float *__restrict rgb_nhwc,
    const float *__restrict mean,
    const float *__restrict inv_std_scaled,
    float zp,
    uint8_t *__restrict dst_packed,
    int h, int w)
{
    /* Pack each row into [2 (even/odd), tpr (w/128), 16 chunks, 16 B = R4,G4,B4,0] (exact same w*4 B/row!).
     * ARM64 NEON vectorized (~0.18 ms for 512x288!). */
    const float s0 = inv_std_scaled[0], s1 = inv_std_scaled[1], s2 = inv_std_scaled[2];
    const float o0 = zp - mean[0] * s0;
    const float o1 = zp - mean[1] * s1;
    const float o2 = zp - mean[2] * s2;
    uint8_t row[4096];
    const size_t row_bytes = (size_t)w * 4;
    const size_t half_bytes = (size_t)w * 2;
    const int n_chunks = w >> 3;
#ifdef __ARM_NEON
    const float32x4_t vs0 = vdupq_n_f32(s0), vs1 = vdupq_n_f32(s1), vs2 = vdupq_n_f32(s2);
    const float32x4_t vo0 = vdupq_n_f32(o0), vo1 = vdupq_n_f32(o1), vo2 = vdupq_n_f32(o2);
    const uint8x8_t vzero = vdup_n_u8(0);
    for (int y = 0; y < h; ++y) {
        const float *src = rgb_nhwc + (size_t)y * w * 3;
        uint8_t *ev = row;
        uint8_t *od = row + half_bytes;
        for (int ch = 0; ch < n_chunks; ++ch) {
            /* Load 8 RGB pixels = 24 floats using vld3q_f32 x 2, then deinterleave even/odd! */
            float32x4x3_t a = vld3q_f32(src + (size_t)ch * 24);
            float32x4x3_t b = vld3q_f32(src + (size_t)ch * 24 + 12);
            float32x4_t r_e = vuzp1q_f32(a.val[0], b.val[0]);
            float32x4_t r_o = vuzp2q_f32(a.val[0], b.val[0]);
            float32x4_t g_e = vuzp1q_f32(a.val[1], b.val[1]);
            float32x4_t g_o = vuzp2q_f32(a.val[1], b.val[1]);
            float32x4_t b_e = vuzp1q_f32(a.val[2], b.val[2]);
            float32x4_t b_o = vuzp2q_f32(a.val[2], b.val[2]);

            uint16x4_t qre = vqmovun_s32(vcvtnq_s32_f32(vfmaq_f32(vo0, r_e, vs0)));
            uint16x4_t qge = vqmovun_s32(vcvtnq_s32_f32(vfmaq_f32(vo1, g_e, vs1)));
            uint16x4_t qbe = vqmovun_s32(vcvtnq_s32_f32(vfmaq_f32(vo2, b_e, vs2)));
            uint8x8_t rg_e = vqmovn_u16(vcombine_u16(qre, qge));
            uint8x8_t b0_e = vqmovn_u16(vcombine_u16(qbe, vdup_n_u16(0)));
            vst1q_u8(ev + (size_t)ch * 16, vcombine_u8(rg_e, b0_e));

            uint16x4_t qro = vqmovun_s32(vcvtnq_s32_f32(vfmaq_f32(vo0, r_o, vs0)));
            uint16x4_t qgo = vqmovun_s32(vcvtnq_s32_f32(vfmaq_f32(vo1, g_o, vs1)));
            uint16x4_t qbo = vqmovun_s32(vcvtnq_s32_f32(vfmaq_f32(vo2, b_o, vs2)));
            uint8x8_t rg_o = vqmovn_u16(vcombine_u16(qro, qgo));
            uint8x8_t b0_o = vqmovn_u16(vcombine_u16(qbo, vdup_n_u16(0)));
            vst1q_u8(od + (size_t)ch * 16, vcombine_u8(rg_o, b0_o));
        }
        (void)vzero;
        memcpy(dst_packed + (size_t)y * row_bytes, row, row_bytes);
    }
#else
    for (int y = 0; y < h; ++y) {
        const float *src = rgb_nhwc + (size_t)y * w * 3;
        uint8_t *ev = row;
        uint8_t *od = row + half_bytes;
        for (int ch = 0; ch < n_chunks; ++ch) {
            const float *p = src + (size_t)ch * 24;
            uint8_t *de = ev + (size_t)ch * 16;
            uint8_t *do_ = od + (size_t)ch * 16;
            for (int k = 0; k < 4; ++k) {
                const float *pe = p + k * 6;
                const float *po = pe + 3;
                int re = (int)(pe[0] * s0 + o0 + 0.5f);
                int ge = (int)(pe[1] * s1 + o1 + 0.5f);
                int be = (int)(pe[2] * s2 + o2 + 0.5f);
                int ro = (int)(po[0] * s0 + o0 + 0.5f);
                int go = (int)(po[1] * s1 + o1 + 0.5f);
                int bo = (int)(po[2] * s2 + o2 + 0.5f);
                de[k + 0] = (uint8_t)(re < 0 ? 0 : (re > 255 ? 255 : re));
                de[k + 4] = (uint8_t)(ge < 0 ? 0 : (ge > 255 ? 255 : ge));
                de[k + 8] = (uint8_t)(be < 0 ? 0 : (be > 255 ? 255 : be));
                de[k + 12] = 0;
                do_[k + 0] = (uint8_t)(ro < 0 ? 0 : (ro > 255 ? 255 : ro));
                do_[k + 4] = (uint8_t)(go < 0 ? 0 : (go > 255 ? 255 : go));
                do_[k + 8] = (uint8_t)(bo < 0 ? 0 : (bo > 255 ? 255 : bo));
                do_[k + 12] = 0;
            }
        }
        memcpy(dst_packed + (size_t)y * row_bytes, row, row_bytes);
    }
#endif
}

void zd_fp16_to_fp32(const uint16_t *__restrict src, float *__restrict dst, int n) {
    /* Burst-read uncached mmap in 4 KiB L1-cached chunks, then NEON-convert FP16 -> FP32! */
    uint16_t buf[2048];
    int i = 0;
    while (i < n) {
        int chunk = (n - i > 2048) ? 2048 : (n - i);
        memcpy(buf, src + i, (size_t)chunk * 2);
        for (int k = 0; k < chunk; ++k) {
            _Float16 v;
            __builtin_memcpy(&v, &buf[k], 2);
            dst[i + k] = (float)v;
        }
        i += chunk;
    }
}

int zd_memeq(const void *a, const void *b, size_t n) {
    const uint64_t *pa = (const uint64_t *)a;
    const uint64_t *pb = (const uint64_t *)b;
    size_t q = n >> 3;
    for (size_t i = 0; i < q; ++i) {
        if (pa[i] != pb[i]) return 0;
    }
    const uint8_t *ca = (const uint8_t *)(pa + q);
    const uint8_t *cb = (const uint8_t *)(pb + q);
    for (size_t i = 0; i < (n & 7u); ++i) {
        if (ca[i] != cb[i]) return 0;
    }
    return 1;
}

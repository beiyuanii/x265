/*****************************************************************************
 * Copyright (C) 2024 MulticoreWare, Inc
 *
 * Authors: Hari Limaye <hari.limaye@arm.com>
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02111, USA.
 *
 * This program is also available under a commercial proprietary license.
 * For more information, contact us at license @ x265.com.
 *****************************************************************************/

#include "sao-prim.h"
#include "sao.h"
#include <arm_neon.h>

// Predicate mask indices.
static const int8_t quad_reg_byte_indices[16] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
};

static inline int8x16_t sao_sign_of_neon(const pixel *a, const pixel *b)
{
#if HIGH_BIT_DEPTH
    const uint16x8_t a_lo = vld1q_u16(a);
    const uint16x8_t a_hi = vld1q_u16(a + 8);
    const uint16x8_t b_lo = vld1q_u16(b);
    const uint16x8_t b_hi = vld1q_u16(b + 8);
    const int16x8_t gt_lo = vreinterpretq_s16_u16(vcgtq_u16(a_lo, b_lo));
    const int16x8_t gt_hi = vreinterpretq_s16_u16(vcgtq_u16(a_hi, b_hi));
    const int16x8_t lt_lo = vreinterpretq_s16_u16(vcgtq_u16(b_lo, a_lo));
    const int16x8_t lt_hi = vreinterpretq_s16_u16(vcgtq_u16(b_hi, a_hi));
    return vcombine_s8(vmovn_s16(vsubq_s16(lt_lo, gt_lo)),
                       vmovn_s16(vsubq_s16(lt_hi, gt_hi)));
#else
    const uint8x16_t a_bytes = vld1q_u8(a);
    const uint8x16_t b_bytes = vld1q_u8(b);
    // gt is -1 where a > b and lt is -1 where b > a, so lt - gt is sign(a - b).
    const int8x16_t gt = vreinterpretq_s8_u8(vcgtq_u8(a_bytes, b_bytes));
    const int8x16_t lt = vreinterpretq_s8_u8(vcgtq_u8(b_bytes, a_bytes));
    return vsubq_s8(lt, gt);
#endif
}

static inline void make_tail_masks(const int endX, int8x16_t &inactive_mask,
                                   int16x8_t &active_lo, int16x8_t &active_hi)
{
    const int rem = endX & 15;
    if (rem != 0) {
        const int8x16_t indices = vld1q_s8(quad_reg_byte_indices);
        const int8x16_t inactive =
            vreinterpretq_s8_u8(vcgeq_s8(indices, vdupq_n_s8(rem)));
        // Keep inactive lane mask; accumulate_eo_tail maps inactive lanes to -3.
        inactive_mask = inactive;
        const int8x16_t active = veorq_s8(inactive, vdupq_n_s8(-1));
        active_lo = vreinterpretq_s16_s8(vzip1q_s8(active, active));
        active_hi = vreinterpretq_s16_s8(vzip2q_s8(active, active));
    }
}

/*
 * Accumulate Edge Offset statistics for the four edge types -2, -1, 0 and 1.
 * The fifth edge type (2) is derived at the end from the total pixel count and
 * total diff sum. Counts are accumulated as negative values (comparison masks
 * are all-ones) to avoid extra negation work.
 */
static inline void accumulate_eo4(const int8x16_t edge_type, const int16x8_t diff_lo,
                                  const int16x8_t diff_hi, int16x8_t &cnt_m2,
                                  int16x8_t &cnt_m1, int16x8_t &cnt_0,
                                  int16x8_t &cnt_p1, int32x4_t &sum_m2,
                                  int32x4_t &sum_m1, int32x4_t &sum_0,
                                  int32x4_t &sum_p1)
{
    const int8x16_t mask_m2 = vreinterpretq_s8_u8(vceqq_s8(edge_type, vdupq_n_s8(-2)));
    cnt_m2 = vpadalq_s8(cnt_m2, mask_m2);
    const int16x8_t mask_m2_lo = vreinterpretq_s16_s8(vzip1q_s8(mask_m2, mask_m2));
    const int16x8_t mask_m2_hi = vreinterpretq_s16_s8(vzip2q_s8(mask_m2, mask_m2));
    int16x8_t part_m2 = vmulq_s16(diff_lo, mask_m2_lo);
    part_m2 = vmlaq_s16(part_m2, diff_hi, mask_m2_hi);
    sum_m2 = vpadalq_s16(sum_m2, part_m2);

    const int8x16_t mask_m1 = vreinterpretq_s8_u8(vceqq_s8(edge_type, vdupq_n_s8(-1)));
    cnt_m1 = vpadalq_s8(cnt_m1, mask_m1);
    const int16x8_t mask_m1_lo = vreinterpretq_s16_s8(vzip1q_s8(mask_m1, mask_m1));
    const int16x8_t mask_m1_hi = vreinterpretq_s16_s8(vzip2q_s8(mask_m1, mask_m1));
    int16x8_t part_m1 = vmulq_s16(diff_lo, mask_m1_lo);
    part_m1 = vmlaq_s16(part_m1, diff_hi, mask_m1_hi);
    sum_m1 = vpadalq_s16(sum_m1, part_m1);

    const int8x16_t mask_0 = vreinterpretq_s8_u8(vceqq_s8(edge_type, vdupq_n_s8(0)));
    cnt_0 = vpadalq_s8(cnt_0, mask_0);
    const int16x8_t mask_0_lo = vreinterpretq_s16_s8(vzip1q_s8(mask_0, mask_0));
    const int16x8_t mask_0_hi = vreinterpretq_s16_s8(vzip2q_s8(mask_0, mask_0));
    int16x8_t part_0 = vmulq_s16(diff_lo, mask_0_lo);
    part_0 = vmlaq_s16(part_0, diff_hi, mask_0_hi);
    sum_0 = vpadalq_s16(sum_0, part_0);

    const int8x16_t mask_p1 = vreinterpretq_s8_u8(vceqq_s8(edge_type, vdupq_n_s8(1)));
    cnt_p1 = vpadalq_s8(cnt_p1, mask_p1);
    const int16x8_t mask_p1_lo = vreinterpretq_s16_s8(vzip1q_s8(mask_p1, mask_p1));
    const int16x8_t mask_p1_hi = vreinterpretq_s16_s8(vzip2q_s8(mask_p1, mask_p1));
    int16x8_t part_p1 = vmulq_s16(diff_lo, mask_p1_lo);
    part_p1 = vmlaq_s16(part_p1, diff_hi, mask_p1_hi);
    sum_p1 = vpadalq_s16(sum_p1, part_p1);
}

static inline void accumulate_eo_full(const int8x16_t edge_type, const int16_t *diff,
                                      int16x8_t &cnt_m2, int16x8_t &cnt_m1,
                                      int16x8_t &cnt_0, int16x8_t &cnt_p1,
                                      int32x4_t &sum_m2, int32x4_t &sum_m1,
                                      int32x4_t &sum_0, int32x4_t &sum_p1,
                                      int32x4_t &sum_all)
{
    const int16x8_t diff_lo = vld1q_s16(diff);
    const int16x8_t diff_hi = vld1q_s16(diff + 8);
    accumulate_eo4(edge_type, diff_lo, diff_hi, cnt_m2, cnt_m1, cnt_0, cnt_p1,
                   sum_m2, sum_m1, sum_0, sum_p1);
    sum_all = vpadalq_s16(sum_all, vaddq_s16(diff_lo, diff_hi));
}

static inline void accumulate_eo_tail(const int8x16_t edge_type, const int16_t *diff,
                                      const int8x16_t inactive_mask, const int16x8_t active_lo,
                                      const int16x8_t active_hi, int16x8_t &cnt_m2,
                                      int16x8_t &cnt_m1, int16x8_t &cnt_0,
                                      int16x8_t &cnt_p1, int32x4_t &sum_m2,
                                      int32x4_t &sum_m1, int32x4_t &sum_0,
                                      int32x4_t &sum_p1, int32x4_t &sum_all)
{
    const int16x8_t diff_lo = vld1q_s16(diff);
    const int16x8_t diff_hi = vld1q_s16(diff + 8);
    const int8x16_t masked_edge =
        vbslq_s8(vreinterpretq_u8_s8(inactive_mask), vdupq_n_s8(-3), edge_type);
    accumulate_eo4(masked_edge, diff_lo, diff_hi, cnt_m2, cnt_m1, cnt_0, cnt_p1,
                   sum_m2, sum_m1, sum_0, sum_p1);
    const int16x8_t masked_lo = vandq_s16(diff_lo, active_lo);
    const int16x8_t masked_hi = vandq_s16(diff_hi, active_hi);
    sum_all = vpadalq_s16(sum_all, vaddq_s16(masked_lo, masked_hi));
}

/*
 * Reduce and store Edge Offset statistics (count and stats). Internal order is
 * {-2, -1, 0, 1, 2}; s_eoTable maps it to output order {1, 2, 0, 3, 4}.
 */
static inline void reduce_eo_stats4(const int16x8_t &cnt_m2, const int16x8_t &cnt_m1,
                                    const int16x8_t &cnt_0, const int16x8_t &cnt_p1,
                                    const int32x4_t &sum_m2, const int32x4_t &sum_m1,
                                    const int32x4_t &sum_0, const int32x4_t &sum_p1,
                                    const int32x4_t &sum_all, const int32_t total_pixels,
                                    int32_t *stats, int32_t *count)
{
    const int32_t c_m2 = -(int32_t)vaddvq_s16(cnt_m2);
    const int32_t c_m1 = -(int32_t)vaddvq_s16(cnt_m1);
    const int32_t c_0 = -(int32_t)vaddvq_s16(cnt_0);
    const int32_t c_p1 = -(int32_t)vaddvq_s16(cnt_p1);
    const int32_t c_p2 = total_pixels - c_m2 - c_m1 - c_0 - c_p1;

    const int32_t s_m2 = -vaddvq_s32(sum_m2);
    const int32_t s_m1 = -vaddvq_s32(sum_m1);
    const int32_t s_0 = -vaddvq_s32(sum_0);
    const int32_t s_p1 = -vaddvq_s32(sum_p1);
    const int32_t s_p2 = vaddvq_s32(sum_all) - s_m2 - s_m1 - s_0 - s_p1;

    stats[0] = (int32_t)((uint32_t)stats[0] + (uint32_t)s_0);
    stats[1] = (int32_t)((uint32_t)stats[1] + (uint32_t)s_m2);
    stats[2] = (int32_t)((uint32_t)stats[2] + (uint32_t)s_m1);
    stats[3] = (int32_t)((uint32_t)stats[3] + (uint32_t)s_p1);
    stats[4] = (int32_t)((uint32_t)stats[4] + (uint32_t)s_p2);

    count[0] = (int32_t)((uint32_t)count[0] + (uint32_t)c_0);
    count[1] = (int32_t)((uint32_t)count[1] + (uint32_t)c_m2);
    count[2] = (int32_t)((uint32_t)count[2] + (uint32_t)c_m1);
    count[3] = (int32_t)((uint32_t)count[3] + (uint32_t)c_p1);
    count[4] = (int32_t)((uint32_t)count[4] + (uint32_t)c_p2);
}

namespace X265_NS {
void saoCuStatsBO_neon(const int16_t *diff, const pixel *rec, intptr_t stride,
                       int endX, int endY, int32_t *stats, int32_t *count)
{
#if HIGH_BIT_DEPTH
    const int n_elem = 4;
    const int elem_width = 16;
#else
    const int n_elem = 8;
    const int elem_width = 8;
#endif

    // Each 64-bit entry packs the count in the low 32 bits and the stats sum in
    // the high 32 bits, so one load-add-store updates both outputs.
    uint64_t tmp_pair[2][32] = { { 0 }, { 0 } };

    // Byte offset into tmp_pair is classIdx * 8, i.e. bits 3..7 of the shifted
    // sample.
    const int right_shift = X265_DEPTH - X265_NS::SAO::SAO_BO_BITS;
    const int shift = right_shift - 3;
    const uint64_t offset_mask = 0xf8;

    for (int y = 0; y < endY; y++) {
        int x = 0;
        for (; x + n_elem <= endX; x += n_elem) {
            const uint64_t class_idx =
                *reinterpret_cast<const uint64_t *>(rec + x) >> shift;
            for (int i = 0; i < n_elem; ++i) {
                const int idx = i & 1;
                const unsigned off = static_cast<unsigned>(
                    (class_idx >> (i * elem_width)) & offset_mask);
                const uint64_t add = (static_cast<uint64_t>(static_cast<uint32_t>(diff[x + i]))
                                      << 32) + 1;
                uint8_t *slot_base = reinterpret_cast<uint8_t *>(tmp_pair[idx]);
                *reinterpret_cast<uint64_t *>(slot_base + off) += add;
            }
        }

        if (x < endX) {
            const uint64_t class_idx =
                *reinterpret_cast<const uint64_t *>(rec + x) >> shift;
            for (int i = 0; x + i < endX; ++i) {
                const int idx = i & 1;
                const unsigned off = static_cast<unsigned>(
                    (class_idx >> (i * elem_width)) & offset_mask);
                const uint64_t add = (static_cast<uint64_t>(static_cast<uint32_t>(diff[x + i]))
                                      << 32) + 1;
                uint8_t *slot_base = reinterpret_cast<uint8_t *>(tmp_pair[idx]);
                *reinterpret_cast<uint64_t *>(slot_base + off) += add;
            }
        }

        diff += MAX_CU_SIZE;
        rec += stride;
    }

    // Reduce the two temporary buffers and add them into the destination.
    const int32_t *tmp0 = reinterpret_cast<const int32_t *>(tmp_pair[0]);
    const int32_t *tmp1 = reinterpret_cast<const int32_t *>(tmp_pair[1]);
    for (int i = 0; i < 32; i += 4) {
        const int32x4_t t0_lo = vld1q_s32(tmp0 + i * 2);
        const int32x4_t t0_hi = vld1q_s32(tmp0 + i * 2 + 4);
        const int32x4_t t1_lo = vld1q_s32(tmp1 + i * 2);
        const int32x4_t t1_hi = vld1q_s32(tmp1 + i * 2 + 4);
        const int32x4_t sum_lo = vaddq_s32(t0_lo, t1_lo);
        const int32x4_t sum_hi = vaddq_s32(t0_hi, t1_hi);
        const int32x4_t acc_count = vuzp1q_s32(sum_lo, sum_hi);
        const int32x4_t acc_stats = vuzp2q_s32(sum_lo, sum_hi);
        const int32x4_t out_count = vaddq_s32(vld1q_s32(count + i), acc_count);
        const int32x4_t out_stats = vaddq_s32(vld1q_s32(stats + i), acc_stats);
        vst1q_s32(count + i, out_count);
        vst1q_s32(stats + i, out_stats);
    }
}

void saoCuStatsE0_neon(const int16_t *diff, const pixel *rec, intptr_t stride,
                       int endX, int endY, int32_t *stats, int32_t *count)
{
    if (endX <= 0 || endY <= 0) {
        return;
    }

    int8x16_t inactive_mask = vdupq_n_s8(0);
    int16x8_t active_lo = vdupq_n_s16(-1);
    int16x8_t active_hi = vdupq_n_s16(-1);
    make_tail_masks(endX, inactive_mask, active_lo, active_hi);

    int16x8_t cnt_m2 = vdupq_n_s16(0);
    int16x8_t cnt_m1 = vdupq_n_s16(0);
    int16x8_t cnt_0 = vdupq_n_s16(0);
    int16x8_t cnt_p1 = vdupq_n_s16(0);
    int32x4_t sum_m2 = vdupq_n_s32(0);
    int32x4_t sum_m1 = vdupq_n_s32(0);
    int32x4_t sum_0 = vdupq_n_s32(0);
    int32x4_t sum_p1 = vdupq_n_s32(0);
    int32x4_t sum_all = vdupq_n_s32(0);

    for (int y = 0; y < endY; y++) {
        // Calculate negated sign_left(x) directly, to save negation when
        // reusing sign_right(x) as sign_left(x + 1).
        int8x16_t neg_sign_left = vdupq_n_s8(x265_signOf(rec[-1] - rec[0]));
        int x = 0;
        for (; x + 16 <= endX; x += 16) {
            const int8x16_t sign_right = sao_sign_of_neon(rec + x, rec + x + 1);
            neg_sign_left = vextq_s8(neg_sign_left, sign_right, 15);
            const int8x16_t edge_type = vsubq_s8(sign_right, neg_sign_left);
            neg_sign_left = sign_right;
            accumulate_eo_full(edge_type, diff + x, cnt_m2, cnt_m1, cnt_0, cnt_p1,
                               sum_m2, sum_m1, sum_0, sum_p1, sum_all);
        }

        if (x < endX) {
            const int8x16_t sign_right = sao_sign_of_neon(rec + x, rec + x + 1);
            neg_sign_left = vextq_s8(neg_sign_left, sign_right, 15);
            const int8x16_t edge_type = vsubq_s8(sign_right, neg_sign_left);
            accumulate_eo_tail(edge_type, diff + x, inactive_mask, active_lo, active_hi,
                               cnt_m2, cnt_m1, cnt_0, cnt_p1, sum_m2, sum_m1, sum_0,
                               sum_p1, sum_all);
        }

        diff += MAX_CU_SIZE;
        rec += stride;
    }

    const int32_t total_pixels = endX * endY;
    reduce_eo_stats4(cnt_m2, cnt_m1, cnt_0, cnt_p1, sum_m2, sum_m1, sum_0, sum_p1,
                     sum_all, total_pixels, stats, count);
}

void saoCuStatsE1_neon(const int16_t *diff, const pixel *rec, intptr_t stride,
                       int8_t *upBuff1, int endX, int endY, int32_t *stats,
                       int32_t *count)
{
    if (endX <= 0 || endY <= 0) {
        // Preserve the original pre-negation of upBuff1 when endY == 0.
        for (int x = 0; x < endX; x += 16) {
            vst1q_s8(upBuff1 + x, vnegq_s8(vld1q_s8(upBuff1 + x)));
        }
        return;
    }

    int8x16_t inactive_mask = vdupq_n_s8(0);
    int16x8_t active_lo = vdupq_n_s16(-1);
    int16x8_t active_hi = vdupq_n_s16(-1);
    make_tail_masks(endX, inactive_mask, active_lo, active_hi);

    int16x8_t cnt_m2 = vdupq_n_s16(0);
    int16x8_t cnt_m1 = vdupq_n_s16(0);
    int16x8_t cnt_0 = vdupq_n_s16(0);
    int16x8_t cnt_p1 = vdupq_n_s16(0);
    int32x4_t sum_m2 = vdupq_n_s32(0);
    int32x4_t sum_m1 = vdupq_n_s32(0);
    int32x4_t sum_0 = vdupq_n_s32(0);
    int32x4_t sum_p1 = vdupq_n_s32(0);
    int32x4_t sum_all = vdupq_n_s32(0);

    // Process one horizontal chunk through all rows. sign_up is kept in a
    // register across rows instead of being written to and reloaded from
    // upBuff1 every row.
    for (int x = 0; x < endX; x += 16) {
        int8x16_t sign_up = vnegq_s8(vld1q_s8(upBuff1 + x));
        const pixel *r = rec + x;
        const int16_t *d = diff + x;
        if (x + 16 <= endX) {
            for (int y = 0; y < endY; y++) {
                const int8x16_t sign_down = sao_sign_of_neon(r, r + stride);
                const int8x16_t edge_type = vsubq_s8(sign_down, sign_up);
                sign_up = sign_down;
                accumulate_eo_full(edge_type, d, cnt_m2, cnt_m1, cnt_0, cnt_p1,
                                   sum_m2, sum_m1, sum_0, sum_p1, sum_all);
                r += stride;
                d += MAX_CU_SIZE;
            }
        } else {
            for (int y = 0; y < endY; y++) {
                const int8x16_t sign_down = sao_sign_of_neon(r, r + stride);
                const int8x16_t edge_type = vsubq_s8(sign_down, sign_up);
                sign_up = sign_down;
                accumulate_eo_tail(edge_type, d, inactive_mask, active_lo, active_hi,
                                   cnt_m2, cnt_m1, cnt_0, cnt_p1, sum_m2, sum_m1,
                                   sum_0, sum_p1, sum_all);
                r += stride;
                d += MAX_CU_SIZE;
            }
        }
        vst1q_s8(upBuff1 + x, sign_up);
    }

    const int32_t total_pixels = endX * endY;
    reduce_eo_stats4(cnt_m2, cnt_m1, cnt_0, cnt_p1, sum_m2, sum_m1, sum_0, sum_p1,
                     sum_all, total_pixels, stats, count);
}

void saoCuStatsE2_neon(const int16_t *diff, const pixel *rec, intptr_t stride,
                       int8_t *upBuff1, int8_t *upBufft, int endX, int endY,
                       int32_t *stats, int32_t *count)
{
    // Negate upBuff1 (sign_up) so we can subtract and save repeated negations.
    for (int x = 0; x < endX; x += 16) {
        vst1q_s8(upBuff1 + x, vnegq_s8(vld1q_s8(upBuff1 + x)));
    }
    if (endX <= 0 || endY <= 0) {
        return;
    }

    int8x16_t inactive_mask = vdupq_n_s8(0);
    int16x8_t active_lo = vdupq_n_s16(-1);
    int16x8_t active_hi = vdupq_n_s16(-1);
    make_tail_masks(endX, inactive_mask, active_lo, active_hi);

    int16x8_t cnt_m2 = vdupq_n_s16(0);
    int16x8_t cnt_m1 = vdupq_n_s16(0);
    int16x8_t cnt_0 = vdupq_n_s16(0);
    int16x8_t cnt_p1 = vdupq_n_s16(0);
    int32x4_t sum_m2 = vdupq_n_s32(0);
    int32x4_t sum_m1 = vdupq_n_s32(0);
    int32x4_t sum_0 = vdupq_n_s32(0);
    int32x4_t sum_p1 = vdupq_n_s32(0);
    int32x4_t sum_all = vdupq_n_s32(0);

    for (int y = 0; y < endY; y++) {
        upBufft[0] = x265_signOf(rec[-1] - rec[stride]);
        int x = 0;
        for (; x + 16 <= endX; x += 16) {
            const int8x16_t sign_up = vld1q_s8(upBuff1 + x);
            const int8x16_t sign_down = sao_sign_of_neon(rec + x, rec + x + stride + 1);
            const int8x16_t edge_type = vsubq_s8(sign_down, sign_up);
            // For reuse in the next row.
            vst1q_s8(upBufft + x + 1, sign_down);
            accumulate_eo_full(edge_type, diff + x, cnt_m2, cnt_m1, cnt_0, cnt_p1,
                               sum_m2, sum_m1, sum_0, sum_p1, sum_all);
        }

        if (x < endX) {
            const int8x16_t sign_up = vld1q_s8(upBuff1 + x);
            const int8x16_t sign_down = sao_sign_of_neon(rec + x, rec + x + stride + 1);
            const int8x16_t edge_type = vsubq_s8(sign_down, sign_up);
            vst1q_s8(upBufft + x + 1, sign_down);
            accumulate_eo_tail(edge_type, diff + x, inactive_mask, active_lo, active_hi,
                               cnt_m2, cnt_m1, cnt_0, cnt_p1, sum_m2, sum_m1, sum_0,
                               sum_p1, sum_all);
        }

        std::swap(upBuff1, upBufft);

        rec += stride;
        diff += MAX_CU_SIZE;
    }

    const int32_t total_pixels = endX * endY;
    reduce_eo_stats4(cnt_m2, cnt_m1, cnt_0, cnt_p1, sum_m2, sum_m1, sum_0, sum_p1,
                     sum_all, total_pixels, stats, count);
}

void saoCuStatsE3_neon(const int16_t *diff, const pixel *rec, intptr_t stride,
                       int8_t *upBuff1, int endX, int endY, int32_t *stats,
                       int32_t *count)
{
    // Negate upBuff1 (sign_up) so we can subtract and save repeated negations.
    for (int x = 0; x < endX; x += 16) {
        vst1q_s8(upBuff1 + x, vnegq_s8(vld1q_s8(upBuff1 + x)));
    }
    if (endX <= 0 || endY <= 0) {
        return;
    }

    int8x16_t inactive_mask = vdupq_n_s8(0);
    int16x8_t active_lo = vdupq_n_s16(-1);
    int16x8_t active_hi = vdupq_n_s16(-1);
    make_tail_masks(endX, inactive_mask, active_lo, active_hi);

    int16x8_t cnt_m2 = vdupq_n_s16(0);
    int16x8_t cnt_m1 = vdupq_n_s16(0);
    int16x8_t cnt_0 = vdupq_n_s16(0);
    int16x8_t cnt_p1 = vdupq_n_s16(0);
    int32x4_t sum_m2 = vdupq_n_s32(0);
    int32x4_t sum_m1 = vdupq_n_s32(0);
    int32x4_t sum_0 = vdupq_n_s32(0);
    int32x4_t sum_p1 = vdupq_n_s32(0);
    int32x4_t sum_all = vdupq_n_s32(0);

    for (int y = 0; y < endY; y++) {
        int x = 0;
        for (; x + 16 <= endX; x += 16) {
            const int8x16_t sign_up = vld1q_s8(upBuff1 + x);
            const int8x16_t sign_down = sao_sign_of_neon(rec + x, rec + x + stride - 1);
            const int8x16_t edge_type = vsubq_s8(sign_down, sign_up);
            // For reuse in the next row.
            vst1q_s8(upBuff1 + x - 1, sign_down);
            accumulate_eo_full(edge_type, diff + x, cnt_m2, cnt_m1, cnt_0, cnt_p1,
                               sum_m2, sum_m1, sum_0, sum_p1, sum_all);
        }

        if (x < endX) {
            const int8x16_t sign_up = vld1q_s8(upBuff1 + x);
            const int8x16_t sign_down = sao_sign_of_neon(rec + x, rec + x + stride - 1);
            const int8x16_t edge_type = vsubq_s8(sign_down, sign_up);
            vst1q_s8(upBuff1 + x - 1, sign_down);
            accumulate_eo_tail(edge_type, diff + x, inactive_mask, active_lo, active_hi,
                               cnt_m2, cnt_m1, cnt_0, cnt_p1, sum_m2, sum_m1, sum_0,
                               sum_p1, sum_all);
        }

        upBuff1[endX - 1] = x265_signOf(rec[endX] - rec[endX - 1 + stride]);

        rec += stride;
        diff += MAX_CU_SIZE;
    }

    const int32_t total_pixels = endX * endY;
    reduce_eo_stats4(cnt_m2, cnt_m1, cnt_0, cnt_p1, sum_m2, sum_m1, sum_0, sum_p1,
                     sum_all, total_pixels, stats, count);
}

void setupSaoPrimitives_neon(EncoderPrimitives &p)
{
    p.saoCuStatsBO = saoCuStatsBO_neon;
    p.saoCuStatsE0 = saoCuStatsE0_neon;
    p.saoCuStatsE1 = saoCuStatsE1_neon;
    p.saoCuStatsE2 = saoCuStatsE2_neon;
    p.saoCuStatsE3 = saoCuStatsE3_neon;
}
} // namespace X265_NS

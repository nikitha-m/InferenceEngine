#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>

#define CHUNK 64

static void rows(const float *x, const uint16_t *W, float *y,
                 int T, int in, int out, int o_start, int o_end) {
    float w[in];

    for (int o = o_start; o < o_end; o++) {
        const uint16_t *src = W + (int64_t)o * in;

        int i = 0;
        for (; i + 8 <= in; i += 8) {
            uint16x8_t b = vld1q_u16(src + i);
            vst1q_f32(w + i,     vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)));
            vst1q_f32(w + i + 4, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16)));
        }
        for (; i < in; i++) {
            uint32_t bits = (uint32_t)src[i] << 16;
            w[i] = *(float *)&bits;
        }

        for (int t = 0; t < T; t++) {
            const float *xt = x + (int64_t)t * in;
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            int j = 0;
            for (; j + 8 <= in; j += 8) {
                acc0 = vfmaq_f32(acc0, vld1q_f32(xt + j),     vld1q_f32(w + j));
                acc1 = vfmaq_f32(acc1, vld1q_f32(xt + j + 4), vld1q_f32(w + j + 4));
            }
            float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
            for (; j < in; j++) sum += xt[j] * w[j];
            y[(int64_t)t * out + o] = sum;
        }
    }
}

void matmul_bf16(const float *x, const uint16_t *W, float *y, int T, int in, int out) {
    int n_chunks = (out + CHUNK - 1) / CHUNK;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        int o_start = (int)c * CHUNK;
        int o_end = o_start + CHUNK < out ? o_start + CHUNK : out;
        rows(x, W, y, T, in, out, o_start, o_end);
    });
}

#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#if defined(DATA_A_IQ1_M)
#include "types.glsl"
#else
#include "int8_decode.glsl"
#endif

// load_a_tile() loads and decodes the K_PER_ITER values of a row that go with cache_b_qs, and dot_a_tile() multiplies them with it.

#if defined(DATA_A_IQ1_M)
// This type has a scale for each 16 values and a min for each 8.
struct a_tile {
    float dl0;
    float dl1;
    int32_t grid0;
    int32_t grid1;
    int32_t grid2;
    int32_t grid3;
    uint qh16;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    const uint ib32 = iqs_k / 32;
    const uint ib64 = ib32 / 2;

    const uint16_t[4] scales = data_a[ib_k].scales;
    const u16vec4 s = u16vec4(scales[0], scales[1], scales[2], scales[3]) >> 12;
    const float d = float(unpackHalf2x16(s.x | (s.y << 4) | (s.z << 8) | (s.w << 12)).x);

    const uint qs32 = data_a_packed32[ib_k].qs[ib32];
    const uint qh16 = data_a_packed16[ib_k].qh[ib32];
    const uint sc = data_a[ib_k].scales[ib64];

    a_tile t;
    t.dl0 = d * (2 * bitfieldExtract(sc, 3 * int((2 * ib32) & 3), 3) + 1);
    t.dl1 = d * (2 * bitfieldExtract(sc, 3 * int((2 * ib32 + 1) & 3), 3) + 1);
    t.qh16 = qh16;
    t.grid0 = int32_t(iq1s_grid_gpu[(qs32 & 0xFF) | ((qh16 & 7) << 8)]);
    t.grid1 = int32_t(iq1s_grid_gpu[((qs32 >> 8) & 0xFF) | (((qh16 >> 4) & 7) << 8)]);
    t.grid2 = int32_t(iq1s_grid_gpu[((qs32 >> 16) & 0xFF) | (((qh16 >> 8) & 7) << 8)]);
    t.grid3 = int32_t(iq1s_grid_gpu[((qs32 >> 24) & 0xFF) | (((qh16 >> 12) & 7) << 8)]);
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    float sum = 0;
    [[unroll]] for (int l = 0; l < 4; ++l) {
        const float dl = (l < 2) ? t.dl0 : t.dl1;
        const int32_t grid = (l == 0) ? t.grid0 : (l == 1) ? t.grid1 : (l == 2) ? t.grid2 : t.grid3;
        const float delta = (((t.qh16 >> (4 * l)) & 8) != 0) ? -IQ1M_DELTA : IQ1M_DELTA;

        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT((grid >> 0) & 0x0F0F0F0F, cache_b_qs[2 * l + 0]);
        q_sum += dotPacked4x8EXT((grid >> 4) & 0x0F0F0F0F, cache_b_qs[2 * l + 1]);

        int32_t y_sum = 0;
        y_sum += dotPacked4x8EXT(int(0x01010101), cache_b_qs[2 * l + 0]);
        y_sum += dotPacked4x8EXT(int(0x01010101), cache_b_qs[2 * l + 1]);

        // the -1 cancels out the bias in iq1s_grid_gpu
        sum += dl * (q_sum + y_sum * (delta - 1));
    }
    sum *= float(cache_b_ds.x);

    return sum;
}

#else
#if A_BIAS > 0 && !defined(SCALES16)
// The sums in B correct for the bias. That takes less work than subtracting it from the values.
#define SUM_BIAS
#define DECODE_A decode_unsigned_a
#else
#define DECODE_A decode_a
#endif

struct a_tile {
    int32_t qs[K_PER_ITER / 4];
    float scale;
#if defined(HAS_MIN) || defined(MINS16)
    float min_;
#endif
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint block = block_of(ib_a), group = group_of(ib_a);

    a_tile t;
#if K_PER_ITER == 8
    const ivec2 words = ivec2(DECODE_A(block, group, iqs));
    t.qs[0] = words.x;
    t.qs[1] = words.y;
#else
    [[unroll]] for (uint pair = 0; pair < K_PER_ITER / 8; ++pair) {
        const ivec2 words = ivec2(DECODE_A(block, group, iqs * (K_PER_ITER / 8) + pair));
        t.qs[word_index(pair, 0)] = words.x;
        t.qs[word_index(pair, 1)] = words.y;
    }
#endif
#if defined(SCALES16)
    t.scale = scale16_a(block, group * 2 + iqs);
#else
    t.scale = scale_a(block, group);
#endif
#if defined(MINS16)
    t.min_ = min16_a(block, group * 2 + iqs);
#elif defined(HAS_MIN)
    t.min_ = min_a(block, group);
#endif
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    [[unroll]] for (uint i = 0; i < K_PER_ITER / 4; ++i) {
        q_sum += dotPacked4x8EXT(t.qs[i], cache_b_qs[i]);
    }
    // cache_b_ds.y is the sum of the 32 values of the block of B, so each call for the block adds its share.
    const float b_share = cache_b_ds.y * (K_PER_ITER / 32.0);
#ifdef SUM_BIAS
    float result = t.scale * (cache_b_ds.x * float(q_sum) - A_BIAS * b_share);
#else
    float result = cache_b_ds.x * t.scale * float(q_sum);
#endif
#if defined(MINS16)
    // The sums in B are for 32 values.
    int32_t b_sum = 0;
    [[unroll]] for (uint i = 0; i < K_PER_ITER / 4; ++i) {
        b_sum += dotPacked4x8EXT(0x01010101, cache_b_qs[i]);
    }
    result += cache_b_ds.x * t.min_ * float(b_sum);
#elif defined(HAS_MIN)
    result += t.min_ * b_share;
#endif
    return FLOAT_TYPE(result);
}
#endif

#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require

#if USE_SUBGROUP_ADD || USE_SUBGROUP_ADD_NO_SHMEM
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif

#ifdef MUL_MAT_ID
#define EXPERT_COUNT 8
#endif

#include "mul_mat_vec_iface.glsl"

layout (push_constant) uniform parameter
{
    uint ncols;
    uint stride_a;
    uint stride_b;
    uint stride_d;

    uint batch_stride_a;
    uint batch_stride_b;
    uint batch_stride_d;

    uint fusion_flags;

#ifdef MUL_MAT_ID
    uint nei0;
    uint ne11;
    uint expert_i1;
    uint nbi1;
#else
    uint base_work_group_y;
    uint ne02;
    uint ne12;
    uint broadcast2;
    uint broadcast3;
#endif

    // The parameters of swiglu_oai (alpha, limit) and swiglu_clamp (limit), in the gate+up+GLU mode.
    float glu_alpha;
    float glu_limit;
} p;

#ifdef MUL_MAT_ID
uint expert_id;
bool expert_skip; // an id of -1 skips the slot, the result row is zeroed
#endif

void get_offsets(out uint a_offset, out uint b_offset, out uint d_offset) {
#if defined(MUL_MAT_ID) && defined(MAT_VEC_SUM)
    const uint expert_i0 = gl_LocalInvocationID.y;
#elif defined(MUL_MAT_ID)
    const uint expert_i0 = gl_WorkGroupID.y;
#else
    const uint batch_idx = gl_WorkGroupID.y + p.base_work_group_y;
#endif

#ifndef MUL_MAT_ID
    uint batch_idx_a = 0;
    if (batch_idx != 0) {
        const uint i13 = batch_idx / p.ne12;
        const uint i12 = batch_idx % p.ne12;

        const uint i03 = i13 / p.broadcast3;
        const uint i02 = i12 / p.broadcast2;

        batch_idx_a = i03 * p.ne02 + i02;
    }
#else
    const int expert = data_ids[expert_i0 + p.expert_i1 * p.nbi1];
    expert_skip = expert == -1;
    expert_id   = expert_skip ? 0 : uint(expert); // clamp, so that the offsets below stay in range
#endif

    a_offset =
#ifdef MUL_MAT_ID
            expert_id * (p.batch_stride_a / QUANT_K);
#else
            batch_idx_a * (p.batch_stride_a / QUANT_K);
#endif
    b_offset =
#ifdef MUL_MAT_ID
            (expert_i0 % p.ne11) * p.stride_b + p.expert_i1 * p.batch_stride_b;
#else
            batch_idx * p.batch_stride_b;
#endif
    d_offset =
#ifdef MUL_MAT_ID
            expert_i0 * p.stride_d + p.expert_i1 * p.batch_stride_d;
#else
            batch_idx * p.batch_stride_d;
#endif
}

layout (constant_id = 0) const uint BLOCK_SIZE = 32;
layout (constant_id = 1) const uint NUM_ROWS = 1;
layout (constant_id = 2) const uint NUM_COLS = 1;

#ifdef MAT_VEC_SUM
// The down projection and expert sum mode (MUL_MAT_ID): the local size is (BLOCK_SIZE, MAT_VEC_SLOTS), one subgroup per
// expert slot, and the workgroup sums the slots' results with their routing weights (see sum_slots).
layout (constant_id = 3) const uint MAT_VEC_SLOTS = 1;
#define MAT_VEC_LOCAL_SIZE layout(local_size_x_id = 0, local_size_y_id = 3, local_size_z = 1) in;
#define MAT_VEC_WG_SIZE uvec3(gl_WorkGroupSize.x * gl_WorkGroupSize.y, 1, 1)
// An index of a shared scale cache with a slice for each slot's 16-thread groups.
#define SCCACHE_IX(ix) ((ix) + gl_LocalInvocationID.y * (BLOCK_SIZE / 16))
#else
const uint MAT_VEC_SLOTS = 1;
#define MAT_VEC_LOCAL_SIZE layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;
#define MAT_VEC_WG_SIZE gl_WorkGroupSize
#define SCCACHE_IX(ix) (ix)
#endif

#ifdef MAT_VEC_GLU
// The gate+up+GLU mode. A workgroup's first NUM_ROWS / 2 rows are gate rows, read from data_a, and the others are the
// same rows of the up projection, read from data_a_up. GLU_ROW(n) is the matrix row of the workgroup's row n, and
// A_READ(n, buffer, selector) reads its weights.
#define GLU_UP(n) ((n) >= NUM_ROWS / 2)
#define GLU_ROW(n) (GLU_UP(n) ? (n) - NUM_ROWS / 2 : (n))
#define A_READ(n, buf, sel) (GLU_UP(n) ? buf ## _up sel : buf sel)
#else
#define GLU_ROW(n) (n)
#define A_READ(n, buf, sel) (buf sel)
#endif

#ifdef MUL_MAT_ID
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D) != 0) ? (expert_id * p.stride_d + (row)) : (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? expert_id : 0u))
#else
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? (row) : 0u)
#endif
#define APPLY_WEIGHT_SCALE(acc, row) \
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE) != 0) { \
        (acc) *= FLOAT_TYPE(data_fuse0[WEIGHT_SCALE_INDEX(row)]); \
    }

#ifdef MAT_VEC_GLU
#include "unary_ops.glsl"

// The GLU op is in bits 8-11 of the fusion flags (ggml_glu_op).
float mat_vec_glu(const float g, const float u) {
    const uint op = (p.fusion_flags >> 8) & 0xF;
    if (op == 0) {
        return op_relu(g) * u;
    } else if (op == 1) {
        return op_gelu(g) * u;
    } else if (op == 3) {
        // swiglu_oai
        const float x = min(g, p.glu_limit);
        return x / (1.0 + exp(-x * p.glu_alpha)) * (1.0 + clamp(u, -p.glu_limit, p.glu_limit));
    } else if (op == 4) {
        return op_gelu_erf(g) * u;
    } else if (op == 5) {
        return op_gelu_quick(g) * u;
    } else if (op == 6) {
        // swiglu_clamp
        return op_silu(min(g, p.glu_limit)) * clamp(u, -p.glu_limit, p.glu_limit);
    }
    return op_silu(g) * u;
}

// The index of an expert's bias, or of a dense FFN's: the biases are [rows, experts].
#ifdef MUL_MAT_ID
#define BIAS_INDEX(row) (expert_id * p.stride_d + (row))
#else
#define BIAS_INDEX(row) (row)
#endif

// The workgroup's first NUM_ROWS / 2 rows are gate rows and the others the matching up rows. This applies the weight
// scales (the gate's in data_fuse0, the up projection's in data_fuse1), the biases and the GLU, and writes NUM_ROWS / 2
// results.
void store_glu(const FLOAT_TYPE v[NUM_COLS][NUM_ROWS], const uint d_offset, const uint first_row) {
    [[unroll]] for (uint n = 0; n < NUM_ROWS / 2; ++n) {
        FLOAT_TYPE g = v[0][n];
        FLOAT_TYPE u = v[0][n + NUM_ROWS / 2];
        if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE) != 0) {
            g *= FLOAT_TYPE(data_fuse0[WEIGHT_SCALE_INDEX(first_row + n)]);
            u *= FLOAT_TYPE(data_fuse1[WEIGHT_SCALE_INDEX(first_row + n)]);
        }
        if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
            g += FLOAT_TYPE(data_bias_gate[BIAS_INDEX(first_row + n)]);
            u += FLOAT_TYPE(data_bias_up[BIAS_INDEX(first_row + n)]);
        }
        float r = mat_vec_glu(float(g), float(u));
#ifdef MUL_MAT_ID
        if (expert_skip) {
            r = 0.0;
        }
#endif
        data_d[d_offset + first_row + n] = D_TYPE(r);
    }
}
#endif

#ifdef MAT_VEC_SUM
shared FLOAT_TYPE slot_sh[MAT_VEC_SLOTS][NUM_ROWS];

// Sums the expert slots' dot products (each already reduced in its subgroup) with the routing weights in data_fuse1
// [n_used, n_tok], and writes the workgroup's NUM_ROWS results for token expert_i1. A skipped slot (expert id -1) adds
// 0.
void sum_slots(const FLOAT_TYPE v[NUM_COLS][NUM_ROWS], const uint first_row) {
    const uint e = gl_LocalInvocationID.y;
    if (gl_LocalInvocationID.x == 0) {
        const FLOAT_TYPE w = FLOAT_TYPE(data_fuse1[p.expert_i1 * p.nei0 + e]);
        [[unroll]] for (uint n = 0; n < NUM_ROWS; ++n) {
            FLOAT_TYPE r = v[0][n];
            APPLY_WEIGHT_SCALE(r, first_row + n);
            if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                r += FLOAT_TYPE(data_bias_down[expert_id * p.stride_d + first_row + n]);
            }
            slot_sh[e][n] = expert_skip ? FLOAT_TYPE(0) : r * w;
        }
    }
    barrier();
    if (gl_LocalInvocationIndex == 0) {
        [[unroll]] for (uint n = 0; n < NUM_ROWS; ++n) {
            FLOAT_TYPE sum = FLOAT_TYPE(0);
            for (uint s = 0; s < MAT_VEC_SLOTS; ++s) {
                sum += slot_sh[s][n];
            }
            data_d[p.expert_i1 * p.batch_stride_d + first_row + n] = D_TYPE(sum);
        }
    }
}
#endif

#ifdef USE_SUBGROUP_ADD_NO_SHMEM
void reduce_result(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

#ifdef MAT_VEC_SUM
    sum_slots(temp, first_row);
    return;
#endif
    if (tid == 0) {
#ifdef MAT_VEC_GLU
        store_glu(temp, d_offset, first_row);
        return;
#endif
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                APPLY_WEIGHT_SCALE(temp[j][n], first_row + n);
#ifdef MUL_MAT_ID
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[expert_id*p.stride_d + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse0[expert_i0]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse1[expert_i0]);
                }
                if (expert_skip) {
                    temp[j][n] = FLOAT_TYPE(0);
                }
#else
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[j*p.batch_stride_d + d_offset + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse1[j*p.batch_stride_d + d_offset + first_row + n]);
                }
#endif
                data_d[j*p.batch_stride_d + d_offset + first_row + n] = D_TYPE(temp[j][n]);
            }
        }
    }
}
#else
shared FLOAT_TYPE tmpsh[NUM_COLS][NUM_ROWS][BLOCK_SIZE];

void reduce_result(FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    // subgroupAdd is probably faster on devices that support it,
    // particularly when the workgroup has more than one subgroup
#if USE_SUBGROUP_ADD
    // sum up partial sums within a subgroup
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    // Go through shared memory to sum partials across subgroups
    if (gl_SubgroupInvocationID == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                tmpsh[j][n][gl_SubgroupID] = temp[j][n];
            }
        }
    }
    barrier();
    if (tid == 0) {
#ifdef MAT_VEC_GLU
        [[unroll]] for (uint n = 0; n < NUM_ROWS; ++n) {
            temp[0][n] = FLOAT_TYPE(0);
            [[unroll]] for (uint s = 0; s < gl_NumSubgroups; ++s) {
                temp[0][n] += tmpsh[0][n][s];
            }
        }
        store_glu(temp, d_offset, first_row);
        return;
#endif
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                temp[j][n] = FLOAT_TYPE(0);
                [[unroll]] for (uint s = 0; s < gl_NumSubgroups; ++s) {
                    temp[j][n] += tmpsh[j][n][s];
                }
                APPLY_WEIGHT_SCALE(temp[j][n], first_row + n);
#ifdef MUL_MAT_ID
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[expert_id*p.stride_d + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse0[expert_i0]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse1[expert_i0]);
                }
                if (expert_skip) {
                    temp[j][n] = FLOAT_TYPE(0);
                }
#else
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[j*p.batch_stride_d + d_offset + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse1[j*p.batch_stride_d + d_offset + first_row + n]);
                }
#endif
                data_d[j*p.batch_stride_d + d_offset + first_row + n] = D_TYPE(temp[j][n]);
            }
        }
    }
#else
    // sum up partial sums and write back result
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            tmpsh[j][n][tid] = temp[j][n];
        }
    }
    barrier();
    [[unroll]] for (uint s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (tid < s) {
            [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
                [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                    tmpsh[j][n][tid] += tmpsh[j][n][tid + s];
                }
            }
        }
        barrier();
    }
    if (tid == 0) {
#ifdef MAT_VEC_GLU
        [[unroll]] for (uint n = 0; n < NUM_ROWS; ++n) {
            temp[0][n] = tmpsh[0][n][0];
        }
        store_glu(temp, d_offset, first_row);
        return;
#endif
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                APPLY_WEIGHT_SCALE(tmpsh[j][n][0], first_row + n);
#ifdef MUL_MAT_ID
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    tmpsh[j][n][0] += FLOAT_TYPE(data_fuse0[expert_id*p.stride_d + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    tmpsh[j][n][0] *= FLOAT_TYPE(data_fuse0[expert_i0]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    tmpsh[j][n][0] *= FLOAT_TYPE(data_fuse1[expert_i0]);
                }
                if (expert_skip) {
                    tmpsh[j][n][0] = FLOAT_TYPE(0);
                }
#else
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    tmpsh[j][n][0] += FLOAT_TYPE(data_fuse0[j*p.batch_stride_d + d_offset + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
                    tmpsh[j][n][0] += FLOAT_TYPE(data_fuse1[j*p.batch_stride_d + d_offset + first_row + n]);
                }
#endif
                data_d[j*p.batch_stride_d + d_offset + first_row + n] = D_TYPE(tmpsh[j][n][0]);
            }
        }
    }
#endif
}
#endif

#ifdef MAT_VEC_GLU
void compute_outputs(const uint32_t first_row, const uint32_t num_rows);

// The main of the gate+up+GLU mode: each workgroup writes NUM_ROWS / 2 results. The host makes the row count a multiple
// of NUM_ROWS / 2. The caller passes gl_WorkGroupSize, which this file can't use: it comes before the local size
// declaration.
void glu_main(const uvec3 wgsize) {
    const uint first_row = (NUM_ROWS / 2) * (gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z);
#ifdef NEEDS_INIT_IQ_SHMEM
    init_iq_shmem(wgsize);
#endif
    if (first_row < p.stride_d) {
        compute_outputs(first_row, NUM_ROWS);
    }
}
#endif

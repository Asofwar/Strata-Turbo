// src/kernels/cuda/qsa_prompt_attn.cu - see include/strata/kernels/qsa_prompt_attn.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int HD = 256;           // head_dim
constexpr int G = 12;             // query heads per KV head
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_prompt_attn is compiled for core/geometry.hpp");
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// The MMA below needs sm_75 or newer (Turing runs it as two k=8 steps); cp.async needs sm_80. Builds for pre-sm_75
// cards compile the MMA to a trap; qsa_prompt_attn_batch refuses such a device at run time, so the old kernel runs
// there.  Turing compiles cp_async16 to a trap as well and takes the v1 kernel instead of launch_i8.
#if   !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_PA_SM80 1
#else
#define STRATA_PA_SM80 0
#endif

// m16n8k16 with f16 inputs needs sm_80.  Turing (sm_75) has m16n8k8 with the SAME A/B/C register mapping, so the
// k=16 step is two k=8 steps on the fragments as they are already laid out: a[0]/a[1] are rows gid/gid+8 at k columns
// 2*tig..2*tig+1 (b[0]'s k rows), a[2]/a[3] the same rows at k columns 2*tig+8..2*tig+9 (b[1]'s k rows).  The
// products then add into the same FP32 C registers in the order hi-part-0, hi-part-1, which is the order the k16
// instruction accumulates in as well - but the sum now rounds twice, so the two paths do not agree bit for bit.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750)
    __trap();   // AMD and pre-Turing builds: no mma.sync (the host keeps the old kernel there)
#elif !STRATA_PA_SM80
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

// KV_MODE 1: int8 codes + fp16 scale per 64 values. KV_MODE 0: fp16 values (scales 1).
// KV_MODE 3 (hybrid K8V4): K as mode 1, V as mode 0 - the row's q4_0 blocks are dequantized to fp16 at
// gather, so everything downstream of the load is the mode-0 V path; the caller un-rotates the output.
// KV_MODE 4 (Q4_0 K and V, `--kv q4_0`): mode 1 with a scale per 32 values - each q4_0 block's codes enter as exact
// int8 (code - 8) and its fp16 scale is applied in FP32, as mode 1's are; the caller rotates q and un-rotates the
// output (kv_q4.hpp).
template <int KV_MODE, bool PF = false>
struct Smem {
    using KElem = typename std::conditional<KV_MODE == 0, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1 || KV_MODE == 4, int8_t, __half>::type;
    static constexpr int KROW = KV_MODE == 0 ? HD + 8 : HD + 16;   // elements; 16-byte aligned rows, banks spread
    static constexpr int VROW = (KV_MODE == 1 || KV_MODE == 4) ? HD + 16 : HD + 8;
    static constexpr int NG = KV_MODE == 4 ? HD / QK4_0 : 4;      // scale groups per row (q4_0: 8 of 32, else 4 of 64)
    __half qh[16][QS];
    __half ql[16][QS];
    // int8 K/V (mode 1): K is read only by the scores and V only by p.v, so they share one buffer - V is stored over K
    // after the scores (prompt_attn_kernel).  37.9 -> 29.2 KB: two blocks fit an SM's 64 KB on Turing instead of one.
    struct Rows { KElem k[CH][KROW]; VElem v[CH][VROW]; };
    struct SharedRows { union { KElem k[CH][KROW]; VElem v[CH][VROW]; }; };
    typename std::conditional<KV_MODE == 1 && PF, SharedRows, Rows>::type kv;
    float ks[CH][NG];
    float vs[CH][NG];
    float s[16][CH + 1];
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[CH];
};

template <int KV_MODE, bool PF = false, int GQ = G>
__global__ void __launch_bounds__(THREADS) prompt_attn_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                              const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ steps, int n_kv_heads,
                                                              int page_size, float scale_log2, float* __restrict__ attn,
                                                              int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<KV_MODE, PF>& S = *reinterpret_cast<Smem<KV_MODE, PF>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * GQ;
    q += (size_t) qi * n_head * HD + (size_t) kvh * GQ * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * GQ * HD;
    if (ids != nullptr) ids += (size_t) qi * cap;   // null: dense, cell = index
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < GQ * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < GQ ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    // int8 K/V: the next chunk's rows are loaded into registers while this chunk computes (Turing has no cp.async, and
    // at 1 block per SM the gather's latency was the kernel's largest stall), then stored to shared memory exactly as
    // the gather below stores them: the same bytes in the same places, the same arithmetic after.
    constexpr bool PREFETCH = KV_MODE == 1 && PF;
    constexpr int KP = HD / 16;                               // 16-byte pieces per int8 row
    constexpr int PPT = PREFETCH ? CH * KP / THREADS : 1;     // pieces per thread
    static_assert(!PREFETCH || (CH * KP) % THREADS == 0 && CH * 4 == THREADS, "prefetch layout");
    uint4 pk[PPT], pv[PPT];
    float pa = 0.0f, pb = 0.0f;
    auto row_of = [&](int c0, int c) -> long long {          // as S.row below; -1 past the chunk's cells
        if (c >= min(CH, n - c0)) return -1;
        const int cell = ids != nullptr ? ids[c0 + c] : c0 + c;
        const long long page = (long long) p.page_table[cell / page_size];
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    auto fetch = [&](int c0) {
        if constexpr (PREFETCH) {
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                const long long r = row_of(c0, c);
                pk[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
                pv[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
            }
            const int c = t / 4, g = t % 4;
            const long long r = row_of(c0, c);
            pa = r >= 0 ? __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g])) : 0.0f;
            pb = r >= 0 ? __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g])) : 0.0f;
        }
    };
    if constexpr (PREFETCH) fetch(0);

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if constexpr (PREFETCH) {
            __syncthreads();   // the previous chunk's p.v is done with k, v, s
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = pk[j];
            }
            S.ks[t / 4][t % 4] = pa;
            S.vs[t / 4][t % 4] = pb;
            __syncthreads();
        } else {
        if (t < CH) {
            long long r = -1;
            if (t < nh) {
                const int cell = ids != nullptr ? ids[c0 + t] : c0 + t;
                const long long page = (long long) p.page_table[cell / page_size];
                r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[t] = r;
        }
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v, s
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        if constexpr (KV_MODE == 4) {
            // q4_0 K and V: one (K or V, cell, block) per item - the block's 16 code bytes (2-byte aligned: eight
            // 16-bit loads) become 32 exact int8 codes (element j in the low nibble of byte j, j + 16 in the high
            // one), its fp16 scale goes to ks/vs
            constexpr int BLKS = HD / QK4_0;
            constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
            for (int i = t; i < 2 * CH * BLKS; i += THREADS) {
                const int kv = i / (CH * BLKS), rem = i % (CH * BLKS), c = rem / BLKS, b = rem % BLKS;
                const long long r = S.row[c];
                uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
                float d = 0.0f;
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((kv == 0 ? p.k_q4 : p.v_q4) + r * BYTES) + b;
                    d = __half2float(__ushort_as_half(__ldg(&blk->d)));
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
                    uint32_t w[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        w[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
                    // per byte: the low nibble minus 8 is element j, the high one minus 8 element j + 16
                    lo = make_uint4(__vsub4(w[0] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[1] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(w[2] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[3] & 0x0F0F0F0Fu, 0x08080808u));
                    hi = make_uint4(__vsub4((w[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
                }
                int8_t* dst = kv == 0 ? &S.kv.k[c][b * QK4_0] : &S.kv.v[c][b * QK4_0];
                reinterpret_cast<uint4*>(dst)[0] = lo;
                reinterpret_cast<uint4*>(dst)[1] = hi;
                (kv == 0 ? S.ks : S.vs)[c][b] = d;
            }
        } else {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            for (int i = t; i < CH * KPIECES; i += THREADS) {
                const int c = i / KPIECES, pc = i % KPIECES;
                const long long r = S.row[c];
                uint4 kx = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + pc);
                    else   // modes 1 and 3: the K side is INT8
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc);
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = kx;
            }
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.kv.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.kv.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.kv.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
                for (int i = t; i < CH * VPIECES; i += THREADS) {
                    const int c = i / VPIECES, pc = i % VPIECES;
                    const long long r = S.row[c];
                    uint4 vx = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc);
                        else
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + pc);
                    }
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = vx;
                }
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        }
        // scores: warp w takes cells 8w..8w+7 (one n-tile) over all 256 dims, per scale group (64 dims; q4_0's 32)
        constexpr int NG = Smem<KV_MODE>::NG, KPG = HD / 16 / NG;   // groups per row, 16-dim MMA steps per group
#pragma unroll
        for (int nt = 0; nt < CH / 32; ++nt) {
            const int cb = (warp + 4 * nt) * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < KPG; ++kk) {
                    const int k0 = (g * KPG + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    if constexpr (KV_MODE != 0) {   // modes 1 and 3: the K side is INT8 codes
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                    } else {
                        b[0] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]);
                    }
                    mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                    mma16816(tg, al, b);
#endif
                }
                const float s0 = S.ks[cb + 2 * tig][g], s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            S.s[gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();
        if constexpr (PREFETCH) {   // the scores are done with K: V goes over it (read after the softmax's barrier)
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = pv[j];
            }
            if (c0 + CH < n) fetch(c0 + CH);   // the next chunk's rows, in flight while this one finishes
        }
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) { x[j] = S.s[r][sub * PER + j]; mx = fmaxf(mx, x[j]); }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64), which is int8 scale group w (q4_0: groups 2w and 2w+1, four n-tiles
        // each). A group's scale is folded into p relative to the chunk's largest magnitude (q4_0's scales are signed:
        // ggml's d = max / -8), times 2^14 (|p'| <= 2^14: inside FP16's range, its lo half out of the subnormals); the
        // chunk's sum is then added to the running one in FP32 with the factor taken back out
        {
            constexpr int GPW = NG / 4, JPG = 8 / GPW;   // scale groups per warp, n-tiles per group
            float vdown_g[GPW];
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < GPW; ++gi) {
            const int vg = warp * GPW + gi;
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.vs[c][vg]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
            vdown_g[gi] = vmax * (1.0f / 16384.0f);
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.vs[cA][vg] * vup, w1 = S.vs[cA + 1][vg] * vup, w2 = S.vs[cB][vg] * vup,
                            w3 = S.vs[cB + 1][vg] * vup;
                const float p00 = S.s[gid][cA] * w0, p01 = S.s[gid][cA + 1] * w1;
                const float p10 = S.s[gid + 8][cA] * w0, p11 = S.s[gid + 8][cA + 1] * w1;
                const float p02 = S.s[gid][cB] * w2, p03 = S.s[gid][cB + 1] * w3;
                const float p12 = S.s[gid + 8][cB] * w2, p13 = S.s[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int jj = 0; jj < JPG; ++jj) {
                    const int j = gi * JPG + jj;
                    const int d = warp * 64 + j * 8 + gid;
                    uint32_t b[2];
                    if constexpr (KV_MODE == 1 || KV_MODE == 4) {
                        const uint32_t x0 = (uint8_t) S.kv.v[cA][d] | ((uint32_t) (uint8_t) S.kv.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.kv.v[cB][d] | ((uint32_t) (uint8_t) S.kv.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.kv.v[cA][d], S.kv.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.kv.v[cB][d], S.kv.v[cB + 1][d]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                    mma16816(tmp[j], al, b);
#endif
                }
            }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vdown = vdown_g[j / JPG];
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < GQ)
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

// ---- v2 (int8 KV): warp w owns dims [64w, 64w+64) for both q.k and p.v, which is also int8 scale group w. So a
// warp needs only its own 64-byte slice of each K and V row: it gathers it itself with cp.async into its own
// double-buffered stage while it computes the previous chunk, and q stays in registers. Only the q.k partial sums
// (one per dim group) cross warps, and they are added in a fixed order: the result is deterministic.
constexpr int CH2 = 32;

struct Smem2 {
    int8_t kv[2][4][2][CH2][64];   // stage, warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[2][4][2][CH2];        // stage, warp, K/V scale of the cell for the warp's group
    float part[4][16][CH2 + 1];    // q.k per dim group
    float p[16][CH2 + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
// Turing (register staging): one stage - the next chunk's pieces wait in registers until this chunk's p.v is done -
// and the q.k partials of cell group nt (8 cells) in the 512 bytes of the warp's own K slice that held those cells
// (read by then), so a block takes ~19.7 KB and three fit a Turing SM (one did, at 45.6 KB: four warps on four
// schedulers, every latency exposed)
struct Smem2T {
    int8_t kv[1][4][2][CH2][64];
    float sc[1][4][2][CH2];
    float p[16][CH2 + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__device__ __forceinline__ int swz(int cell, int byte) {   // byte offset of (cell, byte) in a stage slice
    return cell * 64 + ((((byte >> 4) ^ (cell >> 1)) & 3) << 4) + (byte & 15);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem; (void) gmem; (void) valid;
    __trap();   // not reached on Turing (the register-staged pipeline replaces it there)
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if STRATA_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

template <int GQ = G>
__global__ void __launch_bounds__(THREADS) prompt_attn_i8_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps, int n_kv_heads,
                                                                 int page_size, float scale_log2,
                                                                 float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
#if STRATA_PA_SM80
    Smem2& S = *reinterpret_cast<Smem2*>(smem_raw);
#define PA2_PART(w, r, c) S.part[w][r][c]
#else
    Smem2T& S = *reinterpret_cast<Smem2T*>(smem_raw);
    // the partial of (row r, cell c) of warp w: cell group c / 8's 512 bytes of w's K slice, [row][cell % 8]
#define PA2_PART(w, r, c) reinterpret_cast<const float*>(&S.kv[0][w][0][0][0])[((c) >> 3) * 128 + (r) * 8 + ((c) & 7)]
#endif
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * GQ;
    q += (size_t) qi * n_head * HD + (size_t) kvh * GQ * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * GQ * HD;
    if (ids != nullptr) ids += (size_t) qi * cap;   // null: dense, cell = index
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;

    // q: the power-of-two prescale over all 12 heads (as v1), then this warp's 64 dims as hi/lo A fragments
    float qm = 0.0f;
    for (int i = t; i < GQ * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    uint32_t qh[4][4], ql[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = gid + (r & 1) * 8, col = dim0 + kk * 16 + 2 * tig + (r >> 1) * 8;
            float2 x = make_float2(0.f, 0.f);
            if (row < GQ) x = *reinterpret_cast<const float2*>(q + (size_t) row * HD + col);
            x.x *= qup;
            x.y *= qup;
            const __half2 hi = __floats2half2_rn(x.x, x.y);
            const float2 hf = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
            qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
            ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
        }
    }

    // the chunk pipeline: cells two chunks ahead, their pool rows one chunk ahead, the data (cp.async) one ahead
    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? (ids != nullptr ? __ldg(ids + c) : c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
#if !STRATA_PA_SM80
    // Turing (no cp.async): the warp's next pieces wait in registers and are stored into their stage after this
    // chunk's p.v (store_stage) - the same bytes in the same places as the cp.async pipeline
    uint4 rk[4], rv[4];
    auto store_stage = [&](int st) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            *reinterpret_cast<uint4*>(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16)) = rk[j];
            *reinterpret_cast<uint4*>(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16)) = rv[j];
        }
    };
#endif
    auto issue = [&](long long r, int st, float& ksr, float& vsr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
#if STRATA_PA_SM80
            cp_async16(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
            cp_async16(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16), p.v_q + off, ok);
#else
            (void) st;
            rk[j] = ok ? __ldg(reinterpret_cast<const uint4*>(p.k_q + off)) : make_uint4(0, 0, 0, 0);
            rv[j] = ok ? __ldg(reinterpret_cast<const uint4*>(p.v_q + off)) : make_uint4(0, 0, 0, 0);
#endif
        }
        ksr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        vsr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    float ksn, vsn;
    issue(row_of(cell_of(lane)), 0, ksn, vsn);
    cp_async_commit();
#if !STRATA_PA_SM80
    store_stage(0);
#endif
    S.sc[0][warp][0][lane] = ksn;
    S.sc[0][warp][1][lane] = vsn;
    long long r_next = row_of(cell_of(CH2 + lane));
    int cell_next2 = cell_of(2 * CH2 + lane);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int ci = 0; ci < n_chunks; ++ci) {
#if STRATA_PA_SM80
        const int st = ci & 1, nst = st ^ 1, c0 = ci * CH2;
#else
        const int st = 0, nst = 0, c0 = ci * CH2;
#endif
        const bool more = ci + 1 < n_chunks;
        if (more) issue(r_next, nst, ksn, vsn);
        cp_async_commit();
        r_next = row_of(cell_next2);
        cell_next2 = cell_of((ci + 3) * CH2 + lane);
        cp_async_wait1();
        __syncwarp();
        const int8_t* K = &S.kv[st][warp][0][0][0];
        const int8_t* V = &S.kv[st][warp][1][0][0];
        // q.k over this warp's 64 dims, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b[2];
                b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig)));
                b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig + 8)));
                mma16816(tg, qh[kk], b);
                mma16816(tg, ql[kk], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[st][warp][0][c], s1 = S.sc[st][warp][0][c + 1];
#if STRATA_PA_SM80
            S.part[warp][gid][c] = tg[0] * s0;
            S.part[warp][gid][c + 1] = tg[1] * s1;
            S.part[warp][gid + 8][c] = tg[2] * s0;
            S.part[warp][gid + 8][c + 1] = tg[3] * s1;
#else
            __syncwarp();   // every lane has read the group's cells: their 512 bytes take its partials
            float* pp = reinterpret_cast<float*>(&S.kv[0][warp][0][0][0]) + nt * 128;
            pp[gid * 8 + 2 * tig] = tg[0] * s0;
            pp[gid * 8 + 2 * tig + 1] = tg[1] * s1;
            pp[(gid + 8) * 8 + 2 * tig] = tg[2] * s0;
            pp[(gid + 8) * 8 + 2 * tig + 1] = tg[3] * s1;
#endif
        }
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((PA2_PART(0, r, c) + PA2_PART(1, r, c)) + PA2_PART(2, r, c)) + PA2_PART(3, r, c)) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this warp's 64 dims (as v1)
        {
            float vmax = S.sc[st][warp][1][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH2 / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.sc[st][warp][1][cA] * vup, w1 = S.sc[st][warp][1][cA + 1] * vup,
                            w2 = S.sc[st][warp][1][cB] * vup, w3 = S.sc[st][warp][1][cB + 1] * vup;
                const float p00 = S.p[gid][cA] * w0, p01 = S.p[gid][cA + 1] * w1;
                const float p10 = S.p[gid + 8][cA] * w0, p11 = S.p[gid + 8][cA + 1] * w1;
                const float p02 = S.p[gid][cB] * w2, p03 = S.p[gid][cB + 1] * w3;
                const float p12 = S.p[gid + 8][cB] * w2, p13 = S.p[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 8 + gid;
                    const uint32_t x0 = (uint8_t) V[swz(cA, d)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d)] << 8);
                    const uint32_t x1 = (uint8_t) V[swz(cB, d)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d)] << 8);
                    uint32_t b[2];
                    b[0] = i8x2_to_h2(x0);
                    b[1] = i8x2_to_h2(x1);
                    mma16816(tmp[j], ah, b);
                    mma16816(tmp[j], al, b);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
        if (more) {
            S.sc[nst][warp][0][lane] = ksn;
            S.sc[nst][warp][1][lane] = vsn;
#if !STRATA_PA_SM80
            store_stage(nst);
#endif
        }
        __syncwarp();
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = dim0 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < GQ)
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

#undef PA2_PART
__global__ void __launch_bounds__(THREADS) decode_attn_i8_split_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps, int n_kv_heads,
                                                                 int page_size, float scale_log2,
                                                                 float* __restrict__ part, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem2& S = *reinterpret_cast<Smem2*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, nsp = gridDim.z;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    // partials of (query, split): acc [n_head][HD] unnormalized, then m / l [n_head][2]
    float* pacc = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) kvh * G * HD;
    float* pml = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) n_head * HD + (size_t) kvh * G * 2;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    // this split's chunks: [ci0, ci1) of the query's ceil(n / CH2)
    const int n_all = (n + CH2 - 1) / CH2, per = (n_all + nsp - 1) / nsp;
    const int ci0 = sp * per, ci1 = min(n_all, ci0 + per);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;

    // q: the power-of-two prescale over all 12 heads (as v1), then this warp's 64 dims as hi/lo A fragments
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    uint32_t qh[4][4], ql[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = gid + (r & 1) * 8, col = dim0 + kk * 16 + 2 * tig + (r >> 1) * 8;
            float2 x = make_float2(0.f, 0.f);
            if (row < G) x = *reinterpret_cast<const float2*>(q + (size_t) row * HD + col);
            x.x *= qup;
            x.y *= qup;
            const __half2 hi = __floats2half2_rn(x.x, x.y);
            const float2 hf = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
            qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
            ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
        }
    }

    if (ci0 >= ci1) {   // an empty split: m = -inf, l = 0, acc = 0
        for (int i = t; i < G * HD; i += THREADS) pacc[(size_t) (i / HD) * HD + i % HD] = 0.0f;
        if (t < G) { pml[2 * t] = -INFINITY; pml[2 * t + 1] = 0.0f; }
        return;
    }
    // the chunk pipeline: cells two chunks ahead, their pool rows one chunk ahead, the data (cp.async) one ahead
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    auto issue = [&](long long r, int st, float& ksr, float& vsr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
            cp_async16(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16), p.v_q + off, ok);
        }
        ksr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        vsr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    float ksn, vsn;
    issue(row_of(cell_of(ci0 * CH2 + lane)), 0, ksn, vsn);
    cp_async_commit();
    S.sc[0][warp][0][lane] = ksn;
    S.sc[0][warp][1][lane] = vsn;
    long long r_next = row_of(cell_of((ci0 + 1) * CH2 + lane));
    int cell_next2 = cell_of((ci0 + 2) * CH2 + lane);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int ci = ci0; ci < ci1; ++ci) {
        const int st = (ci - ci0) & 1, c0 = ci * CH2;
        const bool more = ci + 1 < ci1;
        if (more) issue(r_next, st ^ 1, ksn, vsn);
        cp_async_commit();
        r_next = row_of(cell_next2);
        cell_next2 = cell_of((ci + 3) * CH2 + lane);
        cp_async_wait1();
        __syncwarp();
        const int8_t* K = &S.kv[st][warp][0][0][0];
        const int8_t* V = &S.kv[st][warp][1][0][0];
        // q.k over this warp's 64 dims, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b[2];
                b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig)));
                b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig + 8)));
                mma16816(tg, qh[kk], b);
                mma16816(tg, ql[kk], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[st][warp][0][c], s1 = S.sc[st][warp][0][c + 1];
            S.part[warp][gid][c] = tg[0] * s0;
            S.part[warp][gid][c + 1] = tg[1] * s1;
            S.part[warp][gid + 8][c] = tg[2] * s0;
            S.part[warp][gid + 8][c + 1] = tg[3] * s1;
        }
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this warp's 64 dims (as v1)
        {
            float vmax = S.sc[st][warp][1][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH2 / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.sc[st][warp][1][cA] * vup, w1 = S.sc[st][warp][1][cA + 1] * vup,
                            w2 = S.sc[st][warp][1][cB] * vup, w3 = S.sc[st][warp][1][cB + 1] * vup;
                const float p00 = S.p[gid][cA] * w0, p01 = S.p[gid][cA + 1] * w1;
                const float p10 = S.p[gid + 8][cA] * w0, p11 = S.p[gid + 8][cA + 1] * w1;
                const float p02 = S.p[gid][cB] * w2, p03 = S.p[gid][cB + 1] * w3;
                const float p12 = S.p[gid + 8][cB] * w2, p13 = S.p[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 8 + gid;
                    const uint32_t x0 = (uint8_t) V[swz(cA, d)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d)] << 8);
                    const uint32_t x1 = (uint8_t) V[swz(cB, d)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d)] << 8);
                    uint32_t b[2];
                    b[0] = i8x2_to_h2(x0);
                    b[1] = i8x2_to_h2(x1);
                    mma16816(tmp[j], ah, b);
                    mma16816(tmp[j], al, b);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
        if (more) {
            S.sc[st ^ 1][warp][0][lane] = ksn;
            S.sc[st ^ 1][warp][1][lane] = vsn;
        }
        __syncwarp();
    }
    __syncthreads();
    // the split's unnormalized sums and each head row's maximum and sum (the merge rescales and divides)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = dim0 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pacc + (size_t) gid * HD + d) = make_float2(acc[j][0], acc[j][1]);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(pacc + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2], acc[j][3]);
    }
    if (t < G) { pml[2 * t] = S.mrow[t]; pml[2 * t + 1] = S.lsum[t]; }
}

// the splits of each (query, head) merged with the log-sum-exp rescale (base 2, as the kernel's online softmax), in
// split order; a block per (query, head), a thread per dimension
__global__ void __launch_bounds__(HD) decode_attn_merge_kernel(const float* __restrict__ part, int n_head, int nsp,
                                                               float* __restrict__ attn) {
    const int qi = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t qs = (size_t) qi * nsp * n_head * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsp; ++s) M = fmaxf(M, part[qs + (size_t) s * n_head * (HD + 2) + (size_t) n_head * HD + 2 * h]);
    float L = 0.0f, o = 0.0f;
    for (int s = 0; s < nsp; ++s) {
        const float* ps = part + qs + (size_t) s * n_head * (HD + 2);
        const float m = ps[(size_t) n_head * HD + 2 * h], l = ps[(size_t) n_head * HD + 2 * h + 1];
        const float w = m == -INFINITY ? 0.0f : exp2f(m - M);
        L = fmaf(l, w, L);
        o = fmaf(ps[(size_t) h * HD + d], w, o);
    }
    attn[((size_t) qi * n_head + h) * HD + d] = L > 0.0f ? o * (1.0f / L) : 0.0f;
}



template <int GQ = G>
bool launch_i8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs this on several)
    static int t75[64] = {};     // 1: Turing (the kernel's single-stage layout, Smem2T), 2: not
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!t75[dev]) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        t75[dev] = strata::cc_major_of(major) < 8 ? 1 : 2;   // STRATA_EMULATE_CC counts
    }
    const int bytes = (int) (t75[dev] == 1 ? sizeof(Smem2T) : sizeof(Smem2));
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8_kernel<GQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8_kernel<GQ><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids != nullptr ? ids + q0 * cap : nullptr, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ---- v3 (int8 KV, opt-in STRATA_PROMPT_ATTN_IMMA=1): v2's block, pipeline and online softmax, with both products on
// INT8 tensor cores (mma m16n8k32 s8, int32 accumulation).  K and V enter as the int8 codes they are - no int8 -> fp16
// conversion - and the other operand as THREE 8-bit parts: q per (head, 64-dim group) and p * v_scale per (head, chunk)
// scaled to 127, then X = rint(x * 65536) split exactly into h (signed), l (signed) and m (unsigned) bytes - 24 bits,
// as fine as FP32 itself and finer than the FP16 hi + lo split v2 uses (~22 bits).  Each part's int32 sum is exact; the three meet in
// FP32 as h + (l * 256 + m) / 65536 (m unsigned: a u8 x s8 MMA).  INT8 MMA runs ~3.1x FP16's rate on sm_120 (732 vs 233 measured), so three INT8
// MMAs cost about one FP16 MMA where v2 spends two.  p.v takes each thread's 8 consecutive dims across the 8 n-tiles
// (n-tile j, column n = dim n * 8 + j), so a thread reads 8 bytes of a V row per cell and byte-transposes 4 cells.
__device__ __forceinline__ void imma16832(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// the low part's MMA: unsigned A (m in 0..255), signed B
__device__ __forceinline__ void imma16832_us(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// x (|x| <= 127) as X = rint(x * 65536) = h * 65536 + l * 256 + m exactly: h, l signed bytes, m an unsigned one
__device__ __forceinline__ void split3(float x, int& h, int& l, int& m) {
    const int X = __float2int_rn(x * 65536.0f);
    h = (X + 32768) >> 16;
    const int r = X - (h << 16);   // -32768 .. 32767
    l = r >> 8;                    // -128 .. 127
    m = r & 255;                   // 0 .. 255
}
__device__ __forceinline__ uint32_t pack4(int a, int b, int c, int d) {
    return (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) | ((uint32_t) (d & 0xff) << 24);
}
__device__ __forceinline__ float join3(int h, int l, int m) {   // the parts' exact int32 sums -> h + (l*256 + m)/65536
    return (float) h + (float) ((l << 8) + m) * (1.0f / 65536.0f);
}
// four words of four bytes each (word i = cell i) -> four words of the same byte position across the cells
__device__ __forceinline__ void tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t* o) {
    const uint32_t t0 = __byte_perm(w0, w1, 0x5140), t1 = __byte_perm(w0, w1, 0x7362);
    const uint32_t t2 = __byte_perm(w2, w3, 0x5140), t3 = __byte_perm(w2, w3, 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410);
    o[1] = __byte_perm(t0, t2, 0x7632);
    o[2] = __byte_perm(t1, t3, 0x5410);
    o[3] = __byte_perm(t1, t3, 0x7632);
}

// v3's shared memory: ONE stage of K and one of V per warp (a warp gathers and reads only its own 64-dim slices, so
// reusing a buffer needs only that warp's own order): K(c + 1) is gathered while the block runs softmax(c) and
// p.v(c), V(c + 1) while it runs q.k(c + 1) and softmax(c + 1); and only the 12 real head rows of the partial sums
// and p.  25.5 KB instead of v2's 45.6 KB: three blocks an SM instead of two (one block an SM ran 1.54x slower than
// two - this kernel waits on latency, not on its MMAs).
struct Smem3 {
    int8_t kv[4][2][CH2][64];   // warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[4][2][CH2];        // warp, K/V scale of the cell for the warp's group
    float part[4][G][CH2 + 1];  // q.k per dim group (the 12 head rows)
    float p[G][CH2 + 1];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__global__ void __launch_bounds__(THREADS, 3) prompt_attn_i8v3_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                      const int32_t* __restrict__ ids,
                                                                      const int32_t* __restrict__ steps, int n_kv_heads,
                                                                      int page_size, float scale_log2,
                                                                      float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3& S = *reinterpret_cast<Smem3*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // q: rows gid / gid + 8 (heads; 12..15 are pad), this warp's 64 dims as the A fragments of two k-steps of 32,
    // three 8-bit parts with a scale per (row, 64-dim group)
    uint32_t qa[3][2][4];
    float qinv[2];
    {
        float x[2][2][2][4];   // [row half][k-step][k half][4 dims]
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < G) v = *reinterpret_cast<const float4*>(q + (size_t) row * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {   // a0: row gid, k 0..15 half; a1: row gid + 8; a2: row gid, k 16..31; a3
                const int rh = r & 1, kh = r >> 1;
                int hh[4], ll[4], mm[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) split3(x[rh][ks][kh][e] * up[rh], hh[e], ll[e], mm[e]);
                qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                qa[2][ks][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
            }
    }

    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    // this warp's 64-dim slice of K (kv = 0) or V (1) of the chunk whose rows the lanes hold, and the cells' scales
    auto issue = [&](long long r, int kv) {
        const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.kv[warp][kv][0][0] + swz(cell, pc * 16), pool + off, ok);
        }
        const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
        S.sc[warp][kv][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(sc + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    long long r_nxt = row_of(cell_of(lane));   // chunk 0
    issue(r_nxt, 0);
    cp_async_commit();
    issue(r_nxt, 1);
    cp_async_commit();
    r_nxt = row_of(cell_of(CH2 + lane));       // chunk 1
    int cell_nn = cell_of(2 * CH2 + lane);     // chunk 2
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int8_t* K = &S.kv[warp][0][0][0];
    const int8_t* V = &S.kv[warp][1][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait1();   // K(ci) is in (pending: V(ci))
        __syncwarp();
        // q.k over this warp's 64 dims: n-tile nt holds cells nt * 8 .. + 7 (column n = cell nt * 8 + n)
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                imma16832(ch, qa[0][ks], b);
                imma16832(cl, qa[1][ks], b);
                imma16832_us(cm, qa[2][ks], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[warp][0][c], s1 = S.sc[warp][0][c + 1];
            S.part[warp][gid][c] = join3(ch[0], cl[0], cm[0]) * qinv[0] * s0;
            S.part[warp][gid][c + 1] = join3(ch[1], cl[1], cm[1]) * qinv[0] * s1;
            if (gid + 8 < G) {
                S.part[warp][gid + 8][c] = join3(ch[2], cl[2], cm[2]) * qinv[1] * s0;
                S.part[warp][gid + 8][c + 1] = join3(ch[3], cl[3], cm[3]) * qinv[1] * s1;
            }
        }
        __syncwarp();   // every lane has read K(ci) and its scales
        if (more) issue(r_nxt, 0);
        cp_async_commit();
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): rows 0..11, 8 threads a row (warp 3 idles)
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        cp_async_wait1();   // V(ci) is in (pending: K(ci + 1))
        __syncwarp();
        // p.v over this warp's 64 dims: A = p * v_scale (rows gid / gid + 8, k = the chunk's 32 cells) in three parts
        // scaled per row; B = V (k = cells, n-tile j column n = dim n * 8 + j)
        {
            uint32_t pa[3][4];
            float pinv[2];
            {   // a scale per row: a chunk whose p are all small still gets its 24 bits (one per warp and chunk lost
                // ~3x of the accuracy against FP64)
                float a[4][4], mx[2] = {0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {   // a0: row gid, cells tig * 4 ..; a1: row gid + 8; a2 / a3: cells 16 + ...
                    const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a[r][e] = row < G ? S.p[row][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                        mx[r & 1] = fmaxf(mx[r & 1], a[r][e]);
                    }
                }
                float up[2];
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                    up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                    pinv[rh] = mx[rh] * (1.0f / 127.0f);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(a[r][e] * up[r & 1], hh[e], ll[e], mm[e]);
                    pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa[2][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
            }
            // B: this thread's 8 dims (gid * 8 .. + 7) of cells tig * 4 .. + 3 (b0) and 16 + tig * 4 .. + 3 (b1)
            uint32_t bv[2][8];   // [k half][dim j]
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                    lo[e] = w.x;
                    hi[e] = w.y;
                }
                tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
            }
            __syncwarp();   // every lane has read V(ci) and its scales
            if (more) issue(r_nxt, 1);
            cp_async_commit();
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                const uint32_t b[2] = {bv[0][j], bv[1][j]};
                imma16832(ch, pa[0], b);
                imma16832(cl, pa[1], b);
                imma16832_us(cm, pa[2], b);
                acc[j][0] = fmaf(acc[j][0], a0, join3(ch[0], cl[0], cm[0]) * pinv[0]);
                acc[j][1] = fmaf(acc[j][1], a0, join3(ch[1], cl[1], cm[1]) * pinv[0]);
                acc[j][2] = fmaf(acc[j][2], a1, join3(ch[2], cl[2], cm[2]) * pinv[1]);
                acc[j][3] = fmaf(acc[j][3], a1, join3(ch[3], cl[3], cm[3]) * pinv[1]);
            }
        }
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = gid + 8 < G ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {   // column 2 * tig is dim 16 * tig + j, column 2 * tig + 1 dim 16 * tig + 8 + j
        const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
        attn[(size_t) gid * HD + d0] = acc[j][0] * i0;
        attn[(size_t) gid * HD + d1] = acc[j][1] * i0;
        if (gid + 8 < G) {
            attn[(size_t) (gid + 8) * HD + d0] = acc[j][2] * i1;
            attn[(size_t) (gid + 8) * HD + d1] = acc[j][3] * i1;
        }
    }
}

bool launch_i8v3(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        // the shared-memory side of the L1 split as large as it goes, so three blocks fit an SM
        cudaFuncSetAttribute(prompt_attn_i8v3_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int KV_MODE, bool PF = false, int GQ = G>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE, PF>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_kernel<KV_MODE, PF, GQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_kernel<KV_MODE, PF, GQ><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids != nullptr ? ids + q0 * cap : nullptr, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


// ---- dense causal prompt attention (Qwen3.6: 8 query heads per KV head, no ids) --------------------------------------
// The kernels above run one block per (query, KV head). With a selection that is fine (the 2,051 cells), but in dense
// mode each block reads every cell of the context on its own, so a prompt chunk's time grows with the context: at 150K
// tokens this attention was 93% of a Qwen3.6 prompt (RTX 4070 Ti, fp16 KV, 771 s for 150K tokens). This one gives a
// block 8 neighbouring queries of one KV head: 64 MMA rows (8 queries x 8 heads, no pad rows), warp w the 16 rows of
// queries 2w and 2w+1 over all 256 dims, so a K/V chunk is read once for 8 queries. The softmax runs in registers and
// the q.k accumulator fragments become p.v's A fragments (no score round trip through shared memory). Accuracy as the
// kernels above: q and p as FP16 hi + lo parts; int8 codes enter exactly, the per-64 scales in FP32 (K: on each group's
// q.k partial; V: folded into p, which is scaled by a power of two per chunk and group to keep it in FP16's normal
// range - the accumulator is rescaled by the same power, exactly). cp.async (sm_80+): the next chunk's K loads during
// this chunk's p.v, the next V during the next q.k. STRATA_PROMPT_ATTN_DENSE=0: the per-query kernels (A/B).
constexpr int DQ = 8;     // queries per block
constexpr int DCH = 32;   // cells per chunk

template <int KV_MODE, bool LO = true>   // KV_MODE 0: fp16 K and V; 1: int8 codes + an fp16 scale per 64 values
struct SmemD {
    static constexpr int PIECES = HD * (KV_MODE == 0 ? 2 : 1) / 16;   // 16-byte pieces per K/V row
    uint4 qh[DQ * 8][HD / 8];   // 64 rows; a row's pieces XOR-swizzled by row & 7 (conflict-free ldmatrix)
    uint4 ql[DQ * 8][HD / 8];
    uint4 k[DCH][PIECES];       // a cell's pieces XOR-swizzled by cell & 7
    uint4 v[DCH][PIECES];
    uint2 ksc[DCH];             // int8: the cell's 4 fp16 scales
    uint2 vsc[DCH];
    float qdn[DQ * 8];          // per row: the q prescale taken back out, times log2(e) / 16
};
// LO = false (STRATA_PROMPT_ATTN_FP16ACC): no lo part of q. 49,920 bytes for int8 K/V, so two blocks share an SM's
// 100 KB (the 81 KB above leave one block of 4 warps per SM)
template <int KV_MODE>
struct SmemD<KV_MODE, false> {
    static constexpr int PIECES = HD * (KV_MODE == 0 ? 2 : 1) / 16;
    uint4 qh[DQ * 8][HD / 8];
    uint4 k[DCH][PIECES];
    uint4 v[DCH][PIECES];
    uint2 ksc[DCH];
    uint2 vsc[DCH];
    float qdn[DQ * 8];
};

__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
#if STRATA_PA_SM80
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    (void) r; (void) p;
    __trap();
#endif
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, const void* p) {   // lanes 0-15 give the rows' addresses
#if STRATA_PA_SM80
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
#else
    (void) r; (void) p;
    __trap();
#endif
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
#if STRATA_PA_SM80
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    (void) r; (void) p;
    __trap();
#endif
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem; (void) gmem; (void) valid;
    __trap();
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 8 : 0));
#endif
}
__device__ __forceinline__ void cp_async_wait0() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// p as FP16 hi + lo: hi = (a, b) rounded, lo = what is left
__device__ __forceinline__ void split_h2(float a, float b, uint32_t& hi, uint32_t& lo) {
    hi = pack_h2(a, b);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hi));
    lo = pack_h2(a - f.x, b - f.y);
}

// m16n8k16 with an FP16 accumulator (twice the FP32-accumulator rate on GeForce cards): c[0] = row gid, c[1] = row
// gid + 8, each the columns 2tig and 2tig + 1 as a half2 - the FP32 fragment's layout, two values per register
__device__ __forceinline__ void mma16816_h(uint32_t* c, const uint32_t* a, const uint32_t* b) {
#if STRATA_PA_SM80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
    __trap();
#endif
}
__device__ __forceinline__ void h2_to_f4(const uint32_t* c, float* f) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&c[0]));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&c[1]));
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
}

// PREC (STRATA_PROMPT_ATTN_FP16ACC, opt-in; 0 is the kernel as described above):
//   1: q and p as one FP16 value each (no lo part), FP32 accumulators: half the MMAs.
//   2: as 1, and int8 V: each chunk's p.v (32 cells) in an FP16 accumulator, added to the FP32 sum per chunk. p
//      carries 2^3 / the chunk's largest V scale instead of 2^14, so 32 cells x |code| <= 128 x |p| < 2^3 stays below
//      FP16's 65504.
// (A mode 3 with q.k in an FP16 accumulator too was removed: STRATA_PROMPT_ATTN_FP16ACC=3 and STRATA_ATTN_WINDOW_PREC=3
// run mode 2.) The softmax (max, exp, sum) stays FP32 in every mode. FP16 K/V take mode 1 at most (their values have no
// bound).
// SPLIT (STRATA_ATTN_WINDOW, decode): the cells split into gridDim.z ranges of whole chunks, one block per (query group,
// KV head, range); each block writes its rows' unnormalized sums and (max, sum) to `part` in decode_attn_merge_kernel's
// layout instead of `attn`, and a cell whose page is not resident is masked.  SPLIT = false is the prompt kernel as is.
template <int KV_MODE, int PREC = 0, bool SPLIT = false>
__global__ void __launch_bounds__(THREADS, 1) prompt_attn_dense_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                       const int32_t* __restrict__ steps, int n_q,
                                                                       int n_kv_heads, int page_size, float scale_log2,
                                                                       float* __restrict__ attn,
                                                                       float* __restrict__ part = nullptr) {
    constexpr bool LO = PREC == 0;                    // q and p carry an FP16 lo part
    using Sm = SmemD<KV_MODE, LO>;
    constexpr int GQ = 8, PIECES = Sm::PIECES, ROWB = PIECES * 16;
    static_assert(PREC <= 1 || KV_MODE == 1, "FP16 accumulation needs int8 K/V");
    constexpr int QEXP = 14;                          // q's largest value per row lands near 2^QEXP
    constexpr int VEXP = PREC >= 2 ? 3 : 14;          // p times the V scale stays below 2^VEXP
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Sm& S = *reinterpret_cast<Sm*>(smem_raw);
    const int q0 = blockIdx.x * DQ, kvh = blockIdx.y, n_head = n_kv_heads * GQ;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int rbase = warp * 16;   // this warp's MMA rows: query q0 + 2w (rows 0-7), q0 + 2w + 1 (rows 8-15), by head
    auto width = [&](int i) { return q0 + i < n_q ? __ldg(steps + (size_t) (q0 + i) * kStepCount + kStepWidth) : 0; };
    const int na = width(2 * warp), nb = width(2 * warp + 1);
    int n_max = 0;
#pragma unroll
    for (int i = 0; i < DQ; ++i) n_max = max(n_max, width(i));
    // this block's cells [cb, ce): all of them, or (SPLIT) range blockIdx.z of gridDim.z, in whole chunks
    int cb = 0, ce = n_max;
    if constexpr (SPLIT) {
        const int per = ((n_max + DCH - 1) / DCH + (int) gridDim.z - 1) / (int) gridDim.z;
        cb = min(n_max, (int) blockIdx.z * per * DCH);
        ce = min(n_max, cb + per * DCH);
    }

    auto row_of = [&](int cell) -> long long {
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    // the K (kv 0) or V (kv 1) rows of the chunk at cell c0, cells past the widest query zero-filled
    auto issue = [&](int kv, int c0) {
        const unsigned char* base =
            KV_MODE == 0 ? reinterpret_cast<const unsigned char*>(kv ? p.v_pool : p.k_pool)
                         : reinterpret_cast<const unsigned char*>(kv ? p.v_q : p.k_q);
        uint4(*dst)[PIECES] = kv ? S.v : S.k;
#pragma unroll
        for (int i = t; i < DCH * PIECES; i += THREADS) {
            const int c = i / PIECES, pc = i % PIECES, cell = c0 + c;
            if constexpr (SPLIT) {   // a cell of a page that is not resident reads zeros (and is masked below)
                const long long r = cell < ce ? row_of(cell) : -1;
                cp_async16(&dst[c][pc ^ (c & 7)], base + (r >= 0 ? (size_t) r * ROWB + pc * 16 : 0), r >= 0);
            } else {
            const bool ok = cell < n_max;
            const size_t off = ok ? (size_t) row_of(cell) * ROWB + pc * 16 : 0;
            cp_async16(&dst[c][pc ^ (c & 7)], base + off, ok);
            }
        }
        if constexpr (KV_MODE == 1) {
            if (t < DCH) {
                const int cell = c0 + t;
                if constexpr (SPLIT) {
                    const long long r = cell < ce ? row_of(cell) : -1;
                    cp_async8(kv ? &S.vsc[t] : &S.ksc[t],
                              (kv ? p.v_scale : p.k_scale) + (r >= 0 ? (size_t) r * (HD / KV_Q8_GROUP) : 0), r >= 0);
                } else {
                const bool ok = cell < n_max;
                const size_t off = ok ? (size_t) row_of(cell) * (HD / KV_Q8_GROUP) : 0;
                cp_async8(kv ? &S.vsc[t] : &S.ksc[t], (kv ? p.v_scale : p.k_scale) + off, ok);
                }
            }
        }
    };
    if (cb < ce) {
        issue(0, cb);
        cp_async_commit();
        issue(1, cb);
        cp_async_commit();
    }

    // q: per row, a power of two that puts its largest value near 2^14 (as the kernels above, per row here), then hi + lo
#pragma unroll 1
    for (int r = 0; r < 16; ++r) {
        const int qi = q0 + 2 * warp + (r >> 3), row = rbase + r;
        float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (qi < n_q) {
            const float4* src = reinterpret_cast<const float4*>(q + ((size_t) qi * n_head + kvh * GQ + (r & 7)) * HD) + lane * 2;
            const float4 a = src[0], b = src[1];
            x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        }
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(x[j]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        int e = 0;
        if (m > 0.0f) frexpf(m, &e);   // m < 2^e
        const float up = ldexpf(1.0f, QEXP - e);
        uint4 hi, lo;
        split_h2(x[0] * up, x[1] * up, hi.x, lo.x);
        split_h2(x[2] * up, x[3] * up, hi.y, lo.y);
        split_h2(x[4] * up, x[5] * up, hi.z, lo.z);
        split_h2(x[6] * up, x[7] * up, hi.w, lo.w);
        S.qh[row][lane ^ (row & 7)] = hi;
        if constexpr (LO) S.ql[row][lane ^ (row & 7)] = lo;
        if (lane == 0) S.qdn[row] = ldexpf(scale_log2, e - QEXP);
    }
    __syncwarp();
    const float da = S.qdn[rbase + gid], db = S.qdn[rbase + 8 + gid];

    float acc[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.0f, l_b = 0.0f;   // l: this thread's columns only (summed at the end)
    int ve[4] = {14, 14, 14, 14};   // p.v's scale per V group: p carries 2^ve (int8: 2^ve / the chunk's largest scale)

#pragma unroll 1
    for (int c0 = cb; c0 < ce; c0 += DCH) {
        const bool more = c0 + DCH < ce;
        cp_async_wait1();
        __syncthreads();   // K in
        // q.k: 4 n-tiles of 8 cells x 16 k-steps (hi and lo); int8 per 64-dim group, then times the cell's K scale
        float s[DCH / 8][4];
#pragma unroll
        for (int nt = 0; nt < DCH / 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float tg[DCH / 8][4];
#pragma unroll
            for (int nt = 0; nt < DCH / 8; ++nt) tg[nt][0] = tg[nt][1] = tg[nt][2] = tg[nt][3] = 0.0f;
#pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                const int kk = g * 4 + kq;   // 16-dim step
                uint32_t ah[4], al[4];
                {
                    const int mi = lane >> 3, rr = rbase + (mi & 1) * 8 + (lane & 7), pc = kk * 2 + (mi >> 1);
                    ldsm_x4(ah, &S.qh[rr][pc ^ (rr & 7)]);
                    if constexpr (LO) ldsm_x4(al, &S.ql[rr][pc ^ (rr & 7)]);
                }
                if constexpr (KV_MODE == 0) {
#pragma unroll
                    for (int np = 0; np < DCH / 16; ++np) {   // two n-tiles per ldmatrix
                        const int c = 16 * np + 8 * (lane >> 4) + (lane & 7), pc = kk * 2 + ((lane >> 3) & 1);
                        uint32_t b[4];
                        ldsm_x4(b, &S.k[c][pc ^ (c & 7)]);
                        mma16816(tg[2 * np], ah, b);
                        if constexpr (LO) mma16816(tg[2 * np], al, b);
                        mma16816(tg[2 * np + 1], ah, b + 2);
                        if constexpr (LO) mma16816(tg[2 * np + 1], al, b + 2);
                    }
                } else {
                    const unsigned char* K = reinterpret_cast<const unsigned char*>(&S.k[0][0]);
#pragma unroll
                    for (int nt = 0; nt < DCH / 8; ++nt) {
                        const int c = nt * 8 + gid;
                        const unsigned char* rowp = K + c * ROWB + ((kk ^ (c & 7)) << 4) + 2 * tig;
                        uint32_t b[2];
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(rowp));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(rowp + 8));
                        mma16816(tg[nt], ah, b);
                        if constexpr (LO) mma16816(tg[nt], al, b);
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < DCH / 8; ++nt) {
                float k0 = 1.0f, k1 = 1.0f;
                if constexpr (KV_MODE == 1) {
                    const int c = nt * 8 + 2 * tig;
                    k0 = __half2float(reinterpret_cast<const __half*>(&S.ksc[c])[g]);
                    k1 = __half2float(reinterpret_cast<const __half*>(&S.ksc[c + 1])[g]);
                }
                s[nt][0] = fmaf(tg[nt][0], k0, s[nt][0]);
                s[nt][1] = fmaf(tg[nt][1], k1, s[nt][1]);
                s[nt][2] = fmaf(tg[nt][2], k0, s[nt][2]);
                s[nt][3] = fmaf(tg[nt][3], k1, s[nt][3]);
            }
        }
        __syncthreads();   // every warp is done with K
        if (more) {
            issue(0, c0 + DCH);
            cp_async_commit();
        }
        // online softmax in registers: rows a (gid) and b (gid + 8), this thread's 8 columns, the row's 4 threads
        float alpha_a, alpha_b;
        {
            float mxa = -INFINITY, mxb = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < DCH / 8; ++nt) {
                const int cell = c0 + nt * 8 + 2 * tig;
                if constexpr (SPLIT) {   // a page that is not resident: its cells masked
                    const bool r0 = cell < ce && __ldg(p.page_table + cell / page_size) >= 0;
                    const bool r1 = cell + 1 < ce && __ldg(p.page_table + (cell + 1) / page_size) >= 0;
                    s[nt][0] = r0 && cell < na ? s[nt][0] * da : -INFINITY;
                    s[nt][1] = r1 && cell + 1 < na ? s[nt][1] * da : -INFINITY;
                    s[nt][2] = r0 && cell < nb ? s[nt][2] * db : -INFINITY;
                    s[nt][3] = r1 && cell + 1 < nb ? s[nt][3] * db : -INFINITY;
                } else {
                s[nt][0] = cell < na ? s[nt][0] * da : -INFINITY;
                s[nt][1] = cell + 1 < na ? s[nt][1] * da : -INFINITY;
                s[nt][2] = cell < nb ? s[nt][2] * db : -INFINITY;
                s[nt][3] = cell + 1 < nb ? s[nt][3] * db : -INFINITY;
                }
                mxa = fmaxf(mxa, fmaxf(s[nt][0], s[nt][1]));
                mxb = fmaxf(mxb, fmaxf(s[nt][2], s[nt][3]));
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {
                mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o));
                mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o));
            }
            const float ma = fmaxf(m_a, mxa), mb = fmaxf(m_b, mxb);
            alpha_a = m_a == -INFINITY ? 0.0f : exp2f(m_a - ma);
            alpha_b = m_b == -INFINITY ? 0.0f : exp2f(m_b - mb);
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int nt = 0; nt < DCH / 8; ++nt) {
                s[nt][0] = s[nt][0] == -INFINITY ? 0.0f : exp2f(s[nt][0] - ma);
                s[nt][1] = s[nt][1] == -INFINITY ? 0.0f : exp2f(s[nt][1] - ma);
                s[nt][2] = s[nt][2] == -INFINITY ? 0.0f : exp2f(s[nt][2] - mb);
                s[nt][3] = s[nt][3] == -INFINITY ? 0.0f : exp2f(s[nt][3] - mb);
                sa += s[nt][0] + s[nt][1];
                sb += s[nt][2] + s[nt][3];
            }
            l_a = fmaf(l_a, alpha_a, sa);
            l_b = fmaf(l_b, alpha_b, sb);
            m_a = ma;
            m_b = mb;
        }
        if (more) cp_async_wait1(); else cp_async_wait0();
        __syncthreads();   // V in
        // p.v: 32 n-tiles of 8 dims x 2 k-steps of 16 cells (hi and lo)
#pragma unroll
        for (int g = 0; g < 4; ++g) {   // V scale group: dims [64g, 64g + 64) = n-tiles 8g..8g+7
            float w[2][4] = {{1.f, 1.f, 1.f, 1.f}, {1.f, 1.f, 1.f, 1.f}};   // per k-step: cells 2tig, +1, +8, +9
            int e_new = 14;
            if constexpr (KV_MODE == 1) {
                float vm = fabsf(__half2float(reinterpret_cast<const __half*>(&S.vsc[lane])[g]));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
                e_new = ve[g];
                if (vm > 0.0f) {
                    int e = 0;
                    frexpf(vm, &e);   // vm < 2^e: |scale * 2^(14 - e)| < 2^14
                    e_new = VEXP - e;
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c = ks * 16 + 2 * tig;
                    w[ks][0] = ldexpf(__half2float(reinterpret_cast<const __half*>(&S.vsc[c])[g]), e_new);
                    w[ks][1] = ldexpf(__half2float(reinterpret_cast<const __half*>(&S.vsc[c + 1])[g]), e_new);
                    w[ks][2] = ldexpf(__half2float(reinterpret_cast<const __half*>(&S.vsc[c + 8])[g]), e_new);
                    w[ks][3] = ldexpf(__half2float(reinterpret_cast<const __half*>(&S.vsc[c + 9])[g]), e_new);
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) w[ks][0] = w[ks][1] = w[ks][2] = w[ks][3] = 16384.0f;
            }
            // the chunk's p.v from zero, then added to the running sum in FP32 (the MMA's own accumulation rounds
            // more coarsely: over a long context that drifted ~30x past the kernels above)
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
            uint32_t tmph[8][2];   // PREC 2: the chunk's FP16 accumulator
#pragma unroll
            for (int j = 0; j < 8; ++j) tmph[j][0] = tmph[j][1] = 0u;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t ah[4], al[4];
                split_h2(s[2 * ks][0] * w[ks][0], s[2 * ks][1] * w[ks][1], ah[0], al[0]);
                split_h2(s[2 * ks][2] * w[ks][0], s[2 * ks][3] * w[ks][1], ah[1], al[1]);
                split_h2(s[2 * ks + 1][0] * w[ks][2], s[2 * ks + 1][1] * w[ks][3], ah[2], al[2]);
                split_h2(s[2 * ks + 1][2] * w[ks][2], s[2 * ks + 1][3] * w[ks][3], ah[3], al[3]);
                if constexpr (KV_MODE == 0) {
#pragma unroll
                    for (int jp = 4 * g; jp < 4 * g + 4; ++jp) {   // two n-tiles per ldmatrix
                        const int c = ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, pc = 2 * jp + (lane >> 4);
                        uint32_t b[4];
                        ldsm_x4_t(b, &S.v[c][pc ^ (c & 7)]);
                        float* t0 = tmp[2 * (jp - 4 * g)];
                        float* t1 = tmp[2 * (jp - 4 * g) + 1];
                        mma16816(t0, ah, b);
                        if constexpr (LO) mma16816(t0, al, b);
                        mma16816(t1, ah, b + 2);
                        if constexpr (LO) mma16816(t1, al, b + 2);
                    }
                } else {
                    const unsigned char* V = reinterpret_cast<const unsigned char*>(&S.v[0][0]);
                    const int cA = ks * 16 + 2 * tig, cB = cA + 8;
#pragma unroll
                    for (int j = 8 * g; j < 8 * g + 8; ++j) {
                        const int d = j * 8 + gid;
                        auto at = [&](int c) { return (uint32_t) V[c * ROWB + (((d >> 4) ^ (c & 7)) << 4) + (d & 15)]; };
                        uint32_t b[2];
                        b[0] = i8x2_to_h2(at(cA) | (at(cA + 1) << 8));
                        b[1] = i8x2_to_h2(at(cB) | (at(cB + 1) << 8));
                        if constexpr (PREC >= 2) {
                            mma16816_h(tmph[j - 8 * g], ah, b);
                        } else {
                            mma16816(tmp[j - 8 * g], ah, b);
                            if constexpr (LO) mma16816(tmp[j - 8 * g], al, b);
                        }
                    }
                }
            }
            if constexpr (PREC >= 2) {
#pragma unroll
                for (int j = 0; j < 8; ++j) h2_to_f4(tmph[j], tmp[j]);
            }
            // the running sum: times alpha, moved to this chunk's power of two (exact), plus the chunk's
            const float fa = ldexpf(alpha_a, e_new - ve[g]), fb = ldexpf(alpha_b, e_new - ve[g]);
            ve[g] = e_new;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[8 * g + j][0] = fmaf(acc[8 * g + j][0], fa, tmp[j][0]);
                acc[8 * g + j][1] = fmaf(acc[8 * g + j][1], fa, tmp[j][1]);
                acc[8 * g + j][2] = fmaf(acc[8 * g + j][2], fb, tmp[j][2]);
                acc[8 * g + j][3] = fmaf(acc[8 * g + j][3], fb, tmp[j][3]);
            }
        }
        __syncthreads();   // every warp is done with V
        if (more) {
            issue(1, c0 + DCH);
            cp_async_commit();
        }
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        l_a += __shfl_xor_sync(0xffffffffu, l_a, o);
        l_b += __shfl_xor_sync(0xffffffffu, l_b, o);
    }
    const int qa = q0 + 2 * warp, qb = qa + 1;
    if constexpr (SPLIT) {   // decode_attn_merge_kernel's layout: per query, per range [n_head x HD sums][n_head x (m, l)]
        const int nsp = (int) gridDim.z, h = kvh * GQ + gid;
        auto put = [&](int qi, float m, float l, int half) {
            if (qi >= n_q) return;
            float* ps = part + ((size_t) qi * nsp + blockIdx.z) * n_head * (HD + 2);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
#pragma unroll
                for (int j = 8 * g; j < 8 * g + 8; ++j) {
                    const int d = j * 8 + 2 * tig;
                    *reinterpret_cast<float2*>(ps + (size_t) h * HD + d) =
                        make_float2(ldexpf(acc[j][2 * half], -ve[g]), ldexpf(acc[j][2 * half + 1], -ve[g]));
                }
            }
            if (tig == 0) { ps[(size_t) n_head * HD + 2 * h] = m; ps[(size_t) n_head * HD + 2 * h + 1] = l; }
        };
        put(qa, m_a, l_a, 0);
        put(qb, m_b, l_b, 1);
        return;
    }
    float* oa = attn + ((size_t) qa * n_head + kvh * GQ + gid) * HD;
    float* ob = attn + ((size_t) qb * n_head + kvh * GQ + gid) * HD;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float ia = l_a > 0.0f ? ldexpf(1.0f / l_a, -ve[g]) : 0.0f, ib = l_b > 0.0f ? ldexpf(1.0f / l_b, -ve[g]) : 0.0f;
#pragma unroll
        for (int j = 8 * g; j < 8 * g + 8; ++j) {
            const int d = j * 8 + 2 * tig;
            if (qa < n_q) *reinterpret_cast<float2*>(oa + d) = make_float2(acc[j][0] * ia, acc[j][1] * ia);
            if (qb < n_q) *reinterpret_cast<float2*>(ob + d) = make_float2(acc[j][2] * ib, acc[j][3] * ib);
        }
    }
}

// ---- dense causal prompt attention on INT8 tensor cores (opt-in STRATA_PROMPT_ATTN_DENSE_IMMA=4, int8 K/V) ---------
// prompt_attn_dense_kernel's block (8 queries x 8 heads = 64 MMA rows, warp w the 16 rows of queries 2w and 2w + 1, a
// chunk of 32 cells read once for the 8 queries, the online softmax in registers), with both products as mma
// m16n8k32 s8 (int32 accumulation, exact): K and V enter as their int8 codes - no int8 -> FP16 conversion per warp and
// MMA - and the other operand as two 8-bit parts of X = rint(x * 32766 / bound), a signed high byte and an unsigned
// low one (16 bits, a u8 x s8 MMA for the low part). INT8 MMA runs ~3.1x the FP16-accumulate rate on sm_120 and ~6x
// the FP32-accumulate rate of the default kernel's q.k.
//  - q: scaled per row (its largest |value|); the scale goes onto the scores once, with scale_log2.
//  - q.k: per 64-dim group the two parts' int32 sums join as one integer 256 h + l (one IMAD, exact: |256 h + l| < 2^31
//    for 64 dims) and one I2F, times the cell's K scale.
//  - p * v_scale: quantized per (row, chunk, 64-dim V group) against a bound, the chunk's largest p of the row
//    (exp2(chunk max - running max), from the softmax) times the chunk's largest V scale of the group: p carries QM / its
//    chunk max, v_scale 1 / that largest scale (one MUFU, rcp.approx), and one FMA with the magic number rounds the
//    product; packing by byte permutes. p.v's k dimension is the chunk's cells in the order the q.k accumulator hands
//    them to a thread (k 4t..4t+3 = cells 2t, 2t + 1, 2t + 8, 2t + 9, and the same + 16), so p's A fragments come
//    straight from the softmax registers; V's B fragments are built by each warp from 4 bytes of each of its cells' V
//    rows, byte-transposed. The high parts' p.v sum, times 256, is the low parts' MMA accumulator (the join is a shift).
//  - the running sums are rescaled only when some row's max moved (a warp-uniform test; late in a long prompt it rarely
//    does).
//  - two barriers a chunk: K(c) and the end of p.v(c - 1) meet at one, after which V(c) loads during q.k(c) and the
//    softmax; V(c) and the end of q.k(c) at the other, after which K(c + 1) loads during p.v(c). Warp 0 computes the
//    chunk's 32 row indices once (lane = cell), its page-table load issued a chunk ahead, and keeps them in shared
//    memory for both issues; a thread reads its 4 cells' rows with one 16-byte load (cell c at int (c & 7) * 4 + c / 8)
//    and adds one product per piece. The swizzled shared-memory addresses are 4 per-thread offsets plus constants.
//  - the blocks run the latest queries (the widest rows) first, so the short ones fill the tail, and the last partial
//    wave's items split over the cells (prompt_attn_tail_merge_kernel; STRATA_PROMPT_ATTN_TAIL=0: off).
// Needs int8 KV scales >= 0 (they are amax / 127). 49,920 bytes of shared memory: two blocks an SM.
// Measured on the kernels it replaced (qsa_prompt_attn_parity, RTX 5080, 8192 queries): =2 (the first version: joins by
// two magic-number conversions and an FMA, four barriers a chunk, row addresses per piece) had a row rel L2 against the
// FP32 dense kernel of 8.9e-5 mean at 64K cells (6.3e-4 for STRATA_PROMPT_ATTN_FP16ACC=2) and 92-95 ms per chunk; =3
// (the joins and barriers above) 80-82 ms with the same errors against FP32 and FP64; this kernel (=4) 62.2-62.3 ms
// against =3's 72.9-73.1 at 64K in a later run, errors against FP64 unchanged. =2 and =3 were removed:
// STRATA_PROMPT_ATTN_DENSE_IMMA=2 and =3 run this kernel.
// MMAs with a zero accumulator in (RZ): no register zeroing before the first product of a sum
__device__ __forceinline__ void imma16832_z(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%10,%10,%10};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
#endif
}
__device__ __forceinline__ void imma16832_us_z(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%10,%10,%10};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
#endif
}
// four words whose low 16 bits hold a 16-bit X (a float after the magic-number FMA: x in [0, 32767) plus 1.5 * 2^23
// keeps rint(x) in its low 22 bits) -> the four low bytes (lo) and the four second bytes (hi), word i in byte i
__device__ __forceinline__ void pack_lohi(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t& lo, uint32_t& hi) {
    lo = __byte_perm(__byte_perm(w0, w1, 0x0040), __byte_perm(w2, w3, 0x0040), 0x5410);
    hi = __byte_perm(__byte_perm(w0, w1, 0x0051), __byte_perm(w2, w3, 0x0051), 0x5410);
}

struct SmemDI {
    uint8_t q[2][DQ * 8][HD];   // high and low parts, 64 rows, a row's 16-byte pieces XOR-swizzled by row & 7
    uint8_t k[DCH][HD];         // a cell's 16-byte pieces XOR-swizzled by cell & 7
    uint8_t v[DCH][HD];         // as k
    uint2 ksc[DCH];             // the cell's 4 fp16 scales
    uint2 vsc[DCH];
    int rows[2][DCH];           // the chunk's row index per cell (-1 past the block's widest row), double-buffered
};
// a 1-D grid in block order x + y * groups; with tail_k > 1, blocks from tail_m on share an item tail_k ways, each over
// a range of its chunks, and write unnormalized partials for prompt_attn_tail_merge_kernel
__global__ void __launch_bounds__(THREADS, 2) prompt_attn_dense_imma_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                            const int32_t* __restrict__ steps, int n_q,
                                                                            int n_kv_heads, int page_size, int page_shift,
                                                                            float scale_log2, float* __restrict__ attn,
                                                                            int tail_m, int tail_k, float* __restrict__ tail_part) {
    constexpr int GQ = 8;
    constexpr float QM = 32766.0f;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemDI& S = *reinterpret_cast<SmemDI*>(smem_raw);
    int item = blockIdx.x, split = -1;
    if (tail_k > 1 && item >= tail_m) {
        split = (item - tail_m) % tail_k;
        item = tail_m + (item - tail_m) / tail_k;
    }
    const int n_groups = (n_q + DQ - 1) / DQ;
    const int q0 = (n_groups - 1 - item % n_groups) * DQ, kvh = item / n_groups, n_head = n_kv_heads * GQ;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int rbase = warp * 16;
    auto width = [&](int i) { return q0 + i < n_q ? __ldg(steps + (size_t) (q0 + i) * kStepCount + kStepWidth) : 0; };
    const int na = width(2 * warp), nb = width(2 * warp + 1);
    int n_max = 0;
#pragma unroll
    for (int i = 0; i < DQ; ++i) n_max = max(n_max, width(i));
    int cb = 0, ce = n_max;   // a split block's cells (whole chunks)
    if (split >= 0) {
        const int per = ((n_max + DCH - 1) / DCH + tail_k - 1) / tail_k;
        cb = split * per * DCH < n_max ? split * per * DCH : n_max;
        ce = cb + per * DCH < n_max ? cb + per * DCH : n_max;
    }

    // warp 0's page of cell c0 + lane (-1 past n_max), and its row index into rows[buf]
    auto page_load = [&](int c0) -> int {
        const int cell = c0 + lane;
        return cell < n_max ? __ldg(p.page_table + (page_shift >= 0 ? cell >> page_shift : cell / page_size)) : -1;
    };
    auto rows_store = [&](int c0, int pg, int buf) {
        const int cell = c0 + lane;
        const int in = page_shift >= 0 ? cell & (page_size - 1) : cell % page_size;
        S.rows[buf][(lane & 7) * 4 + (lane >> 3)] = pg < 0 ? -1 : (pg * n_kv_heads + kvh) * page_size + in;
    };
    // the K (kv 0) or V (kv 1) rows of the chunk whose row indices are in rows[buf]: thread t's pieces t % 16 of cells
    // t / 16 + 8 it
    auto issue = [&](int kv, int buf) {
        const unsigned char* base = reinterpret_cast<const unsigned char*>(kv ? p.v_q : p.k_q) + (t & 15) * 16;
        uint8_t* dst = (kv ? &S.v[0][0] : &S.k[0][0]) + (t >> 4) * HD + (((t & 15) ^ ((t >> 4) & 7)) << 4);
        const int4 r4 = *reinterpret_cast<const int4*>(&S.rows[buf][(t >> 4) * 4]);
        const int rr[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
        for (int it = 0; it < 4; ++it)
            cp_async16(dst + it * 8 * HD, base + (size_t) (rr[it] >= 0 ? rr[it] : 0) * HD, rr[it] >= 0);
        if (t < DCH) {
            const int r = S.rows[buf][(t & 7) * 4 + (t >> 3)];
            cp_async8(kv ? &S.vsc[t] : &S.ksc[t], (kv ? p.v_scale : p.k_scale) + (size_t) (r >= 0 ? r : 0) * (HD / KV_Q8_GROUP),
                      r >= 0);
        }
    };
    if (warp == 0) rows_store(cb, page_load(cb), 0);
    __syncthreads();
    if (cb < ce) {
        issue(0, 0);
        cp_async_commit();
    }

    // q per row: X = rint(x * QM / max |x|) as a signed high (X >> 8) and an unsigned low byte (X & 255)
    float qs_a = 0.0f, qs_b = 0.0f;
#pragma unroll 1
    for (int r = 0; r < 16; ++r) {
        const int qi = q0 + 2 * warp + (r >> 3), row = rbase + r;
        float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (qi < n_q) {
            const float4* src = reinterpret_cast<const float4*>(q + ((size_t) qi * n_head + kvh * GQ + (r & 7)) * HD) + lane * 2;
            const float4 a = src[0], b = src[1];
            x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        }
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(x[j]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float up = m > 0.0f ? QM / m : 0.0f;
        uint32_t w[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int hi[4], lo[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int X = __float2int_rn(x[4 * h + e] * up);
                hi[e] = X >> 8;
                lo[e] = X & 255;
            }
            w[0][h] = pack4(hi[0], hi[1], hi[2], hi[3]);
            w[1][h] = pack4(lo[0], lo[1], lo[2], lo[3]);
        }
        const int off = row * HD + (((lane >> 1) ^ (row & 7)) << 4) + (lane & 1) * 8;
        *reinterpret_cast<uint2*>(&S.q[0][0][0] + off) = make_uint2(w[0][0], w[0][1]);
        *reinterpret_cast<uint2*>(&S.q[1][0][0] + off) = make_uint2(w[1][0], w[1][1]);
        if ((r & 7) == gid) {
            const float v = m * (1.0f / QM) * scale_log2;
            if (r < 8) qs_a = v; else qs_b = v;
        }
    }
    __syncwarp();

    float acc[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.0f, l_b = 0.0f;
    // per-thread shared-memory offsets (the loop adds only constants to them). ldmatrix rows of q and K: row & 7 =
    // lane & 7, so piece 2kk + hb XOR row & 7 = 8 (kk >> 2) + (2 (kk & 3) XOR (hb XOR lane & 7)); V's bytes 64g + 8gid + 4jh
    // of cell row c: piece 8 (g >> 1) + ((4 (g & 1) + gid / 2) XOR (c & 7)), c & 7 = 2tig + (j & 1)
    const uint8_t* qrow = &S.q[0][0][0] + (rbase + ((lane >> 3) & 1) * 8 + (lane & 7)) * HD;
    const int krow = ((lane >> 4) * 8 + (lane & 7)) * HD, vrow = 2 * tig * HD;
    int qx[4], kx[4], vx[2][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qx[i] = ((2 * i) ^ ((lane >> 4) ^ (lane & 7))) << 4;
        kx[i] = ((2 * i) ^ (((lane >> 3) & 1) ^ (lane & 7))) << 4;
    }
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int go = 0; go < 2; ++go) vx[e][go] = (((4 * go + (gid >> 1)) ^ ((2 * tig + e) & 7)) << 4) + 8 * (gid & 1);

    int rbuf = 0;   // rows[rbuf] holds this chunk's rows
#pragma unroll 1
    for (int c0 = cb; c0 < ce; c0 += DCH) {
        const bool more = c0 + DCH < ce;
        cp_async_wait0();
        __syncthreads();   // K(c) in; every warp is done with V(c - 1)
        int pgn = -1;   // the next chunk's page (warp 0), loaded during q.k and the softmax
        issue(1, rbuf);
        if (warp == 0 && more) pgn = page_load(c0 + DCH);
        cp_async_commit();
        // q.k: per 64-dim group g, the int32 sums of the two parts (k-steps of 32 dims) for the chunk's 4 n-tiles
        float s[DCH / 8][4];
#pragma unroll
        for (int nt = 0; nt < DCH / 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int ih[DCH / 8][4], il[DCH / 8][4];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kk = g * 2 + ks;   // 32-dim step: pieces 2kk, 2kk + 1
                uint32_t ah[4], al[4];
                const uint8_t* a = qrow + qx[kk & 3] + (kk >> 2) * 128;
                ldsm_x4(ah, a);
                ldsm_x4(al, a + DQ * 8 * HD);
#pragma unroll
                for (int np = 0; np < DCH / 16; ++np) {   // cells 16np ..: n-tiles 2np, 2np + 1
                    uint32_t bq[4];
                    ldsm_x4(bq, &S.k[0][0] + krow + 16 * np * HD + kx[kk & 3] + (kk >> 2) * 128);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        if (ks == 0) {
                            imma16832_z(ih[2 * np + h], ah, bq + 2 * h);
                            imma16832_us_z(il[2 * np + h], al, bq + 2 * h);
                        } else {
                            imma16832(ih[2 * np + h], ah, bq + 2 * h);
                            imma16832_us(il[2 * np + h], al, bq + 2 * h);
                        }
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < DCH / 8; ++nt) {
                const int c = nt * 8 + 2 * tig;
                const float k0 = __half2float(reinterpret_cast<const __half*>(&S.ksc[c])[g]);
                const float k1 = __half2float(reinterpret_cast<const __half*>(&S.ksc[c + 1])[g]);
                // 256 h + l: exact in int32 (|h| <= 64 x 127 x 127, |l| <= 64 x 255 x 127); one rounding in the I2F
                s[nt][0] = fmaf(__int2float_rn(ih[nt][0] * 256 + il[nt][0]), k0, s[nt][0]);
                s[nt][1] = fmaf(__int2float_rn(ih[nt][1] * 256 + il[nt][1]), k1, s[nt][1]);
                s[nt][2] = fmaf(__int2float_rn(ih[nt][2] * 256 + il[nt][2]), k0, s[nt][2]);
                s[nt][3] = fmaf(__int2float_rn(ih[nt][3] * 256 + il[nt][3]), k1, s[nt][3]);
            }
        }
        float alpha_a, alpha_b, pm_a, pm_b;
        {
            float mxa = -INFINITY, mxb = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < DCH / 8; ++nt) {
                const int cell = c0 + nt * 8 + 2 * tig;
                s[nt][0] = cell < na ? s[nt][0] * qs_a : -INFINITY;
                s[nt][1] = cell + 1 < na ? s[nt][1] * qs_a : -INFINITY;
                s[nt][2] = cell < nb ? s[nt][2] * qs_b : -INFINITY;
                s[nt][3] = cell + 1 < nb ? s[nt][3] * qs_b : -INFINITY;
                mxa = fmaxf(mxa, fmaxf(s[nt][0], s[nt][1]));
                mxb = fmaxf(mxb, fmaxf(s[nt][2], s[nt][3]));
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {
                mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o));
                mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o));
            }
            const float ma = fmaxf(m_a, mxa), mb = fmaxf(m_b, mxb);
            alpha_a = m_a == -INFINITY ? 0.0f : exp2f(m_a - ma);
            alpha_b = m_b == -INFINITY ? 0.0f : exp2f(m_b - mb);
            pm_a = mxa == -INFINITY ? 0.0f : exp2f(mxa - ma);   // the chunk's largest p of the row
            pm_b = mxb == -INFINITY ? 0.0f : exp2f(mxb - mb);
            // p / pm * QM in [0, QM]: exp2 of the score minus the chunk's max (an empty row: all 0), times QM
            const float fa = mxa == -INFINITY ? 0.0f : mxa, fb = mxb == -INFINITY ? 0.0f : mxb;
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int nt = 0; nt < DCH / 8; ++nt) {
                s[nt][0] = exp2f(s[nt][0] - fa);   // -inf -> 0
                s[nt][1] = exp2f(s[nt][1] - fa);
                s[nt][2] = exp2f(s[nt][2] - fb);
                s[nt][3] = exp2f(s[nt][3] - fb);
                sa += s[nt][0] + s[nt][1];
                sb += s[nt][2] + s[nt][3];
                s[nt][0] *= QM; s[nt][1] *= QM; s[nt][2] *= QM; s[nt][3] *= QM;
            }
            l_a = fmaf(l_a, alpha_a, sa * pm_a);
            l_b = fmaf(l_b, alpha_b, sb * pm_b);
            m_a = ma;
            m_b = mb;
        }
        // the running sums times alpha, unless every row of the warp kept its max
        if (!__all_sync(0xffffffffu, alpha_a == 1.0f && alpha_b == 1.0f)) {
#pragma unroll
            for (int j = 0; j < HD / 8; ++j) {
                acc[j][0] *= alpha_a; acc[j][1] *= alpha_a;
                acc[j][2] *= alpha_b; acc[j][3] *= alpha_b;
            }
        }
        // the next chunk's rows: read after the barrier below (K) and the next one (V)
        if (warp == 0 && more) rows_store(c0 + DCH, pgn, rbuf ^ 1);
        cp_async_wait0();
        __syncthreads();   // V(c) in; every warp is done with K(c)
        if (more) {
            issue(0, rbuf ^ 1);
            cp_async_commit();
        }
        rbuf ^= 1;
        // the chunk's largest V scale per group (lane = cell)
        __half2 vm01, vm23;
        {
            const uint2 mine = S.vsc[lane];
            uint32_t x0 = mine.x & 0x7fff7fffu, x1 = mine.y & 0x7fff7fffu;
            vm01 = *reinterpret_cast<__half2*>(&x0);
            vm23 = *reinterpret_cast<__half2*>(&x1);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                vm01 = __hmax2(vm01, __shfl_xor_sync(0xffffffffu, vm01, o));
                vm23 = __hmax2(vm23, __shfl_xor_sync(0xffffffffu, vm23, o));
            }
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float vmax = g == 0 ? __low2float(vm01) : g == 1 ? __high2float(vm01) : g == 2 ? __low2float(vm23) : __high2float(vm23);
            float iv;   // within 1 ulp: v_scale * iv <= 1 + 2^-22, p * v_scale * iv still rounds to <= QM
#if STRATA_PA_SM80
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(iv) : "f"(vmax));
#else
            iv = 1.0f / vmax;   // AMD (the kernel is not launched there) and pre-sm_80 builds
#endif
            iv = vmax > 0.0f ? iv : 0.0f;
            const float ra = pm_a * vmax * (1.0f / QM), rb = pm_b * vmax * (1.0f / QM);
            // a[0]: row a, cells 2t, 2t+1, 2t+8, 2t+9; a[1]: row b; a[2], a[3]: + 16. The scales are amax / 127 (>= 0),
            // so p / pm * QM * v_scale / vmax lies in [0, QM]; the magic-number FMA rounds it to an integer in the float's
            // low bits (byte 0 the low part, byte 1 the high)
            uint32_t ah[4], al[4];
            {
                uint32_t w[DCH / 8][4];
#pragma unroll
                for (int nt = 0; nt < DCH / 8; ++nt) {
                    const int c = nt * 8 + 2 * tig;
                    const float v0 = __half2float(reinterpret_cast<const __half*>(&S.vsc[c])[g]) * iv;
                    const float v1 = __half2float(reinterpret_cast<const __half*>(&S.vsc[c + 1])[g]) * iv;
                    w[nt][0] = __float_as_uint(fmaf(s[nt][0], v0, 12582912.0f));
                    w[nt][1] = __float_as_uint(fmaf(s[nt][1], v1, 12582912.0f));
                    w[nt][2] = __float_as_uint(fmaf(s[nt][2], v0, 12582912.0f));
                    w[nt][3] = __float_as_uint(fmaf(s[nt][3], v1, 12582912.0f));
                }
                pack_lohi(w[0][0], w[0][1], w[1][0], w[1][1], al[0], ah[0]);
                pack_lohi(w[0][2], w[0][3], w[1][2], w[1][3], al[1], ah[1]);
                pack_lohi(w[2][0], w[2][1], w[3][0], w[3][1], al[2], ah[2]);
                pack_lohi(w[2][2], w[2][3], w[3][2], w[3][3], al[3], ah[3]);
            }
            // n-tiles 4jh .. 4jh + 3 (dims 64g + 8gid + 4jh ..): their B fragments from 4 bytes of each of the thread's
            // cells (16kh + 2tig + (j & 1) + 8 (j >> 1)), byte-transposed
#pragma unroll
            for (int jh = 0; jh < 2; ++jh) {
                uint32_t bk[2][4];   // [k half][n-tile]
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t w4[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        w4[j] = *reinterpret_cast<const uint32_t*>(&S.v[0][0] + vrow + (16 * kh + (j & 1) + (j >> 1) * 8) * HD +
                                                                   vx[j & 1][g & 1] + (g >> 1) * 128 + 4 * jh);
                    tr4x4(w4[0], w4[1], w4[2], w4[3], bk[kh]);
                }
                // per n-tile: the high parts' sum times 256 as the accumulator of the low parts' MMA - one int32
                // 256 h + l (exact: |h| <= 32 x 127 x 127, |l| <= 32 x 255 x 127), one I2F
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t bb[2] = {bk[0][j], bk[1][j]};
                    int x[4];
                    imma16832_z(x, ah, bb);
                    x[0] <<= 8; x[1] <<= 8; x[2] <<= 8; x[3] <<= 8;
                    imma16832_us(x, al, bb);
                    const int jj = 8 * g + 4 * jh + j;
                    acc[jj][0] = fmaf(__int2float_rn(x[0]), ra, acc[jj][0]);
                    acc[jj][1] = fmaf(__int2float_rn(x[1]), ra, acc[jj][1]);
                    acc[jj][2] = fmaf(__int2float_rn(x[2]), rb, acc[jj][2]);
                    acc[jj][3] = fmaf(__int2float_rn(x[3]), rb, acc[jj][3]);
                }
            }
        }
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        l_a += __shfl_xor_sync(0xffffffffu, l_a, o);
        l_b += __shfl_xor_sync(0xffffffffu, l_b, o);
    }
    const int qa = q0 + 2 * warp, qb = qa + 1;
    float* oa = attn + ((size_t) qa * n_head + kvh * GQ + gid) * HD;
    float* ob = attn + ((size_t) qb * n_head + kvh * GQ + gid) * HD;
    float ia = l_a > 0.0f ? 1.0f / l_a : 0.0f, ib = l_b > 0.0f ? 1.0f / l_b : 0.0f;
    if (split >= 0) {   // the partial: rows 16 warp + gid (query a) and + 8 (query b), the sums as they are, (m, l)
        const int slot = (int) blockIdx.x - tail_m, n_slots = (int) gridDim.x - tail_m;
        oa = tail_part + ((size_t) slot * 64 + 16 * warp + gid) * HD;
        ob = oa + 8 * HD;
        ia = ib = 1.0f;
        if (tig == 0) {
            float* ml = tail_part + (size_t) n_slots * 64 * HD + ((size_t) slot * 64 + 16 * warp + gid) * 2;
            ml[0] = m_a; ml[1] = l_a; ml[16] = m_b; ml[17] = l_b;
        }
    }
    // acc[8g + j]: columns 2tig, 2tig + 1 = dims 64g + 16tig + j, + 8
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int d = 64 * g + 16 * tig + 8 * e;
            const float* A = &acc[8 * g][0];
            if (qa < n_q) {
                *reinterpret_cast<float4*>(oa + d) = make_float4(A[0 + e] * ia, A[4 + e] * ia, A[8 + e] * ia, A[12 + e] * ia);
                *reinterpret_cast<float4*>(oa + d + 4) = make_float4(A[16 + e] * ia, A[20 + e] * ia, A[24 + e] * ia, A[28 + e] * ia);
            }
            if (qb < n_q) {
                *reinterpret_cast<float4*>(ob + d) = make_float4(A[2 + e] * ib, A[6 + e] * ib, A[10 + e] * ib, A[14 + e] * ib);
                *reinterpret_cast<float4*>(ob + d + 4) = make_float4(A[18 + e] * ib, A[22 + e] * ib, A[26 + e] * ib, A[30 + e] * ib);
            }
        }
}


// STRATA_PROMPT_ATTN_DENSE_IMMA=4's tail: the partials of the items split over the last wave's blocks, combined per
// output row (block: item, row = 8 query + head; thread: dim) with the log-sum-exp weights
__global__ void __launch_bounds__(HD) prompt_attn_tail_merge_kernel(const float* __restrict__ part, int tail_m, int tail_k,
                                                                    int n_q, int n_kv_heads, float* __restrict__ attn) {
    constexpr int GQ = 8;
    const int n_groups = (n_q + DQ - 1) / DQ, item = tail_m + (int) blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const int q0 = (n_groups - 1 - item % n_groups) * DQ, kvh = item / n_groups, qi = q0 + row / 8;
    if (qi >= n_q) return;
    const int n_slots = (int) gridDim.x * tail_k, s0 = (int) blockIdx.x * tail_k;
    const float* ml = part + (size_t) n_slots * 64 * HD;
    float mx = -INFINITY;
    for (int sp = 0; sp < tail_k; ++sp) mx = fmaxf(mx, ml[((size_t) (s0 + sp) * 64 + row) * 2]);
    float l = 0.0f, o = 0.0f;
    for (int sp = 0; sp < tail_k; ++sp) {
        const float m = ml[((size_t) (s0 + sp) * 64 + row) * 2];
        const float w = m == -INFINITY ? 0.0f : exp2f(m - mx);
        l = fmaf(w, ml[((size_t) (s0 + sp) * 64 + row) * 2 + 1], l);
        o = fmaf(w, part[((size_t) (s0 + sp) * 64 + row) * HD + d], o);
    }
    attn[((size_t) qi * n_kv_heads * GQ + kvh * GQ + row % 8) * HD + d] = l > 0.0f ? o / l : 0.0f;
}

bool launch_dense_imma(const float* q, const QsaAttnPools& pools, const int32_t* steps, const QsaShapes& s, float* attn,
                       int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};   // per device, as launch_dense
    static int per_sm[64] = {};   // blocks an SM
    static float* tail_buf[64] = {};   // the tail's partials (per device; one prompt stream a device)
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(SmemDI);
    if (dev < 0 || dev >= 64 || n_q > (int64_t) 0x7fffffff - DQ) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_dense_imma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        // all of the SM's shared memory for blocks, so two fit (a hint; ignored if refused)
        if (cudaFuncSetAttribute(prompt_attn_dense_imma_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 (int) cudaSharedmemCarveoutMaxShared) != cudaSuccess)
            cudaGetLastError();
        {
            int nb = 0, sms = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, prompt_attn_dense_imma_kernel, THREADS, bytes) == cudaSuccess &&
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
                per_sm[dev] = nb * sms;   // the blocks of one wave
            cudaGetLastError();
        }
        attr[dev] = true;
    }
    int shift = -1;   // the page size's log2 when it is a power of two
    for (int b = 0; b < 31; ++b)
        if (s.page_size == ((int64_t) 1 << b)) shift = b;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const int groups = (int) ((n_q + DQ - 1) / DQ);
    // the last partial wave's items (the shortest rows: the blocks run widest first) split over the cells so the wave
    // is full: T items, each over k = wave / T blocks (STRATA_PROMPT_ATTN_TAIL=0: off, read per call)
    const int64_t items = (int64_t) groups * s.n_head_kv, wave = per_sm[dev];
    const char* te = std::getenv("STRATA_PROMPT_ATTN_TAIL");
    int64_t tail_m = 0, k = 1;
    bool split = false;
    if (wave > 0 && !(te && te[0] == '0')) {
        const int64_t T = items % wave;
        k = T > 0 ? wave / T : 0;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (T > 0 && k >= 2 && cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
            if (!tail_buf[dev] && cudaMalloc(&tail_buf[dev], (size_t) wave * 64 * (HD + 2) * sizeof(float)) != cudaSuccess) {
                tail_buf[dev] = nullptr;
                per_sm[dev] = 0;   // no room: no split from now on
            }
            if (tail_buf[dev]) { tail_m = items - T; split = true; }
        }
        cudaGetLastError();
    }
    if (!split) k = 1;
    const int64_t T = items - tail_m, grid = split ? tail_m + T * k : items;
    prompt_attn_dense_imma_kernel<<<dim3((unsigned) grid), THREADS, bytes, st>>>(
        q, pools, steps, (int) n_q, (int) s.n_head_kv, (int) s.page_size, shift, scale_log2, attn, (int) tail_m, (int) k,
        tail_buf[dev]);
    if (split)
        prompt_attn_tail_merge_kernel<<<dim3((unsigned) T, 64), HD, 0, st>>>(tail_buf[dev], (int) tail_m, (int) k, (int) n_q,
                                                                             (int) s.n_head_kv, attn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (dense imma): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int KV_MODE, int PREC = 0>
bool launch_dense(const float* q, const QsaAttnPools& pools, const int32_t* steps, const QsaShapes& s, float* attn,
                  int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(SmemD<KV_MODE, PREC == 0>);
    if (dev < 0 || dev >= 64 || n_q > (int64_t) 0x7fffffff - DQ) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_dense_kernel<KV_MODE, PREC>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        // the reduced-precision modes: all of the SM's shared memory for blocks, so two fit (a hint; ignored if refused)
        if (PREC > 0 &&
            cudaFuncSetAttribute(prompt_attn_dense_kernel<KV_MODE, PREC>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 (int) cudaSharedmemCarveoutMaxShared) != cudaSuccess)
            cudaGetLastError();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    prompt_attn_dense_kernel<KV_MODE, PREC><<<dim3((unsigned) ((n_q + DQ - 1) / DQ), (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
        q, pools, steps, (int) n_q, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (dense): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// PR #600: compiled only into the experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON), the one build that runs on a
// Volta card; the ready-made engine has none of it (no extra kernels to load, the same code as before).
#if defined(STRATA_EXPERIMENTAL_SM60)
// ---- sm_70 (Volta): v1's structure on mma.m8n8k4 ------------------------------------------------------------------
// Volta's tensor cores only have m8n8k4 (FP16 in, FP32 accumulate): per warp FOUR independent 8x8x4 products, one per
// quad-pair (QP q = lanes 4q..4q+3 and 4q+16..4q+19; thread j = (lane & 3) + 4 * (lane >> 4) within it). Layout, measured on
// a V100 (tools-free microtest, and equal to turbomind's SM70_MMA_884): the thread holds row j of A (k 0..3 as two
// registers) and column j of B (k 0..3); C register i is row (lane & 1) + 4 * (lane >> 4) + 2 * ((i >> 1) & 1),
// column (lane & 2) + 4 * (i >> 2) + (i & 1) of its QP's 8x8 tile.
//   q.k: warp w owns dims [64w, 64w+64) = int8 scale group w; QP q takes cells 8q..8q+7 of the 32-cell chunk; 16 k-steps
//        of 4 dims, two 8-row blocks (12 heads + 4 zero rows), q as hi + lo halves. The warp's partial (times the
//        cells' K scale) goes to S.part[w]; the softmax adds the four groups in a fixed order (deterministic).
//   p.v: warp w owns dims [64w, 64w+64) again; QP q takes the 16 dims 64w+16q.. (two n-tiles of 8); k = the 32 cells in
//        steps of 4; p carries the V scale (as v1) and is split into hi + lo halves.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define STRATA_PA_VOLTA 1
#else
#define STRATA_PA_VOLTA 0
#endif

__device__ __forceinline__ void mma884(float* c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if STRATA_PA_VOLTA
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    __trap();   // m8n8k4 is a Volta instruction; the host only launches this kernel on sm_70
#endif
}

template <int KV_MODE>
struct Smem70 {
    using KElem = typename std::conditional<KV_MODE == 0, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1, int8_t, __half>::type;
    static constexpr int KROW = KV_MODE == 0 ? HD + 8 : HD + 16;
    static constexpr int VROW = KV_MODE == 1 ? HD + 16 : HD + 8;
    __half qh[16][QS];
    __half ql[16][QS];
    KElem k[CH][KROW];
    VElem v[CH][VROW];
    float ks[CH][4];
    float vs[CH][4];
    float part[4][16][CH + 4];   // q.k per dim group (scaled by the cell's K scale)
    float s[16][CH + 4];         // the chunk's probabilities
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[2][CH];        // double-buffered pool rows: the next chunk's lookups hide under p.v
};

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) prompt_attn_v70_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ steps, int n_kv_heads,
                                                                  int page_size, float scale_log2,
                                                                  float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem70<KV_MODE>& S = *reinterpret_cast<Smem70<KV_MODE>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);   // quad-pair, thread within it
    const int crow = (lane & 1) + 4 * (lane >> 4);                        // C row of register 0 (+2 per register pair)
    const int ccol = lane & 2;                                           // C column of register 0 (+4 per half, +1 per reg)

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[2][2][8];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[rb][nt][i] = 0.0f;

    // the pool rows of a chunk: -1 past the selection and for a page the KV streaming left non-resident (the
    // decode kernel masks those, so this kernel does too).  Chunk 0's rows fill one buffer here; every later
    // chunk's lookups fill the other just before the previous p.v, where their global latency hides.
    int rbuf = 0;
    if (t < CH) {
        long long r = -1;
        if (t < min(CH, n)) {
            const int cell = ids[t];
            const long long page = (long long) p.page_table[cell / page_size];
            r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        S.row[0][t] = r;
    }
    for (int c0 = 0; c0 < n; c0 += CH, rbuf ^= 1) {
        const int nh = min(CH, n - c0);
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            constexpr int KPT = (CH * KPIECES + THREADS - 1) / THREADS;
            static_assert((CH * KPIECES) % THREADS == 0, "the staging pieces divide evenly");
            // issue every global load of a thread before any of its stores: they then overlap each other instead
            // of paying the HBM latency one at a time
            uint4 kx[KPT];
            int kc[KPT], kp[KPT];
#pragma unroll
            for (int s = 0; s < KPT; ++s) {
                const int i = t + s * THREADS;
                kc[s] = i / KPIECES; kp[s] = i % KPIECES;
                const long long r = S.row[rbuf][kc[s]];
                kx[s] = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx[s] = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + kp[s]);
                    else   // modes 1 and 3: the K side is INT8
                        kx[s] = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + kp[s]);
                }
            }
#pragma unroll
            for (int s = 0; s < KPT; ++s)
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.k[kc[s]][0]) + kp[s] * 16) = kx[s];
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[rbuf][c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
                constexpr int VPT = (CH * VPIECES + THREADS - 1) / THREADS;
                static_assert((CH * VPIECES) % THREADS == 0, "the staging pieces divide evenly");
                uint4 vx[VPT];
                int vc[VPT], vp[VPT];
#pragma unroll
                for (int s = 0; s < VPT; ++s) {
                    const int i = t + s * THREADS;
                    vc[s] = i / VPIECES; vp[s] = i % VPIECES;
                    const long long r = S.row[rbuf][vc[s]];
                    vx[s] = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx[s] = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + vp[s]);
                        else
                            vx[s] = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + vp[s]);
                    }
                }
#pragma unroll
                for (int s = 0; s < VPT; ++s)
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.v[vc[s]][0]) + vp[s] * 16) = vx[s];
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[rbuf][c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        // scores: warp w = dim group w (64 dims), QP q = cells 8q..8q+7. The hi and lo halves of q accumulate in
        // separate m8n8k4 chains (tg, tgl), added in FP32 at the end: Volta's tensor cores truncate as they
        // accumulate, and in one chain behind the hi products most of the lo half was lost (error vs FP64 at 32K
        // 5.1e-6 -> 2.3e-6, the FP32 kernel's level). The same for p.v below.
        {
            float tg[2][8], tgl[2][8];
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int i = 0; i < 8; ++i) tg[rb][i] = tgl[rb][i] = 0.0f;
            const int cell_b = qp * 8 + jj;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int d0 = warp * 64 + ks * 4;
                uint32_t b0, b1;
                if constexpr (KV_MODE != 0) {   // modes 1 and 3: the K side is INT8 codes, exact in FP16
                    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&S.k[cell_b][d0]);
                    b0 = i8x2_to_h2(raw & 0xffffu);
                    b1 = i8x2_to_h2(raw >> 16);
                } else {
                    const uint2 raw = *reinterpret_cast<const uint2*>(&S.k[cell_b][d0]);
                    b0 = raw.x;
                    b1 = raw.y;
                }
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const uint2 ah = *reinterpret_cast<const uint2*>(&S.qh[rb * 8 + jj][d0]);
                    const uint2 al = *reinterpret_cast<const uint2*>(&S.ql[rb * 8 + jj][d0]);
                    mma884(tg[rb], ah.x, ah.y, b0, b1);
                    mma884(tgl[rb], al.x, al.y, b0, b1);
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = rb * 8 + crow + 2 * ((i >> 1) & 1);
                    const int cell = qp * 8 + ccol + 4 * (i >> 2) + (i & 1);
                    S.part[warp][row][cell] = (tg[rb][i] + tgl[rb][i]) * S.ks[cell][warp];
                }
        }
        __syncthreads();
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = sub * PER + j;
                const float sum4 = ((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c];
                x[j] = c < nh ? sum4 * qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64) (int8 scale group w), QP q its 16 dims 64w+16q..; the V scale is folded
        // into p relative to the chunk's largest, times 2^14 (as v1)
        {
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, S.vs[c][warp]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[2][2][8], tmpl[2][2][8];   // the hi and lo halves of p in separate chains (see the scores)
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[rb][nt][i] = tmpl[rb][nt][i] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 4; ++ks) {
                const int c0 = ks * 4;
                float w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) w[e] = S.vs[c0 + e][warp] * vup;
                uint2 ah[2], al[2];
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const float4 pv = *reinterpret_cast<const float4*>(&S.s[rb * 8 + jj][c0]);
                    const float p0 = pv.x * w[0], p1 = pv.y * w[1], p2 = pv.z * w[2], p3 = pv.w * w[3];
                    ah[rb].x = pack_h2(p0, p1);
                    ah[rb].y = pack_h2(p2, p3);
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ah[rb].x));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&ah[rb].y));
                    al[rb].x = pack_h2(p0 - f01.x, p1 - f01.y);
                    al[rb].y = pack_h2(p2 - f23.x, p3 - f23.y);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int d = warp * 64 + qp * 16 + nt * 8 + jj;
                    uint32_t b0, b1;
                    if constexpr (KV_MODE == 1) {
                        const uint32_t x0 = (uint8_t) S.v[c0][d] | ((uint32_t) (uint8_t) S.v[c0 + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.v[c0 + 2][d] | ((uint32_t) (uint8_t) S.v[c0 + 3][d] << 8);
                        b0 = i8x2_to_h2(x0);
                        b1 = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.v[c0][d], S.v[c0 + 1][d]);
                        const __half2 h1 = __halves2half2(S.v[c0 + 2][d], S.v[c0 + 3][d]);
                        b0 = *reinterpret_cast<const uint32_t*>(&h0);
                        b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    }
#pragma unroll
                    for (int rb = 0; rb < 2; ++rb) {
                        mma884(tmp[rb][nt], ah[rb].x, ah[rb].y, b0, b1);
                        mma884(tmpl[rb][nt], al[rb].x, al[rb].y, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                float a_[2];
                a_[0] = S.alpha[rb * 8 + crow];
                a_[1] = S.alpha[rb * 8 + crow + 2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[rb][nt][i] = fmaf(acc[rb][nt][i], a_[(i >> 1) & 1], (tmp[rb][nt][i] + tmpl[rb][nt][i]) * vdown);
            }
        }
        // the next chunk's pool rows, into the other buffer: the two global lookups per cell hide under p.v
        if (c0 + CH < n && t < CH) {
            long long r = -1;
            const int idx = c0 + CH + t;
            if (idx < n) {
                const int cell = ids[idx];
                const long long page = (long long) p.page_table[cell / page_size];
                r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[rbuf ^ 1][t] = r;
        }
    }
    __syncthreads();
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = rb * 8 + crow + 2 * h;
            if (row >= G) continue;
            const float l = S.lsum[row];
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int i = hh * 4 + h * 2;               // registers i, i+1: row h, columns ccol + 4 * hh + {0, 1}
                    const int d = warp * 64 + qp * 16 + nt * 8 + ccol + 4 * hh;
                    *reinterpret_cast<float2*>(attn + (size_t) row * HD + d) =
                        make_float2(acc[rb][nt][i] * inv, acc[rb][nt][i + 1] * inv);
                }
        }
}

template <int KV_MODE>
bool launch70(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
              const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem70<KV_MODE>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_v70_kernel<KV_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_v70_kernel<KV_MODE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (sm_70): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#else   // AMD, or a build without STRATA_EXPERIMENTAL_SM60: no m8n8k4 kernel (the caller keeps the old one)
template <int KV_MODE>
bool launch70(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*,
              int64_t, cudaStream_t) {
    return false;
}
#endif  // STRATA_EXPERIMENTAL_SM60

int g_pa_imma = -1;   // STRATA_PROMPT_ATTN_IMMA: -1 not read yet; qsa_prompt_attn_set_imma (tests) overrides it
int g_window_small = -1;   // STRATA_ATTN_WINDOW_SMALL: -1 as the variable says; qsa_decode_attn_window_set_small (tests)
constexpr int kWindowSmallMaxT = 4;   // the small-window kernel's largest window (queries)

// Qwen3.6-35B-A3B on Flash-Next's engine path (--pack): 8 query heads per KV head.  ids null = dense (every cell of the
// width): 8 queries per block on sm_80+ with fp16 or int8 K/V (STRATA_PROMPT_ATTN_DENSE=0: the per-query kernels, A/B);
// otherwise the per-query kernels at 8 heads.  Volta and the newer opt-in kernels (IMMA, v2t, the prefetch) are 12-head
// only: false there, and the caller keeps its old kernel.
bool dispatch_g8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, bool turing) {
    constexpr int GQ = 8;
    const char* dn = std::getenv("STRATA_PROMPT_ATTN_DENSE");   // read per call: the parity test switches it
    if (ids == nullptr && !turing && !(dn && dn[0] == '0') && pools.k_q4 == nullptr && pools.v_q4 == nullptr) {
        // STRATA_PROMPT_ATTN_FP16ACC=1|2 (opt-in, read per call as above): the reduced-precision modes of
        // prompt_attn_dense_kernel (PREC there); =3 (a removed mode) runs 2; FP16 K/V take mode 1 for 2
        const char* fa = std::getenv("STRATA_PROMPT_ATTN_FP16ACC");
        const int prec = fa && fa[0] >= '1' && fa[0] <= '3' ? fa[0] - '0' : 0;
        if (pools.k_q && pools.v_q && pools.k_scale && pools.v_scale) {
            // STRATA_PROMPT_ATTN_DENSE_IMMA=4 (opt-in, read per call): both products on INT8 tensor cores, q and
            // p * v_scale in 16-bit parts (prompt_attn_dense_imma_kernel); it takes precedence over FP16ACC. =2 and =3
            // (its removed predecessors) run it too
            const char* im = std::getenv("STRATA_PROMPT_ATTN_DENSE_IMMA");
            if (im && im[0] >= '2' && im[0] <= '4') return launch_dense_imma(q, pools, steps, s, attn, n_q, st);
            if (prec == 1) return launch_dense<1, 1>(q, pools, steps, s, attn, n_q, st);
            if (prec >= 2) return launch_dense<1, 2>(q, pools, steps, s, attn, n_q, st);
            return launch_dense<1>(q, pools, steps, s, attn, n_q, st);
        }
        if (!pools.k_q && pools.k_pool && pools.v_pool) {
            if (prec > 0) return launch_dense<0, 1>(q, pools, steps, s, attn, n_q, st);
            return launch_dense<0>(q, pools, steps, s, attn, n_q, st);
        }
    }
    if (pools.k_q4 != nullptr) {   // Q4_0 K and V (--kv q4_0): mode 4, sm_80+.  STRATA_PROMPT_ATTN_Q4=0: the old kernel
        const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4");
        if ((v != nullptr && v[0] == '0') || turing || pools.v_q4 == nullptr) return false;
        return launch<4, false, GQ>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        return launch<3, false, GQ>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        static const bool v1 = std::getenv("STRATA_PROMPT_ATTN_V1") != nullptr;
        if (v1 || turing) return launch<1, false, GQ>(q, pools, ids, steps, cap, s, attn, n_q, st);
        return launch_i8<GQ>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    return launch<0, false, GQ>(q, pools, ids, steps, cap, s, attn, n_q, st);
}
}  // namespace

// STRATA_QSA_SPLIT_ATTN=1 (the idea of fork Eddoursul fd23d91): the decode attention through the
// prompt path's int8 tensor-core kernel with each query's cells split among up to 20 blocks (one wave), merged with the
// log-sum-exp rescale.  int8 KV on sm_80+ only (false otherwise: the caller keeps qsa_decode_attn_batch).  The
// partials live in the decode scratch (n_q x splits x n_head x (HD + 2) floats, within qsa_decode_attn_scratch_floats).
bool qsa_decode_attn_split(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                           void* stream) {
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table ||
        pools.k_q == nullptr || pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr)
        return false;
    static int cc[64] = {}, sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
        cc[dev] = 10 * major + minor;
    }
    if (cc[dev] < 80) return false;
    static bool attr[64] = {};
    const int bytes = (int) sizeof(Smem2);
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(decode_attn_i8_split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    // splits: up to 20, about two blocks per SM in one wave, never more than the capacity's chunks (the scratch)
    const int64_t chunks_cap = (cap + CH2 - 1) / CH2;
    int64_t nsp = (2 * (int64_t) sms[dev] + n_q * s.n_head_kv - 1) / (n_q * s.n_head_kv);
    nsp = std::max<int64_t>(1, std::min<int64_t>({nsp, 20, chunks_cap}));
    if ((uint64_t) (n_q * nsp * s.n_head * (HD + 2)) > scratch_floats) return false;   // the caller's scratch
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    cudaStream_t st = (cudaStream_t) stream;
    decode_attn_i8_split_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
    decode_attn_merge_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head), HD, 0, st>>>(scratch, (int) s.n_head, (int) nsp, attn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_split: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
namespace {
// STRATA_ATTN_WINDOW_SMALL=1: a verify window of up to 4 queries on INT8 tensor cores, streaming one range of the cells
// per block with K and V read once for the window: prompt_attn_dense_imma_kernel's arithmetic (q and p * v_scale as
// 16-bit high/low byte parts, K and V as their int8 codes, int32 sums) without the window kernel's 64-row blocks, whose
// rows a window of 1-2 queries leaves 3/4 empty. Rows: NT = ceil(T / 2) MMA row tiles, tile rt the 8 heads of queries
// 2rt and 2rt + 1. Four warps share the stream: warp w scores the chunk's cells 8w .. 8w + 7 for every row (one n-tile),
// the scores meet in shared memory, every warp runs the (identical) softmax of all 32 cells, and warp w sums p.v for the
// 64 dims of V group w - a quarter of the accumulators a thread (32 per row tile), so at T <= 2 two blocks an SM.
// K and V of a 32-cell chunk double-buffered by cp.async; a cell past the range, past the row's width or on a page that
// is not resident is masked. Each block writes its rows' unnormalized sums and (max, sum) in decode_attn_merge_kernel's
// layout.
constexpr int SWC = 32;           // cells per chunk
constexpr int D3K = HD + 16;      // K / V row stride in shared memory (8 rows of a 16-byte column: 8 bank groups)
template <int NT>
struct SmemSW {
    uint8_t q[2][16 * NT][HD];
    uint8_t k[2][SWC][D3K];
    uint8_t v[2][SWC][D3K];
    uint2 ksc[2][SWC];
    uint2 vsc[2][SWC];
    float sx[16 * NT][SWC + 8];   // the chunk's scaled scores (log2 units), -inf where masked; rows 8-byte aligned
};

template <int NT>
__global__ void __launch_bounds__(128) decode_attn_window_small_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                       const int32_t* __restrict__ steps, int n_q,
                                                                       int n_kv_heads, int page_size, int page_shift,
                                                                       float scale_log2, float* __restrict__ part) {
    constexpr int GQ = 8;
    constexpr float QM = 32766.0f;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemSW<NT>& S = *reinterpret_cast<SmemSW<NT>*>(smem_raw);
    const int split = blockIdx.x, nsp = gridDim.x, kvh = blockIdx.y, n_head = n_kv_heads * GQ;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    auto width = [&](int i) { return i < n_q ? __ldg(steps + (size_t) i * kStepCount + kStepWidth) : 0; };
    int n_max = 0;
#pragma unroll
    for (int i = 0; i < 2 * NT; ++i) n_max = max(n_max, width(i));
    const int per = ((n_max + SWC - 1) / SWC + nsp - 1) / nsp;
    const int cb = min(n_max, split * per * SWC), ce = min(n_max, cb + per * SWC);

    const int pps = page_shift < 0 || (SWC >> page_shift) > 32 ? 0 : max(1, SWC >> page_shift);
    auto issue = [&](int c0, int b) -> uint32_t {
        int pg0 = 0, pgv = 0;
        if (pps > 0) {
            pg0 = c0 >> page_shift;
            const int last = (ce - 1) >> page_shift;
            pgv = lane < pps && pg0 + lane <= last ? __ldg(p.page_table + pg0 + lane) : -1;
        }
        auto page_of = [&](int cell) -> int {
            if (pps > 0) return __shfl_sync(0xffffffffu, pgv, ((cell >> page_shift) - pg0) & 31);
            return cell < ce ? __ldg(p.page_table + cell / page_size) : -1;
        };
        auto row_of = [&](int page, int cell) -> long long {
            return ((long long) page * n_kv_heads + kvh) * page_size + (pps > 0 ? (cell & (page_size - 1)) : cell % page_size);
        };
#pragma unroll
        for (int i = warp; i < SWC * (HD / 16) / 32; i += 4) {   // cell 2i + lane / 16, piece lane % 16
            const int c = 2 * i + (lane >> 4), pc = lane & 15, cell = c0 + c;
            const int page = page_of(cell);
            const bool ok = cell < ce && page >= 0;
            const size_t off = ok ? (size_t) row_of(page, cell) * HD + pc * 16 : 0;
            cp_async16(&S.k[b][c][pc * 16], p.k_q + off, ok);
            cp_async16(&S.v[b][c][pc * 16], p.v_q + off, ok);
        }
        const int cell = c0 + lane, page = page_of(cell);
        const bool ok = cell < ce && page >= 0;
        if (warp == 0) {
            const size_t off = ok ? (size_t) row_of(page, cell) * (HD / KV_Q8_GROUP) : 0;
            cp_async8(&S.ksc[b][lane], p.k_scale + off, ok);
            cp_async8(&S.vsc[b][lane], p.v_scale + off, ok);
        }
        return __ballot_sync(0xffffffffu, ok);
    };
    uint32_t live[2] = {0u, 0u};
    if (cb < ce) {
        live[0] = issue(cb, 0);
        cp_async_commit();
    }

    // q: warp w quantizes rows 4w .. 4w + 3 of each row tile; row r of tile rt: query 2rt + r / 8, head r % 8
    for (int rr = warp; rr < 16 * NT; rr += 4) {
        const int qi = rr >> 3;
        float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (qi < n_q) {
            const float4* src = reinterpret_cast<const float4*>(q + ((size_t) qi * n_head + kvh * GQ + (rr & 7)) * HD) + lane * 2;
            const float4 a = src[0], b = src[1];
            x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        }
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(x[j]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float up = m > 0.0f ? QM / m : 0.0f;
        uint32_t w[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int hi[4], lo[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int X = __float2int_rn(x[4 * h + e] * up);
                hi[e] = X >> 8;
                lo[e] = X & 255;
            }
            w[0][h] = pack4(hi[0], hi[1], hi[2], hi[3]);
            w[1][h] = pack4(lo[0], lo[1], lo[2], lo[3]);
        }
        const int off = rr * HD + (((lane >> 1) ^ (rr & 7)) << 4) + (lane & 1) * 8;
        *reinterpret_cast<uint2*>(&S.q[0][0][0] + off) = make_uint2(w[0][0], w[0][1]);
        *reinterpret_cast<uint2*>(&S.q[1][0][0] + off) = make_uint2(w[1][0], w[1][1]);
        if (lane == 0) S.sx[rr][SWC] = m * (1.0f / QM) * scale_log2;   // the row's score scale, until the loop
    }
    __syncthreads();
    float qs[NT][2];
    int wa[NT][2];   // the rows' widths (rows gid and gid + 8 of each tile)
#pragma unroll
    for (int rt = 0; rt < NT; ++rt) {
        qs[rt][0] = S.sx[16 * rt + gid][SWC];
        qs[rt][1] = S.sx[16 * rt + 8 + gid][SWC];
        wa[rt][0] = width(2 * rt);
        wa[rt][1] = width(2 * rt + 1);
    }

    float acc[NT][8][4];
#pragma unroll
    for (int rt = 0; rt < NT; ++rt)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[rt][j][0] = acc[rt][j][1] = acc[rt][j][2] = acc[rt][j][3] = 0.0f;
    float mr[NT][2], lr[NT][2];
#pragma unroll
    for (int rt = 0; rt < NT; ++rt) mr[rt][0] = mr[rt][1] = -INFINITY, lr[rt][0] = lr[rt][1] = 0.0f;
    int qx[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qx[i] = ((2 * i) ^ ((lane >> 4) ^ (lane & 7))) << 4;
    // K: this warp's n-tile (cells 8w ..), ldmatrix x2: lanes 0-7 piece 2kk, 8-15 piece 2kk + 1
    const int krow = (8 * warp + (lane & 7)) * D3K + ((lane >> 3) & 1) * 16;
    const int vrow = 2 * tig * D3K + 8 * gid + 64 * warp;

#pragma unroll 1
    for (int c0 = cb, b = 0; c0 < ce; c0 += SWC, b ^= 1) {
        __syncthreads();   // every warp is done with buffer b ^ 1 and with the scores
        if (c0 + SWC < ce) {
            live[b ^ 1] = issue(c0 + SWC, b ^ 1);
            cp_async_commit();
            cp_async_wait1();
        } else {
            cp_async_wait0();
        }
        __syncthreads();   // chunk c0 in
        const uint8_t* Kb = &S.k[b][0][0];
        const uint8_t* Vb = &S.v[b][0][0];
        const uint2* ksc = S.ksc[b];
        const uint2* vsc = S.vsc[b];
        const uint32_t lv = live[b];
        // q.k for this warp's 8 cells, every row tile
        {
            const int c = 8 * warp + 2 * tig, cell = c0 + c;
            const bool r0 = (lv >> c) & 1u, r1 = (lv >> (c + 1)) & 1u;
            const uint2 kc0 = ksc[c], kc1 = ksc[c + 1];
#pragma unroll
            for (int rt = 0; rt < NT; ++rt) {
                const uint8_t* qrow = &S.q[0][0][0] + (16 * rt + ((lane >> 3) & 1) * 8 + (lane & 7)) * HD;
                float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    int ih[4], il[4];
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int kk = g * 2 + ks;
                        uint32_t ah[4], al[4], bq[2];
                        const uint8_t* a = qrow + qx[kk & 3] + (kk >> 2) * 128;
                        ldsm_x4(ah, a);
                        ldsm_x4(al, a + 16 * NT * HD);
                        ldsm_x2(bq, Kb + krow + kk * 32);
                        if (ks == 0) { imma16832_z(ih, ah, bq); imma16832_us_z(il, al, bq); }
                        else { imma16832(ih, ah, bq); imma16832_us(il, al, bq); }
                    }
                    const float k0 = __half2float(reinterpret_cast<const __half*>(&kc0)[g]);
                    const float k1 = __half2float(reinterpret_cast<const __half*>(&kc1)[g]);
                    sc[0] = fmaf(__int2float_rn(ih[0] * 256 + il[0]), k0, sc[0]);
                    sc[1] = fmaf(__int2float_rn(ih[1] * 256 + il[1]), k1, sc[1]);
                    sc[2] = fmaf(__int2float_rn(ih[2] * 256 + il[2]), k0, sc[2]);
                    sc[3] = fmaf(__int2float_rn(ih[3] * 256 + il[3]), k1, sc[3]);
                }
                float* ra = &S.sx[16 * rt + gid][c];
                float* rb = &S.sx[16 * rt + 8 + gid][c];
                ra[0] = r0 && cell < wa[rt][0] ? sc[0] * qs[rt][0] : -INFINITY;
                ra[1] = r1 && cell + 1 < wa[rt][0] ? sc[1] * qs[rt][0] : -INFINITY;
                rb[0] = r0 && cell < wa[rt][1] ? sc[2] * qs[rt][1] : -INFINITY;
                rb[1] = r1 && cell + 1 < wa[rt][1] ? sc[3] * qs[rt][1] : -INFINITY;
            }
        }
        __syncthreads();   // the chunk's scores in
        // V group `warp`: the chunk's largest scale (lane = cell)
        float vmax = fabsf(__half2float(reinterpret_cast<const __half*>(&vsc[lane])[warp]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
        const float iv = vmax > 0.0f ? 1.0f / vmax : 0.0f;
        float vw[4][2];   // this thread's cells' V scales / vmax (cells nt * 8 + 2tig, + 1)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            vw[nt][0] = __half2float(reinterpret_cast<const __half*>(&vsc[nt * 8 + 2 * tig])[warp]) * iv;
            vw[nt][1] = __half2float(reinterpret_cast<const __half*>(&vsc[nt * 8 + 2 * tig + 1])[warp]) * iv;
        }
        uint32_t bk[2][8];   // V's B fragments: [k half][n-tile]
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            uint2 w4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                w4[j] = *reinterpret_cast<const uint2*>(Vb + vrow + (16 * kh + (j & 1) + (j >> 1) * 8) * D3K);
            tr4x4(w4[0].x, w4[1].x, w4[2].x, w4[3].x, &bk[kh][0]);
            tr4x4(w4[0].y, w4[1].y, w4[2].y, w4[3].y, &bk[kh][4]);
        }
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float2 a = *reinterpret_cast<const float2*>(&S.sx[16 * rt + gid][nt * 8 + 2 * tig]);
                const float2 bb = *reinterpret_cast<const float2*>(&S.sx[16 * rt + 8 + gid][nt * 8 + 2 * tig]);
                s[nt][0] = a.x; s[nt][1] = a.y; s[nt][2] = bb.x; s[nt][3] = bb.y;
            }
            float mxa = -INFINITY, mxb = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                mxa = fmaxf(mxa, fmaxf(s[nt][0], s[nt][1]));
                mxb = fmaxf(mxb, fmaxf(s[nt][2], s[nt][3]));
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {
                mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o));
                mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o));
            }
            const float ma = fmaxf(mr[rt][0], mxa), mb = fmaxf(mr[rt][1], mxb);
            const float alpha_a = mr[rt][0] == -INFINITY ? 0.0f : exp2f(mr[rt][0] - ma);
            const float alpha_b = mr[rt][1] == -INFINITY ? 0.0f : exp2f(mr[rt][1] - mb);
            const float pm_a = mxa == -INFINITY ? 0.0f : exp2f(mxa - ma), pm_b = mxb == -INFINITY ? 0.0f : exp2f(mxb - mb);
            const float fa = mxa == -INFINITY ? 0.0f : mxa, fb = mxb == -INFINITY ? 0.0f : mxb;
            float sa = 0.0f, sb = 0.0f;
            uint32_t w[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = exp2f(s[nt][0] - fa);
                s[nt][1] = exp2f(s[nt][1] - fa);
                s[nt][2] = exp2f(s[nt][2] - fb);
                s[nt][3] = exp2f(s[nt][3] - fb);
                sa += s[nt][0] + s[nt][1];
                sb += s[nt][2] + s[nt][3];
                w[nt][0] = __float_as_uint(fmaf(s[nt][0] * QM, vw[nt][0], 12582912.0f));
                w[nt][1] = __float_as_uint(fmaf(s[nt][1] * QM, vw[nt][1], 12582912.0f));
                w[nt][2] = __float_as_uint(fmaf(s[nt][2] * QM, vw[nt][0], 12582912.0f));
                w[nt][3] = __float_as_uint(fmaf(s[nt][3] * QM, vw[nt][1], 12582912.0f));
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {   // every lane of a row the same sum (so every warp writes the same l)
                sa += __shfl_xor_sync(0xffffffffu, sa, o);
                sb += __shfl_xor_sync(0xffffffffu, sb, o);
            }
            lr[rt][0] = fmaf(lr[rt][0], alpha_a, sa * pm_a);
            lr[rt][1] = fmaf(lr[rt][1], alpha_b, sb * pm_b);
            mr[rt][0] = ma;
            mr[rt][1] = mb;
            if (!__all_sync(0xffffffffu, alpha_a == 1.0f && alpha_b == 1.0f)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[rt][j][0] *= alpha_a; acc[rt][j][1] *= alpha_a;
                    acc[rt][j][2] *= alpha_b; acc[rt][j][3] *= alpha_b;
                }
            }
            uint32_t ah[4], al[4];
            pack_lohi(w[0][0], w[0][1], w[1][0], w[1][1], al[0], ah[0]);
            pack_lohi(w[0][2], w[0][3], w[1][2], w[1][3], al[1], ah[1]);
            pack_lohi(w[2][0], w[2][1], w[3][0], w[3][1], al[2], ah[2]);
            pack_lohi(w[2][2], w[2][3], w[3][2], w[3][3], al[3], ah[3]);
            const float ra = pm_a * vmax * (1.0f / QM), rb = pm_b * vmax * (1.0f / QM);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t bb[2] = {bk[0][j], bk[1][j]};
                int x[4];
                imma16832_z(x, ah, bb);
                x[0] <<= 8; x[1] <<= 8; x[2] <<= 8; x[3] <<= 8;
                imma16832_us(x, al, bb);
                acc[rt][j][0] = fmaf(__int2float_rn(x[0]), ra, acc[rt][j][0]);
                acc[rt][j][1] = fmaf(__int2float_rn(x[1]), ra, acc[rt][j][1]);
                acc[rt][j][2] = fmaf(__int2float_rn(x[2]), rb, acc[rt][j][2]);
                acc[rt][j][3] = fmaf(__int2float_rn(x[3]), rb, acc[rt][j][3]);
            }
        }
    }
    // decode_attn_merge_kernel's layout: per query, per range [n_head x HD sums][n_head x (m, l)]; warp w dims 64w ..
    const int h = kvh * GQ + gid;
#pragma unroll
    for (int rt = 0; rt < NT; ++rt)
#pragma unroll
        for (int qw = 0; qw < 2; ++qw) {
            const int qi = 2 * rt + qw;
            if (qi >= n_q) continue;
            float* ps = part + ((size_t) qi * nsp + split) * n_head * (HD + 2);
            const int e2 = 2 * qw;
#pragma unroll
            for (int e = 0; e < 2; ++e) {   // columns 2tig + e: dims 64w + 16tig + 8e + j
                const int d = 64 * warp + 16 * tig + 8 * e;
                *reinterpret_cast<float4*>(ps + (size_t) h * HD + d) =
                    make_float4(acc[rt][0][e2 + e], acc[rt][1][e2 + e], acc[rt][2][e2 + e], acc[rt][3][e2 + e]);
                *reinterpret_cast<float4*>(ps + (size_t) h * HD + d + 4) =
                    make_float4(acc[rt][4][e2 + e], acc[rt][5][e2 + e], acc[rt][6][e2 + e], acc[rt][7][e2 + e]);
            }
            if (warp == 0 && tig == 0) {
                ps[(size_t) n_head * HD + 2 * h] = mr[rt][qw];
                ps[(size_t) n_head * HD + 2 * h + 1] = lr[rt][qw];
            }
        }
}

template <int NT>
bool launch_window_small(const float* q, const QsaAttnPools& pools, const int32_t* steps, const QsaShapes& s, float* scratch,
                         uint64_t scratch_floats, float* attn, int64_t n_q, int sms, cudaStream_t st) {
    static int attr[64] = {};   // per device: blocks an SM (0 not asked yet, -1 refused)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    auto kern = decode_attn_window_small_kernel<NT>;
    const int bytes = (int) sizeof(SmemSW<NT>), threads = 128;
    if (attr[dev] == 0) {
        attr[dev] = -1;
        if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess) {
            if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared) !=
                cudaSuccess)
                cudaGetLastError();
            int nb = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, threads, bytes) == cudaSuccess && nb > 0) attr[dev] = nb;
        }
        cudaGetLastError();
    }
    if (attr[dev] < 0) return false;
    // ranges: one wave of blocks over the KV heads
    const int64_t per_sm = attr[dev];
    int64_t nsp = (per_sm * (int64_t) sms + s.n_head_kv - 1) / s.n_head_kv;
    nsp = std::max<int64_t>(1, std::min<int64_t>(nsp, 65535));
    while (nsp > 1 && (uint64_t) (n_q * nsp * s.n_head * (HD + 2)) > scratch_floats) nsp /= 2;
    if ((uint64_t) (n_q * nsp * s.n_head * (HD + 2)) > scratch_floats) return false;
    int shift = -1;
    for (int b = 0; b < 31; ++b)
        if (s.page_size == ((int64_t) 1 << b)) shift = b;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    kern<<<dim3((unsigned) nsp, (unsigned) s.n_head_kv), threads, bytes, st>>>(q, pools, steps, (int) n_q, (int) s.n_head_kv,
                                                                        (int) s.page_size, shift, scale_log2, scratch);
    decode_attn_merge_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head), HD, 0, st>>>(scratch, (int) s.n_head, (int) nsp,
                                                                                      attn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_window (small): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
// windows of up to kWindowSmallMaxT queries: one or two row tiles
bool launch_window_small_t(const float* q, const QsaAttnPools& pools, const int32_t* steps, const QsaShapes& s, float* scratch,
                           uint64_t scratch_floats, float* attn, int64_t n_q, int sms, cudaStream_t st) {
    switch ((n_q + 1) / 2) {
        case 1: return launch_window_small<1>(q, pools, steps, s, scratch, scratch_floats, attn, n_q, sms, st);
        case 2: return launch_window_small<2>(q, pools, steps, s, scratch, scratch_floats, attn, n_q, sms, st);
        default: return false;
    }
}

template <int PREC>
bool launch_window(const float* q, const QsaAttnPools& pools, const int32_t* steps, const QsaShapes& s, float* scratch,
                   uint64_t scratch_floats, float* attn, int64_t n_q, int sms, cudaStream_t st) {
    static bool attr[64] = {};   // per device
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    const int bytes = (int) sizeof(SmemD<1, PREC == 0>);
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_dense_kernel<1, PREC, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (PREC > 0 && cudaFuncSetAttribute(prompt_attn_dense_kernel<1, PREC, true>,
                                             cudaFuncAttributePreferredSharedMemoryCarveout,
                                             (int) cudaSharedmemCarveoutMaxShared) != cudaSuccess)
            cudaGetLastError();
        attr[dev] = true;
    }
    const int64_t groups = (n_q + DQ - 1) / DQ;
    // ranges: about two waves of blocks (one block per SM at full precision, two in the FP16 modes)
    int64_t nsp = (2 * (int64_t) sms * (PREC > 0 ? 2 : 1) + groups * s.n_head_kv - 1) / (groups * s.n_head_kv);
    nsp = std::max<int64_t>(1, std::min<int64_t>(nsp, 65535));
    while (nsp > 1 && (uint64_t) (n_q * nsp * s.n_head * (HD + 2)) > scratch_floats) nsp /= 2;   // the caller's scratch
    if ((uint64_t) (n_q * nsp * s.n_head * (HD + 2)) > scratch_floats) return false;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    prompt_attn_dense_kernel<1, PREC, true>
        <<<dim3((unsigned) groups, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
            q, pools, steps, (int) n_q, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, scratch);
    decode_attn_merge_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head), HD, 0, st>>>(scratch, (int) s.n_head, (int) nsp,
                                                                                      attn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_window: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
}  // namespace

// STRATA_ATTN_WINDOW=1: a verify window's dense decode attention (Qwen3.6 / qwen35moe, 8 query heads per KV head,
// int8 KV) through prompt_attn_dense_kernel split over the cells: each block holds up to 8 queries x 8 heads of one KV
// head, so a K/V chunk is read once per window instead of once per query, on the int8 tensor-core path (cp.async,
// 16-byte loads, page-contiguous rows), merged with decode_attn_merge_kernel.  STRATA_ATTN_WINDOW_PREC=1|2 picks the
// prompt kernel's FP16 modes (fewer MMAs; =3, a removed mode, runs 2).  The range count follows the SM count and the
// window (launch_window, launch_window_small).
bool qsa_decode_attn_window(const float* q, const QsaAttnPools& pools, const int32_t* steps, const QsaShapes& s,
                            float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q, void* stream) {
    static const int on = [] { const char* v = std::getenv("STRATA_ATTN_WINDOW"); return v != nullptr && std::atoi(v) != 0; }();
    static const int prec = [] { const char* v = std::getenv("STRATA_ATTN_WINDOW_PREC"); return v ? std::atoi(v) : 0; }();
    // STRATA_ATTN_WINDOW_SMALL=1 (opt-in): windows of up to 4 queries on decode_attn_window_small_kernel, any PREC
    // (RTX 5080, 200K cells: 1.7x the window kernel at precision 2 for 1-2 queries, 1.4x for 3-4, about even at 5-6);
    // any value above 1 is 1 (the windows of up to N queries it once picked were removed)
    static const int small_env = [] {
        const char* v = std::getenv("STRATA_ATTN_WINDOW_SMALL");
        return v && std::atoi(v) > 0 ? kWindowSmallMaxT : 0;
    }();
    const bool small = n_q <= (g_window_small >= 0 ? g_window_small : small_env);
    // a lone query at full precision: the decode kernel is as fast (RTX 5080, 200K cells: 1.04 vs 1.10 ms)
    if (!on || n_q <= 0 || n_q > 65535 || (prec == 0 && n_q < 2 && !small)) return false;
    if (s.head_dim != HD || s.n_head_kv <= 0 || s.n_head != 8 * s.n_head_kv || !steps || !pools.page_table || !scratch ||
        pools.k_q == nullptr || pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr || pools.host_k_q != nullptr)
        return false;
    static int cc[64] = {}, sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
        cc[dev] = 10 * major + minor;
    }
    if (cc[dev] < 80) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (small && launch_window_small_t(q, pools, steps, s, scratch, scratch_floats, attn, n_q, sms[dev], st)) return true;
    if (prec == 0 && n_q < 2) return false;
    if (prec == 1) return launch_window<1>(q, pools, steps, s, scratch, scratch_floats, attn, n_q, sms[dev], st);
    if (prec == 2 || prec == 3) return launch_window<2>(q, pools, steps, s, scratch, scratch_floats, attn, n_q, sms[dev], st);
    return launch_window<0>(q, pools, steps, s, scratch, scratch_floats, attn, n_q, sms[dev], st);
}

void qsa_prompt_attn_set_imma(int on) { g_pa_imma = on < 0 ? -1 : (on ? 1 : 0); }
void qsa_decode_attn_window_set_small(int on) { g_window_small = on < 0 ? -1 : on ? kWindowSmallMaxT : 0; }
bool qsa_prompt_attn_matrix_cores_requested() {
    return false;
}

bool qsa_hip_wmma_active() { return qsa_prompt_attn_matrix_cores_requested(); }

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    bool volta = false, turing = false, t75 = false;   // per call, from the CURRENT device (a layer split can mix Turing with newer cards)
    {   // sm_75 or newer: the MMA above compiles for both.  sm_80+ runs the cp.async kernel (launch_i8); Turing has
        // no cp.async, so it runs the v1 kernel (launch<1>, same accuracy, another summation order).  An older card
        // keeps the old kernel.
        // #371: the compute capability with its minor - sm_70 (V100) has no m16n8k8 (the kernels trap below sm_75)
        static int cc[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        if (cc[dev] == 0) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            // STRATA_QSA_WARP=1|attn (an A/B arm): the pre-sm_80 kernels on any card that has the Turing MMA (sm_75
            // and newer), as RTX 20 runs them.  A card below sm_75 has no m16n8k8: its builds hold a __trap() in those
            // kernels, so forcing them there killed the engine ("prefill copy_i32: unspecified launch failure" on a
            // Tesla P100); such a card ignores the switch and keeps the kernel it runs without it.
            const char* w = std::getenv("STRATA_QSA_WARP");
            const int real_cc = 10 * strata::cc_major_of(major) + strata::cc_minor_of(minor);
            cc[dev] = w && (!std::strcmp(w, "1") || !std::strcmp(w, "attn")) && real_cc >= 75 ? 75 : real_cc;
        }
        if (cc[dev] < 70) return false;
        volta = cc[dev] < 75;     // sm_70: the m8n8k4 kernel (STRATA_PA_VOLTA); STRATA_QSA_WARP=1 still forces the old one
        turing = cc[dev] < 80;
        t75 = cc[dev] == 75;      // a Turing card, or one run as such (STRATA_EMULATE_CC=75, STRATA_QSA_WARP=1)
    }
    if (s.n_head_kv > 0 && s.n_head == 8 * s.n_head_kv) {   // Qwen3.6 (above); ids may be null (dense)
        if (s.head_dim != HD || (ids != nullptr && cap <= 0) || !steps || !pools.page_table || volta) return false;
        return dispatch_g8(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream, turing);
    }
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q4 != nullptr) {   // Q4_0 K and V (--kv q4_0): mode 4.  STRATA_PROMPT_ATTN_Q4=0: the old kernel (A/B)
        static const bool q4_off = [] {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4");
            return v != nullptr && v[0] == '0';
        }();
        // Turing runs mode 4 as pairs of m16n8k8 MMAs (another summation order than the FP32 kernel it replaces): manual
        // opt-in STRATA_PROMPT_ATTN_Q4_TC=1 (#1581, c3c: qsa_prompt_attn_parity at 4096/512 and 1500/512 on an RTX 2080 Super).
        static const bool q4_tc = [] {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4_TC");
            return v != nullptr && v[0] == '1';
        }();
        if (q4_off || volta || (turing && !q4_tc) || pools.v_q4 == nullptr) return false;
        return launch<4>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        if (volta) return launch70<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
        return launch<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        // STRATA_PROMPT_ATTN_V1=1 (debug): the first version, same accuracy, another summation order - the control
        // for how far the model amplifies an FP32-level change.  Turing always takes it: v2's cp.async does not
        // exist before sm_80.
        static const bool v1 = std::getenv("STRATA_PROMPT_ATTN_V1") != nullptr;
        if (volta) return launch70<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        // Turing: v2 with register staging instead of cp.async, opt-in (STRATA_PA_V2T=1) until measured
        static const bool v2t = [] { const char* e = std::getenv("STRATA_PA_V2T"); return e != nullptr && e[0] == '1'; }();
        if (v1 || (turing && !v2t)) {
            // #1821 (xrip): v1 with the next chunk's rows prefetched in registers and K/V sharing one buffer (two blocks an
            // SM), the same bits.  STRATA_PA_V1_PREFETCH=0 / 1 forces it off / on; unset: a Turing card with
            // STRATA_SM75_PERF=1.
            static const int pf_env = [] { const char* e = std::getenv("STRATA_PA_V1_PREFETCH"); return e ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
            if (pf_env == 1 || (pf_env < 0 && t75 && strata::sm75_series())) return launch<1, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
            return launch<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        }
        // STRATA_PROMPT_ATTN_IMMA=1 (opt-in, sm_80+): both products on INT8 tensor cores (prompt_attn_i8v3_kernel)
        if (g_pa_imma < 0) {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_IMMA");
            g_pa_imma = v != nullptr && v[0] == '1' ? 1 : 0;
        }
        if (g_pa_imma == 1 && !turing) return launch_i8v3(q, pools, ids, steps, cap, s, attn, n_q, st);
        return launch_i8(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    if (volta) return launch70<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
    return launch<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
}

}  // namespace strata::kernels

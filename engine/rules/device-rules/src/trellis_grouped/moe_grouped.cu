#include <tessera/1/core>
#include <tessera/1/trellis>
using namespace tessera;

#if defined(TESSERA_CUDA)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void dl_cp16(void* smem, const void* gmem, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<uint4*>(smem) = make_uint4(0u, 0u, 0u, 0u);
}
static __device__ __forceinline__ void dl_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
static __device__ __forceinline__ void dl_cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
static __device__ __forceinline__ void dl_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
#else
static __device__ __forceinline__ void dl_cp16(void* smem, const void* gmem, bool pred) {
    *reinterpret_cast<uint4*>(smem) = pred ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0u, 0u, 0u, 0u);
}
static __device__ __forceinline__ void dl_cp_commit() {}
static __device__ __forceinline__ void dl_cp_wait1() {}
static __device__ __forceinline__ void dl_cp_wait0() {}
#endif
#endif


#if defined(TESSERA_CUDA)

#if !defined(DTR_FORCE_FP16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define PTR_GRP_MX8 1
constexpr u32 PTR_GRP_TILE = trellis::MX8_TILE;
#else
#define PTR_GRP_MX8 0
constexpr u32 PTR_GRP_TILE = 512u;
#endif

#ifndef PTR_GRP_MIN_BLOCKS
#define PTR_GRP_MIN_BLOCKS 2
#endif

struct alignas(16) ptr_grp_smem {
    u32 tile_r[64];
    union {
        struct {
            u32 btab[8u * PTR_GRP_TILE];
            u32 wtiles[2][2048];
        } k;
        struct {
            float out[32][128];
        } e;
    } u;
};

static __device__ __forceinline__ void pg_store_frag(u32* tile, u32 row, u32 lane, bool valid,
                                                     const float v[4]) {
#if PTR_GRP_MX8
    (void)valid;
    trellis::store_bfrag_mx8(tile, row, lane, v);
#else
    if (valid) {
        trellis::store_bfrag(tile, row, lane, v);
    } else {
        float z[4] = {};
        trellis::store_bfrag(tile, row, lane, z);
    }
#endif
}

template <u32 K>
static __device__ __forceinline__ void pg_load_w(u32* dst, const u8* gb, bool aligned, u32 tid) {
    if (aligned) {
        dl_cp16(dst + (tid << 2u), gb + (tid << 4u), true);
        if constexpr (K == 3u) {
            if (tid < 128u) dl_cp16(dst + 1024u + (tid << 2u), gb + 4096u + (tid << 4u), true);
        } else if constexpr (K == 4u) {
            dl_cp16(dst + 1024u + (tid << 2u), gb + 4096u + (tid << 4u), true);
        }
        return;
    }
    u32 reg[8];
    trellis::blk_load<K>(gb, tid, false, reg);
    trellis::blk_store<K>(reg, tid, dst);
}

template <u32 K, u32 BOOK>
static __device__ __forceinline__ void pg_run_mma(const u32* wtiles, const u32* btab, u32 j,
                                                  u32 lane, const trellis::word_map& wm,
                                                  float acc[8][4]) {
#if PTR_GRP_MX8
    trellis::blk_mma_mx8<K, BOOK, 8u>(wtiles, btab, j, lane, wm, acc);
#else
    trellis::blk_mma<K, BOOK, 8u>(wtiles, btab + (lane << 1u), 512u, j, lane, wm, acc);
#endif
}

// Groups picked MoE rows by expert into <=64-row tiles.
extern "C" __global__ __launch_bounds__(256) void ptr_grp_plan(
    const u32* ids, u32* plan, u32 rows, u32 count, u32 first) {
    u32 tid = threadIdx.x;
    u32 buckets = count + 1u;
    u32* off = plan + 4u;
    u32* perm = off + buckets;
    u32* meta = perm + rows;

    for (u32 e = tid; e < buckets; e += 256u) off[e] = 0u;
    prim::block_sync();

    for (u32 r = tid; r < rows; r += 256u) {
        u32 raw = ids[r];
        u32 e = (raw >= first && raw < first + count) ? (raw - first) : count;
        atomicAdd(off + e, 1u);
    }
    prim::block_sync();

    if (tid == 0u) {
        u32 running = 0u;
        u32 ntiles = 0u;
        for (u32 e = 0u; e < buckets; e++) {
            u32 cnt = off[e];
            off[e] = running;
            u32 start = running;
            running += cnt;
            for (u32 t = 0u; t < cnt; t += 64u) {
                u32 nr = min(64u, cnt - t);
                meta[ntiles * 3u + 0u] = e;
                meta[ntiles * 3u + 1u] = start + t;
                meta[ntiles * 3u + 2u] = nr;
                ntiles++;
            }
        }
        plan[0] = ntiles;
    }
    prim::block_sync();

    for (u32 r = tid; r < rows; r += 256u) {
        u32 raw = ids[r];
        u32 e = (raw >= first && raw < first + count) ? (raw - first) : count;
        u32 pos = atomicAdd(off + e, 1u);
        perm[pos] = r;
    }
}

template <u32 K, u32 BOOK, bool TURNED>
static __device__ __forceinline__ void pg_body(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, const u32* plan, trellis::y_t* out, u32 rows, u32 n, u32 k,
    u32 count, u32 repeat, u32 first, u32 post, ptr_grp_smem& sm) {
    (void)ids;
    (void)first;
    u32 ob = blockIdx.x;
    u32 tile_id = blockIdx.y;
    if (ob >= (n >> 7u) || tile_id >= plan[0]) return;

    u32 buckets = count + 1u;
    const u32* perm = plan + 4u + buckets;
    const u32* meta = perm + rows;
    u32 e = meta[tile_id * 3u + 0u];
    u32 start = meta[tile_id * 3u + 1u];
    u32 nr = meta[tile_id * 3u + 2u];

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 j = tid >> 5u;
    if (tid < nr) sm.tile_r[tid] = perm[start + tid];
    prim::block_sync();

    if (e >= count) {
        u32 base = (ob << 7u) + (lane << 2u);
        for (u32 row = j; row < nr; row += 8u) {
            u32 r = sm.tile_r[row];
            trellis::store_y4(out + u64(r) * n + base, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
        return;
    }

    if (tid == 0u && ob == 0u) trellis::note_hit(w, e);

    constexpr u32 TB = 32u * K;
    u32 blk_per = k >> 7u;
    bool aligned = (reinterpret_cast<u64>(w + trellis::HEAD) & 15ull) == 0ull;
    bool input_side =
        (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    const u8* gb = trellis::tile_ptr<K>(w, k, n, e, 0u, ob, input_side);
    trellis::word_map wm = trellis::map_word<K>(lane);
    const float* sur = TURNED ? (su + u64(e) * k) : nullptr;

    float acc[8][4];
#pragma unroll
    for (u32 ti = 0u; ti < 8u; ti++) {
        acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    }

    pg_load_w<K>(sm.u.k.wtiles[0], gb, aligned, tid);
    dl_cp_commit();

    for (u32 c0 = 0u; c0 < blk_per; c0++) {
        u32 st = c0 & 1u;
        bool has_nxt = (c0 + 1u < blk_per);
        if (has_nxt) {
            gb += sG;
            pg_load_w<K>(sm.u.k.wtiles[st ^ 1u], gb, aligned, tid);
            dl_cp_commit();
        }
        u32 col = (c0 << 7u) + (lane << 2u);
        float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if constexpr (TURNED) trellis::load4(sur + col, sc);
#pragma unroll
        for (u32 ti = 0u; ti < 8u; ti++) {
            u32 lr = (ti << 3u) + j;
            float v[4] = {};
            if (lr < nr) {
                u32 r = sm.tile_r[lr];
                trellis::load_x4(x + u64(r / repeat) * k + col, v);
                if constexpr (TURNED) {
                    v[0] *= sc[0];
                    v[1] *= sc[1];
                    v[2] *= sc[2];
                    v[3] *= sc[3];
                    trellis::wht128(v, trellis::INV_SQRT128);
                }
            }
            pg_store_frag(sm.u.k.btab + ti * PTR_GRP_TILE, j, lane, lr < nr, v);
        }
        if (has_nxt) {
            dl_cp_wait1();
        } else {
            dl_cp_wait0();
        }
        prim::block_sync();
        pg_run_mma<K, BOOK>(sm.u.k.wtiles[st], sm.u.k.btab, j, lane, wm, acc);
        if (has_nxt) prim::block_sync();
    }

    u32 col = (j << 4u) + (lane >> 2u);
    u32 rc = (lane & 3u) << 1u;
    if constexpr (!TURNED) {
        u32 ob0 = ob << 7u;
#pragma unroll
        for (u32 ti = 0u; ti < 8u; ti++) {
            u32 lr = (ti << 3u) + rc;
            if (lr < nr) {
                u64 base = u64(sm.tile_r[lr]) * n + ob0 + col;
                trellis::store_y(out, base, acc[ti][0]);
                trellis::store_y(out, base + 8u, acc[ti][2]);
            }
            if (lr + 1u < nr) {
                u64 base = u64(sm.tile_r[lr + 1u]) * n + ob0 + col;
                trellis::store_y(out, base, acc[ti][1]);
                trellis::store_y(out, base + 8u, acc[ti][3]);
            }
        }
        return;
    }

    u32 base = (ob << 7u) + (lane << 2u);
    float sv4[4];
    trellis::load4(sv + u64(e) * n + base, sv4);
    float ex1[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (post == 1u) trellis::load_o4(extra + base, ex1);

    u32 active_ti = (nr + 7u) >> 3u;
#pragma unroll
    for (u32 h = 0u; h < 8u; h += 4u) {
        if (h >= active_ti) break;
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 lr = ((h + ti) << 3u) + rc;
            u32 srow = (ti << 3u) + rc;
            if (lr < nr) {
                sm.u.e.out[srow][col] = acc[h + ti][0];
                sm.u.e.out[srow][col + 8u] = acc[h + ti][2];
            }
            if (lr + 1u < nr) {
                sm.u.e.out[srow + 1u][col] = acc[h + ti][1];
                sm.u.e.out[srow + 1u][col + 8u] = acc[h + ti][3];
            }
        }
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 lr = ((h + ti) << 3u) + j;
            if (lr < nr) {
                u32 r = sm.tile_r[lr];
                float v[4];
                trellis::load4(&sm.u.e.out[(ti << 3u) + j][lane << 2u], v);
                trellis::wht128(v, trellis::INV_SQRT128);
                v[0] *= sv4[0];
                v[1] *= sv4[1];
                v[2] *= sv4[2];
                v[3] *= sv4[3];
                if (post == 1u) {
                    v[0] *= ex1[0];
                    v[1] *= ex1[1];
                    v[2] *= ex1[2];
                    v[3] *= ex1[3];
                } else if (post == 2u) {
                    float ex2[4];
                    trellis::load_o4(extra + u64(r) * n + base, ex2);
                    v[0] = (v[0] / (1.0f + expf(-v[0]))) * ex2[0];
                    v[1] = (v[1] / (1.0f + expf(-v[1]))) * ex2[1];
                    v[2] = (v[2] / (1.0f + expf(-v[2]))) * ex2[2];
                    v[3] = (v[3] / (1.0f + expf(-v[3]))) * ex2[3];
                }
                trellis::store_y4(out + u64(r) * n + base, make_float4(v[0], v[1], v[2], v[3]));
            }
        }
    }
}

template <template <u32, u32> class F, class... A>
static __device__ void pg_dispatch(u32 bits, u32 book, A&&... a) {
    if (book == trellis::BOOK_PMCGX) {
        if (bits == 2u) F<2u, trellis::BOOK_PMCGX>::run(a...);
        else if (bits == 3u) F<3u, trellis::BOOK_PMCGX>::run(a...);
        else if (bits == 4u) F<4u, trellis::BOOK_PMCGX>::run(a...);
    } else if (book == trellis::BOOK_MUL1) {
        if (bits == 2u) F<2u, trellis::BOOK_MUL1>::run(a...);
        else if (bits == 3u) F<3u, trellis::BOOK_MUL1>::run(a...);
        else if (bits == 4u) F<4u, trellis::BOOK_MUL1>::run(a...);
    } else {
        if (bits == 2u) F<2u, trellis::BOOK_MCG>::run(a...);
        else if (bits == 3u) F<3u, trellis::BOOK_MCG>::run(a...);
        else if (bits == 4u) F<4u, trellis::BOOK_MCG>::run(a...);
    }
}

template <u32 K, u32 BOOK>
struct pg_run {
    static __device__ __noinline__ void run(
        const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
        const trellis::o_t* extra, const u32* plan, trellis::y_t* out, u32 rows, u32 n, u32 k,
        u32 count, u32 repeat, u32 first, u32 turned, u32 post, ptr_grp_smem& sm) {
        if (turned != 0u) {
            pg_body<K, BOOK, true>(x, w, ids, su, sv, extra, plan, out, rows, n, k, count, repeat,
                                   first, post, sm);
        } else {
            pg_body<K, BOOK, false>(x, w, ids, su, sv, extra, plan, out, rows, n, k, count, repeat,
                                    first, 0u, sm);
        }
    }
};

extern "C" __global__ __launch_bounds__(256, PTR_GRP_MIN_BLOCKS) void ptr_grp_k4_pmcgx_t(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, const u32* plan, trellis::y_t* out, u32 rows, u32 n, u32 k,
    u32 count, u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 post) {
    (void)bits;
    (void)book;
    (void)turned;
    __shared__ ptr_grp_smem sm;
    pg_body<4u, trellis::BOOK_PMCGX, true>(x, w, ids, su, sv, extra, plan, out, rows, n, k, count,
                                           repeat, first, post, sm);
}

extern "C" __global__ __launch_bounds__(256, PTR_GRP_MIN_BLOCKS) void ptr_grp_k3_pmcgx_t(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, const u32* plan, trellis::y_t* out, u32 rows, u32 n, u32 k,
    u32 count, u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 post) {
    (void)bits;
    (void)book;
    (void)turned;
    __shared__ ptr_grp_smem sm;
    pg_body<3u, trellis::BOOK_PMCGX, true>(x, w, ids, su, sv, extra, plan, out, rows, n, k, count,
                                           repeat, first, post, sm);
}

extern "C" __global__ __launch_bounds__(256, PTR_GRP_MIN_BLOCKS) void ptr_grp_gen(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, const u32* plan, trellis::y_t* out, u32 rows, u32 n, u32 k,
    u32 count, u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 post) {
    __shared__ ptr_grp_smem sm;
    pg_dispatch<pg_run>(bits, book, x, w, ids, su, sv, extra, plan, out, rows, n, k, count,
                             repeat, first, turned, post, sm);
}

#endif

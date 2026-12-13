// Native CUDA kernels (sm_80+, PTX 7.8) compiled by clang -nocudainc -nocudalib.
// All entry points use C linkage so cuModuleGetFunction looks them up by name.

#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))

typedef signed char i8;
typedef unsigned char u8;
typedef short i16;
typedef unsigned short u16;
typedef int i32;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;

struct __attribute__((aligned(8))) f32x2 {
    float x, y;
};
struct __attribute__((aligned(16))) f32x4 {
    float x, y, z, w;
};
struct __attribute__((aligned(8))) u32x2 {
    u32 x, y;
};
struct __attribute__((aligned(16))) u32x4 {
    u32 x, y, z, w;
};

#define FLAG_BIAS 1
#define FLAG_RELU 2
#define FLAG_SILU 4
#define FLAG_GELU 8

__device__ __forceinline__ int tid_x() {
    int r;
    asm("mov.u32 %0, %%tid.x;" : "=r"(r));
    return r;
}
__device__ __forceinline__ int bid_x() {
    int r;
    asm("mov.u32 %0, %%ctaid.x;" : "=r"(r));
    return r;
}
__device__ __forceinline__ int bid_y() {
    int r;
    asm("mov.u32 %0, %%ctaid.y;" : "=r"(r));
    return r;
}
__device__ __forceinline__ int bid_z() {
    int r;
    asm("mov.u32 %0, %%ctaid.z;" : "=r"(r));
    return r;
}
__device__ __forceinline__ int nctaid_x() {
    int r;
    asm("mov.u32 %0, %%nctaid.x;" : "=r"(r));
    return r;
}
__device__ __forceinline__ void syncthreads() {
    asm volatile("bar.sync 0;" ::: "memory");
}
__device__ __forceinline__ void syncwarp() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}
__device__ __forceinline__ void bar_sync_named(int id, int count) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive_named(int id, int count) {
    asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ u32 smem_u32(const void* p) {
    u64 addr;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(addr) : "l"(p));
    return (u32)addr;
}

__device__ __forceinline__ u64 global_u64(const void* p) {
    u64 addr;
    asm("cvta.to.global.u64 %0, %1;" : "=l"(addr) : "l"(p));
    return addr;
}

// PTX 7.8 (sm_80+) low-level megakernel async-copy and GPU-scope synchronization primitives.
__device__ __forceinline__ void cp_async_cg_16(u32 smem_addr, const void* gmem_ptr) {
    u64 g = global_u64(gmem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_async_ca_16(u32 smem_addr, const void* gmem_ptr) {
    u64 g = global_u64(gmem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ u32 ld_acquire_gpu_u32(const u32* ptr) {
    u64 g = global_u64(ptr);
    u32 v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(g) : "memory");
    return v;
}
__device__ __forceinline__ u32 atom_acq_rel_gpu_add_u32(u32* ptr, u32 val) {
    u64 g = global_u64(ptr);
    u32 old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(g), "r"(val) : "memory");
    return old;
}
__device__ __forceinline__ void nanosleep_u32(u32 ns) {
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
}
// Coherent L1/L2 global loads (avoiding non-coherent ld.global.nc on mutable inter-CTA buffers;
// non-volatile so ptxas can pipeline loads between memory-clobbered barriers).
__device__ __forceinline__ u32 ld_global_u32(const void* ptr) {
    u64 g = global_u64(ptr);
    u32 v;
    asm("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(g));
    return v;
}
__device__ __forceinline__ u16 ld_global_u16(const void* ptr) {
    u64 g = global_u64(ptr);
    u16 v;
    asm("ld.global.ca.u16 %0, [%1];" : "=h"(v) : "l"(g));
    return v;
}
__device__ __forceinline__ float ld_global_f32(const void* ptr) {
    u64 g = global_u64(ptr);
    float v;
    asm("ld.global.ca.f32 %0, [%1];" : "=f"(v) : "l"(g));
    return v;
}
__device__ __forceinline__ u32x4 ld_global_u32x4(const void* ptr) {
    u64 g = global_u64(ptr);
    u32x4 v;
    asm("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(g));
    return v;
}
__device__ __forceinline__ f32x4 ld_global_f32x4(const void* ptr) {
    u64 g = global_u64(ptr);
    f32x4 v;
    asm("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(g));
    return v;
}
// Read-only cached loads strictly for immutable weights, scales, biases, and cross_kv.
__device__ __forceinline__ u32 ld_global_nc_u32(const void* ptr) {
    u64 g = global_u64(ptr);
    u32 v;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(g));
    return v;
}
__device__ __forceinline__ float ld_global_nc_f32(const void* ptr) {
    u64 g = global_u64(ptr);
    float v;
    asm("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(g));
    return v;
}
__device__ __forceinline__ u32x4 ld_global_nc_u32x4(const void* ptr) {
    u64 g = global_u64(ptr);
    u32x4 v;
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(g));
    return v;
}
__device__ __forceinline__ f32x4 ld_global_nc_f32x4(const void* ptr) {
    u64 g = global_u64(ptr);
    f32x4 v;
    asm("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(g));
    return v;
}
__device__ __forceinline__ void grid_barrier_arrive_wait(u32* bar, u32 target) {
    syncthreads();
    if (tid_x() == 0) {
        (void)atom_acq_rel_gpu_add_u32(bar, 1u);
        while (ld_acquire_gpu_u32(bar) < target) {}
    }
    syncthreads();
}

__device__ __forceinline__ float fmaxf_fast(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float fminf_fast(float a, float b) {
    float r;
    asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float fabsf_fast(float a) {
    float r;
    asm("abs.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float sqrtf_rn(float a) {
    float r;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
__device__ __forceinline__ float add_rn(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float div_rn(float a, float b) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float rcp_approx(float a) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float expf_fast(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * 1.4426950408889634f));
    return r;
}
__device__ __forceinline__ float round_even_f32(float x) {
    float r;
    asm("cvt.rni.f32.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ i32 rni_i32(float x) {
    i32 r;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ u32 pack_f16x2(float lo, float hi) {
    u32 r;
    // PTX cvt.rn.f16x2.f32 d, a, b writes a -> hi[16..31], b -> lo[0..15].
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ u16 f32_to_f16_bits(float x) {
    u32 r = pack_f16x2(x, 0.0f);
    return (u16)(r & 0xffffu);
}
__device__ __forceinline__ float f16_bits_to_f32(u16 h) {
    float r;
    u32 h32 = (u32)h;
    asm("{ .reg .b16 hreg; cvt.u16.u32 hreg, %1; cvt.f32.f16 %0, hreg; }"
        : "=f"(r)
        : "r"(h32));
    return r;
}
__device__ __forceinline__ u32 f32_to_bits(float x) {
    u32 r;
    asm("mov.b32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float bits_to_f32(u32 b) {
    float r;
    asm("mov.b32 %0, %1;" : "=f"(r) : "r"(b));
    return r;
}

__device__ __forceinline__ float shfl_bfly_f32(float v, int mask) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=f"(r)
                 : "f"(v), "r"(mask));
    return r;
}
__device__ __forceinline__ float warp_sum(float v) {
    v += shfl_bfly_f32(v, 16);
    v += shfl_bfly_f32(v, 8);
    v += shfl_bfly_f32(v, 4);
    v += shfl_bfly_f32(v, 2);
    v += shfl_bfly_f32(v, 1);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf_fast(v, shfl_bfly_f32(v, 16));
    v = fmaxf_fast(v, shfl_bfly_f32(v, 8));
    v = fmaxf_fast(v, shfl_bfly_f32(v, 4));
    v = fmaxf_fast(v, shfl_bfly_f32(v, 2));
    v = fmaxf_fast(v, shfl_bfly_f32(v, 1));
    return v;
}

__device__ __forceinline__ float silu_val(float x) {
    if (x < -88.0f) return 0.0f;
    return div_rn(x, 1.0f + expf_fast(-x));
}
__device__ __forceinline__ float sigmoid_val(float x) {
    if (x < -88.0f) return 0.0f;
    return div_rn(1.0f, 1.0f + expf_fast(-x));
}

// Exact IEEE-754 GELU matching src/gpu/gelu_exact.wgsl bit for bit.
__device__ __forceinline__ float rcp_exact(float d) {
    if (f32_to_bits(d) >= 0x7f800000u) return 0.0f;
    float q0 = rcp_approx(d);
    float r0 = fma_rn(-d, q0, 1.0f);
    float q1 = fma_rn(q0, r0, q0);
    float r1 = fma_rn(-d, q1, 1.0f);
    return fma_rn(q1, r1, q1);
}
__device__ __forceinline__ float round_sub24(float x24) {
    float min_norm24 = bits_to_f32(0x0c800000u);
    if (x24 >= min_norm24) return x24;
    float adjusted = add_rn(x24, min_norm24);
    return add_rn(adjusted, -min_norm24);
}
__device__ __forceinline__ u32 pack_signed24(u32 sign, float mag24) {
    float min_norm24 = bits_to_f32(0x0c800000u);
    if (mag24 >= min_norm24) {
        float scaled = mul_rn(mag24, bits_to_f32(0x33800000u));
        return sign | f32_to_bits(scaled);
    }
    float adjusted = add_rn(mag24, min_norm24);
    return sign | (f32_to_bits(adjusted) & 0x007fffffu);
}
__device__ __noinline__ u32 gelu_bits(u32 bits) {
    u32 sign = bits & 0x80000000u;
    u32 abs_bits = bits & 0x7fffffffu;
    if (abs_bits == 0u) return bits;
    if (abs_bits >= 0x7f800000u) {
        if (abs_bits > 0x7f800000u) return bits | 0x00400000u;
        if (sign == 0u) return 0x7f800000u;
        return 0xffc00000u;
    }

    float abs_v24 = 0.0f;
    float abs_v = bits_to_f32(abs_bits);
    bool tiny = abs_bits < 0x0d800000u;
    if (tiny) {
        if (abs_bits < 0x00800000u) {
            abs_v24 = mul_rn((float)abs_bits, bits_to_f32(0x01000000u));
        } else {
            abs_v24 = bits_to_f32(abs_bits + (24u << 23u));
        }
        abs_v = 0.0f;
    }

    float z = mul_rn(abs_v, 0.7071067811865475244f);
    float denom = fma_rn(z, 0.5f, 1.0f);
    float t = rcp_exact(denom);

    float poly = 0.0f;
    poly = fma_rn(poly, t, 0.17087277f);
    poly = fma_rn(poly, t, -0.82215223f);
    poly = fma_rn(poly, t, 1.4885159f);
    poly = fma_rn(poly, t, -1.135204f);
    poly = fma_rn(poly, t, 0.27886807f);
    poly = fma_rn(poly, t, -0.18628806f);
    poly = fma_rn(poly, t, 0.09678418f);
    poly = fma_rn(poly, t, 0.37409196f);
    poly = fma_rn(poly, t, 1.0000237f);
    poly = fma_rn(poly, t, -1.2655122f);

    float arg = fma_rn(-z, z, poly);
    float clamped = fminf_fast(fmaxf_fast(arg, -87.3f), 88.0f);
    float scaled = mul_rn(clamped, 1.4426950408889634f);
    float n = round_even_f32(scaled);
    i32 n_int = (i32)n;
    float r = fma_rn(-n, 0.6933594f, clamped);
    r = fma_rn(-n, -2.1219444e-4f, r);

    float ep = 0.0f;
    ep = fma_rn(ep, r, 1.9875691e-4f);
    ep = fma_rn(ep, r, 1.3981999e-3f);
    ep = fma_rn(ep, r, 8.333452e-3f);
    ep = fma_rn(ep, r, 4.1665796e-2f);
    ep = fma_rn(ep, r, 0.16666665f);
    ep = fma_rn(ep, r, 0.5f);

    float rr = mul_rn(r, r);
    float rp1 = add_rn(r, 1.0f);
    float y = fma_rn(ep, rr, rp1);

    if (tiny) {
        float two_n = bits_to_f32((u32)(n_int + 127) << 23u);
        float e = mul_rn(y, two_n);
        float tail = mul_rn(t, e);
        float erfc = (sign != 0u) ? tail : add_rn(2.0f, -tail);
        float half_v24 = round_sub24(mul_rn(0.5f, abs_v24));
        return pack_signed24(sign, mul_rn(half_v24, erfc));
    }

    if (sign == 0u) {
        float two_n = bits_to_f32((u32)(n_int + 127) << 23u);
        float e = mul_rn(y, two_n);
        float tail = mul_rn(t, e);
        float erfc = add_rn(2.0f, -tail);
        float half_v = mul_rn(0.5f, bits_to_f32(bits));
        return f32_to_bits(mul_rn(half_v, erfc));
    }

    float two_n24 = bits_to_f32((u32)(n_int + 151) << 23u);
    float e24 = mul_rn(y, two_n24);
    float min_norm24 = bits_to_f32(0x0c800000u);
    float raw_tail24 = mul_rn(t, e24);
    float tail24 = raw_tail24;
    if (raw_tail24 < min_norm24) {
        tail24 = add_rn(fma_rn(t, e24, min_norm24), -min_norm24);
    }
    float half_abs = mul_rn(0.5f, abs_v);
    float prod24 = mul_rn(half_abs, tail24);
    return pack_signed24(0x80000000u, prod24);
}
__device__ __forceinline__ float gelu_exact_val(float x) {
    return bits_to_f32(gelu_bits(f32_to_bits(x)));
}

__device__ __forceinline__ float apply_epilogue(float v, int flags, float b) {
    if (flags & FLAG_BIAS) v += b;
    if (flags & FLAG_RELU) v = fmaxf_fast(v, 0.0f);
    if (flags & FLAG_SILU) v = silu_val(v);
    if (flags & FLAG_GELU) v = gelu_exact_val(v);
    return v;
}

__device__ __forceinline__ void ldmatrix_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(u32 addr, u32& r0, u32& r1) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2_trans(u32 addr, u32& r0, u32& r1) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}
__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}
__device__ __forceinline__ void mma_m16n8k32_s8(
    i32& d0, i32& d1, i32& d2, i32& d3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(d0), "r"(d1), "r"(d2), "r"(d3));
}

// ============================================================================
// 1. FP16 Tensor Core GEMM (BM=64, BN=64, BK=32, 4 warps = 128 threads)
// ============================================================================
// XOR swizzle for 64-byte row (4 x u32x4): c_swiz = c ^ ((r >> 1) & 3) -> 0 bank conflicts.
template <bool X_IS_F16, bool Y_IS_F16>
__device__ __forceinline__ void gemm_f16_tc_impl(
    const void* __restrict__ x_ptr,
    const u16* __restrict__ w,
    void* __restrict__ y_ptr,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;

    const int row_base = bid_y() * 64;
    const int col_base = bid_x() * 64;
    if (row_base >= m || col_base >= n) return;

    __shared__ u32x4 As[256]; // 64 rows x 4 vec4 (32 f16s/row) = 4096 B
    __shared__ u32x4 Bs[256]; // 64 rows x 4 vec4 (32 f16s/row) = 4096 B

    float acc[2][4][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

    const float* x_f32 = (const float*)x_ptr;
    const u16* x_f16 = (const u16*)x_ptr;
    const bool x_vec_aligned = X_IS_F16 ? ((k & 7) == 0) : ((k & 3) == 0);
    const bool w_vec_aligned = ((k & 7) == 0);

    for (int k_tile = 0; k_tile < k; k_tile += 32) {
        const bool full_k = (k_tile + 32 <= k);
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int idx = tid + step * 128;
            const int r = idx >> 2;
            const int c = idx & 3;
            const int swiz = c ^ ((r >> 1) & 3);
            const int gr = row_base + r;
            const int gk = k_tile + (c << 3);

            u32x4 xv = {0u, 0u, 0u, 0u};
            if (gr < m) {
                if (X_IS_F16) {
                    if (x_vec_aligned && full_k) {
                        xv = *(const u32x4*)(x_f16 + (u64)gr * k + gk);
                    } else if (gk < k) {
                        u16 tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        const u16* row_p = x_f16 + (u64)gr * k + gk;
                        int rem = k - gk;
                        if (rem > 8) rem = 8;
                        for (int j = 0; j < rem; ++j) tmp[j] = row_p[j];
                        xv.x = (u32)tmp[0] | ((u32)tmp[1] << 16);
                        xv.y = (u32)tmp[2] | ((u32)tmp[3] << 16);
                        xv.z = (u32)tmp[4] | ((u32)tmp[5] << 16);
                        xv.w = (u32)tmp[6] | ((u32)tmp[7] << 16);
                    }
                } else {
                    if (x_vec_aligned && full_k) {
                        const f32x4 v0 = *(const f32x4*)(x_f32 + (u64)gr * k + gk);
                        const f32x4 v1 = *(const f32x4*)(x_f32 + (u64)gr * k + gk + 4);
                        xv.x = pack_f16x2(v0.x, v0.y);
                        xv.y = pack_f16x2(v0.z, v0.w);
                        xv.z = pack_f16x2(v1.x, v1.y);
                        xv.w = pack_f16x2(v1.z, v1.w);
                    } else if (gk < k) {
                        float tmp[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        const float* row_p = x_f32 + (u64)gr * k + gk;
                        int rem = k - gk;
                        if (rem > 8) rem = 8;
                        for (int j = 0; j < rem; ++j) tmp[j] = row_p[j];
                        xv.x = pack_f16x2(tmp[0], tmp[1]);
                        xv.y = pack_f16x2(tmp[2], tmp[3]);
                        xv.z = pack_f16x2(tmp[4], tmp[5]);
                        xv.w = pack_f16x2(tmp[6], tmp[7]);
                    }
                }
            }
            As[r * 4 + swiz] = xv;

            const int gn = col_base + r;
            u32x4 wv = {0u, 0u, 0u, 0u};
            if (gn < n) {
                if (w_vec_aligned && full_k) {
                    wv = *(const u32x4*)(w + (u64)gn * k + gk);
                } else if (gk < k) {
                    u16 tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    const u16* row_p = w + (u64)gn * k + gk;
                    int rem = k - gk;
                    if (rem > 8) rem = 8;
                    for (int j = 0; j < rem; ++j) tmp[j] = row_p[j];
                    wv.x = (u32)tmp[0] | ((u32)tmp[1] << 16);
                    wv.y = (u32)tmp[2] | ((u32)tmp[3] << 16);
                    wv.z = (u32)tmp[4] | ((u32)tmp[5] << 16);
                    wv.w = (u32)tmp[6] | ((u32)tmp[7] << 16);
                }
            }
            Bs[r * 4 + swiz] = wv;
        }
        syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c_base = ks << 1;
            u32 a_frag[2][4];
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ar = warp_m * 32 + im * 16 + (lane & 15);
                const int ac = c_base + (lane >> 4);
                const u32 addr = smem_u32(&As[ar * 4 + (ac ^ ((ar >> 1) & 3))]);
                ldmatrix_x4(addr, a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3]);
            }
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int br = warp_n * 32 + in * 8 + (lane & 7);
                const int bc = c_base + ((lane >> 3) & 1);
                const u32 addr = smem_u32(&Bs[br * 4 + (bc ^ ((br >> 1) & 3))]);
                u32 b0, b1;
                ldmatrix_x2(addr, b0, b1);
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k16_f16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b0, b1);
                }
            }
        }
        syncthreads();
    }

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    float* y_f32 = (float*)y_ptr;
    u16* y_f16 = (u16*)y_ptr;

    for (int in = 0; in < 4; ++in) {
        const int gc0 = col_base + warp_n * 32 + in * 8 + tid4 * 2;
        const int gc1 = gc0 + 1;
        const float b0 = (flags & FLAG_BIAS) && gc0 < n ? bias[gc0] : 0.0f;
        const float b1 = (flags & FLAG_BIAS) && gc1 < n ? bias[gc1] : 0.0f;
        for (int im = 0; im < 2; ++im) {
            const int gr0 = row_base + warp_m * 32 + im * 16 + group_id;
            const int gr1 = gr0 + 8;
            if (gr0 < m) {
                const u64 base = (u64)gr0 * n;
                if (gc0 < n) {
                    float v = apply_epilogue(acc[im][in][0], flags, b0);
                    if (Y_IS_F16) y_f16[base + gc0] = f32_to_f16_bits(v);
                    else y_f32[base + gc0] = v;
                }
                if (gc1 < n) {
                    float v = apply_epilogue(acc[im][in][1], flags, b1);
                    if (Y_IS_F16) y_f16[base + gc1] = f32_to_f16_bits(v);
                    else y_f32[base + gc1] = v;
                }
            }
            if (gr1 < m) {
                const u64 base = (u64)gr1 * n;
                if (gc0 < n) {
                    float v = apply_epilogue(acc[im][in][2], flags, b0);
                    if (Y_IS_F16) y_f16[base + gc0] = f32_to_f16_bits(v);
                    else y_f32[base + gc0] = v;
                }
                if (gc1 < n) {
                    float v = apply_epilogue(acc[im][in][3], flags, b1);
                    if (Y_IS_F16) y_f16[base + gc1] = f32_to_f16_bits(v);
                    else y_f32[base + gc1] = v;
                }
            }
        }
    }
}

extern "C" __global__ void gemm_f16_tc(
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_f16_tc_impl<false, false>(x, w, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_f16_tc_f16out(
    const float* __restrict__ x,
    const u16* __restrict__ w,
    u16* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_f16_tc_impl<false, true>(x, w, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_f16_tc_f16in(
    const u16* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_f16_tc_impl<true, false>(x, w, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_f16_tc_f16io(
    const u16* __restrict__ x,
    const u16* __restrict__ w,
    u16* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_f16_tc_impl<true, true>(x, w, y, bias, m, n, k, flags);
}

// Small-M FP16 Tensor Core GEMM (BM=32, BN=64, BK=32, 4 warps = 128 threads, 16x32/warp)
template <bool X_IS_F16, bool Y_IS_F16>
__device__ __forceinline__ void gemm_f16_tc_32x64_impl(
    const void* __restrict__ x_ptr,
    const u16* __restrict__ w,
    void* __restrict__ y_ptr,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1; // 0..1 -> 16 rows each
    const int warp_n = wid & 1;  // 0..1 -> 32 cols each

    const int row_base = bid_y() * 32;
    const int col_base = bid_x() * 64;
    if (row_base >= m || col_base >= n) return;

    __shared__ u32x4 As[128]; // 32 rows x 4 vec4 = 2048 B
    __shared__ u32x4 Bs[256]; // 64 rows x 4 vec4 = 4096 B

    float acc[4][4];
#pragma unroll
    for (int in = 0; in < 4; ++in) {
        acc[in][0] = 0.0f;
        acc[in][1] = 0.0f;
        acc[in][2] = 0.0f;
        acc[in][3] = 0.0f;
    }

    const float* x_f32 = (const float*)x_ptr;
    const u16* x_f16 = (const u16*)x_ptr;
    const bool x_vec_aligned = X_IS_F16 ? ((k & 7) == 0) : ((k & 3) == 0);
    const bool w_vec_aligned = ((k & 7) == 0);

    for (int k_tile = 0; k_tile < k; k_tile += 32) {
        const bool full_k = (k_tile + 32 <= k);
        {
            const int r = tid >> 2;
            const int c = tid & 3;
            const int swiz = c ^ ((r >> 1) & 3);
            const int gr = row_base + r;
            const int gk = k_tile + (c << 3);
            u32x4 xv = {0u, 0u, 0u, 0u};
            if (gr < m) {
                if (X_IS_F16) {
                    if (x_vec_aligned && full_k) {
                        xv = *(const u32x4*)(x_f16 + (u64)gr * k + gk);
                    } else if (gk < k) {
                        u16 tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        const u16* row_p = x_f16 + (u64)gr * k + gk;
                        int rem = k - gk;
                        if (rem > 8) rem = 8;
                        for (int j = 0; j < rem; ++j) tmp[j] = row_p[j];
                        xv.x = (u32)tmp[0] | ((u32)tmp[1] << 16);
                        xv.y = (u32)tmp[2] | ((u32)tmp[3] << 16);
                        xv.z = (u32)tmp[4] | ((u32)tmp[5] << 16);
                        xv.w = (u32)tmp[6] | ((u32)tmp[7] << 16);
                    }
                } else {
                    if (x_vec_aligned && full_k) {
                        const f32x4 v0 = *(const f32x4*)(x_f32 + (u64)gr * k + gk);
                        const f32x4 v1 = *(const f32x4*)(x_f32 + (u64)gr * k + gk + 4);
                        xv.x = pack_f16x2(v0.x, v0.y);
                        xv.y = pack_f16x2(v0.z, v0.w);
                        xv.z = pack_f16x2(v1.x, v1.y);
                        xv.w = pack_f16x2(v1.z, v1.w);
                    } else if (gk < k) {
                        float tmp[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        const float* row_p = x_f32 + (u64)gr * k + gk;
                        int rem = k - gk;
                        if (rem > 8) rem = 8;
                        for (int j = 0; j < rem; ++j) tmp[j] = row_p[j];
                        xv.x = pack_f16x2(tmp[0], tmp[1]);
                        xv.y = pack_f16x2(tmp[2], tmp[3]);
                        xv.z = pack_f16x2(tmp[4], tmp[5]);
                        xv.w = pack_f16x2(tmp[6], tmp[7]);
                    }
                }
            }
            As[r * 4 + swiz] = xv;
        }
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int idx = tid + step * 128;
            const int r = idx >> 2;
            const int c = idx & 3;
            const int swiz = c ^ ((r >> 1) & 3);
            const int gn = col_base + r;
            const int gk = k_tile + (c << 3);
            u32x4 wv = {0u, 0u, 0u, 0u};
            if (gn < n) {
                if (w_vec_aligned && full_k) {
                    wv = *(const u32x4*)(w + (u64)gn * k + gk);
                } else if (gk < k) {
                    u16 tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    const u16* row_p = w + (u64)gn * k + gk;
                    int rem = k - gk;
                    if (rem > 8) rem = 8;
                    for (int j = 0; j < rem; ++j) tmp[j] = row_p[j];
                    wv.x = (u32)tmp[0] | ((u32)tmp[1] << 16);
                    wv.y = (u32)tmp[2] | ((u32)tmp[3] << 16);
                    wv.z = (u32)tmp[4] | ((u32)tmp[5] << 16);
                    wv.w = (u32)tmp[6] | ((u32)tmp[7] << 16);
                }
            }
            Bs[r * 4 + swiz] = wv;
        }
        syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c_base = ks << 1;
            const int ar = warp_m * 16 + (lane & 15);
            const int ac = c_base + (lane >> 4);
            u32 a0, a1, a2, a3;
            ldmatrix_x4(smem_u32(&As[ar * 4 + (ac ^ ((ar >> 1) & 3))]), a0, a1, a2, a3);
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int br = warp_n * 32 + in * 8 + (lane & 7);
                const int bc = c_base + ((lane >> 3) & 1);
                u32 b0, b1;
                ldmatrix_x2(smem_u32(&Bs[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
                mma_m16n8k16_f16(
                    acc[in][0], acc[in][1], acc[in][2], acc[in][3],
                    a0, a1, a2, a3, b0, b1);
            }
        }
        syncthreads();
    }

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    float* y_f32 = (float*)y_ptr;
    u16* y_f16 = (u16*)y_ptr;
    const int gr0 = row_base + warp_m * 16 + group_id;
    const int gr1 = gr0 + 8;

    for (int in = 0; in < 4; ++in) {
        const int gc0 = col_base + warp_n * 32 + in * 8 + tid4 * 2;
        const int gc1 = gc0 + 1;
        const float b0 = (flags & FLAG_BIAS) && gc0 < n ? bias[gc0] : 0.0f;
        const float b1 = (flags & FLAG_BIAS) && gc1 < n ? bias[gc1] : 0.0f;
        if (gr0 < m) {
            const u64 base = (u64)gr0 * n;
            if (gc0 < n) {
                float v = apply_epilogue(acc[in][0], flags, b0);
                if (Y_IS_F16) y_f16[base + gc0] = f32_to_f16_bits(v);
                else y_f32[base + gc0] = v;
            }
            if (gc1 < n) {
                float v = apply_epilogue(acc[in][1], flags, b1);
                if (Y_IS_F16) y_f16[base + gc1] = f32_to_f16_bits(v);
                else y_f32[base + gc1] = v;
            }
        }
        if (gr1 < m) {
            const u64 base = (u64)gr1 * n;
            if (gc0 < n) {
                float v = apply_epilogue(acc[in][2], flags, b0);
                if (Y_IS_F16) y_f16[base + gc0] = f32_to_f16_bits(v);
                else y_f32[base + gc0] = v;
            }
            if (gc1 < n) {
                float v = apply_epilogue(acc[in][3], flags, b1);
                if (Y_IS_F16) y_f16[base + gc1] = f32_to_f16_bits(v);
                else y_f32[base + gc1] = v;
            }
        }
    }
}

extern "C" __global__ void gemm_f16_tc_32x64(
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_f16_tc_32x64_impl<false, false>(x, w, y, bias, m, n, k, flags);
}

// ============================================================================
// 2. INT8 Tensor Core GEMM (BM=64, BN=64, BK=64, 4 warps = 128 threads)
//    Supports gshift = 7 (group 128) and gshift = 5 (group 32).
// ============================================================================
template <int GSHIFT, bool Y_IS_F16>
__device__ __forceinline__ void gemm_int8_tc_impl(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    void* __restrict__ y_ptr,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;

    const int row_base = bid_y() * 64;
    const int col_base = bid_x() * 64;
    if (row_base >= m || col_base >= n) return;

    __shared__ u32x4 As[256]; // 64 rows x 4 vec4 (64 i8s/row) = 4096 B
    __shared__ u32x4 Bs[256]; // 64 rows x 4 vec4 (64 i8s/row) = 4096 B

    float f_acc[2][4][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            f_acc[im][in][0] = 0.0f;
            f_acc[im][in][1] = 0.0f;
            f_acc[im][in][2] = 0.0f;
            f_acc[im][in][3] = 0.0f;
        }
    }

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int groups_per_row = k >> GSHIFT;
    const int w_words_per_row = k >> 2;

    const int gr_row0 = row_base + warp_m * 32 + group_id;
    const int gr_row1 = gr_row0 + 16;
    const int gc_col0 = col_base + warp_n * 32 + tid4 * 2;

    const int step_k = (GSHIFT == 7) ? 128 : 64;
    for (int g_k = 0; g_k < k; g_k += step_k) {
        if (GSHIFT == 7) {
            i32 i_acc[2][4][4];
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    i_acc[im][in][0] = 0;
                    i_acc[im][in][1] = 0;
                    i_acc[im][in][2] = 0;
                    i_acc[im][in][3] = 0;
                }
            }
            // Two BK=64 tiles per 128-element group.
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k_tile = g_k + sub * 64;
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int idx = tid + step * 128;
                    const int r = idx >> 2;
                    const int c = idx & 3;
                    const int swiz = c ^ ((r >> 1) & 3);
                    const int gr = row_base + r;
                    const int gk = k_tile + (c << 4);
                    As[r * 4 + swiz] = (gr < m) ? *(const u32x4*)(xq + (u64)gr * k + gk)
                                                : u32x4{0u, 0u, 0u, 0u};
                    const int gn = col_base + r;
                    Bs[r * 4 + swiz] = (gn < n) ? *(const u32x4*)(w + (u64)gn * w_words_per_row + (gk >> 2))
                                                : u32x4{0u, 0u, 0u, 0u};
                }
                syncthreads();

#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c_base = ks << 1;
                    u32 a_frag[2][4];
#pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        const int ar = warp_m * 32 + im * 16 + (lane & 15);
                        const int ac = c_base + (lane >> 4);
                        ldmatrix_x4(smem_u32(&As[ar * 4 + (ac ^ ((ar >> 1) & 3))]),
                                    a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3]);
                    }
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        const int br = warp_n * 32 + in * 8 + (lane & 7);
                        const int bc = c_base + ((lane >> 3) & 1);
                        u32 b0, b1;
                        ldmatrix_x2(smem_u32(&Bs[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
#pragma unroll
                        for (int im = 0; im < 2; ++im) {
                            mma_m16n8k32_s8(
                                i_acc[im][in][0], i_acc[im][in][1], i_acc[im][in][2], i_acc[im][in][3],
                                a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                                b0, b1);
                        }
                    }
                }
                syncthreads();
            }

            const int g_idx = g_k >> 7;
            const float as00 = (gr_row0 < m) ? xs[(u64)gr_row0 * groups_per_row + g_idx] : 0.0f;
            const float as01 = (gr_row0 + 8 < m) ? xs[(u64)(gr_row0 + 8) * groups_per_row + g_idx] : 0.0f;
            const float as10 = (gr_row1 < m) ? xs[(u64)gr_row1 * groups_per_row + g_idx] : 0.0f;
            const float as11 = (gr_row1 + 8 < m) ? xs[(u64)(gr_row1 + 8) * groups_per_row + g_idx] : 0.0f;

#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int c0 = gc_col0 + in * 8;
                const int c1 = c0 + 1;
                const float ws0 = (c0 < n) ? ws[(u64)c0 * groups_per_row + g_idx] : 0.0f;
                const float ws1 = (c1 < n) ? ws[(u64)c1 * groups_per_row + g_idx] : 0.0f;

                f_acc[0][in][0] += (float)i_acc[0][in][0] * (as00 * ws0);
                f_acc[0][in][1] += (float)i_acc[0][in][1] * (as00 * ws1);
                f_acc[0][in][2] += (float)i_acc[0][in][2] * (as01 * ws0);
                f_acc[0][in][3] += (float)i_acc[0][in][3] * (as01 * ws1);

                f_acc[1][in][0] += (float)i_acc[1][in][0] * (as10 * ws0);
                f_acc[1][in][1] += (float)i_acc[1][in][1] * (as10 * ws1);
                f_acc[1][in][2] += (float)i_acc[1][in][2] * (as11 * ws0);
                f_acc[1][in][3] += (float)i_acc[1][in][3] * (as11 * ws1);
            }
        } else {
            // GSHIFT == 5: load BK=64 (two k=32 groups) per barrier.
            const bool has_hi = (g_k + 32 < k);
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = tid + step * 128;
                const int r = idx >> 2;
                const int c = idx & 3;
                const int swiz = c ^ ((r >> 1) & 3);
                const int gr = row_base + r;
                const int gk = g_k + (c << 4);
                const bool k_ok = (c < 2) || has_hi;
                As[r * 4 + swiz] = (gr < m && k_ok) ? *(const u32x4*)(xq + (u64)gr * k + gk)
                                                     : u32x4{0u, 0u, 0u, 0u};
                const int gn = col_base + r;
                Bs[r * 4 + swiz] = (gn < n && k_ok) ? *(const u32x4*)(w + (u64)gn * w_words_per_row + (gk >> 2))
                                                     : u32x4{0u, 0u, 0u, 0u};
            }
            syncthreads();

            const int g_base = g_k >> 5;
            const int sub_count = has_hi ? 2 : 1;
            for (int ks = 0; ks < sub_count; ++ks) {
                i32 i_acc[2][4][4];
#pragma unroll
                for (int im = 0; im < 2; ++im) {
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        i_acc[im][in][0] = 0;
                        i_acc[im][in][1] = 0;
                        i_acc[im][in][2] = 0;
                        i_acc[im][in][3] = 0;
                    }
                }
                const int c_base = ks << 1;
                u32 a_frag[2][4];
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ar = warp_m * 32 + im * 16 + (lane & 15);
                    const int ac = c_base + (lane >> 4);
                    ldmatrix_x4(smem_u32(&As[ar * 4 + (ac ^ ((ar >> 1) & 3))]),
                                a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3]);
                }
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int br = warp_n * 32 + in * 8 + (lane & 7);
                    const int bc = c_base + ((lane >> 3) & 1);
                    u32 b0, b1;
                    ldmatrix_x2(smem_u32(&Bs[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
#pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        mma_m16n8k32_s8(
                            i_acc[im][in][0], i_acc[im][in][1], i_acc[im][in][2], i_acc[im][in][3],
                            a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                            b0, b1);
                    }
                }
                const int g_idx = g_base + ks;
                const float as00 = (gr_row0 < m) ? xs[(u64)gr_row0 * groups_per_row + g_idx] : 0.0f;
                const float as01 = (gr_row0 + 8 < m) ? xs[(u64)(gr_row0 + 8) * groups_per_row + g_idx] : 0.0f;
                const float as10 = (gr_row1 < m) ? xs[(u64)gr_row1 * groups_per_row + g_idx] : 0.0f;
                const float as11 = (gr_row1 + 8 < m) ? xs[(u64)(gr_row1 + 8) * groups_per_row + g_idx] : 0.0f;

#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = gc_col0 + in * 8;
                    const int c1 = c0 + 1;
                    const float ws0 = (c0 < n) ? ws[(u64)c0 * groups_per_row + g_idx] : 0.0f;
                    const float ws1 = (c1 < n) ? ws[(u64)c1 * groups_per_row + g_idx] : 0.0f;

                    f_acc[0][in][0] += (float)i_acc[0][in][0] * (as00 * ws0);
                    f_acc[0][in][1] += (float)i_acc[0][in][1] * (as00 * ws1);
                    f_acc[0][in][2] += (float)i_acc[0][in][2] * (as01 * ws0);
                    f_acc[0][in][3] += (float)i_acc[0][in][3] * (as01 * ws1);

                    f_acc[1][in][0] += (float)i_acc[1][in][0] * (as10 * ws0);
                    f_acc[1][in][1] += (float)i_acc[1][in][1] * (as10 * ws1);
                    f_acc[1][in][2] += (float)i_acc[1][in][2] * (as11 * ws0);
                    f_acc[1][in][3] += (float)i_acc[1][in][3] * (as11 * ws1);
                }
            }
            syncthreads();
        }
    }

    float* y_f32 = (float*)y_ptr;
    u16* y_f16 = (u16*)y_ptr;
    for (int in = 0; in < 4; ++in) {
        const int c0 = gc_col0 + in * 8;
        const int c1 = c0 + 1;
        const float b0 = (flags & FLAG_BIAS) && c0 < n ? bias[c0] : 0.0f;
        const float b1 = (flags & FLAG_BIAS) && c1 < n ? bias[c1] : 0.0f;
        for (int im = 0; im < 2; ++im) {
            const int r0 = row_base + warp_m * 32 + im * 16 + group_id;
            const int r1 = r0 + 8;
            if (r0 < m) {
                const u64 base = (u64)r0 * n;
                if (c0 < n) {
                    float v = apply_epilogue(f_acc[im][in][0], flags, b0);
                    if (Y_IS_F16) y_f16[base + c0] = f32_to_f16_bits(v);
                    else y_f32[base + c0] = v;
                }
                if (c1 < n) {
                    float v = apply_epilogue(f_acc[im][in][1], flags, b1);
                    if (Y_IS_F16) y_f16[base + c1] = f32_to_f16_bits(v);
                    else y_f32[base + c1] = v;
                }
            }
            if (r1 < m) {
                const u64 base = (u64)r1 * n;
                if (c0 < n) {
                    float v = apply_epilogue(f_acc[im][in][2], flags, b0);
                    if (Y_IS_F16) y_f16[base + c0] = f32_to_f16_bits(v);
                    else y_f32[base + c0] = v;
                }
                if (c1 < n) {
                    float v = apply_epilogue(f_acc[im][in][3], flags, b1);
                    if (Y_IS_F16) y_f16[base + c1] = f32_to_f16_bits(v);
                    else y_f32[base + c1] = v;
                }
            }
        }
    }
}

extern "C" __global__ void gemm_int8_tc_g128(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<7, false>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_int8_tc_g32(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, false>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_int8_tc_g128_f16out(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    u16* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<7, true>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_int8_tc_g32_f16out(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    u16* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, true>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_int8_tc_g128_32x64(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;

    const int row_base = bid_y() * 32;
    const int col_base = bid_x() * 64;
    if (row_base >= m || col_base >= n) return;

    __shared__ u32x4 As[128]; // 32 rows x 4 vec4
    __shared__ u32x4 Bs[256]; // 64 rows x 4 vec4

    float f_acc[4][4];
#pragma unroll
    for (int in = 0; in < 4; ++in) {
        f_acc[in][0] = 0.0f; f_acc[in][1] = 0.0f; f_acc[in][2] = 0.0f; f_acc[in][3] = 0.0f;
    }

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int groups_per_row = k >> 7;
    const int w_words_per_row = k >> 2;
    const int gr_row0 = row_base + warp_m * 16 + group_id;
    const int gc_col0 = col_base + warp_n * 32 + tid4 * 2;

    for (int g = 0; g < groups_per_row; ++g) {
        i32 i_acc[4][4];
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            i_acc[in][0] = 0; i_acc[in][1] = 0; i_acc[in][2] = 0; i_acc[in][3] = 0;
        }
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_tile = (g << 7) + (sub << 6);
            {
                const int r = tid >> 2;
                const int c = tid & 3;
                const int swiz = c ^ ((r >> 1) & 3);
                const int gr = row_base + r;
                const int gk = k_tile + (c << 4);
                As[r * 4 + swiz] = (gr < m) ? *(const u32x4*)(xq + (u64)gr * k + gk)
                                            : u32x4{0u, 0u, 0u, 0u};
            }
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = tid + step * 128;
                const int r = idx >> 2;
                const int c = idx & 3;
                const int swiz = c ^ ((r >> 1) & 3);
                const int gn = col_base + r;
                const int gk = k_tile + (c << 4);
                Bs[r * 4 + swiz] = (gn < n) ? *(const u32x4*)(w + (u64)gn * w_words_per_row + (gk >> 2))
                                            : u32x4{0u, 0u, 0u, 0u};
            }
            syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_base = ks << 1;
                const int ar = warp_m * 16 + (lane & 15);
                const int ac = c_base + (lane >> 4);
                u32 a0, a1, a2, a3;
                ldmatrix_x4(smem_u32(&As[ar * 4 + (ac ^ ((ar >> 1) & 3))]), a0, a1, a2, a3);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int br = warp_n * 32 + in * 8 + (lane & 7);
                    const int bc = c_base + ((lane >> 3) & 1);
                    u32 b0, b1;
                    ldmatrix_x2(smem_u32(&Bs[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
                    mma_m16n8k32_s8(i_acc[in][0], i_acc[in][1], i_acc[in][2], i_acc[in][3], a0, a1, a2, a3, b0, b1);
                }
            }
            syncthreads();
        }
        const float as0 = (gr_row0 < m) ? xs[(u64)gr_row0 * groups_per_row + g] : 0.0f;
        const float as1 = (gr_row0 + 8 < m) ? xs[(u64)(gr_row0 + 8) * groups_per_row + g] : 0.0f;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = gc_col0 + in * 8;
            const int c1 = c0 + 1;
            const float ws0 = (c0 < n) ? ws[(u64)c0 * groups_per_row + g] : 0.0f;
            const float ws1 = (c1 < n) ? ws[(u64)c1 * groups_per_row + g] : 0.0f;
            f_acc[in][0] += (float)i_acc[in][0] * (as0 * ws0);
            f_acc[in][1] += (float)i_acc[in][1] * (as0 * ws1);
            f_acc[in][2] += (float)i_acc[in][2] * (as1 * ws0);
            f_acc[in][3] += (float)i_acc[in][3] * (as1 * ws1);
        }
    }
    const int r0 = gr_row0;
    const int r1 = gr_row0 + 8;
#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = gc_col0 + in * 8;
        const int c1 = c0 + 1;
        const float b0 = (flags & FLAG_BIAS) && c0 < n ? bias[c0] : 0.0f;
        const float b1 = (flags & FLAG_BIAS) && c1 < n ? bias[c1] : 0.0f;
        if (r0 < m) {
            if (c0 < n) y[(u64)r0 * n + c0] = apply_epilogue(f_acc[in][0], flags, b0);
            if (c1 < n) y[(u64)r0 * n + c1] = apply_epilogue(f_acc[in][1], flags, b1);
        }
        if (r1 < m) {
            if (c0 < n) y[(u64)r1 * n + c0] = apply_epilogue(f_acc[in][2], flags, b0);
            if (c1 < n) y[(u64)r1 * n + c1] = apply_epilogue(f_acc[in][3], flags, b1);
        }
    }
}

// ============================================================================
// 3. Ternary 2-bit Tensor Core GEMM (BM=64, BN=64, BK=64, 4 warps = 128 threads)
//    16 two-bit codes per u32, code-1 in {-1, 0, +1}, group=128.
// ============================================================================
__device__ __forceinline__ u32 unpack_tern_byte(u32 b) {
    u32 x = (b & 3u) | ((b & 0x0cu) << 6) | ((b & 0x30u) << 12) | ((b & 0xc0u) << 18);
    return ((x | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

__device__ __forceinline__ u32 unpack_tern4(u32 b) {
    // Expand 4 packed 2-bit codes in bits [7:0] into 4 signed i8 bytes (0->-1, 1->0, 2/3->+1)
    // using branchless borrow-free SWAR (zero shared-memory LUT bank conflicts).
    u32 x = (b & 0x03u)
          | ((b & 0x0cu) << 6)
          | ((b & 0x30u) << 12)
          | ((b & 0xc0u) << 18);
    x &= ~((x & (x >> 1)) & 0x01010101u);
    return ((x | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

extern "C" __global__ void gemm_ternary_tc(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ codes,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;

    const int row_base = bid_y() * 64;
    const int col_base = bid_x() * 64;
    if (row_base >= m || col_base >= n) return;

    __shared__ u32x4 As[256]; // 4096 B
    __shared__ u32x4 Bs[256]; // 4096 B

    float f_acc[2][4][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            f_acc[im][in][0] = 0.0f;
            f_acc[im][in][1] = 0.0f;
            f_acc[im][in][2] = 0.0f;
            f_acc[im][in][3] = 0.0f;
        }
    }

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int groups_per_row = k >> 7;
    const int words_per_row = k >> 4;
    const int gr_row0 = row_base + warp_m * 32 + group_id;
    const int gr_row1 = gr_row0 + 16;
    const int gc_col0 = col_base + warp_n * 32 + tid4 * 2;

    for (int g = 0; g < groups_per_row; ++g) {
        i32 i_acc[2][4][4];
#pragma unroll
        for (int im = 0; im < 2; ++im) {
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                i_acc[im][in][0] = 0;
                i_acc[im][in][1] = 0;
                i_acc[im][in][2] = 0;
                i_acc[im][in][3] = 0;
            }
        }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_tile = (g << 7) + (sub << 6);
            // Load A: 64x64 bytes (2 vec4 per thread)
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = tid + step * 128;
                const int r = idx >> 2;
                const int c = idx & 3;
                const int swiz = c ^ ((r >> 1) & 3);
                const int gr = row_base + r;
                const int gk = k_tile + (c << 4);
                As[r * 4 + swiz] = (gr < m) ? *(const u32x4*)(xq + (u64)gr * k + gk)
                                            : u32x4{0u, 0u, 0u, 0u};
            }
            // Load B: 64 rows x 4 words/row = 128 half-rows (2 words = 8 bytes per thread)
            {
                const int r = tid >> 1;
                const int half = tid & 1; // 0: c=0,1 (k 0..31), 1: c=2,3 (k 32..63)
                const int gn = col_base + r;
                u32x2 wpair = {0x55555555u, 0x55555555u};
                if (gn < n) {
                    wpair = *(const u32x2*)(codes + (u64)gn * words_per_row + (k_tile >> 4) + (half << 1));
                } else {
                    wpair = {0x55555555u, 0x55555555u};
                }
                const int c0 = half * 2;
                const int c1 = c0 + 1;
                const u32 w0 = wpair.x;
                const u32 w1 = wpair.y;
                u32x4 bv0 = {
                    unpack_tern4(w0 & 0xffu),
                    unpack_tern4((w0 >> 8) & 0xffu),
                    unpack_tern4((w0 >> 16) & 0xffu),
                    unpack_tern4((w0 >> 24) & 0xffu),
                };
                u32x4 bv1 = {
                    unpack_tern4(w1 & 0xffu),
                    unpack_tern4((w1 >> 8) & 0xffu),
                    unpack_tern4((w1 >> 16) & 0xffu),
                    unpack_tern4((w1 >> 24) & 0xffu),
                };
                const int sw = (r >> 1) & 3;
                Bs[r * 4 + (c0 ^ sw)] = bv0;
                Bs[r * 4 + (c1 ^ sw)] = bv1;
            }
            syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_base = ks << 1;
                u32 a_frag[2][4];
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ar = warp_m * 32 + im * 16 + (lane & 15);
                    const int ac = c_base + (lane >> 4);
                    ldmatrix_x4(smem_u32(&As[ar * 4 + (ac ^ ((ar >> 1) & 3))]),
                                a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3]);
                }
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int br = warp_n * 32 + in * 8 + (lane & 7);
                    const int bc = c_base + ((lane >> 3) & 1);
                    u32 b0, b1;
                    ldmatrix_x2(smem_u32(&Bs[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
#pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        mma_m16n8k32_s8(
                            i_acc[im][in][0], i_acc[im][in][1], i_acc[im][in][2], i_acc[im][in][3],
                            a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                            b0, b1);
                    }
                }
            }
            syncthreads();
        }

        const float as00 = (gr_row0 < m) ? xs[(u64)gr_row0 * groups_per_row + g] : 0.0f;
        const float as01 = (gr_row0 + 8 < m) ? xs[(u64)(gr_row0 + 8) * groups_per_row + g] : 0.0f;
        const float as10 = (gr_row1 < m) ? xs[(u64)gr_row1 * groups_per_row + g] : 0.0f;
        const float as11 = (gr_row1 + 8 < m) ? xs[(u64)(gr_row1 + 8) * groups_per_row + g] : 0.0f;

#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = gc_col0 + in * 8;
            const int c1 = c0 + 1;
            const float ws0 = (c0 < n) ? ws[(u64)c0 * groups_per_row + g] : 0.0f;
            const float ws1 = (c1 < n) ? ws[(u64)c1 * groups_per_row + g] : 0.0f;

            f_acc[0][in][0] += (float)i_acc[0][in][0] * (as00 * ws0);
            f_acc[0][in][1] += (float)i_acc[0][in][1] * (as00 * ws1);
            f_acc[0][in][2] += (float)i_acc[0][in][2] * (as01 * ws0);
            f_acc[0][in][3] += (float)i_acc[0][in][3] * (as01 * ws1);

            f_acc[1][in][0] += (float)i_acc[1][in][0] * (as10 * ws0);
            f_acc[1][in][1] += (float)i_acc[1][in][1] * (as10 * ws1);
            f_acc[1][in][2] += (float)i_acc[1][in][2] * (as11 * ws0);
            f_acc[1][in][3] += (float)i_acc[1][in][3] * (as11 * ws1);
        }
    }

#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = gc_col0 + in * 8;
        const int c1 = c0 + 1;
        const float b0 = (flags & FLAG_BIAS) && c0 < n ? bias[c0] : 0.0f;
        const float b1 = (flags & FLAG_BIAS) && c1 < n ? bias[c1] : 0.0f;
#pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int r0 = row_base + warp_m * 32 + im * 16 + group_id;
            const int r1 = r0 + 8;
            if (r0 < m) {
                const u64 base = (u64)r0 * n;
                if (c0 < n) y[base + c0] = apply_epilogue(f_acc[im][in][0], flags, b0);
                if (c1 < n) y[base + c1] = apply_epilogue(f_acc[im][in][1], flags, b1);
            }
            if (r1 < m) {
                const u64 base = (u64)r1 * n;
                if (c0 < n) y[base + c0] = apply_epilogue(f_acc[im][in][2], flags, b0);
                if (c1 < n) y[base + c1] = apply_epilogue(f_acc[im][in][3], flags, b1);
            }
        }
    }
}

extern "C" __global__ void gemm_ternary_tc_32x64(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ codes,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;

    const int row_base = bid_y() * 32;
    const int col_base = bid_x() * 64;
    if (row_base >= m || col_base >= n) return;

    __shared__ u32x4 As[128]; // 32 rows x 4 vec4 = 2048 B
    __shared__ u32x4 Bs[256]; // 64 rows x 4 vec4 = 4096 B

    float f_acc[4][4];
#pragma unroll
    for (int in = 0; in < 4; ++in) {
        f_acc[in][0] = 0.0f; f_acc[in][1] = 0.0f; f_acc[in][2] = 0.0f; f_acc[in][3] = 0.0f;
    }

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int groups_per_row = k >> 7;
    const int words_per_row = k >> 4;
    const int gr_row0 = row_base + warp_m * 16 + group_id;
    const int gc_col0 = col_base + warp_n * 32 + tid4 * 2;

    for (int g = 0; g < groups_per_row; ++g) {
        i32 i_acc[4][4];
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            i_acc[in][0] = 0; i_acc[in][1] = 0; i_acc[in][2] = 0; i_acc[in][3] = 0;
        }
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_tile = (g << 7) + (sub << 6);
            {
                const int r = tid >> 2;
                const int c = tid & 3;
                const int swiz = c ^ ((r >> 1) & 3);
                const int gr = row_base + r;
                const int gk = k_tile + (c << 4);
                As[r * 4 + swiz] = (gr < m) ? *(const u32x4*)(xq + (u64)gr * k + gk)
                                            : u32x4{0u, 0u, 0u, 0u};
            }
            {
                const int r = tid >> 1;
                const int half = tid & 1;
                const int gn = col_base + r;
                u32x2 wpair = {0x55555555u, 0x55555555u};
                if (gn < n) {
                    wpair = *(const u32x2*)(codes + (u64)gn * words_per_row + (k_tile >> 4) + (half << 1));
                }
                const int c0 = half * 2;
                const int c1 = c0 + 1;
                const u32 w0 = wpair.x;
                const u32 w1 = wpair.y;
                u32x4 bv0 = {
                    unpack_tern4(w0 & 0xffu),
                    unpack_tern4((w0 >> 8) & 0xffu),
                    unpack_tern4((w0 >> 16) & 0xffu),
                    unpack_tern4((w0 >> 24) & 0xffu),
                };
                u32x4 bv1 = {
                    unpack_tern4(w1 & 0xffu),
                    unpack_tern4((w1 >> 8) & 0xffu),
                    unpack_tern4((w1 >> 16) & 0xffu),
                    unpack_tern4((w1 >> 24) & 0xffu),
                };
                const int sw = (r >> 1) & 3;
                Bs[r * 4 + (c0 ^ sw)] = bv0;
                Bs[r * 4 + (c1 ^ sw)] = bv1;
            }
            syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_base = ks << 1;
                const int ar = warp_m * 16 + (lane & 15);
                const int ac = c_base + (lane >> 4);
                u32 a0, a1, a2, a3;
                ldmatrix_x4(smem_u32(&As[ar * 4 + (ac ^ ((ar >> 1) & 3))]), a0, a1, a2, a3);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int br = warp_n * 32 + in * 8 + (lane & 7);
                    const int bc = c_base + ((lane >> 3) & 1);
                    u32 b0, b1;
                    ldmatrix_x2(smem_u32(&Bs[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
                    mma_m16n8k32_s8(i_acc[in][0], i_acc[in][1], i_acc[in][2], i_acc[in][3], a0, a1, a2, a3, b0, b1);
                }
            }
            syncthreads();
        }
        const float as0 = (gr_row0 < m) ? xs[(u64)gr_row0 * groups_per_row + g] : 0.0f;
        const float as1 = (gr_row0 + 8 < m) ? xs[(u64)(gr_row0 + 8) * groups_per_row + g] : 0.0f;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = gc_col0 + in * 8;
            const int c1 = c0 + 1;
            const float ws0 = (c0 < n) ? ws[(u64)c0 * groups_per_row + g] : 0.0f;
            const float ws1 = (c1 < n) ? ws[(u64)c1 * groups_per_row + g] : 0.0f;
            f_acc[in][0] += (float)i_acc[in][0] * (as0 * ws0);
            f_acc[in][1] += (float)i_acc[in][1] * (as0 * ws1);
            f_acc[in][2] += (float)i_acc[in][2] * (as1 * ws0);
            f_acc[in][3] += (float)i_acc[in][3] * (as1 * ws1);
        }
    }
    const int r0 = gr_row0;
    const int r1 = gr_row0 + 8;
#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = gc_col0 + in * 8;
        const int c1 = c0 + 1;
        const float b0 = (flags & FLAG_BIAS) && c0 < n ? bias[c0] : 0.0f;
        const float b1 = (flags & FLAG_BIAS) && c1 < n ? bias[c1] : 0.0f;
        if (r0 < m) {
            if (c0 < n) y[(u64)r0 * n + c0] = apply_epilogue(f_acc[in][0], flags, b0);
            if (c1 < n) y[(u64)r0 * n + c1] = apply_epilogue(f_acc[in][1], flags, b1);
        }
        if (r1 < m) {
            if (c0 < n) y[(u64)r1 * n + c0] = apply_epilogue(f_acc[in][2], flags, b0);
            if (c1 < n) y[(u64)r1 * n + c1] = apply_epilogue(f_acc[in][3], flags, b1);
        }
    }
}

// ============================================================================
// 4. Whisper Bidirectional FlashAttention-2 on Tensor Cores (hd = 64)
//    BQ = 64 (4 warps x 16 rows), BK = 32, register-resident softmax.
// ============================================================================
extern "C" __global__ void flash_attn_f16_tc(
    const float* __restrict__ qkv, // [t, 3 * d]
    float* __restrict__ out,       // [t, d]
    int t, int d, int heads, float scale)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int head = bid_y();
    const int q_block = bid_x() * 64;
    if (q_block >= t || head >= heads) return;

    const int qkv_stride4 = (3 * d) >> 2;
    const int head_off4 = (head * 64) >> 2; // head * 16
    const int k_off4 = (d >> 2) + head_off4;
    const int v_off4 = (2 * (d >> 2)) + head_off4;
    const f32x4* qkv4 = (const f32x4*)qkv;

    // 8 KB shared: K_s[32][64] (4 KB) + V_s[32][64] (4 KB), reused as Q_s[64][64] (8 KB) at start!
    // Swizzle: 8 x u32x4 per row -> c_swiz = c ^ (r & 7).
    __shared__ u32x4 kv_smem[512];
    u32x4* k_smem = kv_smem;       // 32 * 8 = 256 vec4
    u32x4* v_smem = kv_smem + 256; // 32 * 8 = 256 vec4

    // Load Q[64, 64] into kv_smem (512 vec4 = 4 vec4 per thread), pre-scaled by `scale`.
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int idx = tid + step * 128; // 0..511
        const int r = idx >> 3;           // 0..63
        const int c = idx & 7;            // 0..7 (each is 8 f16s = 2 f32x4)
        const int gq = q_block + r;
        u32x4 qv = {0u, 0u, 0u, 0u};
        if (gq < t) {
            const u64 base = (u64)gq * qkv_stride4 + head_off4 + (u64)(c << 1);
            const f32x4 f0 = qkv4[base];
            const f32x4 f1 = qkv4[base + 1];
            qv.x = pack_f16x2(f0.x * scale, f0.y * scale);
            qv.y = pack_f16x2(f0.z * scale, f0.w * scale);
            qv.z = pack_f16x2(f1.x * scale, f1.y * scale);
            qv.w = pack_f16x2(f1.z * scale, f1.w * scale);
        }
        kv_smem[r * 8 + (c ^ (r & 7))] = qv;
    }
    syncthreads();

    // Load warp's 16x64 Q tile into registers via ldmatrix.x4 (4 k=16 chunks).
    u32 q_frag[4][4];
    const int q_warp_base = wid * 16;
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        const int r = q_warp_base + (lane & 15);
        const int c = (kd << 1) + (lane >> 4);
        ldmatrix_x4(smem_u32(&kv_smem[r * 8 + (c ^ (r & 7))]),
                    q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3]);
    }
    syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m_row[2] = {-1e30f, -1e30f};
    float l_row[2] = {0.0f, 0.0f};

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const float neg_inf = bits_to_f32(0xff800000u);

    for (int k_tile = 0; k_tile < t; k_tile += 32) {
        // Load K[32, 64] (256 vec4 = 2/thread) and V[32, 64] (256 vec4 = 2/thread) into k_smem / v_smem.
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int idx = tid + step * 128; // 0..255
            const int r = idx >> 3;           // 0..31
            const int c = idx & 7;            // 0..7
            const int gk = k_tile + r;
            const int swiz = c ^ (r & 7);
            u32x4 kv = {0u, 0u, 0u, 0u};
            u32x4 vv = {0u, 0u, 0u, 0u};
            if (gk < t) {
                const u64 kbase = (u64)gk * qkv_stride4 + k_off4 + (u64)(c << 1);
                const f32x4 kf0 = qkv4[kbase];
                const f32x4 kf1 = qkv4[kbase + 1];
                kv.x = pack_f16x2(kf0.x, kf0.y);
                kv.y = pack_f16x2(kf0.z, kf0.w);
                kv.z = pack_f16x2(kf1.x, kf1.y);
                kv.w = pack_f16x2(kf1.z, kf1.w);

                const u64 vbase = (u64)gk * qkv_stride4 + v_off4 + (u64)(c << 1);
                const f32x4 vf0 = qkv4[vbase];
                const f32x4 vf1 = qkv4[vbase + 1];
                vv.x = pack_f16x2(vf0.x, vf0.y);
                vv.y = pack_f16x2(vf0.z, vf0.w);
                vv.z = pack_f16x2(vf1.x, vf1.y);
                vv.w = pack_f16x2(vf1.z, vf1.w);
            }
            k_smem[r * 8 + swiz] = kv;
            v_smem[r * 8 + swiz] = vv;
        }
        syncthreads();

        // S[16, 32] = Q[16, 64] @ K^T[64, 32] -> 4 tiles of 16x8
        float s_acc[4][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            s_acc[kt][0] = 0.0f;
            s_acc[kt][1] = 0.0f;
            s_acc[kt][2] = 0.0f;
            s_acc[kt][3] = 0.0f;
        }
#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int br = kt * 8 + (lane & 7);
                const int bc = (kd << 1) + ((lane >> 3) & 1);
                u32 b0, b1;
                ldmatrix_x2(smem_u32(&k_smem[br * 8 + (bc ^ (br & 7))]), b0, b1);
                mma_m16n8k16_f16(
                    s_acc[kt][0], s_acc[kt][1], s_acc[kt][2], s_acc[kt][3],
                    q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                    b0, b1);
            }
        }

        // Mask out-of-bounds keys and find per-row tile max across the 4 threads per row.
        float tmax0 = neg_inf;
        float tmax1 = neg_inf;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int key0 = k_tile + kt * 8 + tid4 * 2;
            const int key1 = key0 + 1;
            if (key0 >= t) { s_acc[kt][0] = neg_inf; s_acc[kt][2] = neg_inf; }
            if (key1 >= t) { s_acc[kt][1] = neg_inf; s_acc[kt][3] = neg_inf; }
            tmax0 = fmaxf_fast(tmax0, fmaxf_fast(s_acc[kt][0], s_acc[kt][1]));
            tmax1 = fmaxf_fast(tmax1, fmaxf_fast(s_acc[kt][2], s_acc[kt][3]));
        }
        tmax0 = fmaxf_fast(tmax0, shfl_bfly_f32(tmax0, 1));
        tmax0 = fmaxf_fast(tmax0, shfl_bfly_f32(tmax0, 2));
        tmax1 = fmaxf_fast(tmax1, shfl_bfly_f32(tmax1, 1));
        tmax1 = fmaxf_fast(tmax1, shfl_bfly_f32(tmax1, 2));

        const float m_new0 = (k_tile == 0) ? tmax0 : fmaxf_fast(m_row[0], tmax0);
        const float m_new1 = (k_tile == 0) ? tmax1 : fmaxf_fast(m_row[1], tmax1);
        const float alpha0 = (k_tile == 0) ? 0.0f : expf_fast(m_row[0] - m_new0);
        const float alpha1 = (k_tile == 0) ? 0.0f : expf_fast(m_row[1] - m_new1);

#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }
        l_row[0] *= alpha0;
        l_row[1] *= alpha1;
        m_row[0] = m_new0;
        m_row[1] = m_new1;

        float l_tile0 = 0.0f;
        float l_tile1 = 0.0f;
        u32 p_frag[2][4]; // 2 k-steps (0..15, 16..31)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kt0 = ks * 2;
            const int kt1 = kt0 + 1;
            const int k0a = k_tile + kt0 * 8 + tid4 * 2;
            const int k0b = k0a + 1;
            const int k1a = k_tile + kt1 * 8 + tid4 * 2;
            const int k1b = k1a + 1;

            const float p00 = (k0a < t) ? expf_fast(s_acc[kt0][0] - m_new0) : 0.0f;
            const float p01 = (k0b < t) ? expf_fast(s_acc[kt0][1] - m_new0) : 0.0f;
            const float p02 = (k0a < t) ? expf_fast(s_acc[kt0][2] - m_new1) : 0.0f;
            const float p03 = (k0b < t) ? expf_fast(s_acc[kt0][3] - m_new1) : 0.0f;

            const float p10 = (k1a < t) ? expf_fast(s_acc[kt1][0] - m_new0) : 0.0f;
            const float p11 = (k1b < t) ? expf_fast(s_acc[kt1][1] - m_new0) : 0.0f;
            const float p12 = (k1a < t) ? expf_fast(s_acc[kt1][2] - m_new1) : 0.0f;
            const float p13 = (k1b < t) ? expf_fast(s_acc[kt1][3] - m_new1) : 0.0f;

            l_tile0 += (p00 + p01) + (p10 + p11);
            l_tile1 += (p02 + p03) + (p12 + p13);

            p_frag[ks][0] = pack_f16x2(p00, p01);
            p_frag[ks][1] = pack_f16x2(p02, p03);
            p_frag[ks][2] = pack_f16x2(p10, p11);
            p_frag[ks][3] = pack_f16x2(p12, p13);
        }
        l_tile0 += shfl_bfly_f32(l_tile0, 1);
        l_tile0 += shfl_bfly_f32(l_tile0, 2);
        l_tile1 += shfl_bfly_f32(l_tile1, 1);
        l_tile1 += shfl_bfly_f32(l_tile1, 2);
        l_row[0] += l_tile0;
        l_row[1] += l_tile1;

        // O_acc += P[16, 32] @ V[32, 64]
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int vr = ks * 16 + (lane & 15);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                u32 v0, v1;
                ldmatrix_x2_trans(smem_u32(&v_smem[vr * 8 + (dt ^ (vr & 7))]), v0, v1);
                mma_m16n8k16_f16(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                    v0, v1);
            }
        }
        syncthreads();
    }

    const float inv_l0 = (l_row[0] > 0.0f) ? div_rn(1.0f, l_row[0]) : 0.0f;
    const float inv_l1 = (l_row[1] > 0.0f) ? div_rn(1.0f, l_row[1]) : 0.0f;
    const int gr0 = q_block + q_warp_base + group_id;
    const int gr1 = gr0 + 8;
    const int out_head_off = head * 64;

    if (gr0 < t) {
        const u64 base = (u64)gr0 * d + out_head_off;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int c = dt * 8 + tid4 * 2;
            out[base + c] = o_acc[dt][0] * inv_l0;
            out[base + c + 1] = o_acc[dt][1] * inv_l0;
        }
    }
    if (gr1 < t) {
        const u64 base = (u64)gr1 * d + out_head_off;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int c = dt * 8 + tid4 * 2;
            out[base + c] = o_acc[dt][2] * inv_l1;
            out[base + c + 1] = o_acc[dt][3] * inv_l1;
        }
    }
}

// ============================================================================
// 5. FastConformer Relative-Position FlashAttention
//    Reads qkv [t, 3*d], pos [2*reach+1, d], bias_u [d], bias_v [d], writes out [t, d].
//    Fast Tensor Core path (hd == 64 or hd == 128) + general fallback.
// ============================================================================
template <int HD>
__device__ __forceinline__ void rel_pos_flash_attn_tc_impl(
    const float* __restrict__ qkv,
    const float* __restrict__ pos,
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    float* __restrict__ out,
    const int* lengths, int heads, int reach, float scale)
{
    const int t = lengths[0];
    // BQ = 32 (2 warps x 16 rows = 64 threads), BK = 32.
    const int tid = tid_x();
    const int wid = tid >> 5; // 0 or 1
    const int lane = tid & 31;
    const int head = bid_y();
    const int q_block = bid_x() * 32;
    if (q_block >= t || head >= heads) return;

    const int d = heads * HD;
    const int head_off = head * HD;
    const int k_off = d + head_off;
    const int v_off = 2 * d + head_off;
    const int qkv_stride = 3 * d;
    const int positions = 2 * reach + 1;

    constexpr int HD_VEC4 = HD / 8; // 8 for HD=64, 16 for HD=128
    constexpr int HD_STEPS = HD / 16;

    // Shared memory layout (all fits in 48 KB even for HD=128):
    // Qu_s: 32 * HD f16 (4 KB for 64, 8 KB for 128)
    // Qv_s: 32 * HD f16 (4 KB for 64, 8 KB for 128)
    // KVR_s: 64 * 64 f16 (8 KB) -- processes 64-dim chunk of K/R/V at a time!
    // S_rel: 2 * 16 * 49 float (6,272 B)
    // Total: 22.3 KB (HD=64) or 30.3 KB (HD=128).
    __shared__ u32x4 Qu_s[32 * HD_VEC4];
    __shared__ u32x4 Qv_s[32 * HD_VEC4];
    __shared__ u32x4 KVR_s[64 * 8];
    __shared__ float S_rel[2][16][49];

    // Load Q_u and Q_v into shared memory (32 * HD_VEC4 vec4 = 256 or 512 vec4).
    for (int idx = tid; idx < 32 * HD_VEC4; idx += 64) {
        const int r = idx / HD_VEC4;
        const int c = idx % HD_VEC4;
        const int swiz = c ^ (r & 7);
        const int gq = q_block + r;
        u32x4 quv = {0u, 0u, 0u, 0u};
        u32x4 qvv = {0u, 0u, 0u, 0u};
        if (gq < t) {
            const u64 q_idx = (u64)gq * qkv_stride + head_off + (c << 3);
            const int b_idx = head_off + (c << 3);
            const f32x4 q0 = *(const f32x4*)(qkv + q_idx);
            const f32x4 q1 = *(const f32x4*)(qkv + q_idx + 4);
            const f32x4 u0 = *(const f32x4*)(bias_u + b_idx);
            const f32x4 u1 = *(const f32x4*)(bias_u + b_idx + 4);
            const f32x4 v0 = *(const f32x4*)(bias_v + b_idx);
            const f32x4 v1 = *(const f32x4*)(bias_v + b_idx + 4);
            quv.x = pack_f16x2(q0.x + u0.x, q0.y + u0.y);
            quv.y = pack_f16x2(q0.z + u0.z, q0.w + u0.w);
            quv.z = pack_f16x2(q1.x + u1.x, q1.y + u1.y);
            quv.w = pack_f16x2(q1.z + u1.z, q1.w + u1.w);
            qvv.x = pack_f16x2(q0.x + v0.x, q0.y + v0.y);
            qvv.y = pack_f16x2(q0.z + v0.z, q0.w + v0.w);
            qvv.z = pack_f16x2(q1.x + v1.x, q1.y + v1.y);
            qvv.w = pack_f16x2(q1.z + v1.z, q1.w + v1.w);
        }
        Qu_s[r * HD_VEC4 + swiz] = quv;
        Qv_s[r * HD_VEC4 + swiz] = qvv;
    }
    syncthreads();

    constexpr int D_TILES = HD / 8; // 8 for 64, 16 for 128
    float o_acc[D_TILES][4];
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m_row[2] = {bits_to_f32(0xff800000u), bits_to_f32(0xff800000u)};
    float l_row[2] = {0.0f, 0.0f};

    const int q_warp_base = wid * 16;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const float neg_inf = bits_to_f32(0xff800000u);

    for (int k_tile = 0; k_tile < t; k_tile += 32) {
        float s_acc[4][4]; // 16x32 Q_u @ K^T
        float t_acc[6][4]; // 16x48 Q_v @ R_band^T
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            s_acc[kt][0] = 0.0f; s_acc[kt][1] = 0.0f; s_acc[kt][2] = 0.0f; s_acc[kt][3] = 0.0f;
        }
#pragma unroll
        for (int rt = 0; rt < 6; ++rt) {
            t_acc[rt][0] = 0.0f; t_acc[rt][1] = 0.0f; t_acc[rt][2] = 0.0f; t_acc[rt][3] = 0.0f;
        }

        const int r_min = reach + k_tile - q_block - 31;
        const int r_warp_off = (wid == 0) ? 16 : 0;

        // Loop over 64-dim chunks of HD.
        for (int e0 = 0; e0 < HD; e0 += 64) {
            const int e_vec_off = e0 >> 3;
            // (1) Load K[32, 64] into KVR_s[0..31][0..7]
            for (int idx = tid; idx < 256; idx += 64) {
                const int r = idx >> 3;
                const int c = idx & 7;
                const int gk = k_tile + r;
                u32x4 kv = {0u, 0u, 0u, 0u};
                if (gk < t) {
                    const u64 k_idx = (u64)gk * qkv_stride + k_off + e0 + (c << 3);
                    const f32x4 f0 = *(const f32x4*)(qkv + k_idx);
                    const f32x4 f1 = *(const f32x4*)(qkv + k_idx + 4);
                    kv.x = pack_f16x2(f0.x, f0.y);
                    kv.y = pack_f16x2(f0.z, f0.w);
                    kv.z = pack_f16x2(f1.x, f1.y);
                    kv.w = pack_f16x2(f1.z, f1.w);
                }
                KVR_s[r * 8 + (c ^ (r & 7))] = kv;
            }
            syncthreads();

#pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                const int qr = q_warp_base + (lane & 15);
                const int qc = e_vec_off + (kd << 1) + (lane >> 4);
                u32 a0, a1, a2, a3;
                ldmatrix_x4(smem_u32(&Qu_s[qr * HD_VEC4 + (qc ^ (qr & 7))]), a0, a1, a2, a3);
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const int br = kt * 8 + (lane & 7);
                    const int bc = (kd << 1) + ((lane >> 3) & 1);
                    u32 b0, b1;
                    ldmatrix_x2(smem_u32(&KVR_s[br * 8 + (bc ^ (br & 7))]), b0, b1);
                    mma_m16n8k16_f16(
                        s_acc[kt][0], s_acc[kt][1], s_acc[kt][2], s_acc[kt][3],
                        a0, a1, a2, a3, b0, b1);
                }
            }
            syncthreads();

            // (2) Load R_band[63, 64] (row 63 zero) into KVR_s[0..63][0..7]
            for (int idx = tid; idx < 512; idx += 64) {
                const int r = idx >> 3;
                const int c = idx & 7;
                const int pos_row = r_min + r;
                u32x4 rv = {0u, 0u, 0u, 0u};
                if (r < 63 && pos_row >= 0 && pos_row < positions) {
                    const u64 r_idx = (u64)pos_row * d + head_off + e0 + (c << 3);
                    const f32x4 f0 = *(const f32x4*)(pos + r_idx);
                    const f32x4 f1 = *(const f32x4*)(pos + r_idx + 4);
                    rv.x = pack_f16x2(f0.x, f0.y);
                    rv.y = pack_f16x2(f0.z, f0.w);
                    rv.z = pack_f16x2(f1.x, f1.y);
                    rv.w = pack_f16x2(f1.z, f1.w);
                }
                KVR_s[r * 8 + (c ^ (r & 7))] = rv;
            }
            syncthreads();

#pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                const int qr = q_warp_base + (lane & 15);
                const int qc = e_vec_off + (kd << 1) + (lane >> 4);
                u32 a0, a1, a2, a3;
                ldmatrix_x4(smem_u32(&Qv_s[qr * HD_VEC4 + (qc ^ (qr & 7))]), a0, a1, a2, a3);
#pragma unroll
                for (int rt = 0; rt < 6; ++rt) {
                    const int br = r_warp_off + rt * 8 + (lane & 7);
                    const int bc = (kd << 1) + ((lane >> 3) & 1);
                    u32 b0, b1;
                    ldmatrix_x2(smem_u32(&KVR_s[br * 8 + (bc ^ (br & 7))]), b0, b1);
                    mma_m16n8k16_f16(
                        t_acc[rt][0], t_acc[rt][1], t_acc[rt][2], t_acc[rt][3],
                        a0, a1, a2, a3, b0, b1);
                }
            }
            syncthreads();
        }

        // Write t_acc into S_rel[wid]
#pragma unroll
        for (int rt = 0; rt < 6; ++rt) {
            const int c0 = rt * 8 + tid4 * 2;
            S_rel[wid][group_id][c0] = t_acc[rt][0];
            S_rel[wid][group_id][c0 + 1] = t_acc[rt][1];
            S_rel[wid][group_id + 8][c0] = t_acc[rt][2];
            S_rel[wid][group_id + 8][c0 + 1] = t_acc[rt][3];
        }
        syncwarp();

        // Combine (content + pos) * scale, mask out-of-bounds keys, and run online softmax
        float tmax0 = neg_inf;
        float tmax1 = neg_inf;
        const int r0_off = 15 - group_id;
        const int r1_off = 15 - (group_id + 8);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int j0 = kt * 8 + tid4 * 2;
            const int j1 = j0 + 1;
            const int key0 = k_tile + j0;
            const int key1 = k_tile + j1;
            if (key0 < t) {
                s_acc[kt][0] = (s_acc[kt][0] + S_rel[wid][group_id][r0_off + j0]) * scale;
                s_acc[kt][2] = (s_acc[kt][2] + S_rel[wid][group_id + 8][r1_off + j0]) * scale;
            } else {
                s_acc[kt][0] = neg_inf;
                s_acc[kt][2] = neg_inf;
            }
            if (key1 < t) {
                s_acc[kt][1] = (s_acc[kt][1] + S_rel[wid][group_id][r0_off + j1]) * scale;
                s_acc[kt][3] = (s_acc[kt][3] + S_rel[wid][group_id + 8][r1_off + j1]) * scale;
            } else {
                s_acc[kt][1] = neg_inf;
                s_acc[kt][3] = neg_inf;
            }
            tmax0 = fmaxf_fast(tmax0, fmaxf_fast(s_acc[kt][0], s_acc[kt][1]));
            tmax1 = fmaxf_fast(tmax1, fmaxf_fast(s_acc[kt][2], s_acc[kt][3]));
        }
        tmax0 = fmaxf_fast(tmax0, shfl_bfly_f32(tmax0, 1));
        tmax0 = fmaxf_fast(tmax0, shfl_bfly_f32(tmax0, 2));
        tmax1 = fmaxf_fast(tmax1, shfl_bfly_f32(tmax1, 1));
        tmax1 = fmaxf_fast(tmax1, shfl_bfly_f32(tmax1, 2));

        const float m_new0 = (k_tile == 0) ? tmax0 : fmaxf_fast(m_row[0], tmax0);
        const float m_new1 = (k_tile == 0) ? tmax1 : fmaxf_fast(m_row[1], tmax1);
        const float alpha0 = (k_tile == 0) ? 0.0f : expf_fast(m_row[0] - m_new0);
        const float alpha1 = (k_tile == 0) ? 0.0f : expf_fast(m_row[1] - m_new1);

#pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }
        l_row[0] *= alpha0;
        l_row[1] *= alpha1;
        m_row[0] = m_new0;
        m_row[1] = m_new1;

        float l_tile0 = 0.0f;
        float l_tile1 = 0.0f;
        u32 p_frag[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kt0 = ks * 2;
            const int kt1 = kt0 + 1;
            const int k0a = k_tile + kt0 * 8 + tid4 * 2;
            const int k0b = k0a + 1;
            const int k1a = k_tile + kt1 * 8 + tid4 * 2;
            const int k1b = k1a + 1;

            const float p00 = (k0a < t) ? expf_fast(s_acc[kt0][0] - m_new0) : 0.0f;
            const float p01 = (k0b < t) ? expf_fast(s_acc[kt0][1] - m_new0) : 0.0f;
            const float p02 = (k0a < t) ? expf_fast(s_acc[kt0][2] - m_new1) : 0.0f;
            const float p03 = (k0b < t) ? expf_fast(s_acc[kt0][3] - m_new1) : 0.0f;

            const float p10 = (k1a < t) ? expf_fast(s_acc[kt1][0] - m_new0) : 0.0f;
            const float p11 = (k1b < t) ? expf_fast(s_acc[kt1][1] - m_new0) : 0.0f;
            const float p12 = (k1a < t) ? expf_fast(s_acc[kt1][2] - m_new1) : 0.0f;
            const float p13 = (k1b < t) ? expf_fast(s_acc[kt1][3] - m_new1) : 0.0f;

            l_tile0 += (p00 + p01) + (p10 + p11);
            l_tile1 += (p02 + p03) + (p12 + p13);

            p_frag[ks][0] = pack_f16x2(p00, p01);
            p_frag[ks][1] = pack_f16x2(p02, p03);
            p_frag[ks][2] = pack_f16x2(p10, p11);
            p_frag[ks][3] = pack_f16x2(p12, p13);
        }
        l_tile0 += shfl_bfly_f32(l_tile0, 1);
        l_tile0 += shfl_bfly_f32(l_tile0, 2);
        l_tile1 += shfl_bfly_f32(l_tile1, 1);
        l_tile1 += shfl_bfly_f32(l_tile1, 2);
        l_row[0] += l_tile0;
        l_row[1] += l_tile1;

        // P @ V in 64-dim chunks
        for (int e0 = 0; e0 < HD; e0 += 64) {
            const int d_tile_off = e0 >> 3;
            for (int idx = tid; idx < 256; idx += 64) {
                const int r = idx >> 3;
                const int c = idx & 7;
                const int gk = k_tile + r;
                u32x4 vv = {0u, 0u, 0u, 0u};
                if (gk < t) {
                    const u64 v_idx = (u64)gk * qkv_stride + v_off + e0 + (c << 3);
                    const f32x4 f0 = *(const f32x4*)(qkv + v_idx);
                    const f32x4 f1 = *(const f32x4*)(qkv + v_idx + 4);
                    vv.x = pack_f16x2(f0.x, f0.y);
                    vv.y = pack_f16x2(f0.z, f0.w);
                    vv.z = pack_f16x2(f1.x, f1.y);
                    vv.w = pack_f16x2(f1.z, f1.w);
                }
                KVR_s[r * 8 + (c ^ (r & 7))] = vv;
            }
            syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int vr = ks * 16 + (lane & 15);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    u32 v0, v1;
                    ldmatrix_x2_trans(smem_u32(&KVR_s[vr * 8 + (dt ^ (vr & 7))]), v0, v1);
                    mma_m16n8k16_f16(
                        o_acc[d_tile_off + dt][0], o_acc[d_tile_off + dt][1],
                        o_acc[d_tile_off + dt][2], o_acc[d_tile_off + dt][3],
                        p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                        v0, v1);
                }
            }
            syncthreads();
        }
    }

    const float inv_l0 = (l_row[0] > 0.0f) ? div_rn(1.0f, l_row[0]) : 0.0f;
    const float inv_l1 = (l_row[1] > 0.0f) ? div_rn(1.0f, l_row[1]) : 0.0f;
    const int gr0 = q_block + q_warp_base + group_id;
    const int gr1 = gr0 + 8;

    if (gr0 < lengths[1]) {
        const u64 base = (u64)gr0 * d + head_off;
#pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            const int c = dt * 8 + tid4 * 2;
            out[base + c] = o_acc[dt][0] * inv_l0;
            out[base + c + 1] = o_acc[dt][1] * inv_l0;
        }
    }
    if (gr1 < lengths[1]) {
        const u64 base = (u64)gr1 * d + head_off;
#pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            const int c = dt * 8 + tid4 * 2;
            out[base + c] = o_acc[dt][2] * inv_l1;
            out[base + c + 1] = o_acc[dt][3] * inv_l1;
        }
    }
}

// General fallback for arbitrary hd (one warp per (head, query) row, 4 warps = 128 threads/block).
extern "C" __global__ void rel_pos_flash_attn_gen(
    const float* __restrict__ qkv,
    const float* __restrict__ pos,
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    float* __restrict__ out,
    const int* lengths, int hd, int heads, int reach, float scale)
{
    const int t = lengths[0];
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int head = bid_y();
    const int q_row = bid_x() * 4 + wid;
    if (q_row >= lengths[1] || head >= heads) return;

    const int d = heads * hd;
    const int head_off = head * hd;
    const int k_off = d + head_off;
    const int v_off = 2 * d + head_off;
    const int qkv_stride = 3 * d;
    const int positions = 2 * reach + 1;

    // Supports hd up to 512 (16 floats/lane in warp).
    float qu[16], qv[16], o_acc[16];
    for (int e = lane, s = 0; e < hd && s < 16; e += 32, ++s) {
        const float qval = qkv[(u64)q_row * qkv_stride + head_off + e];
        qu[s] = qval + bias_u[head_off + e];
        qv[s] = qval + bias_v[head_off + e];
        o_acc[s] = 0.0f;
    }

    float m_i = bits_to_f32(0xff800000u);
    float l_i = 0.0f;
    for (int j = 0; j < t; ++j) {
        const int rel_i = reach + j - q_row;
        const bool rel_ok = (rel_i >= 0 && rel_i < positions);
        float c_dot = 0.0f;
        float p_dot = 0.0f;
        for (int e = lane, s = 0; e < hd && s < 16; e += 32, ++s) {
            c_dot += qu[s] * qkv[(u64)j * qkv_stride + k_off + e];
            if (rel_ok) {
                p_dot += qv[s] * pos[(u64)rel_i * d + head_off + e];
            }
        }
        c_dot = warp_sum(c_dot);
        p_dot = warp_sum(p_dot);
        const float score = (c_dot + p_dot) * scale;
        const float m_new = fmaxf_fast(m_i, score);
        const float alpha = (j == 0) ? 0.0f : expf_fast(m_i - m_new);
        const float p = expf_fast(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        for (int e = lane, s = 0; e < hd && s < 16; e += 32, ++s) {
            o_acc[s] = o_acc[s] * alpha + p * qkv[(u64)j * qkv_stride + v_off + e];
        }
    }
    const float inv_l = (l_i > 0.0f) ? div_rn(1.0f, l_i) : 0.0f;
    for (int e = lane, s = 0; e < hd && s < 16; e += 32, ++s) {
        out[(u64)q_row * d + head_off + e] = o_acc[s] * inv_l;
    }
}

extern "C" __global__ void rel_pos_flash_attn_hd64(
    const float* __restrict__ qkv,
    const float* __restrict__ pos,
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    float* __restrict__ out,
    const int* lengths, int hd, int heads, int reach, float scale)
{
    (void)hd;
    rel_pos_flash_attn_tc_impl<64>(qkv, pos, bias_u, bias_v, out, lengths, heads, reach, scale);
}

extern "C" __global__ void rel_pos_flash_attn_hd128(
    const float* __restrict__ qkv,
    const float* __restrict__ pos,
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    float* __restrict__ out,
    const int* lengths, int hd, int heads, int reach, float scale)
{
    (void)hd;
    rel_pos_flash_attn_tc_impl<128>(qkv, pos, bias_u, bias_v, out, lengths, heads, reach, scale);
}

// ============================================================================
// 6. Quantization & Fused Norm / Activation / Conv Kernels
// ============================================================================
__device__ __forceinline__ i8 quant_scalar(float v, float scale, float inv, bool use_inv) {
    const float scaled = use_inv ? (v * inv) : div_rn(v, scale);
    if (scaled != scaled) return (i8)0;
    i32 q = rni_i32(scaled);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return (i8)q;
}

__device__ __forceinline__ float round_scale_if(float scale, int round_f16) {
    if (!round_f16) return scale;
    return f16_bits_to_f32(f32_to_f16_bits(scale));
}

extern "C" __global__ void quantize_i8(
    const float* __restrict__ x,
    i8* __restrict__ xq,
    float* __restrict__ xs,
    int m, int k, int gshift, int round_f16)
{
    // 128 threads = 4 warps/block -> 4 groups per block.
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groups_per_row = k >> gshift;
    const int group_global = (bid_x() << 2) + wid;
    const int total_groups = m * groups_per_row;
    if (group_global >= total_groups) return;

    const int row = group_global / groups_per_row;
    const int g = group_global - row * groups_per_row;

    if (gshift == 7) {
        const u64 base = (u64)row * k + ((u64)g << 7) + (lane << 2);
        const f32x4 v = *(const f32x4*)(x + base);
        float m0 = (v.x == v.x) ? fabsf_fast(v.x) : 0.0f;
        float m1 = (v.y == v.y) ? fabsf_fast(v.y) : 0.0f;
        float m2 = (v.z == v.z) ? fabsf_fast(v.z) : 0.0f;
        float m3 = (v.w == v.w) ? fabsf_fast(v.w) : 0.0f;
        const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
        const float raw_scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (raw_scale > 1.0e-35f && raw_scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, raw_scale) : 1.0f;
        const i8 q0 = quant_scalar(v.x, raw_scale, inv, use_inv);
        const i8 q1 = quant_scalar(v.y, raw_scale, inv, use_inv);
        const i8 q2 = quant_scalar(v.z, raw_scale, inv, use_inv);
        const i8 q3 = quant_scalar(v.w, raw_scale, inv, use_inv);
        const u32 packed =
            ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
        *(u32*)(xq + base) = packed;
        if (lane == 0) {
            xs[group_global] = round_scale_if(raw_scale, round_f16);
        }
    } else {
        const u64 base = (u64)row * k + ((u64)g << 5) + lane;
        const float v = x[base];
        const float peak = warp_max((v == v) ? fabsf_fast(v) : 0.0f);
        const float raw_scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (raw_scale > 1.0e-35f && raw_scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, raw_scale) : 1.0f;
        xq[base] = quant_scalar(v, raw_scale, inv, use_inv);
        if (lane == 0) {
            xs[group_global] = round_scale_if(raw_scale, round_f16);
        }
    }
}

__device__ __forceinline__ float block_sum_256(float val, int tid, float* smem_8) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    val = warp_sum(val);
    if (lane == 0) smem_8[wid] = val;
    syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem_8[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) smem_8[0] = s;
    }
    syncthreads();
    const float total = smem_8[0];
    syncthreads();
    return total;
}

extern "C" __global__ void layer_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows, int d, float eps)
{
    const int row = bid_x();
    if (row >= rows) return;
    const int tid = tid_x();
    __shared__ float smem[8];

    const u64 base = (u64)row * d;
    float sum = 0.0f;
    for (int i = tid; i < d; i += 256) sum += x[base + i];
    const float mean = div_rn(block_sum_256(sum, tid, smem), (float)d);

    float var = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float diff = x[base + i] - mean;
        var += diff * diff;
    }
    const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(var, tid, smem), (float)d) + eps));

    for (int i = tid; i < d; i += 256) {
        y[base + i] = (x[base + i] - mean) * inv * w[i] + b[i];
    }
}

template <bool HAS_RES, int GSHIFT>
__device__ __forceinline__ void ln_quant_i8_impl(
    float* __restrict__ x_mut,
    const float* __restrict__ x_ro,
    const float* __restrict__ branch,
    float res_scale,
    const float* __restrict__ w,
    const float* __restrict__ b,
    i8* __restrict__ yq,
    float* __restrict__ ys,
    int rows, int d, float eps)
{
    const int row = bid_x();
    if (row >= rows) return;
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float smem[8];

    const u64 base = (u64)row * d;
    const int groups = d >> GSHIFT;

    if (GSHIFT == 7) {
        // Each warp processes 128 elements (4 per lane) per iteration.
        float cached[8]; // up to 2 iterations = 2048 width in registers
        float sum = 0.0f;
        int it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 7) + (lane << 2);
            f32x4 xv;
            if (HAS_RES) {
                xv = *(const f32x4*)(x_mut + base + col);
                const f32x4 bv = *(const f32x4*)(branch + base + col);
                xv.x += res_scale * bv.x;
                xv.y += res_scale * bv.y;
                xv.z += res_scale * bv.z;
                xv.w += res_scale * bv.w;
                *(f32x4*)(x_mut + base + col) = xv;
            } else {
                xv = *(const f32x4*)(x_ro + base + col);
            }
            if (it < 2) {
                cached[it * 4 + 0] = xv.x;
                cached[it * 4 + 1] = xv.y;
                cached[it * 4 + 2] = xv.z;
                cached[it * 4 + 3] = xv.w;
            }
            sum += (xv.x + xv.y) + (xv.z + xv.w);
        }
        const float mean = div_rn(block_sum_256(sum, tid, smem), (float)d);

        float var = 0.0f;
        it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            f32x4 xv;
            if (it < 2) {
                xv = {cached[it * 4 + 0], cached[it * 4 + 1], cached[it * 4 + 2], cached[it * 4 + 3]};
            } else {
                const int col = (g << 7) + (lane << 2);
                xv = *(const f32x4*)((HAS_RES ? x_mut : x_ro) + base + col);
            }
            const float d0 = xv.x - mean;
            const float d1 = xv.y - mean;
            const float d2 = xv.z - mean;
            const float d3 = xv.w - mean;
            var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        }
        const float inv_std = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(var, tid, smem), (float)d) + eps));

        it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 7) + (lane << 2);
            f32x4 xv;
            if (it < 2) {
                xv = {cached[it * 4 + 0], cached[it * 4 + 1], cached[it * 4 + 2], cached[it * 4 + 3]};
            } else {
                xv = *(const f32x4*)((HAS_RES ? x_mut : x_ro) + base + col);
            }
            const f32x4 wv = *(const f32x4*)(w + col);
            const f32x4 bv = *(const f32x4*)(b + col);
            const float y0 = (xv.x - mean) * inv_std * wv.x + bv.x;
            const float y1 = (xv.y - mean) * inv_std * wv.y + bv.y;
            const float y2 = (xv.z - mean) * inv_std * wv.z + bv.z;
            const float y3 = (xv.w - mean) * inv_std * wv.w + bv.w;

            const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
            const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
            const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
            const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
            const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
            const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
            const i8 q0 = quant_scalar(y0, scale, inv, use_inv);
            const i8 q1 = quant_scalar(y1, scale, inv, use_inv);
            const i8 q2 = quant_scalar(y2, scale, inv, use_inv);
            const i8 q3 = quant_scalar(y3, scale, inv, use_inv);
            *(u32*)(yq + base + col) =
                ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
            if (lane == 0) ys[(u64)row * groups + g] = scale;
        }
    } else {
        // GSHIFT == 5: each warp processes 32 elements (1 per lane) per iteration.
        float cached[8]; // up to 8 iterations = 2048 width in registers
        float sum = 0.0f;
        int it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 5) + lane;
            float xv;
            if (HAS_RES) {
                xv = x_mut[base + col] + res_scale * branch[base + col];
                x_mut[base + col] = xv;
            } else {
                xv = x_ro[base + col];
            }
            if (it < 8) cached[it] = xv;
            sum += xv;
        }
        const float mean = div_rn(block_sum_256(sum, tid, smem), (float)d);

        float var = 0.0f;
        it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const float xv = (it < 8) ? cached[it] : (HAS_RES ? x_mut : x_ro)[base + (g << 5) + lane];
            const float diff = xv - mean;
            var += diff * diff;
        }
        const float inv_std = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(var, tid, smem), (float)d) + eps));

        it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 5) + lane;
            const float xv = (it < 8) ? cached[it] : (HAS_RES ? x_mut : x_ro)[base + col];
            const float yv = (xv - mean) * inv_std * w[col] + b[col];
            const float peak = warp_max((yv == yv) ? fabsf_fast(yv) : 0.0f);
            const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
            yq[base + col] = quant_scalar(yv, scale, inv, use_inv);
            if (lane == 0) ys[(u64)row * groups + g] = scale;
        }
    }
}

extern "C" __global__ void ln_quant_i8(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    i8* __restrict__ yq,
    float* __restrict__ ys,
    int rows, int d, float eps, int gshift)
{
    if (gshift == 7) {
        ln_quant_i8_impl<false, 7>(0, x, 0, 0.0f, w, b, yq, ys, rows, d, eps);
    } else {
        ln_quant_i8_impl<false, 5>(0, x, 0, 0.0f, w, b, yq, ys, rows, d, eps);
    }
}

extern "C" __global__ void residual_scale_ln_f32(
    float* __restrict__ x,
    const float* __restrict__ branch,
    float scale,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows, int d, float eps)
{
    const int row = bid_x();
    if (row >= rows) return;
    const int tid = tid_x();
    __shared__ float smem[8];

    const u64 base = (u64)row * d;
    float sum = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float v = x[base + i] + scale * branch[base + i];
        x[base + i] = v;
        sum += v;
    }
    const float mean = div_rn(block_sum_256(sum, tid, smem), (float)d);

    float var = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float diff = x[base + i] - mean;
        var += diff * diff;
    }
    const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(var, tid, smem), (float)d) + eps));

    for (int i = tid; i < d; i += 256) {
        y[base + i] = (x[base + i] - mean) * inv * w[i] + b[i];
    }
}

extern "C" __global__ void residual_scale_ln_quant_i8(
    float* __restrict__ x,
    const float* __restrict__ branch,
    float scale,
    const float* __restrict__ w,
    const float* __restrict__ b,
    i8* __restrict__ yq,
    float* __restrict__ ys,
    int rows, int d, float eps, int gshift)
{
    if (gshift == 7) {
        ln_quant_i8_impl<true, 7>(x, 0, branch, scale, w, b, yq, ys, rows, d, eps);
    } else {
        ln_quant_i8_impl<true, 5>(x, 0, branch, scale, w, b, yq, ys, rows, d, eps);
    }
}

extern "C" __global__ void add_embed_positions_ln_f32(
    float* __restrict__ stream,
    const float* __restrict__ embed,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows, int d, float eps)
{
    const int row = bid_x();
    if (row >= rows) return;
    const int tid = tid_x();
    __shared__ float smem[8];

    const u64 base = (u64)row * d;
    float sum = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float v = stream[base + i] + embed[base + i];
        stream[base + i] = v;
        sum += v;
    }
    const float mean = div_rn(block_sum_256(sum, tid, smem), (float)d);

    float var = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float diff = stream[base + i] - mean;
        var += diff * diff;
    }
    const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(var, tid, smem), (float)d) + eps));

    for (int i = tid; i < d; i += 256) {
        y[base + i] = (stream[base + i] - mean) * inv * w[i] + b[i];
    }
}

extern "C" __global__ void add_embed_positions_ln_quant_i8(
    float* __restrict__ stream,
    const float* __restrict__ embed,
    const float* __restrict__ w,
    const float* __restrict__ b,
    i8* __restrict__ yq,
    float* __restrict__ ys,
    int rows, int d, float eps, int gshift)
{
    if (gshift == 7) {
        ln_quant_i8_impl<true, 7>(stream, 0, embed, 1.0f, w, b, yq, ys, rows, d, eps);
    } else {
        ln_quant_i8_impl<true, 5>(stream, 0, embed, 1.0f, w, b, yq, ys, rows, d, eps);
    }
}

extern "C" __global__ void silu_f32(float* __restrict__ x, int n) {
    const int i = bid_x() * 256 + tid_x();
    if (i < n) x[i] = silu_val(x[i]);
}

extern "C" __global__ void silu_quant_i8(
    const float* __restrict__ x,
    i8* __restrict__ xq,
    float* __restrict__ xs,
    int m, int k, int gshift)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groups_per_row = k >> gshift;
    const int group_global = (bid_x() << 2) + wid;
    if (group_global >= m * groups_per_row) return;

    const int row = group_global / groups_per_row;
    const int g = group_global - row * groups_per_row;

    if (gshift == 7) {
        const u64 base = (u64)row * k + ((u64)g << 7) + (lane << 2);
        const f32x4 raw = *(const f32x4*)(x + base);
        const float y0 = silu_val(raw.x);
        const float y1 = silu_val(raw.y);
        const float y2 = silu_val(raw.z);
        const float y3 = silu_val(raw.w);
        const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
        const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
        const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
        const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
        const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
        const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
        const i8 q0 = quant_scalar(y0, scale, inv, use_inv);
        const i8 q1 = quant_scalar(y1, scale, inv, use_inv);
        const i8 q2 = quant_scalar(y2, scale, inv, use_inv);
        const i8 q3 = quant_scalar(y3, scale, inv, use_inv);
        *(u32*)(xq + base) =
            ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
        if (lane == 0) xs[group_global] = scale;
    } else {
        const u64 base = (u64)row * k + ((u64)g << 5) + lane;
        const float y = silu_val(x[base]);
        const float peak = warp_max((y == y) ? fabsf_fast(y) : 0.0f);
        const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
        xq[base] = quant_scalar(y, scale, inv, use_inv);
        if (lane == 0) xs[group_global] = scale;
    }
}

extern "C" __global__ void glu_f32(
    const float* __restrict__ wide,
    float* __restrict__ out,
    int rows, int d)
{
    const int i = bid_x() * 256 + tid_x();
    const int n = rows * d;
    if (i >= n) return;
    const int row = i / d;
    const int col = i - row * d;
    const u64 base = (u64)row * (d + d);
    out[i] = wide[base + col] * sigmoid_val(wide[base + d + col]);
}

extern "C" __global__ void dw_conv1d_bn_silu_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_shift,
    float* __restrict__ y,
    const int* lengths, int d, int kernel)
{
    const int t = lengths[0];
    const int channel = bid_x() * 256 + tid_x();
    const int frame = bid_y();
    if (channel >= d || frame >= lengths[1]) return;

    const int pad = (kernel - 1) / 2;
    float acc = 0.0f;
    for (int k = 0; k < kernel; ++k) {
        const int src = frame + k - pad;
        if (src >= 0 && src < t) {
            acc += weight[(u64)k * d + channel] * x[(u64)src * d + channel];
        }
    }
    const float v = acc * bn_scale[channel] + bn_shift[channel];
    y[(u64)frame * d + channel] = silu_val(v);
}

extern "C" __global__ void dw_conv1d_bn_silu_quant_i8(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_shift,
    i8* __restrict__ yq,
    float* __restrict__ ys,
    const int* lengths, int d, int kernel, int gshift)
{
    const int t = lengths[0];
    // 128 threads = 4 warps/block -> 4 groups per block.
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groups_per_row = d >> gshift;
    const int group_global = (bid_x() << 2) + wid;
    if (group_global >= lengths[1] * groups_per_row) return;

    const int frame = group_global / groups_per_row;
    const int g = group_global - frame * groups_per_row;
    const int pad = (kernel - 1) / 2;

    if (gshift == 7) {
        const int ch0 = (g << 7) + (lane << 2);
        f32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < kernel; ++k) {
            const int src = frame + k - pad;
            if (src >= 0 && src < t) {
                const f32x4 wv = *(const f32x4*)(weight + (u64)k * d + ch0);
                const f32x4 xv = *(const f32x4*)(x + (u64)src * d + ch0);
                acc.x += wv.x * xv.x;
                acc.y += wv.y * xv.y;
                acc.z += wv.z * xv.z;
                acc.w += wv.w * xv.w;
            }
        }
        const f32x4 sc = *(const f32x4*)(bn_scale + ch0);
        const f32x4 sh = *(const f32x4*)(bn_shift + ch0);
        const float y0 = silu_val(acc.x * sc.x + sh.x);
        const float y1 = silu_val(acc.y * sc.y + sh.y);
        const float y2 = silu_val(acc.z * sc.z + sh.z);
        const float y3 = silu_val(acc.w * sc.w + sh.w);

        const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
        const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
        const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
        const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
        const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
        const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
        const i8 q0 = quant_scalar(y0, scale, inv, use_inv);
        const i8 q1 = quant_scalar(y1, scale, inv, use_inv);
        const i8 q2 = quant_scalar(y2, scale, inv, use_inv);
        const i8 q3 = quant_scalar(y3, scale, inv, use_inv);
        *(u32*)(yq + (u64)frame * d + ch0) =
            ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
        if (lane == 0) ys[group_global] = scale;
    } else {
        const int ch = (g << 5) + lane;
        float acc = 0.0f;
        for (int k = 0; k < kernel; ++k) {
            const int src = frame + k - pad;
            if (src >= 0 && src < t) {
                acc += weight[(u64)k * d + ch] * x[(u64)src * d + ch];
            }
        }
        const float y = silu_val(acc * bn_scale[ch] + bn_shift[ch]);
        const float peak = warp_max((y == y) ? fabsf_fast(y) : 0.0f);
        const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
        yq[(u64)frame * d + ch] = quant_scalar(y, scale, inv, use_inv);
        if (lane == 0) ys[group_global] = scale;
    }
}

extern "C" __global__ void apply_scale_f32(float* __restrict__ x, int n, float scale) {
    const int i = bid_x() * 256 + tid_x();
    if (i < n) x[i] *= scale;
}

extern "C" __global__ void add_f32_inplace(float* __restrict__ x, const float* __restrict__ y, int n) {
    const int i = bid_x() * 256 + tid_x();
    if (i < n) x[i] += y[i];
}

extern "C" __global__ void residual_add_f32(float* __restrict__ x, const float* __restrict__ y, int n, float scale) {
    const int i = bid_x() * 256 + tid_x();
    if (i < n) x[i] += scale * y[i];
}

extern "C" __global__ void conv_columns_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int frames, int channels, int out_frames, int stride)
{
    const int idx = bid_x() * 256 + tid_x();
    const int total = out_frames * channels;
    if (idx >= total) return;

    const int t = idx / channels;
    const int c = idx - t * channels;
    const u64 out_base = (u64)idx * 3;
#pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
        const int pos = t * stride + tap;
        float val = 0.0f;
        if (pos >= 1 && pos - 1 < frames) {
            val = x[(u64)(pos - 1) * channels + c];
        }
        y[out_base + tap] = val;
    }
}

extern "C" __global__ void gelu_exact_f32(float* __restrict__ x, int n) {
    const int i = bid_x() * 256 + tid_x();
    if (i < n) {
        u32* u = (u32*)x;
        u[i] = gelu_bits(u[i]);
    }
}

extern "C" __global__ void f32_to_f16_kernel(const float* __restrict__ src, u16* __restrict__ dst, int n) {
    const int idx = bid_x() * 256 + tid_x();
    const int pairs = n >> 1;
    if (idx < pairs) {
        const int i = idx << 1;
        ((u32*)dst)[idx] = pack_f16x2(src[i], src[i + 1]);
    } else if (idx == pairs && (n & 1)) {
        dst[n - 1] = f32_to_f16_bits(src[n - 1]);
    }
}

// ============================================================================
// Resident Whisper batched beam decoder kernels (HEAD_DIM = 64, m <= 8)
// ============================================================================

#define WD_FLAG_BIAS  1
#define WD_FLAG_RESID 2
#define WD_FLAG_GELU  4
#define WD_FLAG_F16   8

__device__ __forceinline__ void wd_unpack_f16x2(u32 p, float& lo, float& hi) {
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; }"
        : "=f"(lo), "=f"(hi)
        : "r"(p));
}

__device__ __forceinline__ float exp2f_fast(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float log2f_fast(float x) {
    float r;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

extern "C" __global__ void wd_embed_pos(
    const u16* __restrict__ embed_f16,
    const float* __restrict__ pos_f32,
    const u32* __restrict__ tokens,
    const u32* __restrict__ positions,
    float* __restrict__ x_out,
    int m,
    int d)
{
    const int c = bid_x() * 256 + tid_x();
    const int b = bid_y();
    if (b >= m || c >= d) return;
    const u64 tok = (u64)tokens[b];
    const u64 pos = (u64)positions[b];
    const float e = f16_bits_to_f32(embed_f16[tok * (u64)d + (u64)c]);
    const float p = pos_f32[pos * (u64)d + (u64)c];
    x_out[(u64)b * (u64)d + (u64)c] = e + p;
}

extern "C" __global__ void wd_ln_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    u16* __restrict__ out_f16,
    int m,
    int d,
    float eps)
{
    const int b = bid_x();
    if (b >= m) return;
    const int tid = tid_x();
    const float* row = x + (u64)b * (u64)d;
    u16* dst = out_f16 + (u64)b * (u64)d;

    __shared__ float sm[8];
    float sum = 0.0f;
    for (int c = tid; c < d; c += 256) {
        sum += row[c];
    }
    const float mean = block_sum_256(sum, tid, sm) / (float)d;

    float var = 0.0f;
    for (int c = tid; c < d; c += 256) {
        const float diff = row[c] - mean;
        var = fma_rn(diff, diff, var);
    }
    const float inv_std = div_rn(1.0f, sqrtf_rn(block_sum_256(var, tid, sm) / (float)d + eps));

    for (int c = tid; c < d; c += 256) {
        const float y = fma_rn((row[c] - mean) * inv_std, w[c], bias[c]);
        dst[c] = f32_to_f16_bits(y);
    }
}

__device__ __forceinline__ void wd_store_out(
    float v, float bv, float* y_f32, u16* y_f16, u64 idx, int flags)
{
    if (flags & WD_FLAG_BIAS) v += bv;
    if (flags & WD_FLAG_GELU) v = bits_to_f32(gelu_bits(f32_to_bits(v)));
    if (flags & WD_FLAG_F16) {
        y_f16[idx] = f32_to_f16_bits(v);
    } else if (flags & WD_FLAG_RESID) {
        y_f32[idx] += v;
    } else {
        y_f32[idx] = v;
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void wd_gemv_f16_impl(
    const u16* __restrict__ x_f16,
    const u16* __restrict__ w_f16,
    const float* __restrict__ bias,
    float* __restrict__ y_f32,
    u16* __restrict__ y_f16,
    int m,
    int n,
    int k,
    int flags)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = bid_x() * 4 + wid;
    if (row >= n) return;

    float acc[MAX_M];
#pragma unroll
    for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;

    const u16* w_row = w_f16 + (u64)row * (u64)k;
    const int k8 = k & ~7;
    for (int base = 0; base < k8; base += 256) {
        const int col = base + lane * 8;
        if (col < k8) {
            const u32x4 wv = *(const u32x4*)(w_row + col);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            wd_unpack_f16x2(wv.x, w0, w1);
            wd_unpack_f16x2(wv.y, w2, w3);
            wd_unpack_f16x2(wv.z, w4, w5);
            wd_unpack_f16x2(wv.w, w6, w7);
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const u32x4 xv = *(const u32x4*)(x_f16 + (u64)b * (u64)k + col);
                    float x0, x1, x2, x3, x4, x5, x6, x7;
                    wd_unpack_f16x2(xv.x, x0, x1);
                    wd_unpack_f16x2(xv.y, x2, x3);
                    wd_unpack_f16x2(xv.z, x4, x5);
                    wd_unpack_f16x2(xv.w, x6, x7);
                    float a = acc[b];
                    a = fma_rn(w0, x0, a);
                    a = fma_rn(w1, x1, a);
                    a = fma_rn(w2, x2, a);
                    a = fma_rn(w3, x3, a);
                    a = fma_rn(w4, x4, a);
                    a = fma_rn(w5, x5, a);
                    a = fma_rn(w6, x6, a);
                    a = fma_rn(w7, x7, a);
                    acc[b] = a;
                }
            }
        }
    }
    for (int col = k8 + lane; col < k; col += 32) {
        const float wv = f16_bits_to_f32(w_row[col]);
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                acc[b] = fma_rn(wv, f16_bits_to_f32(x_f16[(u64)b * (u64)k + col]), acc[b]);
            }
        }
    }

    const float bv = (flags & WD_FLAG_BIAS) ? bias[row] : 0.0f;
#pragma unroll
    for (int b = 0; b < MAX_M; ++b) {
        if (FIXED_M || b < m) {
            const float s = warp_sum(acc[b]);
            if (lane == 0) {
                wd_store_out(s, bv, y_f32, y_f16, (u64)b * (u64)n + (u64)row, flags);
            }
        }
    }
}

extern "C" __global__ void wd_gemv_f16_m1(
    const u16* __restrict__ x_f16, const u16* __restrict__ w_f16, const float* __restrict__ bias,
    float* __restrict__ y_f32, u16* __restrict__ y_f16, int m, int n, int k, int flags)
{
    wd_gemv_f16_impl<1, true>(x_f16, w_f16, bias, y_f32, y_f16, m, n, k, flags);
}

extern "C" __global__ void wd_gemv_f16_m5(
    const u16* __restrict__ x_f16, const u16* __restrict__ w_f16, const float* __restrict__ bias,
    float* __restrict__ y_f32, u16* __restrict__ y_f16, int m, int n, int k, int flags)
{
    wd_gemv_f16_impl<5, true>(x_f16, w_f16, bias, y_f32, y_f16, m, n, k, flags);
}

extern "C" __global__ void wd_gemv_f16_m8(
    const u16* __restrict__ x_f16, const u16* __restrict__ w_f16, const float* __restrict__ bias,
    float* __restrict__ y_f32, u16* __restrict__ y_f16, int m, int n, int k, int flags)
{
    wd_gemv_f16_impl<8, false>(x_f16, w_f16, bias, y_f32, y_f16, m, n, k, flags);
}

__device__ __forceinline__ float wd_dot_i8x4_f16x4(u32 wi, u32 xlo, u32 xhi, float sc, float acc) {
    float x0, x1, x2, x3;
    wd_unpack_f16x2(xlo, x0, x1);
    wd_unpack_f16x2(xhi, x2, x3);
    const float w0 = (float)(i8)(wi & 0xffu) * sc;
    const float w1 = (float)(i8)((wi >> 8) & 0xffu) * sc;
    const float w2 = (float)(i8)((wi >> 16) & 0xffu) * sc;
    const float w3 = (float)(i8)((wi >> 24) & 0xffu) * sc;
    acc = fma_rn(w0, x0, acc);
    acc = fma_rn(w1, x1, acc);
    acc = fma_rn(w2, x2, acc);
    acc = fma_rn(w3, x3, acc);
    return acc;
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void wd_gemv_int8_impl(
    const u16* __restrict__ x_f16,
    const u32* __restrict__ w_i8,
    const float* __restrict__ w_scales,
    const float* __restrict__ bias,
    float* __restrict__ y_f32,
    u16* __restrict__ y_f16,
    int m,
    int n,
    int k,
    int flags,
    int gshift)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = bid_x() * 4 + wid;
    if (row >= n) return;

    float acc[MAX_M];
#pragma unroll
    for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;

    const u32* w_row = w_i8 + (u64)row * (u64)(k >> 2);
    const int groups = k >> gshift;
    const float* s_row = w_scales + (u64)row * (u64)groups;

    for (int base = 0; base < k; base += 512) {
        const int col = base + lane * 16;
        if (col < k) {
            const u32x4 wv = *(const u32x4*)(w_row + (col >> 2));
            const float sc = s_row[col >> gshift];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const u16* xp = x_f16 + (u64)b * (u64)k + col;
                    const u32x4 xa = *(const u32x4*)(xp);
                    const u32x4 xb = *(const u32x4*)(xp + 8);
                    float a = acc[b];
                    a = wd_dot_i8x4_f16x4(wv.x, xa.x, xa.y, sc, a);
                    a = wd_dot_i8x4_f16x4(wv.y, xa.z, xa.w, sc, a);
                    a = wd_dot_i8x4_f16x4(wv.z, xb.x, xb.y, sc, a);
                    a = wd_dot_i8x4_f16x4(wv.w, xb.z, xb.w, sc, a);
                    acc[b] = a;
                }
            }
        }
    }

    const float bv = (flags & WD_FLAG_BIAS) ? bias[row] : 0.0f;
#pragma unroll
    for (int b = 0; b < MAX_M; ++b) {
        if (FIXED_M || b < m) {
            const float s = warp_sum(acc[b]);
            if (lane == 0) {
                wd_store_out(s, bv, y_f32, y_f16, (u64)b * (u64)n + (u64)row, flags);
            }
        }
    }
}

extern "C" __global__ void wd_gemv_int8_m1(
    const u16* __restrict__ x_f16, const u32* __restrict__ w_i8, const float* __restrict__ w_scales,
    const float* __restrict__ bias, float* __restrict__ y_f32, u16* __restrict__ y_f16,
    int m, int n, int k, int flags, int gshift)
{
    wd_gemv_int8_impl<1, true>(x_f16, w_i8, w_scales, bias, y_f32, y_f16, m, n, k, flags, gshift);
}

extern "C" __global__ void wd_gemv_int8_m5(
    const u16* __restrict__ x_f16, const u32* __restrict__ w_i8, const float* __restrict__ w_scales,
    const float* __restrict__ bias, float* __restrict__ y_f32, u16* __restrict__ y_f16,
    int m, int n, int k, int flags, int gshift)
{
    wd_gemv_int8_impl<5, true>(x_f16, w_i8, w_scales, bias, y_f32, y_f16, m, n, k, flags, gshift);
}

extern "C" __global__ void wd_gemv_int8_m8(
    const u16* __restrict__ x_f16, const u32* __restrict__ w_i8, const float* __restrict__ w_scales,
    const float* __restrict__ bias, float* __restrict__ y_f32, u16* __restrict__ y_f16,
    int m, int n, int k, int flags, int gshift)
{
    wd_gemv_int8_impl<8, false>(x_f16, w_i8, w_scales, bias, y_f32, y_f16, m, n, k, flags, gshift);
}

extern "C" __global__ void wd_kv_gather(
    const u16* __restrict__ k_src,
    const u16* __restrict__ v_src,
    u16* __restrict__ k_dst,
    u16* __restrict__ v_dst,
    const u32* __restrict__ src_slots,
    const u32* __restrict__ prefix_lens,
    int n_layers,
    int heads,
    int max_tokens,
    int m)
{
    const int lh = bid_x();
    const int b = bid_y();
    const int lane = tid_x(); // 0..31, each copies 2 u16 (u32) = 64 dims
    if (b >= m || lh >= n_layers * heads || lane >= 32) return;
    const int src_slot = (int)src_slots[b];
    const int len = (int)prefix_lens[b];
    const u64 head_words = (u64)max_tokens * 32u;
    const u64 slot_words = (u64)(n_layers * heads) * head_words;
    const u32* ks = (const u32*)k_src + (u64)src_slot * slot_words + (u64)lh * head_words + lane;
    const u32* vs = (const u32*)v_src + (u64)src_slot * slot_words + (u64)lh * head_words + lane;
    u32* kd = (u32*)k_dst + (u64)b * slot_words + (u64)lh * head_words + lane;
    u32* vd = (u32*)v_dst + (u64)b * slot_words + (u64)lh * head_words + lane;
    for (int t = 0; t < len; ++t) {
        kd[(u64)t * 32u] = ks[(u64)t * 32u];
        vd[(u64)t * 32u] = vs[(u64)t * 32u];
    }
}

extern "C" __global__ void wd_kv_scatter(
    const u16* __restrict__ qkv_f16,
    const u32* __restrict__ positions,
    u16* __restrict__ k_dst,
    u16* __restrict__ v_dst,
    int layer,
    int n_layers,
    int heads,
    int d,
    int max_tokens,
    int m,
    int causal_slot)
{
    const int h = bid_x();
    const int b = bid_y();
    const int c = tid_x();
    if (b >= m || h >= heads || c >= 64) return;
    const int slot = (causal_slot >= 0) ? causal_slot : b;
    const int pos = (int)positions[b];
    const u64 qkv_base = (u64)b * (u64)(3 * d) + (u64)h * 64u + (u64)c;
    const u64 dst_off = (((((u64)slot * (u64)n_layers + (u64)layer) * (u64)heads + (u64)h)
                          * (u64)max_tokens + (u64)pos) * 64u + (u64)c);
    k_dst[dst_off] = qkv_f16[qkv_base + (u64)d];
    v_dst[dst_off] = qkv_f16[qkv_base + (u64)(2 * d)];
}

extern "C" __global__ void wd_self_attn(
    const u16* __restrict__ qkv_f16,
    const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache,
    const u32* __restrict__ positions,
    u16* __restrict__ out_f16,
    int layer,
    int n_layers,
    int heads,
    int d,
    int max_tokens,
    int m,
    int causal_slot)
{
    const int h = bid_x();
    const int b = bid_y();
    const int lane = tid_x();
    if (b >= m || h >= heads || lane >= 32) return;
    const int slot = (causal_slot >= 0) ? causal_slot : b;
    const int seq_len = (int)positions[b] + 1;
    const float scale_log2 = 0.125f * 1.4426950408889634f;
    const u64 q_base = (u64)b * (u64)(3 * d) + (u64)h * 64u;
    const float q0 = f16_bits_to_f32(qkv_f16[q_base + (u64)lane]) * scale_log2;
    const float q1 = f16_bits_to_f32(qkv_f16[q_base + (u64)(lane + 32)]) * scale_log2;
    const u64 head_base = ((((u64)slot * (u64)n_layers + (u64)layer) * (u64)heads + (u64)h)
                           * (u64)max_tokens) * 64u;
    const u16* kh = k_cache + head_base;
    const u16* vh = v_cache + head_base;

    float m_i = 0.0f;
    float l_i = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        const u64 off = (u64)t * 64u;
        const float k0 = f16_bits_to_f32(kh[off + (u64)lane]);
        const float k1 = f16_bits_to_f32(kh[off + (u64)(lane + 32)]);
        const float s = warp_sum(fma_rn(q0, k0, q1 * k1));
        const float v0 = f16_bits_to_f32(vh[off + (u64)lane]);
        const float v1 = f16_bits_to_f32(vh[off + (u64)(lane + 32)]);
        if (l_i == 0.0f) {
            m_i = s;
            l_i = 1.0f;
            o0 = v0;
            o1 = v1;
        } else {
            const float m_new = fmaxf_fast(m_i, s);
            const float a = exp2f_fast(m_i - m_new);
            const float w = exp2f_fast(s - m_new);
            l_i = fma_rn(l_i, a, w);
            o0 = fma_rn(o0, a, w * v0);
            o1 = fma_rn(o1, a, w * v1);
            m_i = m_new;
        }
    }
    const float inv_l = (l_i > 0.0f) ? div_rn(1.0f, l_i) : 0.0f;
    const u64 out_base = (u64)b * (u64)d + (u64)h * 64u;
    out_f16[out_base + (u64)lane] = f32_to_f16_bits(o0 * inv_l);
    out_f16[out_base + (u64)(lane + 32)] = f32_to_f16_bits(o1 * inv_l);
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void wd_cross_attn_splitk_impl(
    const u16* __restrict__ q_f16,
    const u16* __restrict__ cross_kv_f16,
    float* __restrict__ partial,
    int layer,
    int positions,
    int heads,
    int d,
    int m,
    int splits)
{
    const int h = bid_x();
    const int sp = bid_y();
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (h >= heads || sp >= splits) return;

    const float scale_log2 = 0.125f * 1.4426950408889634f;
    float q0[MAX_M], q1[MAX_M], m_i[MAX_M], l_i[MAX_M], o0[MAX_M], o1[MAX_M];
#pragma unroll
    for (int b = 0; b < MAX_M; ++b) {
        if (FIXED_M || b < m) {
            const u64 qb = (u64)b * (u64)d + (u64)h * 64u;
            q0[b] = f16_bits_to_f32(q_f16[qb + (u64)lane]) * scale_log2;
            q1[b] = f16_bits_to_f32(q_f16[qb + (u64)(lane + 32)]) * scale_log2;
        } else {
            q0[b] = 0.0f;
            q1[b] = 0.0f;
        }
        m_i[b] = 0.0f;
        l_i[b] = 0.0f;
        o0[b] = 0.0f;
        o1[b] = 0.0f;
    }

    const int t0 = (sp * positions) / splits;
    const int t1 = ((sp + 1) * positions) / splits;
    const u64 row_stride = (u64)(2 * d);
    const u16* kv_layer = cross_kv_f16 + (u64)layer * (u64)positions * row_stride + (u64)h * 64u;

    for (int t = t0 + wid; t < t1; t += 4) {
        const u16* kp = kv_layer + (u64)t * row_stride;
        const float k0 = f16_bits_to_f32(kp[lane]);
        const float k1 = f16_bits_to_f32(kp[lane + 32]);
        const float v0 = f16_bits_to_f32(kp[d + lane]);
        const float v1 = f16_bits_to_f32(kp[d + lane + 32]);
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const float s = warp_sum(fma_rn(q0[b], k0, q1[b] * k1));
                if (l_i[b] == 0.0f) {
                    m_i[b] = s;
                    l_i[b] = 1.0f;
                    o0[b] = v0;
                    o1[b] = v1;
                } else {
                    const float m_new = fmaxf_fast(m_i[b], s);
                    const float a = exp2f_fast(m_i[b] - m_new);
                    const float w = exp2f_fast(s - m_new);
                    l_i[b] = fma_rn(l_i[b], a, w);
                    o0[b] = fma_rn(o0[b], a, w * v0);
                    o1[b] = fma_rn(o1[b], a, w * v1);
                    m_i[b] = m_new;
                }
            }
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][64];
    for (int b = 0; b < MAX_M; ++b) {
        if (!FIXED_M && b >= m) break;
        if (lane == 0) {
            sm_m[wid] = m_i[b];
            sm_l[wid] = l_i[b];
        }
        sm_o[wid][lane] = o0[b];
        sm_o[wid][lane + 32] = o1[b];
        syncthreads();
        if (wid == 0) {
            float mt = 0.0f, lt = 0.0f, a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float lw = sm_l[w];
                if (lw > 0.0f) {
                    const float mw = sm_m[w];
                    if (lt == 0.0f) {
                        mt = mw;
                        lt = lw;
                        a0 = sm_o[w][lane];
                        a1 = sm_o[w][lane + 32];
                    } else {
                        const float mn = fmaxf_fast(mt, mw);
                        const float fa = exp2f_fast(mt - mn);
                        const float fb = exp2f_fast(mw - mn);
                        lt = fma_rn(lt, fa, lw * fb);
                        a0 = fma_rn(a0, fa, sm_o[w][lane] * fb);
                        a1 = fma_rn(a1, fa, sm_o[w][lane + 32] * fb);
                        mt = mn;
                    }
                }
            }
            float* dst = partial + (((u64)h * (u64)m + (u64)b) * (u64)splits + (u64)sp) * 66u;
            if (lane == 0) {
                dst[0] = mt;
                dst[1] = lt;
            }
            dst[2 + lane] = a0;
            dst[34 + lane] = a1;
        }
        syncthreads();
    }
}

extern "C" __global__ void wd_cross_attn_splitk_m1(
    const u16* __restrict__ q_f16, const u16* __restrict__ cross_kv_f16, float* __restrict__ partial,
    int layer, int positions, int heads, int d, int m, int splits)
{
    wd_cross_attn_splitk_impl<1, true>(q_f16, cross_kv_f16, partial, layer, positions, heads, d, m, splits);
}

extern "C" __global__ void wd_cross_attn_splitk_m5(
    const u16* __restrict__ q_f16, const u16* __restrict__ cross_kv_f16, float* __restrict__ partial,
    int layer, int positions, int heads, int d, int m, int splits)
{
    wd_cross_attn_splitk_impl<5, true>(q_f16, cross_kv_f16, partial, layer, positions, heads, d, m, splits);
}

extern "C" __global__ void wd_cross_attn_splitk_m8(
    const u16* __restrict__ q_f16, const u16* __restrict__ cross_kv_f16, float* __restrict__ partial,
    int layer, int positions, int heads, int d, int m, int splits)
{
    wd_cross_attn_splitk_impl<8, false>(q_f16, cross_kv_f16, partial, layer, positions, heads, d, m, splits);
}

extern "C" __global__ void wd_cross_attn_reduce(
    const float* __restrict__ partial,
    u16* __restrict__ out_f16,
    int heads,
    int d,
    int m,
    int splits)
{
    const int h = bid_x();
    const int b = bid_y();
    const int lane = tid_x();
    if (h >= heads || b >= m || lane >= 32) return;
    const float* base = partial + ((u64)h * (u64)m + (u64)b) * (u64)splits * 66u;
    float mt = 0.0f, lt = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        const float* p = base + (u64)sp * 66u;
        const float ls = p[1];
        if (ls > 0.0f) {
            const float ms = p[0];
            if (lt == 0.0f) {
                mt = ms;
                lt = ls;
                a0 = p[2 + lane];
                a1 = p[34 + lane];
            } else {
                const float mn = fmaxf_fast(mt, ms);
                const float fa = exp2f_fast(mt - mn);
                const float fb = exp2f_fast(ms - mn);
                lt = fma_rn(lt, fa, ls * fb);
                a0 = fma_rn(a0, fa, p[2 + lane] * fb);
                a1 = fma_rn(a1, fa, p[34 + lane] * fb);
                mt = mn;
            }
        }
    }
    const float inv_l = (lt > 0.0f) ? div_rn(1.0f, lt) : 0.0f;
    const u64 out_base = (u64)b * (u64)d + (u64)h * 64u;
    out_f16[out_base + (u64)lane] = f32_to_f16_bits(a0 * inv_l);
    out_f16[out_base + (u64)(lane + 32)] = f32_to_f16_bits(a1 * inv_l);
}

// ============================================================================
// 7. Persistent Cooperative No-Bubbles Whisper Decoder Megakernel (sm_80+)
//    Fuses KV gather + embed_pos + all L layers (LN + QKV + KV scatter +
//    self-attn + self_out + LN + cross_q + split-K cross-attn + last-arriver
//    reduce + cross_out + LN + fc1 + parallel GELU + fc2) + final LN + LM head
//    into ONE persistent cooperative kernel launch with:
//      - per-warp 2-stage cp.async.cg weight ring buffers (cross-stage prefetch!)
//      - CTA-local L2-fused LayerNorm -> shared-memory activation staging
//      - monotonic GPU-scope acquire/release global atomic barriers
// ============================================================================

extern __shared__ __attribute__((aligned(16))) u8 mega_smem[];

#define WD_MAT_BIAS 1
#define WD_MAT_INT8 2

#define WD_EP_QKV_SCATTER 0
#define WD_EP_RESID_F32   1
#define WD_EP_F16         2
#define WD_EP_GELU_F16    3
#define WD_EP_LOGITS_F32  4

struct WdMatDesc {
    u64 w_ptr;
    u64 s_ptr;
    u64 bias_ptr;
    i32 n;
    i32 k;
    i32 flags;
    i32 gshift;
};

struct WdLayerDesc {
    u64 norm_self_w;
    u64 norm_self_b;
    u64 norm_cross_w;
    u64 norm_cross_b;
    u64 norm_ffn_w;
    u64 norm_ffn_b;
    float norm_self_eps;
    float norm_cross_eps;
    float norm_ffn_eps;
    i32 _pad;
    WdMatDesc self_qkv;
    WdMatDesc self_out;
    WdMatDesc cross_q;
    WdMatDesc cross_out;
    WdMatDesc fc1;
    WdMatDesc fc2;
};

struct WdBeamRec {
    float max_v;
    float sum_v;
    float top_v[16];
    u32 top_id[16];
};

struct WdMegaArgs {
    u64 layers_ptr;
    u64 embed_f16;
    u64 dec_pos_f32;
    u64 final_norm_w;
    u64 final_norm_b;
    u64 cross_kv_f16;
    u64 k_src;
    u64 v_src;
    u64 k_dst;
    u64 v_dst;
    u64 x_f32;
    u64 ln_f16;
    u64 qkv_f16;
    u64 att_f16;
    u64 ffn_f16;
    u64 cross_partial;
    u64 logits_f32;
    u64 suppress_mask;
    u64 beam_scratch;
    u64 beam_out;
    u64 control;
    u64 bars;
    WdMatDesc lm_head;
    float final_norm_eps;
    i32 n_layers;
    i32 d;
    i32 heads;
    i32 ffn;
    i32 vocab;
    i32 positions;
    i32 max_tokens;
    i32 m;
    i32 causal_slot;
    i32 need_gather;
    i32 compute_logits;
    i32 cross_splits;
    i32 topk_k;
};

#define WD_BAR_STRIDE_U32 32

__device__ __forceinline__ float block_sum_128_fast(float val, int wid, int lane, float* sm4) {
    val = warp_sum(val);
    if (lane == 0) sm4[wid] = val;
    syncthreads();
    const float total = (sm4[0] + sm4[1]) + (sm4[2] + sm4[3]);
    syncthreads();
    return total;
}

// Single-pass m-CTA LayerNorm -> ln_f16 (only CTAs 0..m-1 run; eliminates 256-CTA L2 storm!)
__device__ __noinline__ void wd_mega_ln_to_gmem(
    u64 x_f32_ptr,
    u64 w_ptr,
    u64 b_ptr,
    float eps,
    u64 out_f16_ptr,
    float* sm4,
    int m,
    int d,
    int bid,
    int tid,
    int wid,
    int lane)
{
    if (bid >= m) return;
    const float* row = (const float*)x_f32_ptr + (u64)bid * (u64)d;
    const f32x4* w4 = (const f32x4*)w_ptr;
    const f32x4* b4 = (const f32x4*)b_ptr;
    u32x2* dst = (u32x2*)((u16*)out_f16_ptr + (u64)bid * (u64)d);
    const int d4 = d >> 2;
    const float inv_d = div_rn(1.0f, (float)d);

    f32x4 reg[3];
    float sum = 0.0f;
    int it = 0;
    for (int idx = tid; idx < d4; idx += 128, ++it) {
        const f32x4 v = ld_global_f32x4(row + (idx << 2));
        if (it < 3) reg[it] = v;
        sum += (v.x + v.y) + (v.z + v.w);
    }
    const float mean = block_sum_128_fast(sum, wid, lane, sm4) * inv_d;

    float var = 0.0f;
    it = 0;
    for (int idx = tid; idx < d4; idx += 128, ++it) {
        const f32x4 v = (it < 3) ? reg[it] : ld_global_f32x4(row + (idx << 2));
        const float d0 = v.x - mean;
        const float d1 = v.y - mean;
        const float d2 = v.z - mean;
        const float d3 = v.w - mean;
        var = fma_rn(d0, d0, var);
        var = fma_rn(d1, d1, var);
        var = fma_rn(d2, d2, var);
        var = fma_rn(d3, d3, var);
    }
    const float inv_std = div_rn(1.0f, sqrtf_rn(block_sum_128_fast(var, wid, lane, sm4) * inv_d + eps));

    it = 0;
    for (int idx = tid; idx < d4; idx += 128, ++it) {
        const f32x4 v = (it < 3) ? reg[it] : ld_global_f32x4(row + (idx << 2));
        const f32x4 wv = ld_global_nc_f32x4(w4 + idx);
        const f32x4 bv = ld_global_nc_f32x4(b4 + idx);
        const float y0 = fma_rn((v.x - mean) * inv_std, wv.x, bv.x);
        const float y1 = fma_rn((v.y - mean) * inv_std, wv.y, bv.y);
        const float y2 = fma_rn((v.z - mean) * inv_std, wv.z, bv.z);
        const float y3 = fma_rn((v.w - mean) * inv_std, wv.w, bv.w);
        dst[idx] = {pack_f16x2(y0, y1), pack_f16x2(y2, y3)};
    }
}

__device__ __forceinline__ void wd_mega_epilogue_store(
    const WdMegaArgs* args,
    int layer_idx,
    int ep_mode,
    int n,
    int row,
    int b,
    float v)
{
    if (ep_mode == WD_EP_QKV_SCATTER) {
        const int d = args->d;
        if (row < d) {
            ((u16*)args->qkv_f16)[(u64)b * (u64)d + (u64)row] = f32_to_f16_bits(v);
        } else {
            const u32* pos_arr = (const u32*)args->control + 8;
            const int slot = (args->causal_slot >= 0) ? args->causal_slot : b;
            const int pos = (int)ld_global_u32(pos_arr + b);
            const bool is_v = (row >= (d << 1));
            const int off = is_v ? (row - (d << 1)) : (row - d);
            const int h = off >> 6;
            const int c = off & 63;
            const u64 dst_off = (((((u64)slot * (u64)args->n_layers + (u64)layer_idx)
                                  * (u64)args->heads + (u64)h)
                                  * (u64)args->max_tokens + (u64)pos) * 64u + (u64)c);
            u16* dst = is_v ? (u16*)args->v_dst : (u16*)args->k_dst;
            dst[dst_off] = f32_to_f16_bits(v);
        }
    } else if (ep_mode == WD_EP_RESID_F32) {
        float* xf = (float*)args->x_f32 + (u64)b * (u64)n + (u64)row;
        *xf = ld_global_f32(xf) + v;
    } else if (ep_mode == WD_EP_F16) {
        ((u16*)args->qkv_f16)[(u64)b * (u64)n + (u64)row] = f32_to_f16_bits(v);
    } else if (ep_mode == WD_EP_GELU_F16) {
        v = bits_to_f32(gelu_bits(f32_to_bits(v)));
        ((u16*)args->ffn_f16)[(u64)b * (u64)n + (u64)row] = f32_to_f16_bits(v);
    } else if (ep_mode == WD_EP_LOGITS_F32) {
        ((float*)args->logits_f32)[(u64)b * (u64)n + (u64)row] = v;
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void wd_mega_gemv_int8(
    const WdMatDesc* mat,
    u64 x_gmem_ptr,
    const WdMegaArgs* args,
    int layer_idx,
    int ep_mode,
    int lane,
    int row0,
    int total_warps)
{
    const int n = mat->n;
    const int k = mat->k;
    const int m = args->m;
    const int active_m = FIXED_M ? MAX_M : m;
    const bool has_bias = (mat->flags & WD_MAT_BIAS) != 0;
    const float* bias_p = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const float* w_scales = (const float*)mat->s_ptr;
    const u16* x_gmem = (const u16*)x_gmem_ptr;
    const int gshift = mat->gshift;
    const int groups = k >> gshift;
    const int stride2 = total_warps << 1;

    int row = row0;
    if (MAX_M <= 5) {
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
            const u8* w0 = w_base + (u64)row * (u64)k;
            const u8* w1 = w_base + (u64)r1 * (u64)k;
            const float* s0 = w_scales + (u64)row * (u64)groups;
            const float* s1 = w_scales + (u64)r1 * (u64)groups;
            for (int col = lane << 4; col < k; col += 512) {
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                const int g = col >> gshift;
                const float sc0 = ld_global_nc_f32(s0 + g);
                const float sc1 = ld_global_nc_f32(s1 + g);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        const u16* xp = x_gmem + (u64)b * (u64)k + col;
                        const u32x4 xa = ld_global_u32x4(xp);
                        const u32x4 xb = ld_global_u32x4(xp + 8);
                        float a0 = acc0[b];
                        a0 = wd_dot_i8x4_f16x4(wv0.x, xa.x, xa.y, sc0, a0);
                        a0 = wd_dot_i8x4_f16x4(wv0.y, xa.z, xa.w, sc0, a0);
                        a0 = wd_dot_i8x4_f16x4(wv0.z, xb.x, xb.y, sc0, a0);
                        a0 = wd_dot_i8x4_f16x4(wv0.w, xb.z, xb.w, sc0, a0);
                        acc0[b] = a0;
                        float a1 = acc1[b];
                        a1 = wd_dot_i8x4_f16x4(wv1.x, xa.x, xa.y, sc1, a1);
                        a1 = wd_dot_i8x4_f16x4(wv1.y, xa.z, xa.w, sc1, a1);
                        a1 = wd_dot_i8x4_f16x4(wv1.z, xb.x, xb.y, sc1, a1);
                        a1 = wd_dot_i8x4_f16x4(wv1.w, xb.z, xb.w, sc1, a1);
                        acc1[b] = a1;
                    }
                }
            }
            float v0_mine = 0.0f, v1_mine = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float s_a = warp_sum(acc0[b]);
                    const float s_b = warp_sum(acc1[b]);
                    if (lane == b) { v0_mine = s_a; v1_mine = s_b; }
                }
            }
            if (lane < active_m) {
                const float bv0 = has_bias ? ld_global_nc_f32(bias_p + row) : 0.0f;
                const float bv1 = has_bias ? ld_global_nc_f32(bias_p + r1) : 0.0f;
                wd_mega_epilogue_store(args, layer_idx, ep_mode, n, row, lane, v0_mine + bv0);
                wd_mega_epilogue_store(args, layer_idx, ep_mode, n, r1, lane, v1_mine + bv1);
            }
        }
    }

    for (; row < n; row += total_warps) {
        float acc[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
        const u8* w_row = w_base + (u64)row * (u64)k;
        const float* s_row = w_scales + (u64)row * (u64)groups;
        for (int col = lane << 4; col < k; col += 512) {
            const u32x4 wv = ld_global_nc_u32x4(w_row + col);
            const float sc = ld_global_nc_f32(s_row + (col >> gshift));
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const u16* xp = x_gmem + (u64)b * (u64)k + col;
                    const u32x4 xa = ld_global_u32x4(xp);
                    const u32x4 xb = ld_global_u32x4(xp + 8);
                    float a = acc[b];
                    a = wd_dot_i8x4_f16x4(wv.x, xa.x, xa.y, sc, a);
                    a = wd_dot_i8x4_f16x4(wv.y, xa.z, xa.w, sc, a);
                    a = wd_dot_i8x4_f16x4(wv.z, xb.x, xb.y, sc, a);
                    a = wd_dot_i8x4_f16x4(wv.w, xb.z, xb.w, sc, a);
                    acc[b] = a;
                }
            }
        }
        float v_mine = 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const float s = warp_sum(acc[b]);
                if (lane == b) v_mine = s;
            }
        }
        if (lane < active_m) {
            const float bv = has_bias ? ld_global_nc_f32(bias_p + row) : 0.0f;
            wd_mega_epilogue_store(args, layer_idx, ep_mode, n, row, lane, v_mine + bv);
        }
    }
}

__device__ __forceinline__ float wd_dot_f16x8_unpacked(
    float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7,
    u32x4 xv, float a)
{
    float x0, x1;
    wd_unpack_f16x2(xv.x, x0, x1); a = fma_rn(w0, x0, a); a = fma_rn(w1, x1, a);
    wd_unpack_f16x2(xv.y, x0, x1); a = fma_rn(w2, x0, a); a = fma_rn(w3, x1, a);
    wd_unpack_f16x2(xv.z, x0, x1); a = fma_rn(w4, x0, a); a = fma_rn(w5, x1, a);
    wd_unpack_f16x2(xv.w, x0, x1); a = fma_rn(w6, x0, a); a = fma_rn(w7, x1, a);
    return a;
}

template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void wd_mega_gemv_f16(
    const WdMatDesc* mat,
    u64 x_gmem_ptr,
    const WdMegaArgs* args,
    int layer_idx,
    int ep_mode,
    int lane,
    int row0,
    int total_warps)
{
    const int n = mat->n;
    const int k = mat->k;
    const int m = args->m;
    const int active_m = FIXED_M ? MAX_M : m;
    const bool has_bias = (mat->flags & WD_MAT_BIAS) != 0;
    const float* bias_p = (const float*)mat->bias_ptr;
    const u16* w_base = (const u16*)mat->w_ptr;
    const u16* x_gmem = (const u16*)x_gmem_ptr;
    const int stride2 = total_warps << 1;

    int row = row0;
    // 2-row-per-warp F16 GEMV: loads BOTH weight rows in parallel, unpacks each row ONCE across all m beams!
    if (MAX_M <= 5) {
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
            const u16* w0 = w_base + (u64)row * (u64)k;
            const u16* w1 = w_base + (u64)r1 * (u64)k;
            for (int col = lane << 3; col < k; col += 256) {
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                wd_unpack_f16x2(wv0.x, a0, a1); wd_unpack_f16x2(wv0.y, a2, a3);
                wd_unpack_f16x2(wv0.z, a4, a5); wd_unpack_f16x2(wv0.w, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        const u32x4 xv = ld_global_u32x4(x_gmem + (u64)b * (u64)k + col);
                        acc0[b] = wd_dot_f16x8_unpacked(a0, a1, a2, a3, a4, a5, a6, a7, xv, acc0[b]);
                    }
                }
                wd_unpack_f16x2(wv1.x, a0, a1); wd_unpack_f16x2(wv1.y, a2, a3);
                wd_unpack_f16x2(wv1.z, a4, a5); wd_unpack_f16x2(wv1.w, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        const u32x4 xv = ld_global_u32x4(x_gmem + (u64)b * (u64)k + col);
                        acc1[b] = wd_dot_f16x8_unpacked(a0, a1, a2, a3, a4, a5, a6, a7, xv, acc1[b]);
                    }
                }
            }
            float v0_mine = 0.0f, v1_mine = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float s_a = warp_sum(acc0[b]);
                    const float s_b = warp_sum(acc1[b]);
                    if (lane == b) { v0_mine = s_a; v1_mine = s_b; }
                }
            }
            if (lane < active_m) {
                const float bv0 = has_bias ? ld_global_nc_f32(bias_p + row) : 0.0f;
                const float bv1 = has_bias ? ld_global_nc_f32(bias_p + r1) : 0.0f;
                wd_mega_epilogue_store(args, layer_idx, ep_mode, n, row, lane, v0_mine + bv0);
                wd_mega_epilogue_store(args, layer_idx, ep_mode, n, r1, lane, v1_mine + bv1);
            }
        }
    }

    for (; row < n; row += total_warps) {
        float acc[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
        const u16* w_row = w_base + (u64)row * (u64)k;
        for (int col = lane << 3; col < k; col += 256) {
            const u32x4 wv = ld_global_nc_u32x4(w_row + col);
            float a0, a1, a2, a3, a4, a5, a6, a7;
            wd_unpack_f16x2(wv.x, a0, a1); wd_unpack_f16x2(wv.y, a2, a3);
            wd_unpack_f16x2(wv.z, a4, a5); wd_unpack_f16x2(wv.w, a6, a7);
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const u32x4 xv = ld_global_u32x4(x_gmem + (u64)b * (u64)k + col);
                    acc[b] = wd_dot_f16x8_unpacked(a0, a1, a2, a3, a4, a5, a6, a7, xv, acc[b]);
                }
            }
        }
        float v_mine = 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const float s = warp_sum(acc[b]);
                if (lane == b) v_mine = s;
            }
        }
        if (lane < active_m) {
            const float bv = has_bias ? ld_global_nc_f32(bias_p + row) : 0.0f;
            wd_mega_epilogue_store(args, layer_idx, ep_mode, n, row, lane, v_mine + bv);
        }
    }
}

__device__ __forceinline__ bool wd_topk_better(float va, u32 ia, float vb, u32 ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void wd_topk_insert(
    float* tv, u32* ti, int K, float val, u32 id)
{
    if (!wd_topk_better(val, id, tv[K - 1], ti[K - 1])) return;
    int pos = K - 1;
    while (pos > 0 && wd_topk_better(val, id, tv[pos - 1], ti[pos - 1])) {
        tv[pos] = tv[pos - 1];
        ti[pos] = ti[pos - 1];
        --pos;
    }
    tv[pos] = val;
    ti[pos] = id;
}

// Fused F16 LM head + online log_sum_exp + suppress mask + top-K (zero 1.04 MB logits writes!)
template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void wd_mega_lm_head_topk(
    const WdMegaArgs* args,
    int bid,
    int G,
    int wid,
    int lane,
    int row0,
    int total_warps,
    u16* sm_act)
{
    const int n = args->vocab;
    const int k = args->d;
    const int m = args->m;
    const int active_m = FIXED_M ? MAX_M : m;
    const int K = args->topk_k;
    const u16* w_base = (const u16*)args->embed_f16;
    const u16* x_gmem = (const u16*)args->ln_f16;
    const u32* mask_bits = (const u32*)args->suppress_mask;
    const float LOG2E = 1.4426950408889634f;
    const float NEG_INF = bits_to_f32(0xFF800000u);

    // SMEM layout: sm_max[4*MAX_M], sm_sum[4*MAX_M], sm_tv[4*MAX_M*16], sm_ti[4*MAX_M*16]
    float* sm_max = (float*)sm_act;
    float* sm_sum = sm_max + 4 * MAX_M;
    float* sm_tv = sm_sum + 4 * MAX_M;
    u32* sm_ti = (u32*)(sm_tv + 4 * MAX_M * 16);

    float my_max = NEG_INF;
    float my_sum = 0.0f;
    float min_top = NEG_INF;
    float* my_tv = sm_tv + (wid * MAX_M + (lane < MAX_M ? lane : 0)) * 16;
    u32* my_ti = sm_ti + (wid * MAX_M + (lane < MAX_M ? lane : 0)) * 16;
    if (lane < active_m) {
        for (int i = 0; i < K; ++i) {
            my_tv[i] = NEG_INF;
            my_ti[i] = 0xFFFFFFFFu;
        }
    }

    const int stride2 = total_warps << 1;
    int row = row0;
    if (MAX_M <= 5) {
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
            const u16* w0 = w_base + (u64)row * (u64)k;
            const u16* w1 = w_base + (u64)r1 * (u64)k;
            for (int col = lane << 3; col < k; col += 256) {
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                wd_unpack_f16x2(wv0.x, a0, a1); wd_unpack_f16x2(wv0.y, a2, a3);
                wd_unpack_f16x2(wv0.z, a4, a5); wd_unpack_f16x2(wv0.w, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        const u32x4 xv = ld_global_u32x4(x_gmem + (u64)b * (u64)k + col);
                        acc0[b] = wd_dot_f16x8_unpacked(a0, a1, a2, a3, a4, a5, a6, a7, xv, acc0[b]);
                    }
                }
                wd_unpack_f16x2(wv1.x, a0, a1); wd_unpack_f16x2(wv1.y, a2, a3);
                wd_unpack_f16x2(wv1.z, a4, a5); wd_unpack_f16x2(wv1.w, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        const u32x4 xv = ld_global_u32x4(x_gmem + (u64)b * (u64)k + col);
                        acc1[b] = wd_dot_f16x8_unpacked(a0, a1, a2, a3, a4, a5, a6, a7, xv, acc1[b]);
                    }
                }
            }
            float v0_mine = 0.0f, v1_mine = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float s_a = warp_sum(acc0[b]);
                    const float s_b = warp_sum(acc1[b]);
                    if (lane == b) { v0_mine = s_a; v1_mine = s_b; }
                }
            }
            if (lane < active_m) {
                if (my_sum == 0.0f) {
                    my_max = v0_mine; my_sum = 1.0f;
                } else if (v0_mine > my_max) {
                    my_sum = fma_rn(my_sum, exp2f_fast((my_max - v0_mine) * LOG2E), 1.0f);
                    my_max = v0_mine;
                } else {
                    my_sum += exp2f_fast((v0_mine - my_max) * LOG2E);
                }
                if (v1_mine > my_max) {
                    my_sum = fma_rn(my_sum, exp2f_fast((my_max - v1_mine) * LOG2E), 1.0f);
                    my_max = v1_mine;
                } else {
                    my_sum += exp2f_fast((v1_mine - my_max) * LOG2E);
                }
                if (v0_mine >= min_top) {
                    const bool m0 = ((ld_global_nc_u32(mask_bits + (row >> 5)) >> (row & 31)) & 1u) != 0u;
                    if (!m0) {
                        wd_topk_insert(my_tv, my_ti, K, v0_mine, (u32)row);
                        min_top = my_tv[K - 1];
                    }
                }
                if (v1_mine >= min_top) {
                    const bool m1 = ((ld_global_nc_u32(mask_bits + (r1 >> 5)) >> (r1 & 31)) & 1u) != 0u;
                    if (!m1) {
                        wd_topk_insert(my_tv, my_ti, K, v1_mine, (u32)r1);
                        min_top = my_tv[K - 1];
                    }
                }
            }
        }
    }

    for (; row < n; row += total_warps) {
        float acc[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
        const u16* w_row = w_base + (u64)row * (u64)k;
        for (int col = lane << 3; col < k; col += 256) {
            const u32x4 wv = ld_global_nc_u32x4(w_row + col);
            float a0, a1, a2, a3, a4, a5, a6, a7;
            wd_unpack_f16x2(wv.x, a0, a1); wd_unpack_f16x2(wv.y, a2, a3);
            wd_unpack_f16x2(wv.z, a4, a5); wd_unpack_f16x2(wv.w, a6, a7);
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const u32x4 xv = ld_global_u32x4(x_gmem + (u64)b * (u64)k + col);
                    acc[b] = wd_dot_f16x8_unpacked(a0, a1, a2, a3, a4, a5, a6, a7, xv, acc[b]);
                }
            }
        }
        float v_mine = 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const float s = warp_sum(acc[b]);
                if (lane == b) v_mine = s;
            }
        }
        if (lane < active_m) {
            if (my_sum == 0.0f) {
                my_max = v_mine; my_sum = 1.0f;
            } else if (v_mine > my_max) {
                my_sum = fma_rn(my_sum, exp2f_fast((my_max - v_mine) * LOG2E), 1.0f);
                my_max = v_mine;
            } else {
                my_sum += exp2f_fast((v_mine - my_max) * LOG2E);
            }
            if (v_mine >= min_top) {
                const bool masked = ((ld_global_nc_u32(mask_bits + (row >> 5)) >> (row & 31)) & 1u) != 0u;
                if (!masked) {
                    wd_topk_insert(my_tv, my_ti, K, v_mine, (u32)row);
                    min_top = my_tv[K - 1];
                }
            }
        }
    }

    if (lane < active_m) {
        sm_max[wid * MAX_M + lane] = my_max;
        sm_sum[wid * MAX_M + lane] = my_sum;
    }
    syncthreads();

    // Combine 4 warps per beam in-place into warp 0's SMEM slot (zero local stack spill!)
    WdBeamRec* scratch = (WdBeamRec*)args->beam_scratch;
    for (int b = wid; b < active_m; b += 4) {
        if (lane == 0) {
            float cm = sm_max[b], cs = sm_sum[b];
            float* out_v = sm_tv + b * 16;
            u32* out_i = sm_ti + b * 16;
            for (int w = 1; w < 4; ++w) {
                const float ws = sm_sum[w * MAX_M + b];
                if (ws > 0.0f) {
                    const float wm = sm_max[w * MAX_M + b];
                    if (cs == 0.0f) { cm = wm; cs = ws; }
                    else {
                        const float mn = fmaxf_fast(cm, wm);
                        cs = fma_rn(cs, exp2f_fast((cm - mn) * LOG2E), ws * exp2f_fast((wm - mn) * LOG2E));
                        cm = mn;
                    }
                    const float* wv = sm_tv + (w * MAX_M + b) * 16;
                    const u32* wi = sm_ti + (w * MAX_M + b) * 16;
                    for (int j = 0; j < K; ++j) {
                        if (wi[j] == 0xFFFFFFFFu) break;
                        wd_topk_insert(out_v, out_i, K, wv[j], wi[j]);
                    }
                }
            }
            WdBeamRec* dst = scratch + (u64)b * (u64)G + (u64)bid;
            dst->max_v = cm;
            dst->sum_v = cs;
            for (int i = 0; i < K; ++i) {
                dst->top_v[i] = out_v[i];
                dst->top_id[i] = out_i[i];
            }
        }
    }
}

// Final m-CTA parallel reduction across all G per-CTA WdBeamRec records -> 680 bytes output!
__device__ __noinline__ void wd_mega_beam_reduce(
    const WdMegaArgs* args,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    u16* sm_act)
{
    const int m = args->m;
    if (bid >= m) return;
    const int K = args->topk_k;
    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    const float NEG_INF = bits_to_f32(0xFF800000u);
    const WdBeamRec* recs = (const WdBeamRec*)args->beam_scratch + (u64)bid * (u64)G;
    WdBeamRec* out = (WdBeamRec*)args->beam_out + (u64)bid;

    float* sm_max = (float*)sm_act;         // [4]
    float* sm_sum = sm_max + 4;             // [4]
    float* sm_bv = sm_sum + 4;              // [4]
    u32* sm_bi = (u32*)(sm_bv + 4);         // [4]
    int* sm_bg = (int*)(sm_bi + 4);         // [4]

    // 1. Parallel log_sum_exp reduction across all G CTAs
    float lm = NEG_INF, ls = 0.0f;
    int cur[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) cur[p] = 0;
    for (int g = tid; g < G; g += 128) {
        const float gs = ld_global_f32(&recs[g].sum_v);
        if (gs > 0.0f) {
            const float gm = ld_global_f32(&recs[g].max_v);
            if (ls == 0.0f) { lm = gm; ls = gs; }
            else {
                const float mn = fmaxf_fast(lm, gm);
                ls = fma_rn(ls, exp2f_fast((lm - mn) * LOG2E), gs * exp2f_fast((gm - mn) * LOG2E));
                lm = mn;
            }
        }
    }
    // Warp combine (lm, ls)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om, os;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(om) : "f"(lm), "r"(off));
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(os) : "f"(ls), "r"(off));
        if (os > 0.0f) {
            if (ls == 0.0f) { lm = om; ls = os; }
            else {
                const float mn = fmaxf_fast(lm, om);
                ls = fma_rn(ls, exp2f_fast((lm - mn) * LOG2E), os * exp2f_fast((om - mn) * LOG2E));
                lm = mn;
            }
        }
    }
    if (lane == 0) { sm_max[wid] = lm; sm_sum[wid] = ls; }
    syncthreads();
    if (tid == 0) {
        float fm = NEG_INF, fs = 0.0f;
        for (int w = 0; w < 4; ++w) {
            const float ws = sm_sum[w];
            if (ws > 0.0f) {
                const float wm = sm_max[w];
                if (fs == 0.0f) { fm = wm; fs = ws; }
                else {
                    const float mn = fmaxf_fast(fm, wm);
                    fs = fma_rn(fs, exp2f_fast((fm - mn) * LOG2E), ws * exp2f_fast((wm - mn) * LOG2E));
                    fm = mn;
                }
            }
        }
        out->max_v = fm;
        out->sum_v = (fs > 0.0f) ? (log2f_fast(fs) * LN2) : 0.0f;
    }

    // 2. K-way parallel block-argmax over G sorted per-CTA top-K lists (exact tie-breaking!)
    for (int step = 0; step < K; ++step) {
        float bv = NEG_INF;
        u32 bi = 0xFFFFFFFFu;
        int bg = -1;
        int slot_idx = 0;
        for (int g = tid; g < G; g += 128, ++slot_idx) {
            const int c = cur[slot_idx];
            if (c < K) {
                const u32 id = ld_global_u32(&recs[g].top_id[c]);
                if (id != 0xFFFFFFFFu) {
                    const float v = ld_global_f32(&recs[g].top_v[c]);
                    if (wd_topk_better(v, id, bv, bi)) {
                        bv = v; bi = id; bg = g;
                    }
                }
            }
        }
        float wbv = bv; u32 wbi = bi; int wbg = bg;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov; u32 oi; int og;
            asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(ov) : "f"(wbv), "r"(off));
            asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(oi) : "r"(wbi), "r"(off));
            asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(og) : "r"(wbg), "r"(off));
            if (wd_topk_better(ov, oi, wbv, wbi)) { wbv = ov; wbi = oi; wbg = og; }
        }
        if (lane == 0) { sm_bv[wid] = wbv; sm_bi[wid] = wbi; sm_bg[wid] = wbg; }
        syncthreads();
        float fbv = sm_bv[0]; u32 fbi = sm_bi[0]; int fbg = sm_bg[0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (wd_topk_better(sm_bv[w], sm_bi[w], fbv, fbi)) {
                fbv = sm_bv[w]; fbi = sm_bi[w]; fbg = sm_bg[w];
            }
        }
        if (tid == 0) {
            out->top_v[step] = fbv;
            out->top_id[step] = fbi;
        }
        if (fbg >= 0 && (fbg & 127) == tid) {
            cur[fbg >> 7] += 1;
        }
        syncthreads();
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void wd_mega_gemv_dispatch(
    const WdMatDesc* mat,
    u64 x_gmem_ptr,
    const WdMegaArgs* args,
    int layer_idx,
    int ep_mode,
    int lane,
    int row0,
    int total_warps)
{
    if (mat->flags & WD_MAT_INT8) {
        wd_mega_gemv_int8<MAX_M, FIXED_M>(mat, x_gmem_ptr, args, layer_idx, ep_mode, lane, row0, total_warps);
    } else {
        wd_mega_gemv_f16<MAX_M, FIXED_M>(mat, x_gmem_ptr, args, layer_idx, ep_mode, lane, row0, total_warps);
    }
}

__device__ __noinline__ void wd_mega_self_attn_impl(
    const WdMegaArgs* args,
    int l,
    int bid,
    int G,
    int wid,
    int lane,
    u16* sm_act)
{
    const int m = args->m;
    const int d = args->d;
    const int heads = args->heads;
    const int n_layers = args->n_layers;
    const int max_tokens = args->max_tokens;
    const u32* positions = (const u32*)args->control + 8;
    const int total_jobs = m * heads;
    const float scale_log2 = 0.125f * 1.4426950408889634f;
    float* sm_m = (float*)sm_act;
    float* sm_l = sm_m + 4;
    float* sm_o = sm_l + 4;

    for (int job = bid; job < total_jobs; job += G) {
        const int b = job / heads;
        const int h = job - b * heads;
        const int slot = (args->causal_slot >= 0) ? args->causal_slot : b;
        const int seq_len = (int)ld_global_u32(positions + b) + 1;

        const u32* q_ptr = (const u32*)((const u16*)args->qkv_f16 + (u64)b * (u64)d + (u64)h * 64u);
        float q0, q1;
        wd_unpack_f16x2(ld_global_u32(q_ptr + lane), q0, q1);
        q0 *= scale_log2;
        q1 *= scale_log2;

        const u64 head_base = ((((u64)slot * (u64)n_layers + (u64)l) * (u64)heads + (u64)h)
                               * (u64)max_tokens) * 32u;
        const u32* kh = (const u32*)args->k_dst + head_base;
        const u32* vh = (const u32*)args->v_dst + head_base;

        float m_i = 0.0f, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;
        int t = wid;
        for (; t + 4 < seq_len; t += 8) {
            const u64 off0 = (u64)t * 32u + (u64)lane;
            const u64 off1 = (u64)(t + 4) * 32u + (u64)lane;
            const u32 k0_raw = ld_global_u32(kh + off0);
            const u32 v0_raw = ld_global_u32(vh + off0);
            const u32 k1_raw = ld_global_u32(kh + off1);
            const u32 v1_raw = ld_global_u32(vh + off1);

            float k0, k1, v0, v1;
            wd_unpack_f16x2(k0_raw, k0, k1);
            const float s0 = warp_sum(fma_rn(q0, k0, q1 * k1));
            wd_unpack_f16x2(v0_raw, v0, v1);
            if (l_i == 0.0f) {
                m_i = s0; l_i = 1.0f; o0 = v0; o1 = v1;
            } else {
                const float mn = fmaxf_fast(m_i, s0);
                const float a = exp2f_fast(m_i - mn);
                const float w = exp2f_fast(s0 - mn);
                l_i = fma_rn(l_i, a, w);
                o0 = fma_rn(o0, a, w * v0);
                o1 = fma_rn(o1, a, w * v1);
                m_i = mn;
            }

            wd_unpack_f16x2(k1_raw, k0, k1);
            const float s1 = warp_sum(fma_rn(q0, k0, q1 * k1));
            wd_unpack_f16x2(v1_raw, v0, v1);
            const float mn = fmaxf_fast(m_i, s1);
            const float a = exp2f_fast(m_i - mn);
            const float w = exp2f_fast(s1 - mn);
            l_i = fma_rn(l_i, a, w);
            o0 = fma_rn(o0, a, w * v0);
            o1 = fma_rn(o1, a, w * v1);
            m_i = mn;
        }
        if (t < seq_len) {
            const u64 off = (u64)t * 32u + (u64)lane;
            const u32 kr = ld_global_u32(kh + off);
            const u32 vr = ld_global_u32(vh + off);
            float k0, k1, v0, v1;
            wd_unpack_f16x2(kr, k0, k1);
            const float s = warp_sum(fma_rn(q0, k0, q1 * k1));
            wd_unpack_f16x2(vr, v0, v1);
            if (l_i == 0.0f) {
                m_i = s; l_i = 1.0f; o0 = v0; o1 = v1;
            } else {
                const float mn = fmaxf_fast(m_i, s);
                const float a = exp2f_fast(m_i - mn);
                const float w = exp2f_fast(s - mn);
                l_i = fma_rn(l_i, a, w);
                o0 = fma_rn(o0, a, w * v0);
                o1 = fma_rn(o1, a, w * v1);
                m_i = mn;
            }
        }

        if (lane == 0) {
            sm_m[wid] = m_i;
            sm_l[wid] = l_i;
        }
        sm_o[wid * 64 + (lane << 1)] = o0;
        sm_o[wid * 64 + (lane << 1) + 1] = o1;
        syncthreads();
        if (wid == 0) {
            float mt = 0.0f, lt = 0.0f, a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float lw = sm_l[w];
                if (lw > 0.0f) {
                    const float mw = sm_m[w];
                    if (lt == 0.0f) {
                        mt = mw; lt = lw;
                        a0 = sm_o[w * 64 + (lane << 1)];
                        a1 = sm_o[w * 64 + (lane << 1) + 1];
                    } else {
                        const float mn = fmaxf_fast(mt, mw);
                        const float fa = exp2f_fast(mt - mn);
                        const float fb = exp2f_fast(mw - mn);
                        lt = fma_rn(lt, fa, lw * fb);
                        a0 = fma_rn(a0, fa, sm_o[w * 64 + (lane << 1)] * fb);
                        a1 = fma_rn(a1, fa, sm_o[w * 64 + (lane << 1) + 1] * fb);
                        mt = mn;
                    }
                }
            }
            const float inv_l = (lt > 0.0f) ? div_rn(1.0f, lt) : 0.0f;
            u32* out_ptr = (u32*)((u16*)args->att_f16 + (u64)b * (u64)d + (u64)h * 64u);
            out_ptr[lane] = pack_f16x2(a0 * inv_l, a1 * inv_l);
        }
        syncthreads();
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void wd_mega_cross_attn_splitk(
    const WdMegaArgs* args,
    int l,
    int bid,
    int G,
    int wid,
    int lane,
    u16* sm_act)
{
    const int m = args->m;
    const int active_m = FIXED_M ? MAX_M : m;
    const int d = args->d;
    const int heads = args->heads;
    const int splits = args->cross_splits;
    const int positions = args->positions;
    const int total_jobs = heads * splits;
    const float scale_log2 = 0.125f * 1.4426950408889634f;
    const u64 row_words = (u64)d;
    const u64 d_words = (u64)(d >> 1);
    const u32* cross_kv_layer_base =
        (const u32*)((const u16*)args->cross_kv_f16 + (u64)l * (u64)positions * (u64)(2 * d));
    float* partial = (float*)args->cross_partial;
    float* sm_m = (float*)sm_act;
    float* sm_l = sm_m + MAX_M * 4;
    float* sm_o = sm_l + MAX_M * 4;

    for (int job = bid; job < total_jobs; job += G) {
        const int h = job / splits;
        const int sp = job - h * splits;

        float q0[MAX_M], q1[MAX_M], m_i[MAX_M], l_i[MAX_M], o0[MAX_M], o1[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const u32* qp = (const u32*)((const u16*)args->qkv_f16 + (u64)b * (u64)d + (u64)h * 64u);
                float qa, qb;
                wd_unpack_f16x2(ld_global_u32(qp + lane), qa, qb);
                q0[b] = qa * scale_log2;
                q1[b] = qb * scale_log2;
            } else {
                q0[b] = 0.0f;
                q1[b] = 0.0f;
            }
            m_i[b] = 0.0f;
            l_i[b] = 0.0f;
            o0[b] = 0.0f;
            o1[b] = 0.0f;
        }

        const int t0 = (int)(((u64)sp * (u64)positions) / (u64)splits);
        const int t1 = (int)(((u64)(sp + 1) * (u64)positions) / (u64)splits);
        const u32* kv_h = cross_kv_layer_base + (u64)h * 32u;

        int t = t0 + wid;
        if (t < t1) {
            const u32* kp = kv_h + (u64)t * row_words;
            u32 k_cur = ld_global_nc_u32(kp + lane);
            u32 v_cur = ld_global_nc_u32(kp + d_words + lane);
            for (; t < t1; t += 4) {
                const int tn = t + 4;
                u32 k_nxt = 0, v_nxt = 0;
                if (tn < t1) {
                    const u32* kpn = kv_h + (u64)tn * row_words;
                    k_nxt = ld_global_nc_u32(kpn + lane);
                    v_nxt = ld_global_nc_u32(kpn + d_words + lane);
                }
                float k0, k1, v0, v1;
                wd_unpack_f16x2(k_cur, k0, k1);
                wd_unpack_f16x2(v_cur, v0, v1);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        const float s = warp_sum(fma_rn(q0[b], k0, q1[b] * k1));
                        if (l_i[b] == 0.0f) {
                            m_i[b] = s; l_i[b] = 1.0f; o0[b] = v0; o1[b] = v1;
                        } else {
                            const float m_new = fmaxf_fast(m_i[b], s);
                            const float a = exp2f_fast(m_i[b] - m_new);
                            const float w = exp2f_fast(s - m_new);
                            l_i[b] = fma_rn(l_i[b], a, w);
                            o0[b] = fma_rn(o0[b], a, w * v0);
                            o1[b] = fma_rn(o1[b], a, w * v1);
                            m_i[b] = m_new;
                        }
                    }
                }
                k_cur = k_nxt;
                v_cur = v_nxt;
            }
        }

#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                if (lane == 0) {
                    sm_m[b * 4 + wid] = m_i[b];
                    sm_l[b * 4 + wid] = l_i[b];
                }
                sm_o[(b * 4 + wid) * 64 + (lane << 1)] = o0[b];
                sm_o[(b * 4 + wid) * 64 + (lane << 1) + 1] = o1[b];
            }
        }
        syncthreads();
        for (int b = wid; b < active_m; b += 4) {
            float mt = 0.0f, lt = 0.0f, a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float lw = sm_l[b * 4 + w];
                if (lw > 0.0f) {
                    const float mw = sm_m[b * 4 + w];
                    if (lt == 0.0f) {
                        mt = mw; lt = lw;
                        a0 = sm_o[(b * 4 + w) * 64 + (lane << 1)];
                        a1 = sm_o[(b * 4 + w) * 64 + (lane << 1) + 1];
                    } else {
                        const float mn = fmaxf_fast(mt, mw);
                        const float fa = exp2f_fast(mt - mn);
                        const float fb = exp2f_fast(mw - mn);
                        lt = fma_rn(lt, fa, lw * fb);
                        a0 = fma_rn(a0, fa, sm_o[(b * 4 + w) * 64 + (lane << 1)] * fb);
                        a1 = fma_rn(a1, fa, sm_o[(b * 4 + w) * 64 + (lane << 1) + 1] * fb);
                        mt = mn;
                    }
                }
            }
            float* dst = partial + (((u64)h * (u64)m + (u64)b) * (u64)splits + (u64)sp) * 68u;
            if (lane == 0) {
                dst[0] = mt;
                dst[1] = lt;
            }
            dst[4 + (lane << 1)] = a0;
            dst[4 + (lane << 1) + 1] = a1;
        }
        syncthreads();
    }
}

// Parallel 4-warp-per-(head, beam) cross-attention reduction!
__device__ __noinline__ void wd_mega_cross_attn_reduce(
    const WdMegaArgs* args,
    int bid,
    int G,
    int wid,
    int lane,
    u16* sm_act)
{
    const int m = args->m;
    const int d = args->d;
    const int heads = args->heads;
    const int splits = args->cross_splits;
    const int total_jobs = heads * m;
    const float* partial = (const float*)args->cross_partial;
    float* sm_m = (float*)sm_act;
    float* sm_l = sm_m + 4;
    float* sm_o = sm_l + 4;

    for (int job = bid; job < total_jobs; job += G) {
        const int h = job / m;
        const int b = job - h * m;
        const float* base_p = partial + ((u64)h * (u64)m + (u64)b) * (u64)splits * 68u;
        float mt = 0.0f, lt = 0.0f, a0 = 0.0f, a1 = 0.0f;
        for (int s = wid; s < splits; s += 4) {
            const float* p = base_p + (u64)s * 68u;
            const float ls = ld_global_f32(p + 1);
            if (ls > 0.0f) {
                const float ms = ld_global_f32(p + 0);
                const float v0 = ld_global_f32(p + 4 + (lane << 1));
                const float v1 = ld_global_f32(p + 4 + (lane << 1) + 1);
                if (lt == 0.0f) {
                    mt = ms; lt = ls; a0 = v0; a1 = v1;
                } else {
                    const float mn = fmaxf_fast(mt, ms);
                    const float fa = exp2f_fast(mt - mn);
                    const float fb = exp2f_fast(ms - mn);
                    lt = fma_rn(lt, fa, ls * fb);
                    a0 = fma_rn(a0, fa, v0 * fb);
                    a1 = fma_rn(a1, fa, v1 * fb);
                    mt = mn;
                }
            }
        }
        if (lane == 0) {
            sm_m[wid] = mt;
            sm_l[wid] = lt;
        }
        sm_o[wid * 64 + (lane << 1)] = a0;
        sm_o[wid * 64 + (lane << 1) + 1] = a1;
        syncthreads();
        if (wid == 0) {
            float fm = 0.0f, fl = 0.0f, o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float lw = sm_l[w];
                if (lw > 0.0f) {
                    const float mw = sm_m[w];
                    if (fl == 0.0f) {
                        fm = mw; fl = lw;
                        o0 = sm_o[w * 64 + (lane << 1)];
                        o1 = sm_o[w * 64 + (lane << 1) + 1];
                    } else {
                        const float mn = fmaxf_fast(fm, mw);
                        const float fa = exp2f_fast(fm - mn);
                        const float fb = exp2f_fast(mw - mn);
                        fl = fma_rn(fl, fa, lw * fb);
                        o0 = fma_rn(o0, fa, sm_o[w * 64 + (lane << 1)] * fb);
                        o1 = fma_rn(o1, fa, sm_o[w * 64 + (lane << 1) + 1] * fb);
                        fm = mn;
                    }
                }
            }
            const float inv_l = (fl > 0.0f) ? div_rn(1.0f, fl) : 0.0f;
            u32* out_ptr = (u32*)((u16*)args->att_f16 + (u64)b * (u64)d + (u64)h * 64u);
            out_ptr[lane] = pack_f16x2(o0 * inv_l, o1 * inv_l);
        }
        syncthreads();
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void wd_megakernel_impl(const WdMegaArgs* args) {
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = bid_x();
    const int G = nctaid_x();
    const int total_warps = G << 2;
    const int row0 = (bid << 2) + wid;

    float* sm4 = (float*)mega_smem;
    u16* sm_act = (u16*)(mega_smem + 16);

    const u32* ctrl = (const u32*)args->control;
    const u32* tokens = ctrl;
    const u32* positions = ctrl + 8;
    const u32* src_slots = ctrl + 16;
    const u32 g_target = ld_global_u32(ctrl + 24);
    u32* bars = (u32*)args->bars;

    const int m = args->m;
    const int d = args->d;
    const int heads = args->heads;
    const int n_layers = args->n_layers;
    const int max_tokens = args->max_tokens;

    // ------------------------------------------------------------------------
    // Stage 0: Fused embed_pos + optional KV gather -> BAR 0
    // ------------------------------------------------------------------------
    {
        const int total_ed = m * d;
        const u16* embed = (const u16*)args->embed_f16;
        const float* dec_pos = (const float*)args->dec_pos_f32;
        float* x_out = (float*)args->x_f32;
        for (int idx = bid * 128 + tid; idx < total_ed; idx += G * 128) {
            const int b = idx / d;
            const int c = idx - b * d;
            const u64 tok = (u64)ld_global_u32(tokens + b);
            const u64 pos = (u64)ld_global_u32(positions + b);
            const float e = f16_bits_to_f32(embed[tok * (u64)d + (u64)c]);
            const float p = ld_global_nc_f32(dec_pos + pos * (u64)d + (u64)c);
            x_out[(u64)b * (u64)d + (u64)c] = e + p;
        }

        if (args->need_gather && n_layers > 0) {
            const int lh_total = n_layers * heads;
            const int total_jobs = lh_total * m;
            const u64 head_words = (u64)max_tokens * 32u;
            const u64 slot_words = (u64)lh_total * head_words;
            for (int job = row0; job < total_jobs; job += total_warps) {
                const int b = job / lh_total;
                const int lh = job - b * lh_total;
                const int src_slot = (int)ld_global_u32(src_slots + b);
                const int len = (int)ld_global_u32(positions + b);
                const u32* ks = (const u32*)args->k_src + (u64)src_slot * slot_words + (u64)lh * head_words + lane;
                const u32* vs = (const u32*)args->v_src + (u64)src_slot * slot_words + (u64)lh * head_words + lane;
                u32* kd = (u32*)args->k_dst + (u64)b * slot_words + (u64)lh * head_words + lane;
                u32* vd = (u32*)args->v_dst + (u64)b * slot_words + (u64)lh * head_words + lane;
                for (int t = 0; t < len; ++t) {
                    kd[(u64)t * 32u] = ld_global_u32(ks + (u64)t * 32u);
                    vd[(u64)t * 32u] = ld_global_u32(vs + (u64)t * 32u);
                }
            }
        }
    }

    const WdLayerDesc* layers = (const WdLayerDesc*)args->layers_ptr;
    const int bar_stride = 12;
    grid_barrier_arrive_wait(&bars[0], g_target);

    // ------------------------------------------------------------------------
    // Main Transformer Decoder Loop: ALL L layers in ONE persistent kernel!
    // ------------------------------------------------------------------------
    for (int l = 0; l < n_layers; ++l) {
        const WdLayerDesc* layer = layers + l;
        const int bar_base = 1 + l * bar_stride;

        // 1. m-CTA norm_self -> ln_f16, then self_qkv (+ direct KV scatter) reading L1-cached ln_f16
        wd_mega_ln_to_gmem(
            args->x_f32, layer->norm_self_w, layer->norm_self_b, layer->norm_self_eps,
            args->ln_f16, sm4, m, d, bid, tid, wid, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 0) * WD_BAR_STRIDE_U32], g_target);

        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->self_qkv, args->ln_f16, args, l, WD_EP_QKV_SCATTER, lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 1) * WD_BAR_STRIDE_U32], g_target);

        // 2. 4-warp-per-head Self-Attention
        wd_mega_self_attn_impl(args, l, bid, G, wid, lane, sm_act);
        grid_barrier_arrive_wait(&bars[(bar_base + 2) * WD_BAR_STRIDE_U32], g_target);

        // 3. self_out GEMV (+ residual into x_f32), reading L1-cached att_f16 directly
        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->self_out, args->att_f16, args, l, WD_EP_RESID_F32, lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 3) * WD_BAR_STRIDE_U32], g_target);

        // 4. m-CTA norm_cross -> ln_f16, then cross_q -> qkv_f16
        wd_mega_ln_to_gmem(
            args->x_f32, layer->norm_cross_w, layer->norm_cross_b, layer->norm_cross_eps,
            args->ln_f16, sm4, m, d, bid, tid, wid, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 4) * WD_BAR_STRIDE_U32], g_target);

        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->cross_q, args->ln_f16, args, l, WD_EP_F16, lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 5) * WD_BAR_STRIDE_U32], g_target);

        // 5. 32-split Cross-Attention + Parallel 4-warp-per-(head, beam) Reduction!
        wd_mega_cross_attn_splitk<MAX_M, FIXED_M>(args, l, bid, G, wid, lane, sm_act);
        grid_barrier_arrive_wait(&bars[(bar_base + 6) * WD_BAR_STRIDE_U32], g_target);

        wd_mega_cross_attn_reduce(args, bid, G, wid, lane, sm_act);
        grid_barrier_arrive_wait(&bars[(bar_base + 7) * WD_BAR_STRIDE_U32], g_target);

        // 6. cross_out GEMV (+ residual into x_f32)
        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->cross_out, args->att_f16, args, l, WD_EP_RESID_F32, lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 8) * WD_BAR_STRIDE_U32], g_target);

        // 7. m-CTA norm_ffn -> ln_f16, then fc1 (+ parallel GELU -> ffn_f16)
        wd_mega_ln_to_gmem(
            args->x_f32, layer->norm_ffn_w, layer->norm_ffn_b, layer->norm_ffn_eps,
            args->ln_f16, sm4, m, d, bid, tid, wid, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 9) * WD_BAR_STRIDE_U32], g_target);

        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->fc1, args->ln_f16, args, l, WD_EP_GELU_F16, lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 10) * WD_BAR_STRIDE_U32], g_target);

        // 8. fc2 GEMV (+ residual into x_f32), reading L1/L2-cached ffn_f16 directly
        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->fc2, args->ffn_f16, args, l, WD_EP_RESID_F32, lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 11) * WD_BAR_STRIDE_U32], g_target);
    }

    // ------------------------------------------------------------------------
    // Stage Final: m-CTA final_norm -> ln_f16 + LM head (or fused log_sum_exp + top-K!)
    // ------------------------------------------------------------------------
    if (args->compute_logits) {
        wd_mega_ln_to_gmem(
            args->x_f32, args->final_norm_w, args->final_norm_b, args->final_norm_eps,
            args->ln_f16, sm4, m, d, bid, tid, wid, lane);
    }
    grid_barrier_arrive_wait(&bars[(1 + n_layers * bar_stride) * WD_BAR_STRIDE_U32], g_target);
    if (args->compute_logits) {
        if (args->topk_k > 0) {
            const u32 topk_target = ld_global_u32(ctrl + 25);
            wd_mega_lm_head_topk<MAX_M, FIXED_M>(args, bid, G, wid, lane, row0, total_warps, sm_act);
            grid_barrier_arrive_wait(&bars[(2 + n_layers * bar_stride) * WD_BAR_STRIDE_U32], topk_target);
            wd_mega_beam_reduce(args, bid, G, tid, wid, lane, sm_act);
        } else {
            wd_mega_gemv_f16<MAX_M, FIXED_M>(
                &args->lm_head, args->ln_f16, args, 0, WD_EP_LOGITS_F32, lane, row0, total_warps);
        }
    }
}

extern "C" __global__ void wd_megakernel_m1(const WdMegaArgs* args) {
    wd_megakernel_impl<1, true>(args);
}

extern "C" __global__ void wd_megakernel_m5(const WdMegaArgs* args) {
    wd_megakernel_impl<5, true>(args);
}

extern "C" __global__ void wd_megakernel_m8(const WdMegaArgs* args) {
    wd_megakernel_impl<8, false>(args);
}

// ============================================================================
// Persistent Cooperative Megakernel for CausalLm (Qwen3 / S1-mini / Llama / Mistral / Granite)
//   - Fuses ALL L layers + Final RMSNorm + 152K-vocab BF16/F16 LM Head + On-GPU Argmax
//   - Native BF16 unpack (1 shift + 1 mask, bit-exact with CPU Weights::Bf16)
//   - Fused QK-RMSNorm + Split-Half RoPE + Head-Major KV Cache Write
//   - Fused Gate/Up + SiLU(gate)*up in registers (zero 2*ffn intermediate!)
//   - Returns only m token IDs (4..72 bytes DtoH vs 10.9 MB logits!)
// ============================================================================

#define CLM_KIND_BF16    0
#define CLM_KIND_F16     1
#define CLM_KIND_I8_G32  2
#define CLM_KIND_I8_G128 3

struct ClmMat {
    u64 data;
    u64 scales;
    i32 kind;
    i32 _pad;
};

struct ClmLayerDesc {
    u64 norm_attn_w;
    u64 norm_mlp_w;
    u64 q_norm_w;
    u64 k_norm_w;
    u64 ffn_scale;
    ClmMat qkv;
    ClmMat out;
    ClmMat gate_up;
    ClmMat down;
};

struct ClmArgmaxRec {
    float val;
    u32 id;
};

struct ClmMegaArgs {
    u64 layers_ptr;
    ClmMat embed;
    ClmMat head;
    u64 final_norm_w;
    u64 cos_sin_f32;
    u64 k_cache;
    u64 v_cache;
    u64 prefix_k;
    u64 prefix_v;
    u64 x_f32;
    u64 norm_f32;
    u64 qkv_f32;
    u64 att_f32;
    u64 ffn_f32;
    u64 argmax_scratch;
    u64 out_tokens;
    u64 control;
    u64 bars;
    float norm_eps;
    float emb_mult;
    float q_scale;
    float res_mult;
    float logits_inv_scale;
    i32 n_layers;
    i32 d;
    i32 ffn;
    i32 heads;
    i32 kv_heads;
    i32 head_dim;
    i32 vocab;
    i32 max_seq;
    i32 has_qk_norm;
    i32 has_ffn_scales;
    i32 _pad;
};

__device__ __forceinline__ void clm_unpack_w2(u32 packed, bool is_f16, float& a, float& b) {
    if (is_f16) {
        wd_unpack_f16x2(packed, a, b);
    } else {
        a = bits_to_f32(packed << 16);
        b = bits_to_f32(packed & 0xFFFF0000u);
    }
}

__device__ __forceinline__ float clm_dot_w8_f32x8(
    float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7,
    const float* xp, float a)
{
    const f32x4 xa = ld_global_f32x4(xp);
    const f32x4 xb = ld_global_f32x4(xp + 4);
    a = fma_rn(w0, xa.x, a); a = fma_rn(w1, xa.y, a);
    a = fma_rn(w2, xa.z, a); a = fma_rn(w3, xa.w, a);
    a = fma_rn(w4, xb.x, a); a = fma_rn(w5, xb.y, a);
    a = fma_rn(w6, xb.z, a); a = fma_rn(w7, xb.w, a);
    return a;
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void clm_accum_i8x4(
    u32 w, float sc, const float* x_base, int k, int col, int m, float (&acc)[MAX_M])
{
    const float f0 = (float)(i32)(i8)(w) * sc;
    const float f1 = (float)(i32)(i8)(w >> 8) * sc;
    const float f2 = (float)(i32)(i8)(w >> 16) * sc;
    const float f3 = (float)(i32)(i8)(w >> 24) * sc;
#pragma unroll
    for (int b = 0; b < MAX_M; ++b) {
        if (FIXED_M || b < m) {
            const f32x4 xv = ld_global_f32x4(x_base + (u64)b * (u64)k + col);
            float a = acc[b];
            a = fma_rn(f0, xv.x, a);
            a = fma_rn(f1, xv.y, a);
            a = fma_rn(f2, xv.z, a);
            a = fma_rn(f3, xv.w, a);
            acc[b] = a;
        }
    }
}

__device__ __noinline__ void clm_mega_rms_norm(
    u64 x_ptr,
    u64 w_ptr,
    u64 ffn_scale_ptr,
    float eps,
    u64 out_ptr,
    float* sm4,
    int first_row,
    int num_rows,
    int d,
    int bid,
    int tid,
    int wid,
    int lane)
{
    if (bid >= num_rows) return;
    const int row_idx = first_row + bid;
    const float* row = (const float*)x_ptr + (u64)row_idx * (u64)d;
    const f32x4* w4 = (const f32x4*)w_ptr;
    const f32x4* fs4 = (const f32x4*)ffn_scale_ptr;
    f32x4* dst = (f32x4*)((float*)out_ptr + (u64)bid * (u64)d);
    const int d4 = d >> 2;
    const float inv_d = div_rn(1.0f, (float)d);

    f32x4 reg[4];
    float ss = 0.0f;
    int it = 0;
    for (int idx = tid; idx < d4; idx += 128, ++it) {
        const f32x4 v = ld_global_f32x4(row + (idx << 2));
        if (it < 4) reg[it] = v;
        ss = fma_rn(v.x, v.x, ss);
        ss = fma_rn(v.y, v.y, ss);
        ss = fma_rn(v.z, v.z, ss);
        ss = fma_rn(v.w, v.w, ss);
    }
    const float inv_rms = div_rn(1.0f, sqrtf_rn(block_sum_128_fast(ss, wid, lane, sm4) * inv_d + eps));

    it = 0;
    for (int idx = tid; idx < d4; idx += 128, ++it) {
        const f32x4 v = (it < 4) ? reg[it] : ld_global_f32x4(row + (idx << 2));
        const f32x4 wv = ld_global_nc_f32x4(w4 + idx);
        f32x4 y;
        y.x = v.x * (inv_rms * wv.x);
        y.y = v.y * (inv_rms * wv.y);
        y.z = v.z * (inv_rms * wv.z);
        y.w = v.w * (inv_rms * wv.w);
        if (ffn_scale_ptr != 0u) {
            const f32x4 sv = ld_global_nc_f32x4(fs4 + idx);
            y.x *= sv.x; y.y *= sv.y; y.z *= sv.z; y.w *= sv.w;
        }
        dst[idx] = y;
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void clm_mega_gemv_w16(
    u64 w_ptr,
    u64 x_ptr,
    u64 y_ptr,
    int m,
    int n,
    int k,
    bool is_f16,
    bool add_resid,
    float res_mult,
    int lane,
    int row0,
    int total_warps)
{
    const int active_m = FIXED_M ? MAX_M : m;
    const u16* w_base = (const u16*)w_ptr;
    const float* x_base = (const float*)x_ptr;
    float* y_base = (float*)y_ptr;
    const int stride2 = total_warps << 1;

    int row = row0;
    if (MAX_M <= 6) {
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
            const u16* w0 = w_base + (u64)row * (u64)k;
            const u16* w1 = w_base + (u64)r1 * (u64)k;
            for (int col = lane << 3; col < k; col += 256) {
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                clm_unpack_w2(wv0.x, is_f16, a0, a1); clm_unpack_w2(wv0.y, is_f16, a2, a3);
                clm_unpack_w2(wv0.z, is_f16, a4, a5); clm_unpack_w2(wv0.w, is_f16, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        acc0[b] = clm_dot_w8_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, x_base + (u64)b * (u64)k + col, acc0[b]);
                    }
                }
                clm_unpack_w2(wv1.x, is_f16, a0, a1); clm_unpack_w2(wv1.y, is_f16, a2, a3);
                clm_unpack_w2(wv1.z, is_f16, a4, a5); clm_unpack_w2(wv1.w, is_f16, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        acc1[b] = clm_dot_w8_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, x_base + (u64)b * (u64)k + col, acc1[b]);
                    }
                }
            }
            float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float sa = warp_sum(acc0[b]);
                    const float sb = warp_sum(acc1[b]);
                    if (lane == b) { v0 = sa; v1 = sb; }
                }
            }
            if (lane < active_m) {
                float* p0 = y_base + (u64)lane * (u64)n + (u64)row;
                float* p1 = y_base + (u64)lane * (u64)n + (u64)r1;
                if (add_resid) {
                    *p0 = fma_rn(v0, res_mult, ld_global_f32(p0));
                    *p1 = fma_rn(v1, res_mult, ld_global_f32(p1));
                } else {
                    *p0 = v0;
                    *p1 = v1;
                }
            }
        }
    }

    for (; row < n; row += total_warps) {
        float acc[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
        const u16* wr = w_base + (u64)row * (u64)k;
        for (int col = lane << 3; col < k; col += 256) {
            const u32x4 wv = ld_global_nc_u32x4(wr + col);
            float a0, a1, a2, a3, a4, a5, a6, a7;
            clm_unpack_w2(wv.x, is_f16, a0, a1); clm_unpack_w2(wv.y, is_f16, a2, a3);
            clm_unpack_w2(wv.z, is_f16, a4, a5); clm_unpack_w2(wv.w, is_f16, a6, a7);
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    acc[b] = clm_dot_w8_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, x_base + (u64)b * (u64)k + col, acc[b]);
                }
            }
        }
        float vm = 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const float s = warp_sum(acc[b]);
                if (lane == b) vm = s;
            }
        }
        if (lane < active_m) {
            float* p = y_base + (u64)lane * (u64)n + (u64)row;
            *p = add_resid ? fma_rn(vm, res_mult, ld_global_f32(p)) : vm;
        }
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void clm_mega_gemv_i8(
    const ClmMat* mat,
    u64 x_ptr,
    u64 y_ptr,
    int m,
    int n,
    int k,
    bool add_resid,
    float res_mult,
    int lane,
    int row0,
    int total_warps)
{
    const int active_m = FIXED_M ? MAX_M : m;
    const i8* w_base = (const i8*)mat->data;
    const float* s_base = (const float*)mat->scales;
    const int gshift = (mat->kind == CLM_KIND_I8_G32) ? 5 : 7;
    const int groups = k >> gshift;
    const float* x_base = (const float*)x_ptr;
    float* y_base = (float*)y_ptr;
    const int stride2 = total_warps << 1;

    int row = row0;
    if (MAX_M <= 6) {
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
            const i8* w0 = w_base + (u64)row * (u64)k;
            const i8* w1 = w_base + (u64)r1 * (u64)k;
            const float* s0 = s_base + (u64)row * (u64)groups;
            const float* s1 = s_base + (u64)r1 * (u64)groups;
            for (int col = lane << 4; col < k; col += 512) {
                const int gi = col >> gshift;
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const float sc0 = ld_global_nc_f32(s0 + gi);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                const float sc1 = ld_global_nc_f32(s1 + gi);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv0.x, sc0, x_base, k, col,      m, acc0);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv0.y, sc0, x_base, k, col + 4,  m, acc0);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv0.z, sc0, x_base, k, col + 8,  m, acc0);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv0.w, sc0, x_base, k, col + 12, m, acc0);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv1.x, sc1, x_base, k, col,      m, acc1);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv1.y, sc1, x_base, k, col + 4,  m, acc1);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv1.z, sc1, x_base, k, col + 8,  m, acc1);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv1.w, sc1, x_base, k, col + 12, m, acc1);
            }
            float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float sa = warp_sum(acc0[b]);
                    const float sb = warp_sum(acc1[b]);
                    if (lane == b) { v0 = sa; v1 = sb; }
                }
            }
            if (lane < active_m) {
                float* p0 = y_base + (u64)lane * (u64)n + (u64)row;
                float* p1 = y_base + (u64)lane * (u64)n + (u64)r1;
                if (add_resid) {
                    *p0 = fma_rn(v0, res_mult, ld_global_f32(p0));
                    *p1 = fma_rn(v1, res_mult, ld_global_f32(p1));
                } else {
                    *p0 = v0;
                    *p1 = v1;
                }
            }
        }
    }

    for (; row < n; row += total_warps) {
        float acc[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
        const i8* wr = w_base + (u64)row * (u64)k;
        const float* sr = s_base + (u64)row * (u64)groups;
        for (int col = lane << 4; col < k; col += 512) {
            const u32x4 wv = ld_global_nc_u32x4(wr + col);
            const float sc = ld_global_nc_f32(sr + (col >> gshift));
            clm_accum_i8x4<MAX_M, FIXED_M>(wv.x, sc, x_base, k, col,      m, acc);
            clm_accum_i8x4<MAX_M, FIXED_M>(wv.y, sc, x_base, k, col + 4,  m, acc);
            clm_accum_i8x4<MAX_M, FIXED_M>(wv.z, sc, x_base, k, col + 8,  m, acc);
            clm_accum_i8x4<MAX_M, FIXED_M>(wv.w, sc, x_base, k, col + 12, m, acc);
        }
        float vm = 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const float s = warp_sum(acc[b]);
                if (lane == b) vm = s;
            }
        }
        if (lane < active_m) {
            float* p = y_base + (u64)lane * (u64)n + (u64)row;
            *p = add_resid ? fma_rn(vm, res_mult, ld_global_f32(p)) : vm;
        }
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void clm_mega_gemv(
    const ClmMat* mat,
    u64 x_ptr,
    u64 y_ptr,
    int m,
    int n,
    int k,
    bool add_resid,
    float res_mult,
    int lane,
    int row0,
    int total_warps)
{
    if (mat->kind >= CLM_KIND_I8_G32) {
        clm_mega_gemv_i8<MAX_M, FIXED_M>(mat, x_ptr, y_ptr, m, n, k, add_resid, res_mult, lane, row0, total_warps);
    } else {
        clm_mega_gemv_w16<MAX_M, FIXED_M>(mat->data, x_ptr, y_ptr, m, n, k, mat->kind == CLM_KIND_F16, add_resid, res_mult, lane, row0, total_warps);
    }
}

// Fused gate_up (2*ffn x d) + SiLU(gate) * up -> ffn_f32 (m x ffn) in registers!
template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void clm_mega_gate_up_silu_w16(
    u64 gate_up_w_ptr,
    u64 x_ptr,
    u64 ffn_ptr,
    int m,
    int ffn,
    int k,
    bool is_f16,
    int lane,
    int row0,
    int total_warps)
{
    const int active_m = FIXED_M ? MAX_M : m;
    const u16* w_base = (const u16*)gate_up_w_ptr;
    const float* x_base = (const float*)x_ptr;
    float* out_base = (float*)ffn_ptr;
    const float LOG2E = 1.4426950408889634f;

    if (MAX_M <= 6) {
        for (int r = row0; r < ffn; r += total_warps) {
            float acc_g[MAX_M], acc_u[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }
            const u16* wg = w_base + (u64)r * (u64)k;
            const u16* wu = w_base + (u64)(r + ffn) * (u64)k;
            for (int col = lane << 3; col < k; col += 256) {
                const u32x4 wvg = ld_global_nc_u32x4(wg + col);
                const u32x4 wvu = ld_global_nc_u32x4(wu + col);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                clm_unpack_w2(wvg.x, is_f16, a0, a1); clm_unpack_w2(wvg.y, is_f16, a2, a3);
                clm_unpack_w2(wvg.z, is_f16, a4, a5); clm_unpack_w2(wvg.w, is_f16, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        acc_g[b] = clm_dot_w8_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, x_base + (u64)b * (u64)k + col, acc_g[b]);
                    }
                }
                clm_unpack_w2(wvu.x, is_f16, a0, a1); clm_unpack_w2(wvu.y, is_f16, a2, a3);
                clm_unpack_w2(wvu.z, is_f16, a4, a5); clm_unpack_w2(wvu.w, is_f16, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        acc_u[b] = clm_dot_w8_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, x_base + (u64)b * (u64)k + col, acc_u[b]);
                    }
                }
            }
            float vg = 0.0f, vu = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float sg = warp_sum(acc_g[b]);
                    const float su = warp_sum(acc_u[b]);
                    if (lane == b) { vg = sg; vu = su; }
                }
            }
            if (lane < active_m) {
                const float silu_g = div_rn(vg, 1.0f + exp2f_fast(-vg * LOG2E));
                out_base[(u64)lane * (u64)ffn + (u64)r] = silu_g * vu;
            }
        }
    } else {
        // Two-pass gate then up reusing one acc[MAX_M] array: halves register pressure for m=18!
        for (int r = row0; r < ffn; r += total_warps) {
            float acc[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
            const u16* wg = w_base + (u64)r * (u64)k;
            for (int col = lane << 3; col < k; col += 256) {
                const u32x4 wvg = ld_global_nc_u32x4(wg + col);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                clm_unpack_w2(wvg.x, is_f16, a0, a1); clm_unpack_w2(wvg.y, is_f16, a2, a3);
                clm_unpack_w2(wvg.z, is_f16, a4, a5); clm_unpack_w2(wvg.w, is_f16, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        acc[b] = clm_dot_w8_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, x_base + (u64)b * (u64)k + col, acc[b]);
                    }
                }
            }
            float vg = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float sg = warp_sum(acc[b]);
                    if (lane == b) vg = sg;
                }
                acc[b] = 0.0f;
            }
            const u16* wu = w_base + (u64)(r + ffn) * (u64)k;
            for (int col = lane << 3; col < k; col += 256) {
                const u32x4 wvu = ld_global_nc_u32x4(wu + col);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                clm_unpack_w2(wvu.x, is_f16, a0, a1); clm_unpack_w2(wvu.y, is_f16, a2, a3);
                clm_unpack_w2(wvu.z, is_f16, a4, a5); clm_unpack_w2(wvu.w, is_f16, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        acc[b] = clm_dot_w8_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, x_base + (u64)b * (u64)k + col, acc[b]);
                    }
                }
            }
            float vu = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float su = warp_sum(acc[b]);
                    if (lane == b) vu = su;
                }
            }
            if (lane < active_m) {
                const float silu_g = div_rn(vg, 1.0f + exp2f_fast(-vg * LOG2E));
                out_base[(u64)lane * (u64)ffn + (u64)r] = silu_g * vu;
            }
        }
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void clm_mega_gate_up_silu_i8(
    const ClmMat* mat,
    u64 x_ptr,
    u64 ffn_ptr,
    int m,
    int ffn,
    int k,
    int lane,
    int row0,
    int total_warps)
{
    const int active_m = FIXED_M ? MAX_M : m;
    const i8* w_base = (const i8*)mat->data;
    const float* s_base = (const float*)mat->scales;
    const int gshift = (mat->kind == CLM_KIND_I8_G32) ? 5 : 7;
    const int groups = k >> gshift;
    const float* x_base = (const float*)x_ptr;
    float* out_base = (float*)ffn_ptr;
    const float LOG2E = 1.4426950408889634f;

    if (MAX_M <= 6) {
        for (int r = row0; r < ffn; r += total_warps) {
            float acc_g[MAX_M], acc_u[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }
            const i8* wg = w_base + (u64)r * (u64)k;
            const i8* wu = w_base + (u64)(r + ffn) * (u64)k;
            const float* sg = s_base + (u64)r * (u64)groups;
            const float* su = s_base + (u64)(r + ffn) * (u64)groups;
            for (int col = lane << 4; col < k; col += 512) {
                const int gi = col >> gshift;
                const u32x4 wvg = ld_global_nc_u32x4(wg + col);
                const float scg = ld_global_nc_f32(sg + gi);
                const u32x4 wvu = ld_global_nc_u32x4(wu + col);
                const float scu = ld_global_nc_f32(su + gi);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvg.x, scg, x_base, k, col,      m, acc_g);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvg.y, scg, x_base, k, col + 4,  m, acc_g);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvg.z, scg, x_base, k, col + 8,  m, acc_g);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvg.w, scg, x_base, k, col + 12, m, acc_g);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvu.x, scu, x_base, k, col,      m, acc_u);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvu.y, scu, x_base, k, col + 4,  m, acc_u);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvu.z, scu, x_base, k, col + 8,  m, acc_u);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvu.w, scu, x_base, k, col + 12, m, acc_u);
            }
            float vg = 0.0f, vu = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float ag = warp_sum(acc_g[b]);
                    const float au = warp_sum(acc_u[b]);
                    if (lane == b) { vg = ag; vu = au; }
                }
            }
            if (lane < active_m) {
                const float silu_g = div_rn(vg, 1.0f + exp2f_fast(-vg * LOG2E));
                out_base[(u64)lane * (u64)ffn + (u64)r] = silu_g * vu;
            }
        }
    } else {
        for (int r = row0; r < ffn; r += total_warps) {
            float acc[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
            const i8* wg = w_base + (u64)r * (u64)k;
            const float* sg = s_base + (u64)r * (u64)groups;
            for (int col = lane << 4; col < k; col += 512) {
                const u32x4 wvg = ld_global_nc_u32x4(wg + col);
                const float scg = ld_global_nc_f32(sg + (col >> gshift));
                clm_accum_i8x4<MAX_M, FIXED_M>(wvg.x, scg, x_base, k, col,      m, acc);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvg.y, scg, x_base, k, col + 4,  m, acc);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvg.z, scg, x_base, k, col + 8,  m, acc);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvg.w, scg, x_base, k, col + 12, m, acc);
            }
            float vg = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float ag = warp_sum(acc[b]);
                    if (lane == b) vg = ag;
                }
                acc[b] = 0.0f;
            }
            const i8* wu = w_base + (u64)(r + ffn) * (u64)k;
            const float* su = s_base + (u64)(r + ffn) * (u64)groups;
            for (int col = lane << 4; col < k; col += 512) {
                const u32x4 wvu = ld_global_nc_u32x4(wu + col);
                const float scu = ld_global_nc_f32(su + (col >> gshift));
                clm_accum_i8x4<MAX_M, FIXED_M>(wvu.x, scu, x_base, k, col,      m, acc);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvu.y, scu, x_base, k, col + 4,  m, acc);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvu.z, scu, x_base, k, col + 8,  m, acc);
                clm_accum_i8x4<MAX_M, FIXED_M>(wvu.w, scu, x_base, k, col + 12, m, acc);
            }
            float vu = 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float au = warp_sum(acc[b]);
                    if (lane == b) vu = au;
                }
            }
            if (lane < active_m) {
                const float silu_g = div_rn(vg, 1.0f + exp2f_fast(-vg * LOG2E));
                out_base[(u64)lane * (u64)ffn + (u64)r] = silu_g * vu;
            }
        }
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void clm_mega_gate_up_silu(
    const ClmMat* mat,
    u64 x_ptr,
    u64 ffn_ptr,
    int m,
    int ffn,
    int k,
    int lane,
    int row0,
    int total_warps)
{
    if (mat->kind >= CLM_KIND_I8_G32) {
        clm_mega_gate_up_silu_i8<MAX_M, FIXED_M>(mat, x_ptr, ffn_ptr, m, ffn, k, lane, row0, total_warps);
    } else {
        clm_mega_gate_up_silu_w16<MAX_M, FIXED_M>(mat->data, x_ptr, ffn_ptr, m, ffn, k, mat->kind == CLM_KIND_F16, lane, row0, total_warps);
    }
}

// Fused Q/K per-head RMSNorm + Split-Half RoPE + Head-Major KV Cache Write!
__device__ __noinline__ void clm_mega_qk_rope_kv(
    const ClmMegaArgs* args,
    const ClmLayerDesc* layer,
    int l,
    int m,
    int first_pos,
    int lane,
    int row0,
    int total_warps)
{
    const int heads = args->heads;
    const int kv_heads = args->kv_heads;
    const int hd = args->head_dim; // 64 or 128
    const int half = hd >> 1;
    const int qd = heads * hd;
    const int kv = kv_heads * hd;
    const int stride = qd + 2 * kv;
    const int heads_per_row = heads + 2 * kv_heads;
    const int total_jobs = m * heads_per_row;
    const float inv_hd = div_rn(1.0f, (float)hd);
    const bool do_qk = args->has_qk_norm != 0;
    const float eps = args->norm_eps;
    const float q_scale = args->q_scale;
    const float* cs_table = (const float*)args->cos_sin_f32;
    const u64 layer_kv_off = (u64)l * (u64)kv_heads * (u64)args->max_seq * (u64)hd;

    for (int job = row0; job < total_jobs; job += total_warps) {
        const int b = job / heads_per_row;
        const int hidx = job - b * heads_per_row;
        const int pos = first_pos + b;
        float* row_qkv = (float*)args->qkv_f32 + (u64)b * (u64)stride;

        if (hidx < heads) {
            // Query head: optional q_norm + split-half RoPE + optional q_scale
            float* qh = row_qkv + (u64)hidx * (u64)hd;
            const float* cs = cs_table + (u64)pos * (u64)hd;
            const float* qnw = (const float*)layer->q_norm_w;
            if (hd == 128) {
                float a0 = ld_global_f32(qh + lane);
                float b0 = ld_global_f32(qh + lane + 64);
                float a1 = ld_global_f32(qh + lane + 32);
                float b1 = ld_global_f32(qh + lane + 96);
                if (do_qk) {
                    const float ss = fma_rn(a0, a0, fma_rn(b0, b0, fma_rn(a1, a1, b1 * b1)));
                    const float inv = div_rn(1.0f, sqrtf_rn(warp_sum(ss) * inv_hd + eps));
                    a0 *= inv * ld_global_nc_f32(qnw + lane);
                    b0 *= inv * ld_global_nc_f32(qnw + lane + 64);
                    a1 *= inv * ld_global_nc_f32(qnw + lane + 32);
                    b1 *= inv * ld_global_nc_f32(qnw + lane + 96);
                }
                const float sin0 = ld_global_nc_f32(cs + (lane << 1));
                const float cos0 = ld_global_nc_f32(cs + (lane << 1) + 1);
                const float sin1 = ld_global_nc_f32(cs + ((lane + 32) << 1));
                const float cos1 = ld_global_nc_f32(cs + ((lane + 32) << 1) + 1);
                qh[lane]      = (a0 * cos0 - b0 * sin0) * q_scale;
                qh[lane + 64] = (b0 * cos0 + a0 * sin0) * q_scale;
                qh[lane + 32] = (a1 * cos1 - b1 * sin1) * q_scale;
                qh[lane + 96] = (b1 * cos1 + a1 * sin1) * q_scale;
            } else {
                float a0 = ld_global_f32(qh + lane);
                float b0 = ld_global_f32(qh + lane + half);
                if (do_qk) {
                    const float ss = fma_rn(a0, a0, b0 * b0);
                    const float inv = div_rn(1.0f, sqrtf_rn(warp_sum(ss) * inv_hd + eps));
                    a0 *= inv * ld_global_nc_f32(qnw + lane);
                    b0 *= inv * ld_global_nc_f32(qnw + lane + half);
                }
                const float sin0 = ld_global_nc_f32(cs + (lane << 1));
                const float cos0 = ld_global_nc_f32(cs + (lane << 1) + 1);
                qh[lane]        = (a0 * cos0 - b0 * sin0) * q_scale;
                qh[lane + half] = (b0 * cos0 + a0 * sin0) * q_scale;
            }
        } else if (hidx < heads + kv_heads) {
            // Key head: optional k_norm + split-half RoPE -> head-major k_cache[l, kh, pos, :]
            const int kh = hidx - heads;
            const float* src = row_qkv + (u64)qd + (u64)kh * (u64)hd;
            float* dst = (float*)args->k_cache + layer_kv_off + ((u64)kh * (u64)args->max_seq + (u64)pos) * (u64)hd;
            const float* cs = cs_table + (u64)pos * (u64)hd;
            const float* knw = (const float*)layer->k_norm_w;
            if (hd == 128) {
                float a0 = ld_global_f32(src + lane);
                float b0 = ld_global_f32(src + lane + 64);
                float a1 = ld_global_f32(src + lane + 32);
                float b1 = ld_global_f32(src + lane + 96);
                if (do_qk) {
                    const float ss = fma_rn(a0, a0, fma_rn(b0, b0, fma_rn(a1, a1, b1 * b1)));
                    const float inv = div_rn(1.0f, sqrtf_rn(warp_sum(ss) * inv_hd + eps));
                    a0 *= inv * ld_global_nc_f32(knw + lane);
                    b0 *= inv * ld_global_nc_f32(knw + lane + 64);
                    a1 *= inv * ld_global_nc_f32(knw + lane + 32);
                    b1 *= inv * ld_global_nc_f32(knw + lane + 96);
                }
                const float sin0 = ld_global_nc_f32(cs + (lane << 1));
                const float cos0 = ld_global_nc_f32(cs + (lane << 1) + 1);
                const float sin1 = ld_global_nc_f32(cs + ((lane + 32) << 1));
                const float cos1 = ld_global_nc_f32(cs + ((lane + 32) << 1) + 1);
                dst[lane]      = a0 * cos0 - b0 * sin0;
                dst[lane + 64] = b0 * cos0 + a0 * sin0;
                dst[lane + 32] = a1 * cos1 - b1 * sin1;
                dst[lane + 96] = b1 * cos1 + a1 * sin1;
            } else {
                float a0 = ld_global_f32(src + lane);
                float b0 = ld_global_f32(src + lane + half);
                if (do_qk) {
                    const float ss = fma_rn(a0, a0, b0 * b0);
                    const float inv = div_rn(1.0f, sqrtf_rn(warp_sum(ss) * inv_hd + eps));
                    a0 *= inv * ld_global_nc_f32(knw + lane);
                    b0 *= inv * ld_global_nc_f32(knw + lane + half);
                }
                const float sin0 = ld_global_nc_f32(cs + (lane << 1));
                const float cos0 = ld_global_nc_f32(cs + (lane << 1) + 1);
                dst[lane]        = a0 * cos0 - b0 * sin0;
                dst[lane + half] = b0 * cos0 + a0 * sin0;
            }
        } else {
            // Value head: coalesced f32x4 copy -> head-major v_cache[l, kh, pos, :]
            const int kh = hidx - heads - kv_heads;
            const float* src = row_qkv + (u64)(qd + kv) + (u64)kh * (u64)hd;
            float* dst = (float*)args->v_cache + layer_kv_off + ((u64)kh * (u64)args->max_seq + (u64)pos) * (u64)hd;
            if (hd == 128) {
                ((f32x4*)dst)[lane] = ld_global_f32x4(src + (lane << 2));
            } else {
                dst[lane] = ld_global_f32(src + lane);
                dst[lane + half] = ld_global_f32(src + lane + half);
            }
        }
    }
}

// Causal GQA FlashAttention (4 warps per (row, head) CTA, coalesced f32x4 loads for hd=128!)
__device__ __noinline__ void clm_mega_gqa_attn(
    const ClmMegaArgs* args,
    int l,
    int m,
    int first_pos,
    int bid,
    int G,
    int wid,
    int lane,
    float* sm_act)
{
    const int heads = args->heads;
    const int kv_heads = args->kv_heads;
    const int hd = args->head_dim;
    const int qd = heads * hd;
    const int kv = kv_heads * hd;
    const int stride = qd + 2 * kv;
    const int group = heads / kv_heads;
    const int total_jobs = m * heads;
    const float scale_log2 = div_rn(1.4426950408889634f, sqrtf_rn((float)hd));
    const u64 layer_kv_off = (u64)l * (u64)kv_heads * (u64)args->max_seq * (u64)hd;
    float* sm_m = sm_act;
    float* sm_l = sm_m + 4;
    float* sm_o = sm_l + 4; // [4][hd]

    for (int job = bid; job < total_jobs; job += G) {
        const int b = job / heads;
        const int h = job - b * heads;
        const int kh = h / group;
        const int seq_len = first_pos + b + 1;
        const float* q_ptr = (const float*)args->qkv_f32 + (u64)b * (u64)stride + (u64)h * (u64)hd;
        const float* k_base = (const float*)args->k_cache + layer_kv_off + (u64)kh * (u64)args->max_seq * (u64)hd;
        const float* v_base = (const float*)args->v_cache + layer_kv_off + (u64)kh * (u64)args->max_seq * (u64)hd;
        float* out_ptr = (float*)args->att_f32 + (u64)b * (u64)qd + (u64)h * (u64)hd;

        if (hd == 128) {
            f32x4 qv = ld_global_f32x4(q_ptr + (lane << 2));
            qv.x *= scale_log2; qv.y *= scale_log2; qv.z *= scale_log2; qv.w *= scale_log2;
            float m_i = 0.0f, l_i = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int t = wid; t < seq_len; t += 4) {
                const u64 off = (u64)t * 128u + (u64)(lane << 2);
                const f32x4 kv4 = ld_global_f32x4(k_base + off);
                const f32x4 vv4 = ld_global_f32x4(v_base + off);
                const float s = warp_sum(fma_rn(qv.x, kv4.x, fma_rn(qv.y, kv4.y, fma_rn(qv.z, kv4.z, qv.w * kv4.w))));
                if (l_i == 0.0f) {
                    m_i = s; l_i = 1.0f; o0 = vv4.x; o1 = vv4.y; o2 = vv4.z; o3 = vv4.w;
                } else {
                    const float mn = fmaxf_fast(m_i, s);
                    const float a = exp2f_fast(m_i - mn);
                    const float w = exp2f_fast(s - mn);
                    l_i = fma_rn(l_i, a, w);
                    o0 = fma_rn(o0, a, w * vv4.x);
                    o1 = fma_rn(o1, a, w * vv4.y);
                    o2 = fma_rn(o2, a, w * vv4.z);
                    o3 = fma_rn(o3, a, w * vv4.w);
                    m_i = mn;
                }
            }
            if (lane == 0) { sm_m[wid] = m_i; sm_l[wid] = l_i; }
            ((f32x4*)(sm_o + wid * 128))[lane] = {o0, o1, o2, o3};
            syncthreads();
            if (wid == 0) {
                float mt = 0.0f, lt = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float lw = sm_l[w];
                    if (lw > 0.0f) {
                        const float mw = sm_m[w];
                        const f32x4 vo = ((const f32x4*)(sm_o + w * 128))[lane];
                        if (lt == 0.0f) {
                            mt = mw; lt = lw; a0 = vo.x; a1 = vo.y; a2 = vo.z; a3 = vo.w;
                        } else {
                            const float mn = fmaxf_fast(mt, mw);
                            const float fa = exp2f_fast(mt - mn);
                            const float fb = exp2f_fast(mw - mn);
                            lt = fma_rn(lt, fa, lw * fb);
                            a0 = fma_rn(a0, fa, vo.x * fb);
                            a1 = fma_rn(a1, fa, vo.y * fb);
                            a2 = fma_rn(a2, fa, vo.z * fb);
                            a3 = fma_rn(a3, fa, vo.w * fb);
                            mt = mn;
                        }
                    }
                }
                const float inv_l = (lt > 0.0f) ? div_rn(1.0f, lt) : 0.0f;
                ((f32x4*)out_ptr)[lane] = {a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l};
            }
            syncthreads();
        } else {
            const int half = hd >> 1;
            const float q0 = ld_global_f32(q_ptr + lane) * scale_log2;
            const float q1 = ld_global_f32(q_ptr + lane + half) * scale_log2;
            float m_i = 0.0f, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;
            for (int t = wid; t < seq_len; t += 4) {
                const u64 off = (u64)t * (u64)hd;
                const float k0 = ld_global_f32(k_base + off + lane);
                const float k1 = ld_global_f32(k_base + off + lane + half);
                const float v0 = ld_global_f32(v_base + off + lane);
                const float v1 = ld_global_f32(v_base + off + lane + half);
                const float s = warp_sum(fma_rn(q0, k0, q1 * k1));
                if (l_i == 0.0f) {
                    m_i = s; l_i = 1.0f; o0 = v0; o1 = v1;
                } else {
                    const float mn = fmaxf_fast(m_i, s);
                    const float a = exp2f_fast(m_i - mn);
                    const float w = exp2f_fast(s - mn);
                    l_i = fma_rn(l_i, a, w);
                    o0 = fma_rn(o0, a, w * v0);
                    o1 = fma_rn(o1, a, w * v1);
                    m_i = mn;
                }
            }
            if (lane == 0) { sm_m[wid] = m_i; sm_l[wid] = l_i; }
            sm_o[wid * hd + lane] = o0;
            sm_o[wid * hd + lane + half] = o1;
            syncthreads();
            if (wid == 0) {
                float mt = 0.0f, lt = 0.0f, a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float lw = sm_l[w];
                    if (lw > 0.0f) {
                        const float mw = sm_m[w];
                        if (lt == 0.0f) {
                            mt = mw; lt = lw;
                            a0 = sm_o[w * hd + lane]; a1 = sm_o[w * hd + lane + half];
                        } else {
                            const float mn = fmaxf_fast(mt, mw);
                            const float fa = exp2f_fast(mt - mn);
                            const float fb = exp2f_fast(mw - mn);
                            lt = fma_rn(lt, fa, lw * fb);
                            a0 = fma_rn(a0, fa, sm_o[w * hd + lane] * fb);
                            a1 = fma_rn(a1, fa, sm_o[w * hd + lane + half] * fb);
                            mt = mn;
                        }
                    }
                }
                const float inv_l = (lt > 0.0f) ? div_rn(1.0f, lt) : 0.0f;
                out_ptr[lane] = a0 * inv_l;
                out_ptr[lane + half] = a1 * inv_l;
            }
            syncthreads();
        }
    }
}

// Fused 152K-vocab BF16/F16/I8 LM head + per-row Argmax (zero 10.9 MB logits writes!)
template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void clm_mega_lm_head_argmax_w16(
    const ClmMegaArgs* args,
    int num_rows,
    int bid,
    int G,
    int wid,
    int lane,
    int row0,
    int total_warps,
    float* sm_act)
{
    const int n = args->vocab;
    const int k = args->d;
    const bool is_f16 = args->head.kind == CLM_KIND_F16;
    const float inv_scale = args->logits_inv_scale;
    const u16* w_base = (const u16*)args->head.data;
    const float* x_base = (const float*)args->norm_f32;
    const float NEG_INF = bits_to_f32(0xFF800000u);
    const int active_m = FIXED_M ? MAX_M : num_rows;

    float best_v = NEG_INF;
    u32 best_id = 0xFFFFFFFFu;
    const int stride2 = total_warps << 1;

    int row = row0;
    if (MAX_M <= 6) {
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
            const u16* w0 = w_base + (u64)row * (u64)k;
            const u16* w1 = w_base + (u64)r1 * (u64)k;
            for (int col = lane << 3; col < k; col += 256) {
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                clm_unpack_w2(wv0.x, is_f16, a0, a1); clm_unpack_w2(wv0.y, is_f16, a2, a3);
                clm_unpack_w2(wv0.z, is_f16, a4, a5); clm_unpack_w2(wv0.w, is_f16, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < num_rows) {
                        acc0[b] = clm_dot_w8_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, x_base + (u64)b * (u64)k + col, acc0[b]);
                    }
                }
                clm_unpack_w2(wv1.x, is_f16, a0, a1); clm_unpack_w2(wv1.y, is_f16, a2, a3);
                clm_unpack_w2(wv1.z, is_f16, a4, a5); clm_unpack_w2(wv1.w, is_f16, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < num_rows) {
                        acc1[b] = clm_dot_w8_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, x_base + (u64)b * (u64)k + col, acc1[b]);
                    }
                }
            }
            float v0 = NEG_INF, v1 = NEG_INF;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < num_rows) {
                    const float sa = warp_sum(acc0[b]);
                    const float sb = warp_sum(acc1[b]);
                    if (lane == b) { v0 = sa * inv_scale; v1 = sb * inv_scale; }
                }
            }
            if (lane < active_m) {
                if (wd_topk_better(v0, (u32)row, best_v, best_id)) { best_v = v0; best_id = (u32)row; }
                if (wd_topk_better(v1, (u32)r1,  best_v, best_id)) { best_v = v1; best_id = (u32)r1;  }
            }
        }
    }

    for (; row < n; row += total_warps) {
        float acc[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
        const u16* wr = w_base + (u64)row * (u64)k;
        for (int col = lane << 3; col < k; col += 256) {
            const u32x4 wv = ld_global_nc_u32x4(wr + col);
            float a0, a1, a2, a3, a4, a5, a6, a7;
            clm_unpack_w2(wv.x, is_f16, a0, a1); clm_unpack_w2(wv.y, is_f16, a2, a3);
            clm_unpack_w2(wv.z, is_f16, a4, a5); clm_unpack_w2(wv.w, is_f16, a6, a7);
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < num_rows) {
                    acc[b] = clm_dot_w8_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, x_base + (u64)b * (u64)k + col, acc[b]);
                }
            }
        }
        float vm = NEG_INF;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < num_rows) {
                const float s = warp_sum(acc[b]);
                if (lane == b) vm = s * inv_scale;
            }
        }
        if (lane < active_m) {
            if (wd_topk_better(vm, (u32)row, best_v, best_id)) { best_v = vm; best_id = (u32)row; }
        }
    }

    float* sm_v = sm_act;
    u32* sm_i = (u32*)(sm_v + 4 * MAX_M);
    if (lane < active_m) {
        sm_v[wid * MAX_M + lane] = best_v;
        sm_i[wid * MAX_M + lane] = best_id;
    }
    syncthreads();
    ClmArgmaxRec* scratch = (ClmArgmaxRec*)args->argmax_scratch;
    if (wid == 0 && lane < active_m) {
        float fv = sm_v[lane];
        u32 fi = sm_i[lane];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float wv = sm_v[w * MAX_M + lane];
            const u32 wi = sm_i[w * MAX_M + lane];
            if (wd_topk_better(wv, wi, fv, fi)) { fv = wv; fi = wi; }
        }
        scratch[(u64)lane * (u64)G + (u64)bid] = {fv, fi};
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void clm_mega_lm_head_argmax_i8(
    const ClmMegaArgs* args,
    int num_rows,
    int bid,
    int G,
    int wid,
    int lane,
    int row0,
    int total_warps,
    float* sm_act)
{
    const int n = args->vocab;
    const int k = args->d;
    const float inv_scale = args->logits_inv_scale;
    const i8* w_base = (const i8*)args->head.data;
    const float* s_base = (const float*)args->head.scales;
    const int gshift = (args->head.kind == CLM_KIND_I8_G32) ? 5 : 7;
    const int groups = k >> gshift;
    const float* x_base = (const float*)args->norm_f32;
    const float NEG_INF = bits_to_f32(0xFF800000u);
    const int active_m = FIXED_M ? MAX_M : num_rows;

    float best_v = NEG_INF;
    u32 best_id = 0xFFFFFFFFu;
    const int stride2 = total_warps << 1;

    int row = row0;
    if (MAX_M <= 6) {
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
            const i8* w0 = w_base + (u64)row * (u64)k;
            const i8* w1 = w_base + (u64)r1 * (u64)k;
            const float* s0 = s_base + (u64)row * (u64)groups;
            const float* s1 = s_base + (u64)r1 * (u64)groups;
            for (int col = lane << 4; col < k; col += 512) {
                const int gi = col >> gshift;
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const float sc0 = ld_global_nc_f32(s0 + gi);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                const float sc1 = ld_global_nc_f32(s1 + gi);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv0.x, sc0, x_base, k, col,      num_rows, acc0);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv0.y, sc0, x_base, k, col + 4,  num_rows, acc0);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv0.z, sc0, x_base, k, col + 8,  num_rows, acc0);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv0.w, sc0, x_base, k, col + 12, num_rows, acc0);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv1.x, sc1, x_base, k, col,      num_rows, acc1);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv1.y, sc1, x_base, k, col + 4,  num_rows, acc1);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv1.z, sc1, x_base, k, col + 8,  num_rows, acc1);
                clm_accum_i8x4<MAX_M, FIXED_M>(wv1.w, sc1, x_base, k, col + 12, num_rows, acc1);
            }
            float v0 = NEG_INF, v1 = NEG_INF;
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < num_rows) {
                    const float sa = warp_sum(acc0[b]);
                    const float sb = warp_sum(acc1[b]);
                    if (lane == b) { v0 = sa * inv_scale; v1 = sb * inv_scale; }
                }
            }
            if (lane < active_m) {
                if (wd_topk_better(v0, (u32)row, best_v, best_id)) { best_v = v0; best_id = (u32)row; }
                if (wd_topk_better(v1, (u32)r1,  best_v, best_id)) { best_v = v1; best_id = (u32)r1;  }
            }
        }
    }

    for (; row < n; row += total_warps) {
        float acc[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
        const i8* wr = w_base + (u64)row * (u64)k;
        const float* sr = s_base + (u64)row * (u64)groups;
        for (int col = lane << 4; col < k; col += 512) {
            const u32x4 wv = ld_global_nc_u32x4(wr + col);
            const float sc = ld_global_nc_f32(sr + (col >> gshift));
            clm_accum_i8x4<MAX_M, FIXED_M>(wv.x, sc, x_base, k, col,      num_rows, acc);
            clm_accum_i8x4<MAX_M, FIXED_M>(wv.y, sc, x_base, k, col + 4,  num_rows, acc);
            clm_accum_i8x4<MAX_M, FIXED_M>(wv.z, sc, x_base, k, col + 8,  num_rows, acc);
            clm_accum_i8x4<MAX_M, FIXED_M>(wv.w, sc, x_base, k, col + 12, num_rows, acc);
        }
        float vm = NEG_INF;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < num_rows) {
                const float s = warp_sum(acc[b]);
                if (lane == b) vm = s * inv_scale;
            }
        }
        if (lane < active_m) {
            if (wd_topk_better(vm, (u32)row, best_v, best_id)) { best_v = vm; best_id = (u32)row; }
        }
    }

    float* sm_v = sm_act;
    u32* sm_i = (u32*)(sm_v + 4 * MAX_M);
    if (lane < active_m) {
        sm_v[wid * MAX_M + lane] = best_v;
        sm_i[wid * MAX_M + lane] = best_id;
    }
    syncthreads();
    ClmArgmaxRec* scratch = (ClmArgmaxRec*)args->argmax_scratch;
    if (wid == 0 && lane < active_m) {
        float fv = sm_v[lane];
        u32 fi = sm_i[lane];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float wv = sm_v[w * MAX_M + lane];
            const u32 wi = sm_i[w * MAX_M + lane];
            if (wd_topk_better(wv, wi, fv, fi)) { fv = wv; fi = wi; }
        }
        scratch[(u64)lane * (u64)G + (u64)bid] = {fv, fi};
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void clm_mega_lm_head_argmax(
    const ClmMegaArgs* args,
    int num_rows,
    int bid,
    int G,
    int wid,
    int lane,
    int row0,
    int total_warps,
    float* sm_act)
{
    if (args->head.kind >= CLM_KIND_I8_G32) {
        clm_mega_lm_head_argmax_i8<MAX_M, FIXED_M>(args, num_rows, bid, G, wid, lane, row0, total_warps, sm_act);
    } else {
        clm_mega_lm_head_argmax_w16<MAX_M, FIXED_M>(args, num_rows, bid, G, wid, lane, row0, total_warps, sm_act);
    }
}

__device__ __noinline__ void clm_mega_argmax_reduce(
    const ClmMegaArgs* args,
    int num_rows,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    float* sm_act)
{
    if (bid >= num_rows) return;
    const ClmArgmaxRec* recs = (const ClmArgmaxRec*)args->argmax_scratch + (u64)bid * (u64)G;
    const float NEG_INF = bits_to_f32(0xFF800000u);
    float bv = NEG_INF;
    u32 bi = 0xFFFFFFFFu;
    for (int g = tid; g < G; g += 128) {
        const float v = ld_global_f32(&recs[g].val);
        const u32 id = ld_global_u32(&recs[g].id);
        if (wd_topk_better(v, id, bv, bi)) { bv = v; bi = id; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov; u32 oi;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(ov) : "f"(bv), "r"(off));
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(oi) : "r"(bi), "r"(off));
        if (wd_topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    float* sm_v = sm_act;
    u32* sm_i = (u32*)(sm_v + 4);
    if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
    syncthreads();
    if (tid == 0) {
        float fv = sm_v[0]; u32 fi = sm_i[0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (wd_topk_better(sm_v[w], sm_i[w], fv, fi)) { fv = sm_v[w]; fi = sm_i[w]; }
        }
        ((u32*)args->out_tokens)[bid] = (fi == 0xFFFFFFFFu) ? 0u : fi;
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void clm_megakernel_impl(const ClmMegaArgs* args) {
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = bid_x();
    const int G = nctaid_x();
    const int total_warps = G << 2;
    const int row0 = (bid << 2) + wid;

    float* sm4 = (float*)mega_smem;
    float* sm_act = (float*)(mega_smem + 16);

    const u32* ctrl = (const u32*)args->control;
    const u32* tokens = ctrl;
    const u32 g_target = ld_global_u32(ctrl + 32);
    const int first_pos = (int)ld_global_u32(ctrl + 33);
    const int m = FIXED_M ? MAX_M : (int)ld_global_u32(ctrl + 34);
    const int mode = (int)ld_global_u32(ctrl + 35); // 0=hidden_only, 1=last_argmax, 2=all_argmax
    const int need_prefix_copy = (int)ld_global_u32(ctrl + 36);
    const int prefix_len = (int)ld_global_u32(ctrl + 37);
    const u32 argmax_target = ld_global_u32(ctrl + 38);
    u32* bars = (u32*)args->bars;

    const int n_layers = args->n_layers;
    const int d = args->d;
    const int ffn = args->ffn;
    const int heads = args->heads;
    const int kv_heads = args->kv_heads;
    const int hd = args->head_dim;
    const int qd = heads * hd;
    const int kv = kv_heads * hd;

    // ------------------------------------------------------------------------
    // Stage 0: Fused Embed Lookup + Optional Cached Prefix KV Copy -> BAR 0
    // ------------------------------------------------------------------------
    {
        const int total_ed = m * d;
        float* x_out = (float*)args->x_f32;
        const float emb_mult = args->emb_mult;
        const int ekind = args->embed.kind;
        if (ekind >= CLM_KIND_I8_G32) {
            const i8* embed_i8 = (const i8*)args->embed.data;
            const float* embed_sc = (const float*)args->embed.scales;
            const int gshift = (ekind == CLM_KIND_I8_G32) ? 5 : 7;
            const int groups = d >> gshift;
            for (int idx = bid * 128 + tid; idx < total_ed; idx += G * 128) {
                const int b = idx / d;
                const int c = idx - b * d;
                const u64 tok = (u64)ld_global_u32(tokens + b);
                const float e = (float)(i32)embed_i8[tok * (u64)d + (u64)c]
                              * ld_global_nc_f32(embed_sc + tok * (u64)groups + (u64)(c >> gshift));
                x_out[(u64)b * (u64)d + (u64)c] = e * emb_mult;
            }
        } else {
            const u16* embed = (const u16*)args->embed.data;
            const bool is_f16 = (ekind == CLM_KIND_F16);
            for (int idx = bid * 128 + tid; idx < total_ed; idx += G * 128) {
                const int b = idx / d;
                const int c = idx - b * d;
                const u64 tok = (u64)ld_global_u32(tokens + b);
                const u16 raw = embed[tok * (u64)d + (u64)c];
                const float e = is_f16 ? f16_bits_to_f32(raw) : bits_to_f32((u32)raw << 16);
                x_out[(u64)b * (u64)d + (u64)c] = e * emb_mult;
            }
        }

        if (need_prefix_copy && prefix_len > 0 && n_layers > 0) {
            // Head-major layout: [n_layers][kv_heads][max_seq][hd] -> copy [prefix_len][hd] per (l, kh)
            const int lkh_total = n_layers * kv_heads;
            const u64 head_stride_v4 = ((u64)args->max_seq * (u64)hd) >> 2;
            const u64 pref_stride_v4 = ((u64)prefix_len * (u64)hd) >> 2;
            const f32x4* pk = (const f32x4*)args->prefix_k;
            const f32x4* pv = (const f32x4*)args->prefix_v;
            f32x4* dk = (f32x4*)args->k_cache;
            f32x4* dv = (f32x4*)args->v_cache;
            const u64 total_v4 = (u64)lkh_total * pref_stride_v4;
            for (u64 idx = (u64)bid * 128u + (u64)tid; idx < total_v4; idx += (u64)G * 128u) {
                const u64 lkh = idx / pref_stride_v4;
                const u64 off = idx - lkh * pref_stride_v4;
                const u64 dst_i = lkh * head_stride_v4 + off;
                dk[dst_i] = ld_global_nc_f32x4(pk + idx);
                dv[dst_i] = ld_global_nc_f32x4(pv + idx);
            }
        }
    }

    const ClmLayerDesc* layers = (const ClmLayerDesc*)args->layers_ptr;
    const int bar_stride = 8;
    grid_barrier_arrive_wait(&bars[0], g_target);

    // ------------------------------------------------------------------------
    // Main Transformer Loop: ALL L layers (28 layers for S1-mini) in 1 kernel!
    // ------------------------------------------------------------------------
    for (int l = 0; l < n_layers; ++l) {
        const ClmLayerDesc* layer = layers + l;
        const int bar_base = 1 + l * bar_stride;

        // 1. RMSNorm(x) -> norm_f32
        clm_mega_rms_norm(args->x_f32, layer->norm_attn_w, 0u, args->norm_eps,
                          args->norm_f32, sm4, 0, m, d, bid, tid, wid, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 0) * WD_BAR_STRIDE_U32], g_target);

        // 2. QKV GEMV ((qd + 2*kv) x d) -> qkv_f32
        clm_mega_gemv<MAX_M, FIXED_M>(
            &layer->qkv, args->norm_f32, args->qkv_f32, m, qd + 2 * kv, d, false, 1.0f,
            lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 1) * WD_BAR_STRIDE_U32], g_target);

        // 3. Fused Q/K RMSNorm + Split-Half RoPE + Head-Major KV Write
        clm_mega_qk_rope_kv(args, layer, l, m, first_pos, lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 2) * WD_BAR_STRIDE_U32], g_target);

        // 4. Causal GQA FlashAttention (4 warps/head, coalesced f32x4!)
        clm_mega_gqa_attn(args, l, m, first_pos, bid, G, wid, lane, sm_act);
        grid_barrier_arrive_wait(&bars[(bar_base + 3) * WD_BAR_STRIDE_U32], g_target);

        // 5. O-proj GEMV + Fused Residual (x_f32 += res_mult * y)
        clm_mega_gemv<MAX_M, FIXED_M>(
            &layer->out, args->att_f32, args->x_f32, m, d, qd, true, args->res_mult,
            lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 4) * WD_BAR_STRIDE_U32], g_target);

        // 6. RMSNorm(x) (+ optional ffn_scale) -> norm_f32
        clm_mega_rms_norm(args->x_f32, layer->norm_mlp_w,
                          args->has_ffn_scales ? layer->ffn_scale : 0u, args->norm_eps,
                          args->norm_f32, sm4, 0, m, d, bid, tid, wid, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 5) * WD_BAR_STRIDE_U32], g_target);

        // 7. Fused Gate/Up + SiLU(gate)*up -> ffn_f32 (zero 2*ffn intermediate!)
        clm_mega_gate_up_silu<MAX_M, FIXED_M>(
            &layer->gate_up, args->norm_f32, args->ffn_f32, m, ffn, d,
            lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 6) * WD_BAR_STRIDE_U32], g_target);

        // 8. Down-proj GEMV + Fused Residual (x_f32 += res_mult * y)
        clm_mega_gemv<MAX_M, FIXED_M>(
            &layer->down, args->ffn_f32, args->x_f32, m, d, ffn, true, args->res_mult,
            lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 7) * WD_BAR_STRIDE_U32], g_target);
    }

    // ------------------------------------------------------------------------
    // Stage Final: Final RMSNorm + Fused 152K-vocab LM Head + On-GPU Argmax!
    // ------------------------------------------------------------------------
    const int lm_rows = (mode == 1) ? 1 : ((mode == 2) ? m : 0);
    const int lm_first = (mode == 1) ? (m - 1) : 0;
    if (lm_rows > 0) {
        clm_mega_rms_norm(args->x_f32, args->final_norm_w, 0u, args->norm_eps,
                          args->norm_f32, sm4, lm_first, lm_rows, d, bid, tid, wid, lane);
    }
    grid_barrier_arrive_wait(&bars[(1 + n_layers * bar_stride) * WD_BAR_STRIDE_U32], g_target);
    if (lm_rows > 0) {
        if (lm_rows == 1) {
            clm_mega_lm_head_argmax<1, true>(args, 1, bid, G, wid, lane, row0, total_warps, sm_act);
        } else {
            clm_mega_lm_head_argmax<MAX_M, FIXED_M>(args, lm_rows, bid, G, wid, lane, row0, total_warps, sm_act);
        }
        grid_barrier_arrive_wait(&bars[(2 + n_layers * bar_stride) * WD_BAR_STRIDE_U32], argmax_target);
        clm_mega_argmax_reduce(args, lm_rows, bid, G, tid, wid, lane, sm_act);
    }
}

extern "C" __global__ void clm_megakernel_m1(const ClmMegaArgs* args) {
    clm_megakernel_impl<1, true>(args);
}

extern "C" __global__ void clm_megakernel_m6(const ClmMegaArgs* args) {
    clm_megakernel_impl<6, false>(args);
}

extern "C" __global__ void clm_megakernel_m18(const ClmMegaArgs* args) {
    clm_megakernel_impl<18, false>(args);
}

// ============================================================================
// Tensor-Core Persistent Cooperative CausalLm Megakernel (m = 2..32)
//   - Warp-Split-K BM={16,32} x BN=8 x BK=32 using mma.sync.aligned.m16n8k16.f16
//   - ZERO syncthreads() inside K-loop (warp-private As/Bs in 6-10 KiB SMEM!)
//   - 100% SM saturation even at N=1024 (128 CTAs), 384 CTAs on gate_up, 512 on QKV
//   - Fused Gate/Up + SiLU sharing A in SMEM, fused 152K LM head + TC argmax!
// ============================================================================

__device__ __forceinline__ u32x4 clm_load_b8_f16(
    const ClmMat* mat,
    int row,
    int n,
    int k,
    int k_tile,
    int c,
    int gshift,
    int groups)
{
    if (row >= n) return {0u, 0u, 0u, 0u};
    const int col = k_tile + (c << 3);
    if (mat->kind >= CLM_KIND_I8_G32) {
        const i8* wp = (const i8*)mat->data + (u64)row * (u64)k + col;
        const float sc = ld_global_nc_f32((const float*)mat->scales + (u64)row * (u64)groups + (u64)(col >> gshift));
        const u32 w0 = ld_global_nc_u32(wp);
        const u32 w1 = ld_global_nc_u32(wp + 4);
        u32x4 out;
        out.x = pack_f16x2((float)(i32)(i8)(w0)       * sc, (float)(i32)(i8)(w0 >> 8)  * sc);
        out.y = pack_f16x2((float)(i32)(i8)(w0 >> 16) * sc, (float)(i32)(i8)(w0 >> 24) * sc);
        out.z = pack_f16x2((float)(i32)(i8)(w1)       * sc, (float)(i32)(i8)(w1 >> 8)  * sc);
        out.w = pack_f16x2((float)(i32)(i8)(w1 >> 16) * sc, (float)(i32)(i8)(w1 >> 24) * sc);
        return out;
    } else if (mat->kind == CLM_KIND_F16) {
        return ld_global_nc_u32x4((const u16*)mat->data + (u64)row * (u64)k + col);
    } else {
        const u32x4 bv = ld_global_nc_u32x4((const u16*)mat->data + (u64)row * (u64)k + col);
        u32x4 out;
        out.x = pack_f16x2(bits_to_f32(bv.x << 16), bits_to_f32(bv.x & 0xFFFF0000u));
        out.y = pack_f16x2(bits_to_f32(bv.y << 16), bits_to_f32(bv.y & 0xFFFF0000u));
        out.z = pack_f16x2(bits_to_f32(bv.z << 16), bits_to_f32(bv.z & 0xFFFF0000u));
        out.w = pack_f16x2(bits_to_f32(bv.w << 16), bits_to_f32(bv.w & 0xFFFF0000u));
        return out;
    }
}

__device__ __noinline__ void clm_mega_rms_norm_f16(
    u64 x_ptr,
    u64 w_ptr,
    u64 ffn_scale_ptr,
    float eps,
    u64 out_f16_ptr,
    float* sm4,
    int first_row,
    int num_rows,
    int d,
    int bid,
    int tid,
    int wid,
    int lane)
{
    if (bid >= num_rows) return;
    const int row_idx = first_row + bid;
    const float* row = (const float*)x_ptr + (u64)row_idx * (u64)d;
    const f32x4* w4 = (const f32x4*)w_ptr;
    const f32x4* fs4 = (const f32x4*)ffn_scale_ptr;
    u32x2* dst = (u32x2*)((u16*)out_f16_ptr + (u64)bid * (u64)d);
    const int d4 = d >> 2;
    const float inv_d = div_rn(1.0f, (float)d);

    f32x4 reg[4];
    float ss = 0.0f;
    int it = 0;
    for (int idx = tid; idx < d4; idx += 128, ++it) {
        const f32x4 v = ld_global_f32x4(row + (idx << 2));
        if (it < 4) reg[it] = v;
        ss = fma_rn(v.x, v.x, ss);
        ss = fma_rn(v.y, v.y, ss);
        ss = fma_rn(v.z, v.z, ss);
        ss = fma_rn(v.w, v.w, ss);
    }
    const float inv_rms = div_rn(1.0f, sqrtf_rn(block_sum_128_fast(ss, wid, lane, sm4) * inv_d + eps));

    it = 0;
    for (int idx = tid; idx < d4; idx += 128, ++it) {
        const f32x4 v = (it < 4) ? reg[it] : ld_global_f32x4(row + (idx << 2));
        const f32x4 wv = ld_global_nc_f32x4(w4 + idx);
        float y0 = v.x * (inv_rms * wv.x);
        float y1 = v.y * (inv_rms * wv.y);
        float y2 = v.z * (inv_rms * wv.z);
        float y3 = v.w * (inv_rms * wv.w);
        if (ffn_scale_ptr != 0u) {
            const f32x4 sv = ld_global_nc_f32x4(fs4 + idx);
            y0 *= sv.x; y1 *= sv.y; y2 *= sv.z; y3 *= sv.w;
        }
        dst[idx] = {pack_f16x2(y0, y1), pack_f16x2(y2, y3)};
    }
}

template <int M_TILES>
__device__ __forceinline__ void clm_warp_load_a_f16(
    u64 x_ptr,
    bool x_is_f16,
    int m,
    int k,
    int k_tile,
    int lane,
    u32x4* As_w)
{
    constexpr int TOTAL = M_TILES * 64;
    if (x_is_f16) {
        const u16* xh = (const u16*)x_ptr;
#pragma unroll
        for (int s = 0; s < (TOTAL / 32); ++s) {
            const int idx = lane + (s << 5);
            const int r = idx >> 2;
            const int c = idx & 3;
            u32x4 xv = {0u, 0u, 0u, 0u};
            if (r < m) {
                xv = ld_global_u32x4(xh + (u64)r * (u64)k + k_tile + (c << 3));
            }
            As_w[r * 4 + (c ^ ((r >> 1) & 3))] = xv;
        }
    } else {
        const float* xf = (const float*)x_ptr;
#pragma unroll
        for (int s = 0; s < (TOTAL / 32); ++s) {
            const int idx = lane + (s << 5);
            const int r = idx >> 2;
            const int c = idx & 3;
            u32x4 xv = {0u, 0u, 0u, 0u};
            if (r < m) {
                const float* xp = xf + (u64)r * (u64)k + k_tile + (c << 3);
                const f32x4 v0 = ld_global_f32x4(xp);
                const f32x4 v1 = ld_global_f32x4(xp + 4);
                xv.x = pack_f16x2(v0.x, v0.y);
                xv.y = pack_f16x2(v0.z, v0.w);
                xv.z = pack_f16x2(v1.x, v1.y);
                xv.w = pack_f16x2(v1.z, v1.w);
            }
            As_w[r * 4 + (c ^ ((r >> 1) & 3))] = xv;
        }
    }
}

template <int M_TILES>
__device__ __noinline__ void clm_mega_gemm_tc_splitk(
    const ClmMat* mat,
    u64 x_ptr,
    bool x_is_f16,
    u64 y_ptr,
    int m,
    int n,
    int k,
    bool add_resid,
    float res_mult,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    u32x4* sm_base)
{
    constexpr int BM = M_TILES * 16;
    float* y_base = (float*)y_ptr;
    const int gshift = (mat->kind == CLM_KIND_I8_G32) ? 5 : 7;
    const int groups = k >> gshift;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;

    // When n >= 2048 and k is multiple of 64, use BN=16 (2 warps in N sharing CTA As x 2 warps Split-K).
    if (n >= 2048 && (k & 63) == 0) {
        const int n_tiles = (n + 15) >> 4;
        const int wk = wid >> 1; // 0..1 (K-split)
        const int wn = wid & 1;  // 0..1 (N-half: 8 cols each)
        // 2 K-splits share As[2][BM][4 u32x4], private Bs[4][8][4 u32x4]
        u32x4* As_k = sm_base + wk * (BM * 4);
        u32x4* Bs_w = sm_base + (2 * BM * 4) + wid * 32;
        float* R_sm = (float*)sm_base; // [2 K-splits][BM][16] floats = 2048*M_TILES B
        const int pair_tid = (wn << 5) + lane; // 0..63 within K-split pair

        for (int tile = bid; tile < n_tiles; tile += G) {
            const int col_base = (tile << 4) + (wn << 3);
            float acc[M_TILES][4];
#pragma unroll
            for (int im = 0; im < M_TILES; ++im) {
                acc[im][0] = 0.0f; acc[im][1] = 0.0f; acc[im][2] = 0.0f; acc[im][3] = 0.0f;
            }

            for (int k_tile = wk << 5; k_tile < k; k_tile += 64) {
                // Both warps of K-split cooperatively load As_k[BM, 32] (64 or 128 vec4 -> 1 or 2/thread!)
                if (x_is_f16) {
                    const u16* xh = (const u16*)x_ptr;
#pragma unroll
                    for (int s = 0; s < M_TILES; ++s) {
                        const int idx = pair_tid + (s << 6);
                        const int r = idx >> 2;
                        const int c = idx & 3;
                        u32x4 xv = {0u, 0u, 0u, 0u};
                        if (r < m) xv = ld_global_u32x4(xh + (u64)r * (u64)k + k_tile + (c << 3));
                        As_k[r * 4 + (c ^ ((r >> 1) & 3))] = xv;
                    }
                } else {
                    const float* xf = (const float*)x_ptr;
#pragma unroll
                    for (int s = 0; s < M_TILES; ++s) {
                        const int idx = pair_tid + (s << 6);
                        const int r = idx >> 2;
                        const int c = idx & 3;
                        u32x4 xv = {0u, 0u, 0u, 0u};
                        if (r < m) {
                            const float* xp = xf + (u64)r * (u64)k + k_tile + (c << 3);
                            const f32x4 v0 = ld_global_f32x4(xp);
                            const f32x4 v1 = ld_global_f32x4(xp + 4);
                            xv.x = pack_f16x2(v0.x, v0.y); xv.y = pack_f16x2(v0.z, v0.w);
                            xv.z = pack_f16x2(v1.x, v1.y); xv.w = pack_f16x2(v1.z, v1.w);
                        }
                        As_k[r * 4 + (c ^ ((r >> 1) & 3))] = xv;
                    }
                }
                {
                    const int r = lane >> 2;
                    const int c = lane & 3;
                    Bs_w[r * 4 + (c ^ ((r >> 1) & 3))] = clm_load_b8_f16(
                        mat, col_base + r, n, k, k_tile, c, gshift, groups);
                }
                syncthreads();
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c_base = ks << 1;
                    const int br = lane & 7;
                    const int bc = c_base + ((lane >> 3) & 1);
                    u32 b0, b1;
                    ldmatrix_x2(smem_u32(&Bs_w[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
#pragma unroll
                    for (int im = 0; im < M_TILES; ++im) {
                        const int ar = im * 16 + (lane & 15);
                        const int ac = c_base + (lane >> 4);
                        u32 a0, a1, a2, a3;
                        ldmatrix_x4(smem_u32(&As_k[ar * 4 + (ac ^ ((ar >> 1) & 3))]), a0, a1, a2, a3);
                        mma_m16n8k16_f16(acc[im][0], acc[im][1], acc[im][2], acc[im][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                syncthreads();
            }

            syncthreads();
            float* rk = R_sm + wk * (BM * 16);
#pragma unroll
            for (int im = 0; im < M_TILES; ++im) {
                const int r0 = im * 16 + group_id;
                const int r1 = r0 + 8;
                const int c0 = (wn << 3) + (tid4 << 1);
                rk[r0 * 16 + c0]     = acc[im][0];
                rk[r0 * 16 + c0 + 1] = acc[im][1];
                rk[r1 * 16 + c0]     = acc[im][2];
                rk[r1 * 16 + c0 + 1] = acc[im][3];
            }
            syncthreads();

            const int total_out = m * 16;
            const int tile_col = tile << 4;
            for (int idx = tid; idx < total_out; idx += 128) {
                const int r = idx >> 4;
                const int c = idx & 15;
                const int gc = tile_col + c;
                if (gc < n) {
                    const int off = r * 16 + c;
                    const float sum = R_sm[off] + R_sm[BM * 16 + off];
                    float* p = y_base + (u64)r * (u64)n + (u64)gc;
                    *p = add_resid ? fma_rn(sum, res_mult, ld_global_f32(p)) : sum;
                }
            }
            syncthreads();
        }
        return;
    }

    const int n_tiles = (n + 7) >> 3;
    u32x4* As_w = sm_base + wid * (BM * 4);
    u32x4* Bs_w = sm_base + (4 * BM * 4) + wid * 32;
    float* R_sm = (float*)sm_base;

    for (int tile = bid; tile < n_tiles; tile += G) {
        const int col_base = tile << 3;
        float acc[M_TILES][4];
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            acc[im][0] = 0.0f; acc[im][1] = 0.0f; acc[im][2] = 0.0f; acc[im][3] = 0.0f;
        }

        for (int k_tile = wid << 5; k_tile < k; k_tile += 128) {
            clm_warp_load_a_f16<M_TILES>(x_ptr, x_is_f16, m, k, k_tile, lane, As_w);
            {
                const int r = lane >> 2;
                const int c = lane & 3;
                Bs_w[r * 4 + (c ^ ((r >> 1) & 3))] = clm_load_b8_f16(
                    mat, col_base + r, n, k, k_tile, c, gshift, groups);
            }
            syncwarp();
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_base = ks << 1;
                const int br = lane & 7;
                const int bc = c_base + ((lane >> 3) & 1);
                u32 b0, b1;
                ldmatrix_x2(smem_u32(&Bs_w[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
#pragma unroll
                for (int im = 0; im < M_TILES; ++im) {
                    const int ar = im * 16 + (lane & 15);
                    const int ac = c_base + (lane >> 4);
                    u32 a0, a1, a2, a3;
                    ldmatrix_x4(smem_u32(&As_w[ar * 4 + (ac ^ ((ar >> 1) & 3))]), a0, a1, a2, a3);
                    mma_m16n8k16_f16(acc[im][0], acc[im][1], acc[im][2], acc[im][3], a0, a1, a2, a3, b0, b1);
                }
            }
            syncwarp();
        }

        syncthreads();
        float* rw = R_sm + wid * (BM * 8);
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const int r0 = im * 16 + group_id;
            const int r1 = r0 + 8;
            const int c0 = tid4 << 1;
            rw[r0 * 8 + c0]     = acc[im][0];
            rw[r0 * 8 + c0 + 1] = acc[im][1];
            rw[r1 * 8 + c0]     = acc[im][2];
            rw[r1 * 8 + c0 + 1] = acc[im][3];
        }
        syncthreads();

        const int total_out = m * 8;
        for (int idx = tid; idx < total_out; idx += 128) {
            const int r = idx >> 3;
            const int c = idx & 7;
            const int gc = col_base + c;
            if (gc < n) {
                const int off = r * 8 + c;
                const float sum = (R_sm[off] + R_sm[BM * 8 + off])
                                + (R_sm[2 * BM * 8 + off] + R_sm[3 * BM * 8 + off]);
                float* p = y_base + (u64)r * (u64)n + (u64)gc;
                *p = add_resid ? fma_rn(sum, res_mult, ld_global_f32(p)) : sum;
            }
        }
        syncthreads();
    }
}

template <int M_TILES>
__device__ __noinline__ void clm_mega_gate_up_silu_tc(
    const ClmMat* mat,
    u64 x_f16_ptr,
    u64 ffn_ptr,
    int m,
    int ffn,
    int k,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    u32x4* sm_base)
{
    constexpr int BM = M_TILES * 16;
    const u16* xh = (const u16*)x_f16_ptr;
    float* out_base = (float*)ffn_ptr;
    const int gshift = (mat->kind == CLM_KIND_I8_G32) ? 5 : 7;
    const int groups = k >> gshift;
    const int n_tiles = (ffn + 15) >> 4; // 16 gate + 16 up cols per CTA (2x2 warps)!
    const int total_rows = ffn << 1;
    const float LOG2E = 1.4426950408889634f;

    const int wk = wid >> 1; // 0..1 (K-split)
    const int wn = wid & 1;  // 0..1 (8 cols each)
    const int pair_tid = (wn << 5) + lane;
    u32x4* As_k = sm_base + wk * (BM * 4);
    u32x4* Bs_w = sm_base + (2 * BM * 4) + wid * 32;
    float* Rg_sm = (float*)sm_base;         // [2][BM][16] floats
    float* Ru_sm = Rg_sm + (2 * BM * 16);   // [2][BM][16] floats (total 4096*M_TILES B!)

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;

    for (int tile = bid; tile < n_tiles; tile += G) {
        const int col_base = (tile << 4) + (wn << 3);
        float g_acc[M_TILES][4];
        float u_acc[M_TILES][4];
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            g_acc[im][0] = 0.0f; g_acc[im][1] = 0.0f; g_acc[im][2] = 0.0f; g_acc[im][3] = 0.0f;
            u_acc[im][0] = 0.0f; u_acc[im][1] = 0.0f; u_acc[im][2] = 0.0f; u_acc[im][3] = 0.0f;
        }

        for (int k_tile = wk << 5; k_tile < k; k_tile += 64) {
#pragma unroll
            for (int s = 0; s < M_TILES; ++s) {
                const int idx = pair_tid + (s << 6);
                const int r = idx >> 2;
                const int c = idx & 3;
                u32x4 xv = {0u, 0u, 0u, 0u};
                if (r < m) xv = ld_global_u32x4(xh + (u64)r * (u64)k + k_tile + (c << 3));
                As_k[r * 4 + (c ^ ((r >> 1) & 3))] = xv;
            }
            const int br_l = lane >> 2;
            const int bc_l = lane & 3;
            const int b_swiz = br_l * 4 + (bc_l ^ ((br_l >> 1) & 3));
            Bs_w[b_swiz] = clm_load_b8_f16(mat, col_base + br_l, total_rows, k, k_tile, bc_l, gshift, groups);
            syncthreads();

            u32 a_frag[M_TILES][2][4];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_base = ks << 1;
                const int br = lane & 7;
                const int bc = c_base + ((lane >> 3) & 1);
                u32 b0, b1;
                ldmatrix_x2(smem_u32(&Bs_w[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
#pragma unroll
                for (int im = 0; im < M_TILES; ++im) {
                    const int ar = im * 16 + (lane & 15);
                    const int ac = c_base + (lane >> 4);
                    ldmatrix_x4(smem_u32(&As_k[ar * 4 + (ac ^ ((ar >> 1) & 3))]),
                                a_frag[im][ks][0], a_frag[im][ks][1], a_frag[im][ks][2], a_frag[im][ks][3]);
                    mma_m16n8k16_f16(
                        g_acc[im][0], g_acc[im][1], g_acc[im][2], g_acc[im][3],
                        a_frag[im][ks][0], a_frag[im][ks][1], a_frag[im][ks][2], a_frag[im][ks][3],
                        b0, b1);
                }
            }
            syncwarp();
            Bs_w[b_swiz] = clm_load_b8_f16(mat, ffn + col_base + br_l, total_rows, k, k_tile, bc_l, gshift, groups);
            syncwarp();
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_base = ks << 1;
                const int br = lane & 7;
                const int bc = c_base + ((lane >> 3) & 1);
                u32 b0, b1;
                ldmatrix_x2(smem_u32(&Bs_w[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
#pragma unroll
                for (int im = 0; im < M_TILES; ++im) {
                    mma_m16n8k16_f16(
                        u_acc[im][0], u_acc[im][1], u_acc[im][2], u_acc[im][3],
                        a_frag[im][ks][0], a_frag[im][ks][1], a_frag[im][ks][2], a_frag[im][ks][3],
                        b0, b1);
                }
            }
            syncthreads();
        }

        syncthreads();
        float* rg = Rg_sm + wk * (BM * 16);
        float* ru = Ru_sm + wk * (BM * 16);
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const int r0 = im * 16 + group_id;
            const int r1 = r0 + 8;
            const int c0 = (wn << 3) + (tid4 << 1);
            rg[r0 * 16 + c0]     = g_acc[im][0];
            rg[r0 * 16 + c0 + 1] = g_acc[im][1];
            rg[r1 * 16 + c0]     = g_acc[im][2];
            rg[r1 * 16 + c0 + 1] = g_acc[im][3];
            ru[r0 * 16 + c0]     = u_acc[im][0];
            ru[r0 * 16 + c0 + 1] = u_acc[im][1];
            ru[r1 * 16 + c0]     = u_acc[im][2];
            ru[r1 * 16 + c0 + 1] = u_acc[im][3];
        }
        syncthreads();

        const int total_out = m * 16;
        const int tile_col = tile << 4;
        for (int idx = tid; idx < total_out; idx += 128) {
            const int r = idx >> 4;
            const int c = idx & 15;
            const int gc = tile_col + c;
            if (gc < ffn) {
                const int off = r * 16 + c;
                const float vg = Rg_sm[off] + Rg_sm[BM * 16 + off];
                const float vu = Ru_sm[off] + Ru_sm[BM * 16 + off];
                const float silu_g = div_rn(vg, 1.0f + exp2f_fast(-vg * LOG2E));
                out_base[(u64)r * (u64)ffn + (u64)gc] = silu_g * vu;
            }
        }
        syncthreads();
    }
}

// Fused 152K-vocab Tensor Core LM head + per-row Argmax (64 vocab rows per CTA per step!)
template <int M_TILES>
__device__ __noinline__ void clm_mega_lm_head_argmax_tc(
    const ClmMegaArgs* args,
    int num_rows,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    u32x4* sm_base)
{
    constexpr int BM = M_TILES * 16;
    const int n = args->vocab;
    const int k = args->d;
    const float inv_scale = args->logits_inv_scale;
    const u16* x_base = (const u16*)args->norm_f32;
    const ClmMat* mat = &args->head;
    const int gshift = (mat->kind == CLM_KIND_I8_G32) ? 5 : 7;
    const int groups = k >> gshift;
    const float NEG_INF = bits_to_f32(0xFF800000u);

    // Shared As[BM][4 u32x4] (shared by all 4 warps!) + Bs[4][16][4 u32x4] (2 N-tiles per warp!)
    u32x4* As = sm_base;                  // BM * 4 u32x4 (1024 or 2048 B)
    u32x4* Bs_w = sm_base + (BM * 4) + wid * 64; // 16 rows x 4 u32x4 per warp (4096 B total)

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;

    float best_v[M_TILES * 2];
    u32 best_i[M_TILES * 2];
#pragma unroll
    for (int i = 0; i < M_TILES * 2; ++i) {
        best_v[i] = NEG_INF;
        best_i[i] = 0xFFFFFFFFu;
    }

    const int cta_tiles = (n + 63) >> 6; // 64 vocab rows per CTA
    for (int tile = bid; tile < cta_tiles; tile += G) {
        const int col_base = (tile << 6) + (wid << 4); // 16 vocab rows for this warp
        float acc[M_TILES][2][4];
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
#pragma unroll
            for (int in = 0; in < 2; ++in) {
                acc[im][in][0] = 0.0f; acc[im][in][1] = 0.0f;
                acc[im][in][2] = 0.0f; acc[im][in][3] = 0.0f;
            }
        }

        for (int k_tile = 0; k_tile < k; k_tile += 32) {
            // Cooperative CTA load of As[BM, 32] directly from norm_f16 (0 conversion!)
            constexpr int A_VEC4 = BM * 4;
            for (int idx = tid; idx < A_VEC4; idx += 128) {
                const int r = idx >> 2;
                const int c = idx & 3;
                u32x4 xv = {0u, 0u, 0u, 0u};
                if (r < num_rows) {
                    xv = ld_global_u32x4(x_base + (u64)r * (u64)k + k_tile + (c << 3));
                }
                As[r * 4 + (c ^ ((r >> 1) & 3))] = xv;
            }
            // Each warp loads its 16 rows x 32 cols of B (64 vec4 = 2 per lane!)
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = lane + (step << 5);
                const int r = idx >> 2;
                const int c = idx & 3;
                Bs_w[r * 4 + (c ^ ((r >> 1) & 3))] = clm_load_b8_f16(
                    mat, col_base + r, n, k, k_tile, c, gshift, groups);
            }
            syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_base = ks << 1;
                u32 a_frag[M_TILES][4];
#pragma unroll
                for (int im = 0; im < M_TILES; ++im) {
                    const int ar = im * 16 + (lane & 15);
                    const int ac = c_base + (lane >> 4);
                    ldmatrix_x4(smem_u32(&As[ar * 4 + (ac ^ ((ar >> 1) & 3))]),
                                a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3]);
                }
#pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int br = (in << 3) + (lane & 7);
                    const int bc = c_base + ((lane >> 3) & 1);
                    u32 b0, b1;
                    ldmatrix_x2(smem_u32(&Bs_w[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
#pragma unroll
                    for (int im = 0; im < M_TILES; ++im) {
                        mma_m16n8k16_f16(
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                            b0, b1);
                    }
                }
            }
            syncthreads();
        }

#pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int c0 = col_base + (in << 3) + (tid4 << 1);
            const int c1 = c0 + 1;
#pragma unroll
            for (int im = 0; im < M_TILES; ++im) {
                if (c0 < n) {
                    const float v0 = acc[im][in][0] * inv_scale;
                    const float v2 = acc[im][in][2] * inv_scale;
                    if (wd_topk_better(v0, (u32)c0, best_v[im * 2],     best_i[im * 2]))     { best_v[im * 2]     = v0; best_i[im * 2]     = (u32)c0; }
                    if (wd_topk_better(v2, (u32)c0, best_v[im * 2 + 1], best_i[im * 2 + 1])) { best_v[im * 2 + 1] = v2; best_i[im * 2 + 1] = (u32)c0; }
                }
                if (c1 < n) {
                    const float v1 = acc[im][in][1] * inv_scale;
                    const float v3 = acc[im][in][3] * inv_scale;
                    if (wd_topk_better(v1, (u32)c1, best_v[im * 2],     best_i[im * 2]))     { best_v[im * 2]     = v1; best_i[im * 2]     = (u32)c1; }
                    if (wd_topk_better(v3, (u32)c1, best_v[im * 2 + 1], best_i[im * 2 + 1])) { best_v[im * 2 + 1] = v3; best_i[im * 2 + 1] = (u32)c1; }
                }
            }
        }
    }

    // Reduce across the 4 tid4 lanes per row (group_id and group_id+8), then across 4 warps
    float* sm_v = (float*)sm_base;
    u32* sm_i = (u32*)(sm_v + 4 * BM);
#pragma unroll
    for (int i = 0; i < M_TILES * 2; ++i) {
        float bv = best_v[i];
        u32 bi = best_i[i];
#pragma unroll
        for (int off = 2; off >= 1; off >>= 1) {
            float ov; u32 oi;
            asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(ov) : "f"(bv), "r"(off));
            asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(oi) : "r"(bi), "r"(off));
            if (wd_topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (tid4 == 0) {
            const int row = (i >> 1) * 16 + (i & 1) * 8 + group_id;
            sm_v[wid * BM + row] = bv;
            sm_i[wid * BM + row] = bi;
        }
    }
    syncthreads();
    ClmArgmaxRec* scratch = (ClmArgmaxRec*)args->argmax_scratch;
    if (wid == 0 && lane < num_rows) {
        float fv = sm_v[lane];
        u32 fi = sm_i[lane];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float wv = sm_v[w * BM + lane];
            const u32 wi = sm_i[w * BM + lane];
            if (wd_topk_better(wv, wi, fv, fi)) { fv = wv; fi = wi; }
        }
        scratch[(u64)lane * (u64)G + (u64)bid] = {fv, fi};
    }
}

template <int M_TILES>
__device__ __forceinline__ void clm_megakernel_tc_impl(const ClmMegaArgs* args) {
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = bid_x();
    const int G = nctaid_x();
    const int total_warps = G << 2;
    const int row0 = (bid << 2) + wid;

    float* sm4 = (float*)mega_smem;
    u32x4* sm_tc = (u32x4*)(mega_smem + 16);
    float* sm_act = (float*)(mega_smem + 16);

    const u32* ctrl = (const u32*)args->control;
    const u32* tokens = ctrl;
    const u32 g_target = ld_global_u32(ctrl + 32);
    const int first_pos = (int)ld_global_u32(ctrl + 33);
    const int m = (int)ld_global_u32(ctrl + 34);
    const int mode = (int)ld_global_u32(ctrl + 35);
    const int need_prefix_copy = (int)ld_global_u32(ctrl + 36);
    const int prefix_len = (int)ld_global_u32(ctrl + 37);
    const u32 argmax_target = ld_global_u32(ctrl + 38);
    u32* bars = (u32*)args->bars;

    const int n_layers = args->n_layers;
    const int d = args->d;
    const int ffn = args->ffn;
    const int heads = args->heads;
    const int kv_heads = args->kv_heads;
    const int hd = args->head_dim;
    const int qd = heads * hd;
    const int kv = kv_heads * hd;

    // Stage 0: Fused Embed Lookup + Optional Cached Prefix KV Copy -> BAR 0
    {
        const int total_ed = m * d;
        float* x_out = (float*)args->x_f32;
        const float emb_mult = args->emb_mult;
        const int ekind = args->embed.kind;
        if (ekind >= CLM_KIND_I8_G32) {
            const i8* embed_i8 = (const i8*)args->embed.data;
            const float* embed_sc = (const float*)args->embed.scales;
            const int gshift = (ekind == CLM_KIND_I8_G32) ? 5 : 7;
            const int groups = d >> gshift;
            for (int idx = bid * 128 + tid; idx < total_ed; idx += G * 128) {
                const int b = idx / d;
                const int c = idx - b * d;
                const u64 tok = (u64)ld_global_u32(tokens + b);
                const float e = (float)(i32)embed_i8[tok * (u64)d + (u64)c]
                              * ld_global_nc_f32(embed_sc + tok * (u64)groups + (u64)(c >> gshift));
                x_out[(u64)b * (u64)d + (u64)c] = e * emb_mult;
            }
        } else {
            const u16* embed = (const u16*)args->embed.data;
            const bool is_f16 = (ekind == CLM_KIND_F16);
            for (int idx = bid * 128 + tid; idx < total_ed; idx += G * 128) {
                const int b = idx / d;
                const int c = idx - b * d;
                const u64 tok = (u64)ld_global_u32(tokens + b);
                const u16 raw = embed[tok * (u64)d + (u64)c];
                const float e = is_f16 ? f16_bits_to_f32(raw) : bits_to_f32((u32)raw << 16);
                x_out[(u64)b * (u64)d + (u64)c] = e * emb_mult;
            }
        }

        if (need_prefix_copy && prefix_len > 0 && n_layers > 0) {
            const int lkh_total = n_layers * kv_heads;
            const u64 head_stride_v4 = ((u64)args->max_seq * (u64)hd) >> 2;
            const u64 pref_stride_v4 = ((u64)prefix_len * (u64)hd) >> 2;
            const f32x4* pk = (const f32x4*)args->prefix_k;
            const f32x4* pv = (const f32x4*)args->prefix_v;
            f32x4* dk = (f32x4*)args->k_cache;
            f32x4* dv = (f32x4*)args->v_cache;
            const u64 total_v4 = (u64)lkh_total * pref_stride_v4;
            for (u64 idx = (u64)bid * 128u + (u64)tid; idx < total_v4; idx += (u64)G * 128u) {
                const u64 lkh = idx / pref_stride_v4;
                const u64 off = idx - lkh * pref_stride_v4;
                const u64 dst_i = lkh * head_stride_v4 + off;
                dk[dst_i] = ld_global_nc_f32x4(pk + idx);
                dv[dst_i] = ld_global_nc_f32x4(pv + idx);
            }
        }
    }

    const ClmLayerDesc* layers = (const ClmLayerDesc*)args->layers_ptr;
    const int bar_stride = 8;
    grid_barrier_arrive_wait(&bars[0], g_target);

    for (int l = 0; l < n_layers; ++l) {
        const ClmLayerDesc* layer = layers + l;
        const int bar_base = 1 + l * bar_stride;

        clm_mega_rms_norm_f16(args->x_f32, layer->norm_attn_w, 0u, args->norm_eps,
                              args->norm_f32, sm4, 0, m, d, bid, tid, wid, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 0) * WD_BAR_STRIDE_U32], g_target);

        clm_mega_gemm_tc_splitk<M_TILES>(
            &layer->qkv, args->norm_f32, true, args->qkv_f32, m, qd + 2 * kv, d, false, 1.0f,
            bid, G, tid, wid, lane, sm_tc);
        grid_barrier_arrive_wait(&bars[(bar_base + 1) * WD_BAR_STRIDE_U32], g_target);

        clm_mega_qk_rope_kv(args, layer, l, m, first_pos, lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 2) * WD_BAR_STRIDE_U32], g_target);

        clm_mega_gqa_attn(args, l, m, first_pos, bid, G, wid, lane, sm_act);
        grid_barrier_arrive_wait(&bars[(bar_base + 3) * WD_BAR_STRIDE_U32], g_target);

        clm_mega_gemm_tc_splitk<M_TILES>(
            &layer->out, args->att_f32, false, args->x_f32, m, d, qd, true, args->res_mult,
            bid, G, tid, wid, lane, sm_tc);
        grid_barrier_arrive_wait(&bars[(bar_base + 4) * WD_BAR_STRIDE_U32], g_target);

        clm_mega_rms_norm_f16(args->x_f32, layer->norm_mlp_w,
                              args->has_ffn_scales ? layer->ffn_scale : 0u, args->norm_eps,
                              args->norm_f32, sm4, 0, m, d, bid, tid, wid, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 5) * WD_BAR_STRIDE_U32], g_target);

        clm_mega_gate_up_silu_tc<M_TILES>(
            &layer->gate_up, args->norm_f32, args->ffn_f32, m, ffn, d,
            bid, G, tid, wid, lane, sm_tc);
        grid_barrier_arrive_wait(&bars[(bar_base + 6) * WD_BAR_STRIDE_U32], g_target);

        clm_mega_gemm_tc_splitk<M_TILES>(
            &layer->down, args->ffn_f32, false, args->x_f32, m, d, ffn, true, args->res_mult,
            bid, G, tid, wid, lane, sm_tc);
        grid_barrier_arrive_wait(&bars[(bar_base + 7) * WD_BAR_STRIDE_U32], g_target);
    }

    const int lm_rows = (mode == 1) ? 1 : ((mode == 2) ? m : 0);
    const int lm_first = (mode == 1) ? (m - 1) : 0;
    if (lm_rows > 0) {
        if (lm_rows == 1) {
            clm_mega_rms_norm(args->x_f32, args->final_norm_w, 0u, args->norm_eps,
                              args->norm_f32, sm4, lm_first, 1, d, bid, tid, wid, lane);
        } else {
            clm_mega_rms_norm_f16(args->x_f32, args->final_norm_w, 0u, args->norm_eps,
                                  args->norm_f32, sm4, lm_first, lm_rows, d, bid, tid, wid, lane);
        }
    }
    grid_barrier_arrive_wait(&bars[(1 + n_layers * bar_stride) * WD_BAR_STRIDE_U32], g_target);
    if (lm_rows > 0) {
        if (lm_rows == 1) {
            clm_mega_lm_head_argmax<1, true>(args, 1, bid, G, wid, lane, row0, total_warps, sm_act);
        } else {
            clm_mega_lm_head_argmax_tc<M_TILES>(args, lm_rows, bid, G, tid, wid, lane, sm_tc);
        }
        grid_barrier_arrive_wait(&bars[(2 + n_layers * bar_stride) * WD_BAR_STRIDE_U32], argmax_target);
        clm_mega_argmax_reduce(args, lm_rows, bid, G, tid, wid, lane, sm_act);
    }
}

extern "C" __global__ void clm_megakernel_tc16(const ClmMegaArgs* args) {
    clm_megakernel_tc_impl<1>(args);
}

extern "C" __global__ void clm_megakernel_tc32(const ClmMegaArgs* args) {
    clm_megakernel_tc_impl<2>(args);
}

// ============================================================================
// Persistent Cooperative Megakernel for FastConformer (Parakeet Redux & TDT 0.6B v3)
//   - Fuses ALL 24 layers (456 kernels -> 1 persistent cooperative launch!)
//   - Adaptive cp.async.cg double-buffered 16x32 / 32x64 sequential-group INT8 TC MMA
//   - Fused BQ=16 Relative-Position FlashAttention + Direct Register-to-i8 Quantization
//     (exploiting head_dim == 128 == quant_group -> zero ctx GMEM round-trip!)
//   - Exact logical-256 LayerNorm + Fused final_ln -> next layer ln_quant_i8 (-23 barriers!)
// ============================================================================

#define FC_MAT_TERNARY   0
#define FC_MAT_INT8_G128 1

struct FcMat {
    u64 data;
    u64 scales;
    u64 bias;
    i32 kind;
    i32 has_bias;
};

struct FcLayerDesc {
    u64 norm_w[5];
    u64 norm_b[5];
    FcMat mats[8]; // ff1_up, ff1_down, qkv, o, pw1, pw2, ff2_up, ff2_down
    u64 rel_pos;
    u64 bias_u;
    u64 bias_v;
    u64 dw;
    u64 bn_scale;
    u64 bn_shift;
};

struct FcMegaArgs {
    u64 layers_ptr;
    u64 stream_a;
    u64 stream_b;
    u64 branch;
    u64 hidden;
    u64 qkv;
    u64 wide;
    u64 gated;
    u64 xq;
    u64 xs;
    u64 lengths;
    u64 control; // [0]: g_target, [1]: reach
    u64 bars;
    float input_scale;
    float ff_w1;
    float conv_w1;
    float norm_eps;
    i32 n_layers;
    i32 d;
    i32 f;
    i32 heads;
    i32 kernel;
    i32 _pad;
};

// Exact logical-256 sum across 8 logical warps using 4 physical warps (2 passes).
__device__ __forceinline__ float fc_block_sum_logical256(
    float val_p0, float val_p1, int wid, int lane, float* sm8)
{
    const float w0 = warp_sum(val_p0);
    const float w1 = warp_sum(val_p1);
    if (lane == 0) {
        sm8[wid] = w0;
        sm8[wid + 4] = w1;
    }
    syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sm8[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) sm8[0] = s;
    }
    syncthreads();
    const float total = sm8[0];
    syncthreads();
    return total;
}

// Exact logical-256 LayerNorm + g=128 i8 quantization (optional residual_scale addition).
template <bool HAS_RES>
__device__ __noinline__ void fc_mega_ln_quant_i8(
    u64 x_ptr,
    u64 branch_ptr,
    float res_scale,
    u64 w_ptr,
    u64 b_ptr,
    u64 yq_ptr,
    u64 ys_ptr,
    int rows,
    int d,
    float eps,
    int bid,
    int G,
    int wid,
    int lane,
    float* sm8)
{
    float* x_mut = (float*)x_ptr;
    const float* branch = (const float*)branch_ptr;
    const float* w = (const float*)w_ptr;
    const float* b = (const float*)b_ptr;
    i8* yq = (i8*)yq_ptr;
    float* ys = (float*)ys_ptr;
    const int groups = d >> 7; // 8 for d=1024

    for (int row = bid; row < rows; row += G) {
        const u64 base = (u64)row * (u64)d;
        // Up to 2 logical passes (lwid = wid, wid + 4) x up to 2 outer iterations (d <= 2048).
        float c0[4], c1[4];
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int g = wid; g < groups; g += 8) {
            const int col = (g << 7) + (lane << 2);
            f32x4 xv = ld_global_f32x4(x_mut + base + col);
            if (HAS_RES) {
                const f32x4 bv = ld_global_f32x4(branch + base + col);
                xv.x += res_scale * bv.x;
                xv.y += res_scale * bv.y;
                xv.z += res_scale * bv.z;
                xv.w += res_scale * bv.w;
                *(f32x4*)(x_mut + base + col) = xv;
            }
            if (g == wid) { c0[0] = xv.x; c0[1] = xv.y; c0[2] = xv.z; c0[3] = xv.w; }
            sum0 += (xv.x + xv.y) + (xv.z + xv.w);
        }
        for (int g = wid + 4; g < groups; g += 8) {
            const int col = (g << 7) + (lane << 2);
            f32x4 xv = ld_global_f32x4(x_mut + base + col);
            if (HAS_RES) {
                const f32x4 bv = ld_global_f32x4(branch + base + col);
                xv.x += res_scale * bv.x;
                xv.y += res_scale * bv.y;
                xv.z += res_scale * bv.z;
                xv.w += res_scale * bv.w;
                *(f32x4*)(x_mut + base + col) = xv;
            }
            if (g == wid + 4) { c1[0] = xv.x; c1[1] = xv.y; c1[2] = xv.z; c1[3] = xv.w; }
            sum1 += (xv.x + xv.y) + (xv.z + xv.w);
        }
        const float mean = div_rn(fc_block_sum_logical256(sum0, sum1, wid, lane, sm8), (float)d);

        float var0 = 0.0f, var1 = 0.0f;
        for (int g = wid; g < groups; g += 8) {
            const f32x4 xv = (g == wid)
                ? f32x4{c0[0], c0[1], c0[2], c0[3]}
                : ld_global_f32x4(x_mut + base + (g << 7) + (lane << 2));
            const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
            var0 = add_rn(var0, add_rn(fma_rn(d1, d1, mul_rn(d0, d0)), fma_rn(d3, d3, mul_rn(d2, d2))));
        }
        for (int g = wid + 4; g < groups; g += 8) {
            const f32x4 xv = (g == wid + 4)
                ? f32x4{c1[0], c1[1], c1[2], c1[3]}
                : ld_global_f32x4(x_mut + base + (g << 7) + (lane << 2));
            const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
            var1 = add_rn(var1, add_rn(fma_rn(d1, d1, mul_rn(d0, d0)), fma_rn(d3, d3, mul_rn(d2, d2))));
        }
        const float inv_std = div_rn(1.0f, sqrtf_rn(div_rn(fc_block_sum_logical256(var0, var1, wid, lane, sm8), (float)d) + eps));

        for (int pass = 0; pass < 2; ++pass) {
            const int g0 = wid + (pass << 2);
            for (int g = g0; g < groups; g += 8) {
                const int col = (g << 7) + (lane << 2);
                const f32x4 xv = (g == g0)
                    ? ((pass == 0) ? f32x4{c0[0], c0[1], c0[2], c0[3]} : f32x4{c1[0], c1[1], c1[2], c1[3]})
                    : ld_global_f32x4(x_mut + base + col);
                const f32x4 wv = ld_global_nc_f32x4(w + col);
                const f32x4 bv = ld_global_nc_f32x4(b + col);
                const float y0 = (xv.x - mean) * inv_std * wv.x + bv.x;
                const float y1 = (xv.y - mean) * inv_std * wv.y + bv.y;
                const float y2 = (xv.z - mean) * inv_std * wv.z + bv.z;
                const float y3 = (xv.w - mean) * inv_std * wv.w + bv.w;
                const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
                const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
                const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
                const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
                const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
                const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
                const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
                const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
                const i8 q0 = quant_scalar(y0, scale, inv, use_inv);
                const i8 q1 = quant_scalar(y1, scale, inv, use_inv);
                const i8 q2 = quant_scalar(y2, scale, inv, use_inv);
                const i8 q3 = quant_scalar(y3, scale, inv, use_inv);
                *(u32*)(yq + base + col) =
                    ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
                if (lane == 0) ys[(u64)row * (u64)groups + (u64)g] = scale;
            }
        }
    }
}

// Exact stride-256 residual_scale_ln_f32 (norms[4]), optionally fused with next layer's
// logical-256 ln_quant_i8 (norms[0]) inside the same CTA (-23 grid barriers!).
__device__ __noinline__ void fc_mega_final_ln_and_next_quant(
    u64 x_ptr,
    u64 branch_ptr,
    float res_scale,
    u64 w4_ptr,
    u64 b4_ptr,
    u64 next_stream_ptr,
    bool fuse_next,
    u64 next_w0_ptr,
    u64 next_b0_ptr,
    u64 yq_ptr,
    u64 ys_ptr,
    int rows,
    int d,
    float eps,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    float* sm8)
{
    float* x_mut = (float*)x_ptr;
    const float* branch = (const float*)branch_ptr;
    const float* w4 = (const float*)w4_ptr;
    const float* b4 = (const float*)b4_ptr;
    float* y_out = (float*)next_stream_ptr;
    const float* nw0 = (const float*)next_w0_ptr;
    const float* nb0 = (const float*)next_b0_ptr;
    i8* yq = (i8*)yq_ptr;
    float* ys = (float*)ys_ptr;
    const int groups = d >> 7;

    for (int row = bid; row < rows; row += G) {
        const u64 base = (u64)row * (u64)d;
        // Emulate exact stride-256 threads tid and tid + 128 independently.
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int i = tid; i < d; i += 256) {
            const float v = ld_global_f32(x_mut + base + i) + res_scale * ld_global_f32(branch + base + i);
            x_mut[base + i] = v;
            sum0 += v;
        }
        for (int i = tid + 128; i < d; i += 256) {
            const float v = ld_global_f32(x_mut + base + i) + res_scale * ld_global_f32(branch + base + i);
            x_mut[base + i] = v;
            sum1 += v;
        }
        const float mean = div_rn(fc_block_sum_logical256(sum0, sum1, wid, lane, sm8), (float)d);

        float var0 = 0.0f, var1 = 0.0f;
        for (int i = tid; i < d; i += 256) {
            const float diff = ld_global_f32(x_mut + base + i) - mean;
            var0 += diff * diff;
        }
        for (int i = tid + 128; i < d; i += 256) {
            const float diff = ld_global_f32(x_mut + base + i) - mean;
            var1 += diff * diff;
        }
        const float inv = div_rn(1.0f, sqrtf_rn(div_rn(fc_block_sum_logical256(var0, var1, wid, lane, sm8), (float)d) + eps));

        for (int i = tid; i < d; i += 256) {
            y_out[base + i] = (ld_global_f32(x_mut + base + i) - mean) * inv * ld_global_nc_f32(w4 + i) + ld_global_nc_f32(b4 + i);
        }
        for (int i = tid + 128; i < d; i += 256) {
            y_out[base + i] = (ld_global_f32(x_mut + base + i) - mean) * inv * ld_global_nc_f32(w4 + i) + ld_global_nc_f32(b4 + i);
        }

        if (fuse_next) {
            syncthreads();
            // Immediately run next layer's logical-256 ln_quant_i8 on y_out[row] in L1!
            float c0[4], c1[4];
            float ns0 = 0.0f, ns1 = 0.0f;
            for (int g = wid; g < groups; g += 8) {
                const int col = (g << 7) + (lane << 2);
                const f32x4 xv = ld_global_f32x4(y_out + base + col);
                if (g == wid) { c0[0] = xv.x; c0[1] = xv.y; c0[2] = xv.z; c0[3] = xv.w; }
                ns0 += (xv.x + xv.y) + (xv.z + xv.w);
            }
            for (int g = wid + 4; g < groups; g += 8) {
                const int col = (g << 7) + (lane << 2);
                const f32x4 xv = ld_global_f32x4(y_out + base + col);
                if (g == wid + 4) { c1[0] = xv.x; c1[1] = xv.y; c1[2] = xv.z; c1[3] = xv.w; }
                ns1 += (xv.x + xv.y) + (xv.z + xv.w);
            }
            const float nmean = div_rn(fc_block_sum_logical256(ns0, ns1, wid, lane, sm8), (float)d);

            float nv0 = 0.0f, nv1 = 0.0f;
            for (int g = wid; g < groups; g += 8) {
                const f32x4 xv = (g == wid)
                    ? f32x4{c0[0], c0[1], c0[2], c0[3]}
                    : ld_global_f32x4(y_out + base + (g << 7) + (lane << 2));
                const float d0 = xv.x - nmean, d1 = xv.y - nmean, d2 = xv.z - nmean, d3 = xv.w - nmean;
                nv0 = add_rn(nv0, add_rn(fma_rn(d1, d1, mul_rn(d0, d0)), fma_rn(d3, d3, mul_rn(d2, d2))));
            }
            for (int g = wid + 4; g < groups; g += 8) {
                const f32x4 xv = (g == wid + 4)
                    ? f32x4{c1[0], c1[1], c1[2], c1[3]}
                    : ld_global_f32x4(y_out + base + (g << 7) + (lane << 2));
                const float d0 = xv.x - nmean, d1 = xv.y - nmean, d2 = xv.z - nmean, d3 = xv.w - nmean;
                nv1 = add_rn(nv1, add_rn(fma_rn(d1, d1, mul_rn(d0, d0)), fma_rn(d3, d3, mul_rn(d2, d2))));
            }
            const float ninv_std = div_rn(1.0f, sqrtf_rn(div_rn(fc_block_sum_logical256(nv0, nv1, wid, lane, sm8), (float)d) + eps));

            for (int pass = 0; pass < 2; ++pass) {
                const int g0 = wid + (pass << 2);
                for (int g = g0; g < groups; g += 8) {
                    const int col = (g << 7) + (lane << 2);
                    const f32x4 xv = (g == g0)
                        ? ((pass == 0) ? f32x4{c0[0], c0[1], c0[2], c0[3]} : f32x4{c1[0], c1[1], c1[2], c1[3]})
                        : ld_global_f32x4(y_out + base + col);
                    const f32x4 wv = ld_global_nc_f32x4(nw0 + col);
                    const f32x4 bv = ld_global_nc_f32x4(nb0 + col);
                    const float y0 = (xv.x - nmean) * ninv_std * wv.x + bv.x;
                    const float y1 = (xv.y - nmean) * ninv_std * wv.y + bv.y;
                    const float y2 = (xv.z - nmean) * ninv_std * wv.z + bv.z;
                    const float y3 = (xv.w - nmean) * ninv_std * wv.w + bv.w;
                    const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
                    const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
                    const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
                    const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
                    const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
                    const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
                    const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
                    const float qinv = use_inv ? div_rn(1.0f, scale) : 1.0f;
                    const i8 q0 = quant_scalar(y0, scale, qinv, use_inv);
                    const i8 q1 = quant_scalar(y1, scale, qinv, use_inv);
                    const i8 q2 = quant_scalar(y2, scale, qinv, use_inv);
                    const i8 q3 = quant_scalar(y3, scale, qinv, use_inv);
                    *(u32*)(yq + base + col) =
                        ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
                    if (lane == 0) ys[(u64)row * (u64)groups + (u64)g] = scale;
                }
            }
        }
    }
}

// Adaptive double-buffered sequential-group Tensor Core GEMM (g=128, Ternary 2-bit & INT8):
// - Picks 16x32 (1x4 warps, 4x more CTAs!) when 32x64 tiles < G, else 32x64 (2x2 warps).
// - Uses 2-stage cp.async.cg double-buffering on A and B (raw 2-bit codes for Ternary,
//   unpacked in parallel by all 128 threads from SMEM -> zero DRAM latency stall!).
template <bool IS_TERNARY>
__device__ __noinline__ void fc_mega_gemm_16x32_g128(
    const FcMat* mat,
    u64 xq_ptr,
    u64 xs_ptr,
    u64 y_ptr,
    int m,
    int n,
    int k,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    u32x4* sm_base)
{
    const i8* xq = (const i8*)xq_ptr;
    const float* xs = (const float*)xs_ptr;
    const float* ws = (const float*)mat->scales;
    const float* bias = (const float*)mat->bias;
    const bool has_bias = mat->has_bias != 0;
    const u32* w_u32 = (const u32*)mat->data;
    float* y = (float*)y_ptr;

    const int groups = k >> 7;
    const int k_subtiles = groups << 1;
    const int words_per_row = IS_TERNARY ? (k >> 4) : (k >> 2);
    const int m_tiles = (m + 15) >> 4;
    const int n_tiles = (n + 31) >> 5;
    const int total_tiles = m_tiles * n_tiles;

    // INT8:    As[2][64 u32x4] (2 KiB) + Bs[2][128 u32x4] (4 KiB) = 6 KiB
    // Ternary: As[2][64 u32x4] (2 KiB) + Cs[2][32 u32x4] (1 KiB) + Bs[128 u32x4] (2 KiB) = 5 KiB
    u32x4* As = sm_base;
    u32x4* Bs = sm_base + 128;
    u32x4* Cs = sm_base + 256; // used only when IS_TERNARY

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;

    auto issue_stage = [&](int stage, int st_idx, int row_base, int col_base) {
        const int k_tile = st_idx << 6;
        u32x4* As_s = As + stage * 64;
        if (tid < 64) {
            const int r = tid >> 2;
            const int c = tid & 3;
            const int swiz = c ^ ((r >> 1) & 3);
            const int gr = row_base + r;
            const int gk = k_tile + (c << 4);
            if (gr < m) {
                cp_async_ca_16(smem_u32(&As_s[r * 4 + swiz]), xq + (u64)gr * (u64)k + gk);
            } else {
                As_s[r * 4 + swiz] = {0u, 0u, 0u, 0u};
            }
        }
        if (!IS_TERNARY) {
            u32x4* Bs_s = Bs + stage * 128;
            const int r = tid >> 2;
            const int c = tid & 3;
            const int swiz = c ^ ((r >> 1) & 3);
            const int gn = col_base + r;
            const int gk = k_tile + (c << 4);
            if (gn < n) {
                cp_async_cg_16(smem_u32(&Bs_s[r * 4 + swiz]), w_u32 + (u64)gn * (u64)words_per_row + (gk >> 2));
            } else {
                Bs_s[r * 4 + swiz] = {0u, 0u, 0u, 0u};
            }
        } else if (tid >= 64 && tid < 96) {
            // 32 rows x 4 words (16 B each) -> 32 threads issue 16B cp.async.cg into Cs!
            const int r = tid - 64;
            const int gn = col_base + r;
            u32x4* Cs_s = Cs + stage * 32;
            if (gn < n) {
                cp_async_cg_16(smem_u32(&Cs_s[r]), w_u32 + (u64)gn * (u64)words_per_row + (k_tile >> 4));
            } else {
                Cs_s[r] = {0x55555555u, 0x55555555u, 0x55555555u, 0x55555555u};
            }
        }
        cp_async_commit();
    };

    for (int tile = bid; tile < total_tiles; tile += G) {
        const int mt = tile / n_tiles;
        const int nt = tile - mt * n_tiles;
        const int row_base = mt << 4;
        const int col_base = nt << 5;
        const int gr_row0 = row_base + group_id;
        const int gc_col0 = col_base + (wid << 3) + (tid4 << 1);

        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

        issue_stage(0, 0, row_base, col_base);
        for (int g = 0; g < groups; ++g) {
            i32 i0 = 0, i1 = 0, i2 = 0, i3 = 0;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int st = (g << 1) + sub;
                const int cur = st & 1;
                const int nxt = st + 1;
                if (nxt < k_subtiles) {
                    issue_stage(nxt & 1, nxt, row_base, col_base);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                syncthreads();

                const u32x4* As_c = As + cur * 64;
                const u32x4* Bs_c;
                if (IS_TERNARY) {
                    // ALL 128 threads unpack 1 u32 word (4 bytes = 16 i8s = 1 u32x4) from Cs_c -> Bs!
                    const u32* cs_words = (const u32*)(Cs + cur * 32);
                    const int r = tid >> 2;
                    const int c = tid & 3;
                    const u32 w0 = cs_words[tid];
                    Bs[r * 4 + (c ^ ((r >> 1) & 3))] = {
                        unpack_tern4(w0 & 0xffu), unpack_tern4((w0 >> 8) & 0xffu),
                        unpack_tern4((w0 >> 16) & 0xffu), unpack_tern4((w0 >> 24) & 0xffu),
                    };
                    syncthreads();
                    Bs_c = Bs;
                } else {
                    Bs_c = Bs + cur * 128;
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c_base = ks << 1;
                    const int ar = lane & 15;
                    const int ac = c_base + (lane >> 4);
                    u32 a0, a1, a2, a3;
                    ldmatrix_x4(smem_u32(&As_c[ar * 4 + (ac ^ ((ar >> 1) & 3))]), a0, a1, a2, a3);
                    const int br = (wid << 3) + (lane & 7);
                    const int bc = c_base + ((lane >> 3) & 1);
                    u32 b0, b1;
                    ldmatrix_x2(smem_u32(&Bs_c[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
                    mma_m16n8k32_s8(i0, i1, i2, i3, a0, a1, a2, a3, b0, b1);
                }
                syncthreads();
            }
            const float as0 = (gr_row0 < m) ? ld_global_f32(xs + (u64)gr_row0 * (u64)groups + g) : 0.0f;
            const float as1 = (gr_row0 + 8 < m) ? ld_global_f32(xs + (u64)(gr_row0 + 8) * (u64)groups + g) : 0.0f;
            const int c0 = gc_col0;
            const int c1 = c0 + 1;
            const float ws0 = (c0 < n) ? ld_global_nc_f32(ws + (u64)c0 * (u64)groups + g) : 0.0f;
            const float ws1 = (c1 < n) ? ld_global_nc_f32(ws + (u64)c1 * (u64)groups + g) : 0.0f;
            f0 += (float)i0 * (as0 * ws0);
            f1 += (float)i1 * (as0 * ws1);
            f2 += (float)i2 * (as1 * ws0);
            f3 += (float)i3 * (as1 * ws1);
        }

        const int r0 = gr_row0;
        const int r1 = gr_row0 + 8;
        const int c0 = gc_col0;
        const int c1 = c0 + 1;
        const float b0 = (has_bias && c0 < n) ? ld_global_nc_f32(bias + c0) : 0.0f;
        const float b1 = (has_bias && c1 < n) ? ld_global_nc_f32(bias + c1) : 0.0f;
        if (r0 < m) {
            if (c0 < n) y[(u64)r0 * (u64)n + c0] = f0 + b0;
            if (c1 < n) y[(u64)r0 * (u64)n + c1] = f1 + b1;
        }
        if (r1 < m) {
            if (c0 < n) y[(u64)r1 * (u64)n + c0] = f2 + b0;
            if (c1 < n) y[(u64)r1 * (u64)n + c1] = f3 + b1;
        }
    }
}

template <bool IS_TERNARY>
__device__ __noinline__ void fc_mega_gemm_32x64_g128(
    const FcMat* mat,
    u64 xq_ptr,
    u64 xs_ptr,
    u64 y_ptr,
    int m,
    int n,
    int k,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    u32x4* sm_base)
{
    const i8* xq = (const i8*)xq_ptr;
    const float* xs = (const float*)xs_ptr;
    const float* ws = (const float*)mat->scales;
    const float* bias = (const float*)mat->bias;
    const bool has_bias = mat->has_bias != 0;
    const u32* w_u32 = (const u32*)mat->data;
    float* y = (float*)y_ptr;

    const int groups = k >> 7;
    const int k_subtiles = groups << 1;
    const int words_per_row = IS_TERNARY ? (k >> 4) : (k >> 2);
    const int m_tiles = (m + 31) >> 5;
    const int n_tiles = (n + 63) >> 6;
    const int total_tiles = m_tiles * n_tiles;

    // INT8:    As[2][128 u32x4] (4 KiB) + Bs[2][256 u32x4] (8 KiB) = 12 KiB
    // Ternary: As[2][128 u32x4] (4 KiB) + Bs[256 u32x4] (4 KiB) + Cs[2][64 u32x4] (2 KiB) = 10 KiB
    u32x4* As = sm_base;
    u32x4* Bs = sm_base + 256;
    u32x4* Cs = sm_base + 512;

    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;

    auto issue_stage = [&](int stage, int st_idx, int row_base, int col_base) {
        const int k_tile = st_idx << 6;
        u32x4* As_s = As + stage * 128;
        {
            const int r = tid >> 2;
            const int c = tid & 3;
            const int swiz = c ^ ((r >> 1) & 3);
            const int gr = row_base + r;
            const int gk = k_tile + (c << 4);
            if (gr < m) {
                cp_async_ca_16(smem_u32(&As_s[r * 4 + swiz]), xq + (u64)gr * (u64)k + gk);
            } else {
                As_s[r * 4 + swiz] = {0u, 0u, 0u, 0u};
            }
        }
        if (!IS_TERNARY) {
            u32x4* Bs_s = Bs + stage * 256;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = tid + (step << 7);
                const int r = idx >> 2;
                const int c = idx & 3;
                const int swiz = c ^ ((r >> 1) & 3);
                const int gn = col_base + r;
                const int gk = k_tile + (c << 4);
                if (gn < n) {
                    cp_async_cg_16(smem_u32(&Bs_s[r * 4 + swiz]), w_u32 + (u64)gn * (u64)words_per_row + (gk >> 2));
                } else {
                    Bs_s[r * 4 + swiz] = {0u, 0u, 0u, 0u};
                }
            }
        } else if (tid < 64) {
            // 64 rows x 4 words (16 B each) -> 64 threads issue 16B cp.async.cg into Cs!
            const int gn = col_base + tid;
            u32x4* Cs_s = Cs + stage * 64;
            if (gn < n) {
                cp_async_cg_16(smem_u32(&Cs_s[tid]), w_u32 + (u64)gn * (u64)words_per_row + (k_tile >> 4));
            } else {
                Cs_s[tid] = {0x55555555u, 0x55555555u, 0x55555555u, 0x55555555u};
            }
        }
        cp_async_commit();
    };

    for (int tile = bid; tile < total_tiles; tile += G) {
        const int mt = tile / n_tiles;
        const int nt = tile - mt * n_tiles;
        const int row_base = mt << 5;
        const int col_base = nt << 6;
        const int gr_row0 = row_base + warp_m * 16 + group_id;
        const int gc_col0 = col_base + warp_n * 32 + tid4 * 2;

        float f_acc[4][4];
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            f_acc[in][0] = 0.0f; f_acc[in][1] = 0.0f; f_acc[in][2] = 0.0f; f_acc[in][3] = 0.0f;
        }

        issue_stage(0, 0, row_base, col_base);
        for (int g = 0; g < groups; ++g) {
            i32 i_acc[4][4];
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                i_acc[in][0] = 0; i_acc[in][1] = 0; i_acc[in][2] = 0; i_acc[in][3] = 0;
            }
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int st = (g << 1) + sub;
                const int cur = st & 1;
                const int nxt = st + 1;
                if (nxt < k_subtiles) {
                    issue_stage(nxt & 1, nxt, row_base, col_base);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                syncthreads();

                const u32x4* As_c = As + cur * 128;
                const u32x4* Bs_c;
                if (IS_TERNARY) {
                    const u32* cs_words = (const u32*)(Cs + cur * 64);
#pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        const int idx = tid + (step << 7);
                        const int r = idx >> 2;
                        const int c = idx & 3;
                        const u32 w0 = cs_words[idx];
                        Bs[r * 4 + (c ^ ((r >> 1) & 3))] = {
                            unpack_tern4(w0 & 0xffu), unpack_tern4((w0 >> 8) & 0xffu),
                            unpack_tern4((w0 >> 16) & 0xffu), unpack_tern4((w0 >> 24) & 0xffu),
                        };
                    }
                    syncthreads();
                    Bs_c = Bs;
                } else {
                    Bs_c = Bs + cur * 256;
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c_base = ks << 1;
                    const int ar = warp_m * 16 + (lane & 15);
                    const int ac = c_base + (lane >> 4);
                    u32 a0, a1, a2, a3;
                    ldmatrix_x4(smem_u32(&As_c[ar * 4 + (ac ^ ((ar >> 1) & 3))]), a0, a1, a2, a3);
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        const int br = warp_n * 32 + in * 8 + (lane & 7);
                        const int bc = c_base + ((lane >> 3) & 1);
                        u32 b0, b1;
                        ldmatrix_x2(smem_u32(&Bs_c[br * 4 + (bc ^ ((br >> 1) & 3))]), b0, b1);
                        mma_m16n8k32_s8(i_acc[in][0], i_acc[in][1], i_acc[in][2], i_acc[in][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                syncthreads();
            }
            const float as0 = (gr_row0 < m) ? ld_global_f32(xs + (u64)gr_row0 * (u64)groups + g) : 0.0f;
            const float as1 = (gr_row0 + 8 < m) ? ld_global_f32(xs + (u64)(gr_row0 + 8) * (u64)groups + g) : 0.0f;
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int c0 = gc_col0 + in * 8;
                const int c1 = c0 + 1;
                const float ws0 = (c0 < n) ? ld_global_nc_f32(ws + (u64)c0 * (u64)groups + g) : 0.0f;
                const float ws1 = (c1 < n) ? ld_global_nc_f32(ws + (u64)c1 * (u64)groups + g) : 0.0f;
                f_acc[in][0] += (float)i_acc[in][0] * (as0 * ws0);
                f_acc[in][1] += (float)i_acc[in][1] * (as0 * ws1);
                f_acc[in][2] += (float)i_acc[in][2] * (as1 * ws0);
                f_acc[in][3] += (float)i_acc[in][3] * (as1 * ws1);
            }
        }

        const int r0 = gr_row0;
        const int r1 = gr_row0 + 8;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = gc_col0 + in * 8;
            const int c1 = c0 + 1;
            const float b0 = (has_bias && c0 < n) ? ld_global_nc_f32(bias + c0) : 0.0f;
            const float b1 = (has_bias && c1 < n) ? ld_global_nc_f32(bias + c1) : 0.0f;
            if (r0 < m) {
                if (c0 < n) y[(u64)r0 * (u64)n + c0] = f_acc[in][0] + b0;
                if (c1 < n) y[(u64)r0 * (u64)n + c1] = f_acc[in][1] + b1;
            }
            if (r1 < m) {
                if (c0 < n) y[(u64)r1 * (u64)n + c0] = f_acc[in][2] + b0;
                if (c1 < n) y[(u64)r1 * (u64)n + c1] = f_acc[in][3] + b1;
            }
        }
    }
}

template <bool IS_TERNARY>
__device__ __forceinline__ void fc_mega_gemm_g128(
    const FcMat* mat,
    u64 xq_ptr,
    u64 xs_ptr,
    u64 y_ptr,
    int m,
    int n,
    int k,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    u32x4* sm_base)
{
    const int tiles_32x64 = ((m + 31) >> 5) * ((n + 63) >> 6);
    if (tiles_32x64 < G) {
        fc_mega_gemm_16x32_g128<IS_TERNARY>(mat, xq_ptr, xs_ptr, y_ptr, m, n, k, bid, G, tid, wid, lane, sm_base);
    } else {
        fc_mega_gemm_32x64_g128<IS_TERNARY>(mat, xq_ptr, xs_ptr, y_ptr, m, n, k, bid, G, tid, wid, lane, sm_base);
    }
}

// Fused BQ=16 Relative-Position FlashAttention (hd=128) + Direct Register-to-i8 Quantization!
// All 4 warps cooperate: W0/W1 compute Qu@K^T, W2/W3 compute Qv@R^T in parallel;
// all 4 warps split D=128 (32 cols each = 16 o_acc floats!) for P@V, then quantize directly to xq/xs!
__device__ __noinline__ void fc_mega_rel_attn_hd128_quant(
    u64 qkv_ptr,
    u64 pos_ptr,
    u64 bias_u_ptr,
    u64 bias_v_ptr,
    u64 xq_ptr,
    u64 xs_ptr,
    int active,
    int padded_t,
    int heads,
    int reach,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    u32x4* sm_base)
{
    const float* qkv = (const float*)qkv_ptr;
    const float* pos = (const float*)pos_ptr;
    const float* bias_u = (const float*)bias_u_ptr;
    const float* bias_v = (const float*)bias_v_ptr;
    i8* xq = (i8*)xq_ptr;
    float* xs = (float*)xs_ptr;

    const int d = heads * 128;
    const int qkv_stride = 3 * d;
    const int positions = 2 * reach + 1;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const float neg_inf = bits_to_f32(0xff800000u);

    const int q_blocks = (padded_t + 15) >> 4;
    const int total_jobs = q_blocks * heads;

    // SMEM layout (total 23,616 B <= 24,576 B):
    // Qu_s: 16*16 = 256 u32x4 (4096 B)
    // Qv_s: 16*16 = 256 u32x4 (4096 B)
    // KR_s: 80*8  = 640 u32x4 (10240 B) -> K[32][64] (256 u32x4) + R[48][64] (384 u32x4), reused as V[32][128] (512 u32x4)!
    // S_mat: 16*32 floats (2048 B = 128 u32x4)
    // S_rel: 16*49 floats (3136 B = 196 u32x4)
    u32x4* Qu_s = sm_base;
    u32x4* Qv_s = Qu_s + 256;
    u32x4* K_s  = Qv_s + 256;       // 256 u32x4 (32 x 64 f16)
    u32x4* R_s  = K_s + 256;        // 384 u32x4 (48 x 64 f16)
    u32x4* V_s  = K_s;              // 512 u32x4 (32 x 128 f16)
    float* S_mat = (float*)(R_s + 384); // 512 floats
    float* S_rel = S_mat + 512;         // 784 floats (16 x 49)

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;

    for (int job = bid; job < total_jobs; job += G) {
        const int qb = job / heads;
        const int head = job - qb * heads;
        const int q_block = qb << 4;
        const int head_off = head * 128;

        // Fast zero-fill for purely padded query blocks (matching rel_pos_flash_attn + quantize_i8)
        if (q_block >= active) {
            for (int r = wid; r < 16; r += 4) {
                const int gr = q_block + r;
                if (gr < padded_t) {
                    *(u32*)(xq + (u64)gr * (u64)d + head_off + (lane << 2)) = 0u;
                    if (lane == 0) xs[(u64)gr * (u64)heads + head] = 1.0f;
                }
            }
            continue;
        }

        const int k_off = d + head_off;
        const int v_off = 2 * d + head_off;

        // Load Qu[16, 128] and Qv[16, 128] into SMEM (256 vec4 -> 2/thread!)
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int idx = tid + (step << 7);
            const int r = idx >> 4;
            const int c = idx & 15;
            const int swiz = c ^ (r & 7);
            const int gq = q_block + r;
            u32x4 quv = {0u, 0u, 0u, 0u};
            u32x4 qvv = {0u, 0u, 0u, 0u};
            if (gq < active) {
                const u64 q_idx = (u64)gq * (u64)qkv_stride + head_off + (c << 3);
                const int b_idx = head_off + (c << 3);
                const f32x4 q0 = ld_global_f32x4(qkv + q_idx);
                const f32x4 q1 = ld_global_f32x4(qkv + q_idx + 4);
                const f32x4 u0 = ld_global_nc_f32x4(bias_u + b_idx);
                const f32x4 u1 = ld_global_nc_f32x4(bias_u + b_idx + 4);
                const f32x4 v0 = ld_global_nc_f32x4(bias_v + b_idx);
                const f32x4 v1 = ld_global_nc_f32x4(bias_v + b_idx + 4);
                quv.x = pack_f16x2(q0.x + u0.x, q0.y + u0.y);
                quv.y = pack_f16x2(q0.z + u0.z, q0.w + u0.w);
                quv.z = pack_f16x2(q1.x + u1.x, q1.y + u1.y);
                quv.w = pack_f16x2(q1.z + u1.z, q1.w + u1.w);
                qvv.x = pack_f16x2(q0.x + v0.x, q0.y + v0.y);
                qvv.y = pack_f16x2(q0.z + v0.z, q0.w + v0.w);
                qvv.z = pack_f16x2(q1.x + v1.x, q1.y + v1.y);
                qvv.w = pack_f16x2(q1.z + v1.z, q1.w + v1.w);
            }
            Qu_s[r * 16 + swiz] = quv;
            Qv_s[r * 16 + swiz] = qvv;
        }
        syncthreads();

        // Each warp owns 32 cols of D=128 -> ONLY 4 D_TILES = 16 floats!
        float o_acc[4][4];
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
        }
        float m_row0 = neg_inf, m_row1 = neg_inf;
        float l_row0 = 0.0f, l_row1 = 0.0f;

        for (int k_tile = 0; k_tile < active; k_tile += 32) {
            // W0: s_acc[0..1], W1: s_acc[2..3], W2: t_acc[0..2], W3: t_acc[3..5]
            float st_acc[3][4];
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                st_acc[i][0] = 0.0f; st_acc[i][1] = 0.0f; st_acc[i][2] = 0.0f; st_acc[i][3] = 0.0f;
            }
            const int r_min = reach + k_tile - q_block - 15;

            for (int e0 = 0; e0 < 128; e0 += 64) {
                const int e_vec_off = e0 >> 3;
                // Load K[32, 64] (256 vec4 = 2/thread) AND R[47, 64] (384 vec4 = 3/thread) simultaneously!
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int idx = tid + (step << 7);
                    const int r = idx >> 3;
                    const int c = idx & 7;
                    const int gk = k_tile + r;
                    u32x4 kv = {0u, 0u, 0u, 0u};
                    if (gk < active) {
                        const u64 k_idx = (u64)gk * (u64)qkv_stride + k_off + e0 + (c << 3);
                        const f32x4 f0 = ld_global_f32x4(qkv + k_idx);
                        const f32x4 f1 = ld_global_f32x4(qkv + k_idx + 4);
                        kv.x = pack_f16x2(f0.x, f0.y); kv.y = pack_f16x2(f0.z, f0.w);
                        kv.z = pack_f16x2(f1.x, f1.y); kv.w = pack_f16x2(f1.z, f1.w);
                    }
                    K_s[r * 8 + (c ^ (r & 7))] = kv;
                }
#pragma unroll
                for (int step = 0; step < 3; ++step) {
                    const int idx = tid + (step << 7);
                    const int r = idx >> 3;
                    const int c = idx & 7;
                    const int pos_row = r_min + r;
                    u32x4 rv = {0u, 0u, 0u, 0u};
                    if (r < 47 && pos_row >= 0 && pos_row < positions) {
                        const u64 r_idx = (u64)pos_row * (u64)d + head_off + e0 + (c << 3);
                        const f32x4 f0 = ld_global_nc_f32x4(pos + r_idx);
                        const f32x4 f1 = ld_global_nc_f32x4(pos + r_idx + 4);
                        rv.x = pack_f16x2(f0.x, f0.y); rv.y = pack_f16x2(f0.z, f0.w);
                        rv.z = pack_f16x2(f1.x, f1.y); rv.w = pack_f16x2(f1.z, f1.w);
                    }
                    R_s[r * 8 + (c ^ (r & 7))] = rv;
                }
                syncthreads();

                if (wid < 2) {
                    const int kt_base = wid << 1;
#pragma unroll
                    for (int kd = 0; kd < 4; ++kd) {
                        const int qr = lane & 15;
                        const int qc = e_vec_off + (kd << 1) + (lane >> 4);
                        u32 a0, a1, a2, a3;
                        ldmatrix_x4(smem_u32(&Qu_s[qr * 16 + (qc ^ (qr & 7))]), a0, a1, a2, a3);
#pragma unroll
                        for (int kt = 0; kt < 2; ++kt) {
                            const int br = ((kt_base + kt) << 3) + (lane & 7);
                            const int bc = (kd << 1) + ((lane >> 3) & 1);
                            u32 b0, b1;
                            ldmatrix_x2(smem_u32(&K_s[br * 8 + (bc ^ (br & 7))]), b0, b1);
                            mma_m16n8k16_f16(
                                st_acc[kt][0], st_acc[kt][1], st_acc[kt][2], st_acc[kt][3],
                                a0, a1, a2, a3, b0, b1);
                        }
                    }
                } else {
                    const int rt_base = (wid - 2) * 3;
#pragma unroll
                    for (int kd = 0; kd < 4; ++kd) {
                        const int qr = lane & 15;
                        const int qc = e_vec_off + (kd << 1) + (lane >> 4);
                        u32 a0, a1, a2, a3;
                        ldmatrix_x4(smem_u32(&Qv_s[qr * 16 + (qc ^ (qr & 7))]), a0, a1, a2, a3);
#pragma unroll
                        for (int rt = 0; rt < 3; ++rt) {
                            const int br = ((rt_base + rt) << 3) + (lane & 7);
                            const int bc = (kd << 1) + ((lane >> 3) & 1);
                            u32 b0, b1;
                            ldmatrix_x2(smem_u32(&R_s[br * 8 + (bc ^ (br & 7))]), b0, b1);
                            mma_m16n8k16_f16(
                                st_acc[rt][0], st_acc[rt][1], st_acc[rt][2], st_acc[rt][3],
                                a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
                syncthreads();
            }

            // Publish S_mat[16][32] & S_rel[16][49] AND load V[32, 128] into V_s in parallel!
            if (wid < 2) {
                const int kt_base = wid << 1;
#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const int c0 = ((kt_base + kt) << 3) + (tid4 << 1);
                    S_mat[group_id * 32 + c0]          = st_acc[kt][0];
                    S_mat[group_id * 32 + c0 + 1]      = st_acc[kt][1];
                    S_mat[(group_id + 8) * 32 + c0]    = st_acc[kt][2];
                    S_mat[(group_id + 8) * 32 + c0 + 1]= st_acc[kt][3];
                }
            } else {
                const int rt_base = (wid - 2) * 3;
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    const int c0 = ((rt_base + rt) << 3) + (tid4 << 1);
                    S_rel[group_id * 49 + c0]          = st_acc[rt][0];
                    S_rel[group_id * 49 + c0 + 1]      = st_acc[rt][1];
                    S_rel[(group_id + 8) * 49 + c0]    = st_acc[rt][2];
                    S_rel[(group_id + 8) * 49 + c0 + 1]= st_acc[rt][3];
                }
            }
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int idx = tid + (step << 7);
                const int r = idx >> 4;
                const int c = idx & 15;
                const int gk = k_tile + r;
                u32x4 vv = {0u, 0u, 0u, 0u};
                if (gk < active) {
                    const u64 v_idx = (u64)gk * (u64)qkv_stride + v_off + (c << 3);
                    const f32x4 f0 = ld_global_f32x4(qkv + v_idx);
                    const f32x4 f1 = ld_global_f32x4(qkv + v_idx + 4);
                    vv.x = pack_f16x2(f0.x, f0.y); vv.y = pack_f16x2(f0.z, f0.w);
                    vv.z = pack_f16x2(f1.x, f1.y); vv.w = pack_f16x2(f1.z, f1.w);
                }
                V_s[r * 16 + (c ^ (r & 7))] = vv;
            }
            syncthreads();

            // Exact online softmax (replicated across 4 warps; each warp then owns 32 cols of P@V!)
            float s_loc[4][4];
            float tmax0 = neg_inf, tmax1 = neg_inf;
            const int r0_off = 15 - group_id;
            const int r1_off = 15 - (group_id + 8);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int j0 = (kt << 3) + (tid4 << 1);
                const int j1 = j0 + 1;
                const int key0 = k_tile + j0;
                const int key1 = k_tile + j1;
                if (key0 < active) {
                    s_loc[kt][0] = (S_mat[group_id * 32 + j0]       + S_rel[group_id * 49 + r0_off + j0]) * scale;
                    s_loc[kt][2] = (S_mat[(group_id + 8) * 32 + j0] + S_rel[(group_id + 8) * 49 + r1_off + j0]) * scale;
                } else {
                    s_loc[kt][0] = neg_inf;
                    s_loc[kt][2] = neg_inf;
                }
                if (key1 < active) {
                    s_loc[kt][1] = (S_mat[group_id * 32 + j1]       + S_rel[group_id * 49 + r0_off + j1]) * scale;
                    s_loc[kt][3] = (S_mat[(group_id + 8) * 32 + j1] + S_rel[(group_id + 8) * 49 + r1_off + j1]) * scale;
                } else {
                    s_loc[kt][1] = neg_inf;
                    s_loc[kt][3] = neg_inf;
                }
                tmax0 = fmaxf_fast(tmax0, fmaxf_fast(s_loc[kt][0], s_loc[kt][1]));
                tmax1 = fmaxf_fast(tmax1, fmaxf_fast(s_loc[kt][2], s_loc[kt][3]));
            }
            tmax0 = fmaxf_fast(tmax0, shfl_bfly_f32(tmax0, 1));
            tmax0 = fmaxf_fast(tmax0, shfl_bfly_f32(tmax0, 2));
            tmax1 = fmaxf_fast(tmax1, shfl_bfly_f32(tmax1, 1));
            tmax1 = fmaxf_fast(tmax1, shfl_bfly_f32(tmax1, 2));

            const float m_new0 = (k_tile == 0) ? tmax0 : fmaxf_fast(m_row0, tmax0);
            const float m_new1 = (k_tile == 0) ? tmax1 : fmaxf_fast(m_row1, tmax1);
            const float alpha0 = (k_tile == 0) ? 0.0f : expf_fast(m_row0 - m_new0);
            const float alpha1 = (k_tile == 0) ? 0.0f : expf_fast(m_row1 - m_new1);

#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
            l_row0 *= alpha0; l_row1 *= alpha1;
            m_row0 = m_new0;  m_row1 = m_new1;

            float l_tile0 = 0.0f, l_tile1 = 0.0f;
            u32 p_frag[2][4];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kt0 = ks << 1;
                const int kt1 = kt0 + 1;
                const int k0a = k_tile + (kt0 << 3) + (tid4 << 1);
                const int k0b = k0a + 1;
                const int k1a = k_tile + (kt1 << 3) + (tid4 << 1);
                const int k1b = k1a + 1;
                const float p00 = (k0a < active) ? expf_fast(s_loc[kt0][0] - m_new0) : 0.0f;
                const float p01 = (k0b < active) ? expf_fast(s_loc[kt0][1] - m_new0) : 0.0f;
                const float p02 = (k0a < active) ? expf_fast(s_loc[kt0][2] - m_new1) : 0.0f;
                const float p03 = (k0b < active) ? expf_fast(s_loc[kt0][3] - m_new1) : 0.0f;
                const float p10 = (k1a < active) ? expf_fast(s_loc[kt1][0] - m_new0) : 0.0f;
                const float p11 = (k1b < active) ? expf_fast(s_loc[kt1][1] - m_new0) : 0.0f;
                const float p12 = (k1a < active) ? expf_fast(s_loc[kt1][2] - m_new1) : 0.0f;
                const float p13 = (k1b < active) ? expf_fast(s_loc[kt1][3] - m_new1) : 0.0f;
                l_tile0 += (p00 + p01) + (p10 + p11);
                l_tile1 += (p02 + p03) + (p12 + p13);
                p_frag[ks][0] = pack_f16x2(p00, p01);
                p_frag[ks][1] = pack_f16x2(p02, p03);
                p_frag[ks][2] = pack_f16x2(p10, p11);
                p_frag[ks][3] = pack_f16x2(p12, p13);
            }
            l_tile0 += shfl_bfly_f32(l_tile0, 1);
            l_tile0 += shfl_bfly_f32(l_tile0, 2);
            l_tile1 += shfl_bfly_f32(l_tile1, 1);
            l_tile1 += shfl_bfly_f32(l_tile1, 2);
            l_row0 += l_tile0;
            l_row1 += l_tile1;

            // P[16, 32] @ V[32, wid*32 .. wid*32+31] (all 4 warps in parallel!)
            const int d_tile_base = wid << 2;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int vr = (ks << 4) + (lane & 15);
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int vc = d_tile_base + dt;
                    u32 v0, v1;
                    ldmatrix_x2_trans(smem_u32(&V_s[vr * 16 + (vc ^ (vr & 7))]), v0, v1);
                    mma_m16n8k16_f16(
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                        p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                        v0, v1);
                }
            }
            syncthreads();
        }

        // Direct Register-to-i8 Quantization Epilogue (in-place normalize -> saves 16 regs!)
        const int gr0 = q_block + group_id;
        const int gr1 = gr0 + 8;
        const float inv_l0 = (gr0 < active && l_row0 > 0.0f) ? div_rn(1.0f, l_row0) : 0.0f;
        const float inv_l1 = (gr1 < active && l_row1 > 0.0f) ? div_rn(1.0f, l_row1) : 0.0f;

        float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const float a = o_acc[dt][0] * inv_l0;
            const float b = o_acc[dt][1] * inv_l0;
            const float c = o_acc[dt][2] * inv_l1;
            const float e = o_acc[dt][3] * inv_l1;
            o_acc[dt][0] = a; o_acc[dt][1] = b; o_acc[dt][2] = c; o_acc[dt][3] = e;
            const float ma = (a == a) ? fabsf_fast(a) : 0.0f;
            const float mb = (b == b) ? fabsf_fast(b) : 0.0f;
            const float mc = (c == c) ? fabsf_fast(c) : 0.0f;
            const float me = (e == e) ? fabsf_fast(e) : 0.0f;
            p0 = fmaxf_fast(p0, fmaxf_fast(ma, mb));
            p1 = fmaxf_fast(p1, fmaxf_fast(mc, me));
        }
        p0 = fmaxf_fast(p0, shfl_bfly_f32(p0, 1));
        p0 = fmaxf_fast(p0, shfl_bfly_f32(p0, 2));
        p1 = fmaxf_fast(p1, shfl_bfly_f32(p1, 1));
        p1 = fmaxf_fast(p1, shfl_bfly_f32(p1, 2));

        // Merge 4 warps' 32-col peaks into exact 128-col peak per row via S_rel (64 floats)
        float* sm_peak = S_rel;
        if (tid4 == 0) {
            sm_peak[wid * 16 + group_id]     = p0;
            sm_peak[wid * 16 + group_id + 8] = p1;
        }
        syncthreads();

        const float peak0 = fmaxf_fast(fmaxf_fast(sm_peak[group_id], sm_peak[16 + group_id]),
                                       fmaxf_fast(sm_peak[32 + group_id], sm_peak[48 + group_id]));
        const float peak1 = fmaxf_fast(fmaxf_fast(sm_peak[group_id + 8], sm_peak[16 + group_id + 8]),
                                       fmaxf_fast(sm_peak[32 + group_id + 8], sm_peak[48 + group_id + 8]));

        const float sc0 = (peak0 > 0.0f) ? div_rn(peak0, 127.0f) : 1.0f;
        const bool ui0 = (sc0 > 1.0e-35f && sc0 < 3.4028234e38f);
        const float iq0 = ui0 ? div_rn(1.0f, sc0) : 1.0f;

        const float sc1 = (peak1 > 0.0f) ? div_rn(peak1, 127.0f) : 1.0f;
        const bool ui1 = (sc1 > 1.0e-35f && sc1 < 3.4028234e38f);
        const float iq1 = ui1 ? div_rn(1.0f, sc1) : 1.0f;

        // Stage quantized i8 into S_mat (16 x 128 bytes = 2048 B) for coalesced 16-byte global stores!
        i8* sm_q = (i8*)S_mat;
        const int w_col_base = wid << 5;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int c = w_col_base + (dt << 3) + (tid4 << 1);
            sm_q[group_id * 128 + c]           = quant_scalar(o_acc[dt][0], sc0, iq0, ui0);
            sm_q[group_id * 128 + c + 1]       = quant_scalar(o_acc[dt][1], sc0, iq0, ui0);
            sm_q[(group_id + 8) * 128 + c]     = quant_scalar(o_acc[dt][2], sc1, iq1, ui1);
            sm_q[(group_id + 8) * 128 + c + 1] = quant_scalar(o_acc[dt][3], sc1, iq1, ui1);
        }
        if (wid == 0 && tid4 == 0) {
            if (gr0 < padded_t) xs[(u64)gr0 * (u64)heads + head] = sc0;
            if (gr1 < padded_t) xs[(u64)gr1 * (u64)heads + head] = sc1;
        }
        syncthreads();

        // Coalesced 128-bit stores: 16 rows x 128 B = 128 u32x4 -> 1 u32x4 per thread!
        {
            const int r = tid >> 3;
            const int c = tid & 7;
            const int gr = q_block + r;
            if (gr < padded_t) {
                *(u32x4*)(xq + (u64)gr * (u64)d + head_off + (c << 4)) = ((const u32x4*)sm_q)[tid];
            }
        }
        syncthreads();
    }
}

__device__ __noinline__ void fc_mega_silu_quant_i8(
    u64 x_ptr,
    u64 xq_ptr,
    u64 xs_ptr,
    int m,
    int k,
    int row0,
    int total_warps,
    int lane)
{
    const float* x = (const float*)x_ptr;
    i8* xq = (i8*)xq_ptr;
    float* xs = (float*)xs_ptr;
    const int groups_per_row = k >> 7;
    const int total_groups = m * groups_per_row;
    for (int gg = row0; gg < total_groups; gg += total_warps) {
        const int row = gg / groups_per_row;
        const int g = gg - row * groups_per_row;
        const u64 base = (u64)row * (u64)k + ((u64)g << 7) + (lane << 2);
        const f32x4 raw = ld_global_f32x4(x + base);
        const float y0 = silu_val(raw.x);
        const float y1 = silu_val(raw.y);
        const float y2 = silu_val(raw.z);
        const float y3 = silu_val(raw.w);
        const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
        const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
        const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
        const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
        const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
        const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
        const i8 q0 = quant_scalar(y0, scale, inv, use_inv);
        const i8 q1 = quant_scalar(y1, scale, inv, use_inv);
        const i8 q2 = quant_scalar(y2, scale, inv, use_inv);
        const i8 q3 = quant_scalar(y3, scale, inv, use_inv);
        *(u32*)(xq + base) =
            ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
        if (lane == 0) xs[gg] = scale;
    }
}

__device__ __noinline__ void fc_mega_glu_f32(
    u64 wide_ptr,
    u64 gated_ptr,
    int rows,
    int d,
    int bid,
    int G,
    int tid)
{
    const float* wide = (const float*)wide_ptr;
    float* out = (float*)gated_ptr;
    const int d4 = d >> 2;
    const int total4 = rows * d4;
    for (int idx = bid * 128 + tid; idx < total4; idx += G * 128) {
        const int row = idx / d4;
        const int c4 = idx - row * d4;
        const int col = c4 << 2;
        const u64 base = (u64)row * (u64)(d << 1);
        const f32x4 a = ld_global_f32x4(wide + base + col);
        const f32x4 b = ld_global_f32x4(wide + base + d + col);
        *(f32x4*)(out + (u64)row * (u64)d + col) = {
            a.x * sigmoid_val(b.x),
            a.y * sigmoid_val(b.y),
            a.z * sigmoid_val(b.z),
            a.w * sigmoid_val(b.w),
        };
    }
}

__device__ __noinline__ void fc_mega_dw_quant_i8(
    u64 x_ptr,
    u64 w_ptr,
    u64 bs_ptr,
    u64 bf_ptr,
    u64 yq_ptr,
    u64 ys_ptr,
    int active,
    int padded_t,
    int d,
    int kernel,
    int row0,
    int total_warps,
    int lane)
{
    const float* x = (const float*)x_ptr;
    const float* weight = (const float*)w_ptr;
    const float* bn_scale = (const float*)bs_ptr;
    const float* bn_shift = (const float*)bf_ptr;
    i8* yq = (i8*)yq_ptr;
    float* ys = (float*)ys_ptr;
    const int groups_per_row = d >> 7;
    const int total_groups = padded_t * groups_per_row;
    const int pad = (kernel - 1) >> 1;

    for (int gg = row0; gg < total_groups; gg += total_warps) {
        const int frame = gg / groups_per_row;
        const int g = gg - frame * groups_per_row;
        const int ch0 = (g << 7) + (lane << 2);
        f32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < kernel; ++k) {
            const int src = frame + k - pad;
            if (src >= 0 && src < active) {
                const f32x4 wv = ld_global_nc_f32x4(weight + (u64)k * (u64)d + ch0);
                const f32x4 xv = ld_global_f32x4(x + (u64)src * (u64)d + ch0);
                acc.x += wv.x * xv.x;
                acc.y += wv.y * xv.y;
                acc.z += wv.z * xv.z;
                acc.w += wv.w * xv.w;
            }
        }
        const f32x4 sc = ld_global_nc_f32x4(bn_scale + ch0);
        const f32x4 sh = ld_global_nc_f32x4(bn_shift + ch0);
        const float y0 = silu_val(acc.x * sc.x + sh.x);
        const float y1 = silu_val(acc.y * sc.y + sh.y);
        const float y2 = silu_val(acc.z * sc.z + sh.z);
        const float y3 = silu_val(acc.w * sc.w + sh.w);
        const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
        const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
        const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
        const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
        const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
        const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
        const i8 q0 = quant_scalar(y0, scale, inv, use_inv);
        const i8 q1 = quant_scalar(y1, scale, inv, use_inv);
        const i8 q2 = quant_scalar(y2, scale, inv, use_inv);
        const i8 q3 = quant_scalar(y3, scale, inv, use_inv);
        *(u32*)(yq + (u64)frame * (u64)d + ch0) =
            ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
        if (lane == 0) ys[gg] = scale;
    }
}

template <bool IS_TERNARY>
__device__ __forceinline__ void fc_megakernel_hd128_impl(const FcMegaArgs* args) {
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = bid_x();
    const int G = nctaid_x();
    const int total_warps = G << 2;
    const int row0 = (bid << 2) + wid;

    float* sm8 = (float*)mega_smem;             // 32 B
    u32x4* sm_arena = (u32x4*)(mega_smem + 32); // 24,576 B shared across GEMM & Attention

    const u32* ctrl = (const u32*)args->control;
    const u32 g_target = ld_global_u32(ctrl + 0);
    const int reach = (int)ld_global_u32(ctrl + 1);
    const u32* lens = (const u32*)args->lengths;
    const int active = (int)ld_global_u32(lens + 0);
    const int t = (int)ld_global_u32(lens + 1);
    u32* bars = (u32*)args->bars;

    const int n_layers = args->n_layers;
    const int d = args->d;
    const int f = args->f;
    const int heads = args->heads;
    const int kernel = args->kernel;
    const float eps = args->norm_eps;
    const float ff_w1 = args->ff_w1;
    const float conv_w1 = args->conv_w1;
    const FcLayerDesc* layers = (const FcLayerDesc*)args->layers_ptr;

    if (args->input_scale != 1.0f) {
        const float sc = args->input_scale;
        float* sa = (float*)args->stream_a;
        const int total4 = (t * d) >> 2;
        for (int idx = bid * 128 + tid; idx < total4; idx += G * 128) {
            f32x4 v = ld_global_f32x4(sa + (idx << 2));
            v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
            *(f32x4*)(sa + (idx << 2)) = v;
        }
    }
    grid_barrier_arrive_wait(&bars[0], g_target);

    if (n_layers > 0) {
        fc_mega_ln_quant_i8<false>(
            args->stream_a, 0u, 0.0f, layers[0].norm_w[0], layers[0].norm_b[0],
            args->xq, args->xs, t, d, eps, bid, G, wid, lane, sm8);
    }
    grid_barrier_arrive_wait(&bars[1 * WD_BAR_STRIDE_U32], g_target);

    const int bar_stride = 17;
    for (int l = 0; l < n_layers; ++l) {
        const FcLayerDesc* layer = layers + l;
        const int bar_base = 2 + l * bar_stride;
        const u64 stream_ptr = ((l & 1) == 0) ? args->stream_a : args->stream_b;
        const u64 norm_ptr   = ((l & 1) == 0) ? args->stream_b : args->stream_a;

        // 1. FF1 up -> SiLU + quant -> FF1 down
        fc_mega_gemm_g128<IS_TERNARY>(&layer->mats[0], args->xq, args->xs, args->hidden, t, f, d,
                          bid, G, tid, wid, lane, sm_arena);
        grid_barrier_arrive_wait(&bars[(bar_base + 0) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_silu_quant_i8(args->hidden, args->xq, args->xs, t, f, row0, total_warps, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 1) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_gemm_g128<IS_TERNARY>(&layer->mats[1], args->xq, args->xs, args->branch, t, d, f,
                          bid, G, tid, wid, lane, sm_arena);
        grid_barrier_arrive_wait(&bars[(bar_base + 2) * WD_BAR_STRIDE_U32], g_target);

        // 2. Attn: res(ff_w1)+LN+quant -> QKV -> Fused RelAttn+quant -> O
        fc_mega_ln_quant_i8<true>(
            stream_ptr, args->branch, ff_w1, layer->norm_w[1], layer->norm_b[1],
            args->xq, args->xs, t, d, eps, bid, G, wid, lane, sm8);
        grid_barrier_arrive_wait(&bars[(bar_base + 3) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_gemm_g128<IS_TERNARY>(&layer->mats[2], args->xq, args->xs, args->qkv, t, 3 * d, d,
                          bid, G, tid, wid, lane, sm_arena);
        grid_barrier_arrive_wait(&bars[(bar_base + 4) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_rel_attn_hd128_quant(
            args->qkv, layer->rel_pos, layer->bias_u, layer->bias_v,
            args->xq, args->xs, active, t, heads, reach, bid, G, tid, wid, lane, sm_arena);
        grid_barrier_arrive_wait(&bars[(bar_base + 5) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_gemm_g128<IS_TERNARY>(&layer->mats[3], args->xq, args->xs, args->branch, t, d, d,
                          bid, G, tid, wid, lane, sm_arena);
        grid_barrier_arrive_wait(&bars[(bar_base + 6) * WD_BAR_STRIDE_U32], g_target);

        // 3. Conv: res(conv_w1)+LN+quant -> pw1 -> GLU -> DW+BN+SiLU+quant -> pw2
        fc_mega_ln_quant_i8<true>(
            stream_ptr, args->branch, conv_w1, layer->norm_w[2], layer->norm_b[2],
            args->xq, args->xs, t, d, eps, bid, G, wid, lane, sm8);
        grid_barrier_arrive_wait(&bars[(bar_base + 7) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_gemm_g128<IS_TERNARY>(&layer->mats[4], args->xq, args->xs, args->wide, t, 2 * d, d,
                          bid, G, tid, wid, lane, sm_arena);
        grid_barrier_arrive_wait(&bars[(bar_base + 8) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_glu_f32(args->wide, args->gated, t, d, bid, G, tid);
        grid_barrier_arrive_wait(&bars[(bar_base + 9) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_dw_quant_i8(
            args->gated, layer->dw, layer->bn_scale, layer->bn_shift,
            args->xq, args->xs, active, t, d, kernel, row0, total_warps, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 10) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_gemm_g128<IS_TERNARY>(&layer->mats[5], args->xq, args->xs, norm_ptr, t, d, d,
                          bid, G, tid, wid, lane, sm_arena);
        grid_barrier_arrive_wait(&bars[(bar_base + 11) * WD_BAR_STRIDE_U32], g_target);

        // 4. FF2: res(conv_w1 with pw2 in norm_ptr)+LN+quant -> up -> SiLU+quant -> down -> final LN (+ next LN+quant!)
        fc_mega_ln_quant_i8<true>(
            stream_ptr, norm_ptr, conv_w1, layer->norm_w[3], layer->norm_b[3],
            args->xq, args->xs, t, d, eps, bid, G, wid, lane, sm8);
        grid_barrier_arrive_wait(&bars[(bar_base + 12) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_gemm_g128<IS_TERNARY>(&layer->mats[6], args->xq, args->xs, args->hidden, t, f, d,
                          bid, G, tid, wid, lane, sm_arena);
        grid_barrier_arrive_wait(&bars[(bar_base + 13) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_silu_quant_i8(args->hidden, args->xq, args->xs, t, f, row0, total_warps, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 14) * WD_BAR_STRIDE_U32], g_target);

        fc_mega_gemm_g128<IS_TERNARY>(&layer->mats[7], args->xq, args->xs, args->branch, t, d, f,
                          bid, G, tid, wid, lane, sm_arena);
        grid_barrier_arrive_wait(&bars[(bar_base + 15) * WD_BAR_STRIDE_U32], g_target);

        const bool fuse_next = (l + 1 < n_layers);
        fc_mega_final_ln_and_next_quant(
            stream_ptr, args->branch, ff_w1, layer->norm_w[4], layer->norm_b[4], norm_ptr,
            fuse_next,
            fuse_next ? layers[l + 1].norm_w[0] : 0u,
            fuse_next ? layers[l + 1].norm_b[0] : 0u,
            args->xq, args->xs, t, d, eps, bid, G, tid, wid, lane, sm8);
        if (fuse_next) {
            grid_barrier_arrive_wait(&bars[(bar_base + 16) * WD_BAR_STRIDE_U32], g_target);
        }
    }
}

extern "C" __global__ void fc_megakernel_ternary_hd128(const FcMegaArgs* args) {
    fc_megakernel_hd128_impl<true>(args);
}

extern "C" __global__ void fc_megakernel_int8_hd128(const FcMegaArgs* args) {
    fc_megakernel_hd128_impl<false>(args);
}

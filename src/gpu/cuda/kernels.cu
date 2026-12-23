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
#define FLAG_QKV 16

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
__device__ __forceinline__ int nctaid_x() {
    int r;
    asm("mov.u32 %0, %%nctaid.x;" : "=r"(r));
    return r;
}
__device__ __forceinline__ void syncthreads() {
    asm volatile("bar.sync 0;" ::: "memory");
}
__device__ __forceinline__ bool warp_any(bool p) {
    u32 mask;
    asm volatile("{ .reg .pred q; setp.ne.u32 q, %1, 0; "
                 "vote.sync.ballot.b32 %0, q, 0xffffffff; }" : "=r"(mask) : "r"((u32)p));
    return mask != 0;
}
__device__ __forceinline__ void syncwarp() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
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

// PTX 7.8 (sm_80+) low-level megakernel GPU-scope synchronization primitives.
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
// Coherent L1/L2 global loads (avoiding non-coherent ld.global.nc on mutable inter-CTA buffers;
// non-volatile so ptxas can pipeline loads between memory-clobbered barriers).
__device__ __forceinline__ u32 ld_global_u32(const void* ptr) {
    u64 g = global_u64(ptr);
    u32 v;
    asm("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(g));
    return v;
}
__device__ __forceinline__ float ld_global_f32(const void* ptr) {
    u64 g = global_u64(ptr);
    float v;
    asm("ld.global.ca.f32 %0, [%1];" : "=f"(v) : "l"(g));
    return v;
}
__device__ __forceinline__ u32x2 ld_global_u32x2(const void* ptr) {
    u64 g = global_u64(ptr);
    u32x2 v;
    asm("ld.global.ca.v2.u32 {%0,%1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(g));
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
__device__ __forceinline__ u16 ld_global_nc_u16(const void* ptr) {
    u64 g = global_u64(ptr);
    u16 v;
    asm("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(g));
    return v;
}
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
__device__ __forceinline__ u32x2 ld_global_nc_u32x2(const void* ptr) {
    u64 g = global_u64(ptr);
    u32x2 v;
    asm("ld.global.nc.v2.u32 {%0,%1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(g));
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
__device__ __forceinline__ i32 dp4a_s32(u32 a, u32 b, i32 c) {
    i32 r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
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
// Whisper scales Q before rounding to half. K and V use the unscaled result.
__device__ __forceinline__ u16 gemm_half(float v, int flags, int column, int n) {
    return f32_to_f16_bits((flags & FLAG_QKV) && column < n / 3 ? v * 0.125f : v);
}
__device__ __forceinline__ float f16_bits_to_f32(u16 h) {
    float r;
    u32 h32 = (u32)h;
    asm("{ .reg .b16 hreg; cvt.u16.u32 hreg, %1; cvt.f32.f16 %0, hreg; }"
        : "=f"(r)
        : "r"(h32));
    return r;
}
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

// Cody-Waite reduction to [-ln(2)/2, ln(2)/2]. Split the power of
// two at the ends of the exponent range to preserve gradual underflow.
__device__ __forceinline__ float expf_accurate(float x) {
    if (x < -104.0f) return 0.0f;
    if (x > 89.0f) return bits_to_f32(0x7f800000u);
    const int n = rni_i32(x * 1.4426950408889634f);
    float r = fma_rn((float)n, -0.693145751953125f, x);
    r = fma_rn((float)n, -1.428606765330187e-6f, r);
    float p = fma_rn(1.0f / 5040, r, 1.0f / 720);
    p = fma_rn(p, r, 1.0f / 120);
    p = fma_rn(p, r, 1.0f / 24);
    p = fma_rn(p, r, 1.0f / 6);
    p = fma_rn(p, r, 0.5f);
    p = fma_rn(p, r, 1.0f);
    p = fma_rn(p, r, 1.0f);
    const int extra = n < -126 ? -64 : (n > 127 ? 64 : 0);
    return (p * bits_to_f32((u32)(extra + 127) << 23))
             * bits_to_f32((u32)(n - extra + 127) << 23);
}

__device__ __forceinline__ float silu_val(float x) {
    return div_rn(x, 1.0f + expf_accurate(-x));
}
__device__ __forceinline__ float sigmoid_val(float x) {
    return div_rn(1.0f, 1.0f + expf_accurate(-x));
}
__device__ __forceinline__ float tanh_val(float x) {
    if (x >= 0.0f) {
        const float e = expf_accurate(-2.0f * x);
        return div_rn(1.0f - e, 1.0f + e);
    } else {
        const float e = expf_accurate(2.0f * x);
        return div_rn(e - 1.0f, e + 1.0f);
    }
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
__device__ __forceinline__ void ldmatrix_x4_trans(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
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
__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void copy4(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(valid ? 4 : 0) : "memory");
}

// Commit even on the drain iteration (empty group). Waiting for all but
// the newest group leaves the next tile in flight during the current MMA.
__device__ __forceinline__ void advance_tile() {
    asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
    syncthreads();
}

// XOR swizzle for 64-byte row (4 x u32x4): c_swiz = c ^ ((r >> 1) & 3) -> 0 bank conflicts.
template <bool X_IS_F16, bool Y_IS_F16, int M_TILES = 2>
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

    const int row_base = bid_y() * (32 * M_TILES);
    const int col_base = bid_x() * 64;
    if (row_base >= m || col_base >= n) return;

    __shared__ u32x4 A[2][128 * M_TILES];
    __shared__ u32x4 B[2][256]; // 64 rows x 4 vec4 (32 f16s/row) = 4096 B

    float acc[M_TILES][4][4];
#pragma unroll
    for (int im = 0; im < M_TILES; ++im) {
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

    for (int tile = 0; tile <= (k + 31) / 32; ++tile) {
        const int k_tile = tile * 32;
        if (k_tile < k) {
            // Input is normally f32 and needs conversion before staging.
            auto* As = A[tile & 1];
            auto* Bs = B[tile & 1];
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
                if (step < M_TILES && gr < m) {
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
                if (step < M_TILES) As[r * 4 + swiz] = xv;

                const int gn = col_base + r;
                u32x4 wv = {0u, 0u, 0u, 0u};
                if (w_vec_aligned && full_k) {
                    copy16(&Bs[r * 4 + swiz], w + (u64)gn * k + gk, gn < n);
                    continue;
                }
                if (gn < n && gk < k) {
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
                Bs[r * 4 + swiz] = wv;
            }
        }
        advance_tile();
        if (!tile) continue;
        auto* As = A[(tile - 1) & 1];
        auto* Bs = B[(tile - 1) & 1];

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c_base = ks << 1;
            u32 a_frag[M_TILES][4];
#pragma unroll
            for (int im = 0; im < M_TILES; ++im) {
                const int ar = warp_m * (16 * M_TILES) + im * 16 + (lane & 15);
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
                for (int im = 0; im < M_TILES; ++im) {
                    mma_m16n8k16_f16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b0, b1);
                }
            }
        }
        syncthreads(); // All warps must finish reading before stage reuse.
    }

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    float* y_f32 = (float*)y_ptr;
    u16* y_f16 = (u16*)y_ptr;

#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int gc0 = col_base + warp_n * 32 + in * 8 + tid4 * 2;
        const int gc1 = gc0 + 1;
        const float b0 = (flags & FLAG_BIAS) && gc0 < n ? bias[gc0] : 0.0f;
        const float b1 = (flags & FLAG_BIAS) && gc1 < n ? bias[gc1] : 0.0f;
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const int gr0 = row_base + warp_m * (16 * M_TILES) + im * 16 + group_id;
            const int gr1 = gr0 + 8;
            if (gr0 < m) {
                const u64 base = (u64)gr0 * n;
                if (gc0 < n) {
                    float v = apply_epilogue(acc[im][in][0], flags, b0);
                    if (Y_IS_F16) y_f16[base + gc0] = gemm_half(v, flags, gc0, n);
                    else y_f32[base + gc0] = v;
                }
                if (gc1 < n) {
                    float v = apply_epilogue(acc[im][in][1], flags, b1);
                    if (Y_IS_F16) y_f16[base + gc1] = gemm_half(v, flags, gc1, n);
                    else y_f32[base + gc1] = v;
                }
            }
            if (gr1 < m) {
                const u64 base = (u64)gr1 * n;
                if (gc0 < n) {
                    float v = apply_epilogue(acc[im][in][2], flags, b0);
                    if (Y_IS_F16) y_f16[base + gc0] = gemm_half(v, flags, gc0, n);
                    else y_f32[base + gc0] = v;
                }
                if (gc1 < n) {
                    float v = apply_epilogue(acc[im][in][3], flags, b1);
                    if (Y_IS_F16) y_f16[base + gc1] = gemm_half(v, flags, gc1, n);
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

extern "C" __global__ void gemm_f16_tc_32x64(
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_f16_tc_impl<false, false, 1>(x, w, y, bias, m, n, k, flags);
}

// ============================================================================
// 2. INT8 Tensor Core GEMM (32x64 or 64x64 with 4 warps, 128x128 with 8)
//    Supports gshift = 7 (group 128) and gshift = 5 (group 32).
// ============================================================================
template <int M_TILES, int BN>
struct ScaleTile {
    float x[32 * M_TILES], w[BN];

    __device__ __forceinline__ void load(const float* xs, const float* ws,
                                         int row, int col, int m, int n, int g) {
        const int i = tid_x();
        if (i < BN) w[i] = col + i < n ? ws[(u64)g * n + col + i] : 0.f;
        else if (i < BN + 32 * M_TILES)
            x[i - BN] = row + i - BN < m ? xs[(u64)g * m + row + i - BN] : 0.f;
    }

    template <int BLOCK>
    __device__ __forceinline__ void load_async(const float* xs, const float* ws,
                                               int row, int col, int m, int n, int g) {
        constexpr int BM = 32 * M_TILES;
        const int i = tid_x();
        if (BN + BM <= BLOCK) {
            if (i < BN) copy4(&w[i], ws + (u64)g * n + col + i, col + i < n);
            else if (i < BN + BM) {
                const int r = i - BN;
                copy4(&x[r], xs + (u64)g * m + row + r, row + r < m);
            }
        } else {
            if (i < BN) copy4(&w[i], ws + (u64)g * n + col + i, col + i < n);
            constexpr int X_STEPS = (BM + BLOCK - 1) / BLOCK;
#pragma unroll
            for (int s = 0; s < X_STEPS; ++s) {
                const int r = i + s * BLOCK;
                if (r < BM) copy4(&x[r], xs + (u64)g * m + row + r, row + r < m);
            }
        }
    }
};

// For 32 signed bytes the dot stays within +/- 2^22. With the seeded
// MMA accumulator, its bits represent 1.5 * 2^23 + dot exactly.
// Clear two low bits so the product of the seed and sx is exact too.
template<int GSHIFT>
__device__ __forceinline__ float add_dot(float acc, i32 dot, float xs, float ws) {
    if (GSHIFT == 5) {
        const float sx = bits_to_f32(f32_to_bits(xs) & 0xfffffffcu);
        return fma_rn(fma_rn(bits_to_f32((u32)dot), sx, -12582912.f * sx), ws, acc);
    }
    return acc + (float)dot * (xs * ws);
}

template <int GSHIFT, int M_TILES, int BN>
__device__ __forceinline__ void accumulate_group(
    float acc[][4][4], const i32 dot[][4][4], const ScaleTile<M_TILES, BN>& scales,
    int row, int col)
{
    float xs_a[M_TILES], xs_b[M_TILES];
#pragma unroll
    for (int im = 0; im < M_TILES; ++im) {
        xs_a[im] = scales.x[row + im * 16];
        xs_b[im] = scales.x[row + im * 16 + 8];
    }
#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const float u = scales.w[col + in * 8];
        const float v = scales.w[col + in * 8 + 1];
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const float a = xs_a[im], b = xs_b[im];
            acc[im][in][0] = add_dot<GSHIFT>(acc[im][in][0], dot[im][in][0], a, u);
            acc[im][in][1] = add_dot<GSHIFT>(acc[im][in][1], dot[im][in][1], a, v);
            acc[im][in][2] = add_dot<GSHIFT>(acc[im][in][2], dot[im][in][2], b, u);
            acc[im][in][3] = add_dot<GSHIFT>(acc[im][in][3], dot[im][in][3], b, v);
        }
    }
}

template <int GSHIFT, int M_TILES, int BN>
struct Int8GemmaLoop {
    i32 i_acc[M_TILES][4][4];
    __device__ __forceinline__ void init() {
#pragma unroll
        for (int im = 0; im < M_TILES; ++im)
#pragma unroll
            for (int in = 0; in < 4; ++in)
#pragma unroll
                for (int i = 0; i < 4; ++i) i_acc[im][in][i] = 0;
    }
    __device__ __forceinline__ void step(
        float (&f_acc)[M_TILES][4][4],
        const u32x4* As,
        const u32x4* Bs,
        const ScaleTile<M_TILES, BN>& sc,
        int warp_m, int warp_n, int lane, int c_base, int s_row, int s_col,
        bool flush)
    {
        u32 a_frag[M_TILES][4];
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const int ar = warp_m * (16 * M_TILES) + im * 16 + (lane & 15);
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
            for (int im = 0; im < M_TILES; ++im) {
                mma_m16n8k32_s8(
                    i_acc[im][in][0], i_acc[im][in][1], i_acc[im][in][2], i_acc[im][in][3],
                    a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                    b0, b1);
            }
        }
        if (flush) {
            accumulate_group<GSHIFT>(f_acc, i_acc, sc, s_row, s_col);
            init();
        }
    }
};

template <int M_TILES, int BN>
struct Int8GemmaLoop<5, M_TILES, BN> {
    __device__ __forceinline__ void init() {}
    __device__ __forceinline__ void step(
        float (&f_acc)[M_TILES][4][4],
        const u32x4* As,
        const u32x4* Bs,
        const ScaleTile<M_TILES, BN>& sc,
        int warp_m, int warp_n, int lane, int c_base, int s_row, int s_col,
        bool /*flush*/)
    {
        u32 b_frag[4][2];
        float wu[4], wv[4];
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int br = warp_n * 32 + in * 8 + (lane & 7);
            const int bc = c_base + ((lane >> 3) & 1);
            ldmatrix_x2(smem_u32(&Bs[br * 4 + (bc ^ ((br >> 1) & 3))]), b_frag[in][0], b_frag[in][1]);
            wu[in] = sc.w[s_col + in * 8];
            wv[in] = sc.w[s_col + in * 8 + 1];
        }
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const int ar = warp_m * (16 * M_TILES) + im * 16 + (lane & 15);
            const int ac = c_base + (lane >> 4);
            u32 a0, a1, a2, a3;
            ldmatrix_x4(smem_u32(&As[ar * 4 + (ac ^ ((ar >> 1) & 3))]), a0, a1, a2, a3);
            const float sa = bits_to_f32(f32_to_bits(sc.x[s_row + im * 16]) & 0xfffffffcu);
            const float sb = bits_to_f32(f32_to_bits(sc.x[s_row + im * 16 + 8]) & 0xfffffffcu);
            const float neg_sa = -12582912.f * sa;
            const float neg_sb = -12582912.f * sb;
            i32 d[4][4];
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                d[in][0] = 0x4b400000; d[in][1] = 0x4b400000;
                d[in][2] = 0x4b400000; d[in][3] = 0x4b400000;
                mma_m16n8k32_s8(d[in][0], d[in][1], d[in][2], d[in][3],
                                a0, a1, a2, a3, b_frag[in][0], b_frag[in][1]);
            }
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const float u = wu[in];
                const float v = wv[in];
                f_acc[im][in][0] = fma_rn(fma_rn(bits_to_f32((u32)d[in][0]), sa, neg_sa), u, f_acc[im][in][0]);
                f_acc[im][in][1] = fma_rn(fma_rn(bits_to_f32((u32)d[in][1]), sa, neg_sa), v, f_acc[im][in][1]);
                f_acc[im][in][2] = fma_rn(fma_rn(bits_to_f32((u32)d[in][2]), sb, neg_sb), u, f_acc[im][in][2]);
                f_acc[im][in][3] = fma_rn(fma_rn(bits_to_f32((u32)d[in][3]), sb, neg_sb), v, f_acc[im][in][3]);
            }
        }
    }
};

template <int GSHIFT, bool Y_IS_F16, int M_TILES = 2, int BN = 64>
__device__ __forceinline__ void gemm_int8_tc_impl(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    void* __restrict__ y_ptr,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    const int BM = 32 * M_TILES;
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid / (BN / 32);
    const int warp_n = wid % (BN / 32);

    int row_base = bid_y() * BM;
    int col_base = bid_x() * BN;
    if (BN == 128) {
        // Traverse up to eight M tiles per B tile, including a short last group.
        const int start = bid_y() & ~7;
        const int left = (m + BM - 1) / BM - start;
        const int height = left < 8 ? left : 8;
        const int id = (bid_y() - start) * nctaid_x() + bid_x();
        row_base = (start + id % height) * BM;
        col_base = (id / height) * 128;
    }
    if (row_base >= m || col_base >= n) return;

    __shared__ u32x4 A[2][128 * M_TILES], B[2][BN * 4];
    __shared__ ScaleTile<M_TILES, BN> scales[2][GSHIFT == 5 ? 2 : 1];

    static_assert(sizeof(A) + sizeof(B) + sizeof(scales) <= 48 * 1024, "static shared memory");
    float f_acc[M_TILES][4][4];
#pragma unroll
    for (int im = 0; im < M_TILES; ++im) {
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
    const int s_row = warp_m * (16 * M_TILES) + group_id;
    const int s_col = warp_n * 32 + tid4 * 2;
    const int gc_col0 = col_base + s_col;

    Int8GemmaLoop<GSHIFT, M_TILES, BN> loop;
    loop.init();
    constexpr int BLOCK = 2 * BN;
    constexpr int R_STEP = BLOCK >> 2;
    constexpr int A_STEPS = (BM + R_STEP - 1) / R_STEP;
    constexpr int B_STEPS = (BN + R_STEP - 1) / R_STEP;
    for (int tile = 0; tile <= (k + 63) / 64; ++tile) {
        const int p = tile * 64;
        const int next = tile & 1;
        if (p < k) {
            const int c = tid & 3;
            const int gk = p + c * 16;
#pragma unroll
            for (int s = 0; s < A_STEPS; ++s) {
                const int r = (tid >> 2) + s * R_STEP;
                if (r < BM) {
                    const int idx = r * 4 + (c ^ ((r >> 1) & 3));
                    copy16(&A[next][idx], xq + (u64)(row_base + r) * k + gk,
                           row_base + r < m && gk < k);
                }
            }
#pragma unroll
            for (int s = 0; s < B_STEPS; ++s) {
                const int r = (tid >> 2) + s * R_STEP;
                if (r < BN) {
                    const int idx = r * 4 + (c ^ ((r >> 1) & 3));
                    copy16(&B[next][idx], (const i8*)w + (u64)(col_base + r) * k + gk,
                           col_base + r < n && gk < k);
                }
            }
            if (GSHIFT == 5 || next)
                scales[next][0].template load_async<BLOCK>(xs, ws, row_base, col_base, m, n, p >> GSHIFT);
            if (GSHIFT == 5 && p + 32 < k)
                scales[next][1].template load_async<BLOCK>(xs, ws, row_base, col_base, m, n, (p >> 5) + 1);
        }
        advance_tile();
        if (!tile) continue;
        const int cur = next ^ 1;
        auto* As = A[cur];
        auto* Bs = B[cur];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (GSHIFT == 5 && (tile - 1) * 2 + ks >= groups_per_row) break;
            const int c_base = ks << 1;
            loop.step(f_acc, As, Bs, scales[cur][GSHIFT == 5 ? ks : 0],
                      warp_m, warp_n, lane, c_base, s_row, s_col, cur && ks == 1);
        }
        syncthreads(); // All warps must finish reading before stage reuse.
    }

    float* y_f32 = (float*)y_ptr;
    u16* y_f16 = (u16*)y_ptr;
#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = gc_col0 + in * 8;
        const int c1 = c0 + 1;
        const float b0 = (flags & FLAG_BIAS) && c0 < n ? bias[c0] : 0.0f;
        const float b1 = (flags & FLAG_BIAS) && c1 < n ? bias[c1] : 0.0f;
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const int r0 = row_base + warp_m * (16 * M_TILES) + im * 16 + group_id;
            const int r1 = r0 + 8;
            if (r0 < m) {
                const u64 base = (u64)r0 * n;
                if (c0 < n) {
                    float v = apply_epilogue(f_acc[im][in][0], flags, b0);
                    if (Y_IS_F16) y_f16[base + c0] = gemm_half(v, flags, c0, n);
                    else y_f32[base + c0] = v;
                }
                if (c1 < n) {
                    float v = apply_epilogue(f_acc[im][in][1], flags, b1);
                    if (Y_IS_F16) y_f16[base + c1] = gemm_half(v, flags, c1, n);
                    else y_f32[base + c1] = v;
                }
            }
            if (r1 < m) {
                const u64 base = (u64)r1 * n;
                if (c0 < n) {
                    float v = apply_epilogue(f_acc[im][in][2], flags, b0);
                    if (Y_IS_F16) y_f16[base + c0] = gemm_half(v, flags, c0, n);
                    else y_f32[base + c0] = v;
                }
                if (c1 < n) {
                    float v = apply_epilogue(f_acc[im][in][3], flags, b1);
                    if (Y_IS_F16) y_f16[base + c1] = gemm_half(v, flags, c1, n);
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

extern "C" __global__ __attribute__((launch_bounds(256, 2))) void gemm_int8_tc_g32_64x128(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, false, 2, 128>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ __attribute__((launch_bounds(256, 2))) void gemm_int8_tc_g32_128x128(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, false, 4, 128>(xq, xs, w, ws, y, bias, m, n, k, flags);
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

extern "C" __global__ __attribute__((launch_bounds(256, 2))) void gemm_int8_tc_g32_64x128_f16out(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    u16* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, true, 2, 128>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ __attribute__((launch_bounds(256, 2))) void gemm_int8_tc_g32_128x128_f16out(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    u16* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, true, 4, 128>(xq, xs, w, ws, y, bias, m, n, k, flags);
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
    gemm_int8_tc_impl<7, false, 1>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ __attribute__((launch_bounds(128, 2))) void gemm_int8_tc_g128_128x64(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<7, false, 4, 64>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_int8_tc_g32_32x64(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, false, 1>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_int8_tc_g32_32x32(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, false, 1, 32>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_int8_tc_g32_64x32(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, false, 2, 32>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ __attribute__((launch_bounds(128, 2))) void gemm_int8_tc_g32_128x64(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, false, 4, 64>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

extern "C" __global__ void gemm_int8_tc_g32_f16out_32x64(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ w,
    const float* __restrict__ ws,
    u16* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_int8_tc_impl<5, true, 1>(xq, xs, w, ws, y, bias, m, n, k, flags);
}

// ============================================================================
// 3. Ternary 2-bit Tensor Core GEMM (BM=64, BN=64, BK=64, 4 warps = 128 threads)
//    16 two-bit codes per u32, code-1 in {-1, 0, +1}, group=128.
// ============================================================================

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

template <int M_TILES>
__device__ __forceinline__ void gemm_ternary_tc_impl(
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

    const int row_base = bid_y() * (32 * M_TILES);
    const int col_base = bid_x() * 64;
    if (row_base >= m || col_base >= n) return;

    __shared__ u32x4 As[128 * M_TILES];
    __shared__ u32x4 Bs[256]; // 4096 B

    float f_acc[M_TILES][4][4];
#pragma unroll
    for (int im = 0; im < M_TILES; ++im) {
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
    const int gr_row0 = row_base + warp_m * (16 * M_TILES) + group_id;
    const int gc_col0 = col_base + warp_n * 32 + tid4 * 2;

    __shared__ ScaleTile<M_TILES, 64> scales;
    for (int g = 0; g < groups_per_row; ++g) {
        scales.load(xs, ws, row_base, col_base, m, n, g);
        i32 i_acc[M_TILES][4][4];
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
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
                if (step < M_TILES) As[r * 4 + swiz] = (gr < m) ? *(const u32x4*)(xq + (u64)gr * k + gk)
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
                u32 a_frag[M_TILES][4];
#pragma unroll
                for (int im = 0; im < M_TILES; ++im) {
                    const int ar = warp_m * (16 * M_TILES) + im * 16 + (lane & 15);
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
                    for (int im = 0; im < M_TILES; ++im) {
                        mma_m16n8k32_s8(
                            i_acc[im][in][0], i_acc[im][in][1], i_acc[im][in][2], i_acc[im][in][3],
                            a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                            b0, b1);
                    }
                }
            }
            syncthreads();
        }

        accumulate_group<7>(f_acc, i_acc, scales, gr_row0 - row_base, gc_col0 - col_base);
        syncthreads();
    }

#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = gc_col0 + in * 8;
        const int c1 = c0 + 1;
        const float b0 = (flags & FLAG_BIAS) && c0 < n ? bias[c0] : 0.0f;
        const float b1 = (flags & FLAG_BIAS) && c1 < n ? bias[c1] : 0.0f;
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const int r0 = row_base + warp_m * (16 * M_TILES) + im * 16 + group_id;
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

extern "C" __global__ void gemm_ternary_tc(
    const i8* __restrict__ xq,
    const float* __restrict__ xs,
    const u32* __restrict__ codes,
    const float* __restrict__ ws,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m, int n, int k, int flags)
{
    gemm_ternary_tc_impl<2>(xq, xs, codes, ws, y, bias, m, n, k, flags);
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
    gemm_ternary_tc_impl<1>(xq, xs, codes, ws, y, bias, m, n, k, flags);
}

// ============================================================================
// 4. Whisper Bidirectional FlashAttention-2 on Tensor Cores (hd = 64)
//    BQ = 64 (4 warps x 16 rows), BK = 32, register-resident softmax.
// ============================================================================
__device__ __forceinline__ void fa2_cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void fa2_cp_wait0() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

// Whisper hd=64 non-causal FlashAttention-2 reading packed F16 QKV [t, 3*d] directly.
// When `bias_log != 0.0f`, adds `bias_log` (in natural log units) to every key in
// `[bias_first, bias_end)` before softmax (`silence::Counts`).
extern "C" __global__ __attribute__((launch_bounds(128, 4))) void flash_attn_f16_tc(
    const u16* __restrict__ qkv_f16,
    float* __restrict__ out,
    int t, int d, int heads,
    int bias_first, int bias_end, float bias_log)
{
    constexpr int BC = 32;
    constexpr int KV_STEPS = (BC * 8) / 128;
    constexpr int KT_TILES = BC / 8;
    constexpr int KS_STEPS = BC / 16;

    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int head = bid_y();
    const int q_block = bid_x() * 64;
    if (q_block >= t || head >= heads) return;

    const float LOG2E = 1.4426950408889634f;
    const int qkv_stride_elems = 3 * d;
    const int head_off_elems = head * 64;
    const int k_off_elems = d + head_off_elems;
    const int v_off_elems = 2 * d + head_off_elems;

    __shared__ u32x4 k_smem[2][BC * 8];
    __shared__ u32x4 v_smem[2][BC * 8];
    // Q occupies both K stages until all warps have loaded their fragments.

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int idx = tid + step * 128;
        const int r = idx >> 3;
        const int c = idx & 7;
        const int gq = q_block + r;
        u32x4 qv = {0u, 0u, 0u, 0u};
        if (gq < t) {
            qv = *(const u32x4*)(qkv_f16 + (u64)gq * qkv_stride_elems + head_off_elems + (c << 3));
        }
        k_smem[r / BC][(r % BC) * 8 + (c ^ (r & 7))] = qv;
    }
    syncthreads();

    u32 q_frag[4][4];
    const int q_warp_base = wid * 16;
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        const int r = q_warp_base + (lane & 15);
        const int c = (kd << 1) + (lane >> 4);
        ldmatrix_x4(smem_u32(&k_smem[r / BC][(r % BC) * 8 + (c ^ (r & 7))]),
                    q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3]);
    }
    syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m_row[2] = {-1e30f, -1e30f};
    float l_row[2] = {0.0f, 0.0f};
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const float neg_inf = bits_to_f32(0xff800000u);
    const int n_tiles = (t + BC - 1) / BC;

    auto load_kv_stage = [&](int stage, int k_tile) {
#pragma unroll
        for (int step = 0; step < KV_STEPS; ++step) {
            const int idx = tid + step * 128;
            const int r = idx >> 3;
            const int c = idx & 7;
            const int gk = k_tile + r;
            const int swiz = c ^ (r & 7);
            const bool ok = (gk < t);
            copy16(&k_smem[stage][r * 8 + swiz],
                   qkv_f16 + (u64)gk * qkv_stride_elems + k_off_elems + (c << 3), ok);
            copy16(&v_smem[stage][r * 8 + swiz],
                   qkv_f16 + (u64)gk * qkv_stride_elems + v_off_elems + (c << 3), ok);
        }
        fa2_cp_commit();
    };

    if (n_tiles > 0) {
        load_kv_stage(0, 0);
        fa2_cp_wait0();
        syncthreads();
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int k_tile = tile * BC;
        const int cur = tile & 1;
        if (tile + 1 < n_tiles) {
            load_kv_stage(cur ^ 1, k_tile + BC);
        }

        float s_acc[KT_TILES][4];
#pragma unroll
        for (int kt = 0; kt < KT_TILES; ++kt) {
            s_acc[kt][0] = 0.0f; s_acc[kt][1] = 0.0f; s_acc[kt][2] = 0.0f; s_acc[kt][3] = 0.0f;
        }
#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
#pragma unroll
            for (int kt = 0; kt < KT_TILES; ++kt) {
                const int br = kt * 8 + (lane & 7);
                const int bc = (kd << 1) + ((lane >> 3) & 1);
                u32 b0, b1;
                ldmatrix_x2(smem_u32(&k_smem[cur][br * 8 + (bc ^ (br & 7))]), b0, b1);
                mma_m16n8k16_f16(s_acc[kt][0], s_acc[kt][1], s_acc[kt][2], s_acc[kt][3],
                                 q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                                 b0, b1);
            }
        }

        const bool full_tile = (k_tile + BC <= t);
        const bool tile_has_bias =
            (bias_log != 0.0f) && (k_tile + BC > bias_first) && (k_tile < bias_end);
        float tmax0 = neg_inf, tmax1 = neg_inf;
#pragma unroll
        for (int kt = 0; kt < KT_TILES; ++kt) {
            if (tile_has_bias) {
                const int key0 = k_tile + kt * 8 + tid4 * 2;
                if (key0 >= bias_first && key0 < bias_end) {
                    s_acc[kt][0] += bias_log;
                    s_acc[kt][2] += bias_log;
                }
                if (key0 + 1 >= bias_first && key0 + 1 < bias_end) {
                    s_acc[kt][1] += bias_log;
                    s_acc[kt][3] += bias_log;
                }
            }
            if (!full_tile) {
                const int key0 = k_tile + kt * 8 + tid4 * 2;
                if (key0 >= t) { s_acc[kt][0] = neg_inf; s_acc[kt][2] = neg_inf; }
                if (key0 + 1 >= t) { s_acc[kt][1] = neg_inf; s_acc[kt][3] = neg_inf; }
            }
            tmax0 = fmaxf_fast(tmax0, fmaxf_fast(s_acc[kt][0], s_acc[kt][1]));
            tmax1 = fmaxf_fast(tmax1, fmaxf_fast(s_acc[kt][2], s_acc[kt][3]));
        }
        tmax0 = fmaxf_fast(tmax0, shfl_bfly_f32(tmax0, 1));
        tmax0 = fmaxf_fast(tmax0, shfl_bfly_f32(tmax0, 2));
        tmax1 = fmaxf_fast(tmax1, shfl_bfly_f32(tmax1, 1));
        tmax1 = fmaxf_fast(tmax1, shfl_bfly_f32(tmax1, 2));

        const float m_new0 = (tile == 0) ? tmax0 : fmaxf_fast(m_row[0], tmax0);
        const float m_new1 = (tile == 0) ? tmax1 : fmaxf_fast(m_row[1], tmax1);
        const float alpha0 = (tile == 0) ? 0.0f : exp2f_fast((m_row[0] - m_new0) * LOG2E);
        const float alpha1 = (tile == 0) ? 0.0f : exp2f_fast((m_row[1] - m_new1) * LOG2E);
        if (tile > 0 && warp_any(alpha0 != 1.f || alpha1 != 1.f)) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
        }
        l_row[0] *= alpha0; l_row[1] *= alpha1;
        m_row[0] = m_new0; m_row[1] = m_new1;

        float l_t0 = 0.0f, l_t1 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < KS_STEPS; ++ks) {
            const int kt0 = ks * 2, kt1 = kt0 + 1;
            float p00, p01, p02, p03, p10, p11, p12, p13;
            if (full_tile) {
                p00 = exp2f_fast((s_acc[kt0][0] - m_new0) * LOG2E);
                p01 = exp2f_fast((s_acc[kt0][1] - m_new0) * LOG2E);
                p02 = exp2f_fast((s_acc[kt0][2] - m_new1) * LOG2E);
                p03 = exp2f_fast((s_acc[kt0][3] - m_new1) * LOG2E);
                p10 = exp2f_fast((s_acc[kt1][0] - m_new0) * LOG2E);
                p11 = exp2f_fast((s_acc[kt1][1] - m_new0) * LOG2E);
                p12 = exp2f_fast((s_acc[kt1][2] - m_new1) * LOG2E);
                p13 = exp2f_fast((s_acc[kt1][3] - m_new1) * LOG2E);
            } else {
                const int k0a = k_tile + kt0 * 8 + tid4 * 2;
                const int k1a = k_tile + kt1 * 8 + tid4 * 2;
                p00 = (k0a < t) ? exp2f_fast((s_acc[kt0][0] - m_new0) * LOG2E) : 0.0f;
                p01 = (k0a + 1 < t) ? exp2f_fast((s_acc[kt0][1] - m_new0) * LOG2E) : 0.0f;
                p02 = (k0a < t) ? exp2f_fast((s_acc[kt0][2] - m_new1) * LOG2E) : 0.0f;
                p03 = (k0a + 1 < t) ? exp2f_fast((s_acc[kt0][3] - m_new1) * LOG2E) : 0.0f;
                p10 = (k1a < t) ? exp2f_fast((s_acc[kt1][0] - m_new0) * LOG2E) : 0.0f;
                p11 = (k1a + 1 < t) ? exp2f_fast((s_acc[kt1][1] - m_new0) * LOG2E) : 0.0f;
                p12 = (k1a < t) ? exp2f_fast((s_acc[kt1][2] - m_new1) * LOG2E) : 0.0f;
                p13 = (k1a + 1 < t) ? exp2f_fast((s_acc[kt1][3] - m_new1) * LOG2E) : 0.0f;
            }
            l_t0 += (p00 + p01) + (p10 + p11);
            l_t1 += (p02 + p03) + (p12 + p13);
            u32 pf0 = pack_f16x2(p00, p01);
            u32 pf1 = pack_f16x2(p02, p03);
            u32 pf2 = pack_f16x2(p10, p11);
            u32 pf3 = pack_f16x2(p12, p13);
            const int vr = ks * 16 + (lane & 15);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                u32 v0, v1;
                ldmatrix_x2_trans(smem_u32(&v_smem[cur][vr * 8 + (dt ^ (vr & 7))]), v0, v1);
                mma_m16n8k16_f16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                 pf0, pf1, pf2, pf3, v0, v1);
            }
        }
        l_t0 += shfl_bfly_f32(l_t0, 1); l_t0 += shfl_bfly_f32(l_t0, 2);
        l_t1 += shfl_bfly_f32(l_t1, 1); l_t1 += shfl_bfly_f32(l_t1, 2);
        l_row[0] += l_t0; l_row[1] += l_t1;
        if (tile + 1 < n_tiles) {
            fa2_cp_wait0();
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
//    One warp per query, with four keys per online softmax update.
//    Keep the inputs and probabilities in FP32 through the value product.
// ============================================================================
template <int HD>
__device__ __forceinline__ void relative_attention(
    const float* __restrict__ qkv,
    const float* __restrict__ pos,
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    float* __restrict__ out,
    const int* lengths, int width, int heads, int reach, float scale, int chunk, int left_chunks)
{
    const int hd = HD ? HD : width;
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

    float qu[HD ? HD / 32 : 16], qv[HD ? HD / 32 : 16], o_acc[HD ? HD / 32 : 16];
    for (int e = lane, s = 0; e < hd && s < 16; e += 32, ++s) {
        const float qval = qkv[(u64)q_row * qkv_stride + head_off + e];
        qu[s] = qval + bias_u[head_off + e];
        qv[s] = qval + bias_v[head_off + e];
        o_acc[s] = 0.0f;
    }

    int k_lo = 0;
    int k_hi = t;
    if (chunk > 0) {
        const int own = q_row / chunk;
        const int c0 = (own > left_chunks) ? (own - left_chunks) : 0;
        k_lo = c0 * chunk;
        const int hi = (own + 1) * chunk;
        if (hi < k_hi) k_hi = hi;
    }
    float m_i = bits_to_f32(0xff800000u);
    float l_i = 0.0f;
    constexpr int TILE = 4;
    for (int start = k_lo; start < k_hi; start += TILE) {
        float scores[TILE];
        float next = m_i;
        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            const int j = start + r;
            float score = bits_to_f32(0xff800000u);
            if (j < k_hi) {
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
                score = (c_dot + p_dot) * scale;
            }
            scores[r] = score;
            next = fmaxf_fast(next, score);
        }
        const float alpha = expf_accurate(m_i - next);
        l_i *= alpha;
        m_i = next;
        if (warp_any(alpha != 1.f)) {
            for (int e = lane, s = 0; e < hd; e += 32, ++s) o_acc[s] *= alpha;
        }
        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            const int j = start + r;
            if (j < k_hi) {
                const float p = expf_accurate(scores[r] - next);
                l_i += p;
                for (int e = lane, s = 0; e < hd; e += 32, ++s)
                    o_acc[s] += p * qkv[(u64)j * qkv_stride + v_off + e];
            }
        }
    }
    const float inv_l = (l_i > 0.0f) ? div_rn(1.0f, l_i) : 0.0f;
    for (int e = lane, s = 0; e < hd && s < 16; e += 32, ++s) {
        out[(u64)q_row * d + head_off + e] = o_acc[s] * inv_l;
    }
}

extern "C" __global__ void rel_pos_flash_attn_gen(
    const float* __restrict__ qkv,
    const float* __restrict__ pos,
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    float* __restrict__ out,
    const int* lengths, int hd, int heads, int reach, float scale, int chunk, int left_chunks)
{
    relative_attention<0>(qkv, pos, bias_u, bias_v, out, lengths, hd, heads, reach, scale, chunk, left_chunks);
}

extern "C" __global__ void rel_pos_flash_attn_hd64(
    const float* __restrict__ qkv,
    const float* __restrict__ pos,
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    float* __restrict__ out,
    const int* lengths, int hd, int heads, int reach, float scale, int chunk, int left_chunks)
{
    relative_attention<64>(qkv, pos, bias_u, bias_v, out, lengths, hd, heads, reach, scale, chunk, left_chunks);
}

__device__ __forceinline__ u32 f32_to_tf32_bits(float x) {
    u32 r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_3xtf32_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    u32 ah0, u32 ah1, u32 ah2, u32 ah3,
    u32 al0, u32 al1, u32 al2, u32 al3,
    u32 bh0, u32 bh1, u32 bl0, u32 bl1)
{
    mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
    mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
    mma_m16n8k8_tf32(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
}

__device__ __forceinline__ void store_f32x4_nc_or_zero(float* dst, const float* src, bool valid) {
    if (valid) {
        const f32x4 v = ld_global_f32x4(src);
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    } else {
        dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f;
    }
}

extern "C" __global__ void rel_pos_flash_attn_hd128(
    const float* __restrict__ qkv,
    const float* __restrict__ pos,
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    float* __restrict__ out,
    const int* lengths, int hd_unused, int heads, int reach, float scale, int chunk, int left_chunks)
{
    (void)hd_unused;
    constexpr int BR = 16;
    constexpr int BC = 64;
    constexpr int BK = 16;
    constexpr int KP_STRIDE = 20;
    constexpr int V_STRIDE = 132;
    constexpr int HD = 128;
    const float NEG_INF = bits_to_f32(0xff800000u);

    const int t = lengths[0];
    const int q_len = lengths[1];
    const int head = bid_y();
    const int q0 = bid_x() * BR;
    if (q0 >= q_len || head >= heads) return;

    const int tid = tid_x(); // 256 threads = 8 warps
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int d = heads * HD;
    const int head_off = head * HD;
    const int k_off = d + head_off;
    const int v_off = 2 * d + head_off;
    const int qkv_stride = 3 * d;
    const int positions = 2 * reach + 1;

    __shared__ float Qu[BR][HD];
    __shared__ float Qv[BR][HD];
    __shared__ float S[BR][BC];
    __shared__ float Sp[BR][80];
    __shared__ float m_sm[BR];
    __shared__ float l_sm[BR];
    __shared__ float alpha_sm[BR];
    __shared__ union {
        struct {
            float K[BC][KP_STRIDE];
            float P[80][KP_STRIDE];
        } kp;
        float V[16][V_STRIDE];
    } work;

    if (tid < BR) {
        m_sm[tid] = NEG_INF;
        l_sm[tid] = 0.0f;
        alpha_sm[tid] = 1.0f;
    }
    // 256 threads load 16 rows x 128 cols (2 f32x4 per thread).
    {
        const int col = lane << 2;
        const f32x4 bu = ld_global_nc_f32x4(bias_u + head_off + col);
        const f32x4 bv = ld_global_nc_f32x4(bias_v + head_off + col);
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r = wid + step * 8;
            const int qr = q0 + r;
            if (qr < q_len) {
                const f32x4 qv4 = ld_global_f32x4(qkv + (u64)qr * qkv_stride + head_off + col);
                Qu[r][col + 0] = qv4.x + bu.x; Qu[r][col + 1] = qv4.y + bu.y;
                Qu[r][col + 2] = qv4.z + bu.z; Qu[r][col + 3] = qv4.w + bu.w;
                Qv[r][col + 0] = qv4.x + bv.x; Qv[r][col + 1] = qv4.y + bv.y;
                Qv[r][col + 2] = qv4.z + bv.z; Qv[r][col + 3] = qv4.w + bv.w;
            } else {
                Qu[r][col + 0] = bu.x; Qu[r][col + 1] = bu.y; Qu[r][col + 2] = bu.z; Qu[r][col + 3] = bu.w;
                Qv[r][col + 0] = bv.x; Qv[r][col + 1] = bv.y; Qv[r][col + 2] = bv.z; Qv[r][col + 3] = bv.w;
            }
        }
    }

    int tile_lo = 0;
    int tile_hi = t;
    if (chunk > 0) {
        const int own0 = q0 / chunk;
        const int c0 = (own0 > left_chunks) ? (own0 - left_chunks) : 0;
        tile_lo = c0 * chunk;
        int q_last = q0 + BR - 1;
        if (q_last >= q_len) q_last = q_len - 1;
        const int own1 = q_last / chunk;
        const int hi1 = (own1 + 1) * chunk;
        if (hi1 < tile_hi) tile_hi = hi1;
    }

    // 8 warps own 16 output dims each (2 n8 tiles -> 8 regs of o_acc per thread).
    float o00 = 0.0f, o01 = 0.0f, o02 = 0.0f, o03 = 0.0f;
    float o10 = 0.0f, o11 = 0.0f, o12 = 0.0f, o13 = 0.0f;

    const int ld_j = tid >> 2;        // 0..63
    const int ld_e = (tid & 3) << 2;  // 0, 4, 8, 12
    const int sc_n = wid * 8;         // 8 warps cover 64 K cols (1 n8 tile each!)
    const int sp_n0 = wid * 8;        // warps 0..7 cover 0..63; warps 0..1 also cover 64..79
    const int o_col_base = wid * 16;

    for (int k0 = tile_lo; k0 < tile_hi; k0 += BC) {
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float sp00 = 0.0f, sp01 = 0.0f, sp02 = 0.0f, sp03 = 0.0f;
        float sp10 = 0.0f, sp11 = 0.0f, sp12 = 0.0f, sp13 = 0.0f;
        const int rel_base = reach + k0 - (q0 + BR - 1);

        for (int eb = 0; eb < HD; eb += BK) {
            syncthreads();
            // 256 threads load K[64][16] in 1 step each (no loop!).
            const int gk = k0 + ld_j;
            store_f32x4_nc_or_zero(
                &work.kp.K[ld_j][ld_e],
                qkv + (u64)gk * qkv_stride + k_off + eb + ld_e,
                gk < tile_hi);
            // Load P[80][16] (first 64 threads cover 64..79).
            const int rel0 = ld_j;
            const int ri0 = rel_base + rel0;
            store_f32x4_nc_or_zero(
                &work.kp.P[rel0][ld_e],
                pos + (u64)ri0 * d + head_off + eb + ld_e,
                ri0 >= 0 && ri0 < positions);
            if (ld_j < 16) {
                const int rel1 = 64 + ld_j;
                const int ri1 = rel_base + rel1;
                store_f32x4_nc_or_zero(
                    &work.kp.P[rel1][ld_e],
                    pos + (u64)ri1 * d + head_off + eb + ld_e,
                    rel1 < BR + BC - 1 && ri1 >= 0 && ri1 < positions);
            }
            syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ke = ks * 8;
                const int ek = eb + ke + tid4;
                // Content Q_u @ K^T (1 n8 tile per warp)
                const float u0 = Qu[group][ek], u1 = Qu[group + 8][ek];
                const float u2 = Qu[group][ek + 4], u3 = Qu[group + 8][ek + 4];
                const u32 uhi0 = f32_to_tf32_bits(u0), uhi1 = f32_to_tf32_bits(u1);
                const u32 uhi2 = f32_to_tf32_bits(u2), uhi3 = f32_to_tf32_bits(u3);
                const u32 ulo0 = f32_to_tf32_bits(u0 - bits_to_f32(uhi0));
                const u32 ulo1 = f32_to_tf32_bits(u1 - bits_to_f32(uhi1));
                const u32 ulo2 = f32_to_tf32_bits(u2 - bits_to_f32(uhi2));
                const u32 ulo3 = f32_to_tf32_bits(u3 - bits_to_f32(uhi3));
                {
                    const int kn = sc_n + group;
                    const float kb0 = work.kp.K[kn][ke + tid4];
                    const float kb1 = work.kp.K[kn][ke + tid4 + 4];
                    const u32 bhi0 = f32_to_tf32_bits(kb0), bhi1 = f32_to_tf32_bits(kb1);
                    const u32 blo0 = f32_to_tf32_bits(kb0 - bits_to_f32(bhi0));
                    const u32 blo1 = f32_to_tf32_bits(kb1 - bits_to_f32(bhi1));
                    mma_3xtf32_m16n8k8(sc0, sc1, sc2, sc3,
                        uhi0, uhi1, uhi2, uhi3, ulo0, ulo1, ulo2, ulo3,
                        bhi0, bhi1, blo0, blo1);
                }
                // Position Q_v @ P^T (warps 0..7 do tiles 0..7; warps 0..1 also do tiles 8..9)
                const float v0 = Qv[group][ek], v1 = Qv[group + 8][ek];
                const float v2 = Qv[group][ek + 4], v3 = Qv[group + 8][ek + 4];
                const u32 vhi0 = f32_to_tf32_bits(v0), vhi1 = f32_to_tf32_bits(v1);
                const u32 vhi2 = f32_to_tf32_bits(v2), vhi3 = f32_to_tf32_bits(v3);
                const u32 vlo0 = f32_to_tf32_bits(v0 - bits_to_f32(vhi0));
                const u32 vlo1 = f32_to_tf32_bits(v1 - bits_to_f32(vhi1));
                const u32 vlo2 = f32_to_tf32_bits(v2 - bits_to_f32(vhi2));
                const u32 vlo3 = f32_to_tf32_bits(v3 - bits_to_f32(vhi3));
                {
                    const int pn = sp_n0 + group;
                    const float pb0 = work.kp.P[pn][ke + tid4];
                    const float pb1 = work.kp.P[pn][ke + tid4 + 4];
                    const u32 bhi0 = f32_to_tf32_bits(pb0), bhi1 = f32_to_tf32_bits(pb1);
                    const u32 blo0 = f32_to_tf32_bits(pb0 - bits_to_f32(bhi0));
                    const u32 blo1 = f32_to_tf32_bits(pb1 - bits_to_f32(bhi1));
                    mma_3xtf32_m16n8k8(sp00, sp01, sp02, sp03,
                        vhi0, vhi1, vhi2, vhi3, vlo0, vlo1, vlo2, vlo3,
                        bhi0, bhi1, blo0, blo1);
                }
                if (wid < 2) {
                    const int pn = 64 + wid * 8 + group;
                    const float pb0 = work.kp.P[pn][ke + tid4];
                    const float pb1 = work.kp.P[pn][ke + tid4 + 4];
                    const u32 bhi0 = f32_to_tf32_bits(pb0), bhi1 = f32_to_tf32_bits(pb1);
                    const u32 blo0 = f32_to_tf32_bits(pb0 - bits_to_f32(bhi0));
                    const u32 blo1 = f32_to_tf32_bits(pb1 - bits_to_f32(bhi1));
                    mma_3xtf32_m16n8k8(sp10, sp11, sp12, sp13,
                        vhi0, vhi1, vhi2, vhi3, vlo0, vlo1, vlo2, vlo3,
                        bhi0, bhi1, blo0, blo1);
                }
            }
        }

        {
            const int c = sc_n + tid4 * 2;
            S[group][c + 0]     = sc0; S[group][c + 1]     = sc1;
            S[group + 8][c + 0] = sc2; S[group + 8][c + 1] = sc3;
            Sp[group][c + 0]     = sp00; Sp[group][c + 1]     = sp01;
            Sp[group + 8][c + 0] = sp02; Sp[group + 8][c + 1] = sp03;
            if (wid < 2) {
                const int c2 = 64 + wid * 8 + tid4 * 2;
                Sp[group][c2 + 0]     = sp10; Sp[group][c2 + 1]     = sp11;
                Sp[group + 8][c2 + 0] = sp12; Sp[group + 8][c2 + 1] = sp13;
            }
        }
        syncthreads();

        // 8 warps handle 2 query rows each in parallel!
#pragma unroll
        for (int ir = 0; ir < 2; ++ir) {
            const int r = wid * 2 + ir;
            const int qr = q0 + r;
            int q_lo = tile_lo, q_hi = tile_hi;
            if (chunk > 0) {
                const int own = qr / chunk;
                q_lo = ((own > left_chunks) ? (own - left_chunks) : 0) * chunk;
                q_hi = (own + 1) * chunk; if (q_hi > t) q_hi = t;
            }
            const int c0 = lane;
            const int c1 = lane + 32;
            const int j0 = k0 + c0;
            const int j1 = k0 + c1;
            const float sv0 = (j0 >= q_lo && j0 < q_hi) ? ((S[r][c0] + Sp[r][c0 - r + 15]) * scale) : NEG_INF;
            const float sv1 = (j1 >= q_lo && j1 < q_hi) ? ((S[r][c1] + Sp[r][c1 - r + 15]) * scale) : NEG_INF;
            float rm = fmaxf_fast(sv0, sv1);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov;
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(ov) : "f"(rm), "r"(off));
                rm = fmaxf_fast(rm, ov);
            }
            const float prev_m = m_sm[r];
            const float next = fmaxf_fast(prev_m, rm);
            if (next == NEG_INF) {
                S[r][c0] = 0.0f;
                S[r][c1] = 0.0f;
                if (lane == 0) alpha_sm[r] = 1.0f;
            } else {
                const float alpha = (prev_m == NEG_INF) ? 0.0f : expf_accurate(prev_m - next);
                const float p0 = (sv0 == NEG_INF) ? 0.0f : expf_accurate(sv0 - next);
                const float p1 = (sv1 == NEG_INF) ? 0.0f : expf_accurate(sv1 - next);
                S[r][c0] = p0;
                S[r][c1] = p1;
                const float lsum = warp_sum(p0 + p1);
                if (lane == 0) {
                    l_sm[r] = l_sm[r] * alpha + lsum;
                    m_sm[r] = next;
                    alpha_sm[r] = alpha;
                }
            }
        }
        syncthreads();

        const float a0 = alpha_sm[group];
        const float a1 = alpha_sm[group + 8];
        if (a0 != 1.0f) { o00 *= a0; o01 *= a0; o10 *= a0; o11 *= a0; }
        if (a1 != 1.0f) { o02 *= a1; o03 *= a1; o12 *= a1; o13 *= a1; }

        // Stream V in 4 chunks of 16 x 128 (8.4 KB smem, 2 f32x4 loads per thread!).
        const int vcol = lane << 2;
#pragma unroll
        for (int vc = 0; vc < BC; vc += 16) {
            if (vc > 0) syncthreads();
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int vr = wid + step * 8;
                const int gk = k0 + vc + vr;
                store_f32x4_nc_or_zero(
                    &work.V[vr][vcol],
                    qkv + (u64)gk * qkv_stride + v_off + vcol,
                    gk < tile_hi);
            }
            syncthreads();
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ke = ks * 8;
                const int sk = vc + ke + tid4;
                const float p0 = S[group][sk], p1 = S[group + 8][sk];
                const float p2 = S[group][sk + 4], p3 = S[group + 8][sk + 4];
                const u32 phi0 = f32_to_tf32_bits(p0), phi1 = f32_to_tf32_bits(p1);
                const u32 phi2 = f32_to_tf32_bits(p2), phi3 = f32_to_tf32_bits(p3);
                const u32 plo0 = f32_to_tf32_bits(p0 - bits_to_f32(phi0));
                const u32 plo1 = f32_to_tf32_bits(p1 - bits_to_f32(phi1));
                const u32 plo2 = f32_to_tf32_bits(p2 - bits_to_f32(phi2));
                const u32 plo3 = f32_to_tf32_bits(p3 - bits_to_f32(phi3));
                {
                    const int vc0 = o_col_base + group;
                    const float vb0 = work.V[ke + tid4][vc0];
                    const float vb1 = work.V[ke + tid4 + 4][vc0];
                    const u32 bhi0 = f32_to_tf32_bits(vb0), bhi1 = f32_to_tf32_bits(vb1);
                    const u32 blo0 = f32_to_tf32_bits(vb0 - bits_to_f32(bhi0));
                    const u32 blo1 = f32_to_tf32_bits(vb1 - bits_to_f32(bhi1));
                    mma_3xtf32_m16n8k8(o00, o01, o02, o03,
                        phi0, phi1, phi2, phi3, plo0, plo1, plo2, plo3,
                        bhi0, bhi1, blo0, blo1);
                }
                {
                    const int vc1 = o_col_base + 8 + group;
                    const float vb0 = work.V[ke + tid4][vc1];
                    const float vb1 = work.V[ke + tid4 + 4][vc1];
                    const u32 bhi0 = f32_to_tf32_bits(vb0), bhi1 = f32_to_tf32_bits(vb1);
                    const u32 blo0 = f32_to_tf32_bits(vb0 - bits_to_f32(bhi0));
                    const u32 blo1 = f32_to_tf32_bits(vb1 - bits_to_f32(bhi1));
                    mma_3xtf32_m16n8k8(o10, o11, o12, o13,
                        phi0, phi1, phi2, phi3, plo0, plo1, plo2, plo3,
                        bhi0, bhi1, blo0, blo1);
                }
            }
        }
    }

    const float inv0 = (l_sm[group] > 0.0f) ? div_rn(1.0f, l_sm[group]) : 0.0f;
    const float inv1 = (l_sm[group + 8] > 0.0f) ? div_rn(1.0f, l_sm[group + 8]) : 0.0f;
    const int qr0 = q0 + group;
    const int qr1 = q0 + group + 8;
    const int c0 = o_col_base + tid4 * 2;
    const int c1 = c0 + 8;
    if (qr0 < q_len) {
        float* dst = out + (u64)qr0 * d + head_off;
        dst[c0 + 0] = o00 * inv0; dst[c0 + 1] = o01 * inv0;
        dst[c1 + 0] = o10 * inv0; dst[c1 + 1] = o11 * inv0;
    }
    if (qr1 < q_len) {
        float* dst = out + (u64)qr1 * d + head_off;
        dst[c0 + 0] = o02 * inv1; dst[c0 + 1] = o03 * inv1;
        dst[c1 + 0] = o12 * inv1; dst[c1 + 1] = o13 * inv1;
    }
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
            xs[(u64)g * m + row] = round_scale_if(raw_scale, round_f16);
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
            xs[(u64)g * m + row] = round_scale_if(raw_scale, round_f16);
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

template <bool HAS_RES, int GSHIFT, bool SHARED_INPUT = false, bool SILU = false>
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
    const u64 input = SHARED_INPUT ? 0 : base;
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
                xv = *(const f32x4*)(x_ro + input + col);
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
                xv = *(const f32x4*)((HAS_RES ? x_mut : x_ro) + input + col);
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
                xv = *(const f32x4*)((HAS_RES ? x_mut : x_ro) + input + col);
            }
            const f32x4 wv = *(const f32x4*)(w + col);
            const f32x4 bv = *(const f32x4*)(b + col);
            float y0 = (xv.x - mean) * inv_std * wv.x + bv.x;
            float y1 = (xv.y - mean) * inv_std * wv.y + bv.y;
            float y2 = (xv.z - mean) * inv_std * wv.z + bv.z;
            float y3 = (xv.w - mean) * inv_std * wv.w + bv.w;
            if (SILU) {
                y0 = silu_val(y0);
                y1 = silu_val(y1);
                y2 = silu_val(y2);
                y3 = silu_val(y3);
            }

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
            if (lane == 0) ys[(u64)g * rows + row] = scale;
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
                xv = x_ro[input + col];
            }
            if (it < 8) cached[it] = xv;
            sum += xv;
        }
        const float mean = div_rn(block_sum_256(sum, tid, smem), (float)d);

        float var = 0.0f;
        it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const float xv = (it < 8) ? cached[it] : (HAS_RES ? x_mut : x_ro)[input + (g << 5) + lane];
            const float diff = xv - mean;
            var += diff * diff;
        }
        const float inv_std = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(var, tid, smem), (float)d) + eps));

        it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 5) + lane;
            const float xv = (it < 8) ? cached[it] : (HAS_RES ? x_mut : x_ro)[input + col];
            float yv = (xv - mean) * inv_std * w[col] + b[col];
            if (SILU) yv = silu_val(yv);
            const float peak = warp_max((yv == yv) ? fabsf_fast(yv) : 0.0f);
            const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
            yq[base + col] = quant_scalar(yv, scale, inv, use_inv);
            if (lane == 0) ys[(u64)g * rows + row] = scale;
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

extern "C" __global__ void ln_silu_quant_i8(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    i8* __restrict__ yq,
    float* __restrict__ ys,
    int rows, int d, float eps, int gshift)
{
    if (gshift == 7) {
        ln_quant_i8_impl<false, 7, false, true>(0, x, 0, 0.0f, w, b, yq, ys, rows, d, eps);
    } else {
        ln_quant_i8_impl<false, 5, false, true>(0, x, 0, 0.0f, w, b, yq, ys, rows, d, eps);
    }
}

template <bool FUSE>
__device__ __forceinline__ void residual_ln(
    float* __restrict__ x,
    const float* __restrict__ branch,
    float scale,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows, int d, float eps, float* scratch)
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
        const float value = (x[base + i] - mean) * inv * w[i] + b[i];
        y[base + i] = value;
        if (FUSE) scratch[i] = value;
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
    residual_ln<false>(x, branch, scale, w, b, y, rows, d, eps, nullptr);
}

// The output remains live as the next residual. Stage a second copy on chip
// so the following normalization can read it in group order.
extern "C" __global__ void residual_ln_then_ln_quant_i8(
    float* y, const float* next_w, const float* next_b, i8* yq, float* ys,
    int rows, int d, float eps, int gshift,
    float* x, const float* branch, float scale, const float* w, const float* b)
{
    __shared__ __attribute__((aligned(16))) float scratch[2048];
    residual_ln<true>(x, branch, scale, w, b, y, rows, d, eps, scratch);
    syncthreads();
    if (gshift == 7)
        ln_quant_i8_impl<false, 7, true>(0, scratch, 0, 0, next_w, next_b, yq, ys, rows, d, eps);
    else
        ln_quant_i8_impl<false, 5, true>(0, scratch, 0, 0, next_w, next_b, yq, ys, rows, d, eps);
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

extern "C" __global__ void gather_add_embed_f32(
    const float* __restrict__ conv2,
    const float* __restrict__ embed,
    const u32* __restrict__ row_map,
    const u32* __restrict__ pos_map,
    float* __restrict__ stream,
    int rows, int d)
{
    const int idx = bid_x() * 256 + tid_x();
    const int total = rows * d;
    if (idx >= total) return;
    const int r = idx / d;
    const int c = idx - r * d;
    const u64 s_base = (u64)row_map[r] * (u64)d;
    const u64 p_base = (u64)pos_map[r] * (u64)d;
    stream[idx] = conv2[s_base + (u64)c] + embed[p_base + (u64)c];
}

extern "C" __global__ void gather_embed_ln_f32(
    const float* __restrict__ conv2,
    const float* __restrict__ embed,
    const u32* __restrict__ row_map,
    const u32* __restrict__ pos_map,
    float* __restrict__ stream,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows, int d, float eps)
{
    const int row = bid_x();
    if (row >= rows) return;
    const int tid = tid_x();
    __shared__ float smem[8];

    const u64 dst_base = (u64)row * (u64)d;
    const u64 src_base = (u64)row_map[row] * (u64)d;
    const u64 pos_base = (u64)pos_map[row] * (u64)d;
    float sum = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float v = conv2[src_base + (u64)i] + embed[pos_base + (u64)i];
        stream[dst_base + (u64)i] = v;
        sum += v;
    }
    const float mean = div_rn(block_sum_256(sum, tid, smem), (float)d);

    float var = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float diff = stream[dst_base + (u64)i] - mean;
        var += diff * diff;
    }
    const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(var, tid, smem), (float)d) + eps));

    for (int i = tid; i < d; i += 256) {
        y[dst_base + (u64)i] = (stream[dst_base + (u64)i] - mean) * inv * w[i] + b[i];
    }
}

template <int GSHIFT>
__device__ __forceinline__ void gather_embed_ln_quant_i8_impl(
    const float* __restrict__ conv2,
    const float* __restrict__ embed,
    const u32* __restrict__ row_map,
    const u32* __restrict__ pos_map,
    float* __restrict__ stream,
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
    const int groups = d >> GSHIFT;
    const u64 dst_base = (u64)row * (u64)d;
    const u64 src_base = (u64)row_map[row] * (u64)d;
    const u64 pos_base = (u64)pos_map[row] * (u64)d;
    __shared__ float smem[8];

    if (GSHIFT == 7) {
        float cached[8];
        float sum = 0.0f;
        int it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 7) + (lane << 2);
            f32x4 xv = *(const f32x4*)(conv2 + src_base + (u64)col);
            const f32x4 ev = *(const f32x4*)(embed + pos_base + (u64)col);
            xv.x += ev.x; xv.y += ev.y; xv.z += ev.z; xv.w += ev.w;
            *(f32x4*)(stream + dst_base + (u64)col) = xv;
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
                xv = *(const f32x4*)(stream + dst_base + (u64)col);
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
                xv = *(const f32x4*)(stream + dst_base + (u64)col);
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
            *(u32*)(yq + dst_base + (u64)col) =
                ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
            if (lane == 0) ys[(u64)g * rows + row] = scale;
        }
    } else {
        float cached[8];
        float sum = 0.0f;
        int it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 5) + lane;
            const float xv = conv2[src_base + (u64)col] + embed[pos_base + (u64)col];
            stream[dst_base + (u64)col] = xv;
            if (it < 8) cached[it] = xv;
            sum += xv;
        }
        const float mean = div_rn(block_sum_256(sum, tid, smem), (float)d);

        float var = 0.0f;
        it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const float xv = (it < 8) ? cached[it] : stream[dst_base + (u64)((g << 5) + lane)];
            const float diff = xv - mean;
            var += diff * diff;
        }
        const float inv_std = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(var, tid, smem), (float)d) + eps));

        it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 5) + lane;
            const float xv = (it < 8) ? cached[it] : stream[dst_base + (u64)col];
            const float yv = (xv - mean) * inv_std * w[col] + b[col];
            const float peak = warp_max((yv == yv) ? fabsf_fast(yv) : 0.0f);
            const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
            yq[dst_base + (u64)col] = quant_scalar(yv, scale, inv, use_inv);
            if (lane == 0) ys[(u64)g * rows + row] = scale;
        }
    }
}

extern "C" __global__ void gather_embed_ln_quant_i8(
    const float* __restrict__ conv2,
    const float* __restrict__ embed,
    const u32* __restrict__ row_map,
    const u32* __restrict__ pos_map,
    float* __restrict__ stream,
    const float* __restrict__ w,
    const float* __restrict__ b,
    i8* __restrict__ yq,
    float* __restrict__ ys,
    int rows, int d, float eps, int gshift)
{
    if (gshift == 7) {
        gather_embed_ln_quant_i8_impl<7>(conv2, embed, row_map, pos_map, stream, w, b, yq, ys, rows, d, eps);
    } else {
        gather_embed_ln_quant_i8_impl<5>(conv2, embed, row_map, pos_map, stream, w, b, yq, ys, rows, d, eps);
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
        if (lane == 0) xs[(u64)g * m + row] = scale;
    } else {
        const u64 base = (u64)row * k + ((u64)g << 5) + lane;
        const float y = silu_val(x[base]);
        const float peak = warp_max((y == y) ? fabsf_fast(y) : 0.0f);
        const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
        xq[base] = quant_scalar(y, scale, inv, use_inv);
        if (lane == 0) xs[(u64)g * m + row] = scale;
    }
}

extern "C" __global__ void gelu_quant_i8(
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
        const float y0 = gelu_exact_val(raw.x);
        const float y1 = gelu_exact_val(raw.y);
        const float y2 = gelu_exact_val(raw.z);
        const float y3 = gelu_exact_val(raw.w);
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
        if (lane == 0) xs[(u64)g * m + row] = scale;
    } else {
        const u64 base = (u64)row * k + ((u64)g << 5) + lane;
        const float y = gelu_exact_val(x[base]);
        const float peak = warp_max((y == y) ? fabsf_fast(y) : 0.0f);
        const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
        xq[base] = quant_scalar(y, scale, inv, use_inv);
        if (lane == 0) xs[(u64)g * m + row] = scale;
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
    const int* lengths, int d, int kernel, int pad)
{
    const int t = lengths[0];
    const int channel = bid_x() * 256 + tid_x();
    const int frame = bid_y();
    if (channel >= d || frame >= lengths[1]) return;

    float acc = 0.0f;
    for (int k = 0; k < kernel; ++k) {
        const int src = frame + k - pad;
        if (src >= 0 && src < t) {
            acc += weight[(u64)k * d + channel] * x[(u64)src * d + channel];
        }
    }
    if (bn_scale) {
        const float v = acc * bn_scale[channel] + bn_shift[channel];
        y[(u64)frame * d + channel] = silu_val(v);
    } else {
        y[(u64)frame * d + channel] = bn_shift ? (acc + bn_shift[channel]) : acc;
    }
}

extern "C" __global__ void dw_conv1d_bn_silu_quant_i8(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_shift,
    i8* __restrict__ yq,
    float* __restrict__ ys,
    const int* lengths, int d, int kernel, int pad, int gshift)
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
        if (lane == 0) ys[(u64)g * lengths[1] + frame] = scale;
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
        if (lane == 0) ys[(u64)g * lengths[1] + frame] = scale;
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
// 7. Persistent Cooperative Whisper Decoder Megakernel (sm_80+, 512 threads/CTA)
//    - Row-major coalesced F16 (Q8_0) / F32 (Int8) weight scales (1 sector/warp)
//    - In-CTA LayerNorm -> SMEM & in-CTA FFN F16->Q8 -> SMEM (zero norm/quant grid barriers)
//    - 16 warps/CTA + CTA-striped rows + split-2 K for small n + 1-wave split-K cross-attn
//    - Autonomous multi-step on-GPU Transformers beam-5 search (`wd_beam_megakernel_m5`)
//      with zero-copy prefix-tree KV cache slot history (`kv_slot[beam][pos]`)
// ============================================================================

extern __shared__ __attribute__((aligned(16))) u8 mega_smem[];

#define WD_MAT_BIAS      1
#define WD_MAT_INT8      2
#define WD_MAT_F16_SCALE 4

#define WD_EP_QKV_SCATTER 0
#define WD_EP_RESID_F32   1
#define WD_EP_F16         2
#define WD_EP_GELU_F16    3
#define WD_EP_LOGITS_F32  4

#define WD_BAR_STRIDE_U32 32
#define WD_SMEM_HDR_BYTES 576
#define WD_BEAM_MAX_W     5
#define WD_BEAM_MAX_T     448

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

struct WdBeamState {
    i32 width;
    i32 limit;
    i32 eos;
    i32 prompt_len;
    i32 step;
    i32 n_live;
    i32 n_ended;
    i32 done;
    i32 buf_idx;
    i32 out_len;
    float out_log_prob;
    i32 _pad;
    float live_score[WD_BEAM_MAX_W];
    u32 cur_tokens[WD_BEAM_MAX_W];
    i32 next_n_live;
    i32 next_parent[WD_BEAM_MAX_W];
    u32 next_tok[WD_BEAM_MAX_W];
    float next_score[WD_BEAM_MAX_W];
    i32 new_ended_count;
    i32 new_ended_dst[WD_BEAM_MAX_W];
    i32 new_ended_parent[WD_BEAM_MAX_W];
    u32 new_ended_extra_tok[WD_BEAM_MAX_W];
    float ended_sum[2 * WD_BEAM_MAX_W];
    float ended_rank[2 * WD_BEAM_MAX_W];
    u32 ended_len[2 * WD_BEAM_MAX_W];
    i32 ended_order[2 * WD_BEAM_MAX_W];
    u32 live_tokens[2][WD_BEAM_MAX_W][WD_BEAM_MAX_T];
    u8 kv_slot[2][WD_BEAM_MAX_W][WD_BEAM_MAX_T];
    u32 ended_tokens[2 * WD_BEAM_MAX_W][WD_BEAM_MAX_T];
    u32 out_tokens[WD_BEAM_MAX_T];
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
    u64 x_q8;
    u64 x_qs;
    u64 cross_partial;
    u64 logits_f32;
    u64 suppress_mask;
    u64 beam_scratch;
    u64 beam_out;
    u64 control;
    u64 bars;
    u64 beam_state;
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
    i32 sm_pool_bytes;
    i32 cross_bias_first;
    i32 cross_bias_end;
    float cross_bias_log2;
};
static_assert(sizeof(WdMegaArgs) == 312, "WdMegaArgs size mismatch");

// Kept for downstream sections (CLM, Cohere2, Moonshine).
__device__ __forceinline__ float block_sum_128_fast(float val, int wid, int lane, float* sm4) {
    val = warp_sum(val);
    if (lane == 0) sm4[wid] = val;
    syncthreads();
    const float total = (sm4[0] + sm4[1]) + (sm4[2] + sm4[3]);
    syncthreads();
    return total;
}

__device__ __forceinline__ float wd_block_sum_512(float val, int tid, float* sm16) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    val = warp_sum(val);
    if (lane == 0) sm16[wid] = val;
    syncthreads();
    if (wid == 0) {
        float s = (lane < 16) ? sm16[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) sm16[0] = s;
    }
    syncthreads();
    return sm16[0];
}

__device__ __forceinline__ void wd_grid_sync(u32* bars, int G, u32& bar0, u32& bar1, int& slot) {
    if (slot == 0) {
        bar0 += (u32)G;
        slot = 1;
        grid_barrier_arrive_wait(bars, bar0);
    } else {
        bar1 += (u32)G;
        slot = 0;
        grid_barrier_arrive_wait(bars + WD_BAR_STRIDE_U32, bar1);
    }
}

__device__ __forceinline__ i32 wd_f32_order_key(float x) {
    const i32 bits = (i32)f32_to_bits(x);
    const u32 mask = (u32)(bits >> 31) >> 1;
    return bits ^ (i32)mask;
}
__device__ __forceinline__ bool wd_f32_gt(float a, float b) {
    return wd_f32_order_key(a) > wd_f32_order_key(b);
}
__device__ __forceinline__ bool wd_f32_ge(float a, float b) {
    return wd_f32_order_key(a) >= wd_f32_order_key(b);
}
__device__ __forceinline__ bool wd_f32_le(float a, float b) {
    return wd_f32_order_key(a) <= wd_f32_order_key(b);
}

// One-time load-time scale transposes: [groups, n] f32 -> [n, groups] f16/f32.
extern "C" __global__ void wd_transpose_scales_f16(
    const float* __restrict__ src, u16* __restrict__ dst, int groups, int n)
{
    const int idx = bid_x() * 256 + tid_x();
    const int total = n * groups;
    if (idx >= total) return;
    const int row = idx / groups;
    const int g = idx - row * groups;
    dst[idx] = f32_to_f16_bits(src[(u64)g * (u64)n + (u64)row]);
}

extern "C" __global__ void wd_transpose_scales_f32(
    const float* __restrict__ src, float* __restrict__ dst, int groups, int n)
{
    const int idx = bid_x() * 256 + tid_x();
    const int total = n * groups;
    if (idx >= total) return;
    const int row = idx / groups;
    const int g = idx - row * groups;
    dst[idx] = src[(u64)g * (u64)n + (u64)row];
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

// In-CTA LayerNorm -> SMEM (all m beams, 512 threads/CTA, zero global barrier!).
__device__ __noinline__ void wd_mega_ln_smem(
    u64 x_f32_ptr,
    u64 w_ptr,
    u64 b_ptr,
    float eps,
    i8* sm_xq,
    float* sm_xs,
    u16* sm_xf16,
    int q_gshift,
    int m,
    int d,
    int tid,
    int wid,
    int lane,
    float* sm16)
{
    const f32x4* w4 = (const f32x4*)w_ptr;
    const f32x4* b4 = (const f32x4*)b_ptr;
    const int d4 = d >> 2;
    const float inv_d = div_rn(1.0f, (float)d);
    const bool single_pass = (d4 <= 512 && (d4 & 31) == 0);

    for (int bi = 0; bi < m; ++bi) {
        const float* row = (const float*)x_f32_ptr + (u64)bi * (u64)d;
        f32x4 reg = {0.0f, 0.0f, 0.0f, 0.0f};
        float sum = 0.0f;
        if (single_pass) {
            if (tid < d4) {
                reg = ld_global_f32x4(row + (tid << 2));
                sum = (reg.x + reg.y) + (reg.z + reg.w);
            }
        } else {
            for (int idx = tid; idx < d4; idx += 512) {
                const f32x4 v = ld_global_f32x4(row + (idx << 2));
                sum += (v.x + v.y) + (v.z + v.w);
            }
        }
        const float mean = wd_block_sum_512(sum, tid, sm16) * inv_d;

        float var = 0.0f;
        if (single_pass) {
            if (tid < d4) {
                const float d0 = reg.x - mean;
                const float d1 = reg.y - mean;
                const float d2 = reg.z - mean;
                const float d3 = reg.w - mean;
                var = fma_rn(d0, d0, fma_rn(d1, d1, fma_rn(d2, d2, d3 * d3)));
            }
        } else {
            for (int idx = tid; idx < d4; idx += 512) {
                const f32x4 v = ld_global_f32x4(row + (idx << 2));
                const float d0 = v.x - mean;
                const float d1 = v.y - mean;
                const float d2 = v.z - mean;
                const float d3 = v.w - mean;
                var = fma_rn(d0, d0, fma_rn(d1, d1, fma_rn(d2, d2, fma_rn(d3, d3, var))));
            }
        }
        const float inv_std = div_rn(1.0f, sqrtf_rn(wd_block_sum_512(var, tid, sm16) * inv_d + eps));

        if (q_gshift == 5) {
            const int groups = d >> 5;
            i8* dst_q = sm_xq + bi * d;
            float* dst_s = sm_xs + bi * groups;
            if (single_pass) {
                if (tid < d4) {
                    const f32x4 wv = ld_global_nc_f32x4(w4 + tid);
                    const f32x4 bv = ld_global_nc_f32x4(b4 + tid);
                    const float y0 = fma_rn((reg.x - mean) * inv_std, wv.x, bv.x);
                    const float y1 = fma_rn((reg.y - mean) * inv_std, wv.y, bv.y);
                    const float y2 = fma_rn((reg.z - mean) * inv_std, wv.z, bv.z);
                    const float y3 = fma_rn((reg.w - mean) * inv_std, wv.w, bv.w);
                    const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
                    const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
                    const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
                    const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
                    float peak = fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3));
                    peak = fmaxf_fast(peak, shfl_bfly_f32(peak, 4));
                    peak = fmaxf_fast(peak, shfl_bfly_f32(peak, 2));
                    peak = fmaxf_fast(peak, shfl_bfly_f32(peak, 1));
                    const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
                    const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
                    const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
                    const i8 q0 = quant_scalar(y0, sc, inv, use_inv);
                    const i8 q1 = quant_scalar(y1, sc, inv, use_inv);
                    const i8 q2 = quant_scalar(y2, sc, inv, use_inv);
                    const i8 q3 = quant_scalar(y3, sc, inv, use_inv);
                    *(u32*)(dst_q + (tid << 2)) =
                        ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
                    if ((lane & 7) == 0) dst_s[tid >> 3] = sc;
                }
            } else {
                const float* wf = (const float*)w_ptr;
                const float* bf = (const float*)b_ptr;
                for (int g = wid; g < groups; g += 16) {
                    const int col = (g << 5) + lane;
                    const float y = fma_rn((ld_global_f32(row + col) - mean) * inv_std,
                                           ld_global_nc_f32(wf + col),
                                           ld_global_nc_f32(bf + col));
                    const float peak = warp_max((y == y) ? fabsf_fast(y) : 0.0f);
                    const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
                    const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
                    const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
                    dst_q[col] = quant_scalar(y, sc, inv, use_inv);
                    if (lane == 0) dst_s[g] = sc;
                }
            }
        } else if (q_gshift == 7) {
            const int groups = d >> 7;
            i8* dst_q = sm_xq + bi * d;
            float* dst_s = sm_xs + bi * groups;
            for (int g = wid; g < groups; g += 16) {
                const int col = (g << 7) + (lane << 2);
                const int idx = col >> 2;
                const f32x4 v = (single_pass && idx == tid) ? reg : ld_global_f32x4(row + col);
                const f32x4 wv = ld_global_nc_f32x4(w4 + idx);
                const f32x4 bv = ld_global_nc_f32x4(b4 + idx);
                const float y0 = fma_rn((v.x - mean) * inv_std, wv.x, bv.x);
                const float y1 = fma_rn((v.y - mean) * inv_std, wv.y, bv.y);
                const float y2 = fma_rn((v.z - mean) * inv_std, wv.z, bv.z);
                const float y3 = fma_rn((v.w - mean) * inv_std, wv.w, bv.w);
                const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
                const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
                const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
                const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
                const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
                const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
                const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
                const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
                const i8 q0 = quant_scalar(y0, sc, inv, use_inv);
                const i8 q1 = quant_scalar(y1, sc, inv, use_inv);
                const i8 q2 = quant_scalar(y2, sc, inv, use_inv);
                const i8 q3 = quant_scalar(y3, sc, inv, use_inv);
                *(u32*)(dst_q + col) =
                    ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
                if (lane == 0) dst_s[g] = sc;
            }
        } else {
            u32x2* dst = (u32x2*)(sm_xf16 + bi * d);
            if (single_pass) {
                if (tid < d4) {
                    const f32x4 wv = ld_global_nc_f32x4(w4 + tid);
                    const f32x4 bv = ld_global_nc_f32x4(b4 + tid);
                    const float y0 = fma_rn((reg.x - mean) * inv_std, wv.x, bv.x);
                    const float y1 = fma_rn((reg.y - mean) * inv_std, wv.y, bv.y);
                    const float y2 = fma_rn((reg.z - mean) * inv_std, wv.z, bv.z);
                    const float y3 = fma_rn((reg.w - mean) * inv_std, wv.w, bv.w);
                    dst[tid] = {pack_f16x2(y0, y1), pack_f16x2(y2, y3)};
                }
            } else {
                for (int idx = tid; idx < d4; idx += 512) {
                    const f32x4 v = ld_global_f32x4(row + (idx << 2));
                    const f32x4 wv = ld_global_nc_f32x4(w4 + idx);
                    const f32x4 bv = ld_global_nc_f32x4(b4 + idx);
                    const float y0 = fma_rn((v.x - mean) * inv_std, wv.x, bv.x);
                    const float y1 = fma_rn((v.y - mean) * inv_std, wv.y, bv.y);
                    const float y2 = fma_rn((v.z - mean) * inv_std, wv.z, bv.z);
                    const float y3 = fma_rn((v.w - mean) * inv_std, wv.w, bv.w);
                    dst[idx] = {pack_f16x2(y0, y1), pack_f16x2(y2, y3)};
                }
            }
        }
    }
    syncthreads();
}

__device__ __forceinline__ void wd_mega_stage_q8_to_smem(
    u64 src_q8_ptr, u64 src_qs_ptr,
    i8* sm_xq, float* sm_xs,
    int m, int k, int gshift, int tid)
{
    const i8* src_q = (const i8*)src_q8_ptr;
    const float* src_s = (const float*)src_qs_ptr;
    const int total16 = (m * k) >> 4;
    for (int i = tid; i < total16; i += 512) {
        *(u32x4*)(sm_xq + (i << 4)) = ld_global_u32x4(src_q + (i << 4));
    }
    const int total_g = m * (k >> gshift);
    for (int g = tid; g < total_g; g += 512) {
        sm_xs[g] = ld_global_f32(src_s + g);
    }
    syncthreads();
}

__device__ __forceinline__ void wd_mega_stage_f16_to_smem(
    u64 src_f16_ptr, u16* sm_xf16, int m, int k, int tid)
{
    const u16* src = (const u16*)src_f16_ptr;
    const int total8 = (m * k) >> 3;
    for (int i = tid; i < total8; i += 512) {
        *(u32x4*)(sm_xf16 + (i << 3)) = ld_global_u32x4(src + (i << 3));
    }
    syncthreads();
}

// In-CTA F16 -> Q8 quantization straight into SMEM (eliminates global quant pass & grid barrier!).
__device__ __noinline__ void wd_mega_quant_f16_to_smem(
    u64 src_f16_ptr, i8* sm_xq, float* sm_xs,
    int m, int k, int gshift, int tid, int wid, int lane)
{
    const u16* src = (const u16*)src_f16_ptr;
    const int groups = k >> gshift;
    const int total_groups = m * groups;
    if (gshift == 5) {
        const int sub_id = tid >> 3;
        const int sub_lane = tid & 7;
        for (int base = 0; base < total_groups; base += 64) {
            const int job = base + sub_id;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (job < total_groups) {
                const u64 off = ((u64)job << 5) + ((u64)sub_lane << 2);
                const u32x2 p = ld_global_u32x2(src + off);
                wd_unpack_f16x2(p.x, v0, v1);
                wd_unpack_f16x2(p.y, v2, v3);
            }
            const float m0 = (v0 == v0) ? fabsf_fast(v0) : 0.0f;
            const float m1 = (v1 == v1) ? fabsf_fast(v1) : 0.0f;
            const float m2 = (v2 == v2) ? fabsf_fast(v2) : 0.0f;
            const float m3 = (v3 == v3) ? fabsf_fast(v3) : 0.0f;
            float mx = fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3));
            mx = fmaxf_fast(mx, shfl_bfly_f32(mx, 4));
            mx = fmaxf_fast(mx, shfl_bfly_f32(mx, 2));
            mx = fmaxf_fast(mx, shfl_bfly_f32(mx, 1));
            if (job < total_groups) {
                const float sc = (mx > 0.0f) ? div_rn(mx, 127.0f) : 1.0f;
                const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
                const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
                const i8 q0 = quant_scalar(v0, sc, inv, use_inv);
                const i8 q1 = quant_scalar(v1, sc, inv, use_inv);
                const i8 q2 = quant_scalar(v2, sc, inv, use_inv);
                const i8 q3 = quant_scalar(v3, sc, inv, use_inv);
                const int dst_off = (job << 5) + (sub_lane << 2);
                *(u32*)(sm_xq + dst_off) =
                    ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
                if (sub_lane == 0) sm_xs[job] = sc;
            }
        }
    } else {
        for (int job = wid; job < total_groups; job += 16) {
            const u64 off = ((u64)job << 7) + ((u64)lane << 2);
            const u32x2 p = ld_global_u32x2(src + off);
            float v0, v1, v2, v3;
            wd_unpack_f16x2(p.x, v0, v1);
            wd_unpack_f16x2(p.y, v2, v3);
            const float m0 = (v0 == v0) ? fabsf_fast(v0) : 0.0f;
            const float m1 = (v1 == v1) ? fabsf_fast(v1) : 0.0f;
            const float m2 = (v2 == v2) ? fabsf_fast(v2) : 0.0f;
            const float m3 = (v3 == v3) ? fabsf_fast(v3) : 0.0f;
            const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
            const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
            const i8 q0 = quant_scalar(v0, sc, inv, use_inv);
            const i8 q1 = quant_scalar(v1, sc, inv, use_inv);
            const i8 q2 = quant_scalar(v2, sc, inv, use_inv);
            const i8 q3 = quant_scalar(v3, sc, inv, use_inv);
            const int dst_off = (job << 7) + (lane << 2);
            *(u32*)(sm_xq + dst_off) =
                ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
            if (lane == 0) sm_xs[job] = sc;
        }
    }
    syncthreads();
}

__device__ __forceinline__ void wd_store_head64_out(
    const WdMegaArgs* args,
    int b,
    int h,
    int d,
    int lane,
    float v0,
    float v1,
    int q_gshift)
{
    if (q_gshift == 5) {
        float mx = fmaxf_fast((v0 == v0) ? fabsf_fast(v0) : 0.0f, (v1 == v1) ? fabsf_fast(v1) : 0.0f);
        mx = fmaxf_fast(mx, shfl_bfly_f32(mx, 8));
        mx = fmaxf_fast(mx, shfl_bfly_f32(mx, 4));
        mx = fmaxf_fast(mx, shfl_bfly_f32(mx, 2));
        mx = fmaxf_fast(mx, shfl_bfly_f32(mx, 1));
        const float sc = (mx > 0.0f) ? div_rn(mx, 127.0f) : 1.0f;
        const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
        const i8 q0 = quant_scalar(v0, sc, inv, use_inv);
        const i8 q1 = quant_scalar(v1, sc, inv, use_inv);
        u16* q_dst = (u16*)((i8*)args->x_q8 + (u64)b * (u64)d + (u64)h * 64u);
        q_dst[lane] = (u16)(((u32)(u8)q0) | (((u32)(u8)q1) << 8));
        if ((lane & 15) == 0) {
            const int groups = d >> 5;
            ((float*)args->x_qs)[(u64)b * (u64)groups + (u64)(h * 2 + (lane >> 4))] = sc;
        }
    } else {
        u32* out_ptr = (u32*)((u16*)args->att_f16 + (u64)b * (u64)d + (u64)h * 64u);
        out_ptr[lane] = pack_f16x2(v0, v1);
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

template <bool F16_SCALE>
__device__ __forceinline__ float wd_load_scale(u64 s_base, u64 row_off, int g) {
    if (F16_SCALE) {
        return f16_bits_to_f32(ld_global_nc_u16((const u16*)s_base + row_off + g));
    } else {
        return ld_global_nc_f32((const float*)s_base + row_off + g);
    }
}

__device__ __forceinline__ float shfl_bfly_f32_mask(float v, int offset, u32 mask) {
    float r;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, %3;" : "=f"(r) : "f"(v), "r"(offset), "r"(mask));
    return r;
}

__device__ __forceinline__ float warp_sum_16(float v, u32 hmask) {
    v += shfl_bfly_f32_mask(v, 8, hmask);
    v += shfl_bfly_f32_mask(v, 4, hmask);
    v += shfl_bfly_f32_mask(v, 2, hmask);
    v += shfl_bfly_f32_mask(v, 1, hmask);
    return v;
}

// 16-lane half-warp Int8/Q8_0 GEMV with 2-row unrolling (32 rows/CTA in flight, zero tail waves).
template <int MAX_M, bool FIXED_M, bool F16_SCALE>
__device__ __noinline__ void wd_mega_gemv_int8_smem(
    const WdMatDesc* mat,
    const i8* sm_xq,
    const float* sm_xs,
    const WdMegaArgs* args,
    int m,
    int layer_idx,
    int ep_mode,
    int bid,
    int tid,
    int G)
{
    const int n = mat->n;
    const int k = mat->k;
    const int active_m = FIXED_M ? MAX_M : m;
    const bool has_bias = (mat->flags & WD_MAT_BIAS) != 0;
    const float* bias_p = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u64 s_base = mat->s_ptr;
    const int gshift = mat->gshift;
    const int groups = k >> gshift;
    const int hwid = tid >> 4;
    const int hlane = tid & 15;
    const u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int total_hw = G << 5;
    const int stride2 = total_hw << 1;

    int row = hwid * G + bid;
    for (; row + total_hw < n; row += stride2) {
        const int r1 = row + total_hw;
        float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
        const u8* w0 = w_base + (u64)row * (u64)k;
        const u8* w1 = w_base + (u64)r1 * (u64)k;
        const u64 s0_off = (u64)row * (u64)groups;
        const u64 s1_off = (u64)r1 * (u64)groups;
        for (int col = hlane << 4; col < k; col += 256) {
            const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
            const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
            const int g = col >> gshift;
            const float sc0 = wd_load_scale<F16_SCALE>(s_base, s0_off, g);
            const float sc1 = wd_load_scale<F16_SCALE>(s_base, s1_off, g);
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const u32x4 xv = *(const u32x4*)(sm_xq + b * k + col);
                    const float sx = sm_xs[b * groups + g];
                    i32 d0 = dp4a_s32(wv0.x, xv.x, 0);
                    d0 = dp4a_s32(wv0.y, xv.y, d0);
                    d0 = dp4a_s32(wv0.z, xv.z, d0);
                    d0 = dp4a_s32(wv0.w, xv.w, d0);
                    acc0[b] = fma_rn((float)d0, sc0 * sx, acc0[b]);
                    i32 d1 = dp4a_s32(wv1.x, xv.x, 0);
                    d1 = dp4a_s32(wv1.y, xv.y, d1);
                    d1 = dp4a_s32(wv1.z, xv.z, d1);
                    d1 = dp4a_s32(wv1.w, xv.w, d1);
                    acc1[b] = fma_rn((float)d1, sc1 * sx, acc1[b]);
                }
            }
        }
        float v0_mine = 0.0f, v1_mine = 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const float s_a = warp_sum_16(acc0[b], hmask);
                const float s_b = warp_sum_16(acc1[b], hmask);
                if (hlane == b) { v0_mine = s_a; v1_mine = s_b; }
            }
        }
        if (hlane < active_m) {
            const float bv0 = has_bias ? ld_global_nc_f32(bias_p + row) : 0.0f;
            const float bv1 = has_bias ? ld_global_nc_f32(bias_p + r1) : 0.0f;
            wd_mega_epilogue_store(args, layer_idx, ep_mode, n, row, hlane, v0_mine + bv0);
            wd_mega_epilogue_store(args, layer_idx, ep_mode, n, r1, hlane, v1_mine + bv1);
        }
    }

    for (; row < n; row += total_hw) {
        float acc[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
        const u8* w_row = w_base + (u64)row * (u64)k;
        const u64 s_off = (u64)row * (u64)groups;
        for (int col = hlane << 4; col < k; col += 256) {
            const u32x4 wv = ld_global_nc_u32x4(w_row + col);
            const int g = col >> gshift;
            const float sc = wd_load_scale<F16_SCALE>(s_base, s_off, g);
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const u32x4 xv = *(const u32x4*)(sm_xq + b * k + col);
                    const float sx = sm_xs[b * groups + g];
                    i32 d0 = dp4a_s32(wv.x, xv.x, 0);
                    d0 = dp4a_s32(wv.y, xv.y, d0);
                    d0 = dp4a_s32(wv.z, xv.z, d0);
                    d0 = dp4a_s32(wv.w, xv.w, d0);
                    acc[b] = fma_rn((float)d0, sc * sx, acc[b]);
                }
            }
        }
        float v_mine = 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const float s = warp_sum_16(acc[b], hmask);
                if (hlane == b) v_mine = s;
            }
        }
        if (hlane < active_m) {
            const float bv = has_bias ? ld_global_nc_f32(bias_p + row) : 0.0f;
            wd_mega_epilogue_store(args, layer_idx, ep_mode, n, row, hlane, v_mine + bv);
        }
    }
}

// 2-warp split-K Int8/Q8_0 GEMV for small n <= 8*G (doubles warp utilization across all 128 SMs).
template <int MAX_M, bool FIXED_M, bool F16_SCALE>
__device__ __noinline__ void wd_mega_gemv_int8_smem_split2(
    const WdMatDesc* mat,
    const i8* sm_xq,
    const float* sm_xs,
    float* sm_pair,
    const WdMegaArgs* args,
    int m,
    int layer_idx,
    int ep_mode,
    int bid,
    int wid,
    int lane,
    int G)
{
    const int n = mat->n;
    const int k = mat->k;
    const int active_m = FIXED_M ? MAX_M : m;
    const bool has_bias = (mat->flags & WD_MAT_BIAS) != 0;
    const float* bias_p = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u64 s_base = mat->s_ptr;
    const int gshift = mat->gshift;
    const int groups = k >> gshift;
    const int pair = wid >> 1;
    const int half = wid & 1;
    const int pair_row0 = pair * G + bid;
    const int pair_stride = G << 3;

    for (int base = 0; base < n; base += pair_stride) {
        const int row = base + pair_row0;
        float v_mine = 0.0f;
        if (row < n) {
            float acc[MAX_M];
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
            const u8* w_row = w_base + (u64)row * (u64)k;
            const u64 s_off = (u64)row * (u64)groups;
            for (int col = (lane << 4) + (half << 9); col < k; col += 1024) {
                const u32x4 wv = ld_global_nc_u32x4(w_row + col);
                const int g = col >> gshift;
                const float sc = wd_load_scale<F16_SCALE>(s_base, s_off, g);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        const u32x4 xv = *(const u32x4*)(sm_xq + b * k + col);
                        const float sx = sm_xs[b * groups + g];
                        i32 d0 = dp4a_s32(wv.x, xv.x, 0);
                        d0 = dp4a_s32(wv.y, xv.y, d0);
                        d0 = dp4a_s32(wv.z, xv.z, d0);
                        d0 = dp4a_s32(wv.w, xv.w, d0);
                        acc[b] = fma_rn((float)d0, sc * sx, acc[b]);
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const float s = warp_sum(acc[b]);
                    if (lane == b) v_mine = s;
                }
            }
            if (half == 1 && lane < active_m) {
                sm_pair[pair * MAX_M + lane] = v_mine;
            }
        }
        syncthreads();
        if (row < n && half == 0 && lane < active_m) {
            const float bv = has_bias ? ld_global_nc_f32(bias_p + row) : 0.0f;
            wd_mega_epilogue_store(
                args, layer_idx, ep_mode, n, row, lane, v_mine + sm_pair[pair * MAX_M + lane] + bv);
        }
        if (base + pair_stride < n) syncthreads();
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

template <int MAX_M, bool FIXED_M, bool X_IN_SMEM>
__device__ __noinline__ void wd_mega_gemv_f16(
    const WdMatDesc* mat,
    const u16* x_src,
    const WdMegaArgs* args,
    int m,
    int layer_idx,
    int ep_mode,
    int lane,
    int row0,
    int total_warps)
{
    const int n = mat->n;
    const int k = mat->k;
    const int active_m = FIXED_M ? MAX_M : m;
    const bool has_bias = (mat->flags & WD_MAT_BIAS) != 0;
    const float* bias_p = (const float*)mat->bias_ptr;
    const u16* w_base = (const u16*)mat->w_ptr;
    const int stride2 = total_warps << 1;

    int row = row0;
    if (MAX_M == 1) {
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
                        const u32x4 xv = X_IN_SMEM
                            ? *(const u32x4*)(x_src + b * k + col)
                            : ld_global_u32x4(x_src + (u64)b * (u64)k + col);
                        acc0[b] = wd_dot_f16x8_unpacked(a0, a1, a2, a3, a4, a5, a6, a7, xv, acc0[b]);
                    }
                }
                wd_unpack_f16x2(wv1.x, a0, a1); wd_unpack_f16x2(wv1.y, a2, a3);
                wd_unpack_f16x2(wv1.z, a4, a5); wd_unpack_f16x2(wv1.w, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        const u32x4 xv = X_IN_SMEM
                            ? *(const u32x4*)(x_src + b * k + col)
                            : ld_global_u32x4(x_src + (u64)b * (u64)k + col);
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
                    const u32x4 xv = X_IN_SMEM
                        ? *(const u32x4*)(x_src + b * k + col)
                        : ld_global_u32x4(x_src + (u64)b * (u64)k + col);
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

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void wd_mega_gemv_dispatch(
    const WdMatDesc* mat,
    const i8* sm_xq,
    const float* sm_xs,
    const u16* sm_xf16,
    u64 x_gmem_ptr,
    bool f16_in_smem,
    float* sm_pair,
    const WdMegaArgs* args,
    int m,
    int layer_idx,
    int ep_mode,
    int bid,
    int wid,
    int lane,
    int G,
    int total_warps)
{
    const int row0 = wid * G + bid;
    if (mat->flags & WD_MAT_INT8) {
        const bool f16_sc = (mat->flags & WD_MAT_F16_SCALE) != 0;
        const bool use_split2 = (mat->n <= (G << 3) && mat->k >= 768);
        if (use_split2) {
            if (f16_sc) {
                wd_mega_gemv_int8_smem_split2<MAX_M, FIXED_M, true>(
                    mat, sm_xq, sm_xs, sm_pair, args, m, layer_idx, ep_mode, bid, wid, lane, G);
            } else {
                wd_mega_gemv_int8_smem_split2<MAX_M, FIXED_M, false>(
                    mat, sm_xq, sm_xs, sm_pair, args, m, layer_idx, ep_mode, bid, wid, lane, G);
            }
        } else {
            const int tid = (wid << 5) | lane;
            if (f16_sc) {
                wd_mega_gemv_int8_smem<MAX_M, FIXED_M, true>(
                    mat, sm_xq, sm_xs, args, m, layer_idx, ep_mode, bid, tid, G);
            } else {
                wd_mega_gemv_int8_smem<MAX_M, FIXED_M, false>(
                    mat, sm_xq, sm_xs, args, m, layer_idx, ep_mode, bid, tid, G);
            }
        }
    } else if (f16_in_smem) {
        wd_mega_gemv_f16<MAX_M, FIXED_M, true>(
            mat, sm_xf16, args, m, layer_idx, ep_mode, lane, row0, total_warps);
    } else {
        wd_mega_gemv_f16<MAX_M, FIXED_M, false>(
            mat, (const u16*)x_gmem_ptr, args, m, layer_idx, ep_mode, lane, row0, total_warps);
    }
}

// Fused F16 LM head + online log_sum_exp + suppress mask + top-K (16 warps/CTA, SMEM activations).
template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void wd_mega_lm_head_topk(
    const WdMegaArgs* args,
    int m,
    int bid,
    int G,
    int wid,
    int lane,
    int row0,
    int total_warps,
    const u16* sm_xf16,
    u8* sm_topk)
{
    const int n = args->vocab;
    const int k = args->d;
    const int active_m = FIXED_M ? MAX_M : m;
    const int K = args->topk_k;
    const u16* w_base = (const u16*)args->embed_f16;
    const u32* mask_bits = (const u32*)args->suppress_mask;
    const float LOG2E = 1.4426950408889634f;
    const float NEG_INF = bits_to_f32(0xFF800000u);

    float* sm_max = (float*)sm_topk;
    float* sm_sum = sm_max + 16 * MAX_M;
    float* sm_tv = sm_sum + 16 * MAX_M;
    u32* sm_ti = (u32*)(sm_tv + 16 * MAX_M * 16);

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
    if (MAX_M == 1) {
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
                        const u32x4 xv = *(const u32x4*)(sm_xf16 + b * k + col);
                        acc0[b] = wd_dot_f16x8_unpacked(a0, a1, a2, a3, a4, a5, a6, a7, xv, acc0[b]);
                    }
                }
                wd_unpack_f16x2(wv1.x, a0, a1); wd_unpack_f16x2(wv1.y, a2, a3);
                wd_unpack_f16x2(wv1.z, a4, a5); wd_unpack_f16x2(wv1.w, a6, a7);
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        const u32x4 xv = *(const u32x4*)(sm_xf16 + b * k + col);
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
                    const u32x4 xv = *(const u32x4*)(sm_xf16 + b * k + col);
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

    WdBeamRec* scratch = (WdBeamRec*)args->beam_scratch;
    if (wid < active_m && lane == 0) {
        const int b = wid;
        float cm = sm_max[b], cs = sm_sum[b];
        float* out_v = sm_tv + b * 16;
        u32* out_i = sm_ti + b * 16;
        for (int w = 1; w < 16; ++w) {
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

// Fused native Q8_0 dp4a LM head + online log_sum_exp + suppress mask + top-K
// (32 half-warps/CTA with 2-row unrolling, SMEM activations, coalesced row-major F16 scales).
template <int MAX_M, bool FIXED_M, bool F16_SCALE>
__device__ __noinline__ void wd_mega_lm_head_topk_q8(
    const WdMegaArgs* args,
    int m,
    int bid,
    int G,
    int tid,
    const i8* sm_xq,
    const float* sm_xs,
    u8* sm_topk)
{
    const int n = args->vocab;
    const int k = args->d;
    const int active_m = FIXED_M ? MAX_M : m;
    const int K = args->topk_k;
    const u8* w_base = (const u8*)args->lm_head.w_ptr;
    const u64 s_base = args->lm_head.s_ptr;
    const int gshift = args->lm_head.gshift;
    const int groups = k >> gshift;
    const u32* mask_bits = (const u32*)args->suppress_mask;
    const float LOG2E = 1.4426950408889634f;
    const float NEG_INF = bits_to_f32(0xFF800000u);
    const int hwid = tid >> 4;
    const int hlane = tid & 15;
    const u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int total_hw = G << 5;
    const int stride2 = total_hw << 1;

    float* sm_max = (float*)sm_topk;
    float* sm_sum = sm_max + 32 * MAX_M;
    float* sm_tv = sm_sum + 32 * MAX_M;
    u32* sm_ti = (u32*)(sm_tv + 32 * MAX_M * 16);

    float my_max = NEG_INF;
    float my_sum = 0.0f;
    float min_top = NEG_INF;
    float* my_tv = sm_tv + (hwid * MAX_M + (hlane < MAX_M ? hlane : 0)) * 16;
    u32* my_ti = sm_ti + (hwid * MAX_M + (hlane < MAX_M ? hlane : 0)) * 16;
    if (hlane < active_m) {
        for (int i = 0; i < K; ++i) {
            my_tv[i] = NEG_INF;
            my_ti[i] = 0xFFFFFFFFu;
        }
    }

    int row = hwid * G + bid;
    for (; row + total_hw < n; row += stride2) {
        const int r1 = row + total_hw;
        float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
        const u8* w0 = w_base + (u64)row * (u64)k;
        const u8* w1 = w_base + (u64)r1 * (u64)k;
        const u64 s0_off = (u64)row * (u64)groups;
        const u64 s1_off = (u64)r1 * (u64)groups;
        for (int col = hlane << 4; col < k; col += 256) {
            const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
            const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
            const int g = col >> gshift;
            const float sc0 = wd_load_scale<F16_SCALE>(s_base, s0_off, g);
            const float sc1 = wd_load_scale<F16_SCALE>(s_base, s1_off, g);
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const u32x4 xv = *(const u32x4*)(sm_xq + b * k + col);
                    const float sx = sm_xs[b * groups + g];
                    i32 d0 = dp4a_s32(wv0.x, xv.x, 0);
                    d0 = dp4a_s32(wv0.y, xv.y, d0);
                    d0 = dp4a_s32(wv0.z, xv.z, d0);
                    d0 = dp4a_s32(wv0.w, xv.w, d0);
                    acc0[b] = fma_rn((float)d0, sc0 * sx, acc0[b]);
                    i32 d1 = dp4a_s32(wv1.x, xv.x, 0);
                    d1 = dp4a_s32(wv1.y, xv.y, d1);
                    d1 = dp4a_s32(wv1.z, xv.z, d1);
                    d1 = dp4a_s32(wv1.w, xv.w, d1);
                    acc1[b] = fma_rn((float)d1, sc1 * sx, acc1[b]);
                }
            }
        }
        float v0_mine = 0.0f, v1_mine = 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const float s_a = warp_sum_16(acc0[b], hmask);
                const float s_b = warp_sum_16(acc1[b], hmask);
                if (hlane == b) { v0_mine = s_a; v1_mine = s_b; }
            }
        }
        if (hlane < active_m) {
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

    for (; row < n; row += total_hw) {
        float acc[MAX_M];
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) acc[b] = 0.0f;
        const u8* w_row = w_base + (u64)row * (u64)k;
        const u64 s_off = (u64)row * (u64)groups;
        for (int col = hlane << 4; col < k; col += 256) {
            const u32x4 wv = ld_global_nc_u32x4(w_row + col);
            const int g = col >> gshift;
            const float sc = wd_load_scale<F16_SCALE>(s_base, s_off, g);
#pragma unroll
            for (int b = 0; b < MAX_M; ++b) {
                if (FIXED_M || b < m) {
                    const u32x4 xv = *(const u32x4*)(sm_xq + b * k + col);
                    const float sx = sm_xs[b * groups + g];
                    i32 d0 = dp4a_s32(wv.x, xv.x, 0);
                    d0 = dp4a_s32(wv.y, xv.y, d0);
                    d0 = dp4a_s32(wv.z, xv.z, d0);
                    d0 = dp4a_s32(wv.w, xv.w, d0);
                    acc[b] = fma_rn((float)d0, sc * sx, acc[b]);
                }
            }
        }
        float v_mine = 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_M; ++b) {
            if (FIXED_M || b < m) {
                const float s = warp_sum_16(acc[b], hmask);
                if (hlane == b) v_mine = s;
            }
        }
        if (hlane < active_m) {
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

    if (hlane < active_m) {
        sm_max[hwid * MAX_M + hlane] = my_max;
        sm_sum[hwid * MAX_M + hlane] = my_sum;
    }
    syncthreads();

    WdBeamRec* scratch = (WdBeamRec*)args->beam_scratch;
    if (tid < active_m) {
        const int b = tid;
        float cm = sm_max[b], cs = sm_sum[b];
        float* out_v = sm_tv + b * 16;
        u32* out_i = sm_ti + b * 16;
        for (int w = 1; w < 32; ++w) {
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

// Final m-CTA parallel reduction across all G per-CTA WdBeamRec records (512 threads, 16 warps).
__device__ __noinline__ void wd_mega_beam_reduce(
    const WdMegaArgs* args,
    int m,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    u8* sm_pool)
{
    if (bid >= m) return;
    const int K = args->topk_k;
    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    const float NEG_INF = bits_to_f32(0xFF800000u);
    const WdBeamRec* recs = (const WdBeamRec*)args->beam_scratch + (u64)bid * (u64)G;
    WdBeamRec* out = (WdBeamRec*)args->beam_out + (u64)bid;

    float* sm_max = (float*)sm_pool;        // [16]
    float* sm_sum = sm_max + 16;            // [16]
    float* sm_bv = sm_sum + 16;             // [16]
    u32* sm_bi = (u32*)(sm_bv + 16);        // [16]
    int* sm_bg = (int*)(sm_bi + 16);        // [16]

    float lm = NEG_INF, ls = 0.0f;
    int cur0 = 0;
    int cur1 = 0;
    for (int g = tid; g < G; g += 512) {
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
        for (int w = 0; w < 16; ++w) {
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

    for (int step = 0; step < K; ++step) {
        float bv = NEG_INF;
        u32 bi = 0xFFFFFFFFu;
        int bg = -1;
        if (tid < G) {
            const int c = cur0;
            if (c < K) {
                const u32 id = ld_global_u32(&recs[tid].top_id[c]);
                if (id != 0xFFFFFFFFu) {
                    const float v = ld_global_f32(&recs[tid].top_v[c]);
                    if (wd_topk_better(v, id, bv, bi)) {
                        bv = v; bi = id; bg = tid;
                    }
                }
            }
        }
        if (tid + 512 < G) {
            const int g = tid + 512;
            const int c = cur1;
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
        for (int w = 1; w < 16; ++w) {
            if (wd_topk_better(sm_bv[w], sm_bi[w], fbv, fbi)) {
                fbv = sm_bv[w]; fbi = sm_bi[w]; fbg = sm_bg[w];
            }
        }
        if (tid == 0) {
            out->top_v[step] = fbv;
            out->top_id[step] = fbi;
        }
        if (fbg == tid) {
            cur0 += 1;
        } else if (fbg == tid + 512) {
            cur1 += 1;
        }
        syncthreads();
    }
}

__device__ __forceinline__ void wd_merge_warps_16(
    const float* sm_m, const float* sm_l, const float* sm_o, int lane,
    float& mt, float& lt, float& a0, float& a1)
{
    for (int w = 0; w < 16; ++w) {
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
}

__device__ __forceinline__ void wd_attention_step(
    float s, float v0, float v1, float& m, float& l, float& o0, float& o1)
{
    if (l == 0.0f) {
        m = s; l = 1.0f; o0 = v0; o1 = v1;
        return;
    }
    const float next = fmaxf_fast(m, s);
    const float a = exp2f_fast(m - next);
    const float w = exp2f_fast(s - next);
    l = fma_rn(l, a, w);
    o0 = fma_rn(o0, a, w * v0);
    o1 = fma_rn(o1, a, w * v1);
    m = next;
}

// 16-warp-per-head Self-Attention; when `kv_slots != 0`, reads zero-copy prefix-tree KV slots!
__device__ __noinline__ void wd_mega_self_attn_impl(
    const WdMegaArgs* args,
    int m,
    int l,
    int q_gshift,
    const u8* kv_slots,
    int prompt_len,
    int bid,
    int G,
    int tid,
    int wid,
    int lane,
    u8* sm_pool)
{
    const int d = args->d;
    const int heads = args->heads;
    const int n_layers = args->n_layers;
    const int max_tokens = args->max_tokens;
    const u32* positions = (const u32*)args->control + 8;
    const int total_jobs = m * heads;
    const float scale_log2 = 0.125f * 1.4426950408889634f;
    float* sm_m = (float*)sm_pool;
    float* sm_l = sm_m + 16;
    float* sm_o = sm_l + 16;
    u8* sm_slot = (u8*)(sm_o + 16 * 64);

    const u64 slot_words = (u64)n_layers * (u64)heads * (u64)max_tokens * 32u;
    const u64 lh_words = ((u64)l * (u64)heads) * (u64)max_tokens * 32u;
    const u32* k_all = (const u32*)args->k_dst;
    const u32* v_all = (const u32*)args->v_dst;

    for (int job = bid; job < total_jobs; job += G) {
        const int b = job / heads;
        const int h = job - b * heads;
        const int cur_pos = (int)ld_global_u32(positions + b);
        const int seq_len = cur_pos + 1;

        if (kv_slots != 0) {
            const u8* b_slots = kv_slots + (u64)b * (u64)WD_BEAM_MAX_T;
            if (tid < seq_len) {
                sm_slot[tid] = (tid < prompt_len) ? (u8)0 : ((tid == cur_pos) ? (u8)b : b_slots[tid]);
            }
            syncthreads();
        }

        const u32* q_ptr = (const u32*)((const u16*)args->qkv_f16 + (u64)b * (u64)d + (u64)h * 64u);
        float q0, q1;
        wd_unpack_f16x2(ld_global_u32(q_ptr + lane), q0, q1);
        q0 *= scale_log2;
        q1 *= scale_log2;

        const u64 h_off = lh_words + (u64)h * (u64)max_tokens * 32u;
        const int fixed_slot = (args->causal_slot >= 0) ? args->causal_slot : b;
        const u32* kh_fixed = k_all + (u64)fixed_slot * slot_words + h_off;
        const u32* vh_fixed = v_all + (u64)fixed_slot * slot_words + h_off;

        float m_i = 0.0f, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;
        for (int t = wid; t < seq_len; t += 16) {
            const u32* kh = (kv_slots != 0) ? (k_all + (u64)sm_slot[t] * slot_words + h_off) : kh_fixed;
            const u32* vh = (kv_slots != 0) ? (v_all + (u64)sm_slot[t] * slot_words + h_off) : vh_fixed;
            const u64 off = (u64)t * 32u + (u64)lane;
            const u32 kr = ld_global_u32(kh + off);
            const u32 vr = ld_global_u32(vh + off);
            float k0, k1, v0, v1;
            wd_unpack_f16x2(kr, k0, k1);
            const float s = warp_sum(fma_rn(q0, k0, q1 * k1));
            wd_unpack_f16x2(vr, v0, v1);
            wd_attention_step(s, v0, v1, m_i, l_i, o0, o1);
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
            wd_merge_warps_16(sm_m, sm_l, sm_o, lane, mt, lt, a0, a1);
            const float inv_l = (lt > 0.0f) ? div_rn(1.0f, lt) : 0.0f;
            wd_store_head64_out(args, b, h, d, lane, a0 * inv_l, a1 * inv_l, q_gshift);
        }
        syncthreads();
    }
}

// 1-wave 16-warp-per-CTA split-K Cross-Attention!
template <int MAX_M, bool FIXED_M>
__device__ __noinline__ void wd_mega_cross_attn_splitk(
    const WdMegaArgs* args,
    int m,
    int l,
    int bid,
    int G,
    int wid,
    int lane,
    u8* sm_pool)
{
    const int active_m = FIXED_M ? MAX_M : m;
    const int d = args->d;
    const int heads = args->heads;
    const int splits = args->cross_splits;
    const int positions = args->positions;
    const int bias_first = args->cross_bias_first;
    const int bias_end = args->cross_bias_end;
    const float bias_log2 = args->cross_bias_log2;
    const int total_jobs = heads * splits;
    const float scale_log2 = 0.125f * 1.4426950408889634f;
    const u64 row_words = (u64)d;
    const u64 d_words = (u64)(d >> 1);
    const u32* cross_kv_layer_base =
        (const u32*)((const u16*)args->cross_kv_f16 + (u64)l * (u64)positions * (u64)(2 * d));
    float* partial = (float*)args->cross_partial;
    float* sm_m = (float*)sm_pool;
    float* sm_l = sm_m + MAX_M * 16;
    float* sm_o = sm_l + MAX_M * 16;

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
            for (; t < t1; t += 16) {
                const int tn = t + 16;
                u32 k_nxt = 0, v_nxt = 0;
                if (tn < t1) {
                    const u32* kpn = kv_h + (u64)tn * row_words;
                    k_nxt = ld_global_nc_u32(kpn + lane);
                    v_nxt = ld_global_nc_u32(kpn + d_words + lane);
                }
                float k0, k1, v0, v1;
                wd_unpack_f16x2(k_cur, k0, k1);
                wd_unpack_f16x2(v_cur, v0, v1);
                const float kb = (t >= bias_first && t < bias_end) ? bias_log2 : 0.0f;
#pragma unroll
                for (int b = 0; b < MAX_M; ++b) {
                    if (FIXED_M || b < m) {
                        const float s = warp_sum(fma_rn(q0[b], k0, q1[b] * k1)) + kb;
                        wd_attention_step(s, v0, v1, m_i[b], l_i[b], o0[b], o1[b]);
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
                    sm_m[b * 16 + wid] = m_i[b];
                    sm_l[b * 16 + wid] = l_i[b];
                }
                sm_o[(b * 16 + wid) * 64 + (lane << 1)] = o0[b];
                sm_o[(b * 16 + wid) * 64 + (lane << 1) + 1] = o1[b];
            }
        }
        syncthreads();
        if (wid < active_m) {
            const int b = wid;
            float mt = 0.0f, lt = 0.0f, a0 = 0.0f, a1 = 0.0f;
            wd_merge_warps_16(sm_m + b * 16, sm_l + b * 16, sm_o + b * 1024, lane, mt, lt, a0, a1);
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

// Parallel 16-warp-per-(head, beam) cross-attention reduction!
__device__ __noinline__ void wd_mega_cross_attn_reduce(
    const WdMegaArgs* args,
    int m,
    int q_gshift,
    int bid,
    int G,
    int wid,
    int lane,
    u8* sm_pool)
{
    const int d = args->d;
    const int heads = args->heads;
    const int splits = args->cross_splits;
    const int total_jobs = heads * m;
    const float* partial = (const float*)args->cross_partial;
    float* sm_m = (float*)sm_pool;
    float* sm_l = sm_m + 16;
    float* sm_o = sm_l + 16;

    for (int job = bid; job < total_jobs; job += G) {
        const int h = job / m;
        const int b = job - h * m;
        const float* base_p = partial + ((u64)h * (u64)m + (u64)b) * (u64)splits * 68u;
        float mt = 0.0f, lt = 0.0f, a0 = 0.0f, a1 = 0.0f;
        for (int s = wid; s < splits; s += 16) {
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
            wd_merge_warps_16(sm_m, sm_l, sm_o, lane, fm, fl, o0, o1);
            const float inv_l = (fl > 0.0f) ? div_rn(1.0f, fl) : 0.0f;
            wd_store_head64_out(args, b, h, d, lane, o0 * inv_l, o1 * inv_l, q_gshift);
        }
        syncthreads();
    }
}

// One complete Whisper decoder forward step (all L layers + optional LM head / Top-K).
template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void wd_run_decoder_step(
    const WdMegaArgs* args,
    int m,
    int need_gather,
    int compute_logits,
    int topk_k,
    const u8* kv_slots,
    int prompt_len,
    int bid, int tid, int wid, int lane, int G, int total_warps,
    float* sm16, float* sm_pair, u8* sm_pool,
    u32* bars, u32& bar0, u32& bar1, int& bar_slot)
{
    const u32* ctrl = (const u32*)args->control;
    const u32* tokens = ctrl;
    const u32* positions = ctrl + 8;
    const u32* src_slots = ctrl + 16;

    const int d = args->d;
    const int ffn = args->ffn;
    const int heads = args->heads;
    const int n_layers = args->n_layers;
    const int max_tokens = args->max_tokens;
    const int row0_contig = (bid << 4) + wid;

    const int q_d_bytes = (m * d + 15) & ~15;
    const int q_ffn_bytes = (m * ffn + 15) & ~15;
    i8* sm_xq_d = (i8*)sm_pool;
    float* sm_xs_d = (float*)(sm_pool + q_d_bytes);
    i8* sm_xq_ffn = (i8*)sm_pool;
    float* sm_xs_ffn = (float*)(sm_pool + q_ffn_bytes);
    u16* sm_xf16 = (u16*)sm_pool;

    // Stage 0: Fused embed_pos + optional KV gather
    {
        const int total_ed = m * d;
        const bool q8_emb = (args->lm_head.flags & WD_MAT_INT8) != 0;
        const bool f16_sc = (args->lm_head.flags & WD_MAT_F16_SCALE) != 0;
        const u16* embed = (const u16*)args->embed_f16;
        const i8* embed_q8 = (const i8*)args->lm_head.w_ptr;
        const u64 embed_sc = args->lm_head.s_ptr;
        const int emb_gs = args->lm_head.gshift;
        const int emb_groups = q8_emb ? (d >> emb_gs) : 1;
        const float* dec_pos = (const float*)args->dec_pos_f32;
        float* x_out = (float*)args->x_f32;
        for (int idx = bid * 512 + tid; idx < total_ed; idx += G * 512) {
            const int b = idx / d;
            const int c = idx - b * d;
            const u64 tok = (u64)ld_global_u32(tokens + b);
            const u64 pos = (u64)ld_global_u32(positions + b);
            float e;
            if (q8_emb) {
                const i8 q = embed_q8[tok * (u64)d + (u64)c];
                const float sc = f16_sc
                    ? wd_load_scale<true>(embed_sc, tok * (u64)emb_groups, c >> emb_gs)
                    : wd_load_scale<false>(embed_sc, tok * (u64)emb_groups, c >> emb_gs);
                e = (float)q * sc;
            } else {
                e = f16_bits_to_f32(embed[tok * (u64)d + (u64)c]);
            }
            const float p = ld_global_nc_f32(dec_pos + pos * (u64)d + (u64)c);
            x_out[(u64)b * (u64)d + (u64)c] = e + p;
        }

        if (need_gather && n_layers > 0) {
            const int lh_total = n_layers * heads;
            const int total_jobs = lh_total * m;
            const u64 head_words = (u64)max_tokens * 32u;
            const u64 slot_words = (u64)lh_total * head_words;
            for (int job = row0_contig; job < total_jobs; job += total_warps) {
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
    wd_grid_sync(bars, G, bar0, bar1, bar_slot);

    const WdLayerDesc* layers = (const WdLayerDesc*)args->layers_ptr;
    const bool f16_ffn_fits = (m * ffn * 2 <= args->sm_pool_bytes);

    for (int l = 0; l < n_layers; ++l) {
        const WdLayerDesc* layer = layers + l;
        const int qkv_qg = (layer->self_qkv.flags & WD_MAT_INT8) ? layer->self_qkv.gshift : 0;
        const int sout_qg = (layer->self_out.flags & WD_MAT_INT8) ? layer->self_out.gshift : 0;
        const int cq_qg = (layer->cross_q.flags & WD_MAT_INT8) ? layer->cross_q.gshift : 0;
        const int cout_qg = (layer->cross_out.flags & WD_MAT_INT8) ? layer->cross_out.gshift : 0;
        const int fc1_qg = (layer->fc1.flags & WD_MAT_INT8) ? layer->fc1.gshift : 0;
        const int fc2_qg = (layer->fc2.flags & WD_MAT_INT8) ? layer->fc2.gshift : 0;

        // 1. In-CTA norm_self -> SMEM + self_qkv (+ KV scatter)
        wd_mega_ln_smem(
            args->x_f32, layer->norm_self_w, layer->norm_self_b, layer->norm_self_eps,
            sm_xq_d, sm_xs_d, sm_xf16, qkv_qg, m, d, tid, wid, lane, sm16);
        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->self_qkv, sm_xq_d, sm_xs_d, sm_xf16, args->ln_f16, true, sm_pair,
            args, m, l, WD_EP_QKV_SCATTER, bid, wid, lane, G, total_warps);
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 2. 16-warp-per-head Self-Attention
        wd_mega_self_attn_impl(args, m, l, sout_qg, kv_slots, prompt_len, bid, G, tid, wid, lane, sm_pool);
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 3. Stage/quant self_attn output -> SMEM + self_out (+ residual)
        if (sout_qg == 5) {
            wd_mega_stage_q8_to_smem(args->x_q8, args->x_qs, sm_xq_d, sm_xs_d, m, d, 5, tid);
        } else if (sout_qg == 7) {
            wd_mega_quant_f16_to_smem(args->att_f16, sm_xq_d, sm_xs_d, m, d, 7, tid, wid, lane);
        } else {
            wd_mega_stage_f16_to_smem(args->att_f16, sm_xf16, m, d, tid);
        }
        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->self_out, sm_xq_d, sm_xs_d, sm_xf16, args->att_f16, true, sm_pair,
            args, m, l, WD_EP_RESID_F32, bid, wid, lane, G, total_warps);
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 4. In-CTA norm_cross -> SMEM + cross_q -> qkv_f16
        wd_mega_ln_smem(
            args->x_f32, layer->norm_cross_w, layer->norm_cross_b, layer->norm_cross_eps,
            sm_xq_d, sm_xs_d, sm_xf16, cq_qg, m, d, tid, wid, lane, sm16);
        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->cross_q, sm_xq_d, sm_xs_d, sm_xf16, args->ln_f16, true, sm_pair,
            args, m, l, WD_EP_F16, bid, wid, lane, G, total_warps);
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 5. 1-wave Split-K Cross-Attention + 16-warp Reduction
        wd_mega_cross_attn_splitk<MAX_M, FIXED_M>(args, m, l, bid, G, wid, lane, sm_pool);
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);

        wd_mega_cross_attn_reduce(args, m, cout_qg, bid, G, wid, lane, sm_pool);
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 6. Stage/quant cross_attn output -> SMEM + cross_out (+ residual)
        if (cout_qg == 5) {
            wd_mega_stage_q8_to_smem(args->x_q8, args->x_qs, sm_xq_d, sm_xs_d, m, d, 5, tid);
        } else if (cout_qg == 7) {
            wd_mega_quant_f16_to_smem(args->att_f16, sm_xq_d, sm_xs_d, m, d, 7, tid, wid, lane);
        } else {
            wd_mega_stage_f16_to_smem(args->att_f16, sm_xf16, m, d, tid);
        }
        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->cross_out, sm_xq_d, sm_xs_d, sm_xf16, args->att_f16, true, sm_pair,
            args, m, l, WD_EP_RESID_F32, bid, wid, lane, G, total_warps);
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 7. In-CTA norm_ffn -> SMEM + fc1 (+ exact GELU -> ffn_f16)
        wd_mega_ln_smem(
            args->x_f32, layer->norm_ffn_w, layer->norm_ffn_b, layer->norm_ffn_eps,
            sm_xq_d, sm_xs_d, sm_xf16, fc1_qg, m, d, tid, wid, lane, sm16);
        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->fc1, sm_xq_d, sm_xs_d, sm_xf16, args->ln_f16, true, sm_pair,
            args, m, l, WD_EP_GELU_F16, bid, wid, lane, G, total_warps);
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 8. In-CTA quant ffn_f16 -> SMEM + fc2 (+ residual)
        if (fc2_qg != 0) {
            wd_mega_quant_f16_to_smem(args->ffn_f16, sm_xq_ffn, sm_xs_ffn, m, ffn, fc2_qg, tid, wid, lane);
        } else if (f16_ffn_fits) {
            wd_mega_stage_f16_to_smem(args->ffn_f16, sm_xf16, m, ffn, tid);
        }
        wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
            &layer->fc2, sm_xq_ffn, sm_xs_ffn, sm_xf16, args->ffn_f16, f16_ffn_fits, sm_pair,
            args, m, l, WD_EP_RESID_F32, bid, wid, lane, G, total_warps);
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);
    }

    // Stage Final: In-CTA final_norm -> SMEM + LM head (or fused log_sum_exp + top-K!)
    if (compute_logits) {
        const int lm_qg = (args->lm_head.flags & WD_MAT_INT8) ? args->lm_head.gshift : 0;
        const bool lm_f16_sc = (args->lm_head.flags & WD_MAT_F16_SCALE) != 0;
        wd_mega_ln_smem(
            args->x_f32, args->final_norm_w, args->final_norm_b, args->final_norm_eps,
            sm_xq_d, sm_xs_d, sm_xf16, lm_qg, m, d, tid, wid, lane, sm16);
        if (topk_k > 0) {
            const int act_bytes = (lm_qg != 0)
                ? (q_d_bytes + ((m * (d >> lm_qg) * 4 + 15) & ~15))
                : ((m * d * 2 + 15) & ~15);
            u8* sm_topk = sm_pool + act_bytes;
            const int row0_lm = wid * G + bid;
            if (lm_qg != 0) {
                if (lm_f16_sc) {
                    wd_mega_lm_head_topk_q8<MAX_M, FIXED_M, true>(
                        args, m, bid, G, tid, sm_xq_d, sm_xs_d, sm_topk);
                } else {
                    wd_mega_lm_head_topk_q8<MAX_M, FIXED_M, false>(
                        args, m, bid, G, tid, sm_xq_d, sm_xs_d, sm_topk);
                }
            } else {
                wd_mega_lm_head_topk<MAX_M, FIXED_M>(
                    args, m, bid, G, wid, lane, row0_lm, total_warps, sm_xf16, sm_topk);
            }
            wd_grid_sync(bars, G, bar0, bar1, bar_slot);
            wd_mega_beam_reduce(args, m, bid, G, tid, wid, lane, sm_pool);
        } else {
            wd_mega_gemv_dispatch<MAX_M, FIXED_M>(
                &args->lm_head, sm_xq_d, sm_xs_d, sm_xf16, args->ln_f16, true, sm_pair,
                args, m, 0, WD_EP_LOGITS_F32, bid, wid, lane, G, total_warps);
        }
    }
}

template <int MAX_M, bool FIXED_M>
__device__ __forceinline__ void wd_megakernel_impl(const WdMegaArgs* args) {
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = bid_x();
    const int G = nctaid_x();
    const int total_warps = G << 4;

    float* sm16 = (float*)mega_smem;
    float* sm_pair = sm16 + 16;
    u8* sm_pool = mega_smem + WD_SMEM_HDR_BYTES;

    u32* bars = (u32*)args->bars;
    u32 bar0 = 0u, bar1 = 0u;
    int bar_slot = 0;

    wd_run_decoder_step<MAX_M, FIXED_M>(
        args, args->m, args->need_gather, args->compute_logits, args->topk_k,
        0, 0, bid, tid, wid, lane, G, total_warps, sm16, sm_pair, sm_pool,
        bars, bar0, bar1, bar_slot);
}

extern "C" __global__ __attribute__((launch_bounds(512, 1))) void wd_megakernel_m1(const WdMegaArgs* args) {
    wd_megakernel_impl<1, true>(args);
}

extern "C" __global__ __attribute__((launch_bounds(512, 1))) void wd_megakernel_m5(const WdMegaArgs* args) {
    wd_megakernel_impl<5, true>(args);
}

extern "C" __global__ __attribute__((launch_bounds(512, 1))) void wd_megakernel_m8(const WdMegaArgs* args) {
    wd_megakernel_impl<8, false>(args);
}

// CTA-0 exact Rules::Transformers beam-search step update (zero host round-trips, zero local stack!).
__device__ __noinline__ void wd_beam_update_cta0(
    const WdMegaArgs* args, WdBeamState* st, int tid, u8* sm_pool)
{
    const int width = st->width;
    const int limit = st->limit;
    const int eos = st->eos;
    const int prompt_len = st->prompt_len;
    const int generated = st->step;
    const int n_live = st->n_live;
    const int buf = st->buf_idx;
    const int next_buf = buf ^ 1;
    const int cur_pos = prompt_len + generated - 1;
    const int K = width + 1;
    const bool last = (generated + 1 == limit);
    const WdBeamRec* recs = (const WdBeamRec*)args->beam_out;

    // 1. Thread 0 runs candidate selection, ended-list update, and stopping check in SMEM.
    if (tid == 0) {
        float* cand_score = (float*)sm_pool;
        i32* cand_beam = (i32*)(cand_score + 32);
        u32* cand_tok = (u32*)(cand_beam + 32);
        u32 used_mask = 0u;
        int n_cand = 0;
        for (int b = 0; b < n_live; ++b) {
            const float b_score = st->live_score[b];
            const float max_v = recs[b].max_v;
            const float sum_v = recs[b].sum_v;
            for (int j = 0; j < K; ++j) {
                const u32 id = recs[b].top_id[j];
                if (id == 0xFFFFFFFFu) break;
                const float lp = (recs[b].top_v[j] - max_v) - sum_v;
                cand_score[n_cand] = b_score + lp;
                cand_beam[n_cand] = b;
                cand_tok[n_cand] = id;
                ++n_cand;
            }
        }
        // Stable descending insertion sort matching Rust slice::sort_by(|a, b| b.0.total_cmp(&a.0)).
        for (int i = 1; i < n_cand; ++i) {
            const float sc = cand_score[i];
            const i32 bm = cand_beam[i];
            const u32 tk = cand_tok[i];
            int j = i;
            while (j > 0 && wd_f32_gt(sc, cand_score[j - 1])) {
                cand_score[j] = cand_score[j - 1];
                cand_beam[j] = cand_beam[j - 1];
                cand_tok[j] = cand_tok[j - 1];
                --j;
            }
            cand_score[j] = sc;
            cand_beam[j] = bm;
            cand_tok[j] = tk;
        }

        // Identify free ended slots not currently referenced by ended_order[0..n_ended].
        int n_ended = st->n_ended;
        for (int i = 0; i < n_ended; ++i) used_mask |= (1u << st->ended_order[i]);
        int next_free = 0;

        int n_kept = 0;
        int new_ended = 0;
        const int cap = (2 * width < n_cand) ? (2 * width) : n_cand;
        const float denom = (float)(generated + 1);
        for (int place = 0; place < cap; ++place) {
            const float sc = cand_score[place];
            const i32 bm = cand_beam[place];
            const u32 tk = cand_tok[place];
            const bool ends = ((int)tk == eos) || last;
            if (ends && place < width) {
                while (next_free < 2 * WD_BEAM_MAX_W && ((used_mask >> next_free) & 1u)) ++next_free;
                const int slot = next_free++;
                used_mask |= (1u << slot);
                st->new_ended_dst[new_ended] = slot;
                st->new_ended_parent[new_ended] = bm;
                st->new_ended_extra_tok[new_ended] = ((int)tk != eos) ? tk : 0xFFFFFFFFu;
                ++new_ended;
                st->ended_len[slot] = (u32)(generated + (((int)tk != eos) ? 1 : 0));
                st->ended_sum[slot] = sc;
                st->ended_rank[slot] = sc / denom;
                st->ended_order[n_ended++] = slot;
            }
            if (!ends && n_kept < width) {
                st->next_parent[n_kept] = bm;
                st->next_tok[n_kept] = tk;
                st->next_score[n_kept] = sc;
                ++n_kept;
            }
        }
        st->new_ended_count = new_ended;

        // Stable descending sort of ended_order[0..n_ended] by ended_rank, then truncate to width.
        for (int i = 1; i < n_ended; ++i) {
            const i32 sl = st->ended_order[i];
            const float rk = st->ended_rank[sl];
            int j = i;
            while (j > 0 && wd_f32_gt(rk, st->ended_rank[st->ended_order[j - 1]])) {
                st->ended_order[j] = st->ended_order[j - 1];
                --j;
            }
            st->ended_order[j] = sl;
        }
        if (n_ended > width) n_ended = width;
        st->n_ended = n_ended;
        st->next_n_live = n_kept;

        const bool is_done = (n_ended >= width) && (
            n_kept == 0 || wd_f32_le(st->next_score[0] / denom, st->ended_rank[st->ended_order[width - 1]])
        );
        st->done = (n_kept == 0 || is_done || last) ? 1 : 0;
    }
    syncthreads();

    // 2. Parallel copy of newly ended token sequences into ended_tokens[].
    const int new_ended = st->new_ended_count;
    for (int e = 0; e < new_ended; ++e) {
        const int dst_slot = st->new_ended_dst[e];
        const int parent = st->new_ended_parent[e];
        const u32 extra = st->new_ended_extra_tok[e];
        const u32* src = &st->live_tokens[buf][parent][0];
        u32* dst = &st->ended_tokens[dst_slot][0];
        if (tid < generated) dst[tid] = src[tid];
        if (tid == generated && extra != 0xFFFFFFFFu) dst[generated] = extra;
    }
    syncthreads();

    // 3. Finalize output if done, else transition live_tokens + kv_slot + control words for next step!
    if (st->done) {
        const int n_ended = st->n_ended;
        const int n_kept = st->next_n_live;
        if (n_ended > 0) {
            // Match Rust Iterator::max_by: returns the LAST maximal element on tie (`>=`).
            int best_slot = st->ended_order[0];
            float best_rk = st->ended_rank[best_slot];
            for (int i = 1; i < n_ended; ++i) {
                const int sl = st->ended_order[i];
                const float rk = st->ended_rank[sl];
                if (wd_f32_ge(rk, best_rk)) {
                    best_rk = rk;
                    best_slot = sl;
                }
            }
            const int len = (int)st->ended_len[best_slot];
            if (tid < len) st->out_tokens[tid] = st->ended_tokens[best_slot][tid];
            if (tid == 0) {
                st->out_len = len;
                st->out_log_prob = st->ended_sum[best_slot] / (float)(len + 1);
            }
        } else if (n_kept > 0) {
            // `done || last` with empty `ended`: pick best of `kept` (len = generated + 1).
            const float denom = (float)(generated + 1);
            int best_k = 0;
            float best_rk = st->next_score[0] / denom;
            for (int i = 1; i < n_kept; ++i) {
                const float rk = st->next_score[i] / denom;
                if (wd_f32_ge(rk, best_rk)) {
                    best_rk = rk;
                    best_k = i;
                }
            }
            const int parent = st->next_parent[best_k];
            const u32 tok = st->next_tok[best_k];
            if (tid < generated) st->out_tokens[tid] = st->live_tokens[buf][parent][tid];
            if (tid == generated) st->out_tokens[generated] = tok;
            if (tid == 0) {
                st->out_len = generated + 1;
                st->out_log_prob = st->next_score[best_k] / (float)(generated + 2);
            }
        } else {
            if (tid == 0) {
                st->out_len = 0;
                st->out_log_prob = 0.0f;
            }
        }
    } else {
        const int n_kept = st->next_n_live;
        for (int nb = 0; nb < n_kept; ++nb) {
            const int parent = st->next_parent[nb];
            const u32 tok = st->next_tok[nb];
            if (tid < generated) {
                st->live_tokens[next_buf][nb][tid] = st->live_tokens[buf][parent][tid];
            } else if (tid == generated) {
                st->live_tokens[next_buf][nb][generated] = tok;
            }
            if (tid >= prompt_len && tid < cur_pos) {
                st->kv_slot[next_buf][nb][tid] = st->kv_slot[buf][parent][tid];
            } else if (tid == cur_pos) {
                st->kv_slot[next_buf][nb][cur_pos] = (u8)parent;
            }
        }
        if (tid < n_kept) {
            u32* ctrl = (u32*)args->control;
            const u32 tok = st->next_tok[tid];
            st->cur_tokens[tid] = tok;
            st->live_score[tid] = st->next_score[tid];
            ctrl[tid] = tok;
            ctrl[8 + tid] = (u32)(cur_pos + 1);
        }
        if (tid == 0) {
            st->n_live = n_kept;
            st->buf_idx = next_buf;
            st->step = generated + 1;
        }
    }
    syncthreads();
}

// Autonomous single-launch Whisper Transformers beam-search megakernel (width <= 5)!
// Runs all steps generated = 1..limit on GPU with zero host syncs and zero KV cache copies.
extern "C" __global__ __attribute__((launch_bounds(512, 1))) void wd_beam_megakernel_m5(const WdMegaArgs* args) {
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = bid_x();
    const int G = nctaid_x();
    const int total_warps = G << 4;

    float* sm16 = (float*)mega_smem;
    float* sm_pair = sm16 + 16;
    u8* sm_pool = mega_smem + WD_SMEM_HDR_BYTES;

    u32* bars = (u32*)args->bars;
    u32 bar0 = 0u, bar1 = 0u;
    int bar_slot = 0;

    WdBeamState* st = (WdBeamState*)args->beam_state;
    const int prompt_len = st->prompt_len;
    const int topk_k = args->topk_k;

    while (ld_global_u32(&st->done) == 0u) {
        const int cur_m = (int)ld_global_u32(&st->n_live);
        const int buf_idx = (int)ld_global_u32(&st->buf_idx);
        const u8* kv_slots = &st->kv_slot[buf_idx][0][0];
        wd_run_decoder_step<5, false>(
            args, cur_m, 0, 1, topk_k, kv_slots, prompt_len,
            bid, tid, wid, lane, G, total_warps, sm16, sm_pair, sm_pool,
            bars, bar0, bar1, bar_slot);
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);
        if (bid == 0) {
            wd_beam_update_cta0(args, st, tid, sm_pool);
        }
        wd_grid_sync(bars, G, bar0, bar1, bar_slot);
    }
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

template <bool HALF>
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
        if (HALF) {
            u32x2* packed = (u32x2*)((u16*)out_ptr + (u64)bid * d);
            packed[idx] = {pack_f16x2(y.x, y.y), pack_f16x2(y.z, y.w)};
        } else {
            dst[idx] = y;
        }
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
        // Two-pass gate then up reusing one acc[MAX_M] array: reduces register pressure.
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

template <int MAX_M>
__device__ __forceinline__ void clm_megakernel_impl(const ClmMegaArgs* args) {
    constexpr bool FIXED_M = MAX_M == 1;
    constexpr bool TC = MAX_M >= 16;
    constexpr int M_TILES = MAX_M == 32 ? 2 : 1;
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
    const int m = FIXED_M ? 1 : (int)ld_global_u32(ctrl + 34);
    const int mode = (int)ld_global_u32(ctrl + 35);
    const int need_prefix_copy = (int)ld_global_u32(ctrl + 36);
    const int prefix_len = (int)ld_global_u32(ctrl + 37);
    const u32 argmax_target = ld_global_u32(ctrl + 38);
    const bool use_external_x = ld_global_u32(ctrl + 39) != 0;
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
        if (use_external_x) {
            if (emb_mult != 1.f) {
                for (int idx = bid * 128 + tid; idx < total_ed; idx += G * 128)
                    x_out[idx] *= emb_mult;
            }
        } else if (ekind >= CLM_KIND_I8_G32) {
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

        clm_mega_rms_norm<TC>(args->x_f32, layer->norm_attn_w, 0u, args->norm_eps,
                              args->norm_f32, sm4, 0, m, d, bid, tid, wid, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 0) * WD_BAR_STRIDE_U32], g_target);

        if (TC) {
            clm_mega_gemm_tc_splitk<M_TILES>(
                &layer->qkv, args->norm_f32, true, args->qkv_f32, m, qd + 2 * kv, d, false, 1.0f,
                bid, G, tid, wid, lane, sm_tc);
        } else {
            clm_mega_gemv<MAX_M, FIXED_M>(
                &layer->qkv, args->norm_f32, args->qkv_f32, m, qd + 2 * kv, d, false, 1.0f,
                lane, row0, total_warps);
        }
        grid_barrier_arrive_wait(&bars[(bar_base + 1) * WD_BAR_STRIDE_U32], g_target);

        clm_mega_qk_rope_kv(args, layer, l, m, first_pos, lane, row0, total_warps);
        grid_barrier_arrive_wait(&bars[(bar_base + 2) * WD_BAR_STRIDE_U32], g_target);

        clm_mega_gqa_attn(args, l, m, first_pos, bid, G, wid, lane, sm_act);
        grid_barrier_arrive_wait(&bars[(bar_base + 3) * WD_BAR_STRIDE_U32], g_target);

        if (TC) {
            clm_mega_gemm_tc_splitk<M_TILES>(
                &layer->out, args->att_f32, false, args->x_f32, m, d, qd, true, args->res_mult,
                bid, G, tid, wid, lane, sm_tc);
        } else {
            clm_mega_gemv<MAX_M, FIXED_M>(
                &layer->out, args->att_f32, args->x_f32, m, d, qd, true, args->res_mult,
                lane, row0, total_warps);
        }
        grid_barrier_arrive_wait(&bars[(bar_base + 4) * WD_BAR_STRIDE_U32], g_target);

        clm_mega_rms_norm<TC>(args->x_f32, layer->norm_mlp_w,
                              args->has_ffn_scales ? layer->ffn_scale : 0u, args->norm_eps,
                              args->norm_f32, sm4, 0, m, d, bid, tid, wid, lane);
        grid_barrier_arrive_wait(&bars[(bar_base + 5) * WD_BAR_STRIDE_U32], g_target);

        if (TC) {
            clm_mega_gate_up_silu_tc<M_TILES>(
                &layer->gate_up, args->norm_f32, args->ffn_f32, m, ffn, d,
                bid, G, tid, wid, lane, sm_tc);
        } else {
            clm_mega_gate_up_silu<MAX_M, FIXED_M>(
                &layer->gate_up, args->norm_f32, args->ffn_f32, m, ffn, d,
                lane, row0, total_warps);
        }
        grid_barrier_arrive_wait(&bars[(bar_base + 6) * WD_BAR_STRIDE_U32], g_target);

        if (TC) {
            clm_mega_gemm_tc_splitk<M_TILES>(
                &layer->down, args->ffn_f32, false, args->x_f32, m, d, ffn, true, args->res_mult,
                bid, G, tid, wid, lane, sm_tc);
        } else {
            clm_mega_gemv<MAX_M, FIXED_M>(
                &layer->down, args->ffn_f32, args->x_f32, m, d, ffn, true, args->res_mult,
                lane, row0, total_warps);
        }
        grid_barrier_arrive_wait(&bars[(bar_base + 7) * WD_BAR_STRIDE_U32], g_target);
    }

    const int lm_rows = (mode == 1) ? 1 : ((mode == 2) ? m : 0);
    const int lm_first = (mode == 1) ? (m - 1) : 0;
    if (lm_rows > 0) {
        if (lm_rows == 1) {
            clm_mega_rms_norm<false>(args->x_f32, args->final_norm_w, 0u, args->norm_eps,
                              args->norm_f32, sm4, lm_first, 1, d, bid, tid, wid, lane);
        } else {
            clm_mega_rms_norm<TC>(args->x_f32, args->final_norm_w, 0u, args->norm_eps,
                                  args->norm_f32, sm4, lm_first, lm_rows, d, bid, tid, wid, lane);
        }
    }
    grid_barrier_arrive_wait(&bars[(1 + n_layers * bar_stride) * WD_BAR_STRIDE_U32], g_target);
    if (lm_rows > 0) {
        if (lm_rows == 1) {
            clm_mega_lm_head_argmax<1, true>(args, 1, bid, G, wid, lane, row0, total_warps, sm_act);
        } else if (!TC) {
            clm_mega_lm_head_argmax<MAX_M, FIXED_M>(args, lm_rows, bid, G, wid, lane, row0, total_warps, sm_act);
        } else {
            clm_mega_lm_head_argmax_tc<M_TILES>(args, lm_rows, bid, G, tid, wid, lane, sm_tc);
        }
        grid_barrier_arrive_wait(&bars[(2 + n_layers * bar_stride) * WD_BAR_STRIDE_U32], argmax_target);
        clm_mega_argmax_reduce(args, lm_rows, bid, G, tid, wid, lane, sm_act);
    }
}

extern "C" __global__ void clm_megakernel_m1(const ClmMegaArgs* args) {
    clm_megakernel_impl<1>(args);
}

extern "C" __global__ void clm_megakernel_m6(const ClmMegaArgs* args) {
    clm_megakernel_impl<6>(args);
}


extern "C" __global__ void clm_megakernel_tc16(const ClmMegaArgs* args) {
    clm_megakernel_impl<16>(args);
}

extern "C" __global__ void clm_megakernel_tc32(const ClmMegaArgs* args) {
    clm_megakernel_impl<32>(args);
}

// NHWC activations and tap-major weights. Both convolutions stride by two.
template<bool First>
__device__ __forceinline__ void sub_conv(const float* x, const float* w, const float* b,
    float* y, int h, int width, int ch, int pad, int ow) {
    const int c = bid_y() * 256 + tid_x();
    const int tiles = (ow + 3) / 4;
    const int t = bid_x() / tiles, f0 = bid_x() % tiles * 4;
    const int r = t * 2 - pad, s = f0 * 2 - pad;
    __shared__ float patch[27];
    if (First) {
        if (tid_x() < 27) {
            const int a = r + tid_x() / 9, z = s + tid_x() % 9;
            patch[tid_x()] = (u32)a < (u32)h && (u32)z < (u32)width ? x[a * width + z] : 0.f;
        }
        syncthreads();
    }
    if (c >= ch) return;
    float wk[9], sum[4] = {b[c], b[c], b[c], b[c]};
#pragma unroll
    for (int j = 0; j < 9; ++j) wk[j] = w[j * ch + c];
#pragma unroll
    for (int dt = 0; dt < 3; ++dt) {
        float row[9];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int a = r + dt, z = s + j;
            row[j] = First ? patch[dt * 9 + j] :
                ((u32)a < (u32)h && (u32)z < (u32)width ? x[(a * width + z) * ch + c] : 0.f);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int j = 0; j < 3; ++j) sum[u] += row[u * 2 + j] * wk[dt * 3 + j];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (f0 + u < ow) y[(t * ow + f0 + u) * ch + c] = First ? fmaxf_fast(sum[u], 0.f) : sum[u];
    }
}

extern "C" __global__ void sub_conv0_relu_f32(const float* x, const float* w, const float* b,
    float* y, int h, int width, int ch, int pad, int ow) {
    sub_conv<true>(x,w,b,y,h,width,ch,pad,ow);
}

extern "C" __global__ void sub_dw_conv2d_f32(const float* x, const float* w, const float* b,
    float* y, int h, int width, int ch, int pad, int ow) {
    sub_conv<false>(x,w,b,y,h,width,ch,pad,ow);
}

// A nonzero bins scatters the final pointwise output into [time, channel, bin].
extern "C" __global__ void sub_gemm_f32(const float* x, const float* w, const float* b,
    float* y, int m, int n, int k, int relu, int bins) {
    __shared__ float a[16][65], wt[16][65];
    const int r = tid_x() / 16, c = tid_x() % 16;
    const int row0 = bid_x() * 64, col0 = bid_y() * 64;
    float sum[4][4] = {};
    for (int p = 0; p < k; p += 16) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = r + i * 16;
            a[c][t] = row0 + t < m && p + c < k ? x[(row0 + t) * k + p + c] : 0.f;
            wt[c][t] = col0 + t < n && p + c < k ? w[(col0 + t) * k + p + c] : 0.f;
        }
        syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int l = 0; l < 4; ++l)
                    sum[i][l] += a[j][r + i * 16] * wt[j][c + l * 16];
        }
        syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = row0 + r + i * 16;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int col = col0 + c + l * 16;
            if (row < m && col < n) {
                const float v = sum[i][l] + b[col];
                const int dst = bins ? (row / bins * n + col) * bins + row % bins : row * n + col;
                y[dst] = relu ? fmaxf_fast(v, 0.f) : v;
            }
        }
    }
}

// ============================================================================
// 8. Resident Cooperative Parakeet TDT / RNNT Greedy Megakernel (sm_80+)
//    Runs the ENTIRE greedy transducer decoding loop for one window on GPU in
//    ONE cooperative kernel launch (0 host round-trips per frame, L2-resident
//    F16 LSTM + decoder_projector + joint weights, fused joint + banned +
//    vocab/duration argmax). Returns only [count, tokens..., frames...].
// ============================================================================

struct TdtBestRec {
    float tok_val;
    u32 tok_id;
    float dur_val;
    u32 dur_id;
};

struct TdtMegaArgs {
    u64 enc_proj;
    u64 embed_f32;
    u64 lstm_w[4];
    u64 lstm_b[4];
    u64 dec_proj_w;
    u64 dec_proj_b;
    u64 joint_w;
    u64 joint_b;
    u64 banned_mask;
    u64 h_state;
    u64 c_state;
    u64 joined;
    u64 gates;
    u64 dec;
    u64 joint_in;
    u64 partials;
    u64 state_ctrl;
    u64 bars;
    u64 out_buf;
    i32 durations[16];
    i32 t;
    i32 dh;
    i32 n_layers;
    i32 vocab;
    i32 blank;
    i32 n_dur;
    i32 max_symbols;
    i32 start_zero;
    i32 max_out;
    i32 _pad;
};

__device__ __forceinline__ bool tdt_better(float va, u32 ia, float vb, u32 ib) {
    if (ia == 0xFFFFFFFFu) return false;
    if (ib == 0xFFFFFFFFu) return true;
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ float tdt_dot_f16x8_f32(u32x4 wv, f32x4 x0, f32x4 x1, float acc) {
    float w0, w1;
    wd_unpack_f16x2(wv.x, w0, w1); acc = fma_rn(w0, x0.x, acc); acc = fma_rn(w1, x0.y, acc);
    wd_unpack_f16x2(wv.y, w0, w1); acc = fma_rn(w0, x0.z, acc); acc = fma_rn(w1, x0.w, acc);
    wd_unpack_f16x2(wv.z, w0, w1); acc = fma_rn(w0, x1.x, acc); acc = fma_rn(w1, x1.y, acc);
    wd_unpack_f16x2(wv.w, w0, w1); acc = fma_rn(w0, x1.z, acc); acc = fma_rn(w1, x1.w, acc);
    return acc;
}

// 16-lane half-warp CTA-striped F16 GEMV reading SMEM input `sm_x` (100% lane efficiency
// on dh=640 / 2*dh=1280 with 128-bit LDS.128 broadcasts and 4,096 concurrent half-warps).
__device__ __noinline__ void tdt_gemv_f16_hw16_smem(
    const u16* __restrict__ w_base,
    const float* __restrict__ bias,
    const float* sm_x,
    float* __restrict__ y,
    int n, int k, int bid, int tid, int G)
{
    const int hwid = tid >> 4;
    const int hlane = tid & 15;
    const u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int total_hw = G << 5;
    const int stride2 = total_hw << 1;

    int row = hwid * G + bid;
    for (; row + total_hw < n; row += stride2) {
        const int r1 = row + total_hw;
        const u16* w0 = w_base + (u64)row * (u64)k;
        const u16* w1 = w_base + (u64)r1 * (u64)k;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int col = hlane << 3; col < k; col += 128) {
            const f32x4 x0 = *(const f32x4*)(sm_x + col);
            const f32x4 x1 = *(const f32x4*)(sm_x + col + 4);
            const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
            const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
            acc0 = tdt_dot_f16x8_f32(wv0, x0, x1, acc0);
            acc1 = tdt_dot_f16x8_f32(wv1, x0, x1, acc1);
        }
        const float s0 = warp_sum_16(acc0, hmask);
        const float s1 = warp_sum_16(acc1, hmask);
        if (hlane == 0) {
            const float b0 = bias ? ld_global_nc_f32(bias + row) : 0.0f;
            const float b1 = bias ? ld_global_nc_f32(bias + r1) : 0.0f;
            y[row] = s0 + b0;
            y[r1] = s1 + b1;
        }
    }
    for (; row < n; row += total_hw) {
        const u16* w0 = w_base + (u64)row * (u64)k;
        float acc0 = 0.0f;
        for (int col = hlane << 3; col < k; col += 128) {
            const f32x4 x0 = *(const f32x4*)(sm_x + col);
            const f32x4 x1 = *(const f32x4*)(sm_x + col + 4);
            const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
            acc0 = tdt_dot_f16x8_f32(wv0, x0, x1, acc0);
        }
        const float s0 = warp_sum_16(acc0, hmask);
        if (hlane == 0) {
            const float b0 = bias ? ld_global_nc_f32(bias + row) : 0.0f;
            y[row] = s0 + b0;
        }
    }
}

// 2-warp (64-lane) CTA-striped split-K F16 GEMV reading SMEM input `sm_x` for small `n`
// (dec_proj: n=640 finishes in 1 wave and 2 K-iterations across all 128 SMs).
__device__ __noinline__ void tdt_gemv_f16_split2_smem(
    const u16* __restrict__ w_base,
    const float* __restrict__ bias,
    const float* sm_x,
    float* __restrict__ y,
    int n, int k, float* sm_pair, int bid, int wid, int lane, int G)
{
    const int pair = wid >> 1;
    const int half_id = wid & 1;
    const int pair_row0 = pair * G + bid;
    const int pair_stride = G << 3;
    for (int base = 0; base < n; base += pair_stride) {
        const int row = base + pair_row0;
        float v = 0.0f;
        if (row < n) {
            const u16* w0 = w_base + (u64)row * (u64)k;
            float acc = 0.0f;
            for (int col = (lane << 3) + (half_id << 8); col < k; col += 512) {
                const f32x4 x0 = *(const f32x4*)(sm_x + col);
                const f32x4 x1 = *(const f32x4*)(sm_x + col + 4);
                const u32x4 wv = ld_global_nc_u32x4(w0 + col);
                acc = tdt_dot_f16x8_f32(wv, x0, x1, acc);
            }
            v = warp_sum(acc);
        }
        if (lane == 0) sm_pair[wid] = v;
        syncthreads();
        if (row < n && half_id == 0 && lane == 0) {
            const float sum = sm_pair[wid] + sm_pair[wid + 1];
            const float b0 = bias ? ld_global_nc_f32(bias + row) : 0.0f;
            y[row] = sum + b0;
        }
        if (base + pair_stride < n) syncthreads();
    }
}

__device__ __forceinline__ void tdt_grid_sync(u32* bars, int G, u32& bar0, u32& bar1, int& slot) {
    if (slot == 0) {
        bar0 += (u32)G;
        slot = 1;
        grid_barrier_arrive_wait(bars, bar0);
    } else {
        bar1 += (u32)G;
        slot = 0;
        grid_barrier_arrive_wait(bars + 32, bar1);
    }
}

// Runs all LSTM layers + dec_proj with fused in-CTA LSTM cell updates into SMEM
// and double-buffered (h_state, c_state) banks -> 3 grid syncs total (down from 6).
__device__ __forceinline__ void tdt_run_dec_step(
    const TdtMegaArgs* args,
    float* sm_x, float* sm_pair,
    int& st_bank,
    int bid, int tid, int wid, int lane, int G,
    u32* bars, u32& bar0, u32& bar1, int& bar_slot)
{
    const int dh = args->dh;
    const int n_layers = args->n_layers;
    const int state_n = n_layers * dh;
    const int src_off = st_bank * state_n;
    const int dst_off = (st_bank ^ 1) * state_n;
    float* h_state = (float*)args->h_state;
    float* c_state = (float*)args->c_state;
    float* gates = (float*)args->gates;
    float* dec = (float*)args->dec;

    for (int l = 0; l < n_layers; ++l) {
        tdt_gemv_f16_hw16_smem(
            (const u16*)args->lstm_w[l],
            (const float*)args->lstm_b[l],
            sm_x,
            gates,
            4 * dh,
            2 * dh,
            bid,
            tid,
            G);
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        for (int u = tid; u < dh; u += 512) {
            const float ig = sigmoid_val(ld_global_f32(gates + u));
            const float fg = sigmoid_val(ld_global_f32(gates + dh + u));
            const float gg = tanh_val(ld_global_f32(gates + 2 * dh + u));
            const float og = sigmoid_val(ld_global_f32(gates + 3 * dh + u));
            const float c_prev = ld_global_f32(c_state + src_off + l * dh + u);
            const float c_new = fma_rn(fg, c_prev, ig * gg);
            const float h_new = tanh_val(c_new) * og;
            sm_x[u] = h_new;
            if (l + 1 < n_layers) {
                sm_x[dh + u] = ld_global_f32(h_state + src_off + (l + 1) * dh + u);
            }
            if (bid == 0) {
                c_state[dst_off + l * dh + u] = c_new;
                h_state[dst_off + l * dh + u] = h_new;
            }
        }
        syncthreads();
    }
    if (dh <= (G << 3)) {
        tdt_gemv_f16_split2_smem(
            (const u16*)args->dec_proj_w,
            (const float*)args->dec_proj_b,
            sm_x,
            dec,
            dh,
            dh,
            sm_pair,
            bid,
            wid,
            lane,
            G);
    } else {
        tdt_gemv_f16_hw16_smem(
            (const u16*)args->dec_proj_w,
            (const float*)args->dec_proj_b,
            sm_x,
            dec,
            dh,
            dh,
            bid,
            tid,
            G);
    }
    st_bank ^= 1;
    tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
}

__device__ __forceinline__ void tdt_consider(
    int r, float val, int vocab, const u32* banned,
    float& w_tv, u32& w_ti, float& w_dv, u32& w_di)
{
    if (r < vocab) {
        if (banned) {
            const u32 word = ld_global_nc_u32(banned + (r >> 5));
            if ((word >> (r & 31)) & 1u) return;
        }
        if (tdt_better(val, (u32)r, w_tv, w_ti)) {
            w_tv = val;
            w_ti = (u32)r;
        }
    } else {
        const u32 di = (u32)(r - vocab);
        if (tdt_better(val, di, w_dv, w_di)) {
            w_dv = val;
            w_di = di;
        }
    }
}

extern "C" __global__ __attribute__((launch_bounds(512, 1))) void tdt_greedy_megakernel(const TdtMegaArgs* args) {
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hwid = tid >> 4;
    const int hlane = tid & 15;
    const u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int bid = bid_x();
    const int G = nctaid_x();
    const int total_hw = G << 5;
    const int stride2 = total_hw << 1;

    const int t = args->t;
    const int dh = args->dh;
    const int n_layers = args->n_layers;
    const int state_n = n_layers * dh;
    const int vocab = args->vocab;
    const int blank = args->blank;
    const int n_dur = args->n_dur;
    const int joint_n = vocab + n_dur;
    const int max_symbols = args->max_symbols;
    const int start_zero = args->start_zero;
    const int max_out = args->max_out;

    const float* enc_proj = (const float*)args->enc_proj;
    const float* embed = (const float*)args->embed_f32;
    const u16* joint_w = (const u16*)args->joint_w;
    const float* joint_b = (const float*)args->joint_b;
    const u32* banned = (const u32*)args->banned_mask;

    float* h_state = (float*)args->h_state;
    float* c_state = (float*)args->c_state;
    float* dec = (float*)args->dec;
    TdtBestRec* partials = (TdtBestRec*)args->partials;
    u32* state_ctrl = (u32*)args->state_ctrl;
    u32* bars = (u32*)args->bars;
    u32* out_buf = (u32*)args->out_buf;

    u32 bar0 = 0u;
    u32 bar1 = 0u;
    int bar_slot = 0;
    int st_bank = 0;

    __shared__ alignas(16) float sm_x[2048];
    __shared__ TdtBestRec sm_best[32];
    __shared__ float sm_pair[16];

    // Stage 0: zero bank-0 LSTM state, stage initial blank input into sm_x[0..2*dh], init ctrl.
    {
        for (int i = bid * 512 + tid; i < state_n; i += G * 512) {
            h_state[i] = 0.0f;
            c_state[i] = 0.0f;
        }
        for (int c = tid; c < dh; c += 512) {
            sm_x[c] = start_zero ? 0.0f : ld_global_nc_f32(embed + (u64)blank * (u64)dh + c);
            sm_x[dh + c] = 0.0f;
        }
        if (bid == 0 && tid == 0) {
            state_ctrl[0] = (t <= 0) ? 1u : 0u;
            state_ctrl[1] = 0u;
            state_ctrl[2] = 0u;
            state_ctrl[3] = 0u;
            state_ctrl[4] = 0u;
            state_ctrl[5] = (u32)blank;
            out_buf[0] = 0u;
        }
    }
    tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
    if (t <= 0) return;

    // Initial blank prediction step (3 grid syncs -> dec is globally ready).
    tdt_run_dec_step(args, sm_x, sm_pair, st_bank, bid, tid, wid, lane, G, bars, bar0, bar1, bar_slot);

    const float NEG_INF = bits_to_f32(0xFF800000u);

    while (true) {
        if (ld_global_u32(state_ctrl + 0) != 0u) break;

        // Stage A: In-CTA fused `sm_x[c] = relu(enc_proj[frame, c] + dec[c])` +
        // 16-lane half-warp joint GEMV + banned mask + CTA argmax.
        const u32 cur_frame = ld_global_u32(state_ctrl + 1);
        const float* ep = enc_proj + (u64)cur_frame * (u64)dh;
        for (int c = tid; c < dh; c += 512) {
            sm_x[c] = fmaxf_fast(ld_global_nc_f32(ep + c) + ld_global_f32(dec + c), 0.0f);
        }
        syncthreads();

        float w_tv = NEG_INF;
        u32 w_ti = 0xFFFFFFFFu;
        float w_dv = NEG_INF;
        u32 w_di = 0xFFFFFFFFu;

        int row = hwid * G + bid;
        for (; row + total_hw < joint_n; row += stride2) {
            const int r1 = row + total_hw;
            const u16* w0 = joint_w + (u64)row * (u64)dh;
            const u16* w1 = joint_w + (u64)r1 * (u64)dh;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (int col = hlane << 3; col < dh; col += 128) {
                const f32x4 x0 = *(const f32x4*)(sm_x + col);
                const f32x4 x1 = *(const f32x4*)(sm_x + col + 4);
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                acc0 = tdt_dot_f16x8_f32(wv0, x0, x1, acc0);
                acc1 = tdt_dot_f16x8_f32(wv1, x0, x1, acc1);
            }
            const float s0 = warp_sum_16(acc0, hmask);
            const float s1 = warp_sum_16(acc1, hmask);
            if (hlane == 0) {
                const float b0 = joint_b ? ld_global_nc_f32(joint_b + row) : 0.0f;
                const float b1 = joint_b ? ld_global_nc_f32(joint_b + r1) : 0.0f;
                tdt_consider(row, s0 + b0, vocab, banned, w_tv, w_ti, w_dv, w_di);
                tdt_consider(r1, s1 + b1, vocab, banned, w_tv, w_ti, w_dv, w_di);
            }
        }
        for (; row < joint_n; row += total_hw) {
            const u16* w0 = joint_w + (u64)row * (u64)dh;
            float acc0 = 0.0f;
            for (int col = hlane << 3; col < dh; col += 128) {
                const f32x4 x0 = *(const f32x4*)(sm_x + col);
                const f32x4 x1 = *(const f32x4*)(sm_x + col + 4);
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                acc0 = tdt_dot_f16x8_f32(wv0, x0, x1, acc0);
            }
            const float s0 = warp_sum_16(acc0, hmask);
            if (hlane == 0) {
                const float b0 = joint_b ? ld_global_nc_f32(joint_b + row) : 0.0f;
                tdt_consider(row, s0 + b0, vocab, banned, w_tv, w_ti, w_dv, w_di);
            }
        }

        if (hlane == 0) {
            sm_best[hwid] = {w_tv, w_ti, w_dv, w_di};
        }
        syncthreads();
        if (wid == 0) {
            TdtBestRec r = sm_best[lane];
            float btv = r.tok_val, bdv = r.dur_val;
            u32 bti = r.tok_id, bdi = r.dur_id;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float otv, odv; u32 oti, odi;
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(otv) : "f"(btv), "r"(off));
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(oti) : "r"(bti), "r"(off));
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(odv) : "f"(bdv), "r"(off));
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(odi) : "r"(bdi), "r"(off));
                if (tdt_better(otv, oti, btv, bti)) { btv = otv; bti = oti; }
                if (tdt_better(odv, odi, bdv, bdi)) { bdv = odv; bdi = odi; }
            }
            if (lane == 0) {
                partials[bid] = {btv, bti, bdv, bdi};
            }
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        // Stage B: CTA 0 reduces partials[0..G] across all 512 threads and updates state_ctrl.
        if (bid == 0) {
            float btv = NEG_INF;
            u32 bti = 0xFFFFFFFFu;
            float bdv = NEG_INF;
            u32 bdi = 0xFFFFFFFFu;
            for (int g = tid; g < G; g += 512) {
                const float tv = ld_global_f32(&partials[g].tok_val);
                const u32 ti = ld_global_u32(&partials[g].tok_id);
                if (tdt_better(tv, ti, btv, bti)) { btv = tv; bti = ti; }
                const float dv = ld_global_f32(&partials[g].dur_val);
                const u32 di = ld_global_u32(&partials[g].dur_id);
                if (tdt_better(dv, di, bdv, bdi)) { bdv = dv; bdi = di; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float otv, odv; u32 oti, odi;
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(otv) : "f"(btv), "r"(off));
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(oti) : "r"(bti), "r"(off));
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(odv) : "f"(bdv), "r"(off));
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(odi) : "r"(bdi), "r"(off));
                if (tdt_better(otv, oti, btv, bti)) { btv = otv; bti = oti; }
                if (tdt_better(odv, odi, bdv, bdi)) { bdv = odv; bdi = odi; }
            }
            if (lane == 0) {
                sm_best[wid] = {btv, bti, bdv, bdi};
            }
            syncthreads();
            if (wid == 0) {
                float ftv = NEG_INF, fdv = NEG_INF;
                u32 fti = 0xFFFFFFFFu, fdi = 0xFFFFFFFFu;
                if (lane < 16) {
                    const TdtBestRec cand = sm_best[lane];
                    ftv = cand.tok_val; fti = cand.tok_id;
                    fdv = cand.dur_val; fdi = cand.dur_id;
                }
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float otv, odv; u32 oti, odi;
                    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(otv) : "f"(ftv), "r"(off));
                    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(oti) : "r"(fti), "r"(off));
                    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(odv) : "f"(fdv), "r"(off));
                    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(odi) : "r"(fdi), "r"(off));
                    if (tdt_better(otv, oti, ftv, fti)) { ftv = otv; fti = oti; }
                    if (tdt_better(odv, odi, fdv, fdi)) { fdv = odv; fdi = odi; }
                }
                if (lane == 0) {
                    const int tok = (fti == 0xFFFFFFFFu) ? blank : (int)fti;
                    int dur = 0;
                    if (n_dur > 0) {
                        const int di = (fdi == 0xFFFFFFFFu) ? 0 : (int)fdi;
                        dur = args->durations[di];
                    }
                    int frame = (int)state_ctrl[1];
                    int symbols = (int)state_ctrl[2];
                    u32 count = state_ctrl[3];
                    u32 need_dec = 0u;
                    u32 overflow = 0u;
                    if (tok == blank) {
                        if (dur < 1) dur = 1;
                    } else {
                        if ((int)count < max_out) {
                            out_buf[1 + count] = (u32)tok;
                            out_buf[1 + (u32)max_out + count] = (u32)frame;
                            count += 1u;
                        } else {
                            overflow = 1u;
                        }
                        need_dec = 1u;
                        symbols += 1;
                        if (dur == 0 && symbols >= max_symbols) {
                            dur = 1;
                        }
                    }
                    if (dur > 0) {
                        symbols = 0;
                    }
                    const int next_frame = frame + dur;
                    const u32 done = (overflow || next_frame >= t) ? 1u : 0u;
                    if (done) {
                        need_dec = 0u;
                        out_buf[0] = overflow ? 0xFFFFFFFFu : count;
                    }
                    state_ctrl[0] = done;
                    state_ctrl[1] = (u32)next_frame;
                    state_ctrl[2] = (u32)symbols;
                    state_ctrl[3] = count;
                    state_ctrl[4] = need_dec;
                    state_ctrl[5] = (u32)tok;
                }
            }
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        if (ld_global_u32(state_ctrl + 0) != 0u) break;
        if (ld_global_u32(state_ctrl + 4) != 0u) {
            const u32 tok = ld_global_u32(state_ctrl + 5);
            const int src_off = st_bank * state_n;
            for (int c = tid; c < dh; c += 512) {
                sm_x[c] = (start_zero && (int)tok == blank)
                    ? 0.0f
                    : ld_global_nc_f32(embed + (u64)tok * (u64)dh + c);
                if (n_layers > 0) {
                    sm_x[dh + c] = ld_global_f32(h_state + src_off + c);
                }
            }
            syncthreads();
            tdt_run_dec_step(args, sm_x, sm_pair, st_bank, bid, tid, wid, lane, G, bars, bar0, bar1, bar_slot);
        }
    }
}

// ============================================================================
// 9. Full Resident CUDA Cohere Transcribe 2 Engine (sm_80+)
//    - SiLU depthwise-separable stride-2 subsampling with t_valid masking
//    - Fused RMSNorm / Residual+RMSNorm / SwiGLU with group-32/128 quantization
//    - Fused QK-RMSNorm + Halves RoPE -> packed F16 QKV
//    - Tensor Core Bidirectional FlashAttention (hd=160 & hd=128 + general)
//    - Cross-KV K-RMSNorm + head-major F16 pack
//    - Autonomous single-launch Cooperative GQA Decoder Megakernel (prefill +
//      all greedy tokens until EOS/max_length, native Q8_0/I8/F16, zero host sync)
// ============================================================================

template <bool First>
__device__ __forceinline__ void cohere2_sub_conv_impl(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int h_in, int w_in, int ch, int h_out, int hv_out, int w_out)
{
    const int c = bid_y() * 256 + tid_x();
    const int tiles = (w_out + 3) >> 2;
    const int oh = bid_x() / tiles;
    const int ow0 = (bid_x() - oh * tiles) << 2;
    if (oh >= h_out) return;
    if (oh >= hv_out) {
        if (c < ch) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (ow0 + u < w_out) y[((u64)oh * w_out + (ow0 + u)) * ch + c] = 0.0f;
            }
        }
        return;
    }
    const int r = oh * 2 - 1;
    const int s = ow0 * 2 - 1;
    __shared__ float patch[27];
    if (First) {
        if (tid_x() < 27) {
            const int a = r + tid_x() / 9;
            const int z = s + tid_x() % 9;
            patch[tid_x()] = ((u32)a < (u32)h_in && (u32)z < (u32)w_in)
                ? x[(u64)a * w_in + z]
                : 0.0f;
        }
        syncthreads();
    }
    if (c >= ch) return;
    float wk[9];
    const float bv = b[c];
    float sum[4] = {bv, bv, bv, bv};
#pragma unroll
    for (int j = 0; j < 9; ++j) wk[j] = w[(u64)j * ch + c];
#pragma unroll
    for (int dt = 0; dt < 3; ++dt) {
        float row[9];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int a = r + dt;
            const int z = s + j;
            row[j] = First
                ? patch[dt * 9 + j]
                : (((u32)a < (u32)h_in && (u32)z < (u32)w_in)
                    ? x[((u64)a * w_in + z) * ch + c]
                    : 0.0f);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                sum[u] = fma_rn(row[u * 2 + j], wk[dt * 3 + j], sum[u]);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (ow0 + u < w_out) {
            y[((u64)oh * w_out + (ow0 + u)) * ch + c] = First ? silu_val(sum[u]) : sum[u];
        }
    }
}

extern "C" __global__ void cohere2_sub_conv0_silu_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ y, int h_in, int w_in, int ch, int h_out, int hv_out, int w_out)
{
    cohere2_sub_conv_impl<true>(x, w, b, y, h_in, w_in, ch, h_out, hv_out, w_out);
}

extern "C" __global__ void cohere2_sub_dw2d_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ y, int h_in, int w_in, int ch, int h_out, int hv_out, int w_out)
{
    cohere2_sub_conv_impl<false>(x, w, b, y, h_in, w_in, ch, h_out, hv_out, w_out);
}

extern "C" __global__ void cohere2_silu_mask_f32(
    float* __restrict__ x, int rows_valid, int rows_total, int cols)
{
    const int i = bid_x() * 256 + tid_x();
    const int total = rows_total * cols;
    if (i >= total) return;
    const int row = i / cols;
    x[i] = (row < rows_valid) ? silu_val(x[i]) : 0.0f;
}

extern "C" __global__ void cohere2_sub_flatten_f32(
    const float* __restrict__ x, float* __restrict__ y, int h, int w, int ch)
{
    const int i = bid_x() * 256 + tid_x();
    const int total = h * w * ch;
    if (i >= total) return;
    const int hw = i / ch;
    const int c = i - hw * ch;
    const int oh = hw / w;
    const int ow = hw - oh * w;
    y[((u64)oh * ch + c) * w + ow] = x[i];
}

extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int rows, int d, float eps)
{
    const int row = bid_x();
    if (row >= rows) return;
    const int tid = tid_x();
    __shared__ float smem[8];
    const u64 base = (u64)row * d;
    float ss = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float v = x[base + i];
        ss = fma_rn(v, v, ss);
    }
    const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(ss, tid, smem), (float)d) + eps));
    for (int i = tid; i < d; i += 256) {
        y[base + i] = x[base + i] * (inv * w[i]);
    }
}

extern "C" __global__ void res_scale_rmsnorm_f32(
    float* __restrict__ x, const float* __restrict__ branch, float scale,
    const float* __restrict__ w, float* __restrict__ y, int rows, int d, float eps)
{
    const int row = bid_x();
    if (row >= rows) return;
    const int tid = tid_x();
    __shared__ float smem[8];
    const u64 base = (u64)row * d;
    float ss = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float v = fma_rn(scale, branch[base + i], x[base + i]);
        x[base + i] = v;
        ss = fma_rn(v, v, ss);
    }
    const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(ss, tid, smem), (float)d) + eps));
    for (int i = tid; i < d; i += 256) {
        y[base + i] = x[base + i] * (inv * w[i]);
    }
}

template <bool HAS_RES, int GSHIFT>
__device__ __forceinline__ void rmsnorm_quant_i8_impl(
    float* __restrict__ x_mut,
    const float* __restrict__ x_ro,
    const float* __restrict__ branch,
    float res_scale,
    const float* __restrict__ w,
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
        float cached[8];
        float ss = 0.0f;
        int it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 7) + (lane << 2);
            f32x4 xv;
            if (HAS_RES) {
                xv = *(const f32x4*)(x_mut + base + col);
                const f32x4 bv = *(const f32x4*)(branch + base + col);
                xv.x = fma_rn(res_scale, bv.x, xv.x);
                xv.y = fma_rn(res_scale, bv.y, xv.y);
                xv.z = fma_rn(res_scale, bv.z, xv.z);
                xv.w = fma_rn(res_scale, bv.w, xv.w);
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
            ss = fma_rn(xv.x, xv.x, ss);
            ss = fma_rn(xv.y, xv.y, ss);
            ss = fma_rn(xv.z, xv.z, ss);
            ss = fma_rn(xv.w, xv.w, ss);
        }
        const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(ss, tid, smem), (float)d) + eps));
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
            const float y0 = xv.x * (inv * wv.x);
            const float y1 = xv.y * (inv * wv.y);
            const float y2 = xv.z * (inv * wv.z);
            const float y3 = xv.w * (inv * wv.w);
            const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
            const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
            const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
            const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
            const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
            const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
            const float inv_s = use_inv ? div_rn(1.0f, scale) : 1.0f;
            const i8 q0 = quant_scalar(y0, scale, inv_s, use_inv);
            const i8 q1 = quant_scalar(y1, scale, inv_s, use_inv);
            const i8 q2 = quant_scalar(y2, scale, inv_s, use_inv);
            const i8 q3 = quant_scalar(y3, scale, inv_s, use_inv);
            *(u32*)(yq + base + col) =
                ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
            if (lane == 0) ys[(u64)g * rows + row] = scale;
        }
    } else {
        float cached[8];
        float ss = 0.0f;
        int it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 5) + lane;
            float xv;
            if (HAS_RES) {
                xv = fma_rn(res_scale, branch[base + col], x_mut[base + col]);
                x_mut[base + col] = xv;
            } else {
                xv = x_ro[base + col];
            }
            if (it < 8) cached[it] = xv;
            ss = fma_rn(xv, xv, ss);
        }
        const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_256(ss, tid, smem), (float)d) + eps));
        it = 0;
        for (int g = wid; g < groups; g += 8, ++it) {
            const int col = (g << 5) + lane;
            const float xv = (it < 8) ? cached[it] : (HAS_RES ? x_mut : x_ro)[base + col];
            const float yv = xv * (inv * w[col]);
            const float peak = warp_max((yv == yv) ? fabsf_fast(yv) : 0.0f);
            const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
            const float inv_s = use_inv ? div_rn(1.0f, scale) : 1.0f;
            yq[base + col] = quant_scalar(yv, scale, inv_s, use_inv);
            if (lane == 0) ys[(u64)g * rows + row] = scale;
        }
    }
}

extern "C" __global__ void rmsnorm_quant_i8(
    const float* __restrict__ x, const float* __restrict__ w,
    i8* __restrict__ yq, float* __restrict__ ys,
    int rows, int d, float eps, int gshift)
{
    if (gshift == 7) {
        rmsnorm_quant_i8_impl<false, 7>(0, x, 0, 0.0f, w, yq, ys, rows, d, eps);
    } else {
        rmsnorm_quant_i8_impl<false, 5>(0, x, 0, 0.0f, w, yq, ys, rows, d, eps);
    }
}

extern "C" __global__ void res_scale_rmsnorm_quant_i8(
    float* __restrict__ x, const float* __restrict__ branch, float scale,
    const float* __restrict__ w, i8* __restrict__ yq, float* __restrict__ ys,
    int rows, int d, float eps, int gshift)
{
    if (gshift == 7) {
        rmsnorm_quant_i8_impl<true, 7>(x, 0, branch, scale, w, yq, ys, rows, d, eps);
    } else {
        rmsnorm_quant_i8_impl<true, 5>(x, 0, branch, scale, w, yq, ys, rows, d, eps);
    }
}

extern "C" __global__ void swiglu_f32(
    const float* __restrict__ wide, float* __restrict__ out, int rows, int ffn)
{
    const int i = bid_x() * 256 + tid_x();
    const int total = rows * ffn;
    if (i >= total) return;
    const int row = i / ffn;
    const int col = i - row * ffn;
    const u64 base = (u64)row * (u64)(2 * ffn);
    out[i] = silu_val(wide[base + col]) * wide[base + ffn + col];
}

extern "C" __global__ void swiglu_quant_i8(
    const float* __restrict__ wide, i8* __restrict__ xq, float* __restrict__ xs,
    int rows, int ffn, int gshift)
{
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groups_per_row = ffn >> gshift;
    const int group_global = (bid_x() << 2) + wid;
    if (group_global >= rows * groups_per_row) return;

    const int row = group_global / groups_per_row;
    const int g = group_global - row * groups_per_row;
    const u64 src_row = (u64)row * (u64)(2 * ffn);
    const u64 dst_row = (u64)row * (u64)ffn;

    if (gshift == 7) {
        const int col = (g << 7) + (lane << 2);
        const f32x4 gv = *(const f32x4*)(wide + src_row + col);
        const f32x4 uv = *(const f32x4*)(wide + src_row + ffn + col);
        const float y0 = silu_val(gv.x) * uv.x;
        const float y1 = silu_val(gv.y) * uv.y;
        const float y2 = silu_val(gv.z) * uv.z;
        const float y3 = silu_val(gv.w) * uv.w;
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
        *(u32*)(xq + dst_row + col) =
            ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
        if (lane == 0) xs[(u64)g * rows + row] = scale;
    } else {
        const int col = (g << 5) + lane;
        const float y = silu_val(wide[src_row + col]) * wide[src_row + ffn + col];
        const float peak = warp_max((y == y) ? fabsf_fast(y) : 0.0f);
        const float scale = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
        const bool use_inv = (scale > 1.0e-35f && scale < 3.4028234e38f);
        const float inv = use_inv ? div_rn(1.0f, scale) : 1.0f;
        xq[dst_row + col] = quant_scalar(y, scale, inv, use_inv);
        if (lane == 0) xs[(u64)g * rows + row] = scale;
    }
}

extern "C" __global__ void cohere2_glu_mask_f32(
    const float* __restrict__ wide, float* __restrict__ gated,
    const int* __restrict__ lengths, int d)
{
    const int t_pad = lengths[1];
    const int t_valid = lengths[2];
    const int i = bid_x() * 256 + tid_x();
    const int total = t_pad * d;
    if (i >= total) return;
    const int row = i / d;
    const int col = i - row * d;
    if (row < t_valid) {
        const u64 base = (u64)row * (u64)(2 * d);
        gated[i] = wide[base + col] * sigmoid_val(wide[base + d + col]);
    } else {
        gated[i] = 0.0f;
    }
}

extern "C" __global__ void cohere2_qk_norm_rope_f16(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_cs,
    u16* __restrict__ qkv_f16,
    const int* __restrict__ lengths,
    int heads, int hd, float eps, float attn_scale)
{
    const int row = bid_x();
    const int head = bid_y();
    const int t_pad = lengths[1];
    const int t_valid = lengths[2];
    if (row >= t_pad || head >= heads) return;

    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int d = heads * hd;
    const int half = hd >> 1;
    const u64 row_base = (u64)row * (u64)(3 * d);
    const int head_off = head * hd;

    __shared__ float sm_h[256];
    __shared__ float sm4[4];

    // 1. Q: RMSNorm + Halves RoPE + pre-scale -> F16
    {
        float ss = 0.0f;
        for (int i = tid; i < hd; i += 128) {
            const float v = qkv_f32[row_base + head_off + i];
            sm_h[i] = v;
            ss = fma_rn(v, v, ss);
        }
        const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_128_fast(ss, wid, lane, sm4), (float)hd) + eps));
        for (int i = tid; i < hd; i += 128) {
            sm_h[i] = sm_h[i] * (inv * q_norm_w[i]);
        }
        syncthreads();
        const float* cs = rope_cs + (u64)row * (u64)hd;
        for (int i = tid; i < half; i += 128) {
            const float a = sm_h[i];
            const float b = sm_h[i + half];
            const float c = ld_global_nc_f32(cs + i);
            const float s = ld_global_nc_f32(cs + half + i);
            qkv_f16[row_base + head_off + i] = f32_to_f16_bits((a * c - b * s) * attn_scale);
            qkv_f16[row_base + head_off + i + half] = f32_to_f16_bits((b * c + a * s) * attn_scale);
        }
        syncthreads();
    }

    // 2. K (valid rows): RMSNorm + Halves RoPE -> F16, and V -> F16
    if (row < t_valid) {
        const u64 k_base = row_base + (u64)d + head_off;
        const u64 v_base = row_base + (u64)(2 * d) + head_off;
        float ss = 0.0f;
        for (int i = tid; i < hd; i += 128) {
            const float v = qkv_f32[k_base + i];
            sm_h[i] = v;
            ss = fma_rn(v, v, ss);
        }
        const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_128_fast(ss, wid, lane, sm4), (float)hd) + eps));
        for (int i = tid; i < hd; i += 128) {
            sm_h[i] = sm_h[i] * (inv * k_norm_w[i]);
        }
        syncthreads();
        const float* cs = rope_cs + (u64)row * (u64)hd;
        for (int i = tid; i < half; i += 128) {
            const float a = sm_h[i];
            const float b = sm_h[i + half];
            const float c = ld_global_nc_f32(cs + i);
            const float s = ld_global_nc_f32(cs + half + i);
            qkv_f16[k_base + i] = f32_to_f16_bits(a * c - b * s);
            qkv_f16[k_base + i + half] = f32_to_f16_bits(b * c + a * s);
        }
        for (int i = tid; i < hd; i += 128) {
            qkv_f16[v_base + i] = f32_to_f16_bits(qkv_f32[v_base + i]);
        }
    }
}

template <int HD8>
__device__ __forceinline__ int c2_swiz_col(int r, int c) {
    constexpr int FULL8 = HD8 & ~7;
    if (c < FULL8) {
        return (c & ~7) | ((c & 7) ^ (r & 7));
    }
    return FULL8 | ((c & 3) ^ ((r >> 1) & 3));
}

template <int HD>
__device__ __forceinline__ void cohere2_flash_attn_tc_impl(
    const u16* __restrict__ qkv_f16,
    float* __restrict__ out,
    const int* __restrict__ lengths,
    int heads)
{
    constexpr int HD8 = HD / 8;   // 20 for hd=160, 16 for hd=128, 12 for hd=96
    constexpr int KD = HD / 16;   // 10 for hd=160, 8 for hd=128, 6 for hd=96
    constexpr int BQ = 64;
    constexpr int BK = 32;

    const int t_pad = lengths[1];
    const int t_valid = lengths[2];
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int head = bid_y();
    const int q_block = bid_x() * BQ;
    if (q_block >= t_pad || head >= heads) return;

    const int d = heads * HD;
    const int qkv_stride8 = (3 * d) >> 3;
    const int head_off8 = head * HD8;
    const int k_off8 = (d >> 3) + head_off8;
    const int v_off8 = (2 * (d >> 3)) + head_off8;
    const u32x4* qkv8 = (const u32x4*)qkv_f16;

    __shared__ u32x4 q_smem[BQ * HD8];
    __shared__ u32x4 k_smem[BK * HD8];
    __shared__ u32x4 v_smem[BK * HD8];

    // Load Q[64, HD] once into q_smem (already pre-scaled by 1/sqrt(HD) in F16!).
    const int q_total8 = BQ * HD8;
    for (int idx = tid; idx < q_total8; idx += 128) {
        const int r = idx / HD8;
        const int c = idx - r * HD8;
        const int gq = q_block + r;
        u32x4 qv = {0u, 0u, 0u, 0u};
        if (gq < t_pad) {
            qv = ld_global_nc_u32x4(qkv8 + (u64)gq * qkv_stride8 + head_off8 + c);
        }
        q_smem[r * HD8 + c2_swiz_col<HD8>(r, c)] = qv;
    }
    syncthreads();

    float o_acc[HD8][4];
#pragma unroll
    for (int dt = 0; dt < HD8; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m_row[2] = {-1e30f, -1e30f};
    float l_row[2] = {0.0f, 0.0f};

    const int q_warp_base = wid * 16;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const float neg_inf = bits_to_f32(0xff800000u);
    const int kv_total8 = BK * HD8;

    for (int k_tile = 0; k_tile < t_valid; k_tile += BK) {
        for (int idx = tid; idx < kv_total8; idx += 128) {
            const int r = idx / HD8;
            const int c = idx - r * HD8;
            const int gk = k_tile + r;
            const int slot = r * HD8 + c2_swiz_col<HD8>(r, c);
            u32x4 kv = {0u, 0u, 0u, 0u};
            u32x4 vv = {0u, 0u, 0u, 0u};
            if (gk < t_valid) {
                const u64 row_base = (u64)gk * qkv_stride8;
                kv = ld_global_nc_u32x4(qkv8 + row_base + k_off8 + c);
                vv = ld_global_nc_u32x4(qkv8 + row_base + v_off8 + c);
            }
            k_smem[slot] = kv;
            v_smem[slot] = vv;
        }
        syncthreads();

        float s_acc[4][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            s_acc[kt][0] = 0.0f;
            s_acc[kt][1] = 0.0f;
            s_acc[kt][2] = 0.0f;
            s_acc[kt][3] = 0.0f;
        }
#pragma unroll
        for (int kd = 0; kd < KD; ++kd) {
            const int qr = q_warp_base + (lane & 15);
            const int qc = (kd << 1) + (lane >> 4);
            u32 a0, a1, a2, a3;
            ldmatrix_x4(smem_u32(&q_smem[qr * HD8 + c2_swiz_col<HD8>(qr, qc)]), a0, a1, a2, a3);
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int br = (kp * 2 + (lane >> 4)) * 8 + (lane & 7);
                const int bc = (kd << 1) + ((lane >> 3) & 1);
                u32 b0, b1, b2, b3;
                ldmatrix_x4(smem_u32(&k_smem[br * HD8 + c2_swiz_col<HD8>(br, bc)]), b0, b1, b2, b3);
                mma_m16n8k16_f16(
                    s_acc[kp * 2][0], s_acc[kp * 2][1], s_acc[kp * 2][2], s_acc[kp * 2][3],
                    a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_f16(
                    s_acc[kp * 2 + 1][0], s_acc[kp * 2 + 1][1], s_acc[kp * 2 + 1][2], s_acc[kp * 2 + 1][3],
                    a0, a1, a2, a3, b2, b3);
            }
        }

        float tmax0 = neg_inf;
        float tmax1 = neg_inf;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int key0 = k_tile + kt * 8 + tid4 * 2;
            const int key1 = key0 + 1;
            if (key0 >= t_valid) { s_acc[kt][0] = neg_inf; s_acc[kt][2] = neg_inf; }
            if (key1 >= t_valid) { s_acc[kt][1] = neg_inf; s_acc[kt][3] = neg_inf; }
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

        if (warp_any(alpha0 != 1.f || alpha1 != 1.f)) {
#pragma unroll
            for (int dt = 0; dt < HD8; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }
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

            const float p00 = (k0a < t_valid) ? expf_fast(s_acc[kt0][0] - m_new0) : 0.0f;
            const float p01 = (k0b < t_valid) ? expf_fast(s_acc[kt0][1] - m_new0) : 0.0f;
            const float p02 = (k0a < t_valid) ? expf_fast(s_acc[kt0][2] - m_new1) : 0.0f;
            const float p03 = (k0b < t_valid) ? expf_fast(s_acc[kt0][3] - m_new1) : 0.0f;

            const float p10 = (k1a < t_valid) ? expf_fast(s_acc[kt1][0] - m_new0) : 0.0f;
            const float p11 = (k1b < t_valid) ? expf_fast(s_acc[kt1][1] - m_new0) : 0.0f;
            const float p12 = (k1a < t_valid) ? expf_fast(s_acc[kt1][2] - m_new1) : 0.0f;
            const float p13 = (k1b < t_valid) ? expf_fast(s_acc[kt1][3] - m_new1) : 0.0f;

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

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int vr = ks * 16 + (lane & 15);
#pragma unroll
            for (int dp = 0; dp < HD8 / 2; ++dp) {
                const int dt = dp * 2 + (lane >> 4);
                u32 v0, v1, v2, v3;
                ldmatrix_x4_trans(smem_u32(&v_smem[vr * HD8 + c2_swiz_col<HD8>(vr, dt)]), v0, v1, v2, v3);
                mma_m16n8k16_f16(
                    o_acc[dp * 2][0], o_acc[dp * 2][1], o_acc[dp * 2][2], o_acc[dp * 2][3],
                    p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                    v0, v1);
                mma_m16n8k16_f16(
                    o_acc[dp * 2 + 1][0], o_acc[dp * 2 + 1][1], o_acc[dp * 2 + 1][2], o_acc[dp * 2 + 1][3],
                    p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                    v2, v3);
            }
        }
        syncthreads();
    }

    const float inv_l0 = (l_row[0] > 0.0f) ? div_rn(1.0f, l_row[0]) : 0.0f;
    const float inv_l1 = (l_row[1] > 0.0f) ? div_rn(1.0f, l_row[1]) : 0.0f;
    const int gr0 = q_block + q_warp_base + group_id;
    const int gr1 = gr0 + 8;
    const int out_head_off = head * HD;

    if (gr0 < t_pad) {
        const u64 base = (u64)gr0 * d + out_head_off;
#pragma unroll
        for (int dt = 0; dt < HD8; ++dt) {
            const int c = dt * 8 + tid4 * 2;
            out[base + c] = o_acc[dt][0] * inv_l0;
            out[base + c + 1] = o_acc[dt][1] * inv_l0;
        }
    }
    if (gr1 < t_pad) {
        const u64 base = (u64)gr1 * d + out_head_off;
#pragma unroll
        for (int dt = 0; dt < HD8; ++dt) {
            const int c = dt * 8 + tid4 * 2;
            out[base + c] = o_acc[dt][2] * inv_l1;
            out[base + c + 1] = o_acc[dt][3] * inv_l1;
        }
    }
}

extern "C" __global__ void cohere2_flash_attn_hd160(
    const u16* __restrict__ qkv_f16, float* __restrict__ out,
    const int* __restrict__ lengths, int heads)
{
    cohere2_flash_attn_tc_impl<160>(qkv_f16, out, lengths, heads);
}

extern "C" __global__ void cohere2_flash_attn_hd128(
    const u16* __restrict__ qkv_f16, float* __restrict__ out,
    const int* __restrict__ lengths, int heads)
{
    cohere2_flash_attn_tc_impl<128>(qkv_f16, out, lengths, heads);
}

extern "C" __global__ void cohere2_flash_attn_hd96(
    const u16* __restrict__ qkv_f16, float* __restrict__ out,
    const int* __restrict__ lengths, int heads)
{
    cohere2_flash_attn_tc_impl<96>(qkv_f16, out, lengths, heads);
}

extern "C" __global__ void cohere2_cross_kv_knorm_f16(
    const float* __restrict__ kv_f32,
    const float* __restrict__ k_norm_w,
    u16* __restrict__ dst_f16,
    int frames, int heads, int hd, float eps)
{
    const int frame = bid_x();
    const int head = bid_y();
    if (frame >= frames || head >= heads) return;
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int qd = heads * hd;
    const u64 k_src = (u64)frame * (u64)(2 * qd) + (u64)(head * hd);
    const u64 v_src = k_src + (u64)qd;
    const u64 dst_base = ((u64)head * (u64)frames + (u64)frame) * (u64)(2 * hd);

    __shared__ float sm4[4];
    float ss = 0.0f;
    for (int i = tid; i < hd; i += 128) {
        const float v = kv_f32[k_src + i];
        ss = fma_rn(v, v, ss);
    }
    const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_128_fast(ss, wid, lane, sm4), (float)hd) + eps));
    for (int i = tid; i < hd; i += 128) {
        dst_f16[dst_base + i] = f32_to_f16_bits(kv_f32[k_src + i] * (inv * k_norm_w[i]));
        dst_f16[dst_base + hd + i] = f32_to_f16_bits(kv_f32[v_src + i]);
    }
}

// ============================================================================
// Autonomous Cooperative Cohere 2 Greedy Decoder Megakernel (sm_80+)
// Runs prompt prefill + all autoregressive greedy tokens until EOS / max_length
// in ONE cooperative kernel launch with native Q8_0/I8 dp4a and F16 GEMV.
// ============================================================================

#define C2_MAT_BIAS 1
#define C2_MAT_INT8 2

struct C2MatDesc {
    u64 w_ptr;
    u64 s_ptr;
    u64 bias_ptr;
    i32 n;
    i32 k;
    i32 flags;
    i32 gshift;
};

struct C2DecLayerDesc {
    u64 norm_self_w;
    u64 self_q_norm_w;
    u64 self_k_norm_w;
    u64 norm_cross_w;
    u64 cross_q_norm_w;
    u64 norm_ff_w;
    C2MatDesc self_qkv;
    C2MatDesc self_out;
    C2MatDesc cross_q;
    C2MatDesc cross_out;
    C2MatDesc ff_gate_up;
    C2MatDesc ff_down;
};

struct C2BestRec {
    float val;
    u32 id;
};

struct C2DecArgs {
    u64 layers_ptr;
    u64 final_norm_w;
    u64 rope_cs;
    u64 cross_kv_f16;
    u64 k_cache_f16;
    u64 v_cache_f16;
    u64 x_f32;
    u64 norm_f32;
    u64 qkv_f32;
    u64 att_f32;
    u64 ffn_f32;
    u64 x_q8;
    u64 x_qs;
    u64 partials;
    u64 cross_partial;
    u64 state_ctrl;
    u64 bars;
    u64 out_buf;
    C2MatDesc embed;
    u32 prompt[32];
    float rms_eps;
    i32 n_layers;
    i32 d;
    i32 heads;
    i32 kv_heads;
    i32 ffn;
    i32 vocab;
    i32 frames;
    i32 prompt_len;
    i32 max_length;
    i32 eos;
    i32 max_out;
};

__device__ __forceinline__ float block_sum_512(float val, int tid, float* sm16) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    val = warp_sum(val);
    if (lane == 0) sm16[wid] = val;
    syncthreads();
    if (wid == 0) {
        float s = (lane < 16) ? sm16[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) sm16[0] = s;
    }
    syncthreads();
    return sm16[0];
}

// In-CTA RMSNorm (+ optional Q8 quantization) into shared memory (512 threads = 16 warps).
// Eliminates global norm barriers and serves GEMV inputs from 1-cycle SMEM.
__device__ __forceinline__ void c2_dec_rmsnorm_smem(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* sm_norm,
    i8* sm_xq,
    float* sm_xs,
    int d, float eps, int q_gshift,
    int tid, int wid, int lane, float* sm16)
{
    const int d4 = d >> 2;
    const f32x4* w4 = (const f32x4*)w;
    f32x4 reg[2];
    float ss = 0.0f;
    int it = 0;
    for (int idx = tid; idx < d4; idx += 512, ++it) {
        const f32x4 v = ld_global_f32x4(x + (idx << 2));
        if (it < 2) reg[it] = v;
        ss = fma_rn(v.x, v.x, ss);
        ss = fma_rn(v.y, v.y, ss);
        ss = fma_rn(v.z, v.z, ss);
        ss = fma_rn(v.w, v.w, ss);
    }
    const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_512(ss, tid, sm16), (float)d) + eps));
    if (q_gshift == 5) {
        const int groups = d >> 5;
        for (int g = wid; g < groups; g += 16) {
            const int col = (g << 5) + lane;
            const float y = ld_global_f32(x + col) * (inv * ld_global_nc_f32(w + col));
            const float peak = warp_max((y == y) ? fabsf_fast(y) : 0.0f);
            const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv_s = use_inv ? div_rn(1.0f, sc) : 1.0f;
            sm_xq[col] = quant_scalar(y, sc, inv_s, use_inv);
            if (lane == 0) sm_xs[g] = sc;
        }
    } else if (q_gshift == 7) {
        const int groups = d >> 7;
        for (int g = wid; g < groups; g += 16) {
            const int col = (g << 7) + (lane << 2);
            const f32x4 v = ld_global_f32x4(x + col);
            const f32x4 wv = ld_global_nc_f32x4(w4 + (col >> 2));
            const float y0 = v.x * (inv * wv.x);
            const float y1 = v.y * (inv * wv.y);
            const float y2 = v.z * (inv * wv.z);
            const float y3 = v.w * (inv * wv.w);
            const float m0 = (y0 == y0) ? fabsf_fast(y0) : 0.0f;
            const float m1 = (y1 == y1) ? fabsf_fast(y1) : 0.0f;
            const float m2 = (y2 == y2) ? fabsf_fast(y2) : 0.0f;
            const float m3 = (y3 == y3) ? fabsf_fast(y3) : 0.0f;
            const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
            const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv_s = use_inv ? div_rn(1.0f, sc) : 1.0f;
            const i8 q0 = quant_scalar(y0, sc, inv_s, use_inv);
            const i8 q1 = quant_scalar(y1, sc, inv_s, use_inv);
            const i8 q2 = quant_scalar(y2, sc, inv_s, use_inv);
            const i8 q3 = quant_scalar(y3, sc, inv_s, use_inv);
            *(u32*)(sm_xq + col) =
                ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
            if (lane == 0) sm_xs[g] = sc;
        }
    } else {
        it = 0;
        for (int idx = tid; idx < d4; idx += 512, ++it) {
            const int col = idx << 2;
            const f32x4 v = (it < 2) ? reg[it] : ld_global_f32x4(x + col);
            const f32x4 wv = ld_global_nc_f32x4(w4 + idx);
            *(f32x4*)(sm_norm + col) = {
                v.x * (inv * wv.x),
                v.y * (inv * wv.y),
                v.z * (inv * wv.z),
                v.w * (inv * wv.w)
            };
        }
    }
    syncthreads();
}

__device__ __forceinline__ void c2_dec_stage_gmem_to_smem(
    const float* __restrict__ att_f32,
    const i8* __restrict__ x_q8,
    const float* __restrict__ x_qs,
    float* sm_norm,
    i8* sm_xq,
    float* sm_xs,
    int k, int q_gshift, int tid)
{
    if (q_gshift != 0) {
        const int k16 = k >> 4;
        for (int i = tid; i < k16; i += 512) {
            *(u32x4*)(sm_xq + (i << 4)) = ld_global_u32x4(x_q8 + (i << 4));
        }
        const int groups = k >> q_gshift;
        for (int g = tid; g < groups; g += 512) {
            sm_xs[g] = ld_global_f32(x_qs + g);
        }
    } else {
        const int k4 = k >> 2;
        for (int i = tid; i < k4; i += 512) {
            *(f32x4*)(sm_norm + (i << 2)) = ld_global_f32x4(att_f32 + (i << 2));
        }
    }
    syncthreads();
}

__device__ __forceinline__ void c2_dec_embed_row(
    const C2MatDesc* emb, u64 tok, float* __restrict__ x_f32, int d, int tid)
{
    if (emb->flags & C2_MAT_INT8) {
        const i8* ew = (const i8*)emb->w_ptr;
        const u16* es = (const u16*)emb->s_ptr;
        const int gshift = emb->gshift;
        const int groups = d >> gshift;
        const u16* s_row = es + tok * (u64)groups;
        const i8* w_row = ew + tok * (u64)d;
        for (int c = tid; c < d; c += 512) {
            x_f32[c] = (float)w_row[c] * f16_bits_to_f32(ld_global_nc_u16(s_row + (c >> gshift)));
        }
    } else {
        const u16* ew = (const u16*)emb->w_ptr;
        const u16* w_row = ew + tok * (u64)d;
        for (int c = tid; c < d; c += 512) {
            x_f32[c] = f16_bits_to_f32(w_row[c]);
        }
    }
}

__device__ __noinline__ void c2_dec_quant_f32(
    const float* __restrict__ src, i8* __restrict__ dst_q, float* __restrict__ dst_s,
    int k, int gshift, int lane, int row0, int total_warps)
{
    const int groups = k >> gshift;
    for (int g = row0; g < groups; g += total_warps) {
        if (gshift == 5) {
            const int col = (g << 5) + lane;
            const float v = ld_global_f32(src + col);
            const float peak = warp_max((v == v) ? fabsf_fast(v) : 0.0f);
            const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
            dst_q[col] = quant_scalar(v, sc, inv, use_inv);
            if (lane == 0) dst_s[g] = sc;
        } else {
            const int col = (g << 7) + (lane << 2);
            const f32x4 v = ld_global_f32x4(src + col);
            const float m0 = (v.x == v.x) ? fabsf_fast(v.x) : 0.0f;
            const float m1 = (v.y == v.y) ? fabsf_fast(v.y) : 0.0f;
            const float m2 = (v.z == v.z) ? fabsf_fast(v.z) : 0.0f;
            const float m3 = (v.w == v.w) ? fabsf_fast(v.w) : 0.0f;
            const float peak = warp_max(fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3)));
            const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
            const i8 q0 = quant_scalar(v.x, sc, inv, use_inv);
            const i8 q1 = quant_scalar(v.y, sc, inv, use_inv);
            const i8 q2 = quant_scalar(v.z, sc, inv, use_inv);
            const i8 q3 = quant_scalar(v.w, sc, inv, use_inv);
            *(u32*)(dst_q + col) =
                ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
            if (lane == 0) dst_s[g] = sc;
        }
    }
}

// GEMV with SMEM inputs (`sm_norm` or `sm_xq`/`sm_xs`) and coalesced row-major `[n, groups]` scales.
__device__ __noinline__ void c2_dec_gemv_smem(
    const C2MatDesc* mat,
    const float* sm_norm,
    const i8* sm_xq,
    const float* sm_xs,
    float* __restrict__ y,
    bool add_residual,
    int lane, int row0, int total_warps,
    bool relu = false)
{
    const int n = mat->n;
    const int k = mat->k;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const int stride2 = total_warps << 1;

    if (mat->flags & C2_MAT_INT8) {
        const u8* w_base = (const u8*)mat->w_ptr;
        const u16* w_scales = (const u16*)mat->s_ptr;
        const int gshift = mat->gshift;
        const int groups = k >> gshift;
        int row = row0;
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            const u8* w0 = w_base + (u64)row * (u64)k;
            const u8* w1 = w_base + (u64)r1 * (u64)k;
            const u16* s0 = w_scales + (u64)row * (u64)groups;
            const u16* s1 = w_scales + (u64)r1 * (u64)groups;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int col = lane << 4; col < k; col += 512) {
                const u32x4 xv = *(const u32x4*)(sm_xq + col);
                const int g = col >> gshift;
                const float sx = sm_xs[g];
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                const float sc0 = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
                const float sc1 = f16_bits_to_f32(ld_global_nc_u16(s1 + g));
                i32 d0 = dp4a_s32(wv0.x, xv.x, 0);
                d0 = dp4a_s32(wv0.y, xv.y, d0);
                d0 = dp4a_s32(wv0.z, xv.z, d0);
                d0 = dp4a_s32(wv0.w, xv.w, d0);
                acc0 = fma_rn((float)d0, sc0 * sx, acc0);
                i32 d1 = dp4a_s32(wv1.x, xv.x, 0);
                d1 = dp4a_s32(wv1.y, xv.y, d1);
                d1 = dp4a_s32(wv1.z, xv.z, d1);
                d1 = dp4a_s32(wv1.w, xv.w, d1);
                acc1 = fma_rn((float)d1, sc1 * sx, acc1);
            }
            const float v0 = warp_sum(acc0);
            const float v1 = warp_sum(acc1);
            if (lane == 0) {
                const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                const float b1 = has_bias ? ld_global_nc_f32(bias + r1) : 0.0f;
                float r0 = add_residual ? (ld_global_f32(y + row) + v0 + b0) : (v0 + b0);
                float r1v = add_residual ? (ld_global_f32(y + r1) + v1 + b1) : (v1 + b1);
                if (relu) { r0 = fmaxf_fast(r0, 0.0f); r1v = fmaxf_fast(r1v, 0.0f); }
                y[row] = r0; y[r1] = r1v;
            }
        }
        for (; row < n; row += total_warps) {
            const u8* w0 = w_base + (u64)row * (u64)k;
            const u16* s0 = w_scales + (u64)row * (u64)groups;
            float acc0 = 0.0f;
            for (int col = lane << 4; col < k; col += 512) {
                const u32x4 xv = *(const u32x4*)(sm_xq + col);
                const int g = col >> gshift;
                const float sx = sm_xs[g];
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const float sc0 = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
                i32 d0 = dp4a_s32(wv0.x, xv.x, 0);
                d0 = dp4a_s32(wv0.y, xv.y, d0);
                d0 = dp4a_s32(wv0.z, xv.z, d0);
                d0 = dp4a_s32(wv0.w, xv.w, d0);
                acc0 = fma_rn((float)d0, sc0 * sx, acc0);
            }
            const float v0 = warp_sum(acc0);
            if (lane == 0) {
                const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                float r0 = add_residual ? (ld_global_f32(y + row) + v0 + b0) : (v0 + b0);
                y[row] = relu ? fmaxf_fast(r0, 0.0f) : r0;
            }
        }
    } else {
        const u16* w_base = (const u16*)mat->w_ptr;
        int row = row0;
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            const u16* w0 = w_base + (u64)row * (u64)k;
            const u16* w1 = w_base + (u64)r1 * (u64)k;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int col = lane << 3; col < k; col += 256) {
                const f32x4 x0 = *(const f32x4*)(sm_norm + col);
                const f32x4 x1 = *(const f32x4*)(sm_norm + col + 4);
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                acc0 = tdt_dot_f16x8_f32(wv0, x0, x1, acc0);
                acc1 = tdt_dot_f16x8_f32(wv1, x0, x1, acc1);
            }
            const float v0 = warp_sum(acc0);
            const float v1 = warp_sum(acc1);
            if (lane == 0) {
                const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                const float b1 = has_bias ? ld_global_nc_f32(bias + r1) : 0.0f;
                float r0 = add_residual ? (ld_global_f32(y + row) + v0 + b0) : (v0 + b0);
                float r1v = add_residual ? (ld_global_f32(y + r1) + v1 + b1) : (v1 + b1);
                if (relu) { r0 = fmaxf_fast(r0, 0.0f); r1v = fmaxf_fast(r1v, 0.0f); }
                y[row] = r0; y[r1] = r1v;
            }
        }
        for (; row < n; row += total_warps) {
            const u16* w0 = w_base + (u64)row * (u64)k;
            float acc0 = 0.0f;
            for (int col = lane << 3; col < k; col += 256) {
                const f32x4 x0 = *(const f32x4*)(sm_norm + col);
                const f32x4 x1 = *(const f32x4*)(sm_norm + col + 4);
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                acc0 = tdt_dot_f16x8_f32(wv0, x0, x1, acc0);
            }
            const float v0 = warp_sum(acc0);
            if (lane == 0) {
                const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                float r0 = add_residual ? (ld_global_f32(y + row) + v0 + b0) : (v0 + b0);
                y[row] = relu ? fmaxf_fast(r0, 0.0f) : r0;
            }
        }
    }
}

__device__ __forceinline__ float c2_dot_i8x4_f32(u32 w, f32x4 x, float a) {
    a = fma_rn((float)(i32)(i8)(w), x.x, a);
    a = fma_rn((float)(i32)(i8)(w >> 8), x.y, a);
    a = fma_rn((float)(i32)(i8)(w >> 16), x.z, a);
    a = fma_rn((float)(i32)(i8)(w >> 24), x.w, a);
    return a;
}

// Direct F32-activation GEMV (for ff_down): eliminates intermediate Q8 quant pass and barrier.
__device__ __noinline__ void c2_dec_gemv_f32in(
    const C2MatDesc* mat,
    const float* __restrict__ x_f32,
    float* __restrict__ y,
    bool add_residual,
    int lane, int row0, int total_warps)
{
    const int n = mat->n;
    const int k = mat->k;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const int stride2 = total_warps << 1;

    if (mat->flags & C2_MAT_INT8) {
        const u8* w_base = (const u8*)mat->w_ptr;
        const u16* w_scales = (const u16*)mat->s_ptr;
        const int gshift = mat->gshift;
        const int groups = k >> gshift;
        int row = row0;
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            const u8* w0 = w_base + (u64)row * (u64)k;
            const u8* w1 = w_base + (u64)r1 * (u64)k;
            const u16* s0 = w_scales + (u64)row * (u64)groups;
            const u16* s1 = w_scales + (u64)r1 * (u64)groups;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int col = lane << 4; col < k; col += 512) {
                const int g = col >> gshift;
                const f32x4 x0 = ld_global_f32x4(x_f32 + col);
                const f32x4 x1 = ld_global_f32x4(x_f32 + col + 4);
                const f32x4 x2 = ld_global_f32x4(x_f32 + col + 8);
                const f32x4 x3 = ld_global_f32x4(x_f32 + col + 12);
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                const float sc0 = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
                const float sc1 = f16_bits_to_f32(ld_global_nc_u16(s1 + g));
                float sub0 = c2_dot_i8x4_f32(wv0.x, x0, 0.0f);
                sub0 = c2_dot_i8x4_f32(wv0.y, x1, sub0);
                sub0 = c2_dot_i8x4_f32(wv0.z, x2, sub0);
                sub0 = c2_dot_i8x4_f32(wv0.w, x3, sub0);
                acc0 = fma_rn(sub0, sc0, acc0);
                float sub1 = c2_dot_i8x4_f32(wv1.x, x0, 0.0f);
                sub1 = c2_dot_i8x4_f32(wv1.y, x1, sub1);
                sub1 = c2_dot_i8x4_f32(wv1.z, x2, sub1);
                sub1 = c2_dot_i8x4_f32(wv1.w, x3, sub1);
                acc1 = fma_rn(sub1, sc1, acc1);
            }
            const float v0 = warp_sum(acc0);
            const float v1 = warp_sum(acc1);
            if (lane == 0) {
                const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                const float b1 = has_bias ? ld_global_nc_f32(bias + r1) : 0.0f;
                y[row] = add_residual ? (ld_global_f32(y + row) + v0 + b0) : (v0 + b0);
                y[r1] = add_residual ? (ld_global_f32(y + r1) + v1 + b1) : (v1 + b1);
            }
        }
        for (; row < n; row += total_warps) {
            const u8* w0 = w_base + (u64)row * (u64)k;
            const u16* s0 = w_scales + (u64)row * (u64)groups;
            float acc0 = 0.0f;
            for (int col = lane << 4; col < k; col += 512) {
                const int g = col >> gshift;
                const f32x4 x0 = ld_global_f32x4(x_f32 + col);
                const f32x4 x1 = ld_global_f32x4(x_f32 + col + 4);
                const f32x4 x2 = ld_global_f32x4(x_f32 + col + 8);
                const f32x4 x3 = ld_global_f32x4(x_f32 + col + 12);
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const float sc0 = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
                float sub0 = c2_dot_i8x4_f32(wv0.x, x0, 0.0f);
                sub0 = c2_dot_i8x4_f32(wv0.y, x1, sub0);
                sub0 = c2_dot_i8x4_f32(wv0.z, x2, sub0);
                sub0 = c2_dot_i8x4_f32(wv0.w, x3, sub0);
                acc0 = fma_rn(sub0, sc0, acc0);
            }
            const float v0 = warp_sum(acc0);
            if (lane == 0) {
                const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                y[row] = add_residual ? (ld_global_f32(y + row) + v0 + b0) : (v0 + b0);
            }
        }
    } else {
        const u16* w_base = (const u16*)mat->w_ptr;
        int row = row0;
        for (; row + total_warps < n; row += stride2) {
            const int r1 = row + total_warps;
            const u16* w0 = w_base + (u64)row * (u64)k;
            const u16* w1 = w_base + (u64)r1 * (u64)k;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int col = lane << 3; col < k; col += 256) {
                const f32x4 x0 = ld_global_f32x4(x_f32 + col);
                const f32x4 x1 = ld_global_f32x4(x_f32 + col + 4);
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                acc0 = tdt_dot_f16x8_f32(wv0, x0, x1, acc0);
                acc1 = tdt_dot_f16x8_f32(wv1, x0, x1, acc1);
            }
            const float v0 = warp_sum(acc0);
            const float v1 = warp_sum(acc1);
            if (lane == 0) {
                const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                const float b1 = has_bias ? ld_global_nc_f32(bias + r1) : 0.0f;
                y[row] = add_residual ? (ld_global_f32(y + row) + v0 + b0) : (v0 + b0);
                y[r1] = add_residual ? (ld_global_f32(y + r1) + v1 + b1) : (v1 + b1);
            }
        }
        for (; row < n; row += total_warps) {
            const u16* w0 = w_base + (u64)row * (u64)k;
            float acc0 = 0.0f;
            for (int col = lane << 3; col < k; col += 256) {
                const f32x4 x0 = ld_global_f32x4(x_f32 + col);
                const f32x4 x1 = ld_global_f32x4(x_f32 + col + 4);
                const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                acc0 = tdt_dot_f16x8_f32(wv0, x0, x1, acc0);
            }
            const float v0 = warp_sum(acc0);
            if (lane == 0) {
                const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                y[row] = add_residual ? (ld_global_f32(y + row) + v0 + b0) : (v0 + b0);
            }
        }
    }
}

// Fused gate_up GEMV + SwiGLU from SMEM inputs + coalesced row-major `[n, groups]` scales.
__device__ __noinline__ void c2_dec_gate_up_swiglu_smem(
    const C2MatDesc* mat,
    const float* sm_norm,
    const i8* sm_xq,
    const float* sm_xs,
    float* __restrict__ ffn_out,
    int ffn, int lane, int row0, int total_warps)
{
    const int k = mat->k;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;

    if (mat->flags & C2_MAT_INT8) {
        const u8* w_base = (const u8*)mat->w_ptr;
        const u16* w_scales = (const u16*)mat->s_ptr;
        const int gshift = mat->gshift;
        const int groups = k >> gshift;
        const int stride2 = total_warps << 1;
        int row = row0;
        for (; row + total_warps < ffn; row += stride2) {
            const int r1 = row + total_warps;
            const int r_up0 = row + ffn;
            const int r_up1 = r1 + ffn;
            const u8* wg0 = w_base + (u64)row * (u64)k;
            const u8* wu0 = w_base + (u64)r_up0 * (u64)k;
            const u8* wg1 = w_base + (u64)r1 * (u64)k;
            const u8* wu1 = w_base + (u64)r_up1 * (u64)k;
            const u16* sg0 = w_scales + (u64)row * (u64)groups;
            const u16* su0 = w_scales + (u64)r_up0 * (u64)groups;
            const u16* sg1 = w_scales + (u64)r1 * (u64)groups;
            const u16* su1 = w_scales + (u64)r_up1 * (u64)groups;
            float acc_g0 = 0.0f, acc_u0 = 0.0f, acc_g1 = 0.0f, acc_u1 = 0.0f;
            for (int col = lane << 4; col < k; col += 512) {
                const u32x4 xv = *(const u32x4*)(sm_xq + col);
                const int g = col >> gshift;
                const float sx = sm_xs[g];
                const u32x4 wvg0 = ld_global_nc_u32x4(wg0 + col);
                const u32x4 wvu0 = ld_global_nc_u32x4(wu0 + col);
                const u32x4 wvg1 = ld_global_nc_u32x4(wg1 + col);
                const u32x4 wvu1 = ld_global_nc_u32x4(wu1 + col);
                const float scg0 = f16_bits_to_f32(ld_global_nc_u16(sg0 + g));
                const float scu0 = f16_bits_to_f32(ld_global_nc_u16(su0 + g));
                const float scg1 = f16_bits_to_f32(ld_global_nc_u16(sg1 + g));
                const float scu1 = f16_bits_to_f32(ld_global_nc_u16(su1 + g));
                i32 dg0 = dp4a_s32(wvg0.x, xv.x, 0);
                dg0 = dp4a_s32(wvg0.y, xv.y, dg0);
                dg0 = dp4a_s32(wvg0.z, xv.z, dg0);
                dg0 = dp4a_s32(wvg0.w, xv.w, dg0);
                acc_g0 = fma_rn((float)dg0, scg0 * sx, acc_g0);
                i32 du0 = dp4a_s32(wvu0.x, xv.x, 0);
                du0 = dp4a_s32(wvu0.y, xv.y, du0);
                du0 = dp4a_s32(wvu0.z, xv.z, du0);
                du0 = dp4a_s32(wvu0.w, xv.w, du0);
                acc_u0 = fma_rn((float)du0, scu0 * sx, acc_u0);
                i32 dg1 = dp4a_s32(wvg1.x, xv.x, 0);
                dg1 = dp4a_s32(wvg1.y, xv.y, dg1);
                dg1 = dp4a_s32(wvg1.z, xv.z, dg1);
                dg1 = dp4a_s32(wvg1.w, xv.w, dg1);
                acc_g1 = fma_rn((float)dg1, scg1 * sx, acc_g1);
                i32 du1 = dp4a_s32(wvu1.x, xv.x, 0);
                du1 = dp4a_s32(wvu1.y, xv.y, du1);
                du1 = dp4a_s32(wvu1.z, xv.z, du1);
                du1 = dp4a_s32(wvu1.w, xv.w, du1);
                acc_u1 = fma_rn((float)du1, scu1 * sx, acc_u1);
            }
            const float vg0 = warp_sum(acc_g0);
            const float vu0 = warp_sum(acc_u0);
            const float vg1 = warp_sum(acc_g1);
            const float vu1 = warp_sum(acc_u1);
            if (lane == 0) {
                const float bg0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                const float bu0 = has_bias ? ld_global_nc_f32(bias + r_up0) : 0.0f;
                const float bg1 = has_bias ? ld_global_nc_f32(bias + r1) : 0.0f;
                const float bu1 = has_bias ? ld_global_nc_f32(bias + r_up1) : 0.0f;
                ffn_out[row] = silu_val(vg0 + bg0) * (vu0 + bu0);
                ffn_out[r1] = silu_val(vg1 + bg1) * (vu1 + bu1);
            }
        }
        for (; row < ffn; row += total_warps) {
            const int r_up = row + ffn;
            const u8* wg = w_base + (u64)row * (u64)k;
            const u8* wu = w_base + (u64)r_up * (u64)k;
            const u16* sg = w_scales + (u64)row * (u64)groups;
            const u16* su = w_scales + (u64)r_up * (u64)groups;
            float acc_g = 0.0f, acc_u = 0.0f;
            for (int col = lane << 4; col < k; col += 512) {
                const u32x4 xv = *(const u32x4*)(sm_xq + col);
                const int g = col >> gshift;
                const float sx = sm_xs[g];
                const u32x4 wvg = ld_global_nc_u32x4(wg + col);
                const u32x4 wvu = ld_global_nc_u32x4(wu + col);
                const float scg = f16_bits_to_f32(ld_global_nc_u16(sg + g));
                const float scu = f16_bits_to_f32(ld_global_nc_u16(su + g));
                i32 dg = dp4a_s32(wvg.x, xv.x, 0);
                dg = dp4a_s32(wvg.y, xv.y, dg);
                dg = dp4a_s32(wvg.z, xv.z, dg);
                dg = dp4a_s32(wvg.w, xv.w, dg);
                acc_g = fma_rn((float)dg, scg * sx, acc_g);
                i32 du = dp4a_s32(wvu.x, xv.x, 0);
                du = dp4a_s32(wvu.y, xv.y, du);
                du = dp4a_s32(wvu.z, xv.z, du);
                du = dp4a_s32(wvu.w, xv.w, du);
                acc_u = fma_rn((float)du, scu * sx, acc_u);
            }
            const float vg = warp_sum(acc_g);
            const float vu = warp_sum(acc_u);
            if (lane == 0) {
                const float bg = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                const float bu = has_bias ? ld_global_nc_f32(bias + r_up) : 0.0f;
                ffn_out[row] = silu_val(vg + bg) * (vu + bu);
            }
        }
    } else {
        const u16* w_base = (const u16*)mat->w_ptr;
        for (int row = row0; row < ffn; row += total_warps) {
            const int r_up = row + ffn;
            const u16* wg = w_base + (u64)row * (u64)k;
            const u16* wu = w_base + (u64)r_up * (u64)k;
            float acc_g = 0.0f, acc_u = 0.0f;
            for (int col = lane << 3; col < k; col += 256) {
                const f32x4 x0 = *(const f32x4*)(sm_norm + col);
                const f32x4 x1 = *(const f32x4*)(sm_norm + col + 4);
                const u32x4 wvg = ld_global_nc_u32x4(wg + col);
                const u32x4 wvu = ld_global_nc_u32x4(wu + col);
                acc_g = tdt_dot_f16x8_f32(wvg, x0, x1, acc_g);
                acc_u = tdt_dot_f16x8_f32(wvu, x0, x1, acc_u);
            }
            const float vg = warp_sum(acc_g);
            const float vu = warp_sum(acc_u);
            if (lane == 0) {
                const float bg = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
                const float bu = has_bias ? ld_global_nc_f32(bias + r_up) : 0.0f;
                ffn_out[row] = silu_val(vg + bg) * (vu + bu);
            }
        }
    }
}

template <int HD>
__device__ __forceinline__ void c2_dec_store_head(
    float* __restrict__ att_f32,
    i8* __restrict__ x_q8,
    float* __restrict__ x_qs,
    int h, int lane, const float (&o)[HD / 32], int out_qg)
{
    constexpr int P = HD / 32;
    if (out_qg == 5) {
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const float v = o[p];
            const float peak = warp_max((v == v) ? fabsf_fast(v) : 0.0f);
            const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
            x_q8[h * HD + p * 32 + lane] = quant_scalar(v, sc, inv, use_inv);
            if (lane == 0) x_qs[h * P + p] = sc;
        }
    } else {
#pragma unroll
        for (int p = 0; p < P; ++p) {
            att_f32[h * HD + p * 32 + lane] = o[p];
        }
    }
}

// Store head output when each lane holds `P = HD/32` contiguous elements (`lane*P .. lane*P+P-1`).
template <int HD>
__device__ __forceinline__ void c2_dec_store_head_contig(
    float* __restrict__ att_f32,
    i8* __restrict__ x_q8,
    float* __restrict__ x_qs,
    int h, int lane, const float (&o)[HD / 32], int out_qg)
{
    constexpr int P = HD / 32;
    if (out_qg == 5) {
        if (HD == 128) {
            // 8 consecutive lanes = 32 contiguous floats = 1 Q8_0 group!
            const float o2 = o[2 & (P - 1)];
            const float o3 = o[3 & (P - 1)];
            const float m0 = (o[0] == o[0]) ? fabsf_fast(o[0]) : 0.0f;
            const float m1 = (o[1] == o[1]) ? fabsf_fast(o[1]) : 0.0f;
            const float m2 = (o2 == o2) ? fabsf_fast(o2) : 0.0f;
            const float m3 = (o3 == o3) ? fabsf_fast(o3) : 0.0f;
            float peak = fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3));
            peak = fmaxf_fast(peak, shfl_bfly_f32(peak, 4));
            peak = fmaxf_fast(peak, shfl_bfly_f32(peak, 2));
            peak = fmaxf_fast(peak, shfl_bfly_f32(peak, 1));
            const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
            const i8 q0 = quant_scalar(o[0], sc, inv, use_inv);
            const i8 q1 = quant_scalar(o[1], sc, inv, use_inv);
            const i8 q2 = quant_scalar(o2, sc, inv, use_inv);
            const i8 q3 = quant_scalar(o3, sc, inv, use_inv);
            *(u32*)(x_q8 + h * 128 + (lane << 2)) =
                ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
            if ((lane & 7) == 0) x_qs[h * 4 + (lane >> 3)] = sc;
        } else {
            // HD == 64: 16 consecutive lanes = 32 contiguous floats = 1 Q8_0 group!
            const float m0 = (o[0] == o[0]) ? fabsf_fast(o[0]) : 0.0f;
            const float m1 = (o[1] == o[1]) ? fabsf_fast(o[1]) : 0.0f;
            float peak = fmaxf_fast(m0, m1);
            peak = fmaxf_fast(peak, shfl_bfly_f32(peak, 8));
            peak = fmaxf_fast(peak, shfl_bfly_f32(peak, 4));
            peak = fmaxf_fast(peak, shfl_bfly_f32(peak, 2));
            peak = fmaxf_fast(peak, shfl_bfly_f32(peak, 1));
            const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
            x_q8[h * 64 + (lane << 1) + 0] = quant_scalar(o[0], sc, inv, use_inv);
            x_q8[h * 64 + (lane << 1) + 1] = quant_scalar(o[1], sc, inv, use_inv);
            if ((lane & 15) == 0) x_qs[h * 2 + (lane >> 4)] = sc;
        }
    } else {
        if (HD == 128) {
            *(f32x4*)(att_f32 + h * 128 + (lane << 2)) = {o[0], o[1], o[2 & (P - 1)], o[3 & (P - 1)]};
        } else {
            att_f32[h * 64 + (lane << 1) + 0] = o[0];
            att_f32[h * 64 + (lane << 1) + 1] = o[1];
        }
    }
}

constexpr int C2_MAX_PREFILL = 8;

// 2-warp in-CTA split-K Q8 GEMV: keeps all 16 warps/CTA busy on 1024-row matrices with no extra grid barrier.
__device__ __noinline__ void c2_dec_gemv_smem_split2(
    const C2MatDesc* mat,
    const i8* sm_xq,
    const float* sm_xs,
    float* __restrict__ y,
    bool add_residual,
    float* sm_pair,
    int bid, int wid, int lane, int G)
{
    const int n = mat->n;
    const int k = mat->k;
    const int gshift = mat->gshift;
    const int groups = k >> gshift;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u16* w_scales = (const u16*)mat->s_ptr;
    const int pair_row0 = (bid << 3) + (wid >> 1);
    const int half_id = wid & 1;
    const int pair_total_rows = G << 3;
    for (int base = 0; base < n; base += pair_total_rows) {
        const int row = base + pair_row0;
        float v = 0.0f;
        if (row < n) {
            const u8* w0 = w_base + (u64)row * (u64)k;
            const u16* s0 = w_scales + (u64)row * (u64)groups;
            float acc = 0.0f;
            for (int col = (lane << 4) + (half_id << 9); col < k; col += 1024) {
                const u32x4 xv = *(const u32x4*)(sm_xq + col);
                const int g = col >> gshift;
                const float sx = sm_xs[g];
                const u32x4 wv = ld_global_nc_u32x4(w0 + col);
                const float sc = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
                i32 d0 = dp4a_s32(wv.x, xv.x, 0);
                d0 = dp4a_s32(wv.y, xv.y, d0);
                d0 = dp4a_s32(wv.z, xv.z, d0);
                d0 = dp4a_s32(wv.w, xv.w, d0);
                acc = fma_rn((float)d0, sc * sx, acc);
            }
            v = warp_sum(acc);
        }
        if (lane == 0) sm_pair[wid] = v;
        syncthreads();
        if (row < n && half_id == 0 && lane == 0) {
            const float sum = sm_pair[wid] + sm_pair[wid + 1];
            const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
            y[row] = add_residual ? (ld_global_f32(y + row) + sum + b0) : (sum + b0);
        }
        syncthreads();
    }
}

__device__ __noinline__ void c2_dec_gemv_f32in_split2(
    const C2MatDesc* mat,
    const float* __restrict__ x_f32,
    float* __restrict__ y,
    bool add_residual,
    float* sm_pair,
    int bid, int wid, int lane, int G)
{
    const int n = mat->n;
    const int k = mat->k;
    const int gshift = mat->gshift;
    const int groups = k >> gshift;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u16* w_scales = (const u16*)mat->s_ptr;
    const int pair_row0 = (bid << 3) + (wid >> 1);
    const int half_id = wid & 1;
    const int pair_total_rows = G << 3;
    for (int base = 0; base < n; base += pair_total_rows) {
        const int row = base + pair_row0;
        float v = 0.0f;
        if (row < n) {
            const u8* w0 = w_base + (u64)row * (u64)k;
            const u16* s0 = w_scales + (u64)row * (u64)groups;
            float acc = 0.0f;
            for (int col = (lane << 4) + (half_id << 9); col < k; col += 1024) {
                const int g = col >> gshift;
                const f32x4 x0 = ld_global_f32x4(x_f32 + col);
                const f32x4 x1 = ld_global_f32x4(x_f32 + col + 4);
                const f32x4 x2 = ld_global_f32x4(x_f32 + col + 8);
                const f32x4 x3 = ld_global_f32x4(x_f32 + col + 12);
                const u32x4 wv = ld_global_nc_u32x4(w0 + col);
                const float sc = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
                float sub = c2_dot_i8x4_f32(wv.x, x0, 0.0f);
                sub = c2_dot_i8x4_f32(wv.y, x1, sub);
                sub = c2_dot_i8x4_f32(wv.z, x2, sub);
                sub = c2_dot_i8x4_f32(wv.w, x3, sub);
                acc = fma_rn(sub, sc, acc);
            }
            v = warp_sum(acc);
        }
        if (lane == 0) sm_pair[wid] = v;
        syncthreads();
        if (row < n && half_id == 0 && lane == 0) {
            const float sum = sm_pair[wid] + sm_pair[wid + 1];
            const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
            y[row] = add_residual ? (ld_global_f32(y + row) + sum + b0) : (sum + b0);
        }
        syncthreads();
    }
}

// In-CTA RMSNorm + Q8_0 quantization for up to `C2_MAX_PREFILL` prompt tokens into SMEM.
// Caller aliases `sm_xq_p` onto `sm_norm` (8 KB holds 8 * 1024 bytes when `d <= 1024`).
__device__ __forceinline__ void c2_dec_rmsnorm_batch_q8_smem(
    const float* __restrict__ x_batch,
    const float* __restrict__ w,
    i8* sm_xq_p,
    float* sm_xs_p,
    int d, int np, float eps,
    int tid, int wid, int lane, float* sm16)
{
    const int d4 = d >> 2;
    const int groups = d >> 5;
    for (int t = 0; t < np; ++t) {
        const float* x = x_batch + (u64)t * (u64)d;
        float ss = 0.0f;
        for (int idx = tid; idx < d4; idx += 512) {
            const f32x4 v = ld_global_f32x4(x + (idx << 2));
            ss = fma_rn(v.x, v.x, ss);
            ss = fma_rn(v.y, v.y, ss);
            ss = fma_rn(v.z, v.z, ss);
            ss = fma_rn(v.w, v.w, ss);
        }
        const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_512(ss, tid, sm16), (float)d) + eps));
        i8* dst_q = sm_xq_p + t * d;
        float* dst_s = sm_xs_p + t * groups;
        for (int g = wid; g < groups; g += 16) {
            const int col = (g << 5) + lane;
            const float y = ld_global_f32(x + col) * (inv * ld_global_nc_f32(w + col));
            const float peak = warp_max((y == y) ? fabsf_fast(y) : 0.0f);
            const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv_s = use_inv ? div_rn(1.0f, sc) : 1.0f;
            dst_q[col] = quant_scalar(y, sc, inv_s, use_inv);
            if (lane == 0) dst_s[g] = sc;
        }
        syncthreads();
    }
}

__device__ __forceinline__ void c2_dec_stage_batch_gmem_to_smem(
    const i8* __restrict__ x_q8,
    const float* __restrict__ x_qs,
    i8* sm_xq_p,
    float* sm_xs_p,
    int k, int np, int tid)
{
    const int k16 = (np * k) >> 4;
    for (int i = tid; i < k16; i += 512) {
        *(u32x4*)(sm_xq_p + (i << 4)) = ld_global_u32x4(x_q8 + (i << 4));
    }
    const int groups = np * (k >> 5);
    for (int g = tid; g < groups; g += 512) {
        sm_xs_p[g] = ld_global_f32(x_qs + g);
    }
    syncthreads();
}

template <int MAXP>
__device__ __noinline__ void c2_dec_gemv_batch_q8_smem(
    const C2MatDesc* mat,
    const i8* sm_xq_p,
    const float* sm_xs_p,
    float* __restrict__ y_batch,
    int np, bool add_residual,
    int lane, int row0, int total_warps)
{
    const int n = mat->n;
    const int k = mat->k;
    const int groups = k >> 5;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u16* w_scales = (const u16*)mat->s_ptr;
    for (int row = row0; row < n; row += total_warps) {
        const u8* w0 = w_base + (u64)row * (u64)k;
        const u16* s0 = w_scales + (u64)row * (u64)groups;
        float acc[MAXP];
#pragma unroll
        for (int t = 0; t < MAXP; ++t) acc[t] = 0.0f;
        for (int col = lane << 4; col < k; col += 512) {
            const int g = col >> 5;
            const u32x4 wv = ld_global_nc_u32x4(w0 + col);
            const float sc = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
#pragma unroll
            for (int t = 0; t < MAXP; ++t) {
                if (MAXP == 6 || t < np) {
                    const u32x4 xv = *(const u32x4*)(sm_xq_p + t * k + col);
                    const float sx = sm_xs_p[t * groups + g];
                    i32 d0 = dp4a_s32(wv.x, xv.x, 0);
                    d0 = dp4a_s32(wv.y, xv.y, d0);
                    d0 = dp4a_s32(wv.z, xv.z, d0);
                    d0 = dp4a_s32(wv.w, xv.w, d0);
                    acc[t] = fma_rn((float)d0, sc * sx, acc[t]);
                }
            }
        }
        const float b0 = (lane == 0 && has_bias) ? ld_global_nc_f32(bias + row) : 0.0f;
#pragma unroll
        for (int t = 0; t < MAXP; ++t) {
            if (MAXP == 6 || t < np) {
                const float v = warp_sum(acc[t]);
                if (lane == 0) {
                    float* dst = y_batch + (u64)t * (u64)n + (u64)row;
                    *dst = add_residual ? (ld_global_f32(dst) + v + b0) : (v + b0);
                }
            }
        }
    }
}

template <int MAXP>
__device__ __noinline__ void c2_dec_gate_up_swiglu_batch_q8_smem(
    const C2MatDesc* mat,
    const i8* sm_xq_p,
    const float* sm_xs_p,
    float* __restrict__ ffn_batch,
    int ffn, int np, int lane, int row0, int total_warps)
{
    const int k = mat->k;
    const int groups = k >> 5;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u16* w_scales = (const u16*)mat->s_ptr;
    for (int row = row0; row < ffn; row += total_warps) {
        const int r_up = row + ffn;
        const u8* wg = w_base + (u64)row * (u64)k;
        const u8* wu = w_base + (u64)r_up * (u64)k;
        const u16* sg = w_scales + (u64)row * (u64)groups;
        const u16* su = w_scales + (u64)r_up * (u64)groups;
        float acc_g[MAXP], acc_u[MAXP];
#pragma unroll
        for (int t = 0; t < MAXP; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }
        for (int col = lane << 4; col < k; col += 512) {
            const int g = col >> 5;
            const u32x4 wvg = ld_global_nc_u32x4(wg + col);
            const u32x4 wvu = ld_global_nc_u32x4(wu + col);
            const float scg = f16_bits_to_f32(ld_global_nc_u16(sg + g));
            const float scu = f16_bits_to_f32(ld_global_nc_u16(su + g));
#pragma unroll
            for (int t = 0; t < MAXP; ++t) {
                if (MAXP == 6 || t < np) {
                    const u32x4 xv = *(const u32x4*)(sm_xq_p + t * k + col);
                    const float sx = sm_xs_p[t * groups + g];
                    i32 dg = dp4a_s32(wvg.x, xv.x, 0);
                    dg = dp4a_s32(wvg.y, xv.y, dg);
                    dg = dp4a_s32(wvg.z, xv.z, dg);
                    dg = dp4a_s32(wvg.w, xv.w, dg);
                    acc_g[t] = fma_rn((float)dg, scg * sx, acc_g[t]);
                    i32 du = dp4a_s32(wvu.x, xv.x, 0);
                    du = dp4a_s32(wvu.y, xv.y, du);
                    du = dp4a_s32(wvu.z, xv.z, du);
                    du = dp4a_s32(wvu.w, xv.w, du);
                    acc_u[t] = fma_rn((float)du, scu * sx, acc_u[t]);
                }
            }
        }
        const float bg = (lane == 0 && has_bias) ? ld_global_nc_f32(bias + row) : 0.0f;
        const float bu = (lane == 0 && has_bias) ? ld_global_nc_f32(bias + r_up) : 0.0f;
#pragma unroll
        for (int t = 0; t < MAXP; ++t) {
            if (MAXP == 6 || t < np) {
                const float vg = warp_sum(acc_g[t]);
                const float vu = warp_sum(acc_u[t]);
                if (lane == 0) {
                    ffn_batch[(u64)t * (u64)ffn + (u64)row] = silu_val(vg + bg) * (vu + bu);
                }
            }
        }
    }
}

template <int MAXP>
__device__ __noinline__ void c2_dec_gemv_batch_q8_f32in(
    const C2MatDesc* mat,
    const float* __restrict__ x_batch,
    float* __restrict__ y_batch,
    int np, bool add_residual,
    int lane, int row0, int total_warps)
{
    const int n = mat->n;
    const int k = mat->k;
    const int groups = k >> 5;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u16* w_scales = (const u16*)mat->s_ptr;
    for (int row = row0; row < n; row += total_warps) {
        const u8* w0 = w_base + (u64)row * (u64)k;
        const u16* s0 = w_scales + (u64)row * (u64)groups;
        float acc[MAXP];
#pragma unroll
        for (int t = 0; t < MAXP; ++t) acc[t] = 0.0f;
        for (int col = lane << 4; col < k; col += 512) {
            const int g = col >> 5;
            const u32x4 wv = ld_global_nc_u32x4(w0 + col);
            const float sc = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
#pragma unroll
            for (int t = 0; t < MAXP; ++t) {
                if (MAXP == 6 || t < np) {
                    const float* x = x_batch + (u64)t * (u64)k + (u64)col;
                    const f32x4 x0 = ld_global_f32x4(x);
                    const f32x4 x1 = ld_global_f32x4(x + 4);
                    const f32x4 x2 = ld_global_f32x4(x + 8);
                    const f32x4 x3 = ld_global_f32x4(x + 12);
                    float sub = c2_dot_i8x4_f32(wv.x, x0, 0.0f);
                    sub = c2_dot_i8x4_f32(wv.y, x1, sub);
                    sub = c2_dot_i8x4_f32(wv.z, x2, sub);
                    sub = c2_dot_i8x4_f32(wv.w, x3, sub);
                    acc[t] = fma_rn(sub, sc, acc[t]);
                }
            }
        }
        const float b0 = (lane == 0 && has_bias) ? ld_global_nc_f32(bias + row) : 0.0f;
#pragma unroll
        for (int t = 0; t < MAXP; ++t) {
            if (MAXP == 6 || t < np) {
                const float v = warp_sum(acc[t]);
                if (lane == 0) {
                    float* dst = y_batch + (u64)t * (u64)n + (u64)row;
                    *dst = add_residual ? (ld_global_f32(dst) + v + b0) : (v + b0);
                }
            }
        }
    }
}

// In-CTA F32 -> Q8_0 quantization straight into SMEM (64 8-lane sub-warps, zero grid barrier!).
__device__ __forceinline__ void c2_dec_quant_f32_to_smem(
    const float* __restrict__ x_f32,
    i8* sm_xq,
    float* sm_xs,
    int k, int tid)
{
    const int groups = k >> 5;
    const int sub_id = tid >> 3;
    const int sub_lane = tid & 7;
    for (int base = 0; base < groups; base += 64) {
        const int g = base + sub_id;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (g < groups) {
            const f32x4 v = ld_global_f32x4(x_f32 + (g << 5) + (sub_lane << 2));
            v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
        }
        const float m0 = (v0 == v0) ? fabsf_fast(v0) : 0.0f;
        const float m1 = (v1 == v1) ? fabsf_fast(v1) : 0.0f;
        const float m2 = (v2 == v2) ? fabsf_fast(v2) : 0.0f;
        const float m3 = (v3 == v3) ? fabsf_fast(v3) : 0.0f;
        float mx = fmaxf_fast(fmaxf_fast(m0, m1), fmaxf_fast(m2, m3));
        mx = fmaxf_fast(mx, shfl_bfly_f32(mx, 4));
        mx = fmaxf_fast(mx, shfl_bfly_f32(mx, 2));
        mx = fmaxf_fast(mx, shfl_bfly_f32(mx, 1));
        if (g < groups) {
            const float sc = (mx > 0.0f) ? div_rn(mx, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv = use_inv ? div_rn(1.0f, sc) : 1.0f;
            const i8 q0 = quant_scalar(v0, sc, inv, use_inv);
            const i8 q1 = quant_scalar(v1, sc, inv, use_inv);
            const i8 q2 = quant_scalar(v2, sc, inv, use_inv);
            const i8 q3 = quant_scalar(v3, sc, inv, use_inv);
            *(u32*)(sm_xq + (g << 5) + (sub_lane << 2)) =
                ((u32)(u8)q0) | (((u32)(u8)q1) << 8) | (((u32)(u8)q2) << 16) | (((u32)(u8)q3) << 24);
            if (sub_lane == 0) sm_xs[g] = sc;
        }
    }
    syncthreads();
}

// 4-warp CTA-striped split-K Q8 GEMV for n <= 4*G (keeps all 128 SMs x 16 warps busy on Nano cross_q!).
__device__ __noinline__ void c2_dec_gemv_smem_split4_striped(
    const C2MatDesc* mat,
    const i8* sm_xq,
    const float* sm_xs,
    float* __restrict__ y,
    bool add_residual,
    float* sm_pair,
    int bid, int wid, int lane, int G)
{
    const int n = mat->n;
    const int k = mat->k;
    const int gshift = mat->gshift;
    const int groups = k >> gshift;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u16* w_scales = (const u16*)mat->s_ptr;
    const int quad = wid >> 2;
    const int qpart = wid & 3;
    const int quad_row0 = quad * G + bid;
    const int quad_stride = G << 2;
    for (int base = 0; base < n; base += quad_stride) {
        const int row = base + quad_row0;
        float v = 0.0f;
        if (row < n) {
            const u8* w0 = w_base + (u64)row * (u64)k;
            const u16* s0 = w_scales + (u64)row * (u64)groups;
            float acc = 0.0f;
            for (int col = (lane << 4) + (qpart << 9); col < k; col += 2048) {
                const u32x4 xv = *(const u32x4*)(sm_xq + col);
                const int g = col >> gshift;
                const float sx = sm_xs[g];
                const u32x4 wv = ld_global_nc_u32x4(w0 + col);
                const float sc = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
                i32 d0 = dp4a_s32(wv.x, xv.x, 0);
                d0 = dp4a_s32(wv.y, xv.y, d0);
                d0 = dp4a_s32(wv.z, xv.z, d0);
                d0 = dp4a_s32(wv.w, xv.w, d0);
                acc = fma_rn((float)d0, sc * sx, acc);
            }
            v = warp_sum(acc);
        }
        if (lane == 0) sm_pair[wid] = v;
        syncthreads();
        if (row < n && qpart == 0 && lane == 0) {
            const float sum = (sm_pair[wid] + sm_pair[wid + 1]) + (sm_pair[wid + 2] + sm_pair[wid + 3]);
            const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
            y[row] = add_residual ? (ld_global_f32(y + row) + sum + b0) : (sum + b0);
        }
        if (base + quad_stride < n) syncthreads();
    }
}

// 2-warp CTA-striped split-K Q8 GEMV for n <= 8*G (keeps all 128 SMs active on 2B & Nano!).
__device__ __noinline__ void c2_dec_gemv_smem_split2_striped(
    const C2MatDesc* mat,
    const i8* sm_xq,
    const float* sm_xs,
    float* __restrict__ y,
    bool add_residual,
    float* sm_pair,
    int bid, int wid, int lane, int G)
{
    const int n = mat->n;
    const int k = mat->k;
    const int gshift = mat->gshift;
    const int groups = k >> gshift;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u16* w_scales = (const u16*)mat->s_ptr;
    const int pair = wid >> 1;
    const int half_id = wid & 1;
    const int pair_row0 = pair * G + bid;
    const int pair_total_rows = G << 3;
    for (int base = 0; base < n; base += pair_total_rows) {
        const int row = base + pair_row0;
        float v = 0.0f;
        if (row < n) {
            const u8* w0 = w_base + (u64)row * (u64)k;
            const u16* s0 = w_scales + (u64)row * (u64)groups;
            float acc = 0.0f;
            for (int col = (lane << 4) + (half_id << 9); col < k; col += 1024) {
                const u32x4 xv = *(const u32x4*)(sm_xq + col);
                const int g = col >> gshift;
                const float sx = sm_xs[g];
                const u32x4 wv = ld_global_nc_u32x4(w0 + col);
                const float sc = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
                i32 d0 = dp4a_s32(wv.x, xv.x, 0);
                d0 = dp4a_s32(wv.y, xv.y, d0);
                d0 = dp4a_s32(wv.z, xv.z, d0);
                d0 = dp4a_s32(wv.w, xv.w, d0);
                acc = fma_rn((float)d0, sc * sx, acc);
            }
            v = warp_sum(acc);
        }
        if (lane == 0) sm_pair[wid] = v;
        syncthreads();
        if (row < n && half_id == 0 && lane == 0) {
            const float sum = sm_pair[wid] + sm_pair[wid + 1];
            const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
            y[row] = add_residual ? (ld_global_f32(y + row) + sum + b0) : (sum + b0);
        }
        if (base + pair_total_rows < n) syncthreads();
    }
}

// 16-lane half-warp CTA-striped Q8 GEMV (100% lane efficiency on k=768/1024, 0 idle SMs).
__device__ __noinline__ void c2_dec_gemv_q8_smem_hw16(
    const C2MatDesc* mat,
    const i8* sm_xq,
    const float* sm_xs,
    float* __restrict__ y,
    bool add_residual,
    int bid, int tid, int G)
{
    const int n = mat->n;
    const int k = mat->k;
    const int gshift = mat->gshift;
    const int groups = k >> gshift;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u16* w_scales = (const u16*)mat->s_ptr;
    const int hwid = tid >> 4;
    const int hlane = tid & 15;
    const u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int total_hw = G << 5;
    const int stride2 = total_hw << 1;

    int row = hwid * G + bid;
    for (; row + total_hw < n; row += stride2) {
        const int r1 = row + total_hw;
        const u8* w0 = w_base + (u64)row * (u64)k;
        const u8* w1 = w_base + (u64)r1 * (u64)k;
        const u16* s0 = w_scales + (u64)row * (u64)groups;
        const u16* s1 = w_scales + (u64)r1 * (u64)groups;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int col = hlane << 4; col < k; col += 256) {
            const u32x4 xv = *(const u32x4*)(sm_xq + col);
            const int g = col >> gshift;
            const float sx = sm_xs[g];
            const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
            const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
            const float sc0 = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
            const float sc1 = f16_bits_to_f32(ld_global_nc_u16(s1 + g));
            i32 d0 = dp4a_s32(wv0.x, xv.x, 0);
            d0 = dp4a_s32(wv0.y, xv.y, d0);
            d0 = dp4a_s32(wv0.z, xv.z, d0);
            d0 = dp4a_s32(wv0.w, xv.w, d0);
            acc0 = fma_rn((float)d0, sc0 * sx, acc0);
            i32 d1 = dp4a_s32(wv1.x, xv.x, 0);
            d1 = dp4a_s32(wv1.y, xv.y, d1);
            d1 = dp4a_s32(wv1.z, xv.z, d1);
            d1 = dp4a_s32(wv1.w, xv.w, d1);
            acc1 = fma_rn((float)d1, sc1 * sx, acc1);
        }
        const float v0 = warp_sum_16(acc0, hmask);
        const float v1 = warp_sum_16(acc1, hmask);
        if (hlane == 0) {
            const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
            const float b1 = has_bias ? ld_global_nc_f32(bias + r1) : 0.0f;
            y[row] = add_residual ? (ld_global_f32(y + row) + v0 + b0) : (v0 + b0);
            y[r1] = add_residual ? (ld_global_f32(y + r1) + v1 + b1) : (v1 + b1);
        }
    }
    for (; row < n; row += total_hw) {
        const u8* w0 = w_base + (u64)row * (u64)k;
        const u16* s0 = w_scales + (u64)row * (u64)groups;
        float acc0 = 0.0f;
        for (int col = hlane << 4; col < k; col += 256) {
            const u32x4 xv = *(const u32x4*)(sm_xq + col);
            const int g = col >> gshift;
            const float sx = sm_xs[g];
            const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
            const float sc0 = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
            i32 d0 = dp4a_s32(wv0.x, xv.x, 0);
            d0 = dp4a_s32(wv0.y, xv.y, d0);
            d0 = dp4a_s32(wv0.z, xv.z, d0);
            d0 = dp4a_s32(wv0.w, xv.w, d0);
            acc0 = fma_rn((float)d0, sc0 * sx, acc0);
        }
        const float v0 = warp_sum_16(acc0, hmask);
        if (hlane == 0) {
            const float b0 = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
            y[row] = add_residual ? (ld_global_f32(y + row) + v0 + b0) : (v0 + b0);
        }
    }
}

// 16-lane half-warp CTA-striped gate_up + SwiGLU (1 single balanced wave on 2B ffn=3072 and Nano ffn=2048!).
__device__ __noinline__ void c2_dec_gate_up_swiglu_q8_hw16(
    const C2MatDesc* mat,
    const i8* sm_xq,
    const float* sm_xs,
    float* __restrict__ ffn_out,
    int ffn, int bid, int tid, int G)
{
    const int k = mat->k;
    const int gshift = mat->gshift;
    const int groups = k >> gshift;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u8* w_base = (const u8*)mat->w_ptr;
    const u16* w_scales = (const u16*)mat->s_ptr;
    const int hwid = tid >> 4;
    const int hlane = tid & 15;
    const u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int total_hw = G << 5;

    for (int row = hwid * G + bid; row < ffn; row += total_hw) {
        const int r_up = row + ffn;
        const u8* wg = w_base + (u64)row * (u64)k;
        const u8* wu = w_base + (u64)r_up * (u64)k;
        const u16* sg = w_scales + (u64)row * (u64)groups;
        const u16* su = w_scales + (u64)r_up * (u64)groups;
        float acc_g = 0.0f, acc_u = 0.0f;
        for (int col = hlane << 4; col < k; col += 256) {
            const u32x4 xv = *(const u32x4*)(sm_xq + col);
            const int g = col >> gshift;
            const float sx = sm_xs[g];
            const u32x4 wvg = ld_global_nc_u32x4(wg + col);
            const u32x4 wvu = ld_global_nc_u32x4(wu + col);
            const float scg = f16_bits_to_f32(ld_global_nc_u16(sg + g));
            const float scu = f16_bits_to_f32(ld_global_nc_u16(su + g));
            i32 dg = dp4a_s32(wvg.x, xv.x, 0);
            dg = dp4a_s32(wvg.y, xv.y, dg);
            dg = dp4a_s32(wvg.z, xv.z, dg);
            dg = dp4a_s32(wvg.w, xv.w, dg);
            acc_g = fma_rn((float)dg, scg * sx, acc_g);
            i32 du = dp4a_s32(wvu.x, xv.x, 0);
            du = dp4a_s32(wvu.y, xv.y, du);
            du = dp4a_s32(wvu.z, xv.z, du);
            du = dp4a_s32(wvu.w, xv.w, du);
            acc_u = fma_rn((float)du, scu * sx, acc_u);
        }
        const float vg = warp_sum_16(acc_g, hmask);
        const float vu = warp_sum_16(acc_u, hmask);
        if (hlane == 0) {
            const float bg = has_bias ? ld_global_nc_f32(bias + row) : 0.0f;
            const float bu = has_bias ? ld_global_nc_f32(bias + r_up) : 0.0f;
            ffn_out[row] = silu_val(vg + bg) * (vu + bu);
        }
    }
}

// Pack (bar0, bar1, slot) into one u64 register so __noinline__ helpers take/return
// by value with ZERO local stack spills.
__device__ __forceinline__ u64 c2_pack_bar(u32 bar0, u32 bar1, int slot) {
    return ((u64)(bar0 & 0x7FFFFFFFu))
         | (((u64)(bar1 & 0x7FFFFFFFu)) << 31)
         | (((u64)(slot & 1)) << 62);
}
__device__ __forceinline__ void c2_unpack_bar(u64 st, u32& bar0, u32& bar1, int& slot) {
    bar0 = (u32)(st & 0x7FFFFFFFu);
    bar1 = (u32)((st >> 31) & 0x7FFFFFFFu);
    slot = (int)((st >> 62) & 1u);
}

// Unified Cross-Attention: single-CTA per head on short/medium clips (<160 frames, zero
// extra grid barrier), switching to 128-CTA split-K on long clips (>=160 frames).
template <int HD>
__device__ __noinline__ u64 c2_dec_cross_attn(
    const u16* __restrict__ cross_kv_f16,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ cross_q_norm_w,
    float* __restrict__ cross_partial,
    float* __restrict__ att_f32,
    i8* __restrict__ x_q8,
    float* __restrict__ x_qs,
    int l, int frames, int heads, int splits, int cout_qg,
    float eps, float attn_scale_log2,
    int bid, int wid, int lane, int G,
    float* sm_m, float* sm_l, float* sm_o,
    u32* bars, u64 bar_st)
{
    constexpr int P = HD / 32;
    u32 bar0, bar1;
    int bar_slot;
    c2_unpack_bar(bar_st, bar0, bar1, bar_slot);
    const int eff_splits = (frames >= 160 && splits > 1) ? splits : 1;
    const int total_jobs = heads * eff_splits;
    const int part_stride = 4 + HD;

    if (bid < total_jobs) {
        const int h = (eff_splits == 1) ? bid : (bid / eff_splits);
        const int sp = (eff_splits == 1) ? 0 : (bid - h * eff_splits);
        const float* qh = qkv_f32 + h * HD;
        float q[P], o[P];
        float ss = 0.0f;
        if (HD == 128) {
            const f32x4 q4 = ld_global_f32x4(qh + (lane << 2));
            q[0] = q4.x; q[1] = q4.y; q[2 & (P - 1)] = q4.z; q[3 & (P - 1)] = q4.w;
            ss = fma_rn(q4.x, q4.x, fma_rn(q4.y, q4.y, fma_rn(q4.z, q4.z, q4.w * q4.w)));
            const float inv_q = div_rn(1.0f, sqrtf_rn(div_rn(warp_sum(ss), 128.0f) + eps)) * attn_scale_log2;
            const f32x4 w4 = ld_global_nc_f32x4(cross_q_norm_w + (lane << 2));
            q[0] *= inv_q * w4.x; q[1] *= inv_q * w4.y;
            q[2 & (P - 1)] *= inv_q * w4.z; q[3 & (P - 1)] *= inv_q * w4.w;
            o[0] = 0.0f; o[1] = 0.0f; o[2 & (P - 1)] = 0.0f; o[3 & (P - 1)] = 0.0f;
        } else {
            q[0] = ld_global_f32(qh + (lane << 1) + 0);
            q[1] = ld_global_f32(qh + (lane << 1) + 1);
            ss = fma_rn(q[0], q[0], q[1] * q[1]);
            const float inv_q = div_rn(1.0f, sqrtf_rn(div_rn(warp_sum(ss), 64.0f) + eps)) * attn_scale_log2;
            q[0] *= inv_q * ld_global_nc_f32(cross_q_norm_w + (lane << 1) + 0);
            q[1] *= inv_q * ld_global_nc_f32(cross_q_norm_w + (lane << 1) + 1);
            o[0] = 0.0f; o[1] = 0.0f;
        }

        const int f0 = (eff_splits == 1) ? 0 : (int)(((u64)sp * (u64)frames) / (u64)eff_splits);
        const int f1 = (eff_splits == 1) ? frames : (int)(((u64)(sp + 1) * (u64)frames) / (u64)eff_splits);
        const u16* ckv_h = cross_kv_f16
            + ((u64)l * (u64)heads + (u64)h) * (u64)frames * (u64)(2 * HD);
        float m_i = 0.0f, l_i = 0.0f;
        for (int f = f0 + wid; f < f1; f += 16) {
            const u16* kr = ckv_h + (u64)f * (u64)(2 * HD);
            const u16* vr = kr + HD;
            float dot = 0.0f;
            float vreg[P];
            if (HD == 128) {
                const u32x2 kv2 = ld_global_nc_u32x2(kr + (lane << 2));
                float k0, k1, k2, k3;
                wd_unpack_f16x2(kv2.x, k0, k1);
                wd_unpack_f16x2(kv2.y, k2, k3);
                dot = fma_rn(q[0], k0, fma_rn(q[1], k1, fma_rn(q[2 & (P - 1)], k2, q[3 & (P - 1)] * k3)));
                const u32x2 vv2 = ld_global_nc_u32x2(vr + (lane << 2));
                wd_unpack_f16x2(vv2.x, vreg[0], vreg[1]);
                wd_unpack_f16x2(vv2.y, vreg[2 & (P - 1)], vreg[3 & (P - 1)]);
            } else {
                const u32 kv1 = ld_global_nc_u32(kr + (lane << 1));
                float k0, k1;
                wd_unpack_f16x2(kv1, k0, k1);
                dot = fma_rn(q[0], k0, q[1] * k1);
                const u32 vv1 = ld_global_nc_u32(vr + (lane << 1));
                wd_unpack_f16x2(vv1, vreg[0], vreg[1]);
            }
            const float sc = warp_sum(dot);
            if (l_i == 0.0f) {
                m_i = sc; l_i = 1.0f;
#pragma unroll
                for (int p = 0; p < P; ++p) o[p] = vreg[p];
            } else {
                const float next = fmaxf_fast(m_i, sc);
                const float fa = exp2f_fast(m_i - next);
                const float fw = exp2f_fast(sc - next);
                l_i = fma_rn(l_i, fa, fw);
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    o[p] = fma_rn(o[p], fa, fw * vreg[p]);
                }
                m_i = next;
            }
        }
        if (lane == 0) { sm_m[wid] = m_i; sm_l[wid] = l_i; }
#pragma unroll
        for (int p = 0; p < P; ++p) sm_o[wid * HD + lane * P + p] = o[p];
        syncthreads();
        if (wid == 0) {
            float fm = 0.0f, fl = 0.0f, fo[P];
#pragma unroll
            for (int p = 0; p < P; ++p) fo[p] = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                const float lw = sm_l[w];
                if (lw > 0.0f) {
                    const float mw = sm_m[w];
                    if (fl == 0.0f) {
                        fm = mw; fl = lw;
#pragma unroll
                        for (int p = 0; p < P; ++p) fo[p] = sm_o[w * HD + lane * P + p];
                    } else {
                        const float mn = fmaxf_fast(fm, mw);
                        const float fa = exp2f_fast(fm - mn);
                        const float fb = exp2f_fast(mw - mn);
                        fl = fma_rn(fl, fa, lw * fb);
#pragma unroll
                        for (int p = 0; p < P; ++p) fo[p] = fma_rn(fo[p], fa, sm_o[w * HD + lane * P + p] * fb);
                        fm = mn;
                    }
                }
            }
            if (eff_splits == 1) {
                const float inv_l = (fl > 0.0f) ? div_rn(1.0f, fl) : 0.0f;
#pragma unroll
                for (int p = 0; p < P; ++p) fo[p] *= inv_l;
                c2_dec_store_head_contig<HD>(att_f32, x_q8, x_qs, h, lane, fo, cout_qg);
            } else {
                float* dst = cross_partial + (u64)(h * eff_splits + sp) * (u64)part_stride;
                if (lane == 0) { dst[0] = fm; dst[1] = fl; }
                if (HD == 128) {
                    *(f32x4*)(dst + 4 + (lane << 2)) = {fo[0], fo[1], fo[2 & (P - 1)], fo[3 & (P - 1)]};
                } else {
                    dst[4 + (lane << 1) + 0] = fo[0];
                    dst[4 + (lane << 1) + 1] = fo[1];
                }
            }
        }
    }
    if (eff_splits == 1) {
        return c2_pack_bar(bar0, bar1, bar_slot);
    }
    tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

    // Pass 2: `heads` CTAs reduce the `eff_splits <= 16` partials in parallel across warps.
    if (bid < heads) {
        const int h = bid;
        if (wid < eff_splits) {
            const float* src = cross_partial + (u64)(h * eff_splits + wid) * (u64)part_stride;
            if (lane == 0) {
                sm_m[wid] = ld_global_f32(src + 0);
                sm_l[wid] = ld_global_f32(src + 1);
            }
            if (HD == 128) {
                const f32x4 v4 = ld_global_f32x4(src + 4 + (lane << 2));
                sm_o[wid * 128 + (lane << 2) + 0] = v4.x;
                sm_o[wid * 128 + (lane << 2) + 1] = v4.y;
                sm_o[wid * 128 + (lane << 2) + 2] = v4.z;
                sm_o[wid * 128 + (lane << 2) + 3] = v4.w;
            } else {
                sm_o[wid * 64 + (lane << 1) + 0] = ld_global_f32(src + 4 + (lane << 1) + 0);
                sm_o[wid * 64 + (lane << 1) + 1] = ld_global_f32(src + 4 + (lane << 1) + 1);
            }
        } else if (lane == 0) {
            sm_l[wid] = 0.0f;
        }
        syncthreads();
        if (wid == 0) {
            float fm = 0.0f, fl = 0.0f, fo[P];
#pragma unroll
            for (int p = 0; p < P; ++p) fo[p] = 0.0f;
            for (int w = 0; w < eff_splits; ++w) {
                const float lw = sm_l[w];
                if (lw > 0.0f) {
                    const float mw = sm_m[w];
                    if (fl == 0.0f) {
                        fm = mw; fl = lw;
#pragma unroll
                        for (int p = 0; p < P; ++p) fo[p] = sm_o[w * HD + lane * P + p];
                    } else {
                        const float mn = fmaxf_fast(fm, mw);
                        const float fa = exp2f_fast(fm - mn);
                        const float fb = exp2f_fast(mw - mn);
                        fl = fma_rn(fl, fa, lw * fb);
#pragma unroll
                        for (int p = 0; p < P; ++p) fo[p] = fma_rn(fo[p], fa, sm_o[w * HD + lane * P + p] * fb);
                        fm = mn;
                    }
                }
            }
            const float inv_l = (fl > 0.0f) ? div_rn(1.0f, fl) : 0.0f;
#pragma unroll
            for (int p = 0; p < P; ++p) fo[p] *= inv_l;
            c2_dec_store_head_contig<HD>(att_f32, x_q8, x_qs, h, lane, fo, cout_qg);
        }
    }
    return c2_pack_bar(bar0, bar1, bar_slot);
}

// Outlined batched prompt prefill (keeps decode loop PTX register count lean!).
template <int HD>
__device__ __noinline__ u64 c2_dec_prefill_impl(
    const C2DecArgs* args,
    int bid, int tid, int wid, int lane, int G, int total_warps, int row0,
    float* sm_norm, float* sm_xs, float* sm16,
    u32* bars, u64 bar_st)
{
    u32 bar0, bar1;
    int bar_slot;
    c2_unpack_bar(bar_st, bar0, bar1, bar_slot);
    constexpr int P = HD / 32;
    constexpr int HALF = HD / 2;
    constexpr int HALF_P = HALF / 32;
    const int n_layers = args->n_layers;
    const int d = args->d;
    const int heads = args->heads;
    const int kv_heads = args->kv_heads;
    const int group = heads / kv_heads;
    const int qd = heads * HD;
    const int kvd = kv_heads * HD;
    const int ffn = args->ffn;
    const int frames = args->frames;
    const int prompt_len = args->prompt_len;
    const int max_length = args->max_length;
    const float eps = args->rms_eps;
    const float attn_scale_log2 = div_rn(1.4426950408889634f, sqrtf_rn((float)HD));

    const C2DecLayerDesc* layers = (const C2DecLayerDesc*)args->layers_ptr;
    const float* rope_cs = (const float*)args->rope_cs;
    const u16* cross_kv_f16 = (const u16*)args->cross_kv_f16;
    u16* k_cache = (u16*)args->k_cache_f16;
    u16* v_cache = (u16*)args->v_cache_f16;
    float* x_f32 = (float*)args->x_f32;
    float* qkv_f32 = (float*)args->qkv_f32;
    float* att_f32 = (float*)args->att_f32;
    float* ffn_f32 = (float*)args->ffn_f32;
    i8* x_q8 = (i8*)args->x_q8;
    float* x_qs = (float*)args->x_qs;
    u32* state_ctrl = (u32*)args->state_ctrl;

    i8* sm_xq_p = (i8*)sm_norm;
    const int qkv_stride = qd + 2 * kvd;
    const int qd_groups = qd >> 5;
    for (int l = 0; l < n_layers; ++l) {
        const C2DecLayerDesc* layer = layers + l;

        // 1a. Batched norm_self -> SMEM -> self_qkv
        c2_dec_rmsnorm_batch_q8_smem(
            x_f32, (const float*)layer->norm_self_w, sm_xq_p, sm_xs,
            d, prompt_len, eps, tid, wid, lane, sm16);
        if (prompt_len == 6) {
            c2_dec_gemv_batch_q8_smem<6>(&layer->self_qkv, sm_xq_p, sm_xs, qkv_f32, 6, false, lane, row0, total_warps);
        } else {
            c2_dec_gemv_batch_q8_smem<C2_MAX_PREFILL>(&layer->self_qkv, sm_xq_p, sm_xs, qkv_f32, prompt_len, false, lane, row0, total_warps);
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 1b. Causal self-attention across all prompt positions in parallel
        if (bid < heads) {
            const int h = bid;
            const int g = h / group;
            u16* sm_k = (u16*)sm_norm;
            u16* sm_v = sm_k + C2_MAX_PREFILL * HD;
            const u64 head_base = ((u64)l * (u64)kv_heads + (u64)g) * (u64)max_length * (u64)HD;
            u16* kh_base = k_cache + head_base;
            u16* vh_base = v_cache + head_base;

            if (wid < prompt_len) {
                const float* cs = rope_cs + (u64)wid * (u64)HD;
                const float* kw = (const float*)layer->self_k_norm_w;
                const float* kh = qkv_f32 + (u64)wid * (u64)qkv_stride + qd + g * HD;
                const float* vh = kh + kvd;
                float kv[P];
                float ss_k = 0.0f;
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    const float v = ld_global_f32(kh + p * 32 + lane);
                    kv[p] = v;
                    ss_k = fma_rn(v, v, ss_k);
                }
                const float inv_k = div_rn(1.0f, sqrtf_rn(div_rn(warp_sum(ss_k), (float)HD) + eps));
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    kv[p] = kv[p] * (inv_k * ld_global_nc_f32(kw + p * 32 + lane));
                }
                u16 k_bits[P], v_bits[P];
#pragma unroll
                for (int p = 0; p < HALF_P; ++p) {
                    const int idx = p * 32 + lane;
                    const float a = kv[p];
                    const float b = kv[p + HALF_P];
                    const float c = ld_global_nc_f32(cs + idx);
                    const float s = ld_global_nc_f32(cs + HALF + idx);
                    k_bits[p] = f32_to_f16_bits(a * c - b * s);
                    k_bits[p + HALF_P] = f32_to_f16_bits(b * c + a * s);
                }
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    v_bits[p] = f32_to_f16_bits(ld_global_f32(vh + p * 32 + lane));
                    sm_k[wid * HD + p * 32 + lane] = k_bits[p];
                    sm_v[wid * HD + p * 32 + lane] = v_bits[p];
                }
                if (h == g * group) {
                    const u64 cur_off = (u64)wid * (u64)HD;
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        kh_base[cur_off + p * 32 + lane] = k_bits[p];
                        vh_base[cur_off + p * 32 + lane] = v_bits[p];
                    }
                }
            }
            syncthreads();

            if (wid < prompt_len) {
                const float* cs = rope_cs + (u64)wid * (u64)HD;
                const float* qh = qkv_f32 + (u64)wid * (u64)qkv_stride + h * HD;
                const float* qw = (const float*)layer->self_q_norm_w;
                float qv[P], q[P], o[P];
                float ss_q = 0.0f;
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    const float v = ld_global_f32(qh + p * 32 + lane);
                    qv[p] = v;
                    ss_q = fma_rn(v, v, ss_q);
                    o[p] = 0.0f;
                }
                const float inv_q = div_rn(1.0f, sqrtf_rn(div_rn(warp_sum(ss_q), (float)HD) + eps));
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    qv[p] = qv[p] * (inv_q * ld_global_nc_f32(qw + p * 32 + lane));
                }
#pragma unroll
                for (int p = 0; p < HALF_P; ++p) {
                    const int idx = p * 32 + lane;
                    const float a = qv[p];
                    const float b = qv[p + HALF_P];
                    const float c = ld_global_nc_f32(cs + idx);
                    const float s = ld_global_nc_f32(cs + HALF + idx);
                    q[p] = (a * c - b * s) * attn_scale_log2;
                    q[p + HALF_P] = (b * c + a * s) * attn_scale_log2;
                }
                float m_i = 0.0f, l_i = 0.0f;
                for (int s = 0; s <= wid; ++s) {
                    const int off = s * HD;
                    float dot = 0.0f;
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        dot = fma_rn(q[p], f16_bits_to_f32(sm_k[off + p * 32 + lane]), dot);
                    }
                    const float sc = warp_sum(dot);
                    if (l_i == 0.0f) {
                        m_i = sc; l_i = 1.0f;
#pragma unroll
                        for (int p = 0; p < P; ++p) o[p] = f16_bits_to_f32(sm_v[off + p * 32 + lane]);
                    } else {
                        const float next = fmaxf_fast(m_i, sc);
                        const float fa = exp2f_fast(m_i - next);
                        const float fw = exp2f_fast(sc - next);
                        l_i = fma_rn(l_i, fa, fw);
#pragma unroll
                        for (int p = 0; p < P; ++p) {
                            o[p] = fma_rn(o[p], fa, fw * f16_bits_to_f32(sm_v[off + p * 32 + lane]));
                        }
                        m_i = next;
                    }
                }
                const float inv_l = (l_i > 0.0f) ? div_rn(1.0f, l_i) : 0.0f;
#pragma unroll
                for (int p = 0; p < P; ++p) o[p] *= inv_l;
                c2_dec_store_head<HD>(
                    att_f32 + (u64)wid * (u64)qd,
                    x_q8 + (u64)wid * (u64)qd,
                    x_qs + (u64)wid * (u64)qd_groups,
                    h, lane, o, 5);
            }
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 1c. Batched self_out + residual
        c2_dec_stage_batch_gmem_to_smem(x_q8, x_qs, sm_xq_p, sm_xs, qd, prompt_len, tid);
        if (prompt_len == 6) {
            c2_dec_gemv_batch_q8_smem<6>(&layer->self_out, sm_xq_p, sm_xs, x_f32, 6, true, lane, row0, total_warps);
        } else {
            c2_dec_gemv_batch_q8_smem<C2_MAX_PREFILL>(&layer->self_out, sm_xq_p, sm_xs, x_f32, prompt_len, true, lane, row0, total_warps);
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 2a. Batched norm_cross -> SMEM -> cross_q
        c2_dec_rmsnorm_batch_q8_smem(
            x_f32, (const float*)layer->norm_cross_w, sm_xq_p, sm_xs,
            d, prompt_len, eps, tid, wid, lane, sm16);
        if (prompt_len == 6) {
            c2_dec_gemv_batch_q8_smem<6>(&layer->cross_q, sm_xq_p, sm_xs, qkv_f32, 6, false, lane, row0, total_warps);
        } else {
            c2_dec_gemv_batch_q8_smem<C2_MAX_PREFILL>(&layer->cross_q, sm_xq_p, sm_xs, qkv_f32, prompt_len, false, lane, row0, total_warps);
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 2b. Batched cross-attention
        if (bid < heads && wid < prompt_len) {
            const int h = bid;
            const float* qh = qkv_f32 + (u64)wid * (u64)qd + h * HD;
            const float* qw = (const float*)layer->cross_q_norm_w;
            float q[P], o[P];
            float ss = 0.0f;
            if (HD == 128) {
                const f32x4 q4 = ld_global_f32x4(qh + (lane << 2));
                q[0] = q4.x; q[1] = q4.y; q[2 & (P - 1)] = q4.z; q[3 & (P - 1)] = q4.w;
                ss = fma_rn(q4.x, q4.x, fma_rn(q4.y, q4.y, fma_rn(q4.z, q4.z, q4.w * q4.w)));
                const float inv_q = div_rn(1.0f, sqrtf_rn(div_rn(warp_sum(ss), 128.0f) + eps)) * attn_scale_log2;
                const f32x4 w4 = ld_global_nc_f32x4(qw + (lane << 2));
                q[0] *= inv_q * w4.x; q[1] *= inv_q * w4.y;
                q[2 & (P - 1)] *= inv_q * w4.z; q[3 & (P - 1)] *= inv_q * w4.w;
                o[0] = 0.0f; o[1] = 0.0f; o[2 & (P - 1)] = 0.0f; o[3 & (P - 1)] = 0.0f;
            } else {
                q[0] = ld_global_f32(qh + (lane << 1) + 0);
                q[1] = ld_global_f32(qh + (lane << 1) + 1);
                ss = fma_rn(q[0], q[0], q[1] * q[1]);
                const float inv_q = div_rn(1.0f, sqrtf_rn(div_rn(warp_sum(ss), 64.0f) + eps)) * attn_scale_log2;
                q[0] *= inv_q * ld_global_nc_f32(qw + (lane << 1) + 0);
                q[1] *= inv_q * ld_global_nc_f32(qw + (lane << 1) + 1);
                o[0] = 0.0f; o[1] = 0.0f;
            }
            const u16* ckv_h = cross_kv_f16
                + ((u64)l * (u64)heads + (u64)h) * (u64)frames * (u64)(2 * HD);
            float m_i = 0.0f, l_i = 0.0f;
            for (int f = 0; f < frames; ++f) {
                const u16* kr = ckv_h + (u64)f * (u64)(2 * HD);
                const u16* vr = kr + HD;
                float dot = 0.0f;
                float vreg[P];
                if (HD == 128) {
                    const u32x2 kv2 = ld_global_nc_u32x2(kr + (lane << 2));
                    float k0, k1, k2, k3;
                    wd_unpack_f16x2(kv2.x, k0, k1);
                    wd_unpack_f16x2(kv2.y, k2, k3);
                    dot = fma_rn(q[0], k0, fma_rn(q[1], k1, fma_rn(q[2 & (P - 1)], k2, q[3 & (P - 1)] * k3)));
                    const u32x2 vv2 = ld_global_nc_u32x2(vr + (lane << 2));
                    wd_unpack_f16x2(vv2.x, vreg[0], vreg[1]);
                    wd_unpack_f16x2(vv2.y, vreg[2 & (P - 1)], vreg[3 & (P - 1)]);
                } else {
                    const u32 kv1 = ld_global_nc_u32(kr + (lane << 1));
                    float k0, k1;
                    wd_unpack_f16x2(kv1, k0, k1);
                    dot = fma_rn(q[0], k0, q[1] * k1);
                    const u32 vv1 = ld_global_nc_u32(vr + (lane << 1));
                    wd_unpack_f16x2(vv1, vreg[0], vreg[1]);
                }
                const float sc = warp_sum(dot);
                if (l_i == 0.0f) {
                    m_i = sc; l_i = 1.0f;
#pragma unroll
                    for (int p = 0; p < P; ++p) o[p] = vreg[p];
                } else {
                    const float next = fmaxf_fast(m_i, sc);
                    const float fa = exp2f_fast(m_i - next);
                    const float fw = exp2f_fast(sc - next);
                    l_i = fma_rn(l_i, fa, fw);
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        o[p] = fma_rn(o[p], fa, fw * vreg[p]);
                    }
                    m_i = next;
                }
            }
            const float inv_l = (l_i > 0.0f) ? div_rn(1.0f, l_i) : 0.0f;
#pragma unroll
            for (int p = 0; p < P; ++p) o[p] *= inv_l;
            c2_dec_store_head_contig<HD>(
                att_f32 + (u64)wid * (u64)qd,
                x_q8 + (u64)wid * (u64)qd,
                x_qs + (u64)wid * (u64)qd_groups,
                h, lane, o, 5);
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 2c. Batched cross_out + residual
        c2_dec_stage_batch_gmem_to_smem(x_q8, x_qs, sm_xq_p, sm_xs, qd, prompt_len, tid);
        if (prompt_len == 6) {
            c2_dec_gemv_batch_q8_smem<6>(&layer->cross_out, sm_xq_p, sm_xs, x_f32, 6, true, lane, row0, total_warps);
        } else {
            c2_dec_gemv_batch_q8_smem<C2_MAX_PREFILL>(&layer->cross_out, sm_xq_p, sm_xs, x_f32, prompt_len, true, lane, row0, total_warps);
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 3a. Batched norm_ff -> SMEM -> ff_gate_up + SwiGLU
        c2_dec_rmsnorm_batch_q8_smem(
            x_f32, (const float*)layer->norm_ff_w, sm_xq_p, sm_xs,
            d, prompt_len, eps, tid, wid, lane, sm16);
        if (prompt_len == 6) {
            c2_dec_gate_up_swiglu_batch_q8_smem<6>(&layer->ff_gate_up, sm_xq_p, sm_xs, ffn_f32, ffn, 6, lane, row0, total_warps);
        } else {
            c2_dec_gate_up_swiglu_batch_q8_smem<C2_MAX_PREFILL>(&layer->ff_gate_up, sm_xq_p, sm_xs, ffn_f32, ffn, prompt_len, lane, row0, total_warps);
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        // 3b. Batched ff_down + residual
        if (prompt_len == 6) {
            c2_dec_gemv_batch_q8_f32in<6>(&layer->ff_down, ffn_f32, x_f32, 6, true, lane, row0, total_warps);
        } else {
            c2_dec_gemv_batch_q8_f32in<C2_MAX_PREFILL>(&layer->ff_down, ffn_f32, x_f32, prompt_len, true, lane, row0, total_warps);
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
    }

    if (bid == 0) {
        const float* last_x = x_f32 + (u64)(prompt_len - 1) * (u64)d;
        for (int c = tid; c < d; c += 512) {
            x_f32[c] = last_x[c];
        }
        if (tid == 0) {
            state_ctrl[1] = (u32)(prompt_len - 1);
            state_ctrl[2] = args->prompt[prompt_len - 1];
        }
    }
    tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
    return c2_pack_bar(bar0, bar1, bar_slot);
}

template <int HD>
__device__ __forceinline__ void c2_dec_megakernel_impl(const C2DecArgs* args) {
    constexpr int P = HD / 32;      // 4 for hd=128, 2 for hd=64
    constexpr int HALF = HD / 2;
    constexpr int HALF_P = HALF / 32; // 2 for hd=128, 1 for hd=64

    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = bid_x();
    const int G = nctaid_x();
    const int total_warps = G << 4;
    const int row0 = wid * G + bid;

    const int n_layers = args->n_layers;
    const int d = args->d;
    const int heads = args->heads;
    const int kv_heads = args->kv_heads;
    const int group = heads / kv_heads;
    const int qd = heads * HD;
    const int kvd = kv_heads * HD;
    const int ffn = args->ffn;
    const int vocab = args->vocab;
    const int frames = args->frames;
    const int prompt_len = args->prompt_len;
    const int max_length = args->max_length;
    const int eos = args->eos;
    const int max_out = args->max_out;
    const float eps = args->rms_eps;
    const float attn_scale_log2 = div_rn(1.4426950408889634f, sqrtf_rn((float)HD));
    const int cross_splits = ((G / heads) > 16) ? 16 : (G / heads);

    const C2DecLayerDesc* layers = (const C2DecLayerDesc*)args->layers_ptr;
    const float* rope_cs = (const float*)args->rope_cs;
    const u16* cross_kv_f16 = (const u16*)args->cross_kv_f16;
    u16* k_cache = (u16*)args->k_cache_f16;
    u16* v_cache = (u16*)args->v_cache_f16;
    float* x_f32 = (float*)args->x_f32;
    float* qkv_f32 = (float*)args->qkv_f32;
    float* att_f32 = (float*)args->att_f32;
    float* ffn_f32 = (float*)args->ffn_f32;
    i8* x_q8 = (i8*)args->x_q8;
    float* x_qs = (float*)args->x_qs;
    C2BestRec* partials = (C2BestRec*)args->partials;
    float* cross_partial = (float*)args->cross_partial;
    u32* state_ctrl = (u32*)args->state_ctrl;
    u32* bars = (u32*)args->bars;
    u32* out_buf = (u32*)args->out_buf;

    u32 bar0 = 0u;
    u32 bar1 = 0u;
    int bar_slot = 0;

    alignas(16) __shared__ float sm_norm[2048];
    alignas(16) __shared__ i8 sm_xq[2048];
    alignas(16) __shared__ float sm_xs[256];
    __shared__ float sm16[16];
    __shared__ float sm_pair[16];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_o[16 * HD];
    __shared__ C2BestRec sm_best[32];

    const float NEG_INF = bits_to_f32(0xFF800000u);
    const int emb_is_i8 = (args->embed.flags & C2_MAT_INT8) != 0;
    const int emb_gs = emb_is_i8 ? args->embed.gshift : 0;

    bool use_batch_prefill = (prompt_len >= 2 && prompt_len <= C2_MAX_PREFILL
        && d <= 1024 && qd <= 1024 && emb_is_i8 && emb_gs == 5);
    if (use_batch_prefill) {
        for (int l = 0; l < n_layers; ++l) {
            const C2DecLayerDesc* ld = layers + l;
            if (!((ld->self_qkv.flags & C2_MAT_INT8) && ld->self_qkv.gshift == 5
                && (ld->self_out.flags & C2_MAT_INT8) && ld->self_out.gshift == 5
                && (ld->cross_q.flags & C2_MAT_INT8) && ld->cross_q.gshift == 5
                && (ld->cross_out.flags & C2_MAT_INT8) && ld->cross_out.gshift == 5
                && (ld->ff_gate_up.flags & C2_MAT_INT8) && ld->ff_gate_up.gshift == 5
                && (ld->ff_down.flags & C2_MAT_INT8) && ld->ff_down.gshift == 5)) {
                use_batch_prefill = false;
                break;
            }
        }
    }

    if (bid == 0 && tid == 0) {
        state_ctrl[0] = (prompt_len <= 0 || prompt_len > 32 || prompt_len > max_length) ? 1u : 0u;
        state_ctrl[1] = 0u; // pos
        state_ctrl[2] = (prompt_len > 0) ? args->prompt[0] : 0u; // cur_tok
        state_ctrl[3] = 0u; // out_count
        out_buf[0] = 0u;
    }
    if (prompt_len > 0 && prompt_len <= 32 && prompt_len <= max_length) {
        if (use_batch_prefill) {
            for (int t = bid; t < prompt_len; t += G) {
                c2_dec_embed_row(&args->embed, (u64)args->prompt[t], x_f32 + (u64)t * (u64)d, d, tid);
            }
        } else if (bid == 0) {
            c2_dec_embed_row(&args->embed, (u64)args->prompt[0], x_f32, d, tid);
        }
    }
    tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

    bool skip_layers = false;
    if (use_batch_prefill && ld_global_u32(state_ctrl + 0) == 0u) {
        const u64 bar_st = c2_dec_prefill_impl<HD>(
            args, bid, tid, wid, lane, G, total_warps, row0,
            sm_norm, sm_xs, sm16, bars, c2_pack_bar(bar0, bar1, bar_slot));
        c2_unpack_bar(bar_st, bar0, bar1, bar_slot);
        skip_layers = true;
    }

    while (true) {
        if (ld_global_u32(state_ctrl + 0) != 0u) break;
        const int pos = (int)ld_global_u32(state_ctrl + 1);

        // Transformer Decoder Layers (skipped on first iteration after batched prompt prefill)
        if (!skip_layers) for (int l = 0; l < n_layers; ++l) {
            const C2DecLayerDesc* layer = layers + l;
            const int sqkv_qg = (layer->self_qkv.flags & C2_MAT_INT8) ? layer->self_qkv.gshift : 0;
            const int sout_qg = (layer->self_out.flags & C2_MAT_INT8) ? layer->self_out.gshift : 0;
            const int cq_qg = (layer->cross_q.flags & C2_MAT_INT8) ? layer->cross_q.gshift : 0;
            const int cout_qg = (layer->cross_out.flags & C2_MAT_INT8) ? layer->cross_out.gshift : 0;
            const int gu_qg = (layer->ff_gate_up.flags & C2_MAT_INT8) ? layer->ff_gate_up.gshift : 0;
            const int down_qg = (layer->ff_down.flags & C2_MAT_INT8) ? layer->ff_down.gshift : 0;

            // 1a+1b. In-CTA norm_self -> SMEM -> self_qkv GEMV -> qkv_f32
            c2_dec_rmsnorm_smem(
                x_f32, (const float*)layer->norm_self_w, sm_norm, sm_xq, sm_xs,
                d, eps, sqkv_qg, tid, wid, lane, sm16);
            if (sqkv_qg != 0 && layer->self_qkv.n <= (G << 3)) {
                c2_dec_gemv_smem_split2_striped(&layer->self_qkv, sm_xq, sm_xs, qkv_f32, false, sm_pair, bid, wid, lane, G);
            } else if (sqkv_qg != 0) {
                c2_dec_gemv_q8_smem_hw16(&layer->self_qkv, sm_xq, sm_xs, qkv_f32, false, bid, tid, G);
            } else {
                c2_dec_gemv_smem(&layer->self_qkv, sm_norm, sm_xq, sm_xs, qkv_f32, false, lane, row0, total_warps);
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            // 1c+1d. Fused Q/K-RMSNorm + Halves RoPE + F16 KV cache write + GQA Self-Attention!
            if (bid < heads) {
                const int h = bid;
                const int g = h / group;
                const float* cs = rope_cs + (u64)pos * (u64)HD;
                const float* qh = qkv_f32 + h * HD;
                const float* qw = (const float*)layer->self_q_norm_w;
                float qv[P], q[P], o[P];
                float ss_q = 0.0f;
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    const float v = ld_global_f32(qh + p * 32 + lane);
                    qv[p] = v;
                    ss_q = fma_rn(v, v, ss_q);
                    o[p] = 0.0f;
                }
                const float inv_q = div_rn(1.0f, sqrtf_rn(div_rn(warp_sum(ss_q), (float)HD) + eps));
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    qv[p] = qv[p] * (inv_q * ld_global_nc_f32(qw + p * 32 + lane));
                }
#pragma unroll
                for (int p = 0; p < HALF_P; ++p) {
                    const int idx = p * 32 + lane;
                    const float a = qv[p];
                    const float b = qv[p + HALF_P];
                    const float c = ld_global_nc_f32(cs + idx);
                    const float s = ld_global_nc_f32(cs + HALF + idx);
                    q[p] = (a * c - b * s) * attn_scale_log2;
                    q[p + HALF_P] = (b * c + a * s) * attn_scale_log2;
                }

                const u64 head_base = ((u64)l * (u64)kv_heads + (u64)g) * (u64)max_length * (u64)HD;
                u16* kh_base = k_cache + head_base;
                u16* vh_base = v_cache + head_base;

                float m_i = 0.0f, l_i = 0.0f;
                if (wid == 0) {
                    const float* kw = (const float*)layer->self_k_norm_w;
                    const float* kh = qkv_f32 + qd + g * HD;
                    const float* vh = qkv_f32 + qd + kvd + g * HD;
                    float kv[P];
                    float ss_k = 0.0f;
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        const float v = ld_global_f32(kh + p * 32 + lane);
                        kv[p] = v;
                        ss_k = fma_rn(v, v, ss_k);
                    }
                    const float inv_k = div_rn(1.0f, sqrtf_rn(div_rn(warp_sum(ss_k), (float)HD) + eps));
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        kv[p] = kv[p] * (inv_k * ld_global_nc_f32(kw + p * 32 + lane));
                    }
                    u16 k_bits[P], v_bits[P];
#pragma unroll
                    for (int p = 0; p < HALF_P; ++p) {
                        const int idx = p * 32 + lane;
                        const float a = kv[p];
                        const float b = kv[p + HALF_P];
                        const float c = ld_global_nc_f32(cs + idx);
                        const float s = ld_global_nc_f32(cs + HALF + idx);
                        k_bits[p] = f32_to_f16_bits(a * c - b * s);
                        k_bits[p + HALF_P] = f32_to_f16_bits(b * c + a * s);
                    }
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        v_bits[p] = f32_to_f16_bits(ld_global_f32(vh + p * 32 + lane));
                    }
                    if (h == g * group) {
                        const u64 cur_off = (u64)pos * (u64)HD;
#pragma unroll
                        for (int p = 0; p < P; ++p) {
                            kh_base[cur_off + p * 32 + lane] = k_bits[p];
                            vh_base[cur_off + p * 32 + lane] = v_bits[p];
                        }
                    }
                    float dot = 0.0f;
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        dot = fma_rn(q[p], f16_bits_to_f32(k_bits[p]), dot);
                        o[p] = f16_bits_to_f32(v_bits[p]);
                    }
                    m_i = warp_sum(dot);
                    l_i = 1.0f;
                }

                for (int s = wid; s < pos; s += 16) {
                    const u64 off = (u64)s * (u64)HD;
                    float dot = 0.0f;
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        dot = fma_rn(q[p], f16_bits_to_f32(kh_base[off + p * 32 + lane]), dot);
                    }
                    const float sc = warp_sum(dot);
                    if (l_i == 0.0f) {
                        m_i = sc; l_i = 1.0f;
#pragma unroll
                        for (int p = 0; p < P; ++p) o[p] = f16_bits_to_f32(vh_base[off + p * 32 + lane]);
                    } else {
                        const float next = fmaxf_fast(m_i, sc);
                        const float fa = exp2f_fast(m_i - next);
                        const float fw = exp2f_fast(sc - next);
                        l_i = fma_rn(l_i, fa, fw);
#pragma unroll
                        for (int p = 0; p < P; ++p) {
                            o[p] = fma_rn(o[p], fa, fw * f16_bits_to_f32(vh_base[off + p * 32 + lane]));
                        }
                        m_i = next;
                    }
                }
                if (lane == 0) { sm_m[wid] = m_i; sm_l[wid] = l_i; }
#pragma unroll
                for (int p = 0; p < P; ++p) sm_o[wid * HD + p * 32 + lane] = o[p];
                syncthreads();
                if (wid == 0) {
                    float fm = 0.0f, fl = 0.0f, fo[P];
#pragma unroll
                    for (int p = 0; p < P; ++p) fo[p] = 0.0f;
#pragma unroll
                    for (int w = 0; w < 16; ++w) {
                        const float lw = sm_l[w];
                        if (lw > 0.0f) {
                            const float mw = sm_m[w];
                            if (fl == 0.0f) {
                                fm = mw; fl = lw;
#pragma unroll
                                for (int p = 0; p < P; ++p) fo[p] = sm_o[w * HD + p * 32 + lane];
                            } else {
                                const float mn = fmaxf_fast(fm, mw);
                                const float fa = exp2f_fast(fm - mn);
                                const float fb = exp2f_fast(mw - mn);
                                fl = fma_rn(fl, fa, lw * fb);
#pragma unroll
                                for (int p = 0; p < P; ++p) fo[p] = fma_rn(fo[p], fa, sm_o[w * HD + p * 32 + lane] * fb);
                                fm = mn;
                            }
                        }
                    }
                    const float inv_l = (fl > 0.0f) ? div_rn(1.0f, fl) : 0.0f;
#pragma unroll
                    for (int p = 0; p < P; ++p) fo[p] *= inv_l;
                    c2_dec_store_head<HD>(att_f32, x_q8, x_qs, h, lane, fo, sout_qg);
                }
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            if (sout_qg == 7) {
                c2_dec_quant_f32(att_f32, x_q8, x_qs, qd, 7, lane, row0, total_warps);
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            }

            // 1e. Stage self-attn output to SMEM + self_out GEMV (+ residual into x_f32)
            c2_dec_stage_gmem_to_smem(att_f32, x_q8, x_qs, sm_norm, sm_xq, sm_xs, qd, sout_qg, tid);
            if (sout_qg != 0 && layer->self_out.n <= (G << 3)) {
                c2_dec_gemv_smem_split2_striped(&layer->self_out, sm_xq, sm_xs, x_f32, true, sm_pair, bid, wid, lane, G);
            } else if (sout_qg != 0) {
                c2_dec_gemv_q8_smem_hw16(&layer->self_out, sm_xq, sm_xs, x_f32, true, bid, tid, G);
            } else {
                c2_dec_gemv_smem(&layer->self_out, sm_norm, sm_xq, sm_xs, x_f32, true, lane, row0, total_warps);
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            // 2a+2b. In-CTA norm_cross -> SMEM -> cross_q GEMV -> qkv_f32[0..qd]
            c2_dec_rmsnorm_smem(
                x_f32, (const float*)layer->norm_cross_w, sm_norm, sm_xq, sm_xs,
                d, eps, cq_qg, tid, wid, lane, sm16);
            if (cq_qg != 0 && layer->cross_q.n <= (G << 2) && layer->cross_q.k >= 512) {
                c2_dec_gemv_smem_split4_striped(&layer->cross_q, sm_xq, sm_xs, qkv_f32, false, sm_pair, bid, wid, lane, G);
            } else if (cq_qg != 0 && layer->cross_q.n <= (G << 3)) {
                c2_dec_gemv_smem_split2_striped(&layer->cross_q, sm_xq, sm_xs, qkv_f32, false, sm_pair, bid, wid, lane, G);
            } else if (cq_qg != 0) {
                c2_dec_gemv_q8_smem_hw16(&layer->cross_q, sm_xq, sm_xs, qkv_f32, false, bid, tid, G);
            } else {
                c2_dec_gemv_smem(&layer->cross_q, sm_norm, sm_xq, sm_xs, qkv_f32, false, lane, row0, total_warps);
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            // 2c. Fused Cross Q-RMSNorm + Unified Cross-Attention (1-CTA short / 128-CTA split-K long)
            {
                const u64 bar_st = c2_dec_cross_attn<HD>(
                    cross_kv_f16, qkv_f32, (const float*)layer->cross_q_norm_w,
                    cross_partial, att_f32, x_q8, x_qs,
                    l, frames, heads, cross_splits, cout_qg, eps, attn_scale_log2,
                    bid, wid, lane, G, sm_m, sm_l, sm_o, bars, c2_pack_bar(bar0, bar1, bar_slot));
                c2_unpack_bar(bar_st, bar0, bar1, bar_slot);
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            if (cout_qg == 7) {
                c2_dec_quant_f32(att_f32, x_q8, x_qs, qd, 7, lane, row0, total_warps);
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            }

            // 2d. Stage cross-attn output to SMEM + cross_out GEMV (+ residual into x_f32)
            c2_dec_stage_gmem_to_smem(att_f32, x_q8, x_qs, sm_norm, sm_xq, sm_xs, qd, cout_qg, tid);
            if (cout_qg != 0 && layer->cross_out.n <= (G << 3)) {
                c2_dec_gemv_smem_split2_striped(&layer->cross_out, sm_xq, sm_xs, x_f32, true, sm_pair, bid, wid, lane, G);
            } else if (cout_qg != 0) {
                c2_dec_gemv_q8_smem_hw16(&layer->cross_out, sm_xq, sm_xs, x_f32, true, bid, tid, G);
            } else {
                c2_dec_gemv_smem(&layer->cross_out, sm_norm, sm_xq, sm_xs, x_f32, true, lane, row0, total_warps);
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            // 3a+3b. In-CTA norm_ff -> SMEM -> Fused ff_gate_up + SwiGLU -> ffn_f32
            c2_dec_rmsnorm_smem(
                x_f32, (const float*)layer->norm_ff_w, sm_norm, sm_xq, sm_xs,
                d, eps, gu_qg, tid, wid, lane, sm16);
            if (gu_qg != 0) {
                c2_dec_gate_up_swiglu_q8_hw16(&layer->ff_gate_up, sm_xq, sm_xs, ffn_f32, ffn, bid, tid, G);
            } else {
                c2_dec_gate_up_swiglu_smem(&layer->ff_gate_up, sm_norm, sm_xq, sm_xs, ffn_f32, ffn, lane, row0, total_warps);
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            // 3c. In-CTA ffn_f32 -> Q8_0 SMEM quant + dp4a ff_down GEMV (+ residual, zero extra barrier!)
            if (down_qg == 5 && ffn <= 8192) {
                i8* sm_ff_q = (i8*)sm_norm;
                c2_dec_quant_f32_to_smem(ffn_f32, sm_ff_q, sm_xs, ffn, tid);
                if (layer->ff_down.n <= (G << 3)) {
                    c2_dec_gemv_smem_split2_striped(&layer->ff_down, sm_ff_q, sm_xs, x_f32, true, sm_pair, bid, wid, lane, G);
                } else {
                    c2_dec_gemv_q8_smem_hw16(&layer->ff_down, sm_ff_q, sm_xs, x_f32, true, bid, tid, G);
                }
            } else if ((layer->ff_down.flags & C2_MAT_INT8) && layer->ff_down.n <= (total_warps >> 1)) {
                c2_dec_gemv_f32in_split2(&layer->ff_down, ffn_f32, x_f32, true, sm_pair, bid, wid, lane, G);
            } else {
                c2_dec_gemv_f32in(&layer->ff_down, ffn_f32, x_f32, true, lane, row0, total_warps);
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
        }
        skip_layers = false;

        // Still prefilling prompt tokens 0..prompt_len-2: embed next prompt token & skip lm_head!
        if (pos + 1 < prompt_len) {
            if (bid == 0) {
                const int next_pos = pos + 1;
                const u32 next_tok = args->prompt[next_pos];
                if (tid == 0) {
                    state_ctrl[1] = (u32)next_pos;
                    state_ctrl[2] = next_tok;
                }
                c2_dec_embed_row(&args->embed, (u64)next_tok, x_f32, d, tid);
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            continue;
        }

        // In-CTA Final RMSNorm -> SMEM -> Fused tied LM head + CTA argmax!
        c2_dec_rmsnorm_smem(
            x_f32, (const float*)args->final_norm_w, sm_norm, sm_xq, sm_xs,
            d, eps, emb_gs, tid, wid, lane, sm16);

        if (emb_is_i8) {
            const u8* w_base = (const u8*)args->embed.w_ptr;
            const u16* w_scales = (const u16*)args->embed.s_ptr;
            const int groups = d >> emb_gs;
            const int hwid = tid >> 4;
            const int hlane = tid & 15;
            const u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
            const int total_hw = G << 5;
            const int stride2 = total_hw << 1;
            float w_bv = NEG_INF;
            u32 w_bi = 0xFFFFFFFFu;
            int row = hwid * G + bid;
            for (; row + total_hw < vocab; row += stride2) {
                const int r1 = row + total_hw;
                const u8* w0 = w_base + (u64)row * (u64)d;
                const u8* w1 = w_base + (u64)r1 * (u64)d;
                const u16* s0 = w_scales + (u64)row * (u64)groups;
                const u16* s1 = w_scales + (u64)r1 * (u64)groups;
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int col = hlane << 4; col < d; col += 256) {
                    const u32x4 xv = *(const u32x4*)(sm_xq + col);
                    const int g = col >> emb_gs;
                    const float sx = sm_xs[g];
                    const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                    const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                    const float sc0 = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
                    const float sc1 = f16_bits_to_f32(ld_global_nc_u16(s1 + g));
                    i32 d0 = dp4a_s32(wv0.x, xv.x, 0);
                    d0 = dp4a_s32(wv0.y, xv.y, d0);
                    d0 = dp4a_s32(wv0.z, xv.z, d0);
                    d0 = dp4a_s32(wv0.w, xv.w, d0);
                    acc0 = fma_rn((float)d0, sc0 * sx, acc0);
                    i32 d1 = dp4a_s32(wv1.x, xv.x, 0);
                    d1 = dp4a_s32(wv1.y, xv.y, d1);
                    d1 = dp4a_s32(wv1.z, xv.z, d1);
                    d1 = dp4a_s32(wv1.w, xv.w, d1);
                    acc1 = fma_rn((float)d1, sc1 * sx, acc1);
                }
                const float v0 = warp_sum_16(acc0, hmask);
                const float v1 = warp_sum_16(acc1, hmask);
                if (hlane == 0) {
                    if (tdt_better(v0, (u32)row, w_bv, w_bi)) { w_bv = v0; w_bi = (u32)row; }
                    if (tdt_better(v1, (u32)r1, w_bv, w_bi)) { w_bv = v1; w_bi = (u32)r1; }
                }
            }
            for (; row < vocab; row += total_hw) {
                const u8* w0 = w_base + (u64)row * (u64)d;
                const u16* s0 = w_scales + (u64)row * (u64)groups;
                float acc0 = 0.0f;
                for (int col = hlane << 4; col < d; col += 256) {
                    const u32x4 xv = *(const u32x4*)(sm_xq + col);
                    const int g = col >> emb_gs;
                    const float sx = sm_xs[g];
                    const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                    const float sc0 = f16_bits_to_f32(ld_global_nc_u16(s0 + g));
                    i32 d0 = dp4a_s32(wv0.x, xv.x, 0);
                    d0 = dp4a_s32(wv0.y, xv.y, d0);
                    d0 = dp4a_s32(wv0.z, xv.z, d0);
                    d0 = dp4a_s32(wv0.w, xv.w, d0);
                    acc0 = fma_rn((float)d0, sc0 * sx, acc0);
                }
                const float v0 = warp_sum_16(acc0, hmask);
                if (hlane == 0 && tdt_better(v0, (u32)row, w_bv, w_bi)) { w_bv = v0; w_bi = (u32)row; }
            }
            if (hlane == 0) sm_best[hwid] = {w_bv, w_bi};
            syncthreads();
            if (wid == 0) {
                float bv = sm_best[lane].val;
                u32 bi = sm_best[lane].id;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov; u32 oi;
                    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(ov) : "f"(bv), "r"(off));
                    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(oi) : "r"(bi), "r"(off));
                    if (tdt_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) partials[bid] = {bv, bi};
            }
        } else {
            float w_bv = NEG_INF;
            u32 w_bi = 0xFFFFFFFFu;
            const int stride2 = total_warps << 1;
            const u16* w_base = (const u16*)args->embed.w_ptr;
            int row = row0;
            for (; row + total_warps < vocab; row += stride2) {
                const int r1 = row + total_warps;
                const u16* w0 = w_base + (u64)row * (u64)d;
                const u16* w1 = w_base + (u64)r1 * (u64)d;
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int col = lane << 3; col < d; col += 256) {
                    const f32x4 x0 = *(const f32x4*)(sm_norm + col);
                    const f32x4 x1 = *(const f32x4*)(sm_norm + col + 4);
                    const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                    const u32x4 wv1 = ld_global_nc_u32x4(w1 + col);
                    acc0 = tdt_dot_f16x8_f32(wv0, x0, x1, acc0);
                    acc1 = tdt_dot_f16x8_f32(wv1, x0, x1, acc1);
                }
                const float v0 = warp_sum(acc0);
                const float v1 = warp_sum(acc1);
                if (lane == 0) {
                    if (tdt_better(v0, (u32)row, w_bv, w_bi)) { w_bv = v0; w_bi = (u32)row; }
                    if (tdt_better(v1, (u32)r1, w_bv, w_bi)) { w_bv = v1; w_bi = (u32)r1; }
                }
            }
            for (; row < vocab; row += total_warps) {
                const u16* w0 = w_base + (u64)row * (u64)d;
                float acc0 = 0.0f;
                for (int col = lane << 3; col < d; col += 256) {
                    const f32x4 x0 = *(const f32x4*)(sm_norm + col);
                    const f32x4 x1 = *(const f32x4*)(sm_norm + col + 4);
                    const u32x4 wv0 = ld_global_nc_u32x4(w0 + col);
                    acc0 = tdt_dot_f16x8_f32(wv0, x0, x1, acc0);
                }
                const float v0 = warp_sum(acc0);
                if (lane == 0 && tdt_better(v0, (u32)row, w_bv, w_bi)) { w_bv = v0; w_bi = (u32)row; }
            }
            if (lane == 0) sm_best[wid] = {w_bv, w_bi};
            syncthreads();
            if (tid == 0) {
                C2BestRec b = sm_best[0];
#pragma unroll
                for (int w = 1; w < 16; ++w) {
                    if (tdt_better(sm_best[w].val, sm_best[w].id, b.val, b.id)) b = sm_best[w];
                }
                partials[bid] = b;
            }
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        // CTA 0 reduces partials[0..G], updates control state, and embeds next token into x_f32!
        if (bid == 0) {
            float bv = NEG_INF;
            u32 bi = 0xFFFFFFFFu;
            for (int g = tid; g < G; g += 512) {
                const float v = ld_global_f32(&partials[g].val);
                const u32 id = ld_global_u32(&partials[g].id);
                if (tdt_better(v, id, bv, bi)) { bv = v; bi = id; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov; u32 oi;
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(ov) : "f"(bv), "r"(off));
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(oi) : "r"(bi), "r"(off));
                if (tdt_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) sm_best[wid] = {bv, bi};
            syncthreads();
            if (tid == 0) {
                C2BestRec best = sm_best[0];
#pragma unroll
                for (int w = 1; w < 16; ++w) {
                    if (tdt_better(sm_best[w].val, sm_best[w].id, best.val, best.id)) best = sm_best[w];
                }
                const int next_tok = (best.id == 0xFFFFFFFFu) ? eos : (int)best.id;
                const int next_pos = pos + 1;
                u32 count = state_ctrl[3];
                if (next_tok == eos || next_pos >= max_length || (int)count >= max_out) {
                    state_ctrl[0] = 1u;
                    out_buf[0] = count;
                } else {
                    out_buf[1 + count] = (u32)next_tok;
                    count += 1u;
                    state_ctrl[3] = count;
                    if (next_pos + 1 >= max_length || (int)count >= max_out) {
                        state_ctrl[0] = 1u;
                        out_buf[0] = count;
                    } else {
                        state_ctrl[1] = (u32)next_pos;
                        state_ctrl[2] = (u32)next_tok;
                    }
                }
            }
            syncthreads();
            if (state_ctrl[0] == 0u) {
                c2_dec_embed_row(&args->embed, (u64)state_ctrl[2], x_f32, d, tid);
            }
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
    }
}

extern "C" __global__ __attribute__((launch_bounds(512, 1))) void cohere2_dec_megakernel_hd128(const C2DecArgs* args) {
    c2_dec_megakernel_impl<128>(args);
}

extern "C" __global__ __attribute__((launch_bounds(512, 1))) void cohere2_dec_megakernel_hd64(const C2DecArgs* args) {
    c2_dec_megakernel_impl<64>(args);
}

// ============================================================================
// Canary greedy decoder megakernel (reuses C2MatDesc, c2_dec_gemv_smem,
// c2_dec_gemv_f32in, c2_dec_store_head<128>, block_sum_512, tdt_grid_sync)
// ============================================================================
struct CanaryDecLayerDesc {
    u64 norm_self_w, norm_self_b;
    u64 norm_cross_w, norm_cross_b;
    u64 norm_mlp_w, norm_mlp_b;
    C2MatDesc self_qkv, self_out, cross_q, cross_out, fc1, fc2;
};

struct CanaryDecArgs {
    u64 layers_ptr;
    u64 embed_norm_w, embed_norm_b;
    u64 final_norm_w, final_norm_b;
    u64 pos_enc;
    u64 cross_kv_f16;
    u64 k_cache_f16, v_cache_f16;
    u64 x_f32, norm_f32, qkv_f32, att_f32, ffn_f32;
    u64 cross_partial;
    u64 x_q8, x_qs;
    u64 partials, state_ctrl, bars, out_buf;
    C2MatDesc embed, head;
    u32 prompt[32];
    float eps;
    i32 n_layers, d, heads, ffn, vocab, frames, prompt_len, max_length, eos, max_out, _pad;
};

__device__ __forceinline__ void c2_dec_layernorm_smem(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* sm_norm,
    i8* sm_xq,
    float* sm_xs,
    int d, float eps, int q_gshift,
    int tid, int wid, int lane, float* sm16)
{
    const int d4 = d >> 2;
    const f32x4* w4 = (const f32x4*)w;
    const f32x4* b4 = (const f32x4*)b;
    f32x4 reg[2];
    float sum = 0.0f;
    int it = 0;
    for (int idx = tid; idx < d4; idx += 512, ++it) {
        const f32x4 v = ld_global_f32x4(x + (idx << 2));
        if (it < 2) reg[it] = v;
        sum += (v.x + v.y) + (v.z + v.w);
    }
    const float mean = div_rn(block_sum_512(sum, tid, sm16), (float)d);
    float var = 0.0f;
    it = 0;
    for (int idx = tid; idx < d4; idx += 512, ++it) {
        const f32x4 v = (it < 2) ? reg[it] : ld_global_f32x4(x + (idx << 2));
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
    }
    const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_512(var, tid, sm16), (float)d) + eps));
    if (q_gshift == 5) {
        const int groups = d >> 5;
        for (int g = wid; g < groups; g += 16) {
            const int col = (g << 5) + lane;
            const float y = (ld_global_f32(x + col) - mean) * inv * ld_global_nc_f32(w + col) + ld_global_nc_f32(b + col);
            const float peak = warp_max((y == y) ? fabsf_fast(y) : 0.0f);
            const float sc = (peak > 0.0f) ? div_rn(peak, 127.0f) : 1.0f;
            const bool use_inv = (sc > 1.0e-35f && sc < 3.4028234e38f);
            const float inv_s = use_inv ? div_rn(1.0f, sc) : 1.0f;
            sm_xq[col] = quant_scalar(y, sc, inv_s, use_inv);
            if (lane == 0) sm_xs[g] = sc;
        }
    } else {
        it = 0;
        for (int idx = tid; idx < d4; idx += 512, ++it) {
            const int col = idx << 2;
            const f32x4 v = (it < 2) ? reg[it] : ld_global_f32x4(x + col);
            const f32x4 wv = ld_global_nc_f32x4(w4 + idx);
            const f32x4 bv = ld_global_nc_f32x4(b4 + idx);
            *(f32x4*)(sm_norm + col) = {
                (v.x - mean) * inv * wv.x + bv.x,
                (v.y - mean) * inv * wv.y + bv.y,
                (v.z - mean) * inv * wv.z + bv.z,
                (v.w - mean) * inv * wv.w + bv.w
            };
        }
    }
    syncthreads();
}

// 2-warp split-K F16 GEMV (keeps all 16 warps/CTA busy when n == 1024 on 128 SMs).
__device__ __noinline__ void canary_gemv_f16_split2_ptr(
    const C2MatDesc* mat,
    const float* __restrict__ x_src,
    bool x_in_smem,
    float* __restrict__ y,
    bool add_residual,
    float* sm_pair,
    int bid, int wid, int lane, int G)
{
    const int n = mat->n;
    const int k = mat->k;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u16* w_base = (const u16*)mat->w_ptr;
    const int pair = wid >> 1;
    const int half = wid & 1;
    const int row_stride = G << 3;
    for (int row = (bid << 3) + pair; row < n; row += row_stride) {
        const u16* w0 = w_base + (u64)row * (u64)k;
        float acc = 0.0f;
        for (int col = (lane << 3) + (half << 8); col < k; col += 512) {
            const f32x4 x0 = x_in_smem ? *(const f32x4*)(x_src + col) : ld_global_f32x4(x_src + col);
            const f32x4 x1 = x_in_smem ? *(const f32x4*)(x_src + col + 4) : ld_global_f32x4(x_src + col + 4);
            acc = tdt_dot_f16x8_f32(ld_global_nc_u32x4(w0 + col), x0, x1, acc);
        }
        const float v = warp_sum(acc);
        if (half == 1 && lane == 0) sm_pair[pair] = v;
        syncthreads();
        if (half == 0 && lane == 0) {
            const float tot = v + sm_pair[pair] + (has_bias ? ld_global_nc_f32(bias + row) : 0.0f);
            y[row] = add_residual ? (ld_global_f32(y + row) + tot) : tot;
        }
        syncthreads();
    }
}

// Batched F16 GEMV for prompt prefill: reads each weight vector ONCE for all `np <= 9` tokens.
template <int MAXP>
__device__ __noinline__ void canary_gemv_batch_f16(
    const C2MatDesc* mat,
    const float* __restrict__ x_batch,
    float* __restrict__ y_batch,
    int np, bool add_residual, bool relu,
    int lane, int row0, int total_warps)
{
    const int n = mat->n;
    const int k = mat->k;
    const bool has_bias = (mat->flags & C2_MAT_BIAS) != 0;
    const float* bias = (const float*)mat->bias_ptr;
    const u16* w_base = (const u16*)mat->w_ptr;
    for (int row = row0; row < n; row += total_warps) {
        const u16* w0 = w_base + (u64)row * (u64)k;
        float acc[MAXP];
#pragma unroll
        for (int t = 0; t < MAXP; ++t) acc[t] = 0.0f;
        for (int col = lane << 3; col < k; col += 256) {
            const u32x4 wv = ld_global_nc_u32x4(w0 + col);
            float a0, a1, a2, a3, a4, a5, a6, a7;
            wd_unpack_f16x2(wv.x, a0, a1); wd_unpack_f16x2(wv.y, a2, a3);
            wd_unpack_f16x2(wv.z, a4, a5); wd_unpack_f16x2(wv.w, a6, a7);
#pragma unroll
            for (int t = 0; t < MAXP; ++t) {
                if (t < np) {
                    const float* x = x_batch + (u64)t * (u64)k + (u64)col;
                    const f32x4 x0 = ld_global_f32x4(x);
                    const f32x4 x1 = ld_global_f32x4(x + 4);
                    acc[t] = fma_rn(a0, x0.x, acc[t]);
                    acc[t] = fma_rn(a1, x0.y, acc[t]);
                    acc[t] = fma_rn(a2, x0.z, acc[t]);
                    acc[t] = fma_rn(a3, x0.w, acc[t]);
                    acc[t] = fma_rn(a4, x1.x, acc[t]);
                    acc[t] = fma_rn(a5, x1.y, acc[t]);
                    acc[t] = fma_rn(a6, x1.z, acc[t]);
                    acc[t] = fma_rn(a7, x1.w, acc[t]);
                }
            }
        }
        const float b0 = (lane == 0 && has_bias) ? ld_global_nc_f32(bias + row) : 0.0f;
#pragma unroll
        for (int t = 0; t < MAXP; ++t) {
            if (t < np) {
                const float v = warp_sum(acc[t]);
                if (lane == 0) {
                    float* dst = y_batch + (u64)t * (u64)n + (u64)row;
                    float r = add_residual ? (ld_global_f32(dst) + v + b0) : (v + b0);
                    if (relu) r = fmaxf_fast(r, 0.0f);
                    *dst = r;
                }
            }
        }
    }
}

__device__ __forceinline__ void canary_ln_batch_to_gmem(
    const float* __restrict__ x_batch,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y_batch,
    int np, int d, float eps,
    int bid, int tid, float* sm16)
{
    const int d4 = d >> 2;
    const f32x4* w4 = (const f32x4*)w;
    const f32x4* b4 = (const f32x4*)b;
    if (bid < np) {
        const float* x = x_batch + (u64)bid * (u64)d;
        float* y = y_batch + (u64)bid * (u64)d;
        float sum = 0.0f;
        for (int idx = tid; idx < d4; idx += 512) {
            const f32x4 v = ld_global_f32x4(x + (idx << 2));
            sum += (v.x + v.y) + (v.z + v.w);
        }
        const float mean = div_rn(block_sum_512(sum, tid, sm16), (float)d);
        float var = 0.0f;
        for (int idx = tid; idx < d4; idx += 512) {
            const f32x4 v = ld_global_f32x4(x + (idx << 2));
            const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
            var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        }
        const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_512(var, tid, sm16), (float)d) + eps));
        for (int idx = tid; idx < d4; idx += 512) {
            const int col = idx << 2;
            const f32x4 v = ld_global_f32x4(x + col);
            const f32x4 wv = ld_global_nc_f32x4(w4 + idx);
            const f32x4 bv = ld_global_nc_f32x4(b4 + idx);
            *(f32x4*)(y + col) = {
                (v.x - mean) * inv * wv.x + bv.x,
                (v.y - mean) * inv * wv.y + bv.y,
                (v.z - mean) * inv * wv.z + bv.z,
                (v.w - mean) * inv * wv.w + bv.w
            };
        }
    }
}

__device__ __forceinline__ void canary_cross_attn_splitk(
    const u16* __restrict__ cross_kv_f16,
    const float* __restrict__ qkv_f32,
    float* __restrict__ partial,
    int l, int frames, int d, int heads, int splits, float scale_log2,
    int bid, int wid, int lane, float* sm_m, float* sm_l, float* sm_o)
{
    constexpr int HD = 128;
    constexpr int P = 4;
    const int total_jobs = heads * splits;
    if (bid < total_jobs) {
        const int h = bid / splits;
        const int sp = bid - h * splits;
        const float* qh = qkv_f32 + h * HD;
        const f32x4 q4 = ld_global_f32x4(qh + (lane << 2));
        const float q0 = q4.x * scale_log2, q1 = q4.y * scale_log2;
        const float q2 = q4.z * scale_log2, q3 = q4.w * scale_log2;
        const int f0 = (int)(((u64)sp * (u64)frames) / (u64)splits);
        const int f1 = (int)(((u64)(sp + 1) * (u64)frames) / (u64)splits);
        const u16* ckv_l = cross_kv_f16 + (u64)l * (u64)frames * (u64)(2 * d) + h * HD;
        const u64 stride = (u64)(2 * d);
        float m_i = 0.0f, l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int f = f0 + wid; f < f1; f += 16) {
            const u16* kr = ckv_l + (u64)f * stride;
            const u16* vr = kr + d;
            const u32x2 kv = *(const u32x2*)(kr + (lane << 2));
            const u32x2 vv = *(const u32x2*)(vr + (lane << 2));
            float k0, k1, k2, k3, v0, v1, v2, v3;
            wd_unpack_f16x2(kv.x, k0, k1);
            wd_unpack_f16x2(kv.y, k2, k3);
            const float sc = warp_sum(fma_rn(q0, k0, fma_rn(q1, k1, fma_rn(q2, k2, q3 * k3))));
            wd_unpack_f16x2(vv.x, v0, v1);
            wd_unpack_f16x2(vv.y, v2, v3);
            float a, w;
            if (l_i == 0.0f) { m_i = sc; l_i = 1.0f; a = 0.0f; w = 1.0f; }
            else {
                const float mn = fmaxf_fast(m_i, sc);
                a = exp2f_fast(m_i - mn);
                w = exp2f_fast(sc - mn);
                l_i = fma_rn(l_i, a, w);
                m_i = mn;
            }
            o0 = fma_rn(o0, a, w * v0);
            o1 = fma_rn(o1, a, w * v1);
            o2 = fma_rn(o2, a, w * v2);
            o3 = fma_rn(o3, a, w * v3);
        }
        if (lane == 0) { sm_m[wid] = m_i; sm_l[wid] = l_i; }
        *(f32x4*)(sm_o + wid * HD + (lane << 2)) = {o0, o1, o2, o3};
        syncthreads();
        if (wid == 0) {
            float fm = 0.0f, fl = 0.0f, fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
            for (int w = 0; w < 16; ++w) {
                const float wl = sm_l[w];
                if (wl > 0.0f) {
                    const float wm = sm_m[w];
                    const f32x4 wo = *(const f32x4*)(sm_o + w * HD + (lane << 2));
                    if (fl == 0.0f) {
                        fm = wm; fl = wl;
                        fo0 = wo.x; fo1 = wo.y; fo2 = wo.z; fo3 = wo.w;
                    } else {
                        const float mn = fmaxf_fast(fm, wm);
                        const float fa = exp2f_fast(fm - mn), fb = exp2f_fast(wm - mn);
                        fl = fma_rn(fl, fa, wl * fb);
                        fm = mn;
                        fo0 = fma_rn(fo0, fa, wo.x * fb);
                        fo1 = fma_rn(fo1, fa, wo.y * fb);
                        fo2 = fma_rn(fo2, fa, wo.z * fb);
                        fo3 = fma_rn(fo3, fa, wo.w * fb);
                    }
                }
            }
            // Partial record layout per (h, sp): [m, l, pad0, pad1, o[128]] = 132 floats
            float* dst = partial + ((u64)h * (u64)splits + (u64)sp) * 132u;
            if (lane == 0) { dst[0] = fm; dst[1] = fl; }
            *(f32x4*)(dst + 4 + (lane << 2)) = {fo0, fo1, fo2, fo3};
        }
    }
    (void)P;
}

extern "C" __global__ void canary_dec_megakernel(const CanaryDecArgs* args) {
    constexpr int HD = 128;
    constexpr int P = 4;
    constexpr int MAXP = 9;
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = bid_x();
    const int G = nctaid_x();
    const int total_warps = G << 4;
    const int row0 = (bid << 4) + wid;

    const int n_layers = args->n_layers;
    const int d = args->d;
    const int heads = args->heads;
    const int ffn = args->ffn;
    const int vocab = args->vocab;
    const int frames = args->frames;
    const int prompt_len = args->prompt_len;
    const int max_length = args->max_length;
    const int eos = args->eos;
    const int max_out = args->max_out;
    const float eps = args->eps;
    const float scale_log2 = div_rn(1.4426950408889634f, sqrtf_rn((float)HD));
    const float NEG_INF = bits_to_f32(0xFF800000u);

    const CanaryDecLayerDesc* layers = (const CanaryDecLayerDesc*)args->layers_ptr;
    const float* pos_enc = (const float*)args->pos_enc;
    const u16* cross_kv_f16 = (const u16*)args->cross_kv_f16;
    u16* k_cache = (u16*)args->k_cache_f16;
    u16* v_cache = (u16*)args->v_cache_f16;
    float* x_f32 = (float*)args->x_f32;
    float* norm_f32 = (float*)args->norm_f32;
    float* qkv_f32 = (float*)args->qkv_f32;
    float* att_f32 = (float*)args->att_f32;
    float* ffn_f32 = (float*)args->ffn_f32;
    float* cross_partial = (float*)args->cross_partial;
    i8* x_q8 = (i8*)args->x_q8;
    float* x_qs = (float*)args->x_qs;
    C2BestRec* partials = (C2BestRec*)args->partials;
    u32* state_ctrl = (u32*)args->state_ctrl;
    u32* bars = (u32*)args->bars;
    u32* out_buf = (u32*)args->out_buf;

    alignas(16) __shared__ float sm_norm[2048];
    alignas(16) __shared__ i8 sm_xq[2048];
    alignas(16) __shared__ float sm_xs[256];
    __shared__ float sm16[16];
    __shared__ float sm_pair[8];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_o[16 * HD];
    __shared__ C2BestRec sm_best[16];

    u32 bar0 = 0u, bar1 = 0u;
    int bar_slot = 0;

    // Cross-attention split factor: fill up to 128 CTAs across heads.
    int cross_splits = G / heads;
    if (cross_splits > 16) cross_splits = 16;
    if (cross_splits < 1) cross_splits = 1;
    if (frames < 64 && cross_splits > 4) cross_splits = 4;

    bool can_batch = (prompt_len >= 2 && prompt_len <= MAXP && ((args->embed.flags & C2_MAT_INT8) == 0));
    if (can_batch) {
        for (int l = 0; l < n_layers; ++l) {
            const CanaryDecLayerDesc* ld = layers + l;
            if ((ld->self_qkv.flags | ld->self_out.flags | ld->cross_q.flags
                | ld->cross_out.flags | ld->fc1.flags | ld->fc2.flags) & C2_MAT_INT8) {
                can_batch = false;
                break;
            }
        }
    }

    if (bid == 0 && tid == 0) {
        state_ctrl[0] = (prompt_len <= 0 || prompt_len > 32 || prompt_len > max_length) ? 1u : 0u;
        state_ctrl[1] = 0u;
        state_ctrl[2] = (prompt_len > 0) ? args->prompt[0] : 0u;
        state_ctrl[3] = 0u;
        out_buf[0] = 0u;
    }
    if (prompt_len > 0 && prompt_len <= 32 && prompt_len <= max_length) {
        if (can_batch) {
            for (int t = bid; t < prompt_len; t += G) {
                float* xr = x_f32 + (u64)t * (u64)d;
                c2_dec_embed_row(&args->embed, (u64)args->prompt[t], xr, d, tid);
                const float* pr = pos_enc + (u64)t * (u64)d;
                for (int c = tid; c < d; c += 512) xr[c] += ld_global_nc_f32(pr + c);
            }
        } else if (bid == 0) {
            c2_dec_embed_row(&args->embed, (u64)args->prompt[0], x_f32, d, tid);
            for (int c = tid; c < d; c += 512) x_f32[c] += ld_global_nc_f32(pos_enc + c);
        }
    }
    tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

    // Batched F16 prompt prefill: reads each weight matrix ONCE for all prompt tokens.
    if (can_batch && ld_global_u32(state_ctrl + 0) == 0u) {
        canary_ln_batch_to_gmem(
            x_f32, (const float*)args->embed_norm_w, (const float*)args->embed_norm_b,
            x_f32, prompt_len, d, eps, bid, tid, sm16);
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        for (int l = 0; l < n_layers; ++l) {
            const CanaryDecLayerDesc* layer = layers + l;
            canary_ln_batch_to_gmem(
                x_f32, (const float*)layer->norm_self_w, (const float*)layer->norm_self_b,
                norm_f32, prompt_len, d, eps, bid, tid, sm16);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            canary_gemv_batch_f16<MAXP>(&layer->self_qkv, norm_f32, qkv_f32, prompt_len, false, false, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            if (bid < heads) {
                const int h = bid;
                const u64 head_base = ((u64)l * (u64)heads + (u64)h) * (u64)max_length * (u64)HD;
                u16* kh_base = k_cache + head_base;
                u16* vh_base = v_cache + head_base;
                const int stride = 3 * d;
                if (wid < prompt_len) {
                    const float* kh = qkv_f32 + (u64)wid * stride + d + h * HD;
                    const float* vh = kh + d;
                    const u64 off = (u64)wid * HD;
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        kh_base[off + p * 32 + lane] = f32_to_f16_bits(ld_global_f32(kh + p * 32 + lane));
                        vh_base[off + p * 32 + lane] = f32_to_f16_bits(ld_global_f32(vh + p * 32 + lane));
                    }
                }
                syncthreads();
                if (wid < prompt_len) {
                    const int t = wid;
                    const float* qh = qkv_f32 + (u64)t * stride + h * HD;
                    float q[P], o[P];
#pragma unroll
                    for (int p = 0; p < P; ++p) { q[p] = ld_global_f32(qh + p * 32 + lane) * scale_log2; o[p] = 0.0f; }
                    float m_i = 0.0f, l_i = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        const u64 off = (u64)s * HD;
                        float dot = 0.0f;
#pragma unroll
                        for (int p = 0; p < P; ++p) dot = fma_rn(q[p], f16_bits_to_f32(kh_base[off + p * 32 + lane]), dot);
                        const float sc = warp_sum(dot);
                        float a, w;
                        if (l_i == 0.0f) { m_i = sc; l_i = 1.0f; a = 0.0f; w = 1.0f; }
                        else {
                            const float mn = fmaxf_fast(m_i, sc);
                            a = exp2f_fast(m_i - mn); w = exp2f_fast(sc - mn);
                            l_i = fma_rn(l_i, a, w); m_i = mn;
                        }
#pragma unroll
                        for (int p = 0; p < P; ++p) o[p] = fma_rn(o[p], a, w * f16_bits_to_f32(vh_base[off + p * 32 + lane]));
                    }
                    const float inv_l = (l_i > 0.0f) ? div_rn(1.0f, l_i) : 0.0f;
#pragma unroll
                    for (int p = 0; p < P; ++p) att_f32[(u64)t * d + h * HD + p * 32 + lane] = o[p] * inv_l;
                }
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            canary_gemv_batch_f16<MAXP>(&layer->self_out, att_f32, x_f32, prompt_len, true, false, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            canary_ln_batch_to_gmem(
                x_f32, (const float*)layer->norm_cross_w, (const float*)layer->norm_cross_b,
                norm_f32, prompt_len, d, eps, bid, tid, sm16);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            canary_gemv_batch_f16<MAXP>(&layer->cross_q, norm_f32, qkv_f32, prompt_len, false, false, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            // Parallel cross-attention across (head, prompt_token) pairs.
            const int total_pairs = heads * prompt_len;
            if (bid < total_pairs) {
                const int t = bid / heads;
                const int h = bid - t * heads;
                const float* qh = qkv_f32 + (u64)t * d + h * HD;
                const f32x4 q4 = ld_global_f32x4(qh + (lane << 2));
                const float q0 = q4.x * scale_log2, q1 = q4.y * scale_log2;
                const float q2 = q4.z * scale_log2, q3 = q4.w * scale_log2;
                const u16* ckv_l = cross_kv_f16 + (u64)l * (u64)frames * (u64)(2 * d) + h * HD;
                const u64 stride = (u64)(2 * d);
                float m_i = 0.0f, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                for (int f = wid; f < frames; f += 16) {
                    const u16* kr = ckv_l + (u64)f * stride;
                    const u16* vr = kr + d;
                    const u32x2 kv = *(const u32x2*)(kr + (lane << 2));
                    const u32x2 vv = *(const u32x2*)(vr + (lane << 2));
                    float k0, k1, k2, k3, v0, v1, v2, v3;
                    wd_unpack_f16x2(kv.x, k0, k1); wd_unpack_f16x2(kv.y, k2, k3);
                    const float sc = warp_sum(fma_rn(q0, k0, fma_rn(q1, k1, fma_rn(q2, k2, q3 * k3))));
                    wd_unpack_f16x2(vv.x, v0, v1); wd_unpack_f16x2(vv.y, v2, v3);
                    float a, w;
                    if (l_i == 0.0f) { m_i = sc; l_i = 1.0f; a = 0.0f; w = 1.0f; }
                    else {
                        const float mn = fmaxf_fast(m_i, sc);
                        a = exp2f_fast(m_i - mn); w = exp2f_fast(sc - mn);
                        l_i = fma_rn(l_i, a, w); m_i = mn;
                    }
                    o0 = fma_rn(o0, a, w * v0); o1 = fma_rn(o1, a, w * v1);
                    o2 = fma_rn(o2, a, w * v2); o3 = fma_rn(o3, a, w * v3);
                }
                if (lane == 0) { sm_m[wid] = m_i; sm_l[wid] = l_i; }
                *(f32x4*)(sm_o + wid * HD + (lane << 2)) = {o0, o1, o2, o3};
                syncthreads();
                if (wid == 0) {
                    float fm = 0.0f, fl = 0.0f, fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
                    for (int w = 0; w < 16; ++w) {
                        const float wl = sm_l[w];
                        if (wl > 0.0f) {
                            const float wm = sm_m[w];
                            const f32x4 wo = *(const f32x4*)(sm_o + w * HD + (lane << 2));
                            if (fl == 0.0f) { fm = wm; fl = wl; fo0 = wo.x; fo1 = wo.y; fo2 = wo.z; fo3 = wo.w; }
                            else {
                                const float mn = fmaxf_fast(fm, wm);
                                const float fa = exp2f_fast(fm - mn), fb = exp2f_fast(wm - mn);
                                fl = fma_rn(fl, fa, wl * fb); fm = mn;
                                fo0 = fma_rn(fo0, fa, wo.x * fb); fo1 = fma_rn(fo1, fa, wo.y * fb);
                                fo2 = fma_rn(fo2, fa, wo.z * fb); fo3 = fma_rn(fo3, fa, wo.w * fb);
                            }
                        }
                    }
                    const float inv_l = (fl > 0.0f) ? div_rn(1.0f, fl) : 0.0f;
                    *(f32x4*)(att_f32 + (u64)t * d + h * HD + (lane << 2)) = {fo0 * inv_l, fo1 * inv_l, fo2 * inv_l, fo3 * inv_l};
                }
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            canary_gemv_batch_f16<MAXP>(&layer->cross_out, att_f32, x_f32, prompt_len, true, false, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            canary_ln_batch_to_gmem(
                x_f32, (const float*)layer->norm_mlp_w, (const float*)layer->norm_mlp_b,
                norm_f32, prompt_len, d, eps, bid, tid, sm16);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            canary_gemv_batch_f16<MAXP>(&layer->fc1, norm_f32, ffn_f32, prompt_len, false, true, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            canary_gemv_batch_f16<MAXP>(&layer->fc2, ffn_f32, x_f32, prompt_len, true, false, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
        }

        // Copy last prompt token's hidden state to slot 0 and jump straight to LM head.
        if (bid == 0) {
            const float* last = x_f32 + (u64)(prompt_len - 1) * d;
            for (int c = tid; c < d; c += 512) x_f32[c] = last[c];
            if (tid == 0) state_ctrl[1] = (u32)(prompt_len - 1);
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
    }

    bool skip_layers = can_batch;
    while (ld_global_u32(state_ctrl + 0) == 0u) {
        const int pos = (int)ld_global_u32(state_ctrl + 1);
        if (!skip_layers) {
            if (bid == 0) {
                c2_dec_layernorm_smem(
                    x_f32, (const float*)args->embed_norm_w, (const float*)args->embed_norm_b,
                    sm_norm, sm_xq, sm_xs, d, eps, 0, tid, wid, lane, sm16);
                for (int c = tid; c < d; c += 512) x_f32[c] = sm_norm[c];
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            for (int l = 0; l < n_layers; ++l) {
                const CanaryDecLayerDesc* layer = layers + l;
                const int sqkv_qg = (layer->self_qkv.flags & C2_MAT_INT8) ? layer->self_qkv.gshift : 0;
                const int sout_qg = (layer->self_out.flags & C2_MAT_INT8) ? layer->self_out.gshift : 0;
                const int cq_qg = (layer->cross_q.flags & C2_MAT_INT8) ? layer->cross_q.gshift : 0;
                const int cout_qg = (layer->cross_out.flags & C2_MAT_INT8) ? layer->cross_out.gshift : 0;
                const int fc1_qg = (layer->fc1.flags & C2_MAT_INT8) ? layer->fc1.gshift : 0;
                const int fc2_qg = (layer->fc2.flags & C2_MAT_INT8) ? layer->fc2.gshift : 0;

                // 1. Self-attention
                c2_dec_layernorm_smem(
                    x_f32, (const float*)layer->norm_self_w, (const float*)layer->norm_self_b,
                    sm_norm, sm_xq, sm_xs, d, eps, sqkv_qg, tid, wid, lane, sm16);
                c2_dec_gemv_smem(&layer->self_qkv, sm_norm, sm_xq, sm_xs, qkv_f32, false, lane, row0, total_warps, false);
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

                if (bid < heads) {
                    const int h = bid;
                    const u64 head_base = ((u64)l * (u64)heads + (u64)h) * (u64)max_length * (u64)HD;
                    u16* kh_base = k_cache + head_base;
                    u16* vh_base = v_cache + head_base;
                    if (wid == 0) {
                        const float* kh = qkv_f32 + d + h * HD;
                        const float* vh = qkv_f32 + 2 * d + h * HD;
                        const u64 cur_off = (u64)pos * HD;
                        const f32x4 k4 = ld_global_f32x4(kh + (lane << 2));
                        const f32x4 v4 = ld_global_f32x4(vh + (lane << 2));
                        *(u32x2*)(kh_base + cur_off + (lane << 2)) = {pack_f16x2(k4.x, k4.y), pack_f16x2(k4.z, k4.w)};
                        *(u32x2*)(vh_base + cur_off + (lane << 2)) = {pack_f16x2(v4.x, v4.y), pack_f16x2(v4.z, v4.w)};
                    }
                    syncthreads();
                    const f32x4 q4 = ld_global_f32x4(qkv_f32 + h * HD + (lane << 2));
                    const float q0 = q4.x * scale_log2, q1 = q4.y * scale_log2;
                    const float q2 = q4.z * scale_log2, q3 = q4.w * scale_log2;
                    float m_i = 0.0f, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    for (int s = wid; s <= pos; s += 16) {
                        const u64 off = (u64)s * HD + (lane << 2);
                        const u32x2 kv = *(const u32x2*)(kh_base + off);
                        const u32x2 vv = *(const u32x2*)(vh_base + off);
                        float k0, k1, k2, k3, v0, v1, v2, v3;
                        wd_unpack_f16x2(kv.x, k0, k1); wd_unpack_f16x2(kv.y, k2, k3);
                        const float sc = warp_sum(fma_rn(q0, k0, fma_rn(q1, k1, fma_rn(q2, k2, q3 * k3))));
                        wd_unpack_f16x2(vv.x, v0, v1); wd_unpack_f16x2(vv.y, v2, v3);
                        float a, w;
                        if (l_i == 0.0f) { m_i = sc; l_i = 1.0f; a = 0.0f; w = 1.0f; }
                        else {
                            const float mn = fmaxf_fast(m_i, sc);
                            a = exp2f_fast(m_i - mn); w = exp2f_fast(sc - mn);
                            l_i = fma_rn(l_i, a, w); m_i = mn;
                        }
                        o0 = fma_rn(o0, a, w * v0); o1 = fma_rn(o1, a, w * v1);
                        o2 = fma_rn(o2, a, w * v2); o3 = fma_rn(o3, a, w * v3);
                    }
                    if (lane == 0) { sm_m[wid] = m_i; sm_l[wid] = l_i; }
                    *(f32x4*)(sm_o + wid * HD + (lane << 2)) = {o0, o1, o2, o3};
                    syncthreads();
                    if (wid == 0) {
                        float fm = 0.0f, fl = 0.0f, fo[P] = {0, 0, 0, 0};
                        for (int w = 0; w < 16; ++w) {
                            const float wl = sm_l[w];
                            if (wl > 0.0f) {
                                const float wm = sm_m[w];
                                const f32x4 wo = *(const f32x4*)(sm_o + w * HD + (lane << 2));
                                if (fl == 0.0f) { fm = wm; fl = wl; fo[0] = wo.x; fo[1] = wo.y; fo[2] = wo.z; fo[3] = wo.w; }
                                else {
                                    const float mn = fmaxf_fast(fm, wm);
                                    const float fa = exp2f_fast(fm - mn), fb = exp2f_fast(wm - mn);
                                    fl = fma_rn(fl, fa, wl * fb); fm = mn;
                                    fo[0] = fma_rn(fo[0], fa, wo.x * fb); fo[1] = fma_rn(fo[1], fa, wo.y * fb);
                                    fo[2] = fma_rn(fo[2], fa, wo.z * fb); fo[3] = fma_rn(fo[3], fa, wo.w * fb);
                                }
                            }
                        }
                        const float inv_l = (fl > 0.0f) ? div_rn(1.0f, fl) : 0.0f;
                        fo[0] *= inv_l; fo[1] *= inv_l; fo[2] *= inv_l; fo[3] *= inv_l;
                        c2_dec_store_head_contig<HD>(att_f32, x_q8, x_qs, h, lane, fo, sout_qg);
                    }
                }
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
                c2_dec_stage_gmem_to_smem(att_f32, x_q8, x_qs, sm_norm, sm_xq, sm_xs, d, sout_qg, tid);
                if (sout_qg == 0 && layer->self_out.n <= (total_warps >> 1)) {
                    canary_gemv_f16_split2_ptr(&layer->self_out, sm_norm, true, x_f32, true, sm_pair, bid, wid, lane, G);
                } else {
                    c2_dec_gemv_smem(&layer->self_out, sm_norm, sm_xq, sm_xs, x_f32, true, lane, row0, total_warps, false);
                }
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

                // 2. Cross-attention: split-K across up to 128 CTAs with vectorized u32x2 loads!
                c2_dec_layernorm_smem(
                    x_f32, (const float*)layer->norm_cross_w, (const float*)layer->norm_cross_b,
                    sm_norm, sm_xq, sm_xs, d, eps, cq_qg, tid, wid, lane, sm16);
                if (cq_qg == 0 && layer->cross_q.n <= (total_warps >> 1)) {
                    canary_gemv_f16_split2_ptr(&layer->cross_q, sm_norm, true, qkv_f32, false, sm_pair, bid, wid, lane, G);
                } else {
                    c2_dec_gemv_smem(&layer->cross_q, sm_norm, sm_xq, sm_xs, qkv_f32, false, lane, row0, total_warps, false);
                }
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

                canary_cross_attn_splitk(
                    cross_kv_f16, qkv_f32, cross_partial, l, frames, d, heads, cross_splits, scale_log2,
                    bid, wid, lane, sm_m, sm_l, sm_o);
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
                if (bid < heads && wid == 0) {
                    const int h = bid;
                    float fm = 0.0f, fl = 0.0f, fo[P] = {0, 0, 0, 0};
                    for (int sp = 0; sp < cross_splits; ++sp) {
                        const float* src = cross_partial + ((u64)h * (u64)cross_splits + (u64)sp) * 132u;
                        const float wl = src[1];
                        if (wl > 0.0f) {
                            const float wm = src[0];
                            const f32x4 wo = ld_global_f32x4(src + 4 + (lane << 2));
                            if (fl == 0.0f) { fm = wm; fl = wl; fo[0] = wo.x; fo[1] = wo.y; fo[2] = wo.z; fo[3] = wo.w; }
                            else {
                                const float mn = fmaxf_fast(fm, wm);
                                const float fa = exp2f_fast(fm - mn), fb = exp2f_fast(wm - mn);
                                fl = fma_rn(fl, fa, wl * fb); fm = mn;
                                fo[0] = fma_rn(fo[0], fa, wo.x * fb); fo[1] = fma_rn(fo[1], fa, wo.y * fb);
                                fo[2] = fma_rn(fo[2], fa, wo.z * fb); fo[3] = fma_rn(fo[3], fa, wo.w * fb);
                            }
                        }
                    }
                    const float inv_l = (fl > 0.0f) ? div_rn(1.0f, fl) : 0.0f;
                    fo[0] *= inv_l; fo[1] *= inv_l; fo[2] *= inv_l; fo[3] *= inv_l;
                    c2_dec_store_head_contig<HD>(att_f32, x_q8, x_qs, h, lane, fo, cout_qg);
                }
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
                c2_dec_stage_gmem_to_smem(att_f32, x_q8, x_qs, sm_norm, sm_xq, sm_xs, d, cout_qg, tid);
                if (cout_qg == 0 && layer->cross_out.n <= (total_warps >> 1)) {
                    canary_gemv_f16_split2_ptr(&layer->cross_out, sm_norm, true, x_f32, true, sm_pair, bid, wid, lane, G);
                } else {
                    c2_dec_gemv_smem(&layer->cross_out, sm_norm, sm_xq, sm_xs, x_f32, true, lane, row0, total_warps, false);
                }
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

                // 3. ReLU MLP: norm -> fc1(+relu) -> fc2(+residual)
                c2_dec_layernorm_smem(
                    x_f32, (const float*)layer->norm_mlp_w, (const float*)layer->norm_mlp_b,
                    sm_norm, sm_xq, sm_xs, d, eps, fc1_qg, tid, wid, lane, sm16);
                c2_dec_gemv_smem(&layer->fc1, sm_norm, sm_xq, sm_xs, ffn_f32, false, lane, row0, total_warps, true);
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
                if (fc2_qg == 0 && layer->fc2.n <= (total_warps >> 1)) {
                    canary_gemv_f16_split2_ptr(&layer->fc2, ffn_f32, false, x_f32, true, sm_pair, bid, wid, lane, G);
                } else {
                    c2_dec_gemv_f32in(&layer->fc2, ffn_f32, x_f32, true, lane, row0, total_warps);
                }
                tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            }
        }
        skip_layers = false;

        if (pos + 1 < prompt_len) {
            if (bid == 0) {
                const int next_pos = pos + 1;
                const u32 next_tok = args->prompt[next_pos];
                if (tid == 0) { state_ctrl[1] = (u32)next_pos; state_ctrl[2] = next_tok; }
                c2_dec_embed_row(&args->embed, (u64)next_tok, x_f32, d, tid);
                const float* pr = pos_enc + (u64)next_pos * (u64)d;
                for (int c = tid; c < d; c += 512) x_f32[c] += ld_global_nc_f32(pr + c);
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            continue;
        }

        const int hd_qg = (args->head.flags & C2_MAT_INT8) ? args->head.gshift : 0;
        const bool hd_bias = (args->head.flags & C2_MAT_BIAS) != 0;
        const float* bias = (const float*)args->head.bias_ptr;
        c2_dec_layernorm_smem(
            x_f32, (const float*)args->final_norm_w, (const float*)args->final_norm_b,
            sm_norm, sm_xq, sm_xs, d, eps, hd_qg, tid, wid, lane, sm16);
        float w_bv = NEG_INF;
        u32 w_bi = 0xFFFFFFFFu;
        const int stride2 = total_warps << 1;
        if (hd_qg != 0) {
            const int groups = d >> hd_qg;
            const u8* w_base = (const u8*)args->head.w_ptr;
            const u16* w_scales = (const u16*)args->head.s_ptr;
            for (int row = row0; row < vocab; row += total_warps) {
                const u8* w0 = w_base + (u64)row * (u64)d;
                const u16* s0 = w_scales + (u64)row * (u64)groups;
                float acc = 0.0f;
                for (int col = lane << 4; col < d; col += 512) {
                    const u32x4 xv = *(const u32x4*)(sm_xq + col);
                    const int g = col >> hd_qg;
                    const u32x4 wv = ld_global_nc_u32x4(w0 + col);
                    const float sc = f16_bits_to_f32(ld_global_nc_u16(s0 + g)) * sm_xs[g];
                    i32 dp = dp4a_s32(wv.x, xv.x, 0);
                    dp = dp4a_s32(wv.y, xv.y, dp);
                    dp = dp4a_s32(wv.z, xv.z, dp);
                    dp = dp4a_s32(wv.w, xv.w, dp);
                    acc = fma_rn((float)dp, sc, acc);
                }
                const float v = warp_sum(acc) + (hd_bias && lane == 0 ? ld_global_nc_f32(bias + row) : 0.0f);
                if (lane == 0 && tdt_better(v, (u32)row, w_bv, w_bi)) { w_bv = v; w_bi = (u32)row; }
            }
        } else {
            const u16* w_base = (const u16*)args->head.w_ptr;
            int row = row0;
            for (; row + total_warps < vocab; row += stride2) {
                const int r1 = row + total_warps;
                const u16* w0 = w_base + (u64)row * (u64)d;
                const u16* w1 = w_base + (u64)r1 * (u64)d;
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int col = lane << 3; col < d; col += 256) {
                    const f32x4 x0 = *(const f32x4*)(sm_norm + col);
                    const f32x4 x1 = *(const f32x4*)(sm_norm + col + 4);
                    acc0 = tdt_dot_f16x8_f32(ld_global_nc_u32x4(w0 + col), x0, x1, acc0);
                    acc1 = tdt_dot_f16x8_f32(ld_global_nc_u32x4(w1 + col), x0, x1, acc1);
                }
                const float v0 = warp_sum(acc0) + (hd_bias && lane == 0 ? ld_global_nc_f32(bias + row) : 0.0f);
                const float v1 = warp_sum(acc1) + (hd_bias && lane == 0 ? ld_global_nc_f32(bias + r1) : 0.0f);
                if (lane == 0) {
                    if (tdt_better(v0, (u32)row, w_bv, w_bi)) { w_bv = v0; w_bi = (u32)row; }
                    if (tdt_better(v1, (u32)r1, w_bv, w_bi)) { w_bv = v1; w_bi = (u32)r1; }
                }
            }
            for (; row < vocab; row += total_warps) {
                const u16* w0 = w_base + (u64)row * (u64)d;
                float acc0 = 0.0f;
                for (int col = lane << 3; col < d; col += 256) {
                    const f32x4 x0 = *(const f32x4*)(sm_norm + col);
                    const f32x4 x1 = *(const f32x4*)(sm_norm + col + 4);
                    acc0 = tdt_dot_f16x8_f32(ld_global_nc_u32x4(w0 + col), x0, x1, acc0);
                }
                const float v0 = warp_sum(acc0) + (hd_bias && lane == 0 ? ld_global_nc_f32(bias + row) : 0.0f);
                if (lane == 0 && tdt_better(v0, (u32)row, w_bv, w_bi)) { w_bv = v0; w_bi = (u32)row; }
            }
        }
        if (lane == 0) sm_best[wid] = {w_bv, w_bi};
        syncthreads();
        if (tid == 0) {
            C2BestRec b = sm_best[0];
#pragma unroll
            for (int w = 1; w < 16; ++w) {
                if (tdt_better(sm_best[w].val, sm_best[w].id, b.val, b.id)) b = sm_best[w];
            }
            partials[bid] = b;
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
        if (bid == 0) {
            float bv = NEG_INF; u32 bi = 0xFFFFFFFFu;
            for (int g = tid; g < G; g += 512) {
                const float v = ld_global_f32(&partials[g].val);
                const u32 id = ld_global_u32(&partials[g].id);
                if (tdt_better(v, id, bv, bi)) { bv = v; bi = id; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov; u32 oi;
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(ov) : "f"(bv), "r"(off));
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(oi) : "r"(bi), "r"(off));
                if (tdt_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) sm_best[wid] = {bv, bi};
            syncthreads();
            if (tid == 0) {
                C2BestRec best = sm_best[0];
#pragma unroll
                for (int w = 1; w < 16; ++w) {
                    if (tdt_better(sm_best[w].val, sm_best[w].id, best.val, best.id)) best = sm_best[w];
                }
                const int next_tok = (best.id == 0xFFFFFFFFu) ? eos : (int)best.id;
                const int next_pos = pos + 1;
                u32 count = state_ctrl[3];
                if (next_tok == eos || next_pos >= max_length || (int)count >= max_out) {
                    state_ctrl[0] = 1u;
                    out_buf[0] = count;
                } else {
                    out_buf[1 + count] = (u32)next_tok;
                    count += 1u;
                    state_ctrl[3] = count;
                    state_ctrl[1] = (u32)next_pos;
                    state_ctrl[2] = (u32)next_tok;
                }
            }
            syncthreads();
            if (state_ctrl[0] == 0u) {
                const int next_pos = (int)state_ctrl[1];
                c2_dec_embed_row(&args->embed, (u64)state_ctrl[2], x_f32, d, tid);
                const float* pr = pos_enc + (u64)next_pos * (u64)d;
                for (int c = tid; c < d; c += 512) x_f32[c] += ld_global_nc_f32(pr + c);
            }
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
    }
}

// ============================================================================
// Shared im2col_1d_f32 + Moonshine encoder & cooperative decoder megakernel
// ============================================================================
extern "C" __global__ void im2col_1d_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int frames, int channels, int out_frames, int kernel, int stride, int pad)
{
    const int idx = bid_x() * 256 + tid_x();
    const int row_len = channels * kernel;
    if (idx >= out_frames * row_len) return;
    const int t = idx / row_len;
    const int rem = idx - t * row_len;
    const int c = rem / kernel;
    const int tap = rem - c * kernel;
    const int src = t * stride + tap - pad;
    y[idx] = (src >= 0 && src < frames) ? x[(u64)src * channels + c] : 0.0f;
}

extern "C" __global__ void ms_conv1_tanh_f32(
    const float* __restrict__ samples,
    const float* __restrict__ w,
    float* __restrict__ out,
    int l1, int d)
{
    const int idx = bid_x() * 256 + tid_x();
    if (idx >= l1 * d) return;
    const int t = idx / d;
    const int c = idx - t * d;
    const float* x = samples + (u64)t * 64u;
    const float* wc = w + (u64)c * 127u;
    float acc = 0.0f;
    for (int k = 0; k < 127; ++k) acc = fma_rn(x[k], wc[k], acc);
    // Exact tanh(x) = (exp(2x) - 1) / (exp(2x) + 1), clamped for large |x|.
    float th;
    if (acc > 9.0f) th = 1.0f;
    else if (acc < -9.0f) th = -1.0f;
    else {
        const float e2 = exp2f_fast(2.0f * acc * 1.4426950408889634f);
        th = div_rn(e2 - 1.0f, e2 + 1.0f);
    }
    out[idx] = th;
}

extern "C" __global__ void ms_gn1_stats_f32(
    const float* __restrict__ x,
    float* __restrict__ stats,
    int n, int mode)
{
    const int tid = tid_x();
    __shared__ float sm[8];
    if (mode == 0) {
        float sum = 0.0f;
        for (int i = tid; i < n; i += 256) sum += x[i];
        const float tot = block_sum_256(sum, tid, sm);
        if (tid == 0) stats[0] = div_rn(tot, (float)n);
    } else {
        const float mean = stats[0];
        float var = 0.0f;
        for (int i = tid; i < n; i += 256) {
            const float diff = x[i] - mean;
            var += diff * diff;
        }
        const float tot = block_sum_256(var, tid, sm);
        if (tid == 0) stats[1] = div_rn(tot, (float)n);
    }
}

extern "C" __global__ void ms_gn1_apply_f32(
    float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    const float* __restrict__ stats,
    int n, int d, float eps)
{
    const int i = bid_x() * 256 + tid_x();
    if (i >= n) return;
    const float mean = stats[0];
    const float inv = div_rn(1.0f, sqrtf_rn(stats[1] + eps));
    const int c = i % d;
    x[i] = (x[i] - mean) * inv * w[c] + b[c];
}

extern "C" __global__ void ms_rope_qk_f32(
    float* __restrict__ qkv,
    const float* __restrict__ rope_cs,
    int frames, int d, int heads, int hd, int rot)
{
    const int half = rot >> 1;
    const int total = frames * heads * half;
    const int idx = bid_x() * 256 + tid_x();
    if (idx >= total) return;
    const int i = idx % half;
    const int tmp = idx / half;
    const int h = tmp % heads;
    const int pos = tmp / heads;
    const float c = rope_cs[(u64)pos * rot + i];
    const float s = rope_cs[(u64)pos * rot + half + i];
    const int base = pos * 3 * d + h * hd + (i << 1);
    float qa = qkv[base], qb = qkv[base + 1];
    qkv[base] = qa * c - qb * s;
    qkv[base + 1] = qb * c + qa * s;
    const int kb = base + d;
    float ka = qkv[kb], kbv = qkv[kb + 1];
    qkv[kb] = ka * c - kbv * s;
    qkv[kb + 1] = kbv * c + ka * s;
}

extern "C" __global__ void ms_full_attn_f32(
    const float* __restrict__ qkv,
    float* __restrict__ out,
    int frames, int d, int heads, int hd, float scale_log2)
{
    const int wid = tid_x() >> 5;
    const int lane = tid_x() & 31;
    const int h = bid_y();
    const int q_row = bid_x() * 4 + wid;
    if (q_row >= frames || h >= heads) return;
    const int stride = 3 * d;
    const int off = h * hd;
    const float* qr = qkv + (u64)q_row * stride + off;
    const float q0 = (lane < hd) ? qr[lane] * scale_log2 : 0.0f;
    const float q1 = (lane + 32 < hd) ? qr[lane + 32] * scale_log2 : 0.0f;
    float m_i = 0.0f, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int j = 0; j < frames; ++j) {
        const float* kr = qkv + (u64)j * stride + d + off;
        const float* vr = kr + d;
        float dot = 0.0f;
        if (lane < hd) dot = fma_rn(q0, kr[lane], dot);
        if (lane + 32 < hd) dot = fma_rn(q1, kr[lane + 32], dot);
        const float sc = warp_sum(dot);
        float a, w;
        if (l_i == 0.0f) { m_i = sc; l_i = 1.0f; a = 0.0f; w = 1.0f; }
        else {
            const float mn = fmaxf_fast(m_i, sc);
            a = exp2f_fast(m_i - mn); w = exp2f_fast(sc - mn);
            l_i = fma_rn(l_i, a, w); m_i = mn;
        }
        if (lane < hd) o0 = fma_rn(o0, a, w * vr[lane]);
        if (lane + 32 < hd) o1 = fma_rn(o1, a, w * vr[lane + 32]);
    }
    const float inv_l = (l_i > 0.0f) ? div_rn(1.0f, l_i) : 0.0f;
    float* dst = out + (u64)q_row * d + off;
    if (lane < hd) dst[lane] = o0 * inv_l;
    if (lane + 32 < hd) dst[lane + 32] = o1 * inv_l;
}

struct MsDecLayerDesc {
    u64 norm_self_w, self_qkv_w, self_out_w;
    u64 norm_cross_w, cross_q_w, cross_out_w;
    u64 norm_mlp_w, fc1_w, fc1_b, fc2_w, fc2_b;
};

struct MsDecArgs {
    u64 layers_ptr, embed_w, head_w, final_norm_w, rope_cs;
    u64 cross_kv_f16, cross_part, k_src, v_src, k_dst, v_dst;
    u64 x_f32, ln_f32, qkv_f32, att_f32, ffn_f32;
    u64 logits_f32, beam_scratch, beam_out, control, bars, out_buf;
    float eps;
    i32 n_layers, d, heads, hd, rot, ffn, vocab, frames, max_tokens;
    i32 m, need_gather, topk_k, greedy_eos, greedy_limit, cross_splits;
    u32 tok[8], pos[8], src[8];
};

template <int MAXM>
__device__ __noinline__ void ms_cross_attn_splitk(
    const u16* __restrict__ cross_kv,
    const float* __restrict__ qkv_f32,
    float* __restrict__ cross_part,
    float* __restrict__ att_f32,
    int l, int frames, int d, int heads, int hd, int m, int splits,
    float scale_log2, int lane, int row0, int total_warps,
    u32* bars, int G, u32& bar0, u32& bar1, int& bar_slot)
{
    const float NEG_INF = bits_to_f32(0xFF800000u);
    const u64 kv_stride = (u64)(2 * d);
    const u16* ckv_l = cross_kv + (u64)l * frames * kv_stride;
    const int total_hs = heads * splits;
    const int chunk = (frames + splits - 1) / splits;
    for (int job = row0; job < total_hs; job += total_warps) {
        const int h = job / splits;
        const int s = job - h * splits;
        const int f0 = s * chunk;
        int f1 = f0 + chunk;
        if (f1 > frames) f1 = frames;
        float q0[MAXM], q1[MAXM], m_i[MAXM], l_i[MAXM], o0[MAXM], o1[MAXM];
#pragma unroll
        for (int b = 0; b < MAXM; ++b) {
            if (b < m) {
                const float* qr = qkv_f32 + (u64)b * d + h * hd;
                q0[b] = (lane < hd) ? qr[lane] * scale_log2 : 0.0f;
                q1[b] = (lane + 32 < hd) ? qr[lane + 32] * scale_log2 : 0.0f;
            } else {
                q0[b] = 0.0f; q1[b] = 0.0f;
            }
            m_i[b] = NEG_INF; l_i[b] = 0.0f; o0[b] = 0.0f; o1[b] = 0.0f;
        }
        const u16* ckv_h = ckv_l + h * hd;
        for (int f = f0; f < f1; ++f) {
            const u16* kr = ckv_h + (u64)f * kv_stride;
            const u16* vr = kr + d;
            const float k0 = (lane < hd) ? f16_bits_to_f32(ld_global_nc_u16(kr + lane)) : 0.0f;
            const float k1 = (lane + 32 < hd) ? f16_bits_to_f32(ld_global_nc_u16(kr + lane + 32)) : 0.0f;
            const float v0 = (lane < hd) ? f16_bits_to_f32(ld_global_nc_u16(vr + lane)) : 0.0f;
            const float v1 = (lane + 32 < hd) ? f16_bits_to_f32(ld_global_nc_u16(vr + lane + 32)) : 0.0f;
#pragma unroll
            for (int b = 0; b < MAXM; ++b) {
                if (b < m) {
                    const float sc = warp_sum(fma_rn(q1[b], k1, q0[b] * k0));
                    float a, w;
                    if (l_i[b] == 0.0f) { m_i[b] = sc; l_i[b] = 1.0f; a = 0.0f; w = 1.0f; }
                    else {
                        const float mn = fmaxf_fast(m_i[b], sc);
                        a = exp2f_fast(m_i[b] - mn); w = exp2f_fast(sc - mn);
                        l_i[b] = fma_rn(l_i[b], a, w); m_i[b] = mn;
                    }
                    o0[b] = fma_rn(o0[b], a, w * v0);
                    o1[b] = fma_rn(o1[b], a, w * v1);
                }
            }
        }
        if (splits == 1) {
#pragma unroll
            for (int b = 0; b < MAXM; ++b) {
                if (b < m) {
                    const float inv_l = (l_i[b] > 0.0f) ? div_rn(1.0f, l_i[b]) : 0.0f;
                    float* dst = att_f32 + (u64)b * d + h * hd;
                    if (lane < hd) dst[lane] = o0[b] * inv_l;
                    if (lane + 32 < hd) dst[lane + 32] = o1[b] * inv_l;
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < MAXM; ++b) {
                if (b < m) {
                    float* sp = cross_part + (u64)((b * heads + h) * splits + s) * 66;
                    if (lane == 0) { sp[0] = m_i[b]; sp[1] = l_i[b]; }
                    if (lane < hd) sp[2 + lane] = o0[b];
                    if (lane + 32 < hd) sp[2 + lane + 32] = o1[b];
                }
            }
        }
    }
    if (splits > 1) {
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
        const int total_bh = m * heads;
        for (int job = row0; job < total_bh; job += total_warps) {
            const int b = job / heads;
            const int h = job - b * heads;
            const float* base = cross_part + (u64)(b * heads + h) * splits * 66;
            float lm = NEG_INF, ls = 0.0f, o0 = 0.0f, o1 = 0.0f;
            for (int s = 0; s < splits; ++s) {
                const float* sp = base + (u64)s * 66;
                const float sl = ld_global_f32(sp + 1);
                if (sl > 0.0f) {
                    const float sm = ld_global_f32(sp);
                    float a, w;
                    if (ls == 0.0f) { lm = sm; ls = sl; a = 0.0f; w = 1.0f; }
                    else {
                        const float mn = fmaxf_fast(lm, sm);
                        a = exp2f_fast(lm - mn); w = exp2f_fast(sm - mn);
                        ls = fma_rn(ls, a, sl * w); lm = mn;
                    }
                    if (lane < hd) o0 = fma_rn(o0, a, w * ld_global_f32(sp + 2 + lane));
                    if (lane + 32 < hd) o1 = fma_rn(o1, a, w * ld_global_f32(sp + 2 + lane + 32));
                }
            }
            const float inv_l = (ls > 0.0f) ? div_rn(1.0f, ls) : 0.0f;
            float* dst = att_f32 + (u64)b * d + h * hd;
            if (lane < hd) dst[lane] = o0 * inv_l;
            if (lane + 32 < hd) dst[lane + 32] = o1 * inv_l;
        }
    }
}

__device__ __forceinline__ void ms_ln_batch_nobias(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int m, int d, float eps, int bid, int tid, int wid, int lane, float* sm4)
{
    if (bid < m) {
        const float* xr = x + (u64)bid * d;
        float* yr = y + (u64)bid * d;
        float sum = 0.0f;
        for (int i = tid; i < d; i += 128) sum += xr[i];
        const float mean = div_rn(block_sum_128_fast(sum, wid, lane, sm4), (float)d);
        float var = 0.0f;
        for (int i = tid; i < d; i += 128) { const float df = xr[i] - mean; var += df * df; }
        const float inv = div_rn(1.0f, sqrtf_rn(div_rn(block_sum_128_fast(var, wid, lane, sm4), (float)d) + eps));
        for (int i = tid; i < d; i += 128) yr[i] = (xr[i] - mean) * inv * ld_global_nc_f32(w + i);
    }
}

template <int MAXM>
__device__ __noinline__ void ms_gemv_f16(
    const u16* __restrict__ w_base, const float* __restrict__ bias_base,
    const float* __restrict__ x_base, float* __restrict__ y_base,
    int n, int k, int m, bool add_res, int lane, int row0, int total_warps)
{
    for (int row = row0; row < n; row += total_warps) {
        const u16* wr = w_base + (u64)row * k;
        float acc[MAXM];
#pragma unroll
        for (int b = 0; b < MAXM; ++b) acc[b] = 0.0f;
        for (int col = lane << 3; col < k; col += 256) {
            const u32x4 wv = ld_global_nc_u32x4(wr + col);
            float a0, a1, a2, a3, a4, a5, a6, a7;
            wd_unpack_f16x2(wv.x, a0, a1); wd_unpack_f16x2(wv.y, a2, a3);
            wd_unpack_f16x2(wv.z, a4, a5); wd_unpack_f16x2(wv.w, a6, a7);
#pragma unroll
            for (int b = 0; b < MAXM; ++b) {
                if (b < m) {
                    const float* x = x_base + (u64)b * k + col;
                    const f32x4 x0 = ld_global_f32x4(x);
                    const f32x4 x1 = ld_global_f32x4(x + 4);
                    acc[b] = fma_rn(a0, x0.x, fma_rn(a1, x0.y, fma_rn(a2, x0.z, fma_rn(a3, x0.w,
                             fma_rn(a4, x1.x, fma_rn(a5, x1.y, fma_rn(a6, x1.z, fma_rn(a7, x1.w, acc[b]))))))));
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MAXM; ++b) {
            if (b < m) {
                const float v = warp_sum(acc[b]) + (bias_base ? ld_global_nc_f32(bias_base + row) : 0.0f);
                if (lane == 0) {
                    float* dst = y_base + (u64)b * n + row;
                    *dst = add_res ? (ld_global_f32(dst) + v) : v;
                }
            }
        }
    }
}

template <int MAXM>
__device__ __noinline__ void ms_fc1_swiglu_f16(
    const u16* __restrict__ w_base, const float* __restrict__ bias_base,
    const float* __restrict__ x_base, float* __restrict__ ffn_base,
    int ffn, int k, int m, int lane, int row0, int total_warps)
{
    for (int row = row0; row < ffn; row += total_warps) {
        const u16* wv_r = w_base + (u64)row * k;
        const u16* wg_r = w_base + (u64)(row + ffn) * k;
        float av[MAXM], ag[MAXM];
#pragma unroll
        for (int b = 0; b < MAXM; ++b) { av[b] = 0.0f; ag[b] = 0.0f; }
        for (int col = lane << 3; col < k; col += 256) {
            const u32x4 wv = ld_global_nc_u32x4(wv_r + col);
            const u32x4 wg = ld_global_nc_u32x4(wg_r + col);
            float v0, v1, v2, v3, v4, v5, v6, v7;
            float g0, g1, g2, g3, g4, g5, g6, g7;
            wd_unpack_f16x2(wv.x, v0, v1); wd_unpack_f16x2(wv.y, v2, v3);
            wd_unpack_f16x2(wv.z, v4, v5); wd_unpack_f16x2(wv.w, v6, v7);
            wd_unpack_f16x2(wg.x, g0, g1); wd_unpack_f16x2(wg.y, g2, g3);
            wd_unpack_f16x2(wg.z, g4, g5); wd_unpack_f16x2(wg.w, g6, g7);
#pragma unroll
            for (int b = 0; b < MAXM; ++b) {
                if (b < m) {
                    const float* x = x_base + (u64)b * k + col;
                    const f32x4 x0 = ld_global_f32x4(x);
                    const f32x4 x1 = ld_global_f32x4(x + 4);
                    av[b] = fma_rn(v0, x0.x, fma_rn(v1, x0.y, fma_rn(v2, x0.z, fma_rn(v3, x0.w,
                            fma_rn(v4, x1.x, fma_rn(v5, x1.y, fma_rn(v6, x1.z, fma_rn(v7, x1.w, av[b]))))))));
                    ag[b] = fma_rn(g0, x0.x, fma_rn(g1, x0.y, fma_rn(g2, x0.z, fma_rn(g3, x0.w,
                            fma_rn(g4, x1.x, fma_rn(g5, x1.y, fma_rn(g6, x1.z, fma_rn(g7, x1.w, ag[b]))))))));
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MAXM; ++b) {
            if (b < m) {
                const float val = warp_sum(av[b]) + (bias_base ? ld_global_nc_f32(bias_base + row) : 0.0f);
                const float gate = warp_sum(ag[b]) + (bias_base ? ld_global_nc_f32(bias_base + row + ffn) : 0.0f);
                if (lane == 0) ffn_base[(u64)b * ffn + row] = val * silu_val(gate);
            }
        }
    }
}

extern "C" __global__ void ms_dec_megakernel(MsDecArgs a_val) {
    const MsDecArgs* args = &a_val;
    constexpr int MAXM = 8;
    const int tid = tid_x();
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = bid_x();
    const int G = nctaid_x();
    const int total_warps = G << 2;
    const int row0 = (bid << 2) + wid;

    const int n_layers = args->n_layers;
    const int d = args->d;
    const int heads = args->heads;
    const int hd = args->hd;
    const int rot = args->rot;
    const int half = rot >> 1;
    const int ffn = args->ffn;
    const int vocab = args->vocab;
    const int frames = args->frames;
    const int max_tokens = args->max_tokens;
    const int m = args->m;
    const float eps = args->eps;
    const float scale_log2 = div_rn(1.4426950408889634f, sqrtf_rn((float)hd));
    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    const float NEG_INF = bits_to_f32(0xFF800000u);

    const MsDecLayerDesc* layers = (const MsDecLayerDesc*)args->layers_ptr;
    const u16* embed_w = (const u16*)args->embed_w;
    const u16* head_w = (const u16*)args->head_w;
    const float* rope_cs = (const float*)args->rope_cs;
    const u16* cross_kv = (const u16*)args->cross_kv_f16;
    float* cross_part = (float*)args->cross_part;
    const int cross_splits = args->cross_splits;
    u16* k_src = (u16*)args->k_src;
    u16* v_src = (u16*)args->v_src;
    u16* k_dst = (u16*)args->k_dst;
    u16* v_dst = (u16*)args->v_dst;
    float* x_f32 = (float*)args->x_f32;
    float* ln_f32 = (float*)args->ln_f32;
    float* qkv_f32 = (float*)args->qkv_f32;
    float* att_f32 = (float*)args->att_f32;
    float* ffn_f32 = (float*)args->ffn_f32;
    u32* ctrl = (u32*)args->control;
    u32* bars = (u32*)args->bars;
    u32* out_buf = (u32*)args->out_buf;

    __shared__ float sm4[4];
    __shared__ float sm_max[4 * MAXM];
    __shared__ float sm_sum[4 * MAXM];
    __shared__ float sm_tv[4 * MAXM * 16];
    __shared__ u32 sm_ti[4 * MAXM * 16];
    __shared__ float sm_bv[4];
    __shared__ u32 sm_bi[4];
    __shared__ int sm_bg[4];

    u32 bar0 = 0u, bar1 = 0u;
    int bar_slot = 0;

    if (args->need_gather && n_layers > 0) {
        const int lh_total = n_layers * heads;
        const int total_jobs = lh_total * m;
        const u64 head_elems = (u64)max_tokens * hd;
        const u64 slot_elems = (u64)lh_total * head_elems;
        for (int job = row0; job < total_jobs; job += total_warps) {
            const int b = job / lh_total;
            const int lh = job - b * lh_total;
            const int src_slot = (int)args->src[b];
            const int len = (int)args->pos[b];
            const u16* ks = k_src + (u64)src_slot * slot_elems + (u64)lh * head_elems;
            const u16* vs = v_src + (u64)src_slot * slot_elems + (u64)lh * head_elems;
            u16* kd = k_dst + (u64)b * slot_elems + (u64)lh * head_elems;
            u16* vd = v_dst + (u64)b * slot_elems + (u64)lh * head_elems;
            for (int t = 0; t < len; ++t) {
                if (lane < hd) {
                    kd[(u64)t * hd + lane] = ks[(u64)t * hd + lane];
                    vd[(u64)t * hd + lane] = vs[(u64)t * hd + lane];
                }
                if (lane + 32 < hd) {
                    kd[(u64)t * hd + lane + 32] = ks[(u64)t * hd + lane + 32];
                    vd[(u64)t * hd + lane + 32] = vs[(u64)t * hd + lane + 32];
                }
            }
        }
    }
    const bool greedy = (args->greedy_eos >= 0 && m == 1);
    if (bid == 0 && tid == 0 && greedy) {
        ctrl[0] = args->tok[0];
        ctrl[8] = 0u; // pos
        ctrl[24] = 0u; // out_count
        ctrl[25] = 0u; // done
        out_buf[0] = 0u;
    }
    for (int idx = bid * 128 + tid; idx < m * d; idx += G * 128) {
        const int b = idx / d;
        const int c = idx - b * d;
        const u64 tok = (u64)args->tok[b];
        x_f32[idx] = f16_bits_to_f32(embed_w[tok * (u64)d + c]);
    }
    tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

    for (;;) {
        for (int l = 0; l < n_layers; ++l) {
            const MsDecLayerDesc* layer = layers + l;
            ms_ln_batch_nobias(x_f32, (const float*)layer->norm_self_w, ln_f32, m, d, eps, bid, tid, wid, lane, sm4);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            if (m == 1) ms_gemv_f16<1>((const u16*)layer->self_qkv_w, nullptr, ln_f32, qkv_f32, 3 * d, d, 1, false, lane, row0, total_warps);
            else if (m == 5) ms_gemv_f16<5>((const u16*)layer->self_qkv_w, nullptr, ln_f32, qkv_f32, 3 * d, d, 5, false, lane, row0, total_warps);
            else ms_gemv_f16<8>((const u16*)layer->self_qkv_w, nullptr, ln_f32, qkv_f32, 3 * d, d, m, false, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            // Self-attention with interleaved partial RoPE (1 warp per (b, h) job).
            const int total_bh = m * heads;
            for (int job = row0; job < total_bh; job += total_warps) {
                const int b = job / heads;
                const int h = job - b * heads;
                const int pos = greedy ? (int)ld_global_u32(ctrl + 8) : (int)args->pos[b];
                float* qr = qkv_f32 + (u64)b * 3 * d + h * hd;
                float* kr = qr + d;
                float* vr = kr + d;
                if (lane < half) {
                    const float c = ld_global_nc_f32(rope_cs + (u64)pos * rot + lane);
                    const float s = ld_global_nc_f32(rope_cs + (u64)pos * rot + half + lane);
                    const float qa = qr[lane << 1], qb = qr[(lane << 1) + 1];
                    qr[lane << 1] = qa * c - qb * s; qr[(lane << 1) + 1] = qb * c + qa * s;
                    const float ka = kr[lane << 1], kb = kr[(lane << 1) + 1];
                    kr[lane << 1] = ka * c - kb * s; kr[(lane << 1) + 1] = kb * c + ka * s;
                }
                const u64 hb = ((((u64)b * n_layers + l) * heads + h) * max_tokens) * hd;
                u16* kh = k_dst + hb;
                u16* vh = v_dst + hb;
                if (lane < hd) {
                    kh[(u64)pos * hd + lane] = f32_to_f16_bits(kr[lane]);
                    vh[(u64)pos * hd + lane] = f32_to_f16_bits(vr[lane]);
                }
                if (lane + 32 < hd) {
                    kh[(u64)pos * hd + lane + 32] = f32_to_f16_bits(kr[lane + 32]);
                    vh[(u64)pos * hd + lane + 32] = f32_to_f16_bits(vr[lane + 32]);
                }
                const float q0 = (lane < hd) ? qr[lane] * scale_log2 : 0.0f;
                const float q1 = (lane + 32 < hd) ? qr[lane + 32] * scale_log2 : 0.0f;
                float m_i = 0.0f, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    float dot = 0.0f;
                    if (lane < hd) dot = fma_rn(q0, f16_bits_to_f32(kh[(u64)t * hd + lane]), dot);
                    if (lane + 32 < hd) dot = fma_rn(q1, f16_bits_to_f32(kh[(u64)t * hd + lane + 32]), dot);
                    const float sc = warp_sum(dot);
                    float a, w;
                    if (l_i == 0.0f) { m_i = sc; l_i = 1.0f; a = 0.0f; w = 1.0f; }
                    else {
                        const float mn = fmaxf_fast(m_i, sc);
                        a = exp2f_fast(m_i - mn); w = exp2f_fast(sc - mn);
                        l_i = fma_rn(l_i, a, w); m_i = mn;
                    }
                    if (lane < hd) o0 = fma_rn(o0, a, w * f16_bits_to_f32(vh[(u64)t * hd + lane]));
                    if (lane + 32 < hd) o1 = fma_rn(o1, a, w * f16_bits_to_f32(vh[(u64)t * hd + lane + 32]));
                }
                const float inv_l = (l_i > 0.0f) ? div_rn(1.0f, l_i) : 0.0f;
                float* dst = att_f32 + (u64)b * d + h * hd;
                if (lane < hd) dst[lane] = o0 * inv_l;
                if (lane + 32 < hd) dst[lane + 32] = o1 * inv_l;
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            if (m == 1) ms_gemv_f16<1>((const u16*)layer->self_out_w, nullptr, att_f32, x_f32, d, d, 1, true, lane, row0, total_warps);
            else if (m == 5) ms_gemv_f16<5>((const u16*)layer->self_out_w, nullptr, att_f32, x_f32, d, d, 5, true, lane, row0, total_warps);
            else ms_gemv_f16<8>((const u16*)layer->self_out_w, nullptr, att_f32, x_f32, d, d, m, true, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            // Cross-attention
            ms_ln_batch_nobias(x_f32, (const float*)layer->norm_cross_w, ln_f32, m, d, eps, bid, tid, wid, lane, sm4);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            if (m == 1) ms_gemv_f16<1>((const u16*)layer->cross_q_w, nullptr, ln_f32, qkv_f32, d, d, 1, false, lane, row0, total_warps);
            else if (m == 5) ms_gemv_f16<5>((const u16*)layer->cross_q_w, nullptr, ln_f32, qkv_f32, d, d, 5, false, lane, row0, total_warps);
            else ms_gemv_f16<8>((const u16*)layer->cross_q_w, nullptr, ln_f32, qkv_f32, d, d, m, false, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            if (m == 1) ms_cross_attn_splitk<1>(cross_kv, qkv_f32, cross_part, att_f32, l, frames, d, heads, hd, 1, cross_splits, scale_log2, lane, row0, total_warps, bars, G, bar0, bar1, bar_slot);
            else if (m == 5) ms_cross_attn_splitk<5>(cross_kv, qkv_f32, cross_part, att_f32, l, frames, d, heads, hd, 5, cross_splits, scale_log2, lane, row0, total_warps, bars, G, bar0, bar1, bar_slot);
            else ms_cross_attn_splitk<8>(cross_kv, qkv_f32, cross_part, att_f32, l, frames, d, heads, hd, m, cross_splits, scale_log2, lane, row0, total_warps, bars, G, bar0, bar1, bar_slot);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            if (m == 1) ms_gemv_f16<1>((const u16*)layer->cross_out_w, nullptr, att_f32, x_f32, d, d, 1, true, lane, row0, total_warps);
            else if (m == 5) ms_gemv_f16<5>((const u16*)layer->cross_out_w, nullptr, att_f32, x_f32, d, d, 5, true, lane, row0, total_warps);
            else ms_gemv_f16<8>((const u16*)layer->cross_out_w, nullptr, att_f32, x_f32, d, d, m, true, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

            // SwiGLU MLP: value * silu(gate)
            ms_ln_batch_nobias(x_f32, (const float*)layer->norm_mlp_w, ln_f32, m, d, eps, bid, tid, wid, lane, sm4);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            if (m == 1) ms_fc1_swiglu_f16<1>((const u16*)layer->fc1_w, (const float*)layer->fc1_b, ln_f32, ffn_f32, ffn, d, 1, lane, row0, total_warps);
            else if (m == 5) ms_fc1_swiglu_f16<5>((const u16*)layer->fc1_w, (const float*)layer->fc1_b, ln_f32, ffn_f32, ffn, d, 5, lane, row0, total_warps);
            else ms_fc1_swiglu_f16<8>((const u16*)layer->fc1_w, (const float*)layer->fc1_b, ln_f32, ffn_f32, ffn, d, m, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            if (m == 1) ms_gemv_f16<1>((const u16*)layer->fc2_w, (const float*)layer->fc2_b, ffn_f32, x_f32, d, ffn, 1, true, lane, row0, total_warps);
            else if (m == 5) ms_gemv_f16<5>((const u16*)layer->fc2_w, (const float*)layer->fc2_b, ffn_f32, x_f32, d, ffn, 5, true, lane, row0, total_warps);
            else ms_gemv_f16<8>((const u16*)layer->fc2_w, (const float*)layer->fc2_b, ffn_f32, x_f32, d, ffn, m, true, lane, row0, total_warps);
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
        }

        // Final LayerNorm (no bias)
        ms_ln_batch_nobias(x_f32, (const float*)args->final_norm_w, ln_f32, m, d, eps, bid, tid, wid, lane, sm4);
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);

        const int K = args->topk_k;
        if (K > 0) {
            // Fused log_sum_exp + top-K (zero mask for Rules::Transformers).
            float my_max = NEG_INF, my_sum = 0.0f, min_top = NEG_INF;
            float* my_tv = sm_tv + (wid * MAXM + (lane < MAXM ? lane : 0)) * 16;
            u32* my_ti = sm_ti + (wid * MAXM + (lane < MAXM ? lane : 0)) * 16;
            if (lane < m) {
                for (int i = 0; i < K; ++i) { my_tv[i] = NEG_INF; my_ti[i] = 0xFFFFFFFFu; }
            }
            for (int row = row0; row < vocab; row += total_warps) {
                const u16* wr = head_w + (u64)row * d;
                float acc[MAXM];
#pragma unroll
                for (int b = 0; b < MAXM; ++b) acc[b] = 0.0f;
                for (int col = lane << 3; col < d; col += 256) {
                    const u32x4 wv = ld_global_nc_u32x4(wr + col);
                    float a0, a1, a2, a3, a4, a5, a6, a7;
                    wd_unpack_f16x2(wv.x, a0, a1); wd_unpack_f16x2(wv.y, a2, a3);
                    wd_unpack_f16x2(wv.z, a4, a5); wd_unpack_f16x2(wv.w, a6, a7);
#pragma unroll
                    for (int b = 0; b < MAXM; ++b) {
                        if (b < m) {
                            const float* x = ln_f32 + (u64)b * d + col;
                            const f32x4 x0 = ld_global_f32x4(x);
                            const f32x4 x1 = ld_global_f32x4(x + 4);
                            acc[b] = fma_rn(a0, x0.x, fma_rn(a1, x0.y, fma_rn(a2, x0.z, fma_rn(a3, x0.w,
                                     fma_rn(a4, x1.x, fma_rn(a5, x1.y, fma_rn(a6, x1.z, fma_rn(a7, x1.w, acc[b]))))))));
                        }
                    }
                }
                float my_v = 0.0f;
#pragma unroll
                for (int b = 0; b < MAXM; ++b) {
                    if (b < m) {
                        const float s = warp_sum(acc[b]);
                        if (lane == b) my_v = s;
                    }
                }
                if (lane < m) {
                    if (my_sum == 0.0f) { my_max = my_v; my_sum = 1.0f; }
                    else {
                        const float mn = fmaxf_fast(my_max, my_v);
                        my_sum = fma_rn(my_sum, exp2f_fast((my_max - mn) * LOG2E), exp2f_fast((my_v - mn) * LOG2E));
                        my_max = mn;
                    }
                    if (my_v >= min_top) {
                        wd_topk_insert(my_tv, my_ti, K, my_v, (u32)row);
                        min_top = my_tv[K - 1];
                    }
                }
            }
            if (lane < m) {
                sm_max[wid * MAXM + lane] = my_max;
                sm_sum[wid * MAXM + lane] = my_sum;
            }
            syncthreads();
            if (wid == 0 && lane < m) {
                const int b = lane;
                float cm = sm_max[b], cs = sm_sum[b];
                float* out_v = sm_tv + b * 16;
                u32* out_i = sm_ti + b * 16;
                for (int w = 1; w < 4; ++w) {
                    const float ws = sm_sum[w * MAXM + b];
                    if (ws > 0.0f) {
                        const float wm = sm_max[w * MAXM + b];
                        if (cs == 0.0f) { cm = wm; cs = ws; }
                        else {
                            const float mn = fmaxf_fast(cm, wm);
                            cs = fma_rn(cs, exp2f_fast((cm - mn) * LOG2E), ws * exp2f_fast((wm - mn) * LOG2E));
                            cm = mn;
                        }
                        const float* wv = sm_tv + (w * MAXM + b) * 16;
                        const u32* wi = sm_ti + (w * MAXM + b) * 16;
                        for (int j = 0; j < K; ++j) {
                            if (wi[j] == 0xFFFFFFFFu) break;
                            wd_topk_insert(out_v, out_i, K, wv[j], wi[j]);
                        }
                    }
                }
                WdBeamRec* dst = (WdBeamRec*)args->beam_scratch + (u64)b * G + bid;
                dst->max_v = cm; dst->sum_v = cs;
                for (int i = 0; i < K; ++i) { dst->top_v[i] = out_v[i]; dst->top_id[i] = out_i[i]; }
            }
            tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
            if (bid < m) {
                const WdBeamRec* recs = (const WdBeamRec*)args->beam_scratch + (u64)bid * G;
                WdBeamRec* out = (WdBeamRec*)args->beam_out + bid;
                int cur[8] = {0,0,0,0,0,0,0,0};
                float lm = NEG_INF, ls = 0.0f;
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
                for (int step = 0; step < K; ++step) {
                    float bv = NEG_INF; u32 bi = 0xFFFFFFFFu; int bg = -1; int si = 0;
                    for (int g = tid; g < G; g += 128, ++si) {
                        const int c = cur[si];
                        if (c < K) {
                            const u32 id = ld_global_u32(&recs[g].top_id[c]);
                            if (id != 0xFFFFFFFFu) {
                                const float v = ld_global_f32(&recs[g].top_v[c]);
                                if (wd_topk_better(v, id, bv, bi)) { bv = v; bi = id; bg = g; }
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
                        if (wd_topk_better(sm_bv[w], sm_bi[w], fbv, fbi)) { fbv = sm_bv[w]; fbi = sm_bi[w]; fbg = sm_bg[w]; }
                    }
                    if (tid == 0) { out->top_v[step] = fbv; out->top_id[step] = fbi; }
                    if (fbg >= 0 && (fbg & 127) == tid) cur[fbg >> 7] += 1;
                    syncthreads();
                }
            }
            break;
        }

        if (!greedy) {
            float* logits = (float*)args->logits_f32;
            if (m == 1) ms_gemv_f16<1>(head_w, nullptr, ln_f32, logits, vocab, d, 1, false, lane, row0, total_warps);
            else if (m == 5) ms_gemv_f16<5>(head_w, nullptr, ln_f32, logits, vocab, d, 5, false, lane, row0, total_warps);
            else ms_gemv_f16<8>(head_w, nullptr, ln_f32, logits, vocab, d, m, false, lane, row0, total_warps);
            break;
        }

        // Greedy loop: argmax across head_w
        float w_bv = NEG_INF; u32 w_bi = 0xFFFFFFFFu;
        for (int row = row0; row < vocab; row += total_warps) {
            const u16* wr = head_w + (u64)row * d;
            float acc = 0.0f;
            for (int col = lane << 3; col < d; col += 256) {
                const f32x4 x0 = ld_global_f32x4(ln_f32 + col);
                const f32x4 x1 = ld_global_f32x4(ln_f32 + col + 4);
                acc = tdt_dot_f16x8_f32(ld_global_nc_u32x4(wr + col), x0, x1, acc);
            }
            const float v = warp_sum(acc);
            if (lane == 0 && tdt_better(v, (u32)row, w_bv, w_bi)) { w_bv = v; w_bi = (u32)row; }
        }
        if (lane == 0) { sm_bv[wid] = w_bv; sm_bi[wid] = w_bi; }
        syncthreads();
        if (tid == 0) {
            float bv = sm_bv[0]; u32 bi = sm_bi[0];
            for (int w = 1; w < 4; ++w) if (tdt_better(sm_bv[w], sm_bi[w], bv, bi)) { bv = sm_bv[w]; bi = sm_bi[w]; }
            WdBeamRec* p = (WdBeamRec*)args->beam_scratch + bid;
            p->max_v = bv; p->top_id[0] = bi;
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
        if (bid == 0) {
            float bv = NEG_INF; u32 bi = 0xFFFFFFFFu;
            for (int g = tid; g < G; g += 128) {
                const WdBeamRec* p = (const WdBeamRec*)args->beam_scratch + g;
                const float v = ld_global_f32(&p->max_v);
                const u32 id = ld_global_u32(&p->top_id[0]);
                if (tdt_better(v, id, bv, bi)) { bv = v; bi = id; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov; u32 oi;
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(ov) : "f"(bv), "r"(off));
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(oi) : "r"(bi), "r"(off));
                if (tdt_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { sm_bv[wid] = bv; sm_bi[wid] = bi; }
            syncthreads();
            if (tid == 0) {
                float fbv = sm_bv[0]; u32 fbi = sm_bi[0];
                for (int w = 1; w < 4; ++w) if (tdt_better(sm_bv[w], sm_bi[w], fbv, fbi)) { fbv = sm_bv[w]; fbi = sm_bi[w]; }
                const int next_tok = (fbi == 0xFFFFFFFFu) ? args->greedy_eos : (int)fbi;
                u32 count = ctrl[24];
                if (next_tok == args->greedy_eos || (int)count >= args->greedy_limit || (int)(ctrl[8] + 1) >= max_tokens) {
                    if (next_tok != args->greedy_eos && (int)count < args->greedy_limit) {
                        out_buf[1 + count] = (u32)next_tok;
                        count += 1u;
                    }
                    ctrl[25] = 1u;
                    out_buf[0] = count;
                } else {
                    out_buf[1 + count] = (u32)next_tok;
                    ctrl[24] = count + 1u;
                    ctrl[8] = ctrl[8] + 1u;
                    ctrl[0] = (u32)next_tok;
                }
            }
            syncthreads();
            if (ctrl[25] == 0u) {
                const u64 tok = (u64)ctrl[0];
                for (int c = tid; c < d; c += 128) x_f32[c] = f16_bits_to_f32(embed_w[tok * (u64)d + c]);
            }
        }
        tdt_grid_sync(bars, G, bar0, bar1, bar_slot);
        if (ld_global_u32(ctrl + 25) != 0u) break;
    }
}

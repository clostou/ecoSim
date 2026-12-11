/** @file
 * @brief GPU-resident, stream-ordered mini-batch PCA. Include from CUDA C++17.
 */
#pragma once
#include <cfloat>
#include <vector>
#include <cstring>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <climits>
#include <cmath>
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_runtime.h>

#ifndef STREAM_PCA_FAST_PATH
#define STREAM_PCA_FAST_PATH 1
#endif

namespace stream_pca {
enum WarningFlags : unsigned {
  WARN_NONE = 0,
  WARN_FAST_EXTREME_LARGE = 1u,
  WARN_FAST_EXTREME_SMALL = 2u,
  WARN_FAST_NS_DOMAIN_FALLBACK = 4u,
  WARN_FAST_NS_RESIDUAL_FALLBACK = 8u
};
/** @brief Synchronized diagnostic snapshot; counts and extrema are cumulative.
 */
struct Diagnostics {
  int status;
  unsigned warnings, fallback_count;
  double max_abs_centered, min_nonzero_row_peak, min_ns_gerschgorin;
  unsigned long long seen, updates, version;
  double last_proj_energy, last_total_energy;
};
namespace detail {
struct Control {
  unsigned long long seen, version, updates;
  int initialized_d, initialized_burn, fast_dot_fallback;
  unsigned warnings, fallback_count;
  double max_abs_centered, min_nonzero_row_peak, min_ns_gerschgorin;
  double last_proj_energy, last_total_energy;
  int error, prefix, online, crossing, publishing;
  double trace, eta, drift, next_trace, next_eta, next_drift;
};
} // namespace detail
/** @brief Static storage capacities; K also selects device solver geometry. */
template <int MaxD, int K, int MaxTrainRows = 256, int MaxProjectRows = 16384,
          int MaxBurnRows = 512>
struct Config {
  static_assert(K > 0 && MaxD >= K && MaxTrainRows > 0 && MaxProjectRows > 0 &&
                    MaxBurnRows >= 2,
                "invalid PCA capacities");
  static constexpr int max_d = MaxD, k = K, max_train_rows = MaxTrainRows,
                       max_project_rows = MaxProjectRows,
                       max_burn_rows = MaxBurnRows,
                       max_capacity = MaxTrainRows > MaxProjectRows
                                          ? MaxTrainRows
                                          : MaxProjectRows;
};
/** @brief Non-owning device workspace descriptor. Copying does not clone the
 * instance. Serialize operations on each workspace (events across streams).
 * Inspect accessors on device, or after synchronization on managed memory.
 * Bases have shape [d,k], row-major. */
template <class C> struct State : C {
  int d = C::max_d,
      burn = C::max_burn_rows; ///< Packed shape; fixed at initialize.
  int publish_every =
      16; ///< Successful online updates per publication; zero disables.
  double forgetting = 1e-5, gamma = .999, step = .02, cap = .1, epsilon = 1e-24,
         alpha = 1.;
  double fast_max_abs = 1e4, fast_min_abs = 1e-6;
  int initialized_d = 0,
      initialized_burn =
          0;    ///< Internal shape binding, copied with the descriptor.
  int rows = 0; ///< Internal launch extent, set on a private descriptor copy.
  void *workspace = nullptr;
  size_t bytes = 0; ///< Caller-owned cudaMalloc-aligned storage and size.
  __host__ __device__ const detail::Control *control() const {
    return static_cast<const detail::Control *>(workspace);
  }
  __host__ __device__ int status() const {
    return control()->error;
  } ///< Last operation: 0 OK, 1 nonfinite, 2 solver failure, 3 not ready,
    ///< 4 warm_start on nonempty state, 5 automatic publish failed (training
    ///< committed).
  __host__ __device__ unsigned warnings() const { return control()->warnings; }
  __host__ __device__ auto updates() const { return control()->updates; }
  __host__ __device__ auto samples() const { return control()->seen; }
  __host__ __device__ auto version() const { return control()->version; }
  __host__ __device__ const float *display_basis() const {
    return reinterpret_cast<const float *>(control() + 1);
  }
};
namespace detail {
// One checked allocation layout, shared by querying and binding. Scalars and
// FP32 persistent bases and burn samples; FP64 solver and reduction scratch.
struct Mem {
  Control *h;
  float *display, *burnx;
  double *learn, *gram_parts;
  double *seed, *raw, *trial, *dm, *lm, *sm, *tm, *mat, *vec, *cross, *rot, *y,
      *energy, *angles, *jacobi;
  size_t count = 0;
  bool valid = true;
  __host__ __device__ double *take(double *base, size_t n) {
    if (n > (SIZE_MAX - sizeof(Control)) / sizeof(double) - count) {
      valid = false;
      return nullptr;
    }
    size_t old = count;
    count += n;
    return base ? base + old : nullptr;
  }
  __host__ __device__ float *floats(double *base, size_t n) {
    return reinterpret_cast<float *>(take(base, (n + 1) / 2));
  }
  template <class C>
  __host__ __device__ explicit Mem(State<C> s) : h((Control *)s.workspace) {
    double *p = h ? (double *)(h + 1) : nullptr;
    size_t d = C::max_d, k = C::k, b = C::max_burn_rows, n = C::max_capacity,
           m = k > b ? k : b;
    display = floats(p, d * k);
    learn = take(p, d * k);
    if (k * k > SIZE_MAX / 64)
      valid = false;
    gram_parts = take(p, 64 * k * k);
    seed = take(p, d * k);
    raw = take(p, d * k);
    trial = take(p, d * k);
    dm = take(p, d);
    lm = take(p, d);
    sm = take(p, d);
    tm = take(p, d);
    burnx = floats(p, b * d);
    mat = take(p, m * m);
    vec = take(p, m * m);
    cross = take(p, k * k);
    rot = take(p, k * k);
    y = take(p, n * k);
    energy = take(p, 2 * n);
    angles = take(p, k);
    jacobi = take(p, 2 * b + 2);
  }
};

} // namespace detail
/** @brief Device address of k principal-angle cosines from the last publish
 * (ones at version 1). */
template <class C>
__host__ __device__ inline const double *principal_cosines(State<C> s) {
  return detail::Mem(s).angles;
}
/** @brief Required allocation size, or zero on invalid shape/overflow. */
template <class C> inline size_t workspace_bytes(State<C> s) {
  if (s.d < C::k || s.d > C::max_d || s.burn < 2 || s.burn > C::max_burn_rows)
    return 0;
  s.workspace = nullptr;
  detail::Mem m(s);
  return m.valid ? sizeof(detail::Control) + m.count * sizeof(double) : 0;
}
namespace detail {
template <class C> inline bool valid_config(State<C> s) {
  auto n = workspace_bytes(s);
  return s.publish_every >= 0 && s.gamma >= 0 &&
         s.gamma <= 1 && s.alpha >= 0 && s.alpha <= 1 && s.forgetting >= 0 &&
         s.forgetting <= 1 && s.step > 0 && s.step <= DBL_MAX && s.cap > 0 &&
         s.cap <= DBL_MAX && s.epsilon > 0 && s.epsilon <= DBL_MAX &&
         s.fast_min_abs > 0 && s.fast_min_abs <= s.fast_max_abs &&
         s.fast_max_abs <= DBL_MAX && n && s.workspace &&
         !(uintptr_t(s.workspace) % alignof(Control)) && s.bytes >= n;
}
template <class C> inline bool valid(State<C> s) {
  return valid_config(s) && s.d == s.initialized_d &&
         s.burn == s.initialized_burn;
}
template <class C> __device__ inline bool bound(State<C> s) {
  return s.d == s.control()->initialized_d &&
         s.burn == s.control()->initialized_burn;
}
inline int grid(size_t n) {
  return int(n > 65535 * 128ull ? 65535 : (n + 127) / 128);
}
template <auto Fn, bool Publishing = false, class C, class... Args>
static __global__ void map(State<C> s, size_t count, Args... args) {
  if constexpr (Publishing)
    if (!s.control()->publishing)
      return;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    Fn(s, i, args...);
}
template <auto Fn, class C>
static __global__ void warm_map(State<C> s, size_t count) {
  if (!s.control()->crossing || s.status())
    return;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    Fn(s, i);
}
// Block-cooperative cyclic symmetric Jacobi. A pivot rotation updates distinct
// rows/columns in parallel; eigenvectors are columns, sorted on exit.
template <int n> __device__ inline bool eig(double *a, double *v) {
  const int t = threadIdx.x;
  size_t N = n;
  __shared__ double cs, sn;
  __shared__ int changed, pivot;
  for (size_t i = t; i < N * N; i += blockDim.x)
    v[i] = i / N == i % N;
  __syncthreads();
  bool done = false;
  for (int sweep = 0; sweep < 64 && !done; ++sweep) {
    if (!t)
      changed = 0;
    __syncthreads();
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) {
        if (!t) {
          double x = a[p * N + p], z = a[q * N + q], y = a[p * N + q];
          sn = 0;
          if (fabs(y) > 8 * DBL_EPSILON * sqrt(fabs(x)) * sqrt(fabs(z)) &&
              y != 0) {
            double delta = (z - x) * .5, u = copysign(1., delta) * y /
                                             (fabs(delta) + hypot(delta, y));
            cs = rsqrt(1 + u * u);
            sn = u * cs;
            changed = 1;
            a[p * N + p] = x - u * y;
            a[q * N + q] = z + u * y;
            a[p * N + q] = a[q * N + p] = 0;
          }
        }
        __syncthreads();
        if (sn != 0)
          for (int i = t; i < n; i += blockDim.x) {
            size_t j = i * N;
            if (i != p && i != q) {
              double x = a[j + p], y = a[j + q];
              a[j + p] = a[p * N + i] = cs * x - sn * y;
              a[j + q] = a[q * N + i] = sn * x + cs * y;
            }
            double x = v[j + p], y = v[j + q];
            v[j + p] = cs * x - sn * y;
            v[j + q] = sn * x + cs * y;
          }
        __syncthreads();
      }
    done = !changed;
    __syncthreads();
  }
  for (int i = 0; i < n; ++i) {
    if (!t) {
      pivot = i;
      for (int j = i + 1; j < n; ++j)
        if (a[j * N + j] > a[pivot * N + pivot])
          pivot = j;
      double x = a[i * N + i];
      a[i * N + i] = a[pivot * N + pivot];
      a[pivot * N + pivot] = x;
    }
    __syncthreads();
    for (int j = t; j < n; j += blockDim.x) {
      double x = v[j * N + i];
      v[j * N + i] = v[j * N + pivot];
      v[j * N + pivot] = x;
    }
    __syncthreads();
  }
  return done;
}
// Deterministic two-pass orthogonal completion of missing columns. Called by
// one thread only on deficient initial/SVD factors, not in steady-state Oja.
// Inside stream_pca::detail. The enclosing header includes
// <cooperative_groups.h>. Circle schedule: all M/2 plane rotations in a round
// use disjoint axes; odd orders have a dummy axis. The two-sided update owns a
// whole 2x2 tile, explicitly mirrors its transpose, and therefore never reads
// another lane's writes.
__device__ inline void jacobi_pair(int N, int r, int i, int &p, int &q) {
  const int ring = (N - 1) / 2 * 2 + 1;
  p = !i ? ring : (r + i >= ring ? r + i - ring : r + i);
  q = r >= i ? r - i : r - i + ring;
}
__device__ inline bool jacobi_pivot(int N, double *a, double *cs, double *sn,
                                    int r, int i) {
  int p, q;
  jacobi_pair(N, r, i, p, q);
  cs[i] = 1.;
  sn[i] = 0.;
  if (p >= N || q >= N)
    return false;
  size_t pp = size_t(p) * N + p, qq = size_t(q) * N + q, pq = size_t(p) * N + q;
  double x = a[pp], z = a[qq], y = a[pq];
  if (!(fabs(y) > 8 * DBL_EPSILON * sqrt(fabs(x)) * sqrt(fabs(z))))
    return false;
  double delta = (z - x) * .5,
         u = copysign(1., delta) * y / (fabs(delta) + hypot(delta, y));
  cs[i] = rsqrt(1. + u * u);
  sn[i] = u * cs[i];
  a[pp] = x - u * y;
  a[qq] = z + u * y;
  a[pq] = a[size_t(q) * N + p] = 0.;
  return true;
}
__device__ inline void jacobi_tile(int N, double *a, const double *cs,
                                   const double *sn, int r, int i, int j) {
  if (i <= j || (sn[i] == 0. && sn[j] == 0.))
    return;
  int p, q, h, k;
  jacobi_pair(N, r, i, p, q);
  jacobi_pair(N, r, j, h, k);
  // Only pair zero can contain the dummy axis, and it is always its first axis.
  size_t P = size_t(p) * N, Q = size_t(q) * N, H = size_t(h) * N,
         K = size_t(k) * N;
  double x = h < N ? a[P + h] : 0., y = a[P + k], z = h < N ? a[Q + h] : 0.,
         w = a[Q + k];
  double b = cs[i] * x - sn[i] * z, c = cs[i] * y - sn[i] * w,
         d = sn[i] * x + cs[i] * z, e = sn[i] * y + cs[i] * w;
  if (h < N) {
    a[P + h] = a[H + p] = b * cs[j] - c * sn[j];
    a[Q + h] = a[H + q] = d * cs[j] - e * sn[j];
  }
  a[P + k] = a[K + p] = b * sn[j] + c * cs[j];
  a[Q + k] = a[K + q] = d * sn[j] + e * cs[j];
}
__device__ inline void jacobi_vec(int N, double *v, const double *cs,
                                  const double *sn, int r, int row, int i) {
  if (sn[i] == 0.)
    return;
  int p, q;
  jacobi_pair(N, r, i, p, q);
  v += size_t(row) * N;
  double x = v[p], y = v[q];
  v[p] = cs[i] * x - sn[i] * y;
  v[q] = sn[i] * x + cs[i] * y;
}
// Sorting only touches diagonals and eigenvector columns, never eigenvector
// signs.
__device__ inline void jacobi_sort(int N, double *a, double *v) {
  __shared__ int pivot;
  for (int i = 0; i < N - 1; ++i) {
    if (!threadIdx.x) {
      int p = i;
      for (int j = i + 1; j < N; ++j)
        if (a[size_t(j) * N + j] > a[size_t(p) * N + p])
          p = j;
      double x = a[size_t(i) * N + i];
      a[size_t(i) * N + i] = a[size_t(p) * N + p];
      a[size_t(p) * N + p] = x;
      pivot = p;
    }
    __syncthreads();
    if (pivot != i)
      for (int j = threadIdx.x; j < N; j += blockDim.x) {
        double *row = v + size_t(j) * N;
        double x = row[i];
        row[i] = row[pivot];
        row[pivot] = x;
      }
    __syncthreads();
  }
}
// Small polar, alignment, projection-spectrum and burn solvers: both dense
// factors stay in shared memory. Larger non-menu online K retains cyclic eig.
template <int MaxN>
__device__ inline bool solver_eig(double *ga, double *gv, int N = MaxN) {
  if constexpr (MaxN > 48)
    return eig<MaxN>(ga, gv);
  else {
    const int L = N / 2 + N % 2;
    __shared__ double a[MaxN * MaxN], v[MaxN * MaxN], cs[(MaxN + 1) / 2],
        sn[(MaxN + 1) / 2];
    for (int t = threadIdx.x; t < N * N; t += blockDim.x) {
      a[t] = ga[t];
      v[t] = t / N == t % N;
    }
    __syncthreads();
    bool done = false;
    for (int sweep = 0; sweep < 64 && !done; ++sweep) {
      bool changed = false;
      for (int r = 0; r < 2 * L - 1; ++r) {
        for (int i = threadIdx.x; i < L; i += blockDim.x)
          changed |= jacobi_pivot(N, a, cs, sn, r, i);
        __syncthreads();
        for (int t = threadIdx.x; t < L * L; t += blockDim.x)
          jacobi_tile(N, a, cs, sn, r, t / L, t % L);
        for (int t = threadIdx.x; t < N * L; t += blockDim.x)
          jacobi_vec(N, v, cs, sn, r, t / L, t % L);
        __syncthreads();
      }
      done = !__syncthreads_or(changed);
    }
    jacobi_sort(N, a, v);
    for (int t = threadIdx.x; t < N * N; t += blockDim.x) {
      gv[t] = v[t];
      if (t / N == t % N)
        ga[t] = a[t];
    }
    __syncthreads();
    return done;
  }
}
struct JacobiBlock {
  __device__ void sync() { __syncthreads(); }
};
template <bool Coop> static __global__ void large_jacobi(Mem m, int N) {
  if (!m.h->crossing || m.h->error)
    return;
  auto group = [] {
    if constexpr (Coop)
      return cooperative_groups::this_grid();
    else
      return JacobiBlock{};
  }();
  const int L = N / 2 + N % 2;
  size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x,
         stride = size_t(gridDim.x) * blockDim.x;
  double *cs = m.jacobi, *sn = cs + L;
  int *changed = reinterpret_cast<int *>(sn + L);
  for (size_t t = tid; t < size_t(N) * N; t += stride)
    m.vec[t] = t / N == t % N;
  group.sync();
  bool done = false;
  for (int sweep = 0; sweep < 64 && !done; ++sweep) {
    if (!tid)
      *changed = 0;
    group.sync();
    bool local = false;
    for (int r = 0; r < 2 * L - 1; ++r) {
      for (size_t i = tid; i < L; i += stride)
        local |= jacobi_pivot(N, m.mat, cs, sn, r, int(i));
      group.sync();
      for (size_t t = tid; t < size_t(L) * L; t += stride)
        jacobi_tile(N, m.mat, cs, sn, r, int(t / L), int(t % L));
      for (size_t t = tid; t < size_t(N) * L; t += stride)
        jacobi_vec(N, m.vec, cs, sn, r, int(t / L), int(t % L));
      group.sync();
    }
    if (local)
      atomicExch(changed, 1);
    group.sync();
    done = !*changed;
    group.sync();
  }
  if (!blockIdx.x) {
    jacobi_sort(N, m.mat, m.vec);
    if (!done && !threadIdx.x)
      m.h->error = 2;
  }
}
static __global__ void small_warm_solve(Mem m, int N) {
  if (!m.h->crossing || m.h->error)
    return;
  if (!solver_eig<48>(m.mat, m.vec, N) && !threadIdx.x)
    m.h->error = 2;
}
inline cudaError_t launch_warm_solver(Mem m, int N, cudaStream_t stream) {
  if (N <= 48)
    small_warm_solve<<<1, 128, 0, stream>>>(m, N);
  else {
    // Cache only launch geometry, per specialization, device and calling
    // thread. Never cache a device pointer or use the host to inspect PCA
    // state.
    static thread_local int last = -1, blocks = 0;
    int dev;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess)
      return e;
    if (dev != last) {
      int capable = 0, sm = 0, active = 0;
      if ((e = cudaDeviceGetAttribute(&capable, cudaDevAttrCooperativeLaunch,
                                      dev)) != cudaSuccess)
        return e;
      if (capable) {
        if ((e = cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount,
                                        dev)) != cudaSuccess)
          return e;
        if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                 &active, large_jacobi<true>, 256, 0)) != cudaSuccess)
          return e;
      }
      blocks = sm * active;
      last = dev;
    }
    size_t work = (size_t(N) * (N / 2 + N % 2) + 255) / 256;
    int launch_blocks = work < blocks ? int(work) : blocks;
    if (launch_blocks > 1) {
      void *args[] = {&m, &N};
      return cudaLaunchCooperativeKernel((const void *)large_jacobi<true>,
                                         dim3(launch_blocks), dim3(256), args,
                                         0, stream);
    }
    large_jacobi<false><<<1, 256, 0, stream>>>(m, N);
  }
  return cudaGetLastError();
}
// Exactly two MGS passes in feature space, preserving rank decisions in
// singular-value units. Shared reduction broadcasts one dot to every thread.
__device__ inline double burn_sum(double z, double *parts) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int k = 16; k; k /= 2)
    z += __shfl_down_sync(0xffffffff, z, k);
  if (!lane)
    parts[warp] = z;
  __syncthreads();
  if (!warp) {
    z = lane < blockDim.x / 32 ? parts[lane] : 0.;
    for (int k = 16; k; k /= 2)
      z += __shfl_down_sync(0xffffffff, z, k);
    if (!lane)
      parts[0] = z;
  }
  __syncthreads();
  double out = parts[0];
  __syncthreads();
  return out;
}
template <class C>
static __global__ void cooperative_burn_complete(State<C> s, Mem m) {
  if (!m.h->crossing || m.h->error)
    return;
  const int B = s.burn, D = s.d, K = C::k;
  __shared__ double parts[32];
  const double tol =
      sqrt(fmax(0., m.mat[0])) * DBL_EPSILON * 32 * fmax(double(D), double(B));
  int rank = 0, col = 0, axis = 0;
  // raw is unused until online gradient; transposition makes each reduction
  // and its two vector operations contiguous in global memory.
  for (size_t t = threadIdx.x; t < size_t(D) * K; t += blockDim.x)
    if (t % K < B)
      m.raw[(t % K) * D + t / K] = m.seed[t];
  __syncthreads();
  while (rank < K) {
    bool fill = col >= B || col >= K;
    double *v = m.raw + size_t(fill ? rank : col) * D;
    if (fill) {
      if (axis >= D) {
        if (!threadIdx.x)
          m.h->error = 2;
        return;
      }
      for (size_t f = threadIdx.x; f < size_t(D); f += blockDim.x)
        v[f] = (f == axis);
      ++axis;
      __syncthreads();
    } else
      ++col;
    for (int pass = 0; pass < 2; ++pass)
      for (int j = 0; j < rank; ++j) {
        const double *w = m.raw + size_t(j) * D;
        double z = 0;
        for (size_t f = threadIdx.x; f < size_t(D); f += blockDim.x)
          z += w[f] * v[f];
        z = burn_sum(z, parts);
        for (size_t f = threadIdx.x; f < size_t(D); f += blockDim.x)
          v[f] -= z * w[f];
      }
    double norm = 0;
    for (size_t f = threadIdx.x; f < size_t(D); f += blockDim.x)
      norm += v[f] * v[f];
    norm = sqrt(burn_sum(norm, parts));
    if (!(norm > (fill ? 1e-9 : tol)))
      continue;
    double *w = m.raw + size_t(rank++) * D;
    for (size_t f = threadIdx.x; f < size_t(D); f += blockDim.x)
      w[f] = v[f] / norm;
    __syncthreads();
  }
  for (size_t t = threadIdx.x; t < size_t(D) * K; t += blockDim.x)
    m.seed[t] = m.raw[(t % K) * D + t / K];
  double trace = 0;
  for (int j = threadIdx.x; j < B; j += blockDim.x)
    trace += fmax(0., m.mat[size_t(j) * B + j]);
  trace = burn_sum(trace, parts);
  if (!threadIdx.x)
    m.h->next_trace = trace / B;
}

template <int d, int k> __device__ inline bool complete(double *w, int first) {
  size_t K = k;
  int axis = 0;
  for (int c = first; c < k; ++c) {
    bool found = false;
    while (axis < d && !found) {
      int j = axis++;
      for (int i = 0; i < d; ++i)
        w[i * K + c] = (i == j);
      for (int pass = 0; pass < 2; ++pass)
        for (int l = 0; l < c; ++l) {
          double dot = 0;
          for (int i = 0; i < d; ++i)
            dot += w[i * K + l] * w[i * K + c];
          for (int i = 0; i < d; ++i)
            w[i * K + c] -= dot * w[i * K + l];
        }
      double norm = 0;
      for (int i = 0; i < d; ++i)
        norm += w[i * K + c] * w[i * K + c];
      if (norm > 1e-18) {
        found = true;
        double f = rsqrt(norm);
        for (int i = 0; i < d; ++i)
          w[i * K + c] *= f;
      }
    }
    if (!found)
      return false;
  }
  return true;
}
static __global__ void reset_control(Control *h, int d, int burn) {
  *h = {};
  h->initialized_d = d;
  h->initialized_burn = burn;
  h->min_nonzero_row_peak = h->min_ns_gerschgorin = DBL_MAX;
}
} // namespace detail
/** @brief Bind the packed shape and reset the caller-owned workspace on stream.
 */
template <class C>
inline cudaError_t initialize(State<C> &s, cudaStream_t stream = nullptr) {
  if (!detail::valid_config(s))
    return cudaErrorInvalidValue;
  detail::reset_control<<<1, 1, 0, stream>>>(detail::Mem(s).h, s.d, s.burn);
  auto e = cudaGetLastError();
  if (e == cudaSuccess) {
    s.initialized_d = s.d;
    s.initialized_burn = s.burn;
  }
  return e;
}
namespace detail {
template <class C> static __global__ void clear_warning_mask(State<C> s) {
  if (bound(s))
    Mem(s).h->warnings = WARN_NONE;
}
} // namespace detail
/** @brief Clear the warning mask on stream without resetting cumulative
 * diagnostics. A stale descriptor cannot clear a differently shaped instance. */
template <class C>
inline cudaError_t clear_warnings(State<C> s, cudaStream_t stream = nullptr) {
  if (!detail::valid(s))
    return cudaErrorInvalidValue;
  detail::clear_warning_mask<<<1, 1, 0, stream>>>(s);
  return cudaGetLastError();
}
/** @brief Synchronize stream and copy the control snapshot to host; optionally
 * consume its mask. */
template <class C>
inline cudaError_t pull_diagnostics(const State<C> &s, Diagnostics *out,
                                    bool clear = true,
                                    cudaStream_t stream = nullptr) {
  if (!detail::valid(s) || !out)
    return cudaErrorInvalidValue;
  detail::Control h;
  auto e = cudaMemcpyAsync(&h, s.workspace, sizeof(h), cudaMemcpyDeviceToHost,
                           stream);
  if (e != cudaSuccess || (e = cudaStreamSynchronize(stream)) != cudaSuccess)
    return e;
  if (h.initialized_d != s.d || h.initialized_burn != s.burn)
    return cudaErrorInvalidValue;
  *out = {h.error,
          h.warnings,
          h.fallback_count,
          h.max_abs_centered,
          h.min_nonzero_row_peak,
          h.min_ns_gerschgorin,
          h.seen,
          h.updates,
          h.version,
          h.last_proj_energy,
          h.last_total_energy};
  if (clear && (e = clear_warnings(s, stream)) == cudaSuccess)
    e = cudaStreamSynchronize(stream);
  return e;
}

namespace detail {

__device__ inline int rank_of(const double *a, int n, int limit, int scale) {
  int r = 0;
  double tol = fmax(0., a[0]) * 32 * DBL_EPSILON * scale;
  while (r < limit && r < n && a[size_t(r) * n + r] > tol)
    ++r;
  return r;
}
// Inside stream_pca::detail, after solver_eig. Dedicated partial planes never
// overlap the live burn eigensystem, crossing seed, or candidate trial.
constexpr int polar_groups = 32;
template<int K> constexpr int polar_threads = K <= 2 ? 32 : K <= 8 ? 64 : K <= 32 ? 256 : 128;
enum class PolarInput { online, mixed, correlation };

template<PolarInput Mode, class C>
static __global__ void split_d_parts(State<C> s, Mem m) {
  constexpr int K = C::k, T = K <= 8 ? 8 : 16;
  constexpr bool corr = Mode == PolarInput::correlation;
  if (m.h->error || (Mode == PolarInput::online ? !m.h->online : !m.h->publishing)) return;
  const int g = blockIdx.x;
  const size_t begin = size_t(s.d)*g/polar_groups, end = size_t(s.d)*(g+1)/polar_groups;
  constexpr size_t KK = size_t(K)*K;
  double *out = m.gram_parts + size_t(g)*KK;
  // Small K: one warp per dot, contiguous feature rows; no idle inner loop.
  if constexpr (K <= 2) {
    int i = threadIdx.x/32, lane = threadIdx.x%32, a=i/K, b=i%K;
    if(i>=K*K || (!corr && b<a)) return;
    double z=0., l=0.;
    for(size_t f=begin+lane; f<end; f+=32) {
      double x = corr ? m.learn[f*K+a] : m.raw[f*K+a];
      z += x*(corr ? double(m.display[f*K+b]) : m.raw[f*K+b]);
      if(corr && s.alpha==1. && b>=a) l += x*m.learn[f*K+b];
    }
    for(int d=16; d; d/=2) { z+=__shfl_down_sync(~0u,z,d); l+=__shfl_down_sync(~0u,l,d); }
    if(!lane) {
      out[i]=z; if(!corr) out[b*K+a]=z;
      if(corr && s.alpha==1. && b>=a) out[polar_groups*KK+i]=out[polar_groups*KK+b*K+a]=l;
    }
  } else {
    // Coalesced feature-major panel loads, padded shared strides. Each
    // thread owns an output pair for the full slice (upper triangle for Gram).
    constexpr int F=16;
    __shared__ double x[F][T+1], y[F][T+1], w[F][T+1];
    const int tid=threadIdx.x, pr=int(blockIdx.y)*T, qr=int(blockIdx.z)*T;
    if(!corr && qr<pr) return;
    const int a=pr+tid/T, b=qr+tid%T;
    double z=0., l=0.;
    for(size_t f0=begin; f0<end; f0+=F) {
      for(int t=tid; t<F*T; t+=blockDim.x) {
        size_t f=f0+t/T; int c=t%T;
        x[t/T][c]=(f<end && pr+c<K) ? (corr ? m.learn[f*K+pr+c] : m.raw[f*K+pr+c]) : 0.;
        y[t/T][c]=(f<end && qr+c<K) ? (corr ? double(m.display[f*K+qr+c]) : m.raw[f*K+qr+c]) : 0.;
        if(corr && s.alpha==1.) w[t/T][c]=(f<end && qr+c<K) ? m.learn[f*K+qr+c] : 0.;
      }
      __syncthreads();
      if(a<K && b<K && (corr || b>=a)) {
        #pragma unroll
        for(int j=0;j<F;++j) {
          double u=x[j][tid/T]; z+=u*y[j][tid%T];
          if(corr && s.alpha==1. && b>=a) l+=u*w[j][tid%T];
        }
      }
      __syncthreads();
    }
    if(a<K && b<K && (corr || b>=a)) {
      out[size_t(a)*K+b]=z; if(!corr) out[size_t(b)*K+a]=z;
      if(corr && s.alpha==1. && b>=a) out[polar_groups*KK+size_t(a)*K+b]=out[polar_groups*KK+size_t(b)*K+a]=l;
    }
  }
}
template<PolarInput Mode,class C> inline cudaError_t launch_parts(State<C> s, Mem m, cudaStream_t st) {
  constexpr int K=C::k,T=K<=8?8:16, tiles=(K-1)/T+1;
  split_d_parts<Mode><<<dim3(polar_groups,tiles,tiles),K<=2 ? 32*K*K : T*T,0,st>>>(s,m);
  return cudaGetLastError();
}
template<int K> __device__ inline double gather_parts(const double *parts,size_t i) {
  double z=0.; for(int g=0;g<polar_groups;++g) z+=parts[size_t(g)*K*K+i]; return z;
}
template<int K> __device__ inline double polar_product(const double *a,const double *b,size_t i) {
  const size_t row=i/K*K,col=i%K; double z=0.;
  for(int j=0;j<K;++j) z+=a[row+j]*b[size_t(j)*K+col];
  return z;
}
// A single thread owns all NS diagnostic updates per fallback. All calls on
// a state are stream-ordered; unrelated dot-kernel warning bits are sticky.
__device__ inline void ns_fallback(Mem m,unsigned bit,double lo) {
  if(!threadIdx.x) {
    atomicOr(&m.h->warnings,bit); atomicAdd(&m.h->fallback_count,1u);
    m.h->min_ns_gerschgorin=fmin(m.h->min_ns_gerschgorin,lo);
  }
}
template<int K> __device__ inline bool coupled_ns(Mem m) {
  constexpr size_t KK=size_t(K)*K;
  __shared__ double scale, lower;
  // Keep NS and the fallback eigensolver together below 48 KiB. Non-menu
  // large K uses the now-dead split planes, not unbounded shared arrays.
  __shared__ double buf[K<=32 ? 3*KK : 1];
  double *y=K<=32 ? buf : m.gram_parts,*z=y+KK,*e=z+KK;
  int t=threadIdx.x;
  if(!t) { double s=0.; for(int j=0;j<K;++j) s+=m.mat[size_t(j)*K+j]/K; scale=s; }
  __syncthreads();
  bool bad=!(scale>0. && isfinite(scale));
  for(size_t i=t;i<KK;i+=blockDim.x) { y[i]=m.mat[i]/scale; z[i]=(i/K==i%K); }
  __syncthreads();
  for(int a=t;a<K;a+=blockDim.x) {
    double r=0.; for(int b=0;b<K;++b) if(a!=b) r+=fabs(y[size_t(a)*K+b]);
    double d=y[size_t(a)*K+a]; e[a]=isfinite(d-r)?d-r:-DBL_MAX;
    bad|=!(d-r>=.15 && d+r<=2.20);
  }
  const int domain=__syncthreads_or(bad);
  if(!t) { double l=e[0]; for(int a=1;a<K;++a) l=fmin(l,e[a]); lower=l; }
  __syncthreads();
  if(domain) { ns_fallback(m,WARN_FAST_NS_DOMAIN_FALLBACK,lower); return false; }
  for(int iter=0;iter<6;++iter) {
    for(size_t i=t;i<KK;i+=blockDim.x) e[i]=.5*(3.*(i/K==i%K)-polar_product<K>(z,y,i));
    __syncthreads();
    if constexpr(K<=32) {
      constexpr int N=(KK+polar_threads<K>-1)/polar_threads<K>;
      double yn[N],zn[N];
      #pragma unroll
      for(int n=0;n<N;++n) { size_t i=t+n*polar_threads<K>; if(i<KK) { yn[n]=polar_product<K>(y,e,i); zn[n]=polar_product<K>(e,z,i); } }
      __syncthreads();
      #pragma unroll
      for(int n=0;n<N;++n) { size_t i=t+n*polar_threads<K>; if(i<KK) { y[i]=yn[n];z[i]=zn[n]; } }
    } else {
      double *yn=e+KK,*zn=yn+KK;
      for(size_t i=t;i<KK;i+=blockDim.x) { yn[i]=polar_product<K>(y,e,i); zn[i]=polar_product<K>(e,z,i); }
      __syncthreads();
      for(size_t i=t;i<KK;i+=blockDim.x) { y[i]=yn[i];z[i]=zn[i]; }
    }
    __syncthreads();
  }
  bad=false;
  for(size_t i=t;i<KK;i+=blockDim.x) {
    double v=polar_product<K>(z,y,i); bad|=!(fabs(v-(i/K==i%K))<=1e-10 && isfinite(z[i]/sqrt(scale)));
  }
  if(__syncthreads_or(bad)) { ns_fallback(m,WARN_FAST_NS_RESIDUAL_FALLBACK,lower); return false; }
  for(size_t i=t;i<KK;i+=blockDim.x) m.rot[i]=z[i]/sqrt(scale);
  return true;
}

template<int K,bool Online> static __global__ void split_polar_solve(Mem m) {
  if(m.h->error || (Online ? !m.h->online : !m.h->publishing)) return;
  constexpr size_t KK=size_t(K)*K;
  for(size_t i=threadIdx.x;i<KK;i+=blockDim.x) m.mat[i]=gather_parts<K>(m.gram_parts,i);
  __syncthreads();
  if constexpr(K==1) {
    if(!threadIdx.x) { double x=m.mat[0]; if(x>0. && isfinite(x)) m.rot[0]=rsqrt(x); else m.h->error=2; }
  } else if constexpr(K==2) {
    if(!threadIdx.x) {
      double scale=fmax(m.mat[0],m.mat[3]);
      double a=m.mat[0]/scale,b=m.mat[1]/scale,c=m.mat[3]/scale,h=sqrt(fma(a,c,-b*b));
      double den=h*sqrt(a+c+2*h)*sqrt(scale);
      if(!(h>sqrt(sqrt(DBL_EPSILON))*(a+c) && den>0. && isfinite(den))) m.h->error=2;
      else { m.rot[0]=(c+h)/den; m.rot[1]=m.rot[2]=-b/den; m.rot[3]=(a+h)/den; }
    }
  } else {
#if STREAM_PCA_FAST_PATH
    if(coupled_ns<K>(m)) return;
#endif
    if(!solver_eig<K>(m.mat,m.vec) || !(m.mat[KK-1]>m.mat[0]*sqrt(DBL_EPSILON)) || !isfinite(m.mat[0])) {
      if(!threadIdx.x) m.h->error=2;
      return;
    }
    for(size_t i=threadIdx.x;i<KK;i+=blockDim.x) {
      double z=0.; for(int j=0;j<K;++j) z+=m.vec[i/K*K+j]*rsqrt(m.mat[size_t(j)*K+j])*m.vec[(i%K)*K+j];
      m.rot[i]=z;
    }
  }
}
template<bool Online,class C> inline cudaError_t launch_polar(State<C> s,cudaStream_t st) {
  Mem m(s); auto err=launch_parts<Online ? PolarInput::online : PolarInput::mixed>(s,m,st);
  if(err!=cudaSuccess) return err;
  split_polar_solve<C::k,Online><<<1,polar_threads<C::k>,0,st>>>(m);
  return cudaGetLastError();
}

// Normalize the left singular vectors from H*v themselves, not from the
// squared spectrum: forming H^T H loses relative accuracy near rank loss.
// Reorthogonalize only when the inexpensive parallel Gram check flags it.
template<int K> __device__ inline bool repair_left(Mem m,int rank) {
  for(int c=0;c<rank;++c) {
    for(int pass=0;pass<2;++pass) for(int j=0;j<c;++j) {
      double z=0.; for(int a=0;a<K;++a) z+=m.rot[size_t(a)*K+j]*m.rot[size_t(a)*K+c];
      for(int a=0;a<K;++a) m.rot[size_t(a)*K+c]-=z*m.rot[size_t(a)*K+j];
    }
    double n=0.; for(int a=0;a<K;++a) n=hypot(n,m.rot[size_t(a)*K+c]);
    if(!(n>0. && isfinite(n))) return false;
    for(int a=0;a<K;++a) m.rot[size_t(a)*K+c]/=n;
  }
  return complete<K,K>(m.rot,rank);
}
// Once H^T H cannot resolve its tail, diagonalize H*V directly using
// one-sided Jacobi. Keep the right factor paired with each column (including
// its sign); never silently replace a resolved reflection by identity.
template<int K> __device__ inline bool refine_svd_tail(Mem m) {
  constexpr int L=(K+1)/2;
  for(int sweep=0;sweep<64;++sweep) {
    bool changed=false;
    for(int r=0;r<2*L-1;++r) {
      for(int pair=threadIdx.x;pair<L;pair+=blockDim.x) {
        int p,q; jacobi_pair(K,r,pair,p,q); if(p>=K || q>=K) continue;
        double a=0.,b=0.,c=0.;
        for(int f=0;f<K;++f) { double x=m.rot[size_t(f)*K+p],y=m.rot[size_t(f)*K+q]; a+=x*x;b+=y*y;c+=x*y; }
        if(fabs(c)<=16.*K*DBL_EPSILON*sqrt(a)*sqrt(b) || c==0.) continue;
        double delta=(b-a)*.5, u=copysign(1.,delta)*c/(fabs(delta)+hypot(delta,c));
        double co=rsqrt(1.+u*u),si=co*u;
        for(int f=0;f<K;++f) {
          size_t j=size_t(f)*K; double x=m.rot[j+p],y=m.rot[j+q];
          m.rot[j+p]=co*x-si*y; m.rot[j+q]=si*x+co*y;
          x=m.vec[j+p]; y=m.vec[j+q]; m.vec[j+p]=co*x-si*y; m.vec[j+q]=si*x+co*y;
        }
        changed=true;
      }
      __syncthreads();
    }
    if(!__syncthreads_or(changed)) return true;
  }
  return false;
}
template<int K> static __global__ void split_align_solve(Mem m,bool direct) {
  if(m.h->error || !m.h->publishing) return;
  constexpr size_t KK=size_t(K)*K;
  const int t=threadIdx.x;
  bool bad=false;
  for(size_t i=t;i<KK;i+=blockDim.x) { m.cross[i]=gather_parts<K>(m.gram_parts,i); bad|=!isfinite(m.cross[i]); }
  if(__syncthreads_or(bad)) { if(!t) m.h->error=2; return; }
  if constexpr(K<=2) {
    if(!t) {
      if constexpr(K==1) {
        m.tm[0]=fmin(1.,fabs(m.cross[0])); m.cross[0]=m.cross[0]<0. ? -1. : 1.;
      } else {
        double a=m.cross[0],b=m.cross[1],c=m.cross[2],d=m.cross[3];
        double plus=hypot(a+d,c-b),minus=hypot(a-d,c+b);
        // The larger objective chooses O(2), NOT SO(2). The singular
        // values are (plus+minus)/2 and |det H|/sigma_max.
        double hi=.5*(plus+minus),det=fma(a,d,-b*c)+fma(-b,c,b*c);
        m.tm[0]=fmin(1.,hi); m.tm[1]=fmin(1.,hi>0. ? fabs(det)/hi : 0.);
        bool reflect=minus>plus; double norm=reflect ? minus : plus;
        double u=norm>0. ? (reflect ? a-d : a+d)/norm : 1.;
        double v=norm>0. ? (reflect ? c+b : c-b)/norm : 0.;
        m.cross[0]=u; m.cross[1]=reflect?v:-v; m.cross[2]=v; m.cross[3]=reflect?-u:u;
      }
    }
  } else {
    for(size_t i=t;i<KK;i+=blockDim.x) {
      double z=0.; for(int a=0;a<K;++a) z+=m.cross[size_t(a)*K+i/K]*m.cross[size_t(a)*K+i%K];
      m.mat[i]=z;
    }
    __syncthreads();
    if(!solver_eig<K>(m.mat,m.vec)) { if(!t) m.h->error=2; return; }
    // Recompute sigma via ||H v||, avoiding the roundoff floor of sqrt(lambda).
    for(size_t i=t;i<KK;i+=blockDim.x) m.rot[i]=polar_product<K>(m.cross,m.vec,i);
    __syncthreads();
    const bool weak=m.mat[KK-1]<=32.*K*DBL_EPSILON*fmax(0.,m.mat[0]);
    if(weak && !refine_svd_tail<K>(m)) { if(!t) m.h->error=2; return; }
    for(int c=t;c<K;c+=blockDim.x) {
      double n=0.; for(int a=0;a<K;++a) n=hypot(n,m.rot[size_t(a)*K+c]);
      m.tm[c]=fmin(1.,n); if(n>0.) for(int a=0;a<K;++a) m.rot[size_t(a)*K+c]/=n;
    }
    __syncthreads();
    if(weak && !t) for(int c=0;c<K-1;++c) {
      int p=c; for(int j=c+1;j<K;++j) if(m.tm[j]>m.tm[p]) p=j;
      if(p!=c) {
        double n=m.tm[p]; m.tm[p]=m.tm[c];m.tm[c]=n;
        for(int f=0;f<K;++f) {
          size_t i=size_t(f)*K; n=m.rot[i+p];m.rot[i+p]=m.rot[i+c];m.rot[i+c]=n;
          n=m.vec[i+p];m.vec[i+p]=m.vec[i+c];m.vec[i+c]=n;
        }
      }
    }
    __syncthreads();
    int rank=0;
    while(rank<K && m.tm[rank]>16.*K*DBL_EPSILON*m.tm[0]) ++rank;
    bool repair=rank<K;
    for(size_t i=t;i<KK && !repair;i+=blockDim.x) {
      double z=0.; for(int a=0;a<K;++a) z+=m.rot[size_t(a)*K+i/K]*m.rot[size_t(a)*K+i%K];
      repair|=!(fabs(z-(i/K==i%K))<=2e-13);
    }
    if(__syncthreads_or(repair) && !t && !repair_left<K>(m,rank)) m.h->error=2;
    __syncthreads();
    if(m.h->error) return;
    for(size_t i=t;i<KK;i+=blockDim.x) {
      double z=0.; for(int j=0;j<K;++j) z+=m.rot[i/K*K+j]*m.vec[(i%K)*K+j];
      m.cross[i]=z;
    }
  }
  __syncthreads();
  if(!t) {
    // Small unresolved singular values can arrive out of order after H^T H.
    for(int i=1;i<K;++i) { double v=m.tm[i]; int j=i; while(j>0 && m.tm[j-1]<v) {m.tm[j]=m.tm[j-1];--j;} m.tm[j]=v; }
    double d=0.; for(int j=0;j<K;++j) d+=1.-m.tm[j]*m.tm[j]; m.h->next_drift=2*d;
  }
  if(!direct) return;
  // Verify the ACTUAL candidate Gram R^T (L^T L) R before allowing
  // any persistent writes. A failed check leaves the previous snapshot intact.
  for(size_t i=t;i<KK;i+=blockDim.x) m.mat[i]=gather_parts<K>(m.gram_parts+polar_groups*KK,i);
  __syncthreads();
  for(size_t i=t;i<KK;i+=blockDim.x) m.rot[i]=polar_product<K>(m.mat,m.cross,i);
  __syncthreads();
  for(size_t i=t;i<KK;i+=blockDim.x) {
    double z=0.; for(int j=0;j<K;++j) z+=m.cross[size_t(j)*K+i/K]*m.rot[size_t(j)*K+i%K];
    bad|=!(fabs(z-(i/K==i%K))<=5e-9);
  }
  if(__syncthreads_or(bad) && !t) m.h->error=2;
}
template<class C> inline cudaError_t launch_alignment(State<C> s,cudaStream_t st) {
  Mem m(s); auto e=launch_parts<PolarInput::correlation>(s,m,st); if(e!=cudaSuccess) return e;
  split_align_solve<C::k><<<1,polar_threads<C::k>,0,st>>>(m,s.alpha==1.);
  return cudaGetLastError();
}
template<class C> static __global__ void commit_direct(State<C> s,Mem m) {
  if(m.h->error || !m.h->publishing) return;
  constexpr size_t K=C::k;
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size_t(s.d)*K;i+=size_t(gridDim.x)*blockDim.x) {
    double z=0.; for(int j=0;j<K;++j) z+=m.learn[i/K*K+j]*m.cross[size_t(j)*K+i%K];
    m.display[i]=float(z); if(i<size_t(s.d)) m.dm[i]=m.lm[i]; if(i<K) m.angles[i]=m.tm[i];
  }
}
template<class C> inline cudaError_t launch_direct(State<C> s,cudaStream_t st) {
  commit_direct<<<grid(size_t(s.d)*C::k),128,0,st>>>(s,Mem(s));
  return cudaGetLastError();
}

} // namespace detail
namespace train_stage {
/** @brief Train stage: begin. Call once per logical element (see train for
 * extent and order). */
template <class C, bool Warm>
__device__ inline void begin(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t B = s.burn;
  const int b = s.rows;
  m.h->publishing = m.h->fast_dot_fallback = 0;
  if (!detail::bound(s) || m.h->seen > ULLONG_MAX - unsigned(b)) {
    m.h->prefix = m.h->online = m.h->crossing = 0;
    m.h->error = 2;
    return;
  }
  if (Warm && m.h->seen) {
    m.h->prefix = m.h->crossing = m.h->online = 0;
    m.h->error = 4;
    return;
  }
  m.h->error = 0;
  m.h->prefix =
      m.h->seen >= B ? 0 : int(fmin(double(b), double(B - m.h->seen)));
  m.h->online = b - m.h->prefix;
  if (m.h->online && m.h->updates == ULLONG_MAX) {
    m.h->prefix = m.h->online = m.h->crossing = 0;
    m.h->error = 2;
    return;
  }
  m.h->crossing = m.h->prefix && m.h->seen + m.h->prefix == B;
}

/** @brief Train stage: collect. Call once per logical element (see train for
 * extent and order). */
template <class C>
__device__ inline void collect(State<C> s, size_t i, const float *x) {
  detail::Mem m(s);
  const size_t D = s.d;
  if (!m.h->prefix && !m.h->online)
    return;
  double v = x[i];
  if (!isfinite(v)) {
    atomicExch(&m.h->error, 1);
    return;
  }
  if (i / D < size_t(m.h->prefix))
    m.burnx[m.h->seen * D + i] = v;
}

/** @brief Train stage: burn mean. Call once per logical element (see train
 * for extent and order). */
template <class C> __device__ inline void burn_mean(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t D = s.d, B = s.burn;
  if (!m.h->crossing || m.h->error)
    return;
  double sum = 0;
  for (size_t j = 0; j < B; ++j)
    sum += m.burnx[j * D + i];
  m.sm[i] = sum / B;
}

/** @brief Train stage: burn gram. Call once per logical element (see train
 * for extent and order). */
template <class C> __device__ inline void burn_gram(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t D = s.d, B = s.burn;
  if (!m.h->crossing || m.h->error)
    return;
  size_t p = i / B, q = i % B;
  if (q > p)
    return;
  double sum = 0;
  for (size_t j = 0; j < D; ++j)
    sum += (m.burnx[p * D + j] - m.sm[j]) * (m.burnx[q * D + j] - m.sm[j]);
  m.mat[i] = m.mat[q * B + p] = sum;
}

/** @brief Train stage: burn lift. Call once per logical element (see train
 * for extent and order). */
template <class C> __device__ inline void burn_lift(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t D = s.d, K = C::k, B = s.burn;
  if (!m.h->crossing || m.h->error)
    return;
  size_t f = i / K, c = i % K;
  if (c >= B)
    return;
  double v = 0;
  for (size_t j = 0; j < B; ++j)
    v += (m.burnx[j * D + f] - m.sm[f]) * m.vec[j * B + c];
  m.seed[i] = v; // Test rank in singular-value units, not squared Gram units.
}

/** @brief Train stage: step. Call once per logical element (see train for
 * extent and order). */
template <class C> __device__ inline void step(State<C> s, size_t i) {
  detail::Mem m(s);

  if (m.h->error || !m.h->online)
    return;
  double sum = 0, peak = 0;
  int n = m.h->online;
  for (int j = 0; j < n; ++j) {
    sum += m.energy[j];
    peak = fmax(peak, m.energy[j]);
  }
  double old = m.h->crossing ? m.h->next_trace : m.h->trace;
  double a = -expm1(n * log(s.gamma));
  m.h->next_trace = (1 - a) * old + a * sum / n;
  m.h->next_eta =
      fmin(s.step / (m.h->next_trace + s.epsilon), s.cap / (peak + s.epsilon));
}

/** @brief Train stage: gram. Call once per logical element (see train for
 * extent and order). */
template <class C> __device__ inline void gram(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t D = s.d, K = s.k;
  if (m.h->error || !m.h->online)
    return;
  size_t p = i / K, q = i % K;
  double z = 0;
  for (size_t f = 0; f < D; ++f)
    z += m.raw[f * K + p] * m.raw[f * K + q];
  m.mat[i] = z;
}

/** @brief Train stage: retract. Call once per logical element (see train
 * for extent and order). */
template <class C> __device__ inline void retract(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t K = s.k;
  if (m.h->error || !m.h->online)
    return;
  double z = 0;
  for (size_t j = 0; j < K; ++j)
    z += m.raw[i / K * K + j] * m.rot[j * K + i % K];
  m.trial[i] = z;
}

/** @brief Train stage: commit. Call once per logical element (see train for
 * extent and order). */
template <class C> __device__ inline void commit(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t D = s.d;
  if (m.h->error)
    return;
  if (m.h->crossing) {
    m.display[i] = m.seed[i];
    if (i < size_t(s.k))
      m.angles[i] = 1.;
    if (i < D)
      m.dm[i] = m.sm[i];
  }
  if (m.h->crossing || m.h->online) {
    m.learn[i] = m.h->online ? m.trial[i] : m.seed[i];
    if (i < D)
      m.lm[i] = m.h->online ? m.tm[i] : m.sm[i];
  }
}

/** @brief Train stage: metadata. Call once per logical element (see train
 * for extent and order). */
template <class C> __device__ inline void metadata(State<C> s, size_t i) {
  detail::Mem m(s);

  if (m.h->error)
    return;
  if (m.h->crossing)
    m.h->version = 1;
  if (m.h->crossing || m.h->online)
    m.h->trace = m.h->next_trace;
  if (m.h->online)
    m.h->eta = m.h->next_eta;
  m.h->seen += s.rows;
  if (m.h->online) {
    ++m.h->updates;
    if (s.publish_every > 0 && m.h->updates % s.publish_every == 0) {
      // Training is committed. Reject an exhausted version before touching the display.
      if (m.h->version == ULLONG_MAX)
        m.h->error = 5;
      else
        m.h->publishing = 1;
    }
  }
}

} // namespace train_stage
namespace detail {
template <class T> __device__ inline T matrix_warp_sum(T x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x += __shfl_down_sync(~0u, x, i);
  return x;
}
__device__ inline double matrix_warp_peak(double x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = fmax(x, __shfl_down_sync(~0u, x, i));
  return __shfl_sync(~0u, x, 0);
}
template <class C> __device__ inline unsigned matrix_warning(State<C> s, double peak) {
  return peak > s.fast_max_abs ? WARN_FAST_EXTREME_LARGE :
         peak > 0 && peak < s.fast_min_abs ? WARN_FAST_EXTREME_SMALL : WARN_NONE;
}
__device__ inline void matrix_report(Mem m, unsigned bit, double peak, bool training) {
  atomicOr(&m.h->warnings, bit);
  atomicAdd(&m.h->fallback_count, 1u);
  // Positive finite doubles sort in the same order as their unsigned bits.
  auto bits = static_cast<unsigned long long>(__double_as_longlong(peak));
  atomicMax(reinterpret_cast<unsigned long long*>(&m.h->max_abs_centered), bits);
  atomicMin(reinterpret_cast<unsigned long long*>(&m.h->min_nonzero_row_peak), bits);
  if (training) atomicExch(&m.h->fast_dot_fallback, 1);
}
// A range window alone does not bound cancellation. Retry severely cancelled
// dots without generating an amplitude warning or slowing the whole batch.
__device__ inline bool matrix_cancel(double value, double scale) {
  return fabs(value) < 3e-5 * scale || !isfinite(value);
}
template <class W> __device__ inline double matrix_exact_col(const float *x, const double *mu,
    const W *w, int d, int k, int c) {
  double z = 0;
  for (int f = 0; f < d; ++f) z = fma(double(x[f])-mu[f], double(w[size_t(f)*k+c]), z);
  return z;
}
template <bool Train, class C, class W>
__device__ inline void matrix_narrow(State<C> s, Mem m, const float *x, const double *mu,
    const W *w, int rows, float *coords) {
  constexpr int K=C::k;
  size_t r=size_t(blockIdx.x)*4+threadIdx.x/32;
  if (r>=rows) return;
  x += r*s.d;
  int lane=threadIdx.x&31;
  using Acc = typename std::conditional<STREAM_PCA_FAST_PATH != 0,float,double>::type;
  Acc z[K]={}; double e=0, peak=0;
  for (size_t f=lane; f<s.d; f+=32) {
    double v=double(x[f])-mu[f]; e=fma(v,v,e);
    if constexpr (STREAM_PCA_FAST_PATH) peak=fmax(peak,fabs(v));
#pragma unroll
    for (int c=0; c<K; ++c) {
      if constexpr (STREAM_PCA_FAST_PATH) z[c]=fmaf(float(v),float(w[f*K+c]),z[c]);
      else z[c]=fma(v,double(w[f*K+c]),z[c]);
    }
  }
  e=__shfl_sync(~0u,matrix_warp_sum(e),0);
  unsigned extreme=0;
  if constexpr (STREAM_PCA_FAST_PATH) {
    peak=matrix_warp_peak(peak); extreme=matrix_warning(s,peak);
    if (!lane && extreme) matrix_report(m,extreme,peak,Train);
  }
  if (!lane) m.energy[r]=e;
#pragma unroll
  for (int c=0; c<K; ++c) {
    double y=__shfl_sync(~0u,matrix_warp_sum(z[c]),0);
    if constexpr (STREAM_PCA_FAST_PATH) {
      if (extreme || matrix_cancel(y,sqrt(e))) {
        y=0;
        for (size_t f=lane; f<s.d; f+=32) y=fma(double(x[f])-mu[f],double(w[f*K+c]),y);
        y=matrix_warp_sum(y);
      }
    }
    if (!lane) { m.y[r*K+c]=y; if (!Train) coords[r*K+c]=float(y); }
  }
}

template <bool Train, class C, class W>
__device__ inline void matrix_tiled(State<C> s, Mem m, const float *x, const double *mu,
    const W *w, int rows, float *coords) {
  constexpr int K=C::k,T=K<=8 ? 8 : 32, N=T/8, nk=1+(K-1)/T;
  using Acc=typename std::conditional<STREAM_PCA_FAST_PATH != 0,float,double>::type;
  __shared__ Acc vtile[16][33], wtile[32][T+1];
  __shared__ double smu[32], row_scale[16];
  __shared__ unsigned flags[16];
  const int tid=threadIdx.x,lane=tid&31,warp=tid/32, sub=tid/T;
  const size_t tiles=((size_t(rows)+15)/16)*nk;
  for (size_t tile=blockIdx.x; tile<tiles; tile+=gridDim.x) {
    size_t row0=tile/nk*16; int col0=int(tile%nk)*T, col=col0+tid%T;
    Acc z[N]={}; double e[4]={}, peak[4]={};
    for (size_t f0=0; f0<s.d; f0+=32) {
      size_t f=f0+lane;
      if (!warp) smu[lane]=f<s.d ? mu[f] : 0.;
      for (int idx=tid; idx<32*T; idx+=128) {
        int j=idx/T, a=idx%T;
        wtile[j][a]=f0+j<s.d && col0+a<K ? Acc(w[(f0+j)*K+col0+a]) : 0;
      }
      __syncthreads();
#pragma unroll
      for (int i=0; i<4; ++i) {
        int rr=4*warp+i; size_t r=row0+rr;
        double v=r<rows && f<s.d ? double(x[r*s.d+f])-smu[lane] : 0.;
        vtile[rr][lane]=Acc(v);
        if (STREAM_PCA_FAST_PATH || !col0) e[i]=fma(v,v,e[i]);
        if constexpr (STREAM_PCA_FAST_PATH) peak[i]=fmax(peak[i],fabs(v));
      }
      __syncthreads();
#pragma unroll
      for (int j=0; j<32; ++j) {
        Acc a=wtile[j][tid%T];
#pragma unroll
        for (int i=0;i<N;++i) {
          if constexpr (STREAM_PCA_FAST_PATH) z[i]=fmaf(vtile[sub*N+i][j],a,z[i]);
          else z[i]=fma(vtile[sub*N+i][j],a,z[i]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int i=0;i<4;++i) {
      int rr=4*warp+i;
      if (STREAM_PCA_FAST_PATH || !col0) e[i]=matrix_warp_sum(e[i]);
      if constexpr (STREAM_PCA_FAST_PATH) peak[i]=matrix_warp_peak(peak[i]);
      if (!lane) {
        if constexpr (STREAM_PCA_FAST_PATH) {
          row_scale[rr]=sqrt(e[i]); flags[rr]=matrix_warning(s,peak[i]);
          if (!col0 && flags[rr]) matrix_report(m,flags[rr],peak[i],Train);
        }
        if (!col0 && row0+rr<rows) m.energy[row0+rr]=e[i];
      }
    }
    __syncthreads();
#pragma unroll
    for (int i=0;i<N;++i) {
      int rr=sub*N+i; size_t r=row0+rr;
      if (r<rows && col<K) {
        double y=z[i];
        if constexpr (STREAM_PCA_FAST_PATH) {
          if (flags[rr] || matrix_cancel(y,row_scale[rr]))
            y=matrix_exact_col(x+r*s.d,mu,w,s.d,K,col);
        }
        m.y[r*K+col]=y; if (!Train) coords[r*K+col]=float(y);
      }
    }
    __syncthreads();
  }
}
template <bool Train, class C>
static __global__ void matrix_dots(State<C> s,const float *x,float *coords) {
  Mem m(s); if (m.h->error) return;
  int rows=Train ? m.h->online : s.rows;
  if (!rows) return;
  if constexpr (Train) {
    x+=size_t(m.h->prefix)*s.d;
    auto mu=m.h->crossing ? m.sm : m.lm; auto w=m.h->crossing ? m.seed : m.learn;
    if constexpr (C::k<=2) matrix_narrow<true>(s,m,x,mu,w,rows,coords);
    else matrix_tiled<true>(s,m,x,mu,w,rows,coords);
  } else {
    if constexpr (C::k<=2) matrix_narrow<false>(s,m,x,m.dm,m.display,rows,coords);
    else matrix_tiled<false>(s,m,x,m.dm,m.display,rows,coords);
  }
}
template <class C> inline int matrix_blocks(State<C> s) {
  if constexpr(C::k<=2) return 1+(s.rows-1)/4;
  size_t tiles=((size_t(s.rows)+15)/16)*(1+(C::k-1)/32);
  return int(tiles>65535 ? 65535 : tiles);
}
} // namespace detail
namespace train_stage {
template <class C> inline cudaError_t launch_scores(State<C> s,const float *x,cudaStream_t stream) {
  detail::matrix_dots<true><<<detail::matrix_blocks(s),128,0,stream>>>(s,x,nullptr);
  return cudaGetLastError();
}
template <bool Fast,class C>
__device__ inline void matrix_gradient(State<C> s,detail::Mem m,const float *x) {
  constexpr int K=C::k, A=K<=2 ? K : 4, CW=K<=2 ? 1 : K<=8 ? 2 : 4, F=128/CW;
  size_t nf=(size_t(s.d)+F-1)/F; int n=m.h->online;
  using Acc=typename std::conditional<Fast,float,double>::type;
  for(size_t t=blockIdx.x;t<nf*(1+(K-1)/(CW*A));t+=gridDim.x) {
    int warp=threadIdx.x/32; size_t f=t%nf*F+(warp/CW)*32+threadIdx.x%32;
    int c=(int(t/nf)*CW+warp%CW)*A;
    if(f>=s.d || c>=K) continue;
    const double mu=(m.h->crossing ? m.sm : m.lm)[f];
    Acc g[A]={}; float peak[A]={}; double sum=0;
    for(int r=0;r<n;++r) {
      double v=double(x[(size_t(r)+m.h->prefix)*s.d+f])-mu;
      if(!c) sum+=v;
#pragma unroll
      for(int a=0;a<A;++a) if(c+a<K) {
        double y=m.y[size_t(r)*K+c+a];
        if constexpr(Fast) { g[a]=fmaf(float(v),float(y),g[a]); peak[a]=fmaxf(peak[a],fabsf(g[a])); }
        else g[a]=fma(v,y,g[a]);
      }
    }
#pragma unroll
    for(int a=0;a<A;++a) if(c+a<K) {
      double z=g[a];
      if constexpr(Fast) if(detail::matrix_cancel(z,peak[a])) {
        z=0;
        for(int r=0;r<n;++r) z=fma(double(x[(size_t(r)+m.h->prefix)*s.d+f])-mu,m.y[size_t(r)*K+c+a],z);
      }
      size_t i=f*K+c+a;
      m.raw[i]=(m.h->crossing ? m.seed : m.learn)[i]+m.h->next_eta*(z/n);
    }
    if(!c) m.tm[f]=mu-expm1(n*log1p(-s.forgetting))*sum/n;
  }
}
template <class C> static __global__ void gradient_tiles(State<C> s,const float *x) {
  detail::Mem m(s); if(m.h->error || !m.h->online) return;
  if constexpr(STREAM_PCA_FAST_PATH) if(!m.h->fast_dot_fallback) { matrix_gradient<true>(s,m,x); return; }
  matrix_gradient<false>(s,m,x);
}
template <class C> inline cudaError_t launch_gradient(State<C> s,const float *x,cudaStream_t stream) {
  constexpr int K=C::k,CW=K<=2?1:K<=8?2:4,F=128/CW,A=K<=2?K:4;
  size_t tiles=((size_t(s.d)+F-1)/F)*(1+(K-1)/(CW*A));
  gradient_tiles<<<int(tiles>65535?65535:tiles),128,0,stream>>>(s,x);
  return cudaGetLastError();
}
} // namespace train_stage
namespace project_stage {
template <class C> static __global__ void finish_rows(State<C> s,const float *x,float *coords,float *norms,float *residual) {
  constexpr int K=C::k;
  detail::Mem m(s); size_t r=size_t(blockIdx.x)*4+threadIdx.x/32;
  if(m.h->error || r>=s.rows) return;
  int lane=threadIdx.x%32; auto y=m.y+r*K; x+=r*s.d;
  double e=m.energy[r],p=0;
  for(int c=lane;c<K;c+=32) p=fma(y[c],y[c],p);
  p=__shfl_sync(~0u,detail::matrix_warp_sum(p),0);
  double rem=e-p; bool near_plane=e>0 && rem<=.02*e;
  if constexpr(STREAM_PCA_FAST_PATH) if(near_plane) {
    // Residuals below a float ulp need unrounded coordinates. Make the
    // decision independently of the output pointers, then recompute P too.
    for(int c=0;c<K;++c) {
      double z=0;
      for(size_t f=lane;f<s.d;f+=32) z=fma(double(x[f])-m.dm[f],double(m.display[f*K+c]),z);
      z=detail::matrix_warp_sum(z);
      if(!lane) {y[c]=z; coords[r*K+c]=float(z);}
    }
    __syncwarp(); p=0;
    for(int c=lane;c<K;c+=32) p=fma(y[c],y[c],p);
    p=__shfl_sync(~0u,detail::matrix_warp_sum(p),0);
  }
  if(residual || near_plane) {
    double h=0;
    for(size_t f=lane;f<s.d;f+=32) {
      double v=double(x[f])-m.dm[f];
      for(int c=0;c<K;++c) v=fma(-double(m.display[f*K+c]),y[c],v);
      if(residual) residual[r*s.d+f]=float(v);
      if(near_plane) h=fma(v,v,h);
    }
    if(near_plane) rem=detail::matrix_warp_sum(h);
  }
  if(!lane) {m.energy[size_t(C::max_capacity)+r]=p; norms[r]=float(sqrt(fmax(0.,rem)));}
}
template <class C> static __global__ void energy_ratio(State<C> s,double *ratio) {
  detail::Mem m(s); if(m.h->error) return;
  __shared__ double se[4],sp[4]; int tid=threadIdx.x;
  double e=0,p=0;
  for(size_t r=tid;r<s.rows;r+=128) {e+=m.energy[r]; p+=m.energy[size_t(C::max_capacity)+r];}
  e=detail::matrix_warp_sum(e); p=detail::matrix_warp_sum(p);
  if(!(tid%32)) {se[tid/32]=e;sp[tid/32]=p;}
  __syncthreads();
  if(!tid) {m.h->last_total_energy=e=se[0]+se[1]+se[2]+se[3]; m.h->last_proj_energy=p=sp[0]+sp[1]+sp[2]+sp[3]; *ratio=e?fmin(1.,p/e):0.;}
}
template <class C> inline cudaError_t launch_projection(State<C> s,const float *x,float *coords,float *norms,float *residual,double *ratio,cudaStream_t stream) {
  detail::matrix_dots<false><<<detail::matrix_blocks(s),128,0,stream>>>(s,x,coords);
  if(auto err=cudaGetLastError();err!=cudaSuccess) return err;
  finish_rows<<<1+(s.rows-1)/4,128,0,stream>>>(s,x,coords,norms,residual);
  if(auto err=cudaGetLastError();err!=cudaSuccess) return err;
  energy_ratio<<<1,128,0,stream>>>(s,ratio);
  return cudaGetLastError();
}
} // namespace project_stage


namespace detail {
template <bool Automatic, class C>
inline cudaError_t submit_publish(State<C> s, cudaStream_t stream);

template <bool Warm, class C>
inline cudaError_t submit_train(State<C> s, const float *x, int b,
                                cudaStream_t stream) {
  if (!detail::valid(s) ||
      (Warm ? b != s.burn : (b < 0 || b > C::max_train_rows)) || (b && !x))
    return cudaErrorInvalidValue;
  if (!b)
    return cudaSuccess;
  s.rows = b;
  detail::Mem m(s);
  const size_t D = s.d, K = C::k, B = s.burn;
  if (const size_t n = 1) {
    detail::map<train_stage::begin<C, Warm>>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = size_t(b) * D) {
    detail::map<train_stage::collect<C>>
        <<<detail::grid(n), 128, 0, stream>>>(s, n, x);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }

  if (const size_t n = D) {
    detail::warm_map<train_stage::burn_mean<C>>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = B * B) {
    detail::warm_map<train_stage::burn_gram<C>>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (auto e = detail::launch_warm_solver(m, s.burn, stream); e != cudaSuccess)
    return e;
  if (const size_t n = D * K) {
    detail::warm_map<train_stage::burn_lift<C>>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = 1) {
    detail::cooperative_burn_complete<<<1, 256, 0, stream>>>(s, m);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = size_t(b) * K) {
    if (auto e = train_stage::launch_scores(s, x, stream); e != cudaSuccess)
      return e;
  }
  if (const size_t n = 1) {
    detail::map<train_stage::step<C>>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = D * K) {
    if (auto e = train_stage::launch_gradient(s, x, stream); e != cudaSuccess)
      return e;
  }
  if(auto e=detail::launch_polar<true>(s,stream);e!=cudaSuccess)return e;
  if (const size_t n = D * K) {
    detail::map<train_stage::retract<C>>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = D * K) {
    detail::map<train_stage::commit<C>>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = 1) {
    detail::map<train_stage::metadata<C>>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (!Warm && s.publish_every > 0)
    return submit_publish<true>(s, stream);
  return cudaSuccess;
}
} // namespace detail
/** @brief Submit rows packed [rows,d] samples; zero rows do not enqueue work.
 * Training commits transactionally, then publishes every s.publish_every
 * successful online updates. Status 5 means retry publish, not train. */
template <class C>
inline cudaError_t train(State<C> s, const float *x, int rows,
                         cudaStream_t stream = nullptr) {
  return detail::submit_train<false>(s, x, rows, stream);
}
/** @brief Submit exactly s.burn rows to an initialized empty instance.
 * On a nonempty instance sets status 4 without modifying the trajectory. */
template <class C>
inline cudaError_t warm_start(State<C> s, const float *x, int rows,
                              cudaStream_t stream = nullptr) {
  return detail::submit_train<true>(s, x, rows, stream);
}
/** @brief Project one row on one display axis, callable independently from any
 * device thread.
 * @pre Ready snapshot; no concurrent publish; row contains d finite FP32
 * features, 0<=c<k.
 */
template <class C>
__device__ inline double coordinate(State<C> s, const float *row, int c) {
  detail::Mem m(s);
  double z = 0;
  for (size_t j = 0; j < size_t(s.d); ++j)
    z += (row[j] - m.dm[j]) * m.display[j * s.k + c];
  return z;
}
namespace detail {
template <int k> static __global__ void align_solve(Mem m) {
  if (m.h->error || !m.h->publishing)
    return;
  size_t K = k;
  if (!solver_eig<k>(m.mat, m.vec)) {
    if (!threadIdx.x)
      m.h->error = 2;
    return;
  }
  int r = rank_of(m.mat, k, k, k);
  for (size_t i = threadIdx.x; i < K * K; i += blockDim.x) {
    size_t c = i % K;
    if (c >= r)
      continue;
    double z = 0;
    for (size_t j = 0; j < K; ++j)
      z += m.cross[i / K * K + j] * m.vec[j * K + c];
    m.rot[i] = z / sqrt(m.mat[c * K + c]);
  }
  __syncthreads();
  if (!threadIdx.x && !complete<k, k>(m.rot, r))
    m.h->error = 2;
  __syncthreads();
  for (size_t i = threadIdx.x; i < K * K; i += blockDim.x) {
    double z = 0;
    for (size_t j = 0; j < K; ++j)
      z += m.rot[i / K * K + j] * m.vec[i % K * K + j];
    m.cross[i] = z;
  }
}
template <int k> static __global__ void spectrum(Mem m, double *out) {
  if (m.h->error)
    return;
  if (!solver_eig<k>(m.mat, m.vec)) {
    if (!threadIdx.x)
      m.h->error = 2;
    return;
  }
  for (int j = threadIdx.x; j < k; j += blockDim.x)
    out[j] = fmax(0., m.mat[size_t(j) * k + j]);
}
} // namespace detail
namespace publish_stage {
/** @brief Publish stage: begin. Call once per logical element (see publish for
 * extent and order). */
template <class C> __device__ inline void begin(State<C> s, size_t i) {
  detail::Mem m(s);

  m.h->publishing = 1;
  m.h->error = !detail::bound(s) || m.h->version == ULLONG_MAX
                   ? 2
                   : (m.h->version ? 0 : 3);
}

/** @brief Publish stage: correlation. Call once per logical element (see
 * publish for extent and order). */
template <class C> __device__ inline void correlation(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t D = s.d, K = s.k;
  if (m.h->error)
    return;
  double z = 0;
  for (size_t f = 0; f < D; ++f)
    z += double(m.learn[f * K + i / K]) * m.display[f * K + i % K];
  m.cross[i] = z;
}

/** @brief Publish stage: gram. Call once per logical element (see publish for
 * extent and order). */
template <class C> __device__ inline void gram(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t K = s.k;
  if (m.h->error)
    return;
  double z = 0;
  for (size_t j = 0; j < K; ++j)
    z += m.cross[j * K + i / K] * m.cross[j * K + i % K];
  m.mat[i] = z;
}

/** @brief Publish stage: drift. Call once per logical element (see publish for
 * extent and order). */
template <class C> __device__ inline void drift(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t K = s.k;
  if (m.h->error)
    return;
  double z = 0;
  for (size_t j = 0; j < K; ++j) {
    double a = fmin(1., fmax(0., m.mat[j * K + j]));
    m.vec[j] = sqrt(a);
    z += 1 - a;
  }
  m.h->next_drift = 2 * z;
}

/** @brief Publish stage: mix. Call once per logical element (see publish for
 * extent and order). */
template <class C> __device__ inline void mix(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t K = s.k;
  if (m.h->error)
    return;
  double z = 0;
  for (size_t j = 0; j < K; ++j)
    z += m.learn[i / K * K + j] * m.cross[j * K + i % K];
  m.raw[i] = (1 - s.alpha) * m.display[i] + s.alpha * z;
}

/** @brief Publish stage: save angles. Call once per logical element (see
 * publish for extent and order). */
template <class C> __device__ inline void save_angles(State<C> s, size_t i) {
  detail::Mem m(s);

  if (!m.h->error)
    m.tm[i] = m.vec[i];
}

/** @brief Publish stage: polar gram. Call once per logical element (see publish
 * for extent and order). */
template <class C> __device__ inline void polar_gram(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t D = s.d, K = s.k;
  if (m.h->error)
    return;
  double z = 0;
  for (size_t j = 0; j < D; ++j)
    z += m.raw[j * K + i / K] * m.raw[j * K + i % K];
  m.mat[i] = z;
}

/** @brief Publish stage: commit. Call once per logical element (see publish for
 * extent and order). */
template <class C> __device__ inline void commit(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t D = s.d, K = s.k;
  if (m.h->error)
    return;
  double z = 0;
  for (size_t j = 0; j < K; ++j)
    z += m.raw[i / K * K + j] * m.rot[j * K + i % K];
  m.display[i] = z;
  if (i < D) {
    const double old = m.dm[i], next = m.lm[i];
    // Opposite-sign finite endpoints may have an unrepresentable difference.
    m.dm[i] = (old < 0) != (next < 0) ? (1. - s.alpha) * old + s.alpha * next
                                      : old + s.alpha * (next - old);
  }
  if (i < K)
    m.angles[i] = m.tm[i];
}

/** @brief Publish stage: metadata. Call once per logical element (see publish
 * for extent and order). */
template <class C, bool Automatic>
__device__ inline void metadata(State<C> s, size_t i) {
  detail::Mem m(s);

  if (!m.h->error) {
    ++m.h->version;
    m.h->drift = m.h->next_drift;
  } else if constexpr (Automatic) {
    m.h->error = 5;
  }
}

} // namespace publish_stage
namespace detail {
template <bool Automatic, class C>
inline cudaError_t submit_publish(State<C> s, cudaStream_t stream) {
  if (!detail::valid(s))
    return cudaErrorInvalidValue;
  detail::Mem m(s);
  const size_t D = s.d, K = C::k;
  if constexpr (!Automatic) {
    constexpr size_t n = 1;
    detail::map<publish_stage::begin<C>>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if(auto e=detail::launch_alignment(s,stream);e!=cudaSuccess)return e;
  if(s.alpha==1.) {if(auto e=detail::launch_direct(s,stream);e!=cudaSuccess)return e;}
  else {const size_t n=D*K;
    detail::map<publish_stage::mix<C>,true><<<detail::grid(n),128,0,stream>>>(s,n);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    if(auto e=detail::launch_polar<false>(s,stream);e!=cudaSuccess)return e;
    detail::map<publish_stage::commit<C>,true><<<detail::grid(n),128,0,stream>>>(s,n);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
  }
  if (const size_t n = 1) {
    detail::map<publish_stage::metadata<C, Automatic>, true>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  return cudaSuccess;
}
} // namespace detail
/** @brief Align and publish the learned basis without changing the cadence. */
template <class C>
inline cudaError_t publish(State<C> s, cudaStream_t stream = nullptr) {
  return detail::submit_publish<false>(s, stream);
}
namespace project_stage {

/** @brief Project stage: begin. Call once per logical element (see project for
 * extent and order). */
template <class C> __device__ inline void begin(State<C> s, size_t i) {
  detail::Mem m(s);

  m.h->error = !detail::bound(s) ? 2 : (!m.h->version ? 3 : 0);
}

template <class C>
static __global__ void validate_rows(State<C> s, const float *x, double limit) {
  if (!detail::bound(s) || !s.control()->version) return;
  detail::Mem m(s);
  // Validate a contiguous row per CTA. The host computes the conservative
  // Euclidean bound once per call, not once per element. No partial output
  // is visible if any finite input would risk overflowing the FP32 API.
  bool bad=false;
  for(size_t r=blockIdx.x;r<size_t(s.rows);r+=gridDim.x)
    for(size_t j=threadIdx.x;j<size_t(s.d);j+=blockDim.x){
      const double v=double(x[r*size_t(s.d)+j])-m.dm[j];bad |= !(fabs(v)<=limit);
    }
  if(__syncthreads_or(bad) && !threadIdx.x) atomicExch(&m.h->error,1);
}
template <class C>
static __global__ void empty(State<C> s, double *ratio, double *eigenvalues) {
  if (!detail::bound(s))
    return;
  if (!threadIdx.x) {
    *ratio = 0.;
    detail::Mem(s).h->last_total_energy = detail::Mem(s).h->last_proj_energy =
        0.;
  }
  if (eigenvalues)
    for (int i = threadIdx.x; i < C::k; i += blockDim.x)
      eigenvalues[i] = 0.;
}
/** @brief Project stage: mean. Call once per logical element (see project for
 * extent and order). */
template <class C> __device__ inline void mean(State<C> s, size_t i) {
  const int b = s.rows;
  detail::Mem m(s);
  const size_t K = s.k;
  if (m.h->error)
    return;
  double z = 0;
  for (int r = 0; r < b; ++r)
    z += m.y[r * K + i];
  m.tm[i] = b ? z / b : 0;
}

/** @brief Project stage: covariance. Call once per logical element (see project
 * for extent and order). */
template <class C> __device__ inline void covariance(State<C> s, size_t i) {
  const int b = s.rows;
  detail::Mem m(s);
  const size_t K = s.k;
  if (m.h->error)
    return;
  double z = 0;
  size_t p = i / K, q = i % K;
  for (int r = 0; r < b; ++r)
    z += (m.y[r * K + p] - m.tm[p]) * (m.y[r * K + q] - m.tm[q]);
  m.mat[i] = b ? z / b : 0;
}

} // namespace project_stage
/** @brief Project b rows on the current display snapshot, without training.
 * Required outputs: FP32 coords[b,k], norms[b], FP64 ratio[1] (zero for no
 * energy). Optional FP32 residual[b,d] and descending FP64 eigenvalues[k] of
 * the projected batch population covariance. Pointers must be disjoint and
 * remain valid until completion.
 */
template <class C>
inline cudaError_t
project(State<C> s, const float *x, int rows, float *coords, float *norms,
        double *ratio, float *residual = nullptr, double *eigenvalues = nullptr,
        cudaStream_t stream = nullptr) {
  if (!detail::valid(s) || rows < 0 || rows > C::max_project_rows || !ratio ||
      (rows && (!x || !coords || !norms)))
    return cudaErrorInvalidValue;
  s.rows = rows;
  detail::Mem m(s);
  constexpr size_t K = C::k;
  if (const size_t n = 1) {
    detail::map<project_stage::begin<C>>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (!rows) {
    project_stage::empty<<<1, 128, 0, stream>>>(s, ratio, eigenvalues);
    return cudaGetLastError();
  }
  project_stage::validate_rows<<<rows < 65535 ? rows : 65535, 128, 0, stream>>>(
      s, x, (0.5 * double(FLT_MAX)) / std::sqrt(double(s.d)));
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (auto e = project_stage::launch_projection(s, x, coords, norms, residual,
                                                ratio, stream);
      e != cudaSuccess)
    return e;
  if (eigenvalues) {
    if (const size_t n = K) {
      detail::map<project_stage::mean<C>>
          <<<detail::grid(n), 128, 0, stream>>>(s, n);
      if (auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    }
    if (const size_t n = K * K) {
      detail::map<project_stage::covariance<C>>
          <<<detail::grid(n), 128, 0, stream>>>(s, n);
      if (auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    }
    detail::spectrum<C::k><<<1, 128, 0, stream>>>(m, eigenvalues);
    return cudaGetLastError();
  }
  return cudaSuccess;
}

// SPCA2602 v1. All numbers are little-endian (IEEE binary32/64 for reals).
// Byte offsets: magic 0; u32 version/header length 8/12; u64 payload/hash
// 16/24; four u32 shape/cadence 32; eight f64 policies 48; u64 counters
// seen/version/updates 112; f64 trace/eta/drift 136. No native ABI padding.
namespace detail { namespace snapshot {
constexpr size_t header = 160, checksum = 24;
static_assert(CHAR_BIT == 8 && sizeof(float)==4 && sizeof(double)==8 &&
              FLT_RADIX==2 && FLT_MANT_DIG==24 && DBL_MANT_DIG==53,
              "snapshot requires binary32 and binary64");
inline uint64_t get(const unsigned char* p, size_t n) {
  uint64_t v=0;
  for (size_t i=0;i<n;++i) v |= uint64_t(p[i]) << (8*i);
  return v;
}
inline void put(unsigned char* p, size_t n, uint64_t v) {
  for (size_t i=0;i<n;++i) p[i]=static_cast<unsigned char>(v >> (8*i));
}
template<class T> inline T real(const unsigned char* p) {
  using U=typename std::conditional<sizeof(T)==4,uint32_t,uint64_t>::type;
  U bits=static_cast<U>(get(p,sizeof(T))); T v;
  std::memcpy(&v,&bits,sizeof(v)); return v;
}
template<class T> inline void put_real(unsigned char* p, T v) {
  using U=typename std::conditional<sizeof(T)==4,uint32_t,uint64_t>::type;
  U bits; std::memcpy(&bits,&v,sizeof(v)); put(p,sizeof(v),bits);
}
inline uint64_t hash(const unsigned char* p, size_t n) {
  uint64_t h=UINT64_C(14695981039346656037);
  for (size_t i=0;i<n;++i) if (i<checksum || i>=checksum+8)
    h=(h^p[i])*UINT64_C(1099511628211);
  return h;
}
inline bool add_product(size_t& n,size_t a,size_t b) {
  if (a && b>(SIZE_MAX-n)/a) return false;
  n+=a*b; return true;
}
template<class C> size_t size(const State<C>& s,bool ready,size_t rows=0) {
  if (s.d<C::k || s.d>C::max_d || s.burn<2 || s.burn>C::max_burn_rows) return 0;
  size_t n=header, k=C::k, d=s.d, dk=0;
  if (ready) {
    if (!add_product(dk,d,k) || !add_product(n,dk,12) ||
        !add_product(n,d,16) || !add_product(n,k,8)) return 0;
  } else {
    size_t count=0;
    if (rows>=size_t(s.burn) || !add_product(count,rows,d) || !add_product(n,count,4)) return 0;
  }
  return n;
}
template<class C> bool counters(const State<C>& s,const Control& h) {
  // Each centered float feature has magnitude <= 2*FLT_MAX. Trace is
  // an EMA of row energies. Allow 2x headroom for numerical reductions.
  const double trace_limit = 8.0 * FLT_MAX * FLT_MAX * s.d;
  if (!(h.trace>=0 && h.trace<=trace_limit) || !std::isfinite(h.eta) || h.eta<0 ||
      !std::isfinite(h.drift) || h.drift<0 || h.drift>2.*C::k) return false;
  if (!h.version) return h.seen<(unsigned)s.burn && !h.updates &&
                         h.trace==0 && h.eta==0 && h.drift==0;
  if (h.seen<(unsigned)s.burn || (h.version==1 && h.drift!=0)) return false;
  // A successful online update consumes [1, INT_MAX] rows. Source and
  // destination capacities can differ; manual publications need no updates.
  const auto online_rows=h.seen-s.burn;
  const auto min_updates=online_rows/INT_MAX + (online_rows%INT_MAX!=0);
  return h.updates>=min_updates && h.updates<=online_rows && (h.updates || h.eta==0);
}
template<class C> void policy(unsigned char* p,const State<C>& s) {
  const double a[]={s.forgetting,s.gamma,s.step,s.cap,s.epsilon,s.alpha,s.fast_max_abs,s.fast_min_abs};
  for (int i=0;i<8;++i) put_real(p+8*i,a[i]);
}
template<class C> void read_policy(const unsigned char* p,State<C>& s) {
  double* a[]={&s.forgetting,&s.gamma,&s.step,&s.cap,&s.epsilon,&s.alpha,&s.fast_max_abs,&s.fast_min_abs};
  for (int i=0;i<8;++i) *a[i]=real<double>(p+8*i);
}
// A section's host storage is never released while CUDA can still access it.
inline cudaError_t transfer(void* dst,const void* src,size_t n,cudaMemcpyKind dir,cudaStream_t stream) {
  if (!n) return cudaSuccess;
  cudaError_t e=cudaMemcpyAsync(dst,src,n,dir,stream);
  return e==cudaSuccess ? cudaStreamSynchronize(stream) : e;
}
struct Payload {
  std::vector<float> f; // display in steady state, otherwise the committed burn prefix
  std::vector<double> v; // learn, dm, lm, angles, packed in that order
  template<class C> void allocate(const State<C>& s,const Control& h) {
    size_t d=s.d,k=C::k;
    f.resize(h.version?d*k:size_t(h.seen)*d);
    if (h.version) v.resize(d*k+2*d+k);
  }
  void encode(unsigned char* p) const {
    for (float x:f) { put_real(p,x); p+=4; }
    for (double x:v) { put_real(p,x); p+=8; }
  }
  void decode(const unsigned char* p) {
    for (float& x:f) { x=real<float>(p); p+=4; }
    for (double& x:v) { x=real<double>(p); p+=8; }
  }
  template<class T> static bool orthogonal(const T* a,size_t d,size_t k) {
    // Bound both entrywise error and row sums of |Gram-I|, so accepting a
    // large K cannot admit a singular Gram matrix via many small errors.
    const double tol=std::fmin(1e-5,0.25/double(k));
    for (size_t i=0;i<k;++i) for (size_t j=i;j<k;++j) {
      double dot=0;
      for (size_t r=0;r<d;++r) dot+=double(a[r*k+i])*double(a[r*k+j]);
      if (!(std::fabs(dot-double(i==j))<=tol)) return false;
    }
    return true;
  }
  template<class C> bool valid(const State<C>& s) const {
    for (float x:f) if (!std::isfinite(x)) return false;
    for (double x:v) if (!std::isfinite(x)) return false;
    if (v.empty()) return true;
    size_t d=s.d,k=C::k;
    // Both mean vectors are convex combinations of finite float inputs.
    for (size_t i=d*k;i<d*k+2*d;++i) if (std::fabs(v[i])>FLT_MAX) return false;
    for (size_t i=v.size()-k;i<v.size();++i) if (v[i]<0 || v[i]>1) return false;
    return orthogonal(f.data(),d,k) && orthogonal(v.data(),d,k);
  }
  template<class C> cudaError_t copy(State<C> s,bool ready,bool upload,cudaStream_t stream) {
    Mem m(s); size_t d=s.d,k=C::k;
    auto section=[&](void* host,void* device,size_t n) {
      return upload ? transfer(device,host,n,cudaMemcpyHostToDevice,stream)
                    : transfer(host,device,n,cudaMemcpyDeviceToHost,stream);
    };
    cudaError_t e=section(f.data(),ready?m.display:m.burnx,f.size()*4);
    if (!ready || e!=cudaSuccess) return e;
    double* p=v.data();
    if ((e=section(p,m.learn,d*k*8))!=cudaSuccess) return e;
    p+=d*k;
    if ((e=section(p,m.dm,d*8))!=cudaSuccess) return e;
    p+=d;
    if ((e=section(p,m.lm,d*8))!=cudaSuccess) return e;
    return section(p+d,m.angles,k*8);
  }
};
}} // namespace detail::snapshot

/** Maximum compact record size for this runtime shape; zero on invalid size. */
template<class C> inline size_t snapshot_max_bytes(const State<C>& s) {
  namespace wire=detail::snapshot;
  if (s.burn<2) return 0;
  size_t a=wire::size(s,true), b=wire::size(s,false,size_t(s.burn)-1);
  return a&&b ? (a>b?a:b) : 0;
}
/** Synchronize stream and encode the last committed state. Diagnostics and
 * scratch are not persistent. The caller must serialize workspace access. */
template<class C> inline cudaError_t save_state(const State<C>& s,void* host_buf,
    size_t buf_bytes,size_t* written_bytes,cudaStream_t stream=nullptr) {
  namespace wire=detail::snapshot;
  if (written_bytes) *written_bytes=0;
  if (!host_buf || buf_bytes<wire::header || !detail::valid(s)) return cudaErrorInvalidValue;
  detail::Control h{};
  cudaError_t e=wire::transfer(&h,s.workspace,sizeof(h),cudaMemcpyDeviceToHost,stream);
  if (e!=cudaSuccess) return e;
  if (s.d!=h.initialized_d || s.burn!=h.initialized_burn || !wire::counters(s,h)) return cudaErrorInvalidValue;
  size_t n=wire::size(s,h.version!=0,size_t(h.seen));
  if (!n || n>buf_bytes) return cudaErrorInvalidValue;
  try {
    wire::Payload payload; payload.allocate(s,h);
    if ((e=payload.copy(s,h.version!=0,false,stream))!=cudaSuccess) return e;
    if (!payload.valid(s)) return cudaErrorInvalidValue;
    auto* p=static_cast<unsigned char*>(host_buf);
    std::memcpy(p,"SPCA2602",8); wire::put(p+8,4,1); wire::put(p+12,4,wire::header);
    wire::put(p+16,8,n-wire::header);
    wire::put(p+32,4,s.d); wire::put(p+36,4,C::k); wire::put(p+40,4,s.burn); wire::put(p+44,4,s.publish_every);
    wire::policy(p+48,s);
    wire::put(p+112,8,h.seen); wire::put(p+120,8,h.version); wire::put(p+128,8,h.updates);
    wire::put_real(p+136,h.trace); wire::put_real(p+144,h.eta); wire::put_real(p+152,h.drift);
    payload.encode(p+wire::header); wire::put(p+wire::checksum,8,wire::hash(p,n));
    if (written_bytes) *written_bytes=n;
    return cudaSuccess;
  } catch (const std::bad_alloc&) { return cudaErrorMemoryAllocation; }
    catch (const std::length_error&) { return cudaErrorInvalidValue; }
}

/** Restore a compact record. All format and numerical checks precede any
 * device copy. Trailing host-buffer capacity is ignored. An actual CUDA
 * transfer failure (as opposed to an invalid record) can require reloading. */
template<class C> inline cudaError_t load_state(State<C>& s,const void* host_buf,
    size_t buf_bytes,cudaStream_t stream=nullptr) {
  namespace wire=detail::snapshot;
  auto* p=static_cast<const unsigned char*>(host_buf);
  if (!p || buf_bytes<wire::header || std::memcmp(p,"SPCA2602",8) || wire::get(p+8,4)!=1 ||
      wire::get(p+12,4)!=wire::header || wire::get(p+36,4)!=C::k) return cudaErrorInvalidValue;
  auto d=wire::get(p+32,4),burn=wire::get(p+40,4),cadence=wire::get(p+44,4);
  if (d<C::k || d>C::max_d || burn<2 || burn>C::max_burn_rows || cadence>INT_MAX) return cudaErrorInvalidValue;
  State<C> target=s;
  target.d=int(d); target.burn=int(burn); target.publish_every=int(cadence); wire::read_policy(p+48,target);
  if (!detail::valid_config(target)) return cudaErrorInvalidValue;
  detail::Control h{};
  h.seen=wire::get(p+112,8); h.version=wire::get(p+120,8); h.updates=wire::get(p+128,8);
  h.trace=wire::real<double>(p+136); h.eta=wire::real<double>(p+144); h.drift=wire::real<double>(p+152);
  if (!wire::counters(target,h)) return cudaErrorInvalidValue;
  size_t n=wire::size(target,h.version!=0,size_t(h.seen));
  if (!n || n>buf_bytes || wire::get(p+16,8)!=n-wire::header ||
      wire::get(p+wire::checksum,8)!=wire::hash(p,n)) return cudaErrorInvalidValue;
  try {
    wire::Payload payload; payload.allocate(target,h);
    payload.decode(p+wire::header);
    if (!payload.valid(target)) return cudaErrorInvalidValue;
    // The commit boundary. No workspace or caller descriptor access above
    // this point mutates state, including with forged checksummed records.
    h.initialized_d=target.initialized_d=target.d; h.initialized_burn=target.initialized_burn=target.burn;
    h.min_nonzero_row_peak=h.min_ns_gerschgorin=DBL_MAX;
    cudaError_t e=payload.copy(target,h.version!=0,true,stream);
    if (e==cudaSuccess) e=wire::transfer(target.workspace,&h,sizeof(h),cudaMemcpyHostToDevice,stream);
    if (e==cudaSuccess) s=target;
    return e;
  } catch (const std::bad_alloc&) { return cudaErrorMemoryAllocation; }
    catch (const std::length_error&) { return cudaErrorInvalidValue; }
}
} // namespace stream_pca

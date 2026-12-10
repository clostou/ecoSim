/** @file
 * @brief GPU-resident, stream-ordered mini-batch PCA. Include from CUDA C++17.
 */
#pragma once
#include <cfloat>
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
  s.workspace = nullptr;
  detail::Mem m(s);
  return m.valid ? sizeof(detail::Control) + m.count * sizeof(double) : 0;
}
namespace detail {
template <class C> inline bool valid_config(State<C> s) {
  auto n = workspace_bytes(s);
  return s.d >= C::k && s.d <= C::max_d && s.burn >= 2 &&
         s.burn <= C::max_burn_rows && s.publish_every >= 0 && s.gamma >= 0 &&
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
/** @brief Clear the warning mask on stream without resetting cumulative
 * diagnostics. */
template <class C>
inline cudaError_t clear_warnings(State<C> s, cudaStream_t stream = nullptr) {
  if (!detail::valid(s))
    return cudaErrorInvalidValue;
  return cudaMemsetAsync(&detail::Mem(s).h->warnings, 0, sizeof(unsigned),
                         stream);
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

// Inverse square root of the symmetric positive definite candidate Gram.
template <int k, bool online> static __global__ void polar_solve(Mem m) {
  if (m.h->error || (online ? !m.h->online : !m.h->publishing))
    return;
  if (k == 1) {
    if (!threadIdx.x) {
      double a = m.mat[0];
      if (a > 0 && isfinite(a))
        m.rot[0] = rsqrt(a);
      else
        m.h->error = 2;
    }
    return;
  }
  if (k == 2) {
    if (!threadIdx.x) {
      double a = m.mat[0], b = m.mat[1], c = m.mat[3], h = sqrt(a * c - b * b),
             z = h * sqrt(a + c + 2 * h);
      if (!(z > 0 && isfinite(z) && h > sqrt(sqrt(DBL_EPSILON)) * (a + c))) {
        m.h->error = 2;
        return;
      }
      m.rot[0] = (c + h) / z;
      m.rot[1] = m.rot[2] = -b / z;
      m.rot[3] = (a + h) / z;
    }
    return;
  }
  bool ok = solver_eig<k>(m.mat, m.vec);
  size_t K = k;
  if (!ok || !(m.mat[K * K - 1] > m.mat[0] * sqrt(DBL_EPSILON)) ||
      !isfinite(m.mat[0])) {
    if (!threadIdx.x)
      m.h->error = 2;
    return;
  }
  for (size_t i = threadIdx.x; i < K * K; i += blockDim.x) {
    double z = 0;
    for (size_t j = 0; j < K; ++j)
      z += m.vec[i / K * K + j] * rsqrt(m.mat[j * K + j]) *
           m.vec[(i % K) * K + j];
    m.rot[i] = z;
  }
}
__device__ inline int rank_of(const double *a, int n, int limit, int scale) {
  int r = 0;
  double tol = fmax(0., a[0]) * 32 * DBL_EPSILON * scale;
  while (r < limit && r < n && a[size_t(r) * n + r] > tol)
    ++r;
  return r;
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
    if (s.publish_every > 0)
      m.h->publishing = (m.h->updates % s.publish_every == 0);
  }
}

} // namespace train_stage
namespace detail {
// All callers use complete warps. The reduced value is in lane zero.
__device__ inline double matrix_warp_sum(double x) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    x += __shfl_down_sync(0xffffffffu, x, delta);
  return x;
}

// Exact FP64 dots, including for the still-FP64 crossing seed. One warp
// visits contiguous features per row, accumulating a few axes per scan.
template <class C, class Weight>
__device__ inline void
matrix_precise_row(const float *x, const double *mu, const Weight *w, double *y,
                   float *coords, double *energy, int D) {
  constexpr int K = C::k, A = K < 4 ? K : 4;
  const int lane = threadIdx.x & 31;
  for (size_t c = 0; c < K; c += A) {
    double z[A] = {}, e = 0;
    for (size_t f = lane; f < D; f += 32) {
      double v = double(x[f]) - mu[f];
      if (!c && energy)
        e += v * v;
#pragma unroll
      for (int a = 0; a < A; ++a)
        if (c + a < K)
          z[a] += v * w[f * K + c + a];
    }
    if (!c && energy) {
      e = matrix_warp_sum(e);
      if (!lane)
        *energy = e;
    }
#pragma unroll
    for (int a = 0; a < A; ++a) {
      z[a] = matrix_warp_sum(z[a]);
      if (!lane && c + a < K) {
        y[c + a] = z[a];
        if (coords)
          coords[c + a] = float(z[a]);
      }
    }
  }
}
} // namespace detail

namespace train_stage {
template <class C>
static __global__ void scores_rows(State<C> s, const float *x) {
  detail::Mem m(s);
  if (m.h->error)
    return;
  size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
  if (row >= m.h->online)
    return;
  const float *a = x + (row + m.h->prefix) * s.d;
  if (m.h->crossing)
    detail::matrix_precise_row<C>(a, m.sm, m.seed, m.y + row * C::k, nullptr,
                                  m.energy + row, s.d);
  else
    detail::matrix_precise_row<C>(a, m.lm, m.learn, m.y + row * C::k, nullptr,
                                  m.energy + row, s.d);
}
template <class C>
inline cudaError_t launch_scores(State<C> s, const float *x,
                                 cudaStream_t stream) {
  scores_rows<<<1 + (s.rows - 1) / 4, 128, 0, stream>>>(s, x);
  return cudaGetLastError();
}

// Adjacent lanes read neighboring features, reusing them for four axes.
template <class C>
static __global__ void gradient_tiles(State<C> s, const float *x) {
  constexpr int A = C::k < 4 ? C::k : 4;
  const size_t K = C::k, D = s.d, nf = (D + 31) / 32;
  detail::Mem m(s);
  int n = m.h->online;
  if (m.h->error || !n)
    return;
  for (size_t tile = blockIdx.x; tile < nf * ((K + 4 * A - 1) / (4 * A));
       tile += gridDim.x) {
    size_t f = (tile % nf) * 32 + (threadIdx.x & 31),
           c = (tile / nf * 4 + threadIdx.x / 32) * A;
    if (f >= D || c >= K)
      continue;
    const double mu = (m.h->crossing ? m.sm : m.lm)[f];
    double g[A] = {}, sum = 0;
    for (int r = 0; r < n; ++r) {
      double v = double(x[(size_t(r) + m.h->prefix) * D + f]) - mu;
      if (!c)
        sum += v;
#pragma unroll
      for (int a = 0; a < A; ++a)
        if (c + a < K)
          g[a] += v * m.y[size_t(r) * K + c + a];
    }
#pragma unroll
    for (int a = 0; a < A; ++a)
      if (c + a < K) {
        size_t i = f * K + c + a;
        m.raw[i] = (m.h->crossing ? m.seed[i] : double(m.learn[i])) +
                   m.h->next_eta * (g[a] / n);
      }
    if (!c)
      m.tm[f] = mu - expm1(n * log1p(-s.forgetting)) * sum / n;
  }
}
template <class C>
inline cudaError_t launch_gradient(State<C> s, const float *x,
                                   cudaStream_t stream) {
  const size_t tiles = ((size_t(s.d) + 31) / 32) *
                       ((size_t(C::k) + 4 * (C::k < 4 ? C::k : 4) - 1) /
                        (4 * (C::k < 4 ? C::k : 4)));
  gradient_tiles<<<int(tiles > 65535 ? 65535 : tiles), 128, 0, stream>>>(s, x);
  return cudaGetLastError();
}
} // namespace train_stage

namespace project_stage {
template <class C>
static __global__ void narrow_coordinates(State<C> s, const float *x,
                                          float *coords) {
  detail::Mem m(s);
  size_t r = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
  if (m.h->error || r >= s.rows)
    return;
  detail::matrix_precise_row<C>(x + r * s.d, m.dm, m.display, m.y + r * C::k,
                                coords + r * C::k, m.energy + r, s.d);
}

// 16 samples x 32 axes per CTA. Each warp consumes the same weight tile
// for four register-blocked rows. Keep centered features and dot products in
// FP64: cancellation can destroy a small coordinate even far from the plane.
template <class C>
static __global__ void centered_tiles(State<C> s, const float *x,
                                      float *coords) {
  const size_t K = C::k, D = s.d, R = s.rows;
  const size_t nk = (K + 31) / 32, tiles = ((R + 15) / 16) * nk;
  detail::Mem m(s);
  if (m.h->error)
    return;
  __shared__ double vtile[16][33];
  __shared__ float wtile[32][32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  for (size_t t = blockIdx.x; t < tiles; t += gridDim.x) {
    size_t row0 = t / nk * 16, col0 = t % nk * 32, c = col0 + lane;
    double z[4] = {}, e[4] = {};
    for (size_t f0 = 0; f0 < D; f0 += 32) {
      size_t f = f0 + lane;
      double mu = f < D ? m.dm[f] : 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int r = warp * 4 + i;
        double v =
            (row0 + r < R && f < D) ? double(x[(row0 + r) * D + f]) - mu : 0;
        vtile[r][lane] = v;
        if (!col0)
          e[i] += v * v;
      }
#pragma unroll
      for (int j = warp; j < 32; j += 4)
        wtile[j][lane] =
            (f0 + j < D && c < K) ? m.display[(f0 + j) * K + c] : 0;
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        double w = wtile[j][lane];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          z[i] += vtile[warp * 4 + i][j] * w;
      }
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      size_t r = row0 + warp * 4 + i;
      if (!col0) {
        e[i] = detail::matrix_warp_sum(e[i]);
        if (!lane && r < R)
          m.energy[r] = e[i];
      }
      if (r < R && c < K) {
        m.y[r * K + c] = z[i];
        coords[r * K + c] = float(z[i]);
      }
    }
  }
}

// E - ||y||^2 loses both the small residual and the error due to storing
// an orthonormal display basis in FP32. Reconstruct near-plane residuals
// explicitly. Optional outputs must never change the projection coordinates.
template <class C>
static __global__ void finish_rows(State<C> s, const float *x,
                                   float * /*coords*/, float *norms,
                                   float *residual) {
  const size_t K = C::k, D = s.d;
  detail::Mem m(s);
  size_t r = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
  if (m.h->error || r >= s.rows)
    return;
  int lane = threadIdx.x & 31;
  const double *y = m.y + r * K;
  double e = m.energy[r], p = 0;
  for (size_t c = lane; c < K; c += 32)
    p += y[c] * y[c];
  p = detail::matrix_warp_sum(p);
  p = __shfl_sync(0xffffffffu, p, 0);
  double rem = e - p;
  const bool near_plane = e && rem <= 0.02 * e;
  if (residual || near_plane) {
    double h = 0;
    for (size_t f = lane; f < D; f += 32) {
      double v = double(x[r * D + f]) - m.dm[f];
      for (size_t c = 0; c < K; ++c)
        v -= double(m.display[f * K + c]) * y[c];
      if (residual)
        residual[r * D + f] = float(v);
      if (near_plane)
        h += v * v;
    }
    if (near_plane)
      rem = detail::matrix_warp_sum(h);
  }
  if (!lane) {
    m.energy[size_t(C::max_capacity) + r] = p;
    norms[r] = float(sqrt(fmax(0., rem)));
  }
}

template <class C>
static __global__ void energy_ratio(State<C> s, double *ratio) {
  detail::Mem m(s);
  if (m.h->error)
    return;
  __shared__ double se[4], sp[4];
  int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  double e = 0, p = 0;
  for (size_t r = tid; r < s.rows; r += 128) {
    e += m.energy[r];
    p += m.energy[size_t(C::max_capacity) + r];
  }
  e = detail::matrix_warp_sum(e);
  p = detail::matrix_warp_sum(p);
  if (!lane) {
    se[warp] = e;
    sp[warp] = p;
  }
  __syncthreads();
  if (!tid) {
    e = se[0] + se[1] + se[2] + se[3];
    p = sp[0] + sp[1] + sp[2] + sp[3];
    m.h->last_total_energy = e;
    m.h->last_proj_energy = p;
    *ratio = e ? fmin(1., p / e) : 0;
  }
}

template <class C>
inline cudaError_t launch_projection(State<C> s, const float *x, float *coords,
                                     float *norms, float *residual,
                                     double *ratio, cudaStream_t stream) {
  const int blocks = 1 + (s.rows - 1) / 4;
  if constexpr (C::k <= 2)
    narrow_coordinates<<<blocks, 128, 0, stream>>>(s, x, coords);
  else {
    const size_t tiles =
        ((size_t(s.rows) + 15) / 16) * ((size_t(C::k) + 31) / 32);
    centered_tiles<<<int(tiles > 65535 ? 65535 : tiles), 128, 0, stream>>>(
        s, x, coords);
  }
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  finish_rows<<<blocks, 128, 0, stream>>>(s, x, coords, norms, residual);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  energy_ratio<<<1, 128, 0, stream>>>(s, ratio);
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
  if (const size_t n = K * K) {
    detail::map<train_stage::gram<C>>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::polar_solve<C::k, true><<<1, 128, 0, stream>>>(m);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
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
  if (i < D)
    m.dm[i] += s.alpha * (m.lm[i] - m.dm[i]);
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
  if (const size_t n = K * K) {
    detail::map<publish_stage::correlation<C>, true>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = K * K) {
    detail::map<publish_stage::gram<C>, true>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::align_solve<C::k><<<1, 128, 0, stream>>>(m);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (const size_t n = 1) {
    detail::map<publish_stage::drift<C>, true>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = D * K) {
    detail::map<publish_stage::mix<C>, true>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = K) {
    detail::map<publish_stage::save_angles<C>, true>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (const size_t n = K * K) {
    detail::map<publish_stage::polar_gram<C>, true>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::polar_solve<C::k, false><<<1, 128, 0, stream>>>(m);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (const size_t n = D * K) {
    detail::map<publish_stage::commit<C>, true>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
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
__device__ inline void validate(State<C> s, size_t i, const float *x) {
  if (detail::bound(s) && s.control()->version && !isfinite(x[i]))
    atomicExch(&detail::Mem(s).h->error, 1);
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
  const size_t elements = size_t(rows) * s.d;
  detail::map<project_stage::validate<C>>
      <<<detail::grid(elements), 128, 0, stream>>>(s, elements, x);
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

} // namespace stream_pca

/** @file
 * @brief GPU-resident, stream-ordered mini-batch PCA. Include from CUDA C++17.
 */
#pragma once
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace stream_pca {
namespace detail {
struct Control {
  unsigned long long seen, version;
  int error, prefix, online, crossing;
  double trace, eta, drift, next_trace, next_eta, next_drift;
};
} // namespace detail
/** @brief Non-owning instance. Keep dimensions and workspace fixed after
 * initialize(). Serialize operations on this workspace (use events across
 * streams). Accessors dereference device memory: use on device, or synchronized
 * managed memory on host. Bases have shape [d,k] row-major. Copying State does
 * not clone the instance.
 */
struct State {
  int d = 0, k = 0, capacity = 0,
      burn = 512; ///< Feature, subspace, maximum batch and burn-in sizes.
  double forgetting = 1e-5, gamma = .999, step = .02, cap = .1, epsilon = 1e-24,
         alpha = 1; ///< Per-row mean forgetting, trace retention, step, cap,
                    ///< floor and display mixing.
  void *workspace = nullptr;
  size_t bytes = 0; ///< Caller-owned cudaMalloc-aligned storage and size.
  __host__ __device__ const detail::Control *control() const {
    return static_cast<const detail::Control *>(workspace);
  }
  __host__ __device__ int status() const {
    return control()->error;
  } ///< Last operation: 0 OK, 1 nonfinite, 2 solver failure, 3 not ready.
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
  float *display, *learn, *burnx;
  double *seed, *raw, *trial, *dm, *lm, *sm, *tm, *mat, *vec, *cross, *rot, *y,
      *energy, *angles;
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
  __host__ __device__ explicit Mem(State s) : h((Control *)s.workspace) {
    double *p = h ? (double *)(h + 1) : nullptr;
    size_t d = s.d, k = s.k, b = s.burn, n = s.capacity, m = k > b ? k : b;
    display = floats(p, d * k);
    learn = floats(p, d * k);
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
  }
};
inline bool shape(State s) {
  return s.d > 0 && s.k > 0 && s.k <= s.d && s.capacity > 0 && s.burn >= 2;
}
} // namespace detail
/** @brief Device address of k principal-angle cosines from the last publish
 * (ones at version 1). */
__host__ __device__ inline const double *principal_cosines(State s) {
  return detail::Mem(s).angles;
}
/** @brief Required allocation size, or zero on invalid shape/overflow. */
inline size_t workspace_bytes(State s) {
  if (!detail::shape(s))
    return 0;
  s.workspace = nullptr;
  detail::Mem m(s);
  return m.valid ? sizeof(detail::Control) + m.count * sizeof(double) : 0;
}
namespace detail {
inline bool valid(State s) {
  auto n = workspace_bytes(s);
  return n && s.workspace && !(uintptr_t(s.workspace) % alignof(Control)) &&
         s.bytes >= n && s.forgetting >= 0 && s.forgetting <= 1 &&
         s.gamma >= 0 && s.gamma <= 1 && s.alpha >= 0 && s.alpha <= 1 &&
         s.step > 0 && s.step <= DBL_MAX && s.cap > 0 && s.cap <= DBL_MAX &&
         s.epsilon > 0 && s.epsilon <= DBL_MAX;
}
inline int grid(size_t n) {
  return int(n > 65535 * 128ull ? 65535 : (n + 127) / 128);
}
template <auto Fn, class... Args>
static __global__ void map(State s, size_t count, Args... args) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    Fn(s, i, args...);
}
template <auto Fn> static __global__ void warm_map(State s, size_t count) {
  if (!s.control()->crossing || s.status())
    return;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    Fn(s, i);
}
// Block-cooperative cyclic symmetric Jacobi. A pivot rotation updates distinct
// rows/columns in parallel; eigenvectors are columns, sorted on exit.
__device__ inline bool eig(double *a, double *v, int n) {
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
__device__ inline bool complete(double *w, int d, int k, int first) {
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
} // namespace detail
/** @brief Reset counters asynchronously; the instance is not ready until burn
 * rows arrive. */
inline cudaError_t initialize(State s, cudaStream_t stream = nullptr) {
  if (!detail::valid(s))
    return cudaErrorInvalidValue;
  return cudaMemsetAsync(s.workspace, 0, sizeof(detail::Control), stream);
}

namespace detail {
static __global__ void warm_solve(State s, Mem m) {
  if (m.h->error || !m.h->crossing)
    return;
  if (!eig(m.mat, m.vec, s.burn) && !threadIdx.x)
    m.h->error = 2;
}
// Inverse square root of the symmetric positive definite candidate Gram.
static __global__ void polar_solve(Mem m, int k, bool online) {
  if (m.h->error || (online && !m.h->online))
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
  bool ok = eig(m.mat, m.vec, k);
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
__device__ inline void begin(State s, size_t i, int b) {
  detail::Mem m(s);
  const size_t B = s.burn;
  m.h->error = 0;
  m.h->prefix =
      m.h->seen >= B ? 0 : int(fmin(double(b), double(B - m.h->seen)));
  m.h->online = b - m.h->prefix;
  m.h->crossing = m.h->prefix && m.h->seen + m.h->prefix == B;
}

/** @brief Train stage: collect. Call once per logical element (see train for
 * extent and order). */
__device__ inline void collect(State s, size_t i, const float *x) {
  detail::Mem m(s);
  const size_t D = s.d;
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
__device__ inline void burn_mean(State s, size_t i) {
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
__device__ inline void burn_gram(State s, size_t i) {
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
__device__ inline void burn_lift(State s, size_t i) {
  detail::Mem m(s);
  const size_t D = s.d, K = s.k, B = s.burn;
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

/** @brief Train stage: burn complete. Call once per logical element (see
 * train for extent and order). */
__device__ inline void burn_complete(State s, size_t i) {
  detail::Mem m(s);
  const size_t B = s.burn;
  if (!m.h->crossing || m.h->error)
    return;
  int r = 0;
  const size_t K = s.k;
  const double tol = sqrt(fmax(0., m.mat[0])) * DBL_EPSILON * 32 *
                     fmax(double(s.d), double(B));
  for (size_t c = 0; c < K && c < B; ++c) {
    // A sample-Gram null vector may lift to roundoff. Reorthogonalize in
    // feature space before deciding whether it supplies a resolved direction.
    for (int pass = 0; pass < 2; ++pass)
      for (int j = 0; j < r; ++j) {
        double z = 0;
        for (int f = 0; f < s.d; ++f)
          z += m.seed[f * K + c] * m.seed[f * K + j];
        for (int f = 0; f < s.d; ++f)
          m.seed[f * K + c] -= z * m.seed[f * K + j];
      }
    double z = 0;
    for (int f = 0; f < s.d; ++f)
      z += m.seed[f * K + c] * m.seed[f * K + c];
    z = sqrt(z);
    if (z <= tol)
      continue;
    for (int f = 0; f < s.d; ++f)
      m.seed[f * K + r] = m.seed[f * K + c] / z;
    ++r;
  }
  if (!detail::complete(m.seed, s.d, s.k, r))
    m.h->error = 2;
  double e = 0;
  for (size_t j = 0; j < B; ++j)
    e += fmax(0., m.mat[j * B + j]);
  m.h->next_trace = e / B;
}

/** @brief Train stage: scores. Call once per logical element (see train for
 * extent and order). */
__device__ inline void scores(State s, size_t i, const float *x) {
  detail::Mem m(s);
  const size_t D = s.d, K = s.k;
  if (m.h->error || i / K >= m.h->online)
    return;
  size_t row = i / K, c = i % K;

  const double *mu = m.h->crossing ? m.sm : m.lm;
  const float *a = x + (row + m.h->prefix) * D;
  double y = 0, e = 0;
  for (size_t f = 0; f < D; ++f) {
    double v = a[f] - mu[f];
    y += v * (m.h->crossing ? m.seed[f * K + c] : m.learn[f * K + c]);
    if (!c)
      e += v * v;
  }
  m.y[i] = y;
  if (!c)
    m.energy[row] = e;
}

/** @brief Train stage: step. Call once per logical element (see train for
 * extent and order). */
__device__ inline void step(State s, size_t i) {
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

/** @brief Train stage: gradient. Call once per logical element (see train
 * for extent and order). */
__device__ inline void gradient(State s, size_t i, const float *x) {
  detail::Mem m(s);
  const size_t D = s.d, K = s.k;
  if (m.h->error || !m.h->online)
    return;
  size_t f = i / K, c = i % K;
  int n = m.h->online;
  double mu = (m.h->crossing ? m.sm : m.lm)[f], g = 0, sum = 0;
  for (int r = 0; r < n; ++r) {
    double v = x[(r + size_t(m.h->prefix)) * D + f] - mu;
    g += v * m.y[r * K + c];
    sum += v;
  }
  m.raw[i] = (m.h->crossing ? m.seed[i] : double(m.learn[i])) +
             m.h->next_eta * (g / n);
  if (!c)
    m.tm[f] = mu - expm1(n * log1p(-s.forgetting)) * sum / n;
}

/** @brief Train stage: gram. Call once per logical element (see train for
 * extent and order). */
__device__ inline void gram(State s, size_t i) {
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
__device__ inline void retract(State s, size_t i) {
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
__device__ inline void commit(State s, size_t i) {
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
__device__ inline void metadata(State s, size_t i, int b) {
  detail::Mem m(s);

  if (m.h->error)
    return;
  if (m.h->crossing)
    m.h->version = 1;
  if (m.h->crossing || m.h->online)
    m.h->trace = m.h->next_trace;
  if (m.h->online)
    m.h->eta = m.h->next_eta;
  m.h->seen += b;
}

} // namespace train_stage
/** @brief Enqueue a transactional training batch; inspect status after
 * completion.
 * @param s Initialized instance. @param x Borrowed row-major [b,d] device
 * input.
 * @param b Actual rows (zero is a no-op). @param stream Ordered CUDA stream.
 * @return CUDA submission error, not asynchronous numerical status.
 */
inline cudaError_t train(State s, const float *x, int b,
                         cudaStream_t stream = nullptr) {
  if (!detail::valid(s) || b < 0 || b > s.capacity || (b && !x))
    return cudaErrorInvalidValue;
  detail::Mem m(s);
  const size_t D = s.d, K = s.k, B = s.burn;
  if (size_t n = 1) {
    detail::map<train_stage::begin>
        <<<detail::grid(n), 128, 0, stream>>>(s, n, b);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (!b)
    return cudaSuccess;
  if (size_t n = size_t(b) * D) {
    detail::map<train_stage::collect>
        <<<detail::grid(n), 128, 0, stream>>>(s, n, x);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }

  if (size_t n = D) {
    detail::warm_map<train_stage::burn_mean>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = B * B) {
    detail::warm_map<train_stage::burn_gram>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::warm_solve<<<1, 128, 0, stream>>>(s, m);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (size_t n = D * K) {
    detail::warm_map<train_stage::burn_lift>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = 1) {
    detail::warm_map<train_stage::burn_complete>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = size_t(b) * K) {
    detail::map<train_stage::scores>
        <<<detail::grid(n), 128, 0, stream>>>(s, n, x);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = 1) {
    detail::map<train_stage::step><<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = D * K) {
    detail::map<train_stage::gradient>
        <<<detail::grid(n), 128, 0, stream>>>(s, n, x);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = K * K) {
    detail::map<train_stage::gram><<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::polar_solve<<<1, 128, 0, stream>>>(m, s.k, true);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (size_t n = D * K) {
    detail::map<train_stage::retract>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = D * K) {
    detail::map<train_stage::commit><<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = 1) {
    detail::map<train_stage::metadata>
        <<<detail::grid(n), 128, 0, stream>>>(s, n, b);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  return cudaSuccess;
} // namespace train_stage
/** @brief Project one row on one display axis, callable independently from any
 * device thread.
 * @pre Ready snapshot; no concurrent publish; row contains d finite FP32
 * features, 0<=c<k.
 */
__device__ inline double coordinate(State s, const float *row, int c) {
  detail::Mem m(s);
  double z = 0;
  for (size_t j = 0; j < size_t(s.d); ++j)
    z += (row[j] - m.dm[j]) * m.display[j * s.k + c];
  return z;
}
namespace detail {
static __global__ void align_solve(Mem m, int k) {
  if (m.h->error)
    return;
  size_t K = k;
  if (!eig(m.mat, m.vec, k)) {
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
  if (!threadIdx.x && !complete(m.rot, k, k, r))
    m.h->error = 2;
  __syncthreads();
  for (size_t i = threadIdx.x; i < K * K; i += blockDim.x) {
    double z = 0;
    for (size_t j = 0; j < K; ++j)
      z += m.rot[i / K * K + j] * m.vec[i % K * K + j];
    m.cross[i] = z;
  }
}
static __global__ void spectrum(Mem m, int k, double *out) {
  if (m.h->error)
    return;
  if (!eig(m.mat, m.vec, k)) {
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
__device__ inline void begin(State s, size_t i) {
  detail::Mem m(s);

  m.h->error = m.h->version ? 0 : 3;
}

/** @brief Publish stage: correlation. Call once per logical element (see
 * publish for extent and order). */
__device__ inline void correlation(State s, size_t i) {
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
__device__ inline void gram(State s, size_t i) {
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
__device__ inline void drift(State s, size_t i) {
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
__device__ inline void mix(State s, size_t i) {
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
__device__ inline void save_angles(State s, size_t i) {
  detail::Mem m(s);

  if (!m.h->error)
    m.tm[i] = m.vec[i];
}

/** @brief Publish stage: polar gram. Call once per logical element (see publish
 * for extent and order). */
__device__ inline void polar_gram(State s, size_t i) {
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
__device__ inline void commit(State s, size_t i) {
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
__device__ inline void metadata(State s, size_t i) {
  detail::Mem m(s);

  if (!m.h->error) {
    ++m.h->version;
    m.h->drift = m.h->next_drift;
  }
}

} // namespace publish_stage
/** @brief Align the learned subspace, smooth it and commit a new display
 * version. The recorded drift compares unsmoothed learning and previous display
 * projectors.
 */
inline cudaError_t publish(State s, cudaStream_t stream = nullptr) {
  if (!detail::valid(s))
    return cudaErrorInvalidValue;
  detail::Mem m(s);
  size_t D = s.d, K = s.k;
  if (size_t n = 1) {
    detail::map<publish_stage::begin>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = K * K) {
    detail::map<publish_stage::correlation>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = K * K) {
    detail::map<publish_stage::gram><<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::align_solve<<<1, 128, 0, stream>>>(m, s.k);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (size_t n = 1) {
    detail::map<publish_stage::drift>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = D * K) {
    detail::map<publish_stage::mix><<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = K) {
    detail::map<publish_stage::save_angles>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = K * K) {
    detail::map<publish_stage::polar_gram>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::polar_solve<<<1, 128, 0, stream>>>(m, s.k, false);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (size_t n = D * K) {
    detail::map<publish_stage::commit>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = 1) {
    detail::map<publish_stage::metadata>
        <<<detail::grid(n), 128, 0, stream>>>(s, n);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  return cudaSuccess;
}
namespace project_stage {
// 16x16 output tile: reuse each feature tile across samples and axes. All
// threads participate, including the final partial batch/axis tiles.
static __global__ void tiled_coordinates(State s, const float *x, int rows,
                                         float *coords, size_t tiles) {
  detail::Mem m(s);
  if (m.h->error)
    return;
  __shared__ double a[16][16];
  __shared__ float w[16][16];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const size_t nk = (size_t(s.k) + 15) / 16;
  for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    size_t row = tile / nk * 16 + ty, col = tile % nk * 16 + tx;
    double z = 0;
    for (size_t f = 0; f < size_t(s.d); f += 16) {
      a[ty][tx] = (row < rows && f + tx < s.d)
                      ? double(x[row * s.d + f + tx]) - m.dm[f + tx]
                      : 0;
      w[ty][tx] =
          (f + ty < s.d && col < s.k) ? m.display[(f + ty) * s.k + col] : 0;
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 16; ++j)
        z += a[ty][j] * w[j][tx];
      __syncthreads();
    }
    if (row < rows && col < s.k) {
      m.y[row * s.k + col] = z;
      coords[row * s.k + col] = float(z);
    }
  }
}
/** @brief Project stage: begin. Call once per logical element (see project for
 * extent and order). */
__device__ inline void begin(State s, size_t i, int b) {
  detail::Mem m(s);

  m.h->error = (b && !m.h->version) ? 3 : 0;
}

/** @brief Project stage: coordinates. Call once per logical element (see
 * project for extent and order). */
__device__ inline void coordinates(State s, size_t i, const float *x,
                                   float *coords) {
  detail::Mem m(s);
  const size_t D = s.d, K = s.k;
  if (m.h->error)
    return;
  double y = coordinate(s, x + (i / K) * D, int(i % K));
  m.y[i] = y;
  coords[i] = float(y);
}

/** @brief Project stage: norms. Call once per logical element (see project for
 * extent and order). */
__device__ inline void norms(State s, size_t i, const float *x, float *norms) {
  detail::Mem m(s);
  const size_t D = s.d, K = s.k;
  if (m.h->error)
    return;
  double e = 0, p = 0;
  for (size_t j = 0; j < D; ++j) {
    double z = x[i * D + j] - m.dm[j];
    e += z * z;
  }
  for (size_t j = 0; j < K; ++j)
    p += m.y[i * K + j] * m.y[i * K + j];
  m.energy[i] = e;
  m.energy[s.capacity + i] = p;
  norms[i] = float(sqrt(fmax(0., e - p)));
}

/** @brief Project stage: ratio. Call once per logical element (see project for
 * extent and order). */
__device__ inline void ratio(State s, size_t i, int b, double *ratio) {
  detail::Mem m(s);
  if (m.h->error)
    return;
  double e = 0, p = 0;
  for (int r = 0; r < b; ++r) {
    e += m.energy[r];
    p += m.energy[size_t(s.capacity) + r];
  }
  *ratio = e ? fmin(1., p / e) : 0;
}

/** @brief Project stage: residual. Call once per logical element (see project
 * for extent and order). */
__device__ inline void residual(State s, size_t i, const float *x,
                                float *residual) {
  detail::Mem m(s);
  const size_t D = s.d, K = s.k;
  if (m.h->error)
    return;
  double z = x[i] - m.dm[i % D];
  for (size_t c = 0; c < K; ++c)
    z -= m.display[i % D * K + c] * m.y[i / D * K + c];
  residual[i] = float(z);
}

/** @brief Project stage: mean. Call once per logical element (see project for
 * extent and order). */
__device__ inline void mean(State s, size_t i, int b) {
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
__device__ inline void covariance(State s, size_t i, int b) {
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
inline cudaError_t project(State s, const float *x, int b, float *coords,
                           float *norms, double *ratio,
                           float *residual = nullptr,
                           double *eigenvalues = nullptr,
                           cudaStream_t stream = nullptr) {
  if (!detail::valid(s) || b < 0 || b > s.capacity || !ratio ||
      (b && (!x || !coords || !norms)))
    return cudaErrorInvalidValue;
  detail::Mem m(s);
  size_t D = s.d, K = s.k;
  if (size_t n = 1) {
    detail::map<project_stage::begin>
        <<<detail::grid(n), 128, 0, stream>>>(s, n, b);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = size_t(b) * K) {
    const size_t tiles = ((size_t(b) + 15) / 16) * ((K + 15) / 16);
    project_stage::tiled_coordinates<<<int(tiles > 65535 ? 65535 : tiles),
                                       dim3(16, 16), 0, stream>>>(
        s, x, b, coords, tiles);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = b) {
    detail::map<project_stage::norms>
        <<<detail::grid(n), 128, 0, stream>>>(s, n, x, norms);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (size_t n = 1) {
    detail::map<project_stage::ratio>
        <<<detail::grid(n), 128, 0, stream>>>(s, n, b, ratio);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (residual) {
    if (size_t n = size_t(b) * D) {
      detail::map<project_stage::residual>
          <<<detail::grid(n), 128, 0, stream>>>(s, n, x, residual);
      if (auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    }
  }
  if (eigenvalues) {
    if (size_t n = K) {
      detail::map<project_stage::mean>
          <<<detail::grid(n), 128, 0, stream>>>(s, n, b);
      if (auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    }
    if (size_t n = K * K) {
      detail::map<project_stage::covariance>
          <<<detail::grid(n), 128, 0, stream>>>(s, n, b);
      if (auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    }
    detail::spectrum<<<1, 128, 0, stream>>>(m, s.k, eigenvalues);
    return cudaGetLastError();
  }
  return cudaSuccess;
}

} // namespace stream_pca

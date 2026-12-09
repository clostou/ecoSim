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
  unsigned long long seen, version, updates;
  int error, prefix, online, crossing, publishing;
  double trace, eta, drift, next_trace, next_eta, next_drift;
};
} // namespace detail
/** @brief Compile-time PCA shape and policy. Derive a configuration to override
 * scalar constants; PublishEvery == 0 disables periodic publication. */
template<int D, int K, int TrainRows, int ProjectRows, int BurnRows = 512,
         int PublishEvery = 16>
struct Config {
  static constexpr int d = D, k = K, train_rows = TrainRows,
                       project_rows = ProjectRows, burn = BurnRows,
                       publish_every = PublishEvery;
  static constexpr double forgetting = 1e-5, gamma = .999, step = .02,
                          cap = .1, epsilon = 1e-24, alpha = 1;
};
/** @brief Non-owning device workspace descriptor. Copying does not clone the
 * instance. Serialize operations on each workspace (events across streams).
 * Inspect accessors on device, or after synchronization on managed memory.
 * Bases have shape [d,k], row-major. */
template<class C> struct State : C {
  static_assert(C::d > 0 && C::k > 0 && C::k <= C::d && C::burn > 0 &&
                C::train_rows > 0 && C::project_rows > 0 && C::publish_every >= 0,
                "invalid PCA shape or publish cadence");
  static_assert(C::forgetting >= 0 && C::forgetting <= 1 && C::gamma >= 0 &&
                C::gamma <= 1 && C::alpha >= 0 && C::alpha <= 1 &&
                C::step > 0 && C::step <= DBL_MAX && C::cap > 0 &&
                C::cap <= DBL_MAX && C::epsilon > 0 && C::epsilon <= DBL_MAX,
                "invalid PCA hyperparameter");
  static constexpr int capacity = C::train_rows > C::project_rows ?
                                  C::train_rows : C::project_rows;
  void *workspace = nullptr;
  size_t bytes = 0; ///< Caller-owned cudaMalloc-aligned storage and size.
  __host__ __device__ const detail::Control *control() const {
    return static_cast<const detail::Control *>(workspace);
  }
  __host__ __device__ int status() const {
    return control()->error;
  } ///< Last operation: 0 OK, 1 nonfinite, 2 solver failure, 3 not ready,
      ///< 4 warm_start on nonempty state, 5 automatic publish failed (training committed).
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
  template<class C> __host__ __device__ explicit Mem(State<C> s) : h((Control *)s.workspace) {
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

} // namespace detail
/** @brief Device address of k principal-angle cosines from the last publish
 * (ones at version 1). */
template<class C>
__host__ __device__ inline const double *principal_cosines(State<C> s) {
  return detail::Mem(s).angles;
}
/** @brief Required allocation size, or zero on invalid shape/overflow. */
template<class C>
inline size_t workspace_bytes(State<C> s) {
  s.workspace = nullptr;
  detail::Mem m(s);
  return m.valid ? sizeof(detail::Control) + m.count * sizeof(double) : 0;
}
namespace detail {
template<class C>
inline bool valid(State<C> s) {
  auto n = workspace_bytes(s);
  return n && s.workspace && !(uintptr_t(s.workspace) % alignof(Control)) &&
         s.bytes >= n;
}
inline int grid(size_t n) {
  return int(n > 65535 * 128ull ? 65535 : (n + 127) / 128);
}
template <auto Fn, size_t count, bool Publishing = false, class C, class... Args>
static __global__ void map(State<C> s, Args... args) {
  if constexpr (Publishing) if (!s.control()->publishing) return;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    Fn(s, i, args...);
}
template <auto Fn, size_t count, class C> static __global__ void warm_map(State<C> s) {
  if (!s.control()->crossing || s.status())
    return;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    Fn(s, i);
}
// Block-cooperative cyclic symmetric Jacobi. A pivot rotation updates distinct
// rows/columns in parallel; eigenvectors are columns, sorted on exit.
template<int n> __device__ inline bool eig(double *a, double *v) {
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
template<int d, int k> __device__ inline bool complete(double *w, int first) {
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
template<class C>
inline cudaError_t initialize(State<C> s, cudaStream_t stream = nullptr) {
  if (!detail::valid(s))
    return cudaErrorInvalidValue;
  return cudaMemsetAsync(s.workspace, 0, sizeof(detail::Control), stream);
}

namespace detail {
template<class C>
static __global__ void warm_solve(State<C> s, Mem m) {
  if (m.h->error || !m.h->crossing)
    return;
  if (!eig<C::burn>(m.mat, m.vec) && !threadIdx.x)
    m.h->error = 2;
}
// Inverse square root of the symmetric positive definite candidate Gram.
template<int k, bool online> static __global__ void polar_solve(Mem m) {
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
  bool ok = eig<k>(m.mat, m.vec);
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
template<class C, int b, bool Warm>
__device__ inline void begin(State<C> s, size_t i) {
  detail::Mem m(s);
  const size_t B = s.burn;
  m.h->publishing = 0;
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
template<class C>
__device__ inline void collect(State<C> s, size_t i, const float *x) {
  detail::Mem m(s);
  const size_t D = s.d;
  if (!m.h->prefix && !m.h->online) return;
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
template<class C>
__device__ inline void burn_mean(State<C> s, size_t i) {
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
template<class C>
__device__ inline void burn_gram(State<C> s, size_t i) {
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
template<class C>
__device__ inline void burn_lift(State<C> s, size_t i) {
  detail::Mem m(s);
  constexpr size_t D = C::d, K = C::k, B = C::burn;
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
template<class C>
__device__ inline void burn_complete(State<C> s, size_t i) {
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
  if (!detail::complete<C::d,C::k>(m.seed, r))
    m.h->error = 2;
  double e = 0;
  for (size_t j = 0; j < B; ++j)
    e += fmax(0., m.mat[j * B + j]);
  m.h->next_trace = e / B;
}

/** @brief Train stage: scores. Call once per logical element (see train for
 * extent and order). */
template<class C>
__device__ inline void scores(State<C> s, size_t i, const float *x) {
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
template<class C>
__device__ inline void step(State<C> s, size_t i) {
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
template<class C>
__device__ inline void gradient(State<C> s, size_t i, const float *x) {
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
template<class C>
__device__ inline void gram(State<C> s, size_t i) {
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
template<class C>
__device__ inline void retract(State<C> s, size_t i) {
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
template<class C>
__device__ inline void commit(State<C> s, size_t i) {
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
template<class C, int b>
__device__ inline void metadata(State<C> s, size_t i) {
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
  if (m.h->online) {
    ++m.h->updates;
    if constexpr (C::publish_every > 0)
      m.h->publishing = (m.h->updates % C::publish_every == 0);
  }
}

} // namespace train_stage
namespace detail {
template<bool Automatic, class C>
inline cudaError_t submit_publish(State<C> s, cudaStream_t stream);

template<bool Warm, class C>
inline cudaError_t submit_train(State<C> s, const float *x, cudaStream_t stream) {
  constexpr int b = Warm ? C::burn : C::train_rows;
  if (!detail::valid(s) || !x) return cudaErrorInvalidValue;
  detail::Mem m(s);
  constexpr size_t D = C::d, K = C::k, B = C::burn;
  if (constexpr size_t n = 1) {
    detail::map<train_stage::begin<C, b, Warm>, n>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = size_t(b) * D) {
    detail::map<train_stage::collect<C>, n>
        <<<detail::grid(n), 128, 0, stream>>>(s, x);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }

  if (constexpr size_t n = D) {
    detail::warm_map<train_stage::burn_mean<C>, n>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = B * B) {
    detail::warm_map<train_stage::burn_gram<C>, n>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::warm_solve<<<1, 128, 0, stream>>>(s, m);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (constexpr size_t n = D * K) {
    detail::warm_map<train_stage::burn_lift<C>, n>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = 1) {
    detail::warm_map<train_stage::burn_complete<C>, n>
        <<<(detail::grid(n) > 128 ? 128 : detail::grid(n)), 128, 0, stream>>>(
            s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = size_t(b) * K) {
    detail::map<train_stage::scores<C>, n>
        <<<detail::grid(n), 128, 0, stream>>>(s, x);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = 1) {
    detail::map<train_stage::step<C>, n><<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = D * K) {
    detail::map<train_stage::gradient<C>, n>
        <<<detail::grid(n), 128, 0, stream>>>(s, x);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = K * K) {
    detail::map<train_stage::gram<C>, n><<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::polar_solve<C::k, true><<<1, 128, 0, stream>>>(m);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (constexpr size_t n = D * K) {
    detail::map<train_stage::retract<C>, n>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = D * K) {
    detail::map<train_stage::commit<C>, n><<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = 1) {
    detail::map<train_stage::metadata<C, b>, n>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if constexpr (!Warm && C::publish_every > 0)
    return submit_publish<true>(s, stream);
  return cudaSuccess;
}
} // namespace detail
/** @brief Submit exactly C::train_rows rows [train_rows,d]. Training commits
 * transactionally, then publishes every C::publish_every successful online
 * updates. Status 5 means retry publish, not train. */
template<class C>
inline cudaError_t train(State<C> s, const float *x, cudaStream_t stream = nullptr) {
  return detail::submit_train<false>(s, x, stream);
}
/** @brief Submit exactly C::burn rows to an initialized empty instance.
 * On a nonempty instance sets status 4 without modifying the trajectory. */
template<class C>
inline cudaError_t warm_start(State<C> s, const float *x, cudaStream_t stream = nullptr) {
  return detail::submit_train<true>(s, x, stream);
}
/** @brief Project one row on one display axis, callable independently from any
 * device thread.
 * @pre Ready snapshot; no concurrent publish; row contains d finite FP32
 * features, 0<=c<k.
 */
template<class C>
__device__ inline double coordinate(State<C> s, const float *row, int c) {
  detail::Mem m(s);
  double z = 0;
  for (size_t j = 0; j < size_t(s.d); ++j)
    z += (row[j] - m.dm[j]) * m.display[j * s.k + c];
  return z;
}
namespace detail {
template<int k> static __global__ void align_solve(Mem m) {
  if (m.h->error || !m.h->publishing)
    return;
  size_t K = k;
  if (!eig<k>(m.mat, m.vec)) {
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
  if (!threadIdx.x && !complete<k,k>(m.rot, r))
    m.h->error = 2;
  __syncthreads();
  for (size_t i = threadIdx.x; i < K * K; i += blockDim.x) {
    double z = 0;
    for (size_t j = 0; j < K; ++j)
      z += m.rot[i / K * K + j] * m.vec[i % K * K + j];
    m.cross[i] = z;
  }
}
template<int k> static __global__ void spectrum(Mem m, double *out) {
  if (m.h->error)
    return;
  if (!eig<k>(m.mat, m.vec)) {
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
template<class C>
__device__ inline void begin(State<C> s, size_t i) {
  detail::Mem m(s);

  m.h->publishing = 1;
  m.h->error = m.h->version ? 0 : 3;
}

/** @brief Publish stage: correlation. Call once per logical element (see
 * publish for extent and order). */
template<class C>
__device__ inline void correlation(State<C> s, size_t i) {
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
template<class C>
__device__ inline void gram(State<C> s, size_t i) {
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
template<class C>
__device__ inline void drift(State<C> s, size_t i) {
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
template<class C>
__device__ inline void mix(State<C> s, size_t i) {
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
template<class C>
__device__ inline void save_angles(State<C> s, size_t i) {
  detail::Mem m(s);

  if (!m.h->error)
    m.tm[i] = m.vec[i];
}

/** @brief Publish stage: polar gram. Call once per logical element (see publish
 * for extent and order). */
template<class C>
__device__ inline void polar_gram(State<C> s, size_t i) {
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
template<class C>
__device__ inline void commit(State<C> s, size_t i) {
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
template<class C, bool Automatic>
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
template<bool Automatic, class C>
inline cudaError_t submit_publish(State<C> s, cudaStream_t stream) {
  if (!detail::valid(s))
    return cudaErrorInvalidValue;
  detail::Mem m(s);
  constexpr size_t D = C::d, K = C::k;
  if constexpr (!Automatic) {
    constexpr size_t n = 1;
    detail::map<publish_stage::begin<C>, n>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = K * K) {
    detail::map<publish_stage::correlation<C>, n, true>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = K * K) {
    detail::map<publish_stage::gram<C>, n, true><<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::align_solve<C::k><<<1, 128, 0, stream>>>(m);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (constexpr size_t n = 1) {
    detail::map<publish_stage::drift<C>, n, true>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = D * K) {
    detail::map<publish_stage::mix<C>, n, true><<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = K) {
    detail::map<publish_stage::save_angles<C>, n, true>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = K * K) {
    detail::map<publish_stage::polar_gram<C>, n, true>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  detail::polar_solve<C::k, false><<<1, 128, 0, stream>>>(m);
  if (auto e = cudaGetLastError(); e != cudaSuccess)
    return e;
  if (constexpr size_t n = D * K) {
    detail::map<publish_stage::commit<C>, n, true>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = 1) {
    detail::map<publish_stage::metadata<C, Automatic>, n, true>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  return cudaSuccess;
}
} // namespace detail
/** @brief Align and publish the learned basis without changing the cadence. */
template<class C>
inline cudaError_t publish(State<C> s, cudaStream_t stream = nullptr) {
  return detail::submit_publish<false>(s, stream);
}
namespace project_stage {
// 16x16 output tile: reuse each feature tile across samples and axes. All
// threads participate, including the final partial batch/axis tiles.
template<class C>
static __global__ void tiled_coordinates(State<C> s, const float *x,
                                         float *coords) {
  constexpr int rows = C::project_rows;
  constexpr size_t tiles = ((size_t(rows)+15)/16)*((size_t(C::k)+15)/16);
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
template<class C>
__device__ inline void begin(State<C> s, size_t i) {
  detail::Mem m(s);

  m.h->error = (!m.h->version) ? 3 : 0;
}

/** @brief Project stage: coordinates. Call once per logical element (see
 * project for extent and order). */
template<class C>
__device__ inline void coordinates(State<C> s, size_t i, const float *x,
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
template<class C>
__device__ inline void norms(State<C> s, size_t i, const float *x, float *norms) {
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
template<class C>
__device__ inline void ratio(State<C> s, size_t i, double *ratio) {
  constexpr int b = C::project_rows;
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
template<class C>
__device__ inline void residual(State<C> s, size_t i, const float *x,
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
template<class C>
__device__ inline void mean(State<C> s, size_t i) {
  constexpr int b = C::project_rows;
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
template<class C>
__device__ inline void covariance(State<C> s, size_t i) {
  constexpr int b = C::project_rows;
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
template<class C>
inline cudaError_t project(State<C> s, const float *x, float *coords,
                           float *norms, double *ratio,
                           float *residual = nullptr,
                           double *eigenvalues = nullptr,
                           cudaStream_t stream = nullptr) {
  constexpr int b = C::project_rows;
  if (!detail::valid(s) || !ratio || !x || !coords || !norms)
    return cudaErrorInvalidValue;
  detail::Mem m(s);
  constexpr size_t D = C::d, K = C::k;
  if (constexpr size_t n = 1) {
    detail::map<project_stage::begin<C>, n>
        <<<detail::grid(n), 128, 0, stream>>>(s);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = size_t(b) * K) {
    const size_t tiles = ((size_t(b) + 15) / 16) * ((K + 15) / 16);
    project_stage::tiled_coordinates<<<int(tiles > 65535 ? 65535 : tiles),
                                       dim3(16, 16), 0, stream>>>(
        s, x, coords);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = b) {
    detail::map<project_stage::norms<C>, n>
        <<<detail::grid(n), 128, 0, stream>>>(s, x, norms);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (constexpr size_t n = 1) {
    detail::map<project_stage::ratio<C>, n>
        <<<detail::grid(n), 128, 0, stream>>>(s, ratio);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
      return e;
  }
  if (residual) {
    if (constexpr size_t n = size_t(b) * D) {
      detail::map<project_stage::residual<C>, n>
          <<<detail::grid(n), 128, 0, stream>>>(s, x, residual);
      if (auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    }
  }
  if (eigenvalues) {
    if (constexpr size_t n = K) {
      detail::map<project_stage::mean<C>, n>
          <<<detail::grid(n), 128, 0, stream>>>(s);
      if (auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    }
    if (constexpr size_t n = K * K) {
      detail::map<project_stage::covariance<C>, n>
          <<<detail::grid(n), 128, 0, stream>>>(s);
      if (auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    }
    detail::spectrum<C::k><<<1, 128, 0, stream>>>(m, eigenvalues);
    return cudaGetLastError();
  }
  return cudaSuccess;
}

} // namespace stream_pca

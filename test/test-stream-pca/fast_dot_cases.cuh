// Included by unit.cu after CUDA/REQUIRE and the stream_pca namespace import.
#pragma once
#include <vector>

template <class T> static T *dot_buffer(size_t count) {
  T *p;
  CUDA(cudaMallocManaged(&p, count * sizeof(T)));
  return p;
}

template <int K, int D = K + 5> static void dot_shape_case() {
  constexpr int rows = 19;
  State<Config<D + 2, K, rows, rows, 2>> s{};
  s.d = D;
  s.rows = rows;
  s.publish_every = 0;
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  auto x = dot_buffer<float>(rows * D), u = dot_buffer<float>(rows * K),
       n = dot_buffer<float>(rows), res = dot_buffer<float>(rows * D);
  auto ratio = dot_buffer<double>(1), eig = dot_buffer<double>(K);
  CUDA(initialize(s));
  CUDA(project(s, nullptr, 0, nullptr, nullptr, ratio, nullptr, eig));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 3 && *ratio == 0);
  for (int c = 0; c < K; ++c) REQUIRE(eig[c] == 0);
  detail::Mem m(s);
  m.h->version = 1; // Known orthonormal basis; no solver in the oracle.
  m.h->error = 0;
  for (int f = 0; f < D; ++f) {
    m.dm[f] = m.lm[f] = 0;
    for (int c = 0; c < K; ++c)
      m.display[f*K+c] = float(m.learn[f*K+c] = c ? f == c + 3 : (f < 4 ? .5 : 0));
  }
  const float tiny = 1.f / 65536;
  for (int r = 0; r < rows; ++r)
    for (int f = 0; f < D; ++f)
      x[r*D+f] = f < 4 ? (f == 0 ? 4096 : f == 2 ? -4096 : tiny) :
                   f == D-1 ? 1e-12f : float((f+3*r)%7 - 3);
  CUDA(project(s, x, rows, u, n, ratio, res));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.warnings() == WARN_NONE);
  for (int r = 0; r < rows; ++r) {
    REQUIRE(u[r*K] == tiny);
    for (int c = 1; c < K; ++c) REQUIRE(u[r*K+c] == x[r*D+c+3]);
  }
  m.h->online = rows; m.h->prefix = m.h->crossing = 0;
  m.h->next_eta = 1;
  CUDA(train_stage::launch_scores(s, x, nullptr));
  CUDA(train_stage::launch_gradient(s, x, nullptr));
  CUDA(cudaDeviceSynchronize());
  for (int r = 0; r < rows; ++r) REQUIRE(m.y[r*K] == tiny);
  for (int f = 0; f < D; ++f)
    for (int c = 0; c < K; ++c) {
      double g = 0;
      for (int r = 0; r < rows; ++r) g += double(x[r*D+f]) * u[r*K+c];
      REQUIRE(std::fabs(m.raw[f*K+c] - (m.learn[f*K+c] + g/rows)) < 1e-9);
    }
  // Thresholds apply to a complete row, not zero/tiny coefficients; count
  // once even when K needs multiple tiles. Next gradient must use FP64.
  for (int f = 0; f < D; ++f) { x[f] = 1e-30f; x[D+f] = 0; }
  x[D] = 33554432.f;
  CUDA(train_stage::launch_scores(s, x, nullptr));
  CUDA(cudaDeviceSynchronize());
#if STREAM_PCA_FAST_PATH
  REQUIRE(s.warnings() == (WARN_FAST_EXTREME_SMALL | WARN_FAST_EXTREME_LARGE));
  REQUIRE(m.h->fallback_count == 2 && m.h->fast_dot_fallback == 1);
#else
  REQUIRE(s.warnings() == WARN_NONE && m.h->fallback_count == 0);
#endif
  REQUIRE(m.y[0] == 2. * double(x[0]));
  CUDA(project(s, x, 2, u, n, ratio));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && u[0] == 2*x[0] && u[K] == .5*x[D]);
  x[0] = std::numeric_limits<float>::infinity();
  CUDA(project(s, x, 1, u, n, ratio));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() != 0);
  CUDA(project(s, nullptr, 0, nullptr, nullptr, ratio, nullptr, eig));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && *ratio == 0 && m.h->last_total_energy == 0 && m.h->last_proj_energy == 0);
  CUDA(cudaFree(eig)); CUDA(cudaFree(ratio)); CUDA(cudaFree(res)); CUDA(cudaFree(n));
  CUDA(cudaFree(u)); CUDA(cudaFree(x)); CUDA(cudaFree(s.workspace));
}

static void dot_split_totals() {
  constexpr int D = 11, K = 8, R = 10000;
  State<Config<D+1,K,2,R,2>> s{}; s.d = D;
  s.bytes = workspace_bytes(s); CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  auto x = dot_buffer<float>(R*D), u = dot_buffer<float>(R*K), n = dot_buffer<float>(R);
  auto ratio = dot_buffer<double>(1);
  CUDA(initialize(s)); CUDA(cudaDeviceSynchronize());
  detail::Mem m(s); m.h->version = 1;
  for (int f=0; f<D; ++f) {
    m.dm[f] = f*.037;
    for (int c=0; c<K; ++c) m.display[f*K+c] = float(f==c);
  }
  for (int i=0; i<R*D; ++i) x[i] = float(std::sin(i*.053) * (1+i/(D*2000)));
  CUDA(project(s,x,R,u,n,ratio)); CUDA(cudaDeviceSynchronize());
  const double whole = *ratio, E = m.h->last_total_energy, P = m.h->last_proj_energy;
  REQUIRE(s.status() == 0 && P > 0 && E > P);
  std::vector<float> coords(u,u+R*K);
  double p=0,e=0;
  for (int r=0; r<R; r+=2000) {
    CUDA(project(s,x+r*D,2000,u,n,ratio)); CUDA(cudaDeviceSynchronize());
    REQUIRE(s.status() == 0);
    for (int i=0; i<2000*K; ++i) REQUIRE(u[i] == coords[r*K+i]);
    p+=m.h->last_proj_energy; e+=m.h->last_total_energy;
  }
  REQUIRE(std::fabs(p/e-whole)<1e-12 && std::fabs(p/P-1)<1e-12 && std::fabs(e/E-1)<1e-12);
  CUDA(cudaFree(ratio)); CUDA(cudaFree(n)); CUDA(cudaFree(u)); CUDA(cudaFree(x)); CUDA(cudaFree(s.workspace));
}
static void fast_dot_cases() {
  dot_shape_case<1>(); dot_shape_case<2,2688>(); dot_shape_case<6>(); dot_shape_case<8>();
  dot_shape_case<16>(); dot_shape_case<24>(); dot_shape_case<32>(); dot_shape_case<33>(); dot_shape_case<100>();
  dot_split_totals();
}

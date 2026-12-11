#include <cmath>
#include <common/stream-pca.cuh>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#define REQUIRE(x)                                                             \
  do {                                                                         \
    if (!(x)) {                                                                \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                     \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)
#define CUDA(x) REQUIRE((x) == cudaSuccess)
using namespace stream_pca;
static void crossing_burn_in() {
  State<Config<7, 1, 3, 3, 71>> s{};
  s.d = 2;
  s.burn = 5;
  s.bytes = workspace_bytes(s);
  REQUIRE(s.bytes > 0);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  auto bad = s;
  bad.bytes--;
  REQUIRE(initialize(bad) == cudaErrorInvalidValue);
  bad = s;
  bad.workspace = nullptr;
  REQUIRE(initialize(bad) == cudaErrorInvalidValue);
  CUDA(initialize(s));
  CUDA(cudaDeviceSynchronize());
  float *x;
  CUDA(cudaMallocManaged(&x, 10 * sizeof(float)));
  x[0] = -2;
  x[1] = 0;
  x[2] = 2;
  x[3] = 0;
  x[4] = x[5] = 0;
  bad = s;
  ++bad.d;
  REQUIRE(train(bad, x, 2) == cudaErrorInvalidValue);
  bad = s;
  --bad.burn;
  REQUIRE(publish(bad) == cudaErrorInvalidValue);
  REQUIRE(train(s, nullptr, 0) == cudaSuccess);
  REQUIRE(train(s, x, -1) == cudaErrorInvalidValue);
  REQUIRE(train(s, x, 4) == cudaErrorInvalidValue);
  REQUIRE(warm_start(s, x, 4) == cudaErrorInvalidValue);
  CUDA(train(s, x, s.max_train_rows));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.version() == 0 && s.samples() == 3 && s.updates() == 0);
  CUDA(warm_start(s, x, s.burn)); // Partial collection is not an empty state.
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 4 && s.samples() == 3 && s.updates() == 0);
  x[0] = -1;
  x[2] = 1;
  x[4] = std::numeric_limits<float>::quiet_NaN();
  x[5] = 1;
  CUDA(train(s, x, s.max_train_rows));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() != 0 && s.version() == 0 && s.samples() == 3);
  x[4] = 1;
  CUDA(train(s, x, s.max_train_rows));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.version() == 1 && s.samples() == 6);
  REQUIRE(std::fabs(s.display_basis()[0]) > 0.99999 &&
          std::fabs(s.display_basis()[1]) < 1e-6);
  // The suffix [1,1] gives (I+eta xx')e1 proportional to [1+eta,eta].
  const double trace = .999 * 2. + .001 * 2.,
               eta = std::fmin(.02 / (trace + 1e-24), .1 / 2.);
  REQUIRE(std::fabs(s.control()->eta - eta) < 1e-12);
  double *ratio, *eig;
  float *u, *r, *res;
  CUDA(cudaMallocManaged(&ratio, 8));
  CUDA(cudaMallocManaged(&eig, 8));
  CUDA(cudaMallocManaged(&u, 16));
  CUDA(cudaMallocManaged(&r, 16));
  CUDA(cudaMallocManaged(&res, 32));
  CUDA(project(s, x, s.max_project_rows, u, r, ratio, res, eig));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(std::fabs(*ratio - .75) < 1e-7 && std::fabs(*eig - 8. / 9) < 1e-7 &&
          std::fabs(r[2] - 1) < 1e-6 && std::fabs(res[5] - 1) < 1e-6);
  REQUIRE(s.control()->last_proj_energy == 3 &&
          s.control()->last_total_energy == 4);
  x[4] = std::numeric_limits<float>::infinity();
  u[0] = r[0] = res[0] = *eig = *ratio = -123;
  CUDA(project(s, x, 3, u, r, ratio, res, eig));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 1 && s.control()->last_proj_energy == 3);
  REQUIRE(u[0] == -123 && r[0] == -123 && res[0] == -123 && *ratio == -123 &&
          *eig == -123);
  CUDA(project(s, nullptr, 0, nullptr, nullptr, ratio, nullptr, eig));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && *ratio == 0 && *eig == 0 &&
          s.control()->last_total_energy == 0);
  x[4] = 1;
  CUDA(publish(s));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.version() == 2 && s.status() == 0 && s.control()->drift > 0);
  REQUIRE(std::fabs(s.display_basis()[1] / s.display_basis()[0] -
                    eta / (1 + eta)) < 2e-9);
  CUDA(cudaFree(ratio));
  CUDA(cudaFree(eig));
  CUDA(cudaFree(u));
  CUDA(cudaFree(r));
  CUDA(cudaFree(res));
  CUDA(cudaFree(x));
  CUDA(cudaFree(s.workspace));
}
template <int k> static void deficient_full_rank() {
  State<Config<k, k, 5, 5, 4>> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x;
  CUDA(cudaMallocManaged(&x, 5 * k * sizeof(float)));
  for (int i = 0; i < 5 * k; ++i)
    x[i] = 0;
  CUDA(initialize(s));
  CUDA(warm_start(s, x, s.burn));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.version() == 1);
  for (int i = 0; i < 5 * k; ++i)
    x[i] = float(std::sin(i * .17) + int(i % k == 0) * 8);
  CUDA(train(s, x, s.max_train_rows));
  CUDA(publish(s));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.version() == 2);
  auto w = s.display_basis();
  for (int a = 0; a < k; ++a)
    for (int b = 0; b < k; ++b) {
      double z = 0;
      for (int j = 0; j < k; ++j)
        z += w[j * k + a] * w[j * k + b];
      REQUIRE(std::fabs(z - (a == b)) < 1e-9);
    }
  double *rho;
  CUDA(cudaMallocManaged(&rho, 8));
  REQUIRE(project(s, nullptr, 1, nullptr, nullptr, rho) ==
          cudaErrorInvalidValue);
  REQUIRE(train(s, nullptr, 1) == cudaErrorInvalidValue);
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.samples() == 9);
  CUDA(cudaFree(rho));
  CUDA(cudaFree(x));
  CUDA(cudaFree(s.workspace));
}
static void small_resolved_axis() {
  State<Config<3, 2, 4, 4, 4>> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x;
  CUDA(cudaMallocManaged(&x, 48));
  float v[12] = {1, 0, 0, -1, 0, 0, 0, 0, 1e-8f, 0, 0, -1e-8f};
  for (int j = 0; j < 12; ++j)
    x[j] = v[j];
  CUDA(initialize(s));
  CUDA(train(s, x, s.max_train_rows));
  CUDA(cudaDeviceSynchronize());
  auto w = s.display_basis();
  REQUIRE(std::fabs(w[4] * w[4] + w[5] * w[5] - 1) < 1e-10);
  CUDA(cudaFree(x));
  CUDA(cudaFree(s.workspace));
}
using Aggressive = Config<2, 2, 3, 3, 2>;
static void polar_accuracy_or_rollback() {
  State<Aggressive> s{};
  s.gamma = 0;
  s.step = s.cap = 2e7;
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x;
  CUDA(cudaMallocManaged(&x, 24));
  for (int i = 0; i < 6; ++i)
    x[i] = float(i >= 4);
  CUDA(initialize(s));
  CUDA(train(s, x, s.max_train_rows));
  CUDA(cudaDeviceSynchronize());
  if (s.status())
    REQUIRE(s.version() == 0 && s.samples() == 0);
  else {
    auto w = stream_pca::detail::Mem(s).learn;
    REQUIRE(std::fabs(w[0] - 1) < 1e-8 && std::fabs(w[1]) < 1e-8);
  }
  CUDA(cudaFree(x));
  CUDA(cudaFree(s.workspace));
}
static void rotated_subspace_33() {
  constexpr int k = 33, d = 34, n = 66;
  State<Config<d, k, n, n, n>> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x, *u, *r, *res;
  double *ev, *rho;
  CUDA(cudaMallocManaged(&x, n * d * sizeof(float)));
  CUDA(cudaMallocManaged(&u, n * k * 4));
  CUDA(cudaMallocManaged(&r, n * 4));
  CUDA(cudaMallocManaged(&res, n * d * 4));
  CUDA(cudaMallocManaged(&ev, k * 8));
  CUDA(cudaMallocManaged(&rho, 8));
  for (int j = 0; j < n * d; ++j)
    x[j] = 0;
  for (int c = 0; c < k; ++c)
    for (int t = 0; t < 2; ++t) {
      int row = 2 * c + t;
      float z = float((t ? -1 : 1) * (k - c));
      x[row * d + c] = z;
      if (c == 0) {
        x[row * d] = .6f * z;
        x[row * d + k] = .8f * z;
      }
    }
  CUDA(initialize(s));
  CUDA(train(s, x, s.max_train_rows));
  CUDA(project(s, x, s.max_project_rows, u, r, rho, res, ev));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && std::fabs(*rho - 1) < 1e-6);
  for (int c = 0; c < k; ++c) {
    REQUIRE(principal_cosines(s)[c] == 1);
    REQUIRE(std::fabs(ev[c] - double(k - c) * (k - c) / k) < 2e-5);
  }
  // Probe = first rotated axis plus twice its unit normal.
  for (int j = 0; j < d; ++j)
    x[j] = 0;
  x[0] = -1;
  x[k] = 2;
  for (int i = d; i < n * d; ++i)
    x[i] = x[i % d];
  CUDA(project(s, x, s.max_project_rows, u, r, rho, res));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(std::fabs(*rho - .2) < 1e-6 && std::fabs(*r - 2) < 2e-5 &&
          std::fabs(res[0] + 1.6) < 1e-5 && std::fabs(res[k] - 1.2) < 1e-5);
  float before[k];
  for (int j = 0; j < k; ++j)
    before[j] = u[j];
  CUDA(train(s, x, s.max_train_rows));
  CUDA(project(s, x, s.max_project_rows, u, r, rho));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.version() == 1);
  for (int j = 0; j < k; ++j)
    REQUIRE(before[j] == u[j]);
  CUDA(publish(s));
  CUDA(project(s, x, s.max_project_rows, u, r, rho));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.version() == 2 && *rho > .2);
  CUDA(cudaFree(x));
  CUDA(cudaFree(u));
  CUDA(cudaFree(r));
  CUDA(cudaFree(res));
  CUDA(cudaFree(ev));
  CUDA(cudaFree(rho));
  CUDA(cudaFree(s.workspace));
}
static double outlier_step(float scale) {
  State<Config<2, 1, 8, 8, 2>> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x;
  CUDA(cudaMallocManaged(&x, 16 * sizeof(float)));
  for (int i = 0; i < 16; ++i)
    x[i] = 0;
  x[0] = -scale;
  x[2] = scale;
  CUDA(initialize(s));
  CUDA(warm_start(s, x, s.burn));
  CUDA(cudaDeviceSynchronize());
  x[0] = x[2] = 0;
  x[14] = x[15] = 100 * scale;
  CUDA(train(s, x, s.max_train_rows));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0);
  double eta = s.control()->eta;
  REQUIRE(std::fabs(eta * 20000 * scale * scale - s.cap) < 1e-12);
  CUDA(publish(s));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0);
  double slope = s.display_basis()[1] / s.display_basis()[0];
  CUDA(cudaFree(x));
  CUDA(cudaFree(s.workspace));
  return slope;
}
static void long_rank_one_burn() {
  State<Config<5000, 2, 4, 4, 4>> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x;
  CUDA(cudaMallocManaged(&x, 4 * s.d * sizeof(float)));
  const float scales[] = {1, 1.25f, -1, -1.25f};
  for (int b = 0; b < 4; ++b)
    for (int j = 0; j < s.d; ++j)
      x[b * s.d + j] = scales[b] * (j ? 1.f : 44040192.f);
  CUDA(initialize(s));
  CUDA(train(s, x, s.max_train_rows));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.version() == 1);
  auto w = s.display_basis();
  for (int p = 0; p < 2; ++p)
    for (int q = 0; q < 2; ++q) {
      double dot = 0;
      for (int j = 0; j < s.d; ++j)
        dot += double(w[2 * j + p]) * w[2 * j + q];
      REQUIRE(std::fabs(dot - (p == q)) < 2e-6);
    }
  CUDA(cudaFree(x));
  CUDA(cudaFree(s.workspace));
}
// Symmetric batches with covariance diag(3, 4/3, 1/3): the gapped top
// projector is diag(1,1,0), independent of axis signs and online step.
static void scheduled_trajectory() {
  using C = Config<3, 2, 6, 6, 6>;
  State<C> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x, *u, *r;
  double *rho;
  CUDA(cudaMallocManaged(&x, 18 * sizeof(float)));
  CUDA(cudaMallocManaged(&u, 12 * sizeof(float)));
  CUDA(cudaMallocManaged(&r, 6 * sizeof(float)));
  CUDA(cudaMallocManaged(&rho, sizeof(double)));
  for (int i = 0; i < 18; ++i)
    x[i] = 0;
  x[0] = 3;
  x[3] = -3;
  x[7] = 2;
  x[10] = -2;
  x[14] = 1;
  x[17] = -1;
  CUDA(initialize(s));
  CUDA(warm_start(s, x, s.burn));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.updates() == 0 && s.version() == 1);
  CUDA(warm_start(s, x, s.burn));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() != 0 && s.samples() == 6 && s.version() == 1);
  for (int step = 1; step <= 100; ++step) {
    if (step == 16) {
      x[0] = std::numeric_limits<float>::quiet_NaN();
      CUDA(train(s, x, s.max_train_rows));
      CUDA(cudaDeviceSynchronize());
      REQUIRE(s.status() != 0 && s.updates() == 15 && s.version() == 1);
      x[0] = 3;
    }
    CUDA(train(s, x, s.max_train_rows));
    if (step == 21)
      CUDA(publish(s));
    CUDA(cudaDeviceSynchronize());
    REQUIRE(s.status() == 0 && s.updates() == step &&
            s.samples() == 6 * (step + 1));
    REQUIRE(s.version() == 1 + step / 16 + (step >= 21));
  }
  CUDA(project(s, x, s.max_project_rows, u, r, rho));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && std::fabs(*rho - 13. / 14) < 1e-4);
  const float *w = s.display_basis();
  double projector_error = 0, gram_error = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double z = double(w[2 * i]) * w[2 * j] +
                 double(w[2 * i + 1]) * w[2 * j + 1] - (i == j && i < 2);
      projector_error += z * z;
    }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) {
      double z = -(i == j);
      for (int f = 0; f < 3; ++f)
        z += double(w[2 * f + i]) * w[2 * f + j];
      gram_error += z * z;
    }
  REQUIRE(std::sqrt(gram_error) < 1e-4 && std::sqrt(projector_error) < 1e-4);
  CUDA(cudaFree(x));
  CUDA(cudaFree(u));
  CUDA(cudaFree(r));
  CUDA(cudaFree(rho));
  CUDA(cudaFree(s.workspace));
}
// With FP32 display columns, ||x||^2 - ||W'x||^2 is not the squared
// reconstruction residual. Check the almost-in-plane case at a large DC shift.
static void near_plane_residual() {
  State<Config<2, 1, 2, 1, 2>> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x, *coords, *norm, *res;
  double *ratio;
  CUDA(cudaMallocManaged(&x, 4 * sizeof(float)));
  CUDA(cudaMallocManaged(&coords, sizeof(float)));
  CUDA(cudaMallocManaged(&norm, sizeof(float)));
  CUDA(cudaMallocManaged(&res, 2 * sizeof(float)));
  CUDA(cudaMallocManaged(&ratio, sizeof(double)));
  constexpr float dc = 1048576.f;
  x[0] = dc + 3;
  x[1] = dc + 4;
  x[2] = dc - 3;
  x[3] = dc - 4;
  CUDA(initialize(s));
  CUDA(warm_start(s, x, s.burn));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0);
  const double a = s.display_basis()[0], b = s.display_basis()[1];
  const double y = 3 * a + 4 * b;
  const double r0 = 3 - y * a, r1 = 4 - y * b;
  const double expected = std::hypot(r0, r1);
  REQUIRE(expected > 0 && expected < 1e-6);
  for (bool vector_requested : {false, true}) {
    CUDA(project(s, x, s.max_project_rows, coords, norm, ratio,
                 vector_requested ? res : nullptr));
    CUDA(cudaDeviceSynchronize());
    REQUIRE(s.status() == 0 && std::fabs(*coords - y) < 5e-7);
    REQUIRE(std::fabs(*norm - expected) <= 1e-5 * expected);
    if (vector_requested) {
      REQUIRE(std::fabs(res[0] - r0) <= 1e-5 * expected);
      REQUIRE(std::fabs(res[1] - r1) <= 1e-5 * expected);
    }
  }
  CUDA(cudaFree(x));
  CUDA(cudaFree(coords));
  CUDA(cudaFree(norm));
  CUDA(cudaFree(res));
  CUDA(cudaFree(ratio));
  CUDA(cudaFree(s.workspace));
}
using FrozenDisplay = Config<2, 1, 2, 1, 2>;
// Inject a singular display into the device workspace so training succeeds but
// the automatic publication's polar factor cannot be formed.
static void failed_auto_publish() {
  State<FrozenDisplay> s{};
  s.publish_every = 1;
  s.alpha = 0;
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x;
  CUDA(cudaMallocManaged(&x, 4 * sizeof(float)));
  x[0] = -1;
  x[1] = 0;
  x[2] = 1;
  x[3] = 0;
  CUDA(initialize(s));
  CUDA(warm_start(s, x, s.burn));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.version() == 1);
  detail::Mem m(s);
  const float saved = m.display[0];
  m.display[0] = 0;
  CUDA(train(s, x, s.max_train_rows));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 5 && s.version() == 1 && s.samples() == 4 &&
          s.updates() == 1);
  REQUIRE(m.display[0] == 0 && m.display[1] == 0 && m.angles[0] == 1);
  m.display[0] = saved;
  CUDA(publish(s));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.version() == 2 && s.samples() == 4 &&
          s.updates() == 1);
  CUDA(cudaFree(x));
  CUDA(cudaFree(s.workspace));
}
// A moving rank-one covariance tests the update itself: leaving the learning
// basis frozen passes a stationary-spectrum test, but not this trajectory.
static void moving_rank_one_oracle() {
  using C = Config<2, 1, 2, 2, 2>;
  State<C> s{};
  s.publish_every = 10;
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x, *coords, *norms;
  double *ratio;
  CUDA(cudaMallocManaged(&x, 4 * sizeof(float)));
  CUDA(cudaMallocManaged(&coords, 2 * sizeof(float)));
  CUDA(cudaMallocManaged(&norms, 2 * sizeof(float)));
  CUDA(cudaMallocManaged(&ratio, sizeof(double)));
  x[0] = 1;
  x[1] = 0;
  x[2] = -1;
  x[3] = 0;
  CUDA(initialize(s));
  CUDA(warm_start(s, x, s.burn));
  CUDA(cudaDeviceSynchronize());
  double wx = 1, wy = 0, trace = 1, mx = 0, my = 0;
  for (int t = 1; t <= 100; ++t) {
    const float vy = float(.5 + .25 * std::sin(.1 * t));
    x[0] = 1.25f;
    x[1] = vy - .125f;
    x[2] = -.75f;
    x[3] = -vy - .125f;
    const double ax = x[0] - mx, ay = x[1] - my, bx = x[2] - mx, by = x[3] - my;
    const double ea = ax * ax + ay * ay, eb = bx * bx + by * by;
    trace = (.999 * .999) * trace + (1 - .999 * .999) * (ea + eb) / 2;
    const double eta =
        std::fmin(.02 / (trace + 1e-24), .1 / (std::fmax(ea, eb) + 1e-24));
    const double ya = ax * wx + ay * wy, yb = bx * wx + by * wy;
    wx += eta * (ax * ya + bx * yb) / 2;
    wy += eta * (ay * ya + by * yb) / 2;
    const double length = std::hypot(wx, wy);
    wx /= length;
    wy /= length;
    const double forget = 1 - .99999 * .99999;
    mx += forget * (ax + bx) / 2;
    my += forget * (ay + by) / 2;
    CUDA(train(s, x, s.max_train_rows));
    CUDA(cudaDeviceSynchronize());
    REQUIRE(s.status() == 0);
  }
  CUDA(project(s, x, s.max_project_rows, coords, norms, ratio));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.version() == 11 && s.updates() == 100);
  const double a = s.display_basis()[0], b = s.display_basis()[1];
  REQUIRE(std::fabs(a * a + b * b - 1) <= 1e-4);
  const double px = a * a - wx * wx, py = b * b - wy * wy,
               pxy = a * b - wx * wy;
  REQUIRE(std::sqrt(px * px + py * py + 2 * pxy * pxy) <= 1e-4);
  const detail::Mem m(s);
  REQUIRE(std::fabs(m.dm[0] - mx) < 1e-10 && std::fabs(m.dm[1] - my) < 1e-10);
  double total = 0, projected = 0;
  for (int row = 0; row < 2; ++row) {
    const double vx = x[row * 2] - mx, vy = x[row * 2 + 1] - my;
    const double score = vx * wx + vy * wy;
    total += vx * vx + vy * vy;
    projected += score * score;
    REQUIRE(std::fabs(norms[row] -
                      std::hypot(vx - score * wx, vy - score * wy)) <= 1e-4);
  }
  REQUIRE(std::fabs(*ratio - projected / total) <= 1e-4);
  CUDA(cudaFree(x));
  CUDA(cudaFree(coords));
  CUDA(cudaFree(norms));
  CUDA(cudaFree(ratio));
  CUDA(cudaFree(s.workspace));
}
// The leading +/-2^25 components cancel exactly on every display axis.
// Coordinates of order one must survive even when residual energy dominates.
static void cancellation_projection() {
  State<Config<4, 3, 2, 2, 2>> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x, *coords, *norms, *residual;
  double *ratio, *eig;
  CUDA(cudaMallocManaged(&x, 8 * sizeof(float)));
  CUDA(cudaMallocManaged(&coords, 6 * sizeof(float)));
  CUDA(cudaMallocManaged(&norms, 2 * sizeof(float)));
  CUDA(cudaMallocManaged(&residual, 8 * sizeof(float)));
  CUDA(cudaMallocManaged(&ratio, sizeof(double)));
  CUDA(cudaMallocManaged(&eig, 3 * sizeof(double)));
  for (int i = 0; i < 8; ++i)
    x[i] = 0;
  CUDA(initialize(s));
  CUDA(warm_start(s, x, s.burn));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.version() == 1);
  const float h = float(1 / std::sqrt(2.));
  const float w[] = {.5f, .5f, 0, .5f, -.5f, h, .5f, .5f, 0, .5f, -.5f, -h};
  detail::Mem m(s);
  for (int i = 0; i < 12; ++i)
    m.display[i] = w[i];
  x[0] = 33554432.f;
  x[1] = 1;
  x[2] = -x[0];
  x[3] = 1;
  for (int j = 0; j < 4; ++j)
    x[4 + j] = -x[j];
  for (bool with_vector : {false, true}) {
    CUDA(project(s, x, s.max_project_rows, coords, norms, ratio,
                 with_vector ? residual : nullptr, eig));
    CUDA(cudaDeviceSynchronize());
    REQUIRE(s.status() == 0);
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 3; ++c) {
        double y = 0;
        for (int f = 0; f < 4; ++f)
          y += double(x[4 * r + f]) * w[3 * f + c];
        REQUIRE(std::fabs(coords[3 * r + c] - y) < 1e-6);
      }
    // Projected rows +/-(1,-1,0) have population covariance spectrum (2,0,0).
    REQUIRE(std::fabs(eig[0] - 2) < 1e-6 && std::fabs(eig[1]) < 1e-6 &&
            std::fabs(eig[2]) < 1e-6);
  }
  CUDA(cudaFree(x));
  CUDA(cudaFree(coords));
  CUDA(cudaFree(norms));
  CUDA(cudaFree(residual));
  CUDA(cudaFree(ratio));
  CUDA(cudaFree(eig));
  CUDA(cudaFree(s.workspace));
}
// Non-cooperative GPUs use this block-only solver. Force that branch on any
// GPU; an odd order also exercises the dummy axis in the parallel rotation
// schedule.
static void odd_fallback_eigensystem() {
  constexpr int n = 49;
  State<Config<4, 2, 2, 2, n>> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  CUDA(initialize(s));
  CUDA(cudaDeviceSynchronize());
  detail::Mem m(s);
  m.h->crossing = 1;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      m.mat[i * n + j] = (i == j ? 2. : std::abs(i - j) == 1 ? .25 : 0.);
  detail::large_jacobi<false><<<1, 256>>>(m, n);
  CUDA(cudaGetLastError());
  CUDA(cudaDeviceSynchronize());
  REQUIRE(!s.status());
  for (int c = 0; c < n; ++c) {
    double lambda = 2 + .5 * std::cos((c + 1) * std::acos(-1.) / (n + 1));
    REQUIRE(std::abs(m.mat[c * n + c] - lambda) < 1e-11);
    for (int i = 0; i < n; ++i) {
      double v = m.vec[i * n + c];
      double av = 2 * v + (i ? .25 * m.vec[(i - 1) * n + c] : 0) +
                  (i + 1 < n ? .25 * m.vec[(i + 1) * n + c] : 0);
      REQUIRE(std::abs(av - lambda * v) < 1e-10);
    }
  }
  CUDA(cudaFree(s.workspace));
}
static void reject_output_overflow() {
  State<Config<1,1,2,1,2>> s{};s.bytes=workspace_bytes(s);CUDA(cudaMallocManaged(&s.workspace,s.bytes));
  float *x;double *q;CUDA(cudaMallocManaged(&x,4*sizeof(float)));CUDA(cudaMallocManaged(&q,sizeof(double)));
  x[0]=x[1]=-FLT_MAX;x[2]=x[3]=123.f;*q=123.;CUDA(initialize(s));CUDA(warm_start(s,x,2));CUDA(cudaDeviceSynchronize());REQUIRE(s.status()==0);
  x[0]=FLT_MAX;CUDA(project(s,x,1,x+2,x+3,q));CUDA(cudaDeviceSynchronize());REQUIRE(s.status()==1 && x[2]==123.f && x[3]==123.f && *q==123.);
  CUDA(cudaFree(x));CUDA(cudaFree(q));CUDA(cudaFree(s.workspace));
}
#include "counters_cases.cuh"
#include "polar_cases.cuh"
#include "crossing_cases.cuh"
#include "snapshot_cases.cuh"
#include "fast_dot_cases.cuh"
int main() {
  reject_output_overflow(); counters_cases();
  std::fprintf(stderr,"test: polar_cases\n"); polar_cases();
  std::fprintf(stderr,"test: crossing_equivalence_case\n"); crossing_equivalence_case();
  std::fprintf(stderr,"test: snapshot_cases\n"); snapshot_cases();
  std::fprintf(stderr,"test: fast_dot_cases\n"); fast_dot_cases();
  std::fprintf(stderr,"test: odd_fallback_eigensystem\n"); odd_fallback_eigensystem();
  std::fprintf(stderr,"test: cancellation_projection\n"); cancellation_projection();
  std::fprintf(stderr,"test: moving_rank_one_oracle\n"); moving_rank_one_oracle();
  std::fprintf(stderr,"test: failed_auto_publish\n"); failed_auto_publish();
  std::fprintf(stderr,"test: near_plane_residual\n"); near_plane_residual();
  std::fprintf(stderr,"test: scheduled_trajectory\n"); scheduled_trajectory();
  std::fprintf(stderr,"test: long_rank_one_burn\n"); long_rank_one_burn();
  double slope = outlier_step(1);
  REQUIRE(std::fabs(slope - outlier_step(10)) < 1e-7 && slope > 0);
  std::fprintf(stderr,"test: rotated_subspace_33\n"); rotated_subspace_33();
  std::fprintf(stderr,"test: polar_accuracy_or_rollback\n"); polar_accuracy_or_rollback();
  std::fprintf(stderr,"test: small_resolved_axis\n"); small_resolved_axis();
  std::fprintf(stderr,"test: crossing_burn_in\n"); crossing_burn_in();
  std::fprintf(stderr,"test: deficient_full_rank<1>\n"); deficient_full_rank<1>();
  std::fprintf(stderr,"test: deficient_full_rank<2>\n"); deficient_full_rank<2>();
  std::fprintf(stderr,"test: deficient_full_rank<32>\n"); deficient_full_rank<32>();
  std::fprintf(stderr,"test: deficient_full_rank<33>\n"); deficient_full_rank<33>();
  std::puts("stream-pca tests passed");
}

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
  State<Config<2, 1, 3, 3, 5>> s{};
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
  CUDA(cudaMallocManaged(&x, 8 * sizeof(float)));
  x[0] = -2;
  x[1] = 0;
  x[2] = 2;
  x[3] = 0;
  x[4] = x[5] = 0;
  CUDA(train(s, x));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.version() == 0);
  x[0] = -1;
  x[2] = 1;
  x[4] = std::numeric_limits<float>::quiet_NaN();
  x[5] = 1;
  CUDA(train(s, x));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() != 0 && s.version() == 0 && s.samples() == 3);
  x[4] = 1;
  CUDA(train(s, x));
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
  CUDA(project(s, x, u, r, ratio, res, eig));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(std::fabs(*ratio - .75) < 1e-7 && std::fabs(*eig - 8. / 9) < 1e-7 &&
          std::fabs(r[2] - 1) < 1e-6 && std::fabs(res[5] - 1) < 1e-6);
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
template<int k> static void deficient_full_rank() {
  State<Config<k, k, 5, 5, 4>> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x;
  CUDA(cudaMallocManaged(&x, 5 * k * sizeof(float)));
  for (int i = 0; i < 5 * k; ++i)
    x[i] = 0;
  CUDA(initialize(s));
  CUDA(warm_start(s, x));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status() == 0 && s.version() == 1);
  for (int i = 0; i < 5 * k; ++i)
    x[i] = float(std::sin(i * .17) + int(i % k == 0) * 8);
  CUDA(train(s, x));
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
  REQUIRE(project(s, nullptr, nullptr, nullptr, rho) == cudaErrorInvalidValue);
  REQUIRE(train(s, nullptr) == cudaErrorInvalidValue);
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
  CUDA(train(s, x));
  CUDA(cudaDeviceSynchronize());
  auto w = s.display_basis();
  REQUIRE(std::fabs(w[4] * w[4] + w[5] * w[5] - 1) < 1e-10);
  CUDA(cudaFree(x));
  CUDA(cudaFree(s.workspace));
}
struct Aggressive : Config<2, 2, 3, 3, 2> {
  static constexpr double gamma = 0, step = 2e7, cap = 2e7;
};
static void polar_accuracy_or_rollback() {
  State<Aggressive> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  float *x;
  CUDA(cudaMallocManaged(&x, 24));
  for (int i = 0; i < 6; ++i)
    x[i] = float(i >= 4);
  CUDA(initialize(s));
  CUDA(train(s, x));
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
  CUDA(train(s, x));
  CUDA(project(s, x, u, r, rho, res, ev));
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
  for (int i = d; i < n * d; ++i) x[i] = x[i % d];
  CUDA(project(s, x, u, r, rho, res));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(std::fabs(*rho - .2) < 1e-6 && std::fabs(*r - 2) < 2e-5 &&
          std::fabs(res[0] + 1.6) < 1e-5 && std::fabs(res[k] - 1.2) < 1e-5);
  float before[k];
  for (int j = 0; j < k; ++j)
    before[j] = u[j];
  CUDA(train(s, x));
  CUDA(project(s, x, u, r, rho));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.version() == 1);
  for (int j = 0; j < k; ++j)
    REQUIRE(before[j] == u[j]);
  CUDA(publish(s));
  CUDA(project(s, x, u, r, rho));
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
  CUDA(warm_start(s, x));
  CUDA(cudaDeviceSynchronize());
  x[0] = x[2] = 0;
  x[14] = x[15] = 100 * scale;
  CUDA(train(s, x));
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
  CUDA(train(s, x));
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
  CUDA(cudaMallocManaged(&x, 18*sizeof(float)));
  CUDA(cudaMallocManaged(&u, 12*sizeof(float)));
  CUDA(cudaMallocManaged(&r, 6*sizeof(float)));
  CUDA(cudaMallocManaged(&rho, sizeof(double)));
  for (int i=0;i<18;++i) x[i]=0;
  x[0]=3; x[3]=-3; x[7]=2; x[10]=-2; x[14]=1; x[17]=-1;
  CUDA(initialize(s));
  CUDA(warm_start(s,x));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status()==0 && s.updates()==0 && s.version()==1);
  CUDA(warm_start(s,x));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status()!=0 && s.samples()==6 && s.version()==1);
  for(int step=1;step<=100;++step) {
    if(step==16) {
      x[0]=std::numeric_limits<float>::quiet_NaN();
      CUDA(train(s,x));
      CUDA(cudaDeviceSynchronize());
      REQUIRE(s.status()!=0 && s.updates()==15 && s.version()==1);
      x[0]=3;
    }
    CUDA(train(s,x));
    if(step==21) CUDA(publish(s));
    CUDA(cudaDeviceSynchronize());
    REQUIRE(s.status()==0 && s.updates()==step && s.samples()==6*(step+1));
    REQUIRE(s.version()==1+step/16+(step>=21));
  }
  CUDA(project(s,x,u,r,rho));
  CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status()==0 && std::fabs(*rho-13./14)<1e-4);
  const float *w=s.display_basis();
  double projector_error=0, gram_error=0;
  for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
    double z=double(w[2*i])*w[2*j]+double(w[2*i+1])*w[2*j+1]-(i==j && i<2);
    projector_error+=z*z;
  }
  for(int i=0;i<2;++i) for(int j=0;j<2;++j) {
    double z=-(i==j);
    for(int f=0;f<3;++f) z+=double(w[2*f+i])*w[2*f+j];
    gram_error+=z*z;
  }
  REQUIRE(std::sqrt(gram_error)<1e-4 && std::sqrt(projector_error)<1e-4);
  CUDA(cudaFree(x)); CUDA(cudaFree(u)); CUDA(cudaFree(r)); CUDA(cudaFree(rho));
  CUDA(cudaFree(s.workspace));
}
int main() {
  scheduled_trajectory();
  long_rank_one_burn();
  double slope = outlier_step(1);
  REQUIRE(std::fabs(slope - outlier_step(10)) < 1e-7 && slope > 0);
  rotated_subspace_33();
  polar_accuracy_or_rollback();
  small_resolved_axis();
  crossing_burn_in();
  deficient_full_rank<1>();
  deficient_full_rank<2>();
  deficient_full_rank<32>();
  deficient_full_rank<33>();
  std::puts("stream-pca tests passed");
}

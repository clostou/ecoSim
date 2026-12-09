#include <common/stream-pca.cuh>
#include <cstdio>
#include <cstdlib>
using namespace stream_pca;
void check(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
    std::exit(1);
  }
}
__global__ void fill(float *x, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    unsigned v = unsigned(i) * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28) + 4)) ^ v) * 277803737u;
    x[i] = float((v >> 22) ^ v) / 4294967296.f;
  }
}
template <class F>
void measure(State s, const char *label, int n, int repeat, F op) {
  cudaEvent_t a, b;
  check(cudaEventCreate(&a));
  check(cudaEventCreate(&b));
  check(cudaEventRecord(a));
  for (int j = 0; j < repeat; ++j)
    check(op());
  check(cudaEventRecord(b));
  check(cudaEventSynchronize(b));
  float ms;
  check(cudaEventElapsedTime(&ms, a, b));
  int status;
  check(cudaMemcpy(&status, &s.control()->error, sizeof(int),
                   cudaMemcpyDeviceToHost));
  if (status) {
    std::fprintf(stderr, "%s numerical status %d\n", label, status);
    std::exit(1);
  }
  ms /= repeat;
  std::printf("%-12s B=%5d  %9.3f ms   %10.1f rows/s\n", label, n, ms,
              1000. * n / ms);
  check(cudaEventDestroy(a));
  check(cudaEventDestroy(b));
}
int main() {
  State s{};
  s.d = 5000;
  s.k = 32;
  s.capacity = 10000;
  s.burn = 512;
  s.bytes = workspace_bytes(s);
  cudaDeviceProp gpu{};
  check(cudaGetDeviceProperties(&gpu, 0));
  std::printf("%s D=%d k=%d workspace=%zu bytes\n", gpu.name, s.d, s.k,
              s.bytes);
  check(cudaMalloc(&s.workspace, s.bytes));
  float *x, *u, *r;
  double *rho;
  check(cudaMalloc(&x, size_t(s.capacity) * s.d * 4));
  check(cudaMalloc(&u, size_t(s.capacity) * s.k * 4));
  check(cudaMalloc(&r, s.capacity * 4));
  check(cudaMalloc(&rho, 8));
  fill<<<1024, 256>>>(x, size_t(s.capacity) * s.d);
  check(cudaDeviceSynchronize());
  check(initialize(s));
  check(train(s, x, s.burn));
  check(cudaDeviceSynchronize());
  check(initialize(s));
  measure(s, "burn-in", s.burn, 1, [&] { return train(s, x, s.burn); });
  check(train(s, x, 128));
  check(publish(s));
  check(project(s, x, s.capacity, u, r, rho));
  check(cudaDeviceSynchronize());
  measure(s, "online", 128, 5, [&] { return train(s, x, 128); });
  measure(s, "publish", 1, 5, [&] { return publish(s); });
  measure(s, "project", s.capacity, 5,
          [&] { return project(s, x, s.capacity, u, r, rho); });
  check(cudaFree(x));
  check(cudaFree(u));
  check(cudaFree(r));
  check(cudaFree(rho));
  check(cudaFree(s.workspace));
}

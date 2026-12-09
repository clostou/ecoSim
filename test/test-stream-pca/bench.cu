#include <common/stream-pca.cuh>
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {
using namespace stream_pca;
constexpr int rows = 128, project_rows = 10000, burn = 512, repeats = 20;
constexpr char variant = "?ABC"[PCA_VARIANT];
void ck(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
__global__ void fill(float *x, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    unsigned v = unsigned(i) * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28) + 4)) ^ v) * 277803737u;
    x[i] = float((v >> 22) ^ v) / 4294967296.f;
  }
}
template<class T> struct Buffer {
  T *p;
  explicit Buffer(size_t n) { ck(cudaMalloc(&p, n * sizeof(T))); }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer &) = delete;
};
struct Interval {
  cudaEvent_t a,b;
  Interval() { ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b)); }
  ~Interval() { cudaEventDestroy(a); cudaEventDestroy(b); }
  void start() { ck(cudaEventRecord(a)); }
  void stop() { ck(cudaEventRecord(b)); }
  float ms() const { float v; ck(cudaEventElapsedTime(&v,a,b)); return v; }
};
struct Counts { unsigned long long seen,version,updates; };
enum Stage { warm,online,show,projection,scheduled };
const char *const names[] = {"warm_start","train","publish","project","periodic"};

template<int D,int K,int Every> struct Run {
#if PCA_VARIANT == 1
  State s{};
#else
  State<Config<D,K,rows,project_rows,burn,Every>> s{};
#endif
  float *x,*coords,*norms;
  double *ratio;
  Run(float *data,float *u,float *r,double *rho):x(data),coords(u),norms(r),ratio(rho) {
#if PCA_VARIANT == 1
    s.d=D; s.k=K; s.capacity=project_rows; s.burn=burn;
#endif
    s.bytes=workspace_bytes(s); ck(cudaMalloc(&s.workspace,s.bytes));
  }
  ~Run() { cudaFree(s.workspace); }
  Counts counts() {
    detail::Control c{};
    ck(cudaMemcpy(&c,s.control(),sizeof(c),cudaMemcpyDeviceToHost));
    if(c.error) throw std::runtime_error("device PCA status " + std::to_string(c.error));
#if PCA_VARIANT == 1
    return {c.seen,c.version,c.seen < burn ? 0 : (c.seen-burn)/rows};
#else
    return {c.seen,c.version,c.updates};
#endif
  }
  void verify(int updates,int ver) {
    Counts c=counts();
    if(c.seen!=burn+rows*updates || c.version!=ver || c.updates!=updates)
      throw std::runtime_error("unexpected seen/version/updates: " + std::to_string(c.seen) + "/" + std::to_string(c.version) + "/" + std::to_string(c.updates));
  }
  void start() {
#if PCA_VARIANT == 1
    ck(train(s,x,burn));
#else
    ck(warm_start(s,x));
#endif
  }
  void step(int i) {
    // Disjoint from burn; sequence restarts after warm-up, not at group boundaries.
    const float *batch=x+size_t(burn+(i%((project_rows-burn)/rows))*rows)*D;
#if PCA_VARIANT == 1
    ck(train(s,batch,rows));
    if(Every && (i+1)%(Every ? Every : 1)==0) ck(publish(s));
#else
    ck(train(s,batch));
#endif
  }
  void op(Stage stage,int i) {
    if(stage==warm) start();
    else if(stage==online || stage==scheduled) step(i);
    else if(stage==show) ck(publish(s));
    else {
#if PCA_VARIANT == 1
      ck(project(s,x,project_rows,coords,norms,ratio));
#else
      ck(project(s,x,coords,norms,ratio));
#endif
    }
  }
  static void row(FILE *out,Stage stage,int group,int n,double ms,int pubs,int updates,int ver) {
    std::fprintf(out,"%c,%d,%d,%s,%d,%d,%.9f,%d,%d,%d\n",variant,D,K,names[stage],group,n,ms/n,pubs,updates,ver);
    std::fflush(out);
  }
  void measure(FILE *out) {
    Interval g;
    std::array<Interval,repeats> samples;
    if(!Every) for(int j=0;j<=5;++j) {
      ck(initialize(s)); g.start(); start(); g.stop(); verify(0,1);
      if(j) row(out,warm,j,1,g.ms(),1,0,1);
    }
    if(Every) { ck(initialize(s)); start(); verify(0,1); }
    Buffer<unsigned char> ready(s.bytes);
    ck(cudaMemcpy(ready.p,s.workspace,s.bytes,cudaMemcpyDeviceToDevice));
    auto reset=[&] { ck(cudaMemcpy(s.workspace,ready.p,s.bytes,cudaMemcpyDeviceToDevice)); };
    for(Stage stage : {online,show,projection,scheduled}) {
      if((stage==scheduled)!=(Every!=0)) continue;
      reset();
      for(int i=0;i<10;++i) { if(stage==show) step(i); op(stage,i); }
      verify(stage==projection?0:10,stage==show?11:1);
      reset();
      for(int j=0;j<5;++j) {
        if(stage!=show) g.start();
        for(int q=0;q<repeats;++q) {
          int i=j*repeats+q;
          if(stage==show) { step(i); samples[q].start(); }
          op(stage,i);
          if(stage==show) samples[q].stop();
        }
        if(stage!=show) g.stop();
        const int end=(j+1)*repeats;
        const int pubs=stage==show?end:(stage==scheduled?end/16:0);
        const int before=stage==show?end-repeats:(stage==scheduled?(end-repeats)/16:0);
        verify(stage==projection?0:end,1+pubs);
        double ms=0;
        if(stage==show) for(const auto &sample:samples) ms+=sample.ms();
        else ms=g.ms();
        row(out,stage,j+1,repeats,ms,pubs-before,stage==projection?0:repeats,1+pubs);
      }
    }
  }
  void profile() {
    ck(initialize(s)); ck(cudaDeviceSynchronize()); ck(cudaProfilerStart());
    for(Stage stage : {warm,online,show,projection}) {
      nvtxRangePushA(names[stage]); op(stage,0); ck(cudaDeviceSynchronize()); nvtxRangePop();
      verify(stage==warm?0:1,stage>=show?2:1);
    }
    ck(cudaProfilerStop());
  }
  // Keep D2H checks outside timing; group totals alone cannot distinguish
  // a correct cadence from one consistently shifted within the same group.
  void audit() {
    ck(initialize(s)); start(); verify(0,1);
    for(int i=0;i<100;++i) { step(i); verify(i+1,1+(i+1)/16); }
    std::fprintf(stderr,"%c verified publication steps 16,32,48,64,80,96\n",variant);
  }
};

template<int D,int K> void point(FILE *out,bool profile) {
  std::fprintf(stderr,"%c D=%d K=%d\n",variant,D,K);
  Buffer<float> x(size_t(project_rows)*D),u(project_rows*K),r(project_rows);
  Buffer<double> rho(1);
  fill<<<1024,256>>>(x.p,size_t(project_rows)*D); ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
  { Run<D,K,0> run(x.p,u.p,r.p,rho.p); if(profile) { run.profile(); return; } run.measure(out); }
  Run<D,K,16>(x.p,u.p,r.p,rho.p).measure(out);
}
} // namespace
int main(int argc,char **argv) {
  try {
    const bool primary=argc==3 && !std::strcmp(argv[1],"primary");
    const bool scan=argc==3 && !std::strcmp(argv[1],"scan");
    const bool profile=argc==2 && !std::strcmp(argv[1],"profile");
    if(argc==2 && !std::strcmp(argv[1],"audit")) {
      Buffer<float> x(size_t(project_rows)*5000);
      fill<<<1024,256>>>(x.p,size_t(project_rows)*5000); ck(cudaGetLastError());
      Run<5000,32,16>(x.p,nullptr,nullptr,nullptr).audit();
      return 0;
    }
    if(!primary && !scan && !profile) throw std::runtime_error("usage: benchStreamPca [primary|scan] output.csv OR profile OR audit");
#if PCA_VARIANT == 2
    if(scan) throw std::runtime_error("static-only reference instantiated for primary only");
#endif
    FILE *out=profile?nullptr:std::fopen(argv[2],"w");
    if(!profile && !out) throw std::runtime_error("could not open output CSV");
    if(out) std::fprintf(out,"variant,d,k,stage,group,repeats,mean_ms,publishes,updates,version_end\n");
    if(!scan) point<5000,32>(out,profile);
#if PCA_VARIANT != 2
    else {
      point<1000,2>(out,false); point<1000,16>(out,false); point<1000,32>(out,false);
      point<3000,2>(out,false); point<3000,16>(out,false); point<3000,32>(out,false);
      point<5000,2>(out,false); point<5000,16>(out,false);
    }
#endif
    if(out && std::fclose(out)) throw std::runtime_error("cannot flush CSV");
  } catch(const std::exception &e) { std::fprintf(stderr,"benchmark failed: %s\n",e.what()); return 1; }
}

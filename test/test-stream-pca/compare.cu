// Same inputs, CUDA event windows and state checks in all three binaries.
#include <common/stream-pca.cuh>
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef PCA_OLD_C
#define PCA_OLD_C 0
#endif
namespace {
using namespace stream_pca;
constexpr int rows=128, pop=10000, burn=512, repeats=20;
#if PCA_OLD_C
constexpr auto variant="OldC";
#elif STREAM_PCA_FAST_PATH
constexpr auto variant="Fast";
#else
constexpr auto variant="Exact";
#endif
void ck(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void require(bool ok,const char *msg) { if(!ok) throw std::runtime_error(msg); }
template<class T> struct Buffer {
  T *p{};
  explicit Buffer(size_t n) { ck(cudaMalloc(&p,n*sizeof(T))); }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer&)=delete;
};
struct Interval {
  cudaEvent_t a,b;
  Interval() { ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b)); }
  ~Interval() { cudaEventDestroy(a); cudaEventDestroy(b); }
  void start() { ck(cudaEventRecord(a)); }
  void stop() { ck(cudaEventRecord(b)); }
  double ms() const { float v; ck(cudaEventElapsedTime(&v,a,b)); return v; }
};
__host__ __device__ unsigned hash(unsigned i) {
  unsigned v=i*747796405u+2891336453u;
  v=((v>>((v>>28)+4))^v)*277803737u;
  return (v>>22)^v;
}
__global__ void fill(float *x,size_t n) {
  for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
    x[i]=float(hash(unsigned(i)))/4294967296.f;
}
enum Stage {warm,online,show,projection,scheduled};
constexpr const char* names[]={"warm_start","train","publish","project","periodic"};
struct Stats { unsigned long long seen,updates,version; unsigned warnings, fallback; };

template<int D,int K,int Every> struct Run {
#if PCA_OLD_C
  State<Config<D,K,rows,pop,burn,Every>> s{};
#else
  State<Config<D,K,rows,pop,burn>> s{};
#endif
  Buffer<unsigned char> work;
  float *x,*u,*r; double *rho;
  Run(float *x_,float *u_,float *r_,double *rho_):work(workspace_bytes(s)),x(x_),u(u_),r(r_),rho(rho_) {
#if !PCA_OLD_C
    s.publish_every=Every;
#endif
    s.bytes=workspace_bytes(s); s.workspace=work.p;
  }
  void start() {
#if PCA_OLD_C
    ck(warm_start(s,x));
#else
    ck(warm_start(s,x,burn));
#endif
  }
  void step(int i) {
    const float *batch=x+size_t(burn+i%((pop-burn)/rows)*rows)*D;
#if PCA_OLD_C
    ck(train(s,batch));
#else
    ck(train(s,batch,rows));
#endif
  }
  void op(Stage stage,int i) {
    if(stage==warm) start();
    else if(stage==online||stage==scheduled) step(i);
    else if(stage==show) ck(publish(s));
    else {
#if PCA_OLD_C
      ck(project(s,x,u,r,rho));
#else
      ck(project(s,x,pop,u,r,rho));
#endif
    }
  }
  Stats check(int n,int v) {
    detail::Control c{};
    ck(cudaMemcpy(&c,s.control(),sizeof c,cudaMemcpyDeviceToHost));
    if(c.error || c.seen!=burn+rows*n || c.updates!=n || c.version!=v)
      throw std::runtime_error("unexpected status/seen/updates/version: "+std::to_string(c.error)+"/"+std::to_string(c.seen)+"/"+std::to_string(c.updates)+"/"+std::to_string(c.version));
    Stats a{c.seen,c.updates,c.version,0,0};
#if !PCA_OLD_C
    a.warnings=c.warnings; a.fallback=c.fallback_count;
#endif
    return a;
  }
  void row(FILE *out,Stage stage,int group,int n,double ms,int pubs,Stats a) {
    const int timed_rows= stage==warm?burn:stage==show?0:stage==projection?pop:rows;
    require(std::isfinite(ms) && ms>0,"invalid CUDA event duration");
    std::fprintf(out,"%s,%d,%d,%s,%d,%d,%d,%d,%.9f,%.9f,%d,%llu,%llu,%llu,%u,%u,%d\n",
      variant,D,K,names[stage],group,n,n*timed_rows,stage==show?n*rows:0,ms,ms/n,pubs,a.seen,a.updates,a.version,a.warnings,a.fallback,int(!PCA_OLD_C));
    require(!std::fflush(out),"cannot flush timing CSV");
  }
  void measure(FILE *out) {
    Interval total; std::array<Interval,repeats> samples;
    for(int j=0;j<=(Every?0:5);++j) {
      ck(initialize(s)); total.start(); start(); total.stop(); auto a=check(0,1);
      if(j) row(out,warm,j,1,total.ms(),1,a);
    }
    Buffer<unsigned char> ready(s.bytes); ck(cudaMemcpy(ready.p,s.workspace,s.bytes,cudaMemcpyDeviceToDevice));
    for(Stage stage:{online,show,projection,scheduled}) {
      if((stage==scheduled)!=(Every!=0)) continue;
      auto reset=[&] { ck(cudaMemcpy(s.workspace,ready.p,s.bytes,cudaMemcpyDeviceToDevice)); };
      reset();
      for(int i=0;i<10;++i) { if(stage==show) step(i); op(stage,i); }
      check(stage==projection?0:10,stage==show?11:1); reset();
      int last=1;
      for(int j=1;j<=5;++j) {
        if(stage!=show) total.start();
        for(int q=0;q<repeats;++q) {
          int i=(j-1)*repeats+q;
          if(stage==show) { step(i); samples[q].start(); }
          op(stage,i);
          if(stage==show) samples[q].stop();
        }
        if(stage!=show) total.stop();
        int end=j*repeats, ver=1+(stage==show?end:stage==scheduled?end/16:0);
        auto a=check(stage==projection?0:end,ver);
        double ms=0;
        if(stage==show) for(const auto &t:samples) ms+=t.ms(); else ms=total.ms();
        row(out,stage,j,repeats,ms,ver-last,a); last=ver;
      }
    }
  }
  void trace(Stage stage,int i,int updates,int version) {
    nvtxRangePushA(names[stage]); op(stage,i); ck(cudaDeviceSynchronize()); nvtxRangePop();
    check(updates,version);
  }
};

template<int D,int K> void point(FILE *out,bool profile) {
  std::fprintf(stderr,"%s D=%d K=%d\n",variant,D,K);
  Buffer<float> x(size_t(pop)*D),u(pop*K),r(pop); Buffer<double> rho(1);
  fill<<<1024,256>>>(x.p,size_t(pop)*D); ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
  Run<D,K,0> a(x.p,u.p,r.p,rho.p); Run<D,K,16> b(x.p,u.p,r.p,rho.p);
  if(!profile) { a.measure(out); b.measure(out); return; }
  ck(initialize(a.s)); ck(initialize(b.s)); b.start(); for(int i=0;i<15;++i) b.step(i); b.check(15,1);
  ck(cudaProfilerStart());
  a.trace(warm,0,0,1); a.trace(online,0,1,1); a.trace(show,0,1,2); a.trace(projection,0,1,2);
  b.trace(scheduled,15,16,2); ck(cudaProfilerStop());
}
#if !PCA_OLD_C
#include "paired_accuracy.cuh"
#endif
} // namespace
int main(int argc,char **argv) {
  try {
    require(argc>=3,"expected matrix OUTPUT.csv | profile 2688|5000 | accuracy OUTPUT.csv");
#if !PCA_OLD_C
    if(!std::strcmp(argv[1],"accuracy")) { accuracy(argv[2]); return 0; }
#endif
    if(!std::strcmp(argv[1],"profile")) {
      if(!std::strcmp(argv[2],"2688")) point<2688,32>(nullptr,true);
      else if(!std::strcmp(argv[2],"5000")) point<5000,32>(nullptr,true);
      else throw std::runtime_error("unknown profile dimension");
      return 0;
    }
    require(!std::strcmp(argv[1],"matrix"),"unknown command");
    FILE *out=std::fopen(argv[2],"wx"); require(out,"cannot create CSV (already exists?)");
    std::fprintf(out,"variant,d,k,stage,group,repeats,timed_rows,untimed_train_rows,total_ms,mean_ms,publishes,seen_end,updates_end,version_end,warning_bits_end,fallback_count_end,diagnostics_supported\n");
    require(argc==5,"matrix OUTPUT.csv D K");
    const std::string shape=std::string(argv[3])+"/"+argv[4];
    if(shape=="2688/2") point<2688,2>(out,false);
    else if(shape=="2688/8") point<2688,8>(out,false);
    else if(shape=="2688/32") point<2688,32>(out,false);
    else if(shape=="5000/2") point<5000,2>(out,false);
    else if(shape=="5000/8") point<5000,8>(out,false);
    else if(shape=="5000/32") point<5000,32>(out,false);
    else throw std::runtime_error("unknown shape");
    require(!std::fclose(out),"cannot close CSV");
  } catch(const std::exception &e) { std::fprintf(stderr,"comparison failed: %s\n",e.what()); return 1; }
}

// Layout contracts are checked at compile time; runtime cases are registered below.
#include "test_report.hpp"
#include <attnlstm/net_ops.cuh>
#include <attnlstm/net_config.cuh>
#include <attnlstm/net_memory.cuh>
#include <attnlstm/net_kernel.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace layout_tests {
using namespace agent_gpu;
using C = DefaultConfig;
static_assert(flops::actor_backward_macs<C>() == 12384, "include both KV gradient outer products");
static_assert(flops::a2c_cycle_macs<C>(13, false) == 175456);
static_assert(flops::a2c_cycle_macs<C>(13, true) == 299296);
// Odd slot length forces realignment; depth 3 distinguishes V's fourth slot.
using Small = AttnLstmConfig<16,8,8,2,8,2,4,16,12,8,16,128,3,3,2,2>;
using G = GlobalLayout<Small>;
using S = SharedLayout<Small>;
static_assert(G::reward(4,4)==13 && G::value(4,4)==13 && G::history(4,4)==13);
static_assert(G::reward(5,3)==11 && G::value(5,3)==23 && G::history(5,3)==15);
static_assert(G::count(Gmem::value, 2, 4)==96 && G::count(Gmem::input, 7, 4)==24);
static_assert(S::actor_forward.state.offset==128 && S::gae.v.offset==256);
static_assert(SharedLayout<C>::actor_backward.cache1.offset==16768);
static_assert(sizeof(AttnLstmCache<C>::p)==64*sizeof(float));
template<class... T> constexpr bool transferable =
    ((std::is_standard_layout_v<T> && std::is_trivially_copyable_v<T>) && ...);
static_assert(transferable<ActorRecord<C>, CriticRecord<C>, AttnLstmCache<C>, AttnFcnCache<C>,
                           AttnWindow, AttnCtrl<C>, AttnInput<C>, AttnOutput<C>>);
// Test alignment independently of the layout builder (including the second cache).
template<class... T> constexpr bool packed(SmemSpan first, T... tail) {
    SmemSpan spans[]{first, tail...};
    std::size_t end=0;
    for (auto span : spans) {
        if (span.offset % 128 || span.offset < end || span.offset-end >= 128) return false;
        end=span.offset+span.bytes;
    }
    return true;
}
template<class L> constexpr bool aligned_layouts() {
    using A=typename L::ActorFwd; using B=typename L::ActorBwd;
    using V=typename L::CriticFwd; using W=typename L::CriticBwd;
    using T=typename L::WindowStage; using Gae=typename L::GaeStage;
    return packed(L::window,A::state,A::weight,A::cache,A::mu,A::output)
        && packed(L::window,B::state,B::weight,B::cache0,B::cache1,B::a,B::buf)
        && packed(L::window,V::weight,V::cache,V::value,V::buf)
        && packed(L::window,W::weight,W::cache0,W::cache1,W::a,W::buf)
        && packed(L::window,T::ctrl,T::r) && packed(L::window,Gae::r,Gae::v,Gae::a);
}
static_assert(aligned_layouts<S>() && aligned_layouts<DefaultSharedLayout>());
} // namespace layout_tests

namespace warp_tests {
namespace w = agent_gpu::warp;
using F = std::vector<float>;
using D = std::vector<double>;
constexpr int threads = 64, reps = 128;
void ck(cudaError_t s, const char* what) {
    if (s != cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(s));
}
#define CU(x) ck((x), #x)
template<class T> struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(const std::vector<T>& host): n(host.size()) {
        CU(cudaMalloc(&p,n*sizeof(T))); put(host);
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void put(const std::vector<T>& host) {
        if (host.size()!=n) throw std::logic_error("copy size");
        CU(cudaMemcpy(p,host.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> result(n);
        CU(cudaMemcpy(result.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost)); return result;
    }
};
F data(int n, unsigned seed) {
    std::mt19937 gen(seed); F out(n);
    for (float& v : out) v = (int(gen()%201)-100)/128.f;
    return out;
}
void equal(const std::string& label,const F& actual,const D& ref,double tol=2e-5) {
    if (actual.size()!=ref.size()) throw std::logic_error("compare size");
    for (size_t i=0;i<ref.size();++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(ref[i]) || std::abs(actual[i]-ref[i])>tol*(1+std::abs(ref[i]))) {
            std::fprintf(stderr,"%s[%zu]: got %.9g expected %.12g\n",label.c_str(),i,actual[i],ref[i]);
            throw std::runtime_error("oracle mismatch");
        }
    }
}
// Each launch writes externally visible global memory, so there is no loop of
// dead intermediate operator calls inside the wrapper. Correctness calls warm up.
template<class Launch> void measure(const char* name,const char* shape,Launch launch) {
    cudaEvent_t a,b; CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
    CU(cudaEventRecord(a));
    for(int i=0;i<reps;++i) launch(i);
    CU(cudaEventRecord(b)); CU(cudaGetLastError()); CU(cudaEventSynchronize(b));
    float ms; CU(cudaEventElapsedTime(&ms,a,b)); CU(cudaEventDestroy(a)); CU(cudaEventDestroy(b));
    std::printf("  %-20s  %-29s  %8.3f us/launch\n",name,shape,ms*1000/reps);
}
constexpr int M=37,K=43,N=35;
enum Op { MM,BT,MV,MTV,DOT,OUTER };
// Exercise the default template argument on the overwrite path.
#define GEMM_CALL(func, ...) do { if constexpr(Add) w::gemm::func<__VA_ARGS__,true>(a,b,y); else w::gemm::func<__VA_ARGS__>(a,b,y); } while(false)
template<Op op,bool Add,int M,int K,int N> __global__ void gemm_kernel(const float* a,const float* b,float* y) {
    if constexpr(op==MM) GEMM_CALL(mm,M,K,N);
    if constexpr(op==BT) GEMM_CALL(mm_bt,M,K,N);
    if constexpr(op==MV) GEMM_CALL(mv,M,K);
    if constexpr(op==MTV) GEMM_CALL(mtv,M,K);
    if constexpr(op==DOT) GEMM_CALL(dot,K);
    if constexpr(op==OUTER) GEMM_CALL(outer,M,K);
}
#undef GEMM_CALL
template<Op op,int M=warp_tests::M,int K=warp_tests::K,int N=warp_tests::N> void gemm_test(const char* name,const char* shape) {
    constexpr int na = op==DOT ? K : op==OUTER ? M : M*K;
    constexpr int nb = (op==MM || op==BT) ? K*N : op==MTV ? M : K;
    constexpr int ny = (op==MM || op==BT) ? M*N : op==MV ? M : op==MTV ? K : op==DOT ? 1 : M*K;
    const F a=data(na,11), b=data(nb,22); D ref(ny);
    for(int t=0;t<ny;++t) {
        if constexpr(op==MM || op==BT) {
            const int r=t%M,c=t/M;
            for(int j=0;j<K;++j) ref[t]+=double(a[j*M+r])*b[op==MM?c*K+j:j*N+c];
        }
        if constexpr(op==MV) for(int j=0;j<K;++j) ref[t]+=double(a[j*M+t])*b[j];
        if constexpr(op==MTV) for(int j=0;j<M;++j) ref[t]+=double(a[t*M+j])*b[j];
        if constexpr(op==DOT) for(int j=0;j<K;++j) ref[t]+=double(a[j])*b[j];
        if constexpr(op==OUTER) ref[t]=double(a[t%M])*b[t/M];
    }
    const F seed(ny,1.25f); Buffer<float> A(a), B(b), Y(seed);
    auto launch=[&](int){ gemm_kernel<op,false,M,K,N><<<1,threads>>>(A.p,B.p,Y.p); };
    launch(0); CU(cudaGetLastError()); equal(name,Y.get(),ref);
    Y.put(seed); gemm_kernel<op,true,M,K,N><<<1,threads>>>(A.p,B.p,Y.p); CU(cudaGetLastError());
    for(int i=0;i<ny;++i) ref[i]+=seed[i];
    equal(std::string(name)+" add",Y.get(),ref); measure(name,shape,launch);
}

void small_gemm_test() {
    gemm_test<MM,7,5,19>("small.mm","M=7 K=5 N=19");
    gemm_test<BT,3,37,7>("small.mm_bt","M=3 K=37 N=7");
    gemm_test<MV,1,35>("small.mv","M=1 K=35");
    gemm_test<MTV,5,73>("small.mtv","M=5 K=73");
    gemm_test<DOT,1,3>("small.dot","K=3");
}

template<class P> __global__ void projection_kernel(const float* wkv,const float* wq,const float* obs,
        const float* hidden,float* k,float* v,float* q) {
    w::attention::project<P>(wkv,wq,obs,hidden,k,v,q);
}
template<class P> void projection_test() {
    constexpr int G=P::ATTN_KV_HEADS,Q=P::ATTN_Q_HEADS,E=P::ATTN_EMBED_DIM,
                  T=P::OBS_N,Dobs=P::OBS_DIM,J=P::LSTM_QUERY_DIM;
    const F kv=data(2*G*Dobs*E,71), qw=data(Q*E*J,72), x=data(Dobs*T,73), h=data(P::LSTM_HIDDEN_DIM,74);
    // Include boundary canaries; a missing write leaves its sentinel inside the result.
    constexpr float guard=54321.f;
    D k(G*T*E+2),v(k),q(Q*E+2);
    for(auto* r : {&k,&v,&q}) r->front()=r->back()=guard;
    for(int g=0;g<G;++g) for(int t=0;t<T;++t) for(int e=0;e<E;++e) for(int j=0;j<Dobs;++j) {
        k[1+(g*T+t)*E+e]+=double(x[t*Dobs+j])*kv[(g*Dobs+j)*E+e];
        v[1+(g*T+t)*E+e]+=double(x[t*Dobs+j])*kv[((G+g)*Dobs+j)*E+e];
    }
    for(int a=0;a<Q;++a) for(int e=0;e<E;++e) for(int j=0;j<J;++j)
        q[1+a*E+e]+=double(h[j])*qw[(a*J+j)*E+e];
    Buffer<float> KV(kv),WQ(qw),X(x),H(h),K(F(k.size(),guard)),V(F(v.size(),guard)),Y(F(q.size(),guard));
    projection_kernel<P><<<1,P::BLOCK_DIM>>>(KV.p,WQ.p,X.p,H.p,K.p+1,V.p+1,Y.p+1);
    CU(cudaGetLastError()); equal("project.k",K.get(),k); equal("project.v",V.get(),v); equal("project.q",Y.get(),q);
}

// Six query heads on two warps: each warp must revisit later heads;
// adjacent queries share K/V while successive warp rounds select new KV heads.
constexpr int T=39,E=35,Q=6,G=3;
using C=agent_gpu::AttnLstmConfig<T,8,8,2,E,G,Q,16,12,8,16,threads>;
template<class Config> __global__ void att_f(const float* q,const float* k,const float* v,const float* mask,float* p,float* o) {
    w::attention::forward<Config>(q,k,v,mask,p,o);
}
template<class Config> __global__ void att_b(const float* q,const float* k,const float* v,const float* p,const float* dy,
                      float* dq,float* dk,float* dv,float* ds) {
    w::attention::backward<Config>(q,k,v,p,dy,dq,dk,dv,ds);
}
void attention_test() {
    F q=data(Q*E,31),k=data(G*T*E,32),v=data(G*T*E,33),dy=data(Q*E,34);
    // +/- 1024/sqrt(35): expf(raw) overflows or underflows, but the
    // differences from the other coordinates keep the distribution nontrivial.
    for(int h=0;h<Q;++h) q[h*E]=h%2 ? -16.f : 16.f;
    for(int j=0;j<G*T;++j) k[j*E]=64.f;
    D p(Q*T),o(Q*E),dq(Q*E),dk(G*T*E),dv(G*T*E);
    const double scale=1/std::sqrt(double(E));
    for(int h=0;h<Q;++h) {
        const int g=h/(Q/G); D score(T),dp(T);
        for(int j=0;j<T;++j) for(int e=0;e<E;++e) {
            int x=(g*T+j)*E+e;
            score[j]+=double(q[h*E+e])*k[x]*scale;
            dp[j]+=double(dy[h*E+e])*v[x];
        }
        double peak=*std::max_element(score.begin(),score.end()),sum=0,mean=0;
        for(double& s:score) { s=std::exp(s-peak); sum+=s; }
        for(int j=0;j<T;++j) { p[h*T+j]=score[j]/sum; mean+=p[h*T+j]*dp[j]; }
        for(int j=0;j<T;++j) {
            double prob=p[h*T+j],ds=prob*(dp[j]-mean)*scale;
            for(int e=0;e<E;++e) {
                int y=h*E+e,x=(g*T+j)*E+e;
                o[y]+=prob*v[x]; dq[y]+=ds*k[x]; dk[x]+=ds*q[y]; dv[x]+=prob*dy[y];
            }
        }
    }
    Buffer<float> A(q),B(k),V(v),P(F(Q*T,17)),O(F(Q*E,17)),DY(dy),DQ(F(Q*E,17)),
        DK(F(G*T*E,17)),DV(F(G*T*E,17)),DS(F(Q*T,std::numeric_limits<float>::quiet_NaN()));
    Buffer<float> Obs(F(T*C::OBS_DIM,1));
    auto f=[&](int){ att_f<C><<<1,threads>>>(A.p,B.p,V.p,Obs.p+C::OBS_DIM-1,P.p,O.p); };
    auto b=[&](int){ att_b<C><<<1,threads>>>(A.p,B.p,V.p,P.p,DY.p,DQ.p,DK.p,DV.p,DS.p); };
    f(0); CU(cudaGetLastError()); equal("attention.p",P.get(),p); equal("attention.o",O.get(),o);
    measure("attention.forward","Q=6 KV=3 T=39 E=35",f);
    F cached(p.size()); // backward gets an independently computed FP32 cache
    std::transform(p.begin(),p.end(),cached.begin(),[](double x){return static_cast<float>(x);});
    P.put(cached);
    b(0); CU(cudaGetLastError()); equal("attention.dq",DQ.get(),dq); equal("attention.dk",DK.get(),dk);
    equal("attention.dv",DV.get(),dv); // ds is caller-owned scratch, not a public result
    measure("attention.backward","Q=6 KV=3 T=39 E=35",b);
}

// Equal valid logits give exact dyadic probabilities. Invalid logits dominate
// even the softmax peak if a mask is missing or read with the wrong stride.
void masked_attention_test() {
    using MC=agent_gpu::AttnLstmConfig<4,3,1,1,4,1,1,2,1,1,1,threads>;
    Buffer<float> q(F{2,0,0,0}), dy(F{2,0,0,0});
    Buffer<float> k(F{256,4,0,0, 2,1,0,0, 256,8,0,0, 2,5,0,0});
    Buffer<float> v(F{100,1,0,0, 2,4,0,0, 100,1,0,0, 6,8,0,0});
    auto run=[&](const char* label,float m1,float m3,const D& prob,const D& out,const D& grad_q,
                 double dk1,double dk3,double dv1,double dv3) {
        Buffer<float> obs(F{7,8,0, 7,8,m1, 7,8,0, 7,8,m3});
        Buffer<float> p(F(4,17)),o(F(4,17)),dq(F(4,17)),dk(F(16,17)),dv(F(16,17)),ds(F(4,17));
        att_f<MC><<<1,threads>>>(q.p,k.p,v.p,obs.p+MC::OBS_DIM-1,p.p,o.p);
        CU(cudaGetLastError()); const std::string name(label);
        equal(name+".p",p.get(),prob,0); equal(name+".o",o.get(),out,0);
        // No mask is passed backward: the forward probability cache alone gates all gradients.
        att_b<MC><<<1,threads>>>(q.p,k.p,v.p,p.p,dy.p,dq.p,dk.p,dv.p,ds.p);
        CU(cudaGetLastError()); D grad_k(16),grad_v(16);
        grad_k[4]=dk1; grad_k[12]=dk3; grad_v[4]=dv1; grad_v[12]=dv3;
        equal(name+".dq",dq.get(),grad_q,0); equal(name+".dk",dk.get(),grad_k,0); equal(name+".dv",dv.get(),grad_v,0);
    };
    run("mixed",.25f,-2.f,{0,.5,0,.5},{4,6,0,0},{0,4,0,0},-2,2,1,1);
    run("single",0,-2.f,{0,0,0,1},{6,8,0,0},{0,0,0,0},0,0,0,2);
    run("empty",0,0,{0,0,0,0},{0,0,0,0},{0,0,0,0},0,0,0,0);
}

using Id=std::uint32_t;
template<int R,int T,int Dobs> __global__ void pool_f(const float* z,const float* mask,float* y,Id* idx) {
    w::pool::forward<R,T,Dobs>(z,mask,y,idx);
}
template<int R,int Dobs,int T> __global__ void pool_b(const float* obs,const Id* idx,const float* dy,float* dw,float* db) {
    w::pool::backward<R,Dobs,T>(obs,idx,dy,dw,db);
}
void pool_test() {
    F z(M*N),obs=data(K*N,41),dy=data(M,42);
    for(int j=0;j<N;++j) obs[(j+1)*K-1]=1.f;
    for(int r=0;r<M;++r) {
        for(int j=0;j<N;++j) z[j*M+r]=-10.f-j; // all negative
        z[((r*13)%N)*M+r]=-1.f;
        if(r%3==0) z[1*M+r]=z[33*M+r]=-0.5f; // tie across lane boundary, earlier wins
        if(r%5==0) dy[r]=0;
    }
    std::vector<Id> idx(M); D y(M),dw(M*K,2.5),db(M,-1.5);
    for(int r=0;r<M;++r) {
        for(int j=1;j<N;++j) if(z[j*M+r]>z[idx[r]*M+r]) idx[r]=j;
        y[r]=z[idx[r]*M+r]; db[r]+=dy[r];
        // Dense scatter oracle: only the argmax observation receives this row's derivative.
        for(int j=0;j<N;++j) for(int e=0;e<K;++e)
            dw[e*M+r]+=(j==int(idx[r])?double(dy[r]):0.0)*obs[j*K+e];
    }
    Buffer<float> Z(z),Y(F(M,17)),Obs(obs),DY(dy);
    Buffer<Id> Idx(std::vector<Id>(M,~Id(0)));
    auto f=[&](int){ pool_f<M,N,K><<<1,threads>>>(Z.p,Obs.p+K-1,Y.p,Idx.p); };
    f(0); CU(cudaGetLastError()); equal("pool.y",Y.get(),y,0);
    if (Idx.get()!=idx) throw std::runtime_error("pool.argmax: first maximum index mismatch");
    measure("pool.forward","R=37 N=35",f);
    // Reserve an independently seeded gradient slot per launch; no resets or
    // accumulating across benchmark iterations. Slot reps is for correctness.
    Buffer<float> DW(F((reps+1)*M*K,2.5f)), DB(F((reps+1)*M,-1.5f)); Idx.put(idx);
    auto b=[&](int i){ pool_b<M,K,N><<<1,threads>>>(Obs.p,Idx.p,DY.p,DW.p+i*M*K,DB.p+i*M); };
    b(reps); CU(cudaGetLastError());
    auto check=[&](int i) {
        F aw(M*K),ab(M); CU(cudaMemcpy(aw.data(),DW.p+i*M*K,aw.size()*sizeof(float),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(ab.data(),DB.p+i*M,ab.size()*sizeof(float),cudaMemcpyDeviceToHost));
        equal("pool.dw",aw,dw); equal("pool.db",ab,db);
    };
    check(reps); measure("pool.backward","R=37 K=43 N=35",b); check(reps-1);
}

void masked_pool_test() {
    constexpr int R=3,T=4,Dobs=3;
    // Valid rows tie in feature 0; both are below the no-winner fill in feature 2.
    Buffer<float> z(F{99,99,99, 5,2,-2e9f, 88,88,88, 5,7,-3e9f}),dy(F{2,-1,4});
    auto run=[&](bool empty) {
        Buffer<float> obs(F{9,9,0, 3,-2,empty?0.f:.25f, 8,8,0, 4,6,empty?0.f:-2.f});
        Buffer<float> y(F(R,17)),dw(F(R*Dobs,1)),db(F(R,-2));
        Buffer<Id> idx(std::vector<Id>(R,~Id(0)));
        pool_f<R,T,Dobs><<<1,threads>>>(z.p,obs.p+Dobs-1,y.p,idx.p); CU(cudaGetLastError());
        equal("masked pool.y",y.get(),empty?D(R,-1e9):D{5,7,-2e9},0);
        if(idx.get()!=(empty?std::vector<Id>(R,T):std::vector<Id>{1,3,1}))
            throw std::runtime_error("masked pool winner mismatch");
        pool_b<R,Dobs,T><<<1,threads>>>(obs.p,idx.p,dy.p,dw.p,db.p); CU(cudaGetLastError());
        equal("masked pool.dw",dw.get(),empty?D(R*Dobs,1):D{7,-3,13, -3,-5,-7, 1.5,3,2},0);
        equal("masked pool.db",db.get(),empty?D(R,-2):D{0,-3,2},0);
    };
    run(false); run(true);
}

void print_timing_header() {
    int device; cudaDeviceProp prop{}; CU(cudaGetDevice(&device)); CU(cudaGetDeviceProperties(&prop,device));
    std::printf("AttnLSTM | Unit tests\n  Device: %s\n  Launch: 1 block x %d threads\n  Timing: %d warm-cache launches; stream elapsed in us/launch\n",prop.name,threads,reps);
    std::puts("  Timing includes wrapper scheduling, not transfers or gradient resets.\n\nCases");
}
#undef CU
} // namespace warp_tests

// Device arithmetic is not used to generate the kernel tests' CPU expectations.
namespace kernel_tests {
using namespace agent_gpu;
// Overlapping query/output slices, multiple KV groups and non-warp-sized slot.
using C = AttnLstmConfig<5,3,2,3,2,2,4,5,4,3,4,64,3,3,2,2>;
using S = SharedLayout<C>;
using AW = AttnLstmWeights<C>;
using VW = AttnFcnWeights<C>;
using In = AttnInput<C>;
constexpr int M=C::OBS_N, D=C::OBS_DIM, I=C::INNER_DIM, E=C::ATTN_EMBED_DIM,
    K=C::ATTN_KV_HEADS, Q=C::ATTN_Q_HEADS, H=C::LSTM_HIDDEN_DIM,
    U=C::LSTM_QUERY_DIM, O=C::LSTM_OUTPUT_DIM, A=C::ACT_DIM,
    X=C::LSTM_INPUT_DIM, V=C::CRITIC_HIDDEN_DIM, N=C::A2C_STEPS,
    L=C::SLOT_LENGTH, blocks=2, local=blocks*L, first=L, capacity=first+local+L;
constexpr float sentinel=-1234.5f;
// Fixed seed and exploration scale exercise both tails in the rollout.
constexpr SamplingParams sampling{0x7a1b1286fcd98451ULL, 5.f, .37f, .82f};
int ai(int g, int t) { return g*N+t%N; }
int ri(int g, int t) { return (g/L*N+t%N)*L+g%L; }
int vi(int g, int t) { return (g/L*(N+1)+t%(N+1))*L+g%L; }
void check(bool ok,const std::string& msg) { if (!ok) throw std::runtime_error(msg); }
void assert_close(double got,double want,const std::string& msg,double abs=2e-6,double rel=3e-5) {
    if (!(std::abs(got-want)<=abs+rel*std::abs(want))) {
        std::fprintf(stderr,"%s: got %.12g, expected %.12g\n",msg.c_str(),got,want);
        throw std::runtime_error(msg);
    }
}
void cu(cudaError_t e,const char* what) { if(e!=cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e)); }
void finish(const char* what) { cu(cudaGetLastError(),what); cu(cudaDeviceSynchronize(),what); }
template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(int n) { cu(cudaMallocManaged(&p,n*sizeof(T)),"allocate test fixture"); std::memset(p,0,n*sizeof(T)); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&)=delete;
    T& operator[](int j) { return p[j]; }
};
struct Fixture {
    Buffer<ActorRecord<C>> actor{capacity}; Buffer<CriticRecord<C>> critic{capacity};
    Buffer<AttnLstmCache<C>> ac{capacity*N}; Buffer<AttnFcnCache<C>> vc{capacity*N};
    Buffer<AttnWindow> window{capacity};
    Buffer<float> r{capacity*N}, v{capacity*(N+1)}, adv{capacity*N};
    Buffer<AttnCtrl<C>> ctrl{local}; Buffer<In> input{local}; Buffer<AttnOutput<C>> out{local};
    NetBatch<C> b{};
    Fixture() {
        b.actor=actor.p; b.critic=critic.p; b.cache_a=ac.p; b.cache_v=vc.p;
        b.window=window.p; b.tick_base=0x100000042ULL; b.reward=r.p; b.value=v.p; b.advantage=adv.p;
        b.ctrl=ctrl.p; b.input=input.p; b.output=out.p; b.first_net=first;
        for(int g=0;g<capacity;++g) {
            window[g]={0,0,0,0,NetStatus::DEAD};
            for(int t=0;t<N;++t) { r[ri(g,t)]=adv[ai(g,t)]=sentinel;
                std::fill_n(ac[ai(g,t)].mu,A,sentinel); vc[ai(g,t)].inner[0]=sentinel; }
            for(int t=0;t<=N;++t) v[vi(g,t)]=sentinel;
        }
        for(int j=0;j<local;++j) std::fill_n(out[j].act,A,sentinel);
    }
    void tick() { window_kernel<C><<<blocks,C::BLOCK_DIM,S::window_stage.total>>>(b); finish("window"); }
    void af(SamplingParams s=sampling) { actor_forward_kernel<C><<<blocks,C::BLOCK_DIM,S::actor_forward.total>>>(b,s); finish("actor forward"); }
    void vf(bool pre) { critic_forward_kernel<C><<<blocks,C::BLOCK_DIM,S::critic_forward.total>>>(b,pre); finish("critic forward"); }
    void gae() { gae_kernel<C><<<blocks,C::BLOCK_DIM,S::gae.total>>>(b,.89f,.72f); finish("GAE"); }
    void backward(OptimizerParams o) {
        critic_backward_kernel<C><<<blocks,C::BLOCK_DIM,S::critic_backward.total>>>(b,o); finish("critic backward");
        actor_backward_kernel<C><<<blocks,C::BLOCK_DIM,S::actor_backward.total>>>(b,o); finish("actor backward");
    }
};
// Enumerate only actual parameter fields, never struct padding. The same order
// identifies a parameter in the perturbed, initial, and updated records.
template<class... Arrays> std::vector<float*> scalars(Arrays&... a) {
    std::vector<float*> p; auto add=[&](auto& arr){for(float& x:arr) p.push_back(&x);}; (add(a),...); return p;
}
auto params(AW& w) {return scalars(w.Wkv,w.Wq,w.bcat,w.Wico,w.bico,w.Wf,w.bf);}
auto params(VW& w) {return scalars(w.Wc1,w.bc1,w.Wc2,w.bc2,w.Wc3,w.bc3,w.Wc4,w.bc4);}
template<class W> void init(W& w,int salt,double scale) {
    int k=0; for(float* p:params(w)) {++k; *p=float(scale*(std::sin(.79*k+salt)+.7*std::cos(.31*k-2*salt)));}
}
In input_at(int j,int t) {
    In x{}; for(int k=0;k<M*D;++k) x.observe[k]=float(.85*std::sin(.71*k+.32*t+j)+.18*k-.7);
    for(int k=0;k<I;++k) x.inner[k]=float(.64*std::cos(t+.41*k-j)); return x;
}
double sig(double z) {return 1./(1.+std::exp(-z));}
template<class T> double dotrow(const float* w,int rows,int row,const T* x,int cols) {
    double z=0.; for(int k=0;k<cols;++k) z+=w[k*rows+row]*double(x[k]); return z;
}
struct State {std::array<double,H> h{},c{};};
using Action=std::array<double,A>;
Action actor_cpu(const AW& w,const In& in,State& s) {
    double x[X]{}; std::copy(s.h.begin(),s.h.end(),x); std::copy_n(in.inner,I,x+H);
    for(int q=0;q<Q;++q) {
        const int kv=q/(Q/K); double query[E],key[M][E],value[M][E],prob[M]{};
        for(int e=0;e<E;++e) {
            query[e]=dotrow(w.Wq+q*E*U,E,e,s.h.data(),U);
            for(int m=0;m<M;++m) {
                key[m][e]=dotrow(w.Wkv+kv*E*D,E,e,in.observe+m*D,D);
                value[m][e]=dotrow(w.Wkv+(K+kv)*E*D,E,e,in.observe+m*D,D);
                prob[m]+=key[m][e]*query[e]/std::sqrt(double(E));
            }
        }
        const double mx=*std::max_element(prob,prob+M); double denom=0.;
        for(double& p:prob) {p=std::exp(p-mx); denom+=p;}
        for(int e=0;e<E;++e) {double z=w.bcat[q*E+e]; for(int m=0;m<M;++m) z+=value[m][e]*prob[m]/denom;
            x[H+I+q*E+e]=sig(z);}
    }
    for(int h=0;h<H;++h) {
        auto gate=[&](int g){int row=g*H+h; return w.bico[row]+dotrow(w.Wico,3*H,row,x,X);};
        double i=sig(gate(0)); s.c[h]=(1.-i)*s.c[h]+i*std::tanh(gate(1)); s.h[h]=sig(gate(2))*std::tanh(s.c[h]);
    }
    Action mu{}; for(int a=0;a<A;++a) mu[a]=std::tanh(w.bf[a]+dotrow(w.Wf,A,a,s.h.data()+H-O,O)); return mu;
}
double critic_cpu(const VW& w,const In& in) {
    double concat[V+I],hidden[V],last[V];
    for(int d=0;d<V;++d) { double mx=-std::numeric_limits<double>::infinity();
        for(int m=0;m<M;++m) mx=std::max(mx,w.bc1[d]+dotrow(w.Wc1,V,d,in.observe+m*D,D)); concat[d]=sig(mx); }
    std::copy_n(in.inner,I,concat+V);
    for(int d=0;d<V;++d) hidden[d]=sig(w.bc2[d]+dotrow(w.Wc2,V,d,concat,V+I));
    for(int d=0;d<V;++d) last[d]=sig(w.bc3[d]+dotrow(w.Wc3,V,d,hidden,V));
    return w.bc4[0]+dotrow(w.Wc4,1,0,last,V);
}
// Accumulate the entire unrolled scalar objective in double. Divide by the
// actual representable separation of the two float weights (not nominal 2h).
template<class W,class F> std::vector<double> finite_diff(W w,F objective) {
    std::vector<double> grad;
    for(float* p:params(w)) {float old=*p,lo=old-1e-4f,hi=old+1e-4f;
        *p=hi; double yp=objective(w); *p=lo; double ym=objective(w); *p=old;
        grad.push_back((yp-ym)/(double(hi)-lo)); }
    return grad;
}
template<class W> void check_update(const char* label,W& w0,W& m0,W& w,W& m,const std::vector<double>& grad,OptimizerParams opt) {
    auto pw=params(w),pm=params(m),ow=params(w0),om=params(m0); double norm=0.;
    for(double g:grad) norm+=g*g;
    double scale=opt.clip_norm>0 ? std::min(1.,opt.clip_norm/std::sqrt(norm)):1.;
    if(opt.clip_norm>0) check(scale<1.,"fixture must exercise clipping");
    for(size_t k=0;k<grad.size();++k) {
        const std::string where=std::string(label)+" param "+std::to_string(k);
        double moment=opt.beta* *om[k]+grad[k]*scale;
        assert_close(*pm[k],moment,where+" momentum",2e-8,2e-5);
        assert_close(*pw[k],*ow[k]*(1.-opt.lr*opt.weight_decay)+opt.lr*moment,where+" weight",1.2e-7,3e-7);
    }
}

void scheduling() {
    Fixture f;
    // Slot 0: fresh, about to train critic, discarded. Slot 1: both counters
    // saturated, previously trained, DEAD reinitialized via explicit command.
    auto* win=f.window.p+first;
    win[0].status=NetStatus::DEAD;
    win[1]={N-1,0,N-1,8,NetStatus::ACTIVE};
    win[2]={N-1,1,0,14,NetStatus::ACTIVE};
    constexpr auto max=std::numeric_limits<std::uint32_t>::max();
    win[3]={max,0,max,37,NetStatus::ACTIVE};
    win[4]={N,1,0,17,NetStatus::ACTIVE};
    f.ctrl[0]={99.f,NetCommand::initialize,-1,0}; f.ctrl[1]={-.25f,NetCommand::none};
    f.ctrl[2]={10.f,NetCommand::discard}; f.ctrl[5]={4.f,NetCommand::initialize,-1,0};
    f.tick();
    for(int j:{0,5}) check(win[j].status==NetStatus::ACTIVE && !win[j].T && !win[j].W && !win[j].age && !win[j].delta_r,"first call incorrectly counted as a transition");
    check(win[1].T==N && !win[1].delta_r && !win[1].W && win[1].age==9,"negative reward must unlock full window");
    check(win[2].status==NetStatus::DEAD && win[2].age==14,"discard advanced dying net");
    check(win[3].T==max && win[3].delta_r==max && win[3].age==38,"starved counters wrapped");
    check(win[4].T==1 && win[4].W==2 && win[4].age==18 && win[4].delta_r==1,"previous window was not settled once");
    for(int g=0;g<capacity;++g) for(int t=0;t<N;++t) {
        float want=sentinel;
        if(g==first+1 && t==8%N) want=-.25f;
        if((g==first+3 && t==37%N)||(g==first+4 && t==17%N)) want=0.f;
        assert_close(f.r[ri(g,t)],want,"reward ring/NEW/DEAD",0,0);
    }
    for(int j=0;j<local;++j) {
        f.input[j]=input_at(j,0); init(f.critic[first+j].weight,j+2,.24);
        init(f.actor[first+j].weight,j+1,.22);
    }
    f.vf(true);
    for(int g=0;g<capacity;++g) for(int t=0;t<=N;++t)
        assert_close(f.v[vi(g,t)],g==first+1 && t==9%(N+1)?critic_cpu(f.critic[g].weight,f.input[1]):sentinel,"bootstrap only writes eligible V");
    for(int g=0;g<capacity;++g) for(int t=0;t<N;++t) check(f.vc[ai(g,t)].inner[0]==sentinel,"bootstrap overwrote critic cache");
    auto old_a=f.actor[first+1]; auto old_v=f.critic[first+2];
    // Only net 1 may consume history; give it a finite training signal.
    for(int t=0;t<N;++t) f.adv[ai(first+1,t)]=.1f;
    f.backward({.05f,.4f,.1f,0.f});
    check(f.critic[first+1].momentum.bc4[0]!=0,"eligible critic skipped");
    check(f.actor[first+1].weight.bf[0]==old_a.weight.bf[0] && !f.actor[first+1].momentum.bf[0],"actor trained on critic-only window");
    check(f.critic[first+2].weight.bc4[0]==old_v.weight.bc4[0],"terminal critic trained");
    f.vf(false); f.af();
    for(int j=0;j<local;++j) {
        int g=first+j, t=win[j].age;
        if(j==2) {for(float y:f.out[j].act) check(y==sentinel,"terminal action overwritten");}
        else assert_close(f.v[vi(g,t)],critic_cpu(f.critic[g].weight,f.input[j]),"post-update normal forward");
        for(int k=0;k<N;++k) {
            check((f.ac[ai(g,k)].mu[0]!=sentinel)==(j==1 && k==t%N),"actor forward cache must use next training phase");
            check((f.vc[ai(g,k)].inner[0]!=sentinel)==(j!=2 && k==t%N),"critic forward cache gate");
        }
    }
    // Device initialization, not a caller-side reset, replaces this poisoned occupant.
    int g=first+2; f.actor[g].state.c[0]=13.f; f.critic[g].momentum.bc4[0]=42.f;
    f.ctrl[2]={-88.f,NetCommand::initialize,-1,0}; f.ctrl[0].command=f.ctrl[5].command=NetCommand::none;
    f.tick(); f.gae(); f.backward({.1f,.5f,.2f,0.f});
    check(win[2].status==NetStatus::ACTIVE && !win[2].W && !win[2].T && !win[2].age,"terminal reuse was not a new life");
    check(f.actor[g].state.c[0]==0.f && f.critic[g].momentum.bc4[0]==0.f,"initialization retained state");
    for(int t=0;t<N;++t) check(f.adv[ai(g,t)]==sentinel && f.r[ri(g,t)]==sentinel,"stale life was trained");
}

// Compare the first updates in the same physical slot/Philox subsequence across two lifetimes.
void partial_window_reuse() {
    Fixture dirty, clean;
    constexpr int j=0,g=first;
    const OptimizerParams opt{.02f,0.f,0.f,0.f}; // momentum now exposes this window's mean gradient
    auto step=[&](Fixture& f,int t,NetCommand cmd) {
        f.b.tick_base+=capacity*A;
        f.ctrl[j]={.5f,cmd,-1,987}; f.input[j]=input_at(j,t);
        f.tick(); f.vf(true); f.gae(); f.backward(opt); f.vf(false); f.af();
    };
    step(dirty,-N,NetCommand::initialize);
    for(int t=1;t<N;++t) step(dirty,t-N,NetCommand::none);
    check(dirty.window[g].T==N-1,"old life must die one transition before its window fills");
    step(dirty,0,NetCommand::discard);
    const float poison=std::numeric_limits<float>::quiet_NaN();
    for(int t=0;t<N;++t){
        std::fill_n(dirty.ac[ai(g,t)].score,A,poison); std::fill_n(dirty.vc[ai(g,t)].c_h3,V,poison);
        dirty.r[ri(g,t)]=dirty.adv[ai(g,t)]=poison;
    }
    for(int t=0;t<=N;++t) dirty.v[vi(g,t)]=poison;
    clean.b.tick_base=dirty.b.tick_base;
    auto compare_update=[](auto& got,auto& ref,bool trained){
        auto a=params(got.momentum), b=params(ref.momentum); bool nonzero=false;
        for(size_t k=0;k<a.size();++k){
            assert_close(*a[k],*b[k],"new life mean gradient",2e-8,2e-5); nonzero|=*a[k]!=0.f;
        }
        check(nonzero==trained,"wrong first update time");
        a=params(got.weight); b=params(ref.weight);
        for(size_t k=0;k<a.size();++k) assert_close(*a[k],*b[k],"new life weight");
    };
    for(int t=0;t<=N*C::ACTOR_LAG;++t){
        const auto cmd=t==0?NetCommand::initialize:NetCommand::none;
        step(clean,t,cmd); step(dirty,t,cmd);
        compare_update(dirty.critic[g],clean.critic[g],t>=N);
        compare_update(dirty.actor[g],clean.actor[g],t>=N*C::ACTOR_LAG);
    }
}

void replay() {
    Fixture f; const int g=first+1, other=first+4;
    for(int j:{g,other}) f.window[j]={0,1,0,0,NetStatus::ACTIVE};
    auto sample=[&](std::uint64_t seed,std::uint64_t base,int age) {
        f.window[g].age=age; f.b.tick_base=base; auto p=sampling; p.seed=seed;
        f.af(p); std::array<float,A> scores; std::copy_n(f.ac[ai(g,age)].score,A,scores.begin()); return scores;
    };
    constexpr std::uint64_t tick=0x1063ULL;
    auto base=sample(sampling.seed,tick,0);
    check(!std::equal(base.begin(),base.end(),f.ac[ai(other,0)].score),"different nets received the same noise");
    auto shifted=sample(sampling.seed,tick+(other-g)*A,0);
    sample(sampling.seed,tick,0);
    check(std::equal(shifted.begin(),shifted.end(),f.ac[ai(other,0)].score),"key must use tick_base + net * ACT_DIM");
    auto next=sample(sampling.seed,tick+1,0);
    for(int a=1;a<A;++a) check(base[a]==next[a-1],"action index not added to key");
    check(base!=sample(sampling.seed ^ (1ULL<<41),tick,0),"RNG omitted high seed bits");
    check(base!=sample(sampling.seed,tick+(1ULL<<42),0),"RNG omitted high tick bits");
    auto later=sample(sampling.seed,tick,20);
    for(int a=0;a<A;++a) assert_close(later[a]*sampling.sigma_min,base[a]*sampling.sigma0,"age should change sigma, not RNG key");
    check(base==sample(sampling.seed,tick,0),"same seed/key failed exact replay");
    // The absolute same global net at block 0 instead of block 1.
    std::array<float,A> reference; std::copy_n(f.ac[ai(other,0)].score,A,reference.begin());
    f.b.first_net=first+L; f.b.input=f.input.p+L; f.b.output=f.out.p+L; f.b.ctrl=f.ctrl.p+L;
    actor_forward_kernel<C><<<1,C::BLOCK_DIM,S::actor_forward.total>>>(f.b,sampling); finish("partitioned replay");
    check(std::equal(reference.begin(),reference.end(),f.ac[ai(other,0)].score),"sampling depends on launch partition");
}

struct Trajectory {
    ActorRecord<C> actor{}; CriticRecord<C> critic{}; State start{},s{};
    In x[N+1]{}; Action raw[N]{}; double sigma[N]{},value[N+1]{},adv[N]{};
};
void rollout(bool clip) {
    Fixture f; std::array<Trajectory,local> tr{};
    constexpr int start=4; // GAE r/cache and V wrap at different steps.
    constexpr int live[]={0,1,4}; // two sequential nets sharing scratch, plus a second block
    auto age0=[start](int j){return start+j%3;}; // different ring phases within the same slot
    const OptimizerParams opt{.14f,.35f,.06f,clip?.012f:0.f};
    for(int j:live) {
        auto& t=tr[j]; int g=first+j;
        init(t.actor.weight,j+2,.55); init(t.critic.weight,j+3,.46);
        init(t.actor.momentum,j+1,.002); init(t.critic.momentum,j+7,.003);
        for(int h=0;h<H;++h) {
            t.start.h[h]=t.actor.state.h[h]=float(.41*std::cos(j+h));
            t.start.c[h]=t.actor.state.c[h]=float(.37*std::sin(j+h+.5));
        }
        t.s=t.start; f.actor[g]=t.actor; f.critic[g]=t.critic;
        f.window[g]={std::uint32_t(age0(j)),1,N,std::uint32_t(age0(j)),NetStatus::ACTIVE};
    }
    const double final_reward[local]={1.7,2.1,0.,0.,-1.3,0.};
    bool lower_tail=false, upper_tail=false;
    for(int step=0;step<=N;++step) {
        for(int j:live) {
            auto& t=tr[j]; f.input[j]=t.x[step]=input_at(j,step);
            f.ctrl[j]={step==N?float(final_reward[j]):0.f,NetCommand::none};
            t.value[step]=critic_cpu(t.critic.weight,t.x[step]);
        }
        f.b.tick_base=0x100000042ULL+std::uint64_t(step)*capacity*A;
        if(step) f.tick();
        if(step==N) {f.vf(true); break;}
        f.vf(false); f.af();
        for(int j:live) {
            auto& t=tr[j]; int g=first+j,age=age0(j)+step;
            Action mu=actor_cpu(t.actor.weight,t.x[step],t.s);
            for(int h=0;h<H;++h) { assert_close(f.actor[g].state.h[h],t.s.h[h],"persistent h"); assert_close(f.actor[g].state.c[h],t.s.c[h],"persistent c"); }
            assert_close(f.v[vi(g,age)],t.value[step],"historical critic value");
            t.sigma[step]=std::max(double(sampling.sigma_min),sampling.sigma0*std::pow(double(sampling.decay),age));
            const auto& c=f.ac[ai(g,age)];
            for(int a=0;a<A;++a) {
                assert_close(c.mu[a],mu[a],"cached actor mean");
                t.raw[step][a]=mu[a]+c.score[a]*t.sigma[step]*t.sigma[step];
                double raw=t.raw[step][a];
                assert_close(f.out[j].act[a],std::clamp(raw,-1.,1.),"sample from untruncated score");
                // Require raw scores that put draws distinctly past each boundary;
                // scores derived from the executed actions would stop at +/-1.
                lower_tail |= raw < -1.001;
                upper_tail |= raw > 1.001;
            }
        }
    }
    check(lower_tail,"fixture did not retain raw draw below -1");
    check(upper_tail,"fixture did not retain raw draw above +1");
    f.gae();
    for(int j:live) {
        auto& t=tr[j]; int g=first+j;
        assert_close(f.v[vi(g,age0(j)+N)],t.value[N],"bootstrap value");
        double next=0.;
        for(int k=N-1;k>=0;--k) {
            next=(k==N-1?final_reward[j]:0.)+.89*t.value[k+1]-t.value[k]+.89*.72*next;
            t.adv[k]=next; assert_close(f.adv[ai(g,age0(j)+k)],next,"GAE wrapped step");
        }
    }
    f.backward(opt);
    for(int j:live) {
        auto& t=tr[j]; int g=first+j;
        // Log likelihood of the frozen *raw* draws; never differentiate
        // through the sample, advantage, initial state, or detached target.
        auto actor_objective=[&](const AW& w) {
            State s=t.start; double objective=0.;
            for(int k=0;k<N;++k) { Action mu=actor_cpu(w,t.x[k],s);
                for(int a=0;a<A;++a) { double z=(t.raw[k][a]-mu[a])/t.sigma[k]; objective-=.5*t.adv[k]*z*z; } }
            return objective/N;
        };
        auto critic_objective=[&](const VW& w) {
            double objective=0.; for(int k=0;k<N;++k) {
                double e=critic_cpu(w,t.x[k])-(t.value[k]+t.adv[k]); objective-=.5*e*e;
            } return objective/N;
        };
        auto ag=finite_diff(t.actor.weight,actor_objective), vg=finite_diff(t.critic.weight,critic_objective);
        check_update("actor",t.actor.weight,t.actor.momentum,f.actor[g].weight,f.actor[g].momentum,ag,opt);
        check_update("critic",t.critic.weight,t.critic.momentum,f.critic[g].weight,f.critic[g].momentum,vg,opt);
        // Training kernels must not overwrite persistent recurrence.
        for(int h=0;h<H;++h) { assert_close(f.actor[g].state.h[h],t.s.h[h],"backward changed h"); assert_close(f.actor[g].state.c[h],t.s.c[h],"backward changed c"); }
    }
    for(int g=0;g<capacity;++g) if(g!=first && g!=first+1 && g!=first+4) {
        for(int k=0;k<N;++k) check(f.adv[ai(g,k)]==sentinel && f.r[ri(g,k)]==sentinel && f.ac[ai(g,k)].mu[0]==sentinel && f.vc[ai(g,k)].inner[0]==sentinel,"inactive/prefix/suffix history touched");
        for(int k=0;k<=N;++k) check(f.v[vi(g,k)]==sentinel,"inactive value touched");
        check(f.actor[g].momentum.bf[0]==0.f && f.critic[g].momentum.bc4[0]==0.f,"inactive optimizer touched");
    }
}
} // namespace kernel_tests

struct UnitCase {
    const char* name;
    void (*run)();
};

int main() {
    const UnitCase cases[] = {
        {"warp.gemm.mm", [] { warp_tests::gemm_test<warp_tests::MM>("gemm.mm","M=37 K=43 N=35"); }},
        {"warp.gemm.mm_bt", [] { warp_tests::gemm_test<warp_tests::BT>("gemm.mm_bt","M=37 K=43 N=35"); }},
        {"warp.gemm.mv", [] { warp_tests::gemm_test<warp_tests::MV>("gemm.mv","M=37 K=43"); }},
        {"warp.gemm.mtv", [] { warp_tests::gemm_test<warp_tests::MTV>("gemm.mtv","M=37 K=43"); }},
        {"warp.gemm.dot", [] { warp_tests::gemm_test<warp_tests::DOT>("gemm.dot","K=43"); }},
        {"warp.gemm.outer", [] { warp_tests::gemm_test<warp_tests::OUTER>("gemm.outer","M=37 K=43"); }},
        {"warp.gemm.small", warp_tests::small_gemm_test},
        {"warp.project.multi_round", warp_tests::projection_test<warp_tests::C>},
        {"warp.project.surplus_warps", warp_tests::projection_test<agent_gpu::AttnLstmConfig<3,5,2,2,3,1,2,11,7,5,4,320>>},
        {"warp.attention", warp_tests::attention_test},
        {"warp.attention.masked", warp_tests::masked_attention_test},
        {"warp.pool", warp_tests::pool_test},
        {"warp.pool.masked", warp_tests::masked_pool_test},
        {"kernel.scheduling", kernel_tests::scheduling},
        {"kernel.partial_window_reuse", kernel_tests::partial_window_reuse},
        {"kernel.replay", kernel_tests::replay},
        {"kernel.rollout.unclipped", [] { kernel_tests::rollout(false); }},
        {"kernel.rollout.clipped", [] { kernel_tests::rollout(true); }},
    };
    try {
        warp_tests::print_timing_header();
    } catch (const std::exception& ex) {
        test_report::result(false,"CUDA setup"); std::fprintf(stderr, "  %s\n", ex.what());
        return EXIT_FAILURE;
    }
    int failed = 0;
    for (const auto& test : cases) {
        try {
            test.run();
            test_report::result(true,test.name);
        } catch (const std::exception& ex) {
            ++failed;
            test_report::result(false,test.name); std::fprintf(stderr, "  %s\n", ex.what());
        }
    }
    std::printf("\nSummary\n  Passed: %zu\n  Failed: %d\n",sizeof(cases)/sizeof(cases[0])-failed,failed);
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}

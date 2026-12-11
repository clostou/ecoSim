#pragma once
#include <cstring>
#include <vector>

namespace snapshot_test {
using Bytes = std::vector<unsigned char>;

template<class C> Bytes save(const State<C>& s) {
  Bytes out(snapshot_max_bytes(s));
  size_t n = 0;
  CUDA(save_state(s, out.data(), out.size(), &n));
  REQUIRE(n >= 160 && n <= out.size());
  out.resize(n);
  return out;
}

// Independent wire oracle; the hash field itself is skipped, not hashed as zeroes.
inline void put(Bytes& a, size_t pos, uint64_t v, size_t n) {
  for (size_t i = 0; i < n; ++i) a[pos+i] = static_cast<unsigned char>(v >> (8*i));
}
inline void rehash(Bytes& a) {
  uint64_t h = UINT64_C(14695981039346656037);
  for (size_t i = 0; i < a.size(); ++i)
    if (i < 24 || i >= 32) h = (h ^ a[i]) * UINT64_C(1099511628211);
  put(a, 24, h, 8);
}

template<class C> void corruptions(State<C>& dst, const Bytes& good) {
  Bytes before(dst.bytes);
  CUDA(cudaMemcpy(before.data(), dst.workspace, dst.bytes, cudaMemcpyDeviceToHost));
  auto reject = [&](const Bytes& bad, size_t n) {
    REQUIRE(load_state(dst, bad.data(), n) == cudaErrorInvalidValue);
    REQUIRE(dst.d == 3 && dst.burn == 5 && dst.publish_every == 7);
    Bytes after(dst.bytes);
    CUDA(cudaMemcpy(after.data(), dst.workspace, dst.bytes, cudaMemcpyDeviceToHost));
    REQUIRE(after == before); // Includes transient workspace and diagnostics, not just saved fields.
  };
  reject(good, 0); reject(good, 159); reject(good, good.size()-1);
  auto patch = [&](size_t pos, uint64_t value, size_t width, bool fix) {
    Bytes bad = good; put(bad, pos, value, width); if (fix) rehash(bad); reject(bad, bad.size());
  };
  patch(0, 0, 1, true); patch(8, 2, 4, true); patch(16, UINT64_MAX, 8, true);
  patch(24, good[24] ^ 1, 1, false); patch(44, 6, 4, false); // valid cadence, invalid header hash
  patch(32, UINT32_MAX, 4, true); patch(36, 1, 4, true); patch(40, 1, 4, true);
  patch(48, UINT64_C(0x7ff8000000000000), 8, true); // NaN forgetting
  patch(56, UINT64_C(0x4000000000000000), 8, true); // gamma=2
  patch(104, UINT64_C(0x7ff0000000000000), 8, true); // infinite threshold
  patch(112, 4, 8, true); patch(120, 0, 8, true); patch(128, UINT64_MAX, 8, true);
  patch(136, UINT64_C(0xbff0000000000000), 8, true); // negative trace
  patch(136, UINT64_C(0x7fefffffffffffff), 8, true); // finite but impossible trace
  patch(232, UINT64_C(0x7fefffffffffffff), 8, true); // DBL_MAX display mean
  patch(256, UINT64_C(0xffefffffffffffff), 8, true); // -DBL_MAX learning mean
  patch(112, UINT64_MAX-1, 8, true); // unattainable in only 23 int-sized online batches
  patch(160, UINT32_C(0x7fc00000), 4, true); // NaN display
  Bytes bad = good; // Duplicate columns: finite unit vectors but not full rank.
  for (int r = 0; r < 3; ++r) std::memcpy(&bad[160+(2*r+1)*4], &bad[160+2*r*4], 4);
  rehash(bad); reject(bad, bad.size());
  bad = good; std::memset(bad.data()+184, 0, 48); rehash(bad); reject(bad, bad.size());
}

inline void steady() {
  using C = Config<5,2,6,8,8>;
  State<C> a{}, b{};
  a.d=3; a.burn=5; a.publish_every=7; a.alpha=.75; a.gamma=.95;
  a.bytes=workspace_bytes(a); b.bytes=workspace_bytes(b);
  CUDA(cudaMallocManaged(&a.workspace,a.bytes)); CUDA(cudaMallocManaged(&b.workspace,b.bytes));
  CUDA(initialize(a)); CUDA(initialize(b));
  CUDA(cudaDeviceSynchronize()); // Windows managed memory cannot be written while a kernel is active.
  float* x; CUDA(cudaMallocManaged(&x,15*sizeof(float)));
  for (int i=0;i<15;++i) x[i]=float(std::sin(i*.73)+.02*i);
  CUDA(warm_start(a,x,5));
  for (int t=1;t<=40;++t) {
    CUDA(train(a,x+(t%3)*3,2));
    if (t==23) {
      auto blob=save(a);
      REQUIRE(blob.size()==160+6*12+6*8+2*8 && !std::memcmp(blob.data(),"SPCA2602",8));
      Bytes checked=blob; rehash(checked); REQUIRE(checked==blob);
      CUDA(load_state(b,blob.data(),blob.size()));
      REQUIRE(save(b)==blob && b.gamma==a.gamma && b.alpha==a.alpha);
      corruptions(b,blob);
      // Terminal counters are valid snapshots; they do not turn a usable
      // trajectory into an unsavable one just because an increment is exhausted.
      auto limit=blob;
      for (uint64_t seen : {UINT64_MAX-1, UINT64_MAX}) {
        put(limit,112,seen,8); put(limit,120,UINT64_MAX,8); put(limit,128,seen-5,8);
        rehash(limit); CUDA(load_state(b,limit.data(),limit.size())); REQUIRE(save(b)==limit);
      }
      CUDA(load_state(b,blob.data(),blob.size()));
      // The writer must not emit a record its own reader would refuse.
      stream_pca::detail::Mem(b).dm[0]=DBL_MAX;
      Bytes output(blob.size(),0xa5), untouched=output; size_t written=123;
      REQUIRE(save_state(b,output.data(),output.size(),&written)==cudaErrorInvalidValue);
      REQUIRE(!written && output==untouched); CUDA(load_state(b,blob.data(),blob.size()));
    } else if (t>23) CUDA(train(b,x+(t%3)*3,2));
  }
  auto end=save(a);
  REQUIRE(end==save(b) && a.status()==0 && b.status()==0);
  REQUIRE(a.samples()==85 && a.updates()==40 && a.version()==6);
  float* y; double* q;
  CUDA(cudaMallocManaged(&y,2*18*sizeof(float))); CUDA(cudaMallocManaged(&q,6*sizeof(double)));
  for (int i=0;i<2;++i) {
    float* o=y+i*18; double* z=q+i*3;
    CUDA(project(i?b:a,x,3,o,o+6,z,o+9,z+1));
  }
  CUDA(cudaDeviceSynchronize());
  REQUIRE(std::memcmp(y,y+18,18*sizeof(float))==0 && std::memcmp(q,q+3,3*sizeof(double))==0);
  x[0]=std::numeric_limits<float>::quiet_NaN(); CUDA(train(a,x,2));
  REQUIRE(save(a)==end && a.status()!=0); CUDA(load_state(a,end.data(),end.size())); REQUIRE(a.status()==0);
  CUDA(cudaFree(y)); CUDA(cudaFree(q)); CUDA(cudaFree(x)); CUDA(cudaFree(a.workspace)); CUDA(cudaFree(b.workspace));
}

inline void partial() {
  using C=Config<3,2,512,4,512>;
  State<C> a{}, b{}; a.bytes=workspace_bytes(a); b.bytes=workspace_bytes(b);
  CUDA(cudaMallocManaged(&a.workspace,a.bytes)); CUDA(cudaMallocManaged(&b.workspace,b.bytes));
  CUDA(initialize(a)); CUDA(initialize(b));
  auto empty=save(a); REQUIRE(empty.size()==160); CUDA(load_state(b,empty.data(),empty.size()));
  float* x; CUDA(cudaMallocManaged(&x,512*3*sizeof(float)));
  for (int r=0;r<512;++r) { x[r*3]=float(r%7); x[r*3+1]=float(r%11); x[r*3+2]=float(r%3); }
  CUDA(train(a,x,200)); auto prefix=save(a); REQUIRE(prefix.size()==160+200*3*4);
  auto nan=prefix; put(nan,160,UINT32_C(0x7fc00000),4); rehash(nan);
  REQUIRE(load_state(b,nan.data(),nan.size())==cudaErrorInvalidValue && save(b)==empty);
  CUDA(load_state(b,prefix.data(),prefix.size())); CUDA(train(b,x+200*3,312));
  CUDA(initialize(a)); CUDA(train(a,x,512));
  REQUIRE(save(a)==save(b) && a.samples()==512 && a.version()==1 && b.status()==0);
  CUDA(cudaFree(x)); CUDA(cudaFree(a.workspace)); CUDA(cudaFree(b.workspace));
}
} // namespace snapshot_test
static void snapshot_cases() { snapshot_test::steady(); snapshot_test::partial(); }

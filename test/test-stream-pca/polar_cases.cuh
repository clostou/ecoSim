// Include after unit.cu's CUDA/REQUIRE and stream_pca declarations.
#pragma once
static void polar_ns_diagnostics() {
  State<Config<12, 3, 4, 4, 4>> s{};
  s.d = 9;
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace, s.bytes));
  CUDA(initialize(s));
  CUDA(cudaDeviceSynchronize());
  detail::Mem m(s);
  m.h->online = 1;
  for (int pass = 0; pass != 4; ++pass) {
    // Trace-normalized eigenvalues: .2 passes the domain check but not
    // the six-iteration residual; .01 fails only the domain check.
    const double l = pass == 0 ? 1. : pass == 1 ? .2 : pass == 2 ? .01 : 0.;
    const double vals[] = {l, (3.-l)/2., (3.-l)/2.};
    for (int i=0;i<s.d*3;++i) m.raw[i] = i/3==i%3 ? std::sqrt(vals[i%3]) : 0.;
    CUDA(detail::launch_polar<true>(s,nullptr));
    Diagnostics d{};
    CUDA(pull_diagnostics(s,&d,true));
    REQUIRE(d.status == (pass==3 ? 2 : 0));
    unsigned flag = pass==0 ? 0u : pass==1 ? WARN_FAST_NS_RESIDUAL_FALLBACK : WARN_FAST_NS_DOMAIN_FALLBACK;
    REQUIRE(d.warnings == (STREAM_PCA_FAST_PATH ? flag : 0u));
    REQUIRE(d.fallback_count == (STREAM_PCA_FAST_PATH ? unsigned(pass) : 0u));
    if (STREAM_PCA_FAST_PATH && pass) REQUIRE(std::fabs(d.min_ns_gerschgorin-l)<1e-12);
    if(pass!=3) for(int j=0;j<3;++j)
      REQUIRE(std::fabs(m.rot[j*3+j]*std::sqrt(vals[j])-1) < 1e-12);
  }
  CUDA(cudaFree(s.workspace));
}
template<int K> static void polar_publish_cases() {
  State<Config<2*K, K, 2, 2, 2>> s{};
  s.bytes = workspace_bytes(s);
  CUDA(cudaMallocManaged(&s.workspace,s.bytes));
  CUDA(initialize(s)); CUDA(cudaDeviceSynchronize());
  detail::Mem m(s);
  m.h->version = 1;
  for(int i=0;i<s.d;++i) m.dm[i]=m.lm[i]=0.;
  for(int i=0;i<s.d*K;++i) {
    m.learn[i] = i/K==i%K;
    m.display[i] = float(m.learn[i]*(i%K==0 ? -1 : 1));
  }
  CUDA(publish(s)); CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status()==0 && s.version()==2 && m.display[0]==-1.f);
  for(int i=0;i<K;++i) REQUIRE(std::fabs(m.angles[i]-1.)<1e-12);
  // Last principal angle almost pi/2, all others zero. Include an
  // unresolved direction without violating either input Stiefel manifold.
  m.display[(K-1)*K+K-1] = -1e-10f;
  m.display[(2*K-1)*K+K-1] = 1.f;
  CUDA(publish(s)); CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status()==0 && s.version()==3 && std::fabs(m.angles[K-1]-1e-10)<1e-12);
  REQUIRE(m.display[(K-1)*K+K-1] < -.999999f); // optimal weak direction still has a resolved sign
  for(int a=0;a<K;++a) for(int b=0;b<K;++b) {
    double z=0.; for(int f=0;f<s.d;++f) z+=double(m.display[f*K+a])*m.display[f*K+b];
    REQUIRE(std::fabs(z-(a==b))<1e-7);
  }
  // An almost-direct blend must produce the same subspace as alpha=1.
  const float direct_last=m.display[(K-1)*K+K-1];
  s.alpha=.999999;
  m.display[(K-1)*K+K-1]=-1e-10f; m.display[(2*K-1)*K+K-1]=1.f;
  CUDA(publish(s)); CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status()==0 && s.version()==4 && std::fabs(m.display[(K-1)*K+K-1]-direct_last)<1e-6);
  REQUIRE(std::fabs(m.display[(2*K-1)*K+K-1])<1.01e-6);
  for(int a=0;a<K;++a) for(int b=0;b<K;++b) {
    double z=0.; for(int f=0;f<s.d;++f) z+=double(m.display[f*K+a])*m.display[f*K+b];
    REQUIRE(std::fabs(z-(a==b))<1e-6);
  }
  s.alpha=1.;
  const float saved = m.display[0];
  m.learn[0] = 1.01; m.lm[0]=2.;
  CUDA(publish(s)); CUDA(cudaDeviceSynchronize());
  REQUIRE(s.status()==2 && s.version()==4 && m.display[0]==saved && m.dm[0]==0.);
  CUDA(cudaFree(s.workspace));
}
static void polar_aggressive_train() {
  State<Config<3,3,3,3,2>> s{};
  s.cap=s.step=2e7; s.gamma=0.; s.publish_every=0;
  s.bytes=workspace_bytes(s); CUDA(cudaMallocManaged(&s.workspace,s.bytes));
  float *x; CUDA(cudaMallocManaged(&x,9*sizeof(float)));
  for(int i=0;i<9;++i) x[i]=float(i>=6);
  CUDA(initialize(s)); CUDA(train(s,x,3));
  Diagnostics d{}; CUDA(pull_diagnostics(s,&d));
  REQUIRE(d.warnings==(STREAM_PCA_FAST_PATH ? WARN_FAST_NS_DOMAIN_FALLBACK : 0u));
  REQUIRE(d.fallback_count==(STREAM_PCA_FAST_PATH ? 1u : 0u));
  REQUIRE(s.status()==2 && s.version()==0 && s.samples()==0 && s.updates()==0);
  CUDA(cudaFree(x)); CUDA(cudaFree(s.workspace));
}
static void polar_cases() {
  polar_ns_diagnostics(); polar_aggressive_train(); polar_publish_cases<2>(); polar_publish_cases<8>();
  polar_publish_cases<32>(); polar_publish_cases<100>();
}

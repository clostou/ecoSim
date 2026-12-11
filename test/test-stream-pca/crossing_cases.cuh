// Included by unit.cu after REQUIRE and CUDA. Both sides use the public API.
// A crossing call needs its burn seed and its trained candidate simultaneously.
static void crossing_equivalence_case() {
  using C = stream_pca::Config<9, 2, 8, 8, 9>;
  using S = stream_pca::State<C>;
  S a{}, b{};
  for (S* s : {&a,&b}) {
    s->d=5; s->burn=5; s->publish_every=0;
    s->bytes=workspace_bytes(*s); CUDA(cudaMallocManaged(&s->workspace,s->bytes));
    CUDA(initialize(*s)); CUDA(cudaDeviceSynchronize());
  }
  float *x; CUDA(cudaMallocManaged(&x,8*5*sizeof(float)));
  for(int i=0;i<8;++i)for(int j=0;j<5;++j)
    x[5*i+j]=float(0.25*(i-3)+std::sin(.7*(i+1)*(j+1))+((i>=5 && j==2)?2.:0.));
  CUDA(train(a,x,2));CUDA(train(b,x,2));CUDA(cudaDeviceSynchronize());
  const float last=x[39]; x[39]=std::numeric_limits<float>::quiet_NaN();
  CUDA(train(a,x+10,6));CUDA(cudaDeviceSynchronize());
  REQUIRE(a.status()!=0 && a.samples()==2 && a.version()==0 && a.updates()==0);
  x[39]=last;
  CUDA(train(a,x+10,6));CUDA(train(b,x+10,3));CUDA(train(b,x+25,3));CUDA(cudaDeviceSynchronize());
  REQUIRE(a.status()==0 && b.status()==0 && a.version()==1 && b.version()==1 && a.updates()==1 && b.updates()==1 && a.samples()==8 && b.samples()==8);
  for(int pass=0;pass<2;++pass) {
    if(pass){CUDA(publish(a));CUDA(publish(b));CUDA(cudaDeviceSynchronize());REQUIRE(a.status()==0 && b.status()==0 && a.version()==2 && b.version()==2);}
    const auto wa=a.display_basis(),wb=b.display_basis();
    for(int i=0;i<5;++i)for(int j=0;j<5;++j){double za=0,zb=0;for(int c=0;c<2;++c){za+=double(wa[2*i+c])*wa[2*j+c];zb+=double(wb[2*i+c])*wb[2*j+c];} REQUIRE(std::abs(za-zb)<1e-6);}
  }
  auto invalid=a; invalid.d=6;REQUIRE(train(invalid,x,1)==cudaErrorInvalidValue);invalid=a;invalid.burn=6;REQUIRE(train(invalid,x,1)==cudaErrorInvalidValue);
  CUDA(cudaFree(x));CUDA(cudaFree(b.workspace));CUDA(cudaFree(a.workspace));
}

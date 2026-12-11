// Included inside compare.cu's anonymous namespace for the two new binaries.
// Small D lets the verifier form W W^T explicitly (not a column-wise basis test).
void accuracy(const char *path) {
  constexpr int d=33,k=8,n=24,b=40;
  State<Config<d,k,n,n,b>> s{}; s.publish_every=1;
  Buffer<unsigned char> workspace(workspace_bytes(s)); s.workspace=workspace.p; s.bytes=workspace_bytes(s);
  Buffer<float> x(b*d),u(n*k),r(n); Buffer<double> rho(1);
  std::vector<float> h(b*d),w(d*k);
  auto data=[&](unsigned time,int count,unsigned salt) {
    for(int i=0;i<count*d;++i) {
      // Fixed integer hash and power-of-two scaling; generated identically in both binaries.
      const unsigned z=hash(0x6a09e667u + 123457u*time + unsigned(i) + salt);
      h[i]=float(int(z>>9)-4194304)*(1.f/1048576.f) + float(time+1)/128.f;
    }
    ck(cudaMemcpy(x.p,h.data(),sizeof(float)*count*d,cudaMemcpyHostToDevice));
  };
  auto check=[&](int t) {
    detail::Control c{}; ck(cudaMemcpy(&c,s.control(),sizeof c,cudaMemcpyDeviceToHost));
    require(!c.error && c.seen==b+t*n && c.updates==t && c.version==1+t,"bad accuracy state");
    return c;
  };
  FILE *out=std::fopen(path,"wx"); require(out,"cannot create accuracy CSV");
  std::fprintf(out,"step,warning_bits,fallback_count,ratio,projected_energy,total_energy");
  for(int i=0;i<d*k;++i) std::fprintf(out,",w%d",i);
  std::fputc('\n',out);
  ck(initialize(s)); data(0,b,0); ck(warm_start(s,x.p,b)); check(0);
  for(int t=1;t<=100;++t) {
    data(t,n,0); ck(train(s,x.p,n)); check(t);
    data(t,n,0xabcdef01u); ck(project(s,x.p,n,u.p,r.p,rho.p)); auto c=check(t);
    double ratio=0; ck(cudaMemcpy(&ratio,rho.p,sizeof ratio,cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(w.data(),s.display_basis(),sizeof(float)*d*k,cudaMemcpyDeviceToHost));
    std::fprintf(out,"%d,%u,%u,%.17g,%.17g,%.17g",t,c.warnings,c.fallback_count,ratio,c.last_proj_energy,c.last_total_energy);
    for(float v:w) std::fprintf(out,",%.9g",v);
    std::fputc('\n',out);
  }
  require(!std::fclose(out),"cannot close accuracy CSV");
}

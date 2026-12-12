#include "test_report.hpp"
#include <attnlstm/net_host.cuh>
#include <attnlstm/net_kernel.cuh>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

namespace host_tests {
using namespace agent_gpu;
using C = AttnLstmConfig<4, 3, 2, 2, 2, 1, 2, 4, 2, 2, 4, 64, 3, 3, 2, 2, 1>;
using H = AttnLstmHandle<C>;
using AW = AttnLstmWeights<C>;
using VW = AttnFcnWeights<C>;
using Snapshot = decltype(std::declval<H&>().debug().read_snapshot(0));
constexpr int n = 8; // 3 chunks of 3, 3, 2 on two lanes
constexpr int chunk=C::SLOT_LENGTH*C::SLOT_PER_BUF;
struct Population {
    H h; std::vector<AttnInput<C>> in; std::vector<AttnCtrl<C>> ctrl; std::vector<AttnOutput<C>> out;
    explicit Population(int size, const H::Params& params={}):h(size,params),in(size),ctrl(size),out(size){}
    void initialize_all(){
        for(int i=0;i<int(ctrl.size());++i){ctrl[i].net_index=i;ctrl[i].command=NetCommand::initialize;}
    }
    void clear_commands(){for(auto& c:ctrl)c.command=NetCommand::none;}

    // Tests that need a dense population use the same block leases as sparse callers.
    auto submit(int block){
        auto lease=h.acquire_input(block);
        std::copy_n(in.data()+block*chunk,lease.count(),lease.inputs());
        std::copy_n(ctrl.data()+block*chunk,lease.count(),lease.controls());
        return lease.submit();
    }
    template<class Ticket> void collect(Ticket ticket, AttnOutput<C>* dst){
        auto output=h.acquire_output(ticket);
        std::copy_n(output.data(),output.count(),dst+output.block_id()*chunk);
        output.release();
    }
    void step(AttnOutput<C>* dst=nullptr){
        h.begin_step();
        try {
            for(int first=0;first<int(in.size());first+=chunk)collect(submit(first/chunk),dst?dst:out.data());
            h.end_step();
        }catch(...){h.cancel_step();throw;}
    }
    auto inspect(int i){return h.debug().read_snapshot(i);}
};

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + ": " #expr); } while (false)

template<class F> void must_throw(F f, const char* what) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error(std::string("accepted invalid argument: ") + what);
}

template<std::size_t M> void compare(const float (&a)[M], const float (&b)[M], float tol=0.f) {
    for (std::size_t i=0; i<M; ++i) CHECK(std::fabs(a[i]-b[i]) <= tol);
}
void compare(const AW& a, const AW& b, float tol=0.f) {
    compare(a.Wkv,b.Wkv,tol); compare(a.Wq,b.Wq,tol); compare(a.bcat,b.bcat,tol);
    compare(a.Wico,b.Wico,tol); compare(a.bico,b.bico,tol);
    compare(a.Wf,b.Wf,tol); compare(a.bf,b.bf,tol);
}
void compare(const VW& a, const VW& b, float tol=0.f) {
    compare(a.Wc1,b.Wc1,tol); compare(a.bc1,b.bc1,tol); compare(a.Wc2,b.Wc2,tol);
    compare(a.bc2,b.bc2,tol); compare(a.Wc3,b.Wc3,tol); compare(a.bc3,b.bc3,tol);
    compare(a.Wc4,b.Wc4,tol); compare(a.bc4,b.bc4,tol);
}
void compare(const AttnWindow& a, const AttnWindow& b) {
    CHECK(a.status==b.status && a.age==b.age && a.T==b.T && a.W==b.W && a.delta_r==b.delta_r);
}

void check_newborn(const Snapshot& s,const AW& aw,const VW& vw) {
    compare(s.actor.weight,aw); compare(s.critic.weight,vw);
    compare(s.actor.momentum,AW{}); compare(s.critic.momentum,VW{});
    compare(s.window,AttnWindow{0,0,0,0,NetStatus::ACTIVE});
    // step already ran a forward, so h/c need not be zero.
}
void unchanged(const Snapshot& a,const Snapshot& b) {
    compare(a.window,b.window); compare(a.actor.weight,b.actor.weight); compare(a.critic.weight,b.critic.weight);
    compare(a.actor.momentum,b.actor.momentum); compare(a.critic.momentum,b.critic.momentum);
    compare(a.actor.state.c,b.actor.state.c); compare(a.actor.state.h,b.actor.state.h);
}
void invalid_arguments() {
    must_throw([]{ H h(0); }, "zero nets"); must_throw([]{ H h(-1); }, "negative nets");
    Population p(1); auto& h=p.h;
    for(int i:{-1,1}) {
        must_throw([&]{h.debug().read_snapshot(i);},"inspect outside population");
        must_throw([&]{h.debug().load_active(i,AW{},VW{});},"reset outside population");
    }
    auto bad=[&](auto change){H::Params params{};change(params);must_throw([&]{H invalid(1,params);},"invalid params");};
    bad([](auto& q){q.gamma=-.1f;}); bad([](auto& q){q.lambda=-.1f;});
    bad([](auto& q){q.actor.lr=-.01f;}); bad([](auto& q){q.critic.lr=-.01f;});
    bad([](auto& q){q.sampling.sigma_min=-.1f;}); bad([](auto& q){q.sampling.decay=-.5f;});
    const float nan=std::numeric_limits<float>::quiet_NaN(), inf=std::numeric_limits<float>::infinity();
    for(MutationParams m:{MutationParams{-.1f,1},{1.1f,1},{nan,1},{inf,1},{1,-1},{1,nan},{1,inf}})
        bad([&](auto& q){q.mutation=m;});
}
void invalid_initialization() {
    Population p(n); p.ctrl[n-1].command=NetCommand::initialize;
    const auto original=p.inspect(n-1);
    for(int i:{-2,n}) {p.ctrl[n-1].net_index=i; must_throw([&]{p.step();},"invalid parent"); unchanged(original,p.inspect(n-1));}
    // In either ordering the second submission reveals the conflict. Cancel is a drain,
    // not a rollback: the earlier, accepted birth must survive with its age reset.
    for(bool reverse:{false,true}) {
        Population q(n); q.initialize_all(); q.step(); q.clear_commands(); q.step();
        q.ctrl[0]={0,NetCommand::initialize,n-1,1}; q.ctrl[n-1]={0,NetCommand::initialize,n-1,2};
        q.h.begin_step(); q.submit(reverse?2:0);
        must_throw([&]{q.submit(reverse?0:2);},"parent is a newborn");
        q.h.cancel_step();
        CHECK(q.inspect(reverse?n-1:0).window.age==0);
        CHECK(q.inspect(reverse?0:n-1).window.age==1);
    }
}

// Enumerate only logical weights, never struct padding. A zero fan denotes a bias.
// This lets the tests include every parameter without using production RNG or layout helpers.
template<class F> void visit_weights(const Snapshot& s,F f) {
    const auto& a=s.actor.weight; const auto& v=s.critic.weight;
    // Report fan_in + fan_out for each logical matrix (one head/gate).
    f(a.Wkv,C::OBS_DIM+C::ATTN_EMBED_DIM); f(a.Wq,C::LSTM_QUERY_DIM+C::ATTN_EMBED_DIM);
    f(a.Wico,C::LSTM_INPUT_DIM+C::LSTM_HIDDEN_DIM); f(a.Wf,C::LSTM_OUTPUT_DIM+C::ACT_DIM);
    f(v.Wc1,C::OBS_DIM+C::CRITIC_HIDDEN_DIM); f(v.Wc2,2*C::CRITIC_HIDDEN_DIM+C::INNER_DIM);
    f(v.Wc3,2*C::CRITIC_HIDDEN_DIM); f(v.Wc4,C::CRITIC_HIDDEN_DIM+1);
    f(a.bcat,0); f(a.bico,0); f(a.bf,0); f(v.bc1,0); f(v.bc2,0); f(v.bc3,0); f(v.bc4,0);
}

struct NormalSamples {
    int count=0, tails=0; double sum=0, squares=0;
    void add(double z) { CHECK(std::isfinite(z)); ++count; sum+=z; squares+=z*z; tails+=std::fabs(z)>2.; }
    void check() const {
        // Fixed seeds, loose bounds around N(0,1): E[Z^2]=1, P(|Z|>2)=.0455.
        CHECK(count>1500); CHECK(std::fabs(sum/count)<.12); CHECK(std::fabs(squares/count-1.)<.18);
        CHECK(tails>.018*count && tails<.08*count);
    }
};

void selected_xavier() {
    constexpr std::uint64_t seed=0x2413987600000001ULL;
    Population p(n);
    p.initialize_all();
    for(int i=0;i<n;++i){CHECK(p.inspect(i).window.status==NetStatus::DEAD);p.ctrl[i].seed=seed;}
    p.step(); p.clear_commands(); const auto ref=p.inspect(0);
    for(int i=1;i<n;++i) check_newborn(p.inspect(i),ref.actor.weight,ref.critic.weight);
    p.ctrl[7]={0,NetCommand::initialize,7,std::uint64_t{1}}; p.step(); auto low=p.inspect(7);
    CHECK(!std::equal(std::begin(ref.actor.weight.Wico),std::end(ref.actor.weight.Wico),std::begin(low.actor.weight.Wico)));
    CHECK(!std::equal(ref.actor.weight.bico,ref.actor.weight.bico+C::LSTM_HIDDEN_DIM,low.actor.weight.bico));
    p.ctrl[7].seed=seed; H::Params q{};
    for(MutationParams m:{MutationParams{1.f,0.f},{0.f,5.f}}){q.mutation=m;p.h.debug().set_params(q);p.step();check_newborn(p.inspect(7),ref.actor.weight,ref.critic.weight);}
    // A self-Xavier base ignores the slot; its optional mutation is keyed by parent (=self).
    q.mutation={1.f,.4f}; p.h.debug().set_params(q);p.step();
    auto x=p.inspect(7);p.step();check_newborn(p.inspect(7),x.actor.weight,x.critic.weight);
    CHECK(x.actor.weight.bf[0]!=0.f && x.critic.weight.bc4[0]!=0.f);
}

void copy_snapshot_lifecycle() {
    Population p(n), fresh(n); const int parent=1,child=7;
    for(int i=0;i<n;++i){p.ctrl[i].seed=843+i;p.ctrl[i].reward=1;for(auto& x:p.in[i].observe)x=.4f;}
    p.initialize_all(); p.step(); p.clear_commands();
    for(int t=1;t<=2*C::A2C_STEPS;++t) p.step();
    auto source=p.inspect(parent), old=p.inspect(child);
    CHECK(old.actor.state.c[0]!=0.f && old.critic.momentum.bc4[0]!=0.f);
    // Fresh control has the same parent weights but no trained recurrence or momentum.
    fresh.h.debug().load_active(parent,source.actor.weight,source.critic.weight);
    fresh.in=p.in; p.ctrl[child]=fresh.ctrl[child]={1.f,NetCommand::initialize,parent,51};
    p.step();fresh.step(); auto s=p.inspect(child), r=fresh.inspect(child);
    check_newborn(s,source.actor.weight,source.critic.weight); unchanged(s,r);
    p.ctrl[child].command=NetCommand::none;
    for(int t=1;t<C::A2C_STEPS;++t){p.step();s=p.inspect(child);CHECK(s.window.age==static_cast<unsigned>(t));
        compare(s.actor.weight,source.actor.weight);compare(s.critic.weight,source.critic.weight);}
}

void mutation_distribution() {
    constexpr int children=32; constexpr std::uint64_t seed=0x9de74b23ULL;
    Population h(children+1), replay(children+1);
    for(auto* p:{&h,&replay}){p->h.debug().load_active(children,AW{},VW{});for(int i=0;i<children;++i)p->ctrl[i]={0,NetCommand::initialize,i,seed+i}; p->step();}
    std::vector<int> targets(children); std::iota(targets.begin(),targets.end(),0);
    NormalSamples xavier;
    double forget_sum=0.;
    for(int i:targets){
        const auto s=h.inspect(i);
        visit_weights(s,[&](const auto& field,int fan){
            for(size_t j=0;j<std::size(field);++j){
                const float x=field[j];
                if(fan) xavier.add(x*std::sqrt(.5*fan));
                else if(field==s.actor.weight.bico && j<C::LSTM_HIDDEN_DIM){
                    CHECK(x>=-2.f && x<=-1.f); forget_sum-=x;
                } else CHECK(x==0.f);
            }
        });
    }
    CHECK(std::fabs(forget_sum/(children*C::LSTM_HIDDEN_DIM)-1.5)<.1);
    xavier.check();
    for(float probability : {0.f,.3f,1.f}) {
        MutationParams m{probability,.75f}; H::Params q{}; q.mutation=m;
        for(auto* p:{&h,&replay}){p->h.debug().set_params(q);for(int i:targets)p->ctrl[i]={0,NetCommand::initialize,children,seed+i};p->step();}
        int total=0, transitions=0, pairs=0; double adjacent_product=0.; NormalSamples noise;
        for(int i:targets) {
            auto s=h.inspect(i), r=replay.inspect(i); check_newborn(s,r.actor.weight,r.critic.weight);
            bool prev=false; double previous_noise=0.;
            visit_weights(s,[&](const auto& field,int){for(float x:field){bool changed=x!=0.f;
                transitions+=prev!=changed; ++total;
                if(changed){double z=x/m.stddev; noise.add(z);
                    if(prev){adjacent_product+=previous_noise*z; ++pairs;} previous_noise=z;}
                prev=changed;
            }});
        }
        if(probability==0) CHECK(noise.count==0);
        else {
            noise.check(); CHECK(pairs>400 && std::fabs(adjacent_product/pairs)<.20);
            if(probability==1) CHECK(noise.count==total);
            else { CHECK(std::fabs(double(noise.count)/total-probability)<.04);
                // Independent Bernoulli(.3) decisions switch about 42% of adjacent pairs.
                CHECK(transitions>.35*total && transitions<.49*total); }
            auto a=h.inspect(0), b=h.inspect(1);
            CHECK(!std::equal(std::begin(a.actor.weight.Wico),std::end(a.actor.weight.Wico),std::begin(b.actor.weight.Wico)));
        }
    }
    H::Params q{}; q.mutation={1.f,.75f};h.h.debug().set_params(q);
    h.ctrl[0].seed=h.ctrl[7].seed=seed;h.step();auto sibling=h.inspect(0);
    check_newborn(h.inspect(7),sibling.actor.weight,sibling.critic.weight);
    q.mutation.stddev=0; h.h.debug().set_params(q);h.step();
    for(int i:targets)check_newborn(h.inspect(i),AW{},VW{});
}

// Three chunks reuse two communication buffers; the last slot has only two real nets.
void chunk_equivalence() {
    Population streamed(n), whole(n);
    std::array<AttnOutput<C>,n+1> a{},b{};
    a[n].act[0]=b[n].act[0]=-987.f;
    H::Params params{}; params.gamma=.9f;params.lambda=.8f;
    params.actor={0.f,.5f,0.f,1.f}; params.critic={.02f,.5f,0.f,2.f};
    // Tick reservations are process-wide, so the handles intentionally draw different noise.
    params.sampling={999,1e-9f,1e-9f,1.f};
    for(auto* p:{&streamed,&whole}) {p->h.debug().set_params(params);p->initialize_all();p->step();
        for(int i=0;i<n;++i){auto s=p->inspect(i);for(auto& w:s.actor.weight.Wf)w=0.f;
            for(int j=0;j<C::ACT_DIM;++j)s.actor.weight.bf[j]=.3f*(i-3)+.1f*j;
            p->h.debug().write_weights(i,s.actor.weight,s.critic.weight);}}
    auto& h=streamed.h;
    for (int step=1;step<=3*C::A2C_STEPS;++step) {
        for (int i=0;i<n;++i) {
            int k=0; for (auto& x:whole.in[i].observe) x=.01f*(++k+i*4-step);
            k=0; for (auto& x:whole.in[i].inner) x=.03f*(++k+step-i);
            whole.ctrl[i]={i==2 ? 0.f : .2f*(i+1),NetCommand::none};
        }
        streamed.in=whole.in; streamed.ctrl=whole.ctrl;
        h.begin_step();
        auto tail=streamed.submit(2); auto middle=streamed.submit(1);
        streamed.collect(middle,a.data()); auto head=streamed.submit(0);
        streamed.collect(head,a.data()); streamed.collect(tail,a.data()); h.end_step();
        whole.step(b.data());
        CHECK(a[n].act[0]==-987.f && b[n].act[0]==-987.f);
        for (int i=0;i<n;++i) {
            compare(a[i].act,b[i].act,1e-6f);
            for (int j=0;j<C::ACT_DIM;++j){const float expected=std::tanh(.3f*(i-3)+.1f*j);
                CHECK(std::fabs(a[i].act[j]-expected)<1e-6f);}
            auto s=streamed.inspect(i), t=whole.inspect(i);compare(s.window,t.window);
            compare(s.actor.weight,t.actor.weight);compare(s.critic.weight,t.critic.weight,1e-6f);
            compare(s.critic.momentum,t.critic.momentum,1e-6f);
            compare(s.actor.state.h,t.actor.state.h,1e-6f);compare(s.actor.state.c,t.actor.state.c,1e-6f);
            CHECK(s.window.status==NetStatus::ACTIVE && s.window.age==static_cast<unsigned>(step));
            if(i==2)CHECK(s.window.W==0);
        }
    }
}

void ticket_validation() {
    Population p(n); auto& h=p.h;
    must_throw([&]{h.acquire_input(0);},"acquire outside step"); h.begin_step();
    must_throw([&]{h.begin_step();},"nested step");
    for(int id:{-1,3}) must_throw([&]{h.acquire_input(id);},"block outside population");
    auto abandoned=h.acquire_input(0); abandoned.abandon();
    auto first=p.submit(0); must_throw([&]{h.acquire_input(0);},"duplicate block");
    must_throw([&]{h.end_step();},"unread output");
    auto out=h.acquire_output(first); must_throw([&]{h.end_step();},"output lease still borrowed");
    out.release(); must_throw([&]{h.acquire_output(first);},"double collect"); h.end_step();
    h.begin_step(); auto canceled=p.submit(0); h.cancel_step(); h.begin_step();
    must_throw([&]{h.acquire_output(canceled);},"ticket from canceled step"); h.end_step();
}

struct OneLane : C {static constexpr int IO_BUFFERS=1;};
void one_lane_output_lifetime() {
    using R=OneLane; using Handle=AttnLstmHandle<R>;
    Handle::Params params{}; params.sampling={412,1e-9f,1e-9f,1.f};
    Handle h(n,params);
    // Distinguish both outputs from each other and from a skipped kernel's zeros.
    AttnLstmWeights<R> a_weights{}, b_weights{};
    for(float& bias:a_weights.bf)bias=std::atanh(-.5f);
    for(float& bias:b_weights.bf)bias=std::atanh(.75f);
    h.debug().load_active(0,a_weights,{});
    h.debug().load_active(chunk,b_weights,{});
    auto submit=[&](int id){
        auto in=h.acquire_input(id);
        static_assert(!std::is_copy_constructible_v<decltype(in)>);
        CHECK(in.block_id()==id && in.count()==std::min(chunk,n-id*chunk));
        std::fill_n(in.inputs(),in.count(),AttnInput<R>{});
        std::fill_n(in.controls(),in.count(),AttnCtrl<R>{});
        return in.submit();
    };
    auto backpressure=[&]{
        try{h.acquire_input(2);}catch(const NeedCollect&){return;}
        throw std::runtime_error("third outstanding input did not report NeedCollect");
    };
    auto check_a=[](const auto& a){
        CHECK(a.block_id()==0 && a.count()==chunk);
        for(float y:a.data()[0].act) CHECK(std::fabs(y+.5f)<1e-6f);
        for(int i=1;i<chunk;++i)for(float y:a.data()[i].act)CHECK(y==0.f);
    };
    auto check_b=[](const auto& b){
        CHECK(b.block_id()==1 && b.count()==chunk);
        for(float y:b.data()[0].act) CHECK(std::fabs(y-.75f)<1e-6f);
        for(int i=1;i<chunk;++i)for(float y:b.data()[i].act)CHECK(y==0.f);
    };
    // B reuses A's device lane while A's ticket is still unread.
    h.begin_step(); auto ta=submit(0); auto tb=submit(1); backpressure();
    auto a=h.acquire_output(ta); check_a(a); a.release();
    auto b=h.acquire_output(tb); check_b(b); b.release(); h.end_step();

    // B may finish computing, but must not overwrite A's pinned output until release.
    h.begin_step(); auto held=h.acquire_output(submit(0)); check_a(held);
    static_assert(!std::is_copy_constructible_v<decltype(held)>);
    const auto* ptr=held.data(); const auto saved=ptr[0]; submit(1); backpressure();
    CHECK(cudaDeviceSynchronize()==cudaSuccess);
    CHECK(ptr==held.data());
    for(int j=0;j<R::ACT_DIM;++j)CHECK(ptr[0].act[j]==saved.act[j]);
    held.release(); auto other=h.acquire_output(); check_b(other); other.release(); h.end_step();
}

void sparse_steps() {
    Population p(n); p.ctrl[n-1]={0,NetCommand::initialize,n-1,56};
    p.h.begin_step(); p.collect(p.submit(2),p.out.data()); p.h.end_step();
    auto live=p.inspect(n-1); CHECK(live.window.status==NetStatus::ACTIVE && live.window.age==0);
    for(int i=0;i<n-1;++i)CHECK(p.inspect(i).window.status==NetStatus::DEAD);
    for(float y:p.out[n-2].act) CHECK(y==0.f); // implicit DEAD hole inside submitted tail
    p.h.begin_step(); p.h.end_step(); unchanged(live,p.inspect(n-1));
    p.h.begin_step(); p.collect(p.submit(0),p.out.data()); p.h.end_step();
    unchanged(live,p.inspect(n-1));
    p.clear_commands(); p.h.begin_step(); p.collect(p.submit(2),p.out.data()); p.h.end_step();
    CHECK(p.inspect(n-1).window.age==1 && p.inspect(n-2).window.status==NetStatus::DEAD);
}

void debug_roundtrip() {
    H h(n); auto d=h.debug(); constexpr int i=n-1;
    AW aw{};VW vw{};aw.bf[0]=.3f;vw.bc4[0]=.8f;
    d.load_active(i,aw,vw);check_newborn(d.read_snapshot(i),aw,vw);
    AttnWindow w{4,7,2,13,NetStatus::ACTIVE};d.write_window(i,w);compare(w,d.read_window(i));
    AttnLstmCache<C> a{};AttnFcnCache<C> v{}; a.mu[1]=.25f;v.inner[0]=-.5f;
    d.set_actor_cache(i,1,a);d.set_critic_cache(i,1,v);
    a.mu[1]=.75f;v.inner[0]=.875f;d.set_actor_cache(i,2,a);d.set_critic_cache(i,2,v);
    CHECK(d.actor_cache(i,1+C::A2C_STEPS).mu[1]==.25f && d.critic_cache(i,1).inner[0]==-.5f);
    CHECK(d.actor_cache(i,2).mu[1]==.75f && d.critic_cache(i,2+C::A2C_STEPS).inner[0]==.875f);
    CHECK(d.read_window(i-1).status==NetStatus::DEAD);
}

void staged_learning_and_reuse() {
    Population p(n); constexpr int net=n-1, parent=0;
    AW actor{}; VW critic{}; actor.bico[C::LSTM_HIDDEN_DIM]=.5f;
    p.h.debug().load_active(parent,actor,critic);
    H::Params q{};q.actor=q.critic={.03f,.25f,0.f,1.f};q.gamma=q.lambda=0.f;q.sampling={213,.2f,.2f,1.f};p.h.debug().set_params(q);
    p.ctrl[net]={1.f,NetCommand::initialize,parent,43};
    for (int t=0;t<=2*C::A2C_STEPS;++t) {
        p.step(); p.ctrl[net].command=NetCommand::none; const auto s=p.inspect(net);
        CHECK(s.window.age==static_cast<unsigned>(t));CHECK(s.actor.state.c[0]!=0.f);
        if (t<C::A2C_STEPS) compare(s.critic.weight,critic);
        if (t==C::A2C_STEPS) CHECK(std::fabs(s.critic.weight.bc4[0])>0.f);
        if (t<2*C::A2C_STEPS) compare(s.actor.weight,actor);
        else {bool changed=false;for(float w:s.actor.weight.bf){CHECK(std::isfinite(w));changed|=w!=0.f;}CHECK(changed);}
    }
    p.ctrl[net].command=NetCommand::discard;p.step();const auto dead=p.inspect(net);
    CHECK(dead.window.status==NetStatus::DEAD);for(float y:p.out[net].act)CHECK(y==0.f);
    p.ctrl[net].command=NetCommand::none;for(auto& y:p.out[net].act)y=91.f;p.step();
    unchanged(dead,p.inspect(net));for(float y:p.out[net].act)CHECK(y==0.f);
    p.ctrl[net].command=NetCommand::initialize;
    for(int t=0;t<C::A2C_STEPS;++t){p.step();p.ctrl[net].command=NetCommand::none;auto s=p.inspect(net);
        CHECK(s.window.status==NetStatus::ACTIVE && s.window.age==static_cast<unsigned>(t));
        compare(s.actor.weight,actor);compare(s.critic.weight,critic);}
}
// Keep the two benchmark-only paths honest: the isolated backward must actually
// consume a one-step window; a ten-step workload must not update prematurely.
template<int Steps> void resident_window() {
    using R=AttnLstmConfig<4,3,2,2,2,1,2,4,2,2,4,64,3,Steps,1>;
    AttnLstmHandle<R> h(2);
    AttnInput<R> in[2]{}; AttnCtrl<R> ctrl[2]{{1.f,NetCommand::none},{1.f,NetCommand::none}};
    must_throw([&]{h.debug().forward_networks();},"forward before resident upload");
    h.debug().upload_batch(in,ctrl); h.debug().prepare_window(); h.debug().forward_networks();
    for(int i=0;i<2;++i) CHECK(h.debug().read_window(i).status==NetStatus::DEAD);
    // A known zero critic makes positive reward imply a positive bias gradient.
    for(int i=0;i<2;++i) h.debug().load_active(i,{},{});
    h.debug().upload_batch(in,ctrl);
    for(int t=0;t<Steps;++t){h.debug().forward_networks();h.debug().prepare_window();}
    auto before=h.debug().read_snapshot(1); CHECK(before.window.T==Steps && before.window.W==0);
    h.debug().backward_networks({.1f,0.f,0.f,0.f});
    auto after=h.debug().read_snapshot(1); CHECK(after.critic.momentum.bc4[0]>0.f);
    CHECK(after.critic.weight.bc4[0]>before.critic.weight.bc4[0]);
    CHECK(after.actor.momentum.bf[0]!=0.f || after.actor.momentum.bf[1]!=0.f);
    h.debug().load_active(1,{},{}); must_throw([&]{h.debug().forward_networks();},"reuse stale resident batch after reset");
}
#undef CHECK

int run() {
    struct Case { const char* name; void (*run)(); };
    const Case cases[]={
        {"host.invalid_arguments",invalid_arguments},{"host.invalid_initialization",invalid_initialization},
        {"host.selected_xavier",selected_xavier},{"host.copy_snapshot_lifecycle",copy_snapshot_lifecycle},
        {"host.mutation_distribution",mutation_distribution},{"host.chunk_equivalence",chunk_equivalence},
        {"host.ticket_validation",ticket_validation},{"host.one_lane_output_lifetime",one_lane_output_lifetime},
        {"host.sparse_steps",sparse_steps},{"host.debug_roundtrip",debug_roundtrip},
        {"host.staged_learning_and_reuse",staged_learning_and_reuse},
        {"host.resident_window.1",resident_window<1>},{"host.resident_window.10",resident_window<10>}};
    for(const auto& c:cases){
        try { c.run(); test_report::result(true,c.name); }
        catch(const std::exception& e){test_report::result(false,c.name); std::fprintf(stderr,"  %s\n",e.what()); return 1;}
    }
    return 0;
}
} // namespace host_tests

namespace golden {
using namespace agent_gpu;
using D = DefaultConfig;
using Array = std::vector<float>;

// Both generators write little-endian int32 and IEEE binary32, with no padding.
struct Reader {
    std::ifstream f;
    explicit Reader(const char* path) : f(path, std::ios::binary) {
        if (!f) throw std::runtime_error(std::string("cannot open fixture: ") + path);
        const std::uint32_t one = 1;
        if (*reinterpret_cast<const unsigned char*>(&one) != 1) throw std::runtime_error("little-endian host required");
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    }
    void bytes(void* dst, size_t n, const char* label) {
        if (!f.read(static_cast<char*>(dst), n)) throw std::runtime_error(std::string("truncated ") + label);
    }
    std::int32_t integer(const char* label) { std::int32_t i; bytes(&i, sizeof(i), label); return i; }
    Array array(const char* label, int expected) {
        if (integer(label) != expected) throw std::runtime_error(std::string("wrong element count: ") + label);
        Array a(expected); bytes(a.data(), expected*sizeof(float), label);
        if (!std::all_of(a.begin(), a.end(), [](float x){return std::isfinite(x);}))
            throw std::runtime_error(std::string("non-finite fixture: ") + label);
        return a;
    }
};
struct Step { Array obs, inner, mu, value, h, c, score, advantage; };
struct Fixture { Array weights, h0, c0; std::vector<Step> steps; Array grad; };
template<int N> Fixture load(const char* path, bool allow_two) {
    Reader r(path); char magic[4]; r.bytes(magic, 4, "magic");
    if (std::memcmp(magic, N==1 ? "ATLN" : "ATLM", 4) || r.integer("version") != 3)
        throw std::runtime_error("wrong fixture kind or version (need v3)");
    const int dims[] = {D::OBS_N,D::OBS_DIM,D::INNER_DIM,D::ACT_DIM,D::ATTN_EMBED_DIM,D::ATTN_KV_HEADS,D::ATTN_Q_HEADS,
        D::LSTM_HIDDEN_DIM,D::LSTM_QUERY_DIM,D::LSTM_OUTPUT_DIM,D::LSTM_INPUT_DIM,D::CRITIC_HIDDEN_DIM,int(D::NET_SIZE)};
    for (int dim : dims) if (r.integer("dimension") != dim) throw std::runtime_error("fixture dimensions differ from DefaultConfig");
    int n = r.integer("steps");
    if (n!=N && !(N==3 && allow_two && n==2))
        throw std::runtime_error("expected " + std::string(allow_two ? "2 or " : "") + std::to_string(N) + " steps, got " + std::to_string(n));
    Fixture f; f.weights=r.array("weights",D::NET_SIZE); f.h0=r.array("h0",D::LSTM_HIDDEN_DIM); f.c0=r.array("c0",D::LSTM_HIDDEN_DIM);
    for (int t=0;t<n;++t) f.steps.push_back({r.array("observe",D::OBS_N*D::OBS_DIM),r.array("inner",D::INNER_DIM),r.array("mu",D::ACT_DIM),
        r.array("V",1),r.array("h",D::LSTM_HIDDEN_DIM),r.array("c",D::LSTM_HIDDEN_DIM),r.array("score",D::ACT_DIM),r.array("advantage",1)});
    bool zero_row=false, tagged_padding=false, mixed=false, all_masked=false;
    for (const auto& step : f.steps) {
        int valid=0;
        for (int entity=0;entity<D::OBS_N;++entity) {
            const auto row=step.obs.begin()+entity*D::OBS_DIM;
            if (row[D::OBS_DIM-1]!=0.f) { ++valid; continue; }
            if (std::all_of(row,row+D::OBS_DIM,[](float x){return x==0.f;})) zero_row=true;
            else tagged_padding=true;
        }
        mixed |= valid>0 && valid<D::OBS_N;
        all_masked |= valid==0;
    }
    if (!zero_row || !tagged_padding || !mixed || (n>1 && !all_masked))
        throw std::runtime_error("fixture lacks zero-row, final-feature mask, or required mixed/all-masked coverage");
    f.grad=r.array("gradients",D::NET_SIZE);
    if (r.f.peek()!=std::ifstream::traits_type::eof()) throw std::runtime_error("trailing data in fixture");
    return f;
}
inline void cuda_check(cudaError_t err, const char* op) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(err));
}
template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t count) {
        cuda_check(cudaMallocManaged(&p,count*sizeof(T)),"allocate managed buffer");
        std::memset(p,0,count*sizeof(T));
    }
    ~Buffer() {cudaFree(p);} Buffer(const Buffer&)=delete;
    T& operator[](size_t i) {return p[i];}
};

// Visit named arrays, not physical record bytes: actor and critic have independent tail padding.
template<class AW, class VW, class F> void fields(AW& a, VW& v, F fn) {
    fn("Wkv",a.Wkv); fn("Wq",a.Wq); fn("bcat",a.bcat); fn("Wico",a.Wico); fn("bico",a.bico); fn("Wf",a.Wf); fn("bf",a.bf);
    fn("Wc1",v.Wc1); fn("bc1",v.bc1); fn("Wc2",v.Wc2); fn("bc2",v.bc2); fn("Wc3",v.Wc3); fn("bc3",v.bc3); fn("Wc4",v.Wc4); fn("bc4",v.bc4);
}
struct Comparison {
    size_t checked=0, failed=0;
    double max_abs=0;
    void check(const std::string& name, const float* actual, const float* ref, size_t n, double ref_divisor=1) {
        // Compare in device units: the absolute tolerance applies to one forward value or mean gradient.
        constexpr double atol=2e-8, rtol=1e-5;
        for (size_t i=0;i<n;++i) {
            const double x=actual[i], y=ref[i]/ref_divisor, err=std::abs(x-y);
            if (!std::isfinite(x) || !std::isfinite(y) || err>atol+rtol*std::abs(y)) {
                if (failed<12) std::fprintf(stderr,"%s[%zu]: gpu %.9g vs golden %.9g (abs %.3g)\n",name.c_str(),i,x,y,err);
                ++failed;
            }
            max_abs=std::max(max_abs,err); ++checked;
        }
    }
};
template<int N> struct Config : DefaultConfig {
    static constexpr int A2C_STEPS=N, ACTOR_LAG=N==10 ? 1 : DefaultConfig::ACTOR_LAG;
};

template<int N> int replay(const Fixture& f) {
    using C=Config<N>; using L=SharedLayout<C>; using G=GlobalLayout<C>;
    constexpr int S=C::SLOT_LENGTH, B=C::BLOCK_DIM;
    Buffer<ActorRecord<C>> a(S); Buffer<CriticRecord<C>> v(S);
    Buffer<AttnLstmCache<C>> ac(S*N); Buffer<AttnFcnCache<C>> vc(S*N);
    Buffer<AttnInput<C>> in(S); Buffer<AttnOutput<C>> out(S);
    Buffer<AttnWindow> win(S);
    Buffer<float> values(S*(N+1)), adv(S*N);
    NetBatch<C> b{}; b.actor=a.p; b.critic=v.p; b.cache_a=ac.p; b.cache_v=vc.p; b.input=in.p;
    b.output=out.p; b.window=win.p; b.tick_base=0; b.value=values.p; b.advantage=adv.p;
    for (int i=1;i<S;++i) win[i].status=NetStatus::DEAD;
    win[0]={0,C::ACTOR_LAG-1,0,0,NetStatus::ACTIVE};
    auto offset=size_t(0);
    fields(a[0].weight,v[0].weight,[&](const char*,auto& w){
        const size_t n=sizeof(w)/sizeof(float); std::copy_n(f.weights.data()+offset,n,w); offset+=n;
    });
    std::copy(f.h0.begin(),f.h0.end(),a[0].state.h); std::copy(f.c0.begin(),f.c0.end(),a[0].state.c);
    Comparison forward, backward;
    for (int t=0;t<N;++t) {
        const auto& s=f.steps[t]; const auto idx=G::history(0,t);
        std::copy(s.obs.begin(),s.obs.end(),in[0].observe); std::copy(s.inner.begin(),s.inner.end(),in[0].inner);
        win[0].T=win[0].age=t; b.tick_base=std::uint64_t(t)*S*C::ACT_DIM;
        actor_forward_kernel<C><<<1,B,L::actor_forward.total>>>(b,{7,.25f,.25f,1.f}); cuda_check(cudaGetLastError(),"actor forward");
        critic_forward_kernel<C><<<1,B,L::critic_forward.total>>>(b,false); cuda_check(cudaGetLastError(),"critic forward");
        cuda_check(cudaDeviceSynchronize(),"forward sync");
        const std::string prefix="step "+std::to_string(t)+" ";
        forward.check(prefix+"mu",ac[idx].mu,s.mu.data(),s.mu.size()); forward.check(prefix+"V",&values[G::value(0,t)],s.value.data(),1);
        forward.check(prefix+"h",a[0].state.h,s.h.data(),s.h.size()); forward.check(prefix+"c",a[0].state.c,s.c.data(),s.c.size());
        // Freeze only the exogenous backward seeds. Every activation used by BPTT came from the CUDA rollout.
        std::copy(s.score.begin(),s.score.end(),ac[idx].score); adv[idx]=s.advantage[0];
    }
    win[0].T=win[0].age=N;
    const OptimizerParams opt{0,0,0,0};
    actor_backward_kernel<C><<<1,B,L::actor_backward.total>>>(b,opt); cuda_check(cudaGetLastError(),"actor backward");
    critic_backward_kernel<C><<<1,B,L::critic_backward.total>>>(b,opt); cuda_check(cudaGetLastError(),"critic backward");
    cuda_check(cudaDeviceSynchronize(),"backward sync");
    offset=0;
    fields(a[0].momentum,v[0].momentum,[&](const char* name,auto& momentum){
        const size_t n=sizeof(momentum)/sizeof(float);
        // With beta=0, clipping disabled, the updated momentum is the raw gradient divided by N.
        backward.check(name,momentum,f.grad.data()+offset,n,N); offset+=n;
    });
    if (offset!=f.grad.size()) throw std::runtime_error("gradient field coverage mismatch");
    const bool ok=!forward.failed && !backward.failed;
    test_report::result(ok,"golden.replay");
    std::fprintf(ok?stdout:stderr,"  Window: %d steps; Actor lag: %d\n  Forward: %zu/%zu   Max |delta|: %.3g\n  Mean gradients: %zu/%zu   Max |delta|: %.3g\n",C::A2C_STEPS,C::ACTOR_LAG,
        forward.checked-forward.failed,forward.checked,forward.max_abs,backward.checked-backward.failed,backward.checked,backward.max_abs);
    return forward.failed || backward.failed ? 1 : 0;
}
template<int N> int run(const char* path, bool allow_two=false) {
    try {
        auto f=load<N>(path,allow_two);
        if constexpr (N==3) { if (f.steps.size()==2) return replay<2>(f); }
        return replay<N>(f);
    } catch (const std::exception& e) {
        test_report::result(false,"golden.fixture");
        std::fprintf(stderr,"  File: %s\n  Error: %s\n",path,e.what());
        return 1;
    }
}
} // namespace golden

int main(int argc, char** argv) {
    if (argc != 1 && argc != 4) {
        std::fprintf(stderr, "Usage: %s [one-step.bin two-or-three-step.bin ten-step.bin]\n", argv[0]);
        return 2;
    }
    std::puts("AttnLSTM | Integration tests\n\nHost API");
    const int host = host_tests::run();
    std::puts("\nCUDA / NumPy golden fixtures");
    const int single = golden::run<1>(argc == 4 ? argv[1] : "golden_attnlstm_1.bin");
    const int multi = golden::run<3>(argc == 4 ? argv[2] : "golden_attnlstm_3.bin", argc == 4);
    const int ten = golden::run<10>(argc == 4 ? argv[3] : "golden_attnlstm_10.bin");
    const int failed=host+single+multi+ten;
    std::printf("\nSummary (Host API + 3 golden fixtures)\n  Passed: %d\n  Failed: %d\n",4-failed,failed);
    return failed ? 1 : 0;
}

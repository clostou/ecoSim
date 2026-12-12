// Windows consumer of the public ABI only. No import library or CUDA headers.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <attnlstm_api.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {
namespace fs = std::filesystem;
using std::string;
[[noreturn]] void fail(const string& message) { throw std::runtime_error(message); }

// Never search the working directory or PATH for the implementation DLL or its imports.
class Module {
    HMODULE module_ = nullptr;
public:
    Module() {
        std::vector<wchar_t> name(260);
        for (;;) {
            DWORD n = GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size()));
            if (!n) throw std::system_error(GetLastError(), std::system_category(), "GetModuleFileNameW");
            if (n < name.size()) break;
            name.resize(name.size() * 2);
        }
        auto path = fs::path(name.data()).parent_path() / L"attnlstm.dll";
        module_ = LoadLibraryExW(path.c_str(), nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module_) {
            auto error = GetLastError();
            std::wcerr << L"DLL load failed\n  Path: " << path << L"\n  Check the DLL, its dependencies and their architecture.\n";
            throw std::system_error(error, std::system_category(), "LoadLibraryExW");
        }
    }
    Module(const Module&) = delete;
    ~Module() { FreeLibrary(module_); }
    template<class F> F require(const char* name) const {
        auto symbol = GetProcAddress(module_, name);
        if (!symbol) fail(string("Missing required export '") + name + "' in attnlstm.dll");
        return reinterpret_cast<F>(symbol);
    }
};

template<class T> T integer(const string& token, const char* field) {
    T value{};
    auto end = token.data() + token.size();
    auto result = std::from_chars(token.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        fail(string("invalid or out-of-range ") + field + ": " + token);
    return value;
}
uint32_t net_count(const string& s) {
    auto n = integer<uint32_t>(s, "net count");
    if (!n || n > static_cast<uint32_t>(INT32_MAX)) fail("net count must be in [1, INT32_MAX]");
    return n;
}
string field(std::istream& line, const char* name) {
    string s;
    if (!(line >> s)) fail(string("truncated row: missing ") + name);
    return s;
}
float number(std::istream& line, const char* name) {
    auto s = field(line, name);
    float f{};
    const char* end = s.data() + s.size();
    auto r = std::from_chars(s.data(), end, f);
    if (r.ec != std::errc{} || r.ptr != end || !std::isfinite(f))
        fail(string("invalid finite ") + name + ": " + s);
    return f;
}
void end_row(std::istream& line) {
    string extra;
    if (line >> extra) fail("unexpected extra field: " + extra);
}
uint32_t header(std::istream& in) {
    string text;
    if (!std::getline(in, text)) fail("missing input header: ATTNLSTM_INPUT_V1 N");
    std::istringstream line(text);
    if (field(line, "input magic") != "ATTNLSTM_INPUT_V1") fail("expected input header: ATTNLSTM_INPUT_V1 N");
    auto n = net_count(field(line, "net count"));
    end_row(line);
    return n;
}

struct Api {
    Module library;
#define REQUIRE(name) decltype(&attnlstm_##name) name = library.require<decltype(&attnlstm_##name)>("attnlstm_" #name)
    REQUIRE(abi_version); REQUIRE(last_error); REQUIRE(query_info); REQUIRE(default_params);
    REQUIRE(create); REQUIRE(destroy); REQUIRE(begin_step); REQUIRE(acquire_input); REQUIRE(submit_input);
    REQUIRE(abandon_input); REQUIRE(acquire_output); REQUIRE(release_output); REQUIRE(end_step); REQUIRE(cancel_step); REQUIRE(net_stats);
#undef REQUIRE
    attnlstm_info info{};
    void ok(int32_t code, const char* op) const {
        if (code != ATTNLSTM_OK) {
            const char* detail = last_error();
            fail(string(op) + " failed (" + std::to_string(code) + "): " + (detail ? detail : "no diagnostic"));
        }
    }
    static void expect(const char* name, uint32_t actual, uint32_t expected) {
        if (actual != expected) fail(string("ABI mismatch: ") + name + " expected " + std::to_string(expected) + ", DLL reported " + std::to_string(actual));
    }
    Api() {
        expect("abi_version", abi_version(), ATTNLSTM_ABI_VERSION);
        ok(query_info(&info, sizeof(info)), "query_info (ABI/dependency check)");
#define CHECK(name, expected) expect(#name, info.name, expected)
        CHECK(abi_version, ATTNLSTM_ABI_VERSION); CHECK(info_size, sizeof(attnlstm_info));
        CHECK(input_size, sizeof(attnlstm_input)); CHECK(ctrl_size, sizeof(attnlstm_ctrl));
        CHECK(output_size, sizeof(attnlstm_output)); CHECK(optimizer_size, sizeof(attnlstm_optimizer));
        CHECK(params_size, sizeof(attnlstm_params)); CHECK(stats_size, sizeof(attnlstm_stats)); CHECK(ticket_size, sizeof(attnlstm_ticket));
        CHECK(input_lease_size, sizeof(attnlstm_input_lease)); CHECK(output_lease_size, sizeof(attnlstm_output_lease));
        CHECK(obs_n, ATTNLSTM_OBS_N); CHECK(obs_dim, ATTNLSTM_OBS_DIM); CHECK(inner_dim, ATTNLSTM_INNER_DIM); CHECK(act_dim, ATTNLSTM_ACT_DIM);
        CHECK(a2c_steps, 10); CHECK(actor_lag, 2); CHECK(io_buffers, 2);
        if (!info.chunk_size || info.chunk_size > static_cast<uint32_t>(INT32_MAX)) fail("invalid DLL block size");
#undef CHECK
        std::cout << "AttnLSTM runtime\n  ABI: " << info.abi_version << "  Implementation: " << (info.implementation_version >> 16) << '.'
                  << ((info.implementation_version >> 8) & 255u) << '.' << (info.implementation_version & 255u)
                  << "\n  CUDA driver: " << info.cuda_driver_version
                  << "  Runtime: " << info.cuda_runtime_version << "  Devices: " << info.cuda_device_count << '\n';
        if (info.cuda_driver_version <= 0 || info.cuda_runtime_version <= 0 || info.cuda_device_count <= 0)
            fail("CUDA dependency check failed: a usable driver, runtime and device are required");
    }
};

class Session {
    Api& api;
    attnlstm_handle* handle = nullptr;
public:
    Session(Api& a, uint32_t n, uint64_t seed) : api(a) {
        attnlstm_params params{};
        api.ok(api.default_params(&params), "default_params");
        params.seed = seed;
        api.ok(api.create(static_cast<int32_t>(n), &params, &handle), "create");
    }
    Session(const Session&) = delete;
    ~Session() { if (handle) api.destroy(handle); }
    void close() { auto h = handle; handle = nullptr; api.ok(api.destroy(h), "destroy"); }
    attnlstm_stats stats(uint32_t net) {
        attnlstm_stats s{};
        api.ok(api.net_stats(handle, static_cast<int32_t>(net), &s), "net_stats");
        return s;
    }
    // One world tick. The fill callback writes directly into the DLL's input lease;
    // the consume callback reads an output only while its independent lease is held.
    template<class Fill, class Consume>
    attnlstm_stats run_one_step(uint64_t tick, uint32_t n, Fill fill, Consume consume) {
        const auto start = std::chrono::steady_clock::now();
        uint32_t initialized = 0, discarded = 0;
        attnlstm_output first_action{};
        api.ok(api.begin_step(handle), "begin_step");
        // This serial example has at most one ticket outstanding. A world can skip
        // unoccupied blocks, or pipeline two tickets and consume either ready block.
        for (uint32_t first = 0; first < n; first += api.info.chunk_size) {
            const auto block = static_cast<int32_t>(first / api.info.chunk_size);
            const auto count = std::min(api.info.chunk_size, n - first);
            attnlstm_input_lease input{};
            api.ok(api.acquire_input(handle, block, &input), "acquire_input");
            if (input.block_id != block || input.count != count || !input.inputs || !input.controls) fail("invalid input lease");
            for (uint32_t j = 0; j < count; ++j) {
                fill(first + j, input.inputs[j], input.controls[j]);
                initialized += input.controls[j].command == ATTNLSTM_INITIALIZE;
                discarded += input.controls[j].command == ATTNLSTM_DISCARD;
            }
            attnlstm_ticket ticket{};
            api.ok(api.submit_input(handle, input.token, &ticket), "submit_input");
            attnlstm_output_lease output{};
            api.ok(api.acquire_output(handle, ticket, &output), "acquire_output");
            if (output.block_id != block || output.count != count || !output.data) fail("invalid output lease");
            for (uint32_t j = 0; j < count; ++j) {
                const auto& action = output.data[j];
                for (float x : action.act) if (!std::isfinite(x)) fail("nonfinite action from DLL");
                if (first + j == 0) first_action = action;
                consume(first + j, action);
            }
            api.ok(api.release_output(handle, output.token), "release_output");
        }
        api.ok(api.end_step(handle), "end_step");
        const auto s = stats(0);
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "Tick " << tick << "\n  Elapsed: " << elapsed.count() << " ms; actions: " << n
                  << "; first: [" << first_action.act[0] << ", " << first_action.act[1] << "]\n"
                  << "  Commands: initialize=" << initialized << ", discard=" << discarded << ", none=" << n-initialized-discarded
                  << "\n  Net 0 updates: critic=" << s.critic_updates << ", actor=" << s.actor_updates << '\n';
        return s;
    }
};
struct Batch {
    std::vector<attnlstm_input> in;
    std::vector<attnlstm_ctrl> ctrl;
    explicit Batch(uint32_t n) : in(n), ctrl(n) {}
};
void random_mode(Api& api, uint32_t n, uint64_t seed) {
    Session session(api, n, seed);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> feature(-1.0f, 1.0f), reward(0.125f, 1.0f);
    const uint32_t limit = 1 + api.info.a2c_steps * api.info.actor_lag;
    for (uint32_t tick = 0; tick < limit; ++tick) {
        const auto progress = session.run_one_step(tick, n,
            [&](uint32_t, attnlstm_input& in, attnlstm_ctrl& ctrl) {
                for (float& x : in.observe) x = feature(rng);
                for (float& x : in.inner) x = feature(rng);
                ctrl.reward = tick ? reward(rng) : 0.f;
                ctrl.command = tick ? ATTNLSTM_NONE : ATTNLSTM_INITIALIZE;
                ctrl.net_index = -1;
                ctrl.seed = rng();
            }, [](uint32_t, const attnlstm_output&) {});
        if (progress.status != ATTNLSTM_ACTIVE || progress.actor_updates > 1) fail("unexpected random net state");
        if (!progress.actor_updates) continue;
        // All networks were born together and received identical update schedules.
        for (uint32_t i = 1; i < n; ++i) {
            auto s = session.stats(i);
            if (s.status != ATTNLSTM_ACTIVE || s.actor_updates != 1) fail("expected first Actor update at net " + std::to_string(i));
        }
        session.close();
        return;
    }
    fail("no Actor update after " + std::to_string(limit) + " ticks");
}

void parse_row(const string& text, uint64_t step, Batch& b, std::vector<bool>& seen) {
    std::istringstream line(text);
    if (integer<uint64_t>(field(line, "step"), "step") != step) fail("expected step " + std::to_string(step));
    auto net = integer<uint32_t>(field(line, "net"), "net");
    if (net >= seen.size()) fail("net out of range");
    if (seen[net]) fail("duplicate net " + std::to_string(net));
    seen[net] = true;
    auto& c = b.ctrl[net];
    auto cmd = field(line, "ctrl");
    if (cmd == "none") c.command = ATTNLSTM_NONE;
    else if (cmd == "initialize") c.command = ATTNLSTM_INITIALIZE;
    else if (cmd == "discard") c.command = ATTNLSTM_DISCARD;
    else fail("unknown ctrl: " + cmd);
    c.reward = number(line, "reward");
    c.net_index = integer<int32_t>(field(line, "parent"), "parent");
    if (c.net_index < -1 || (c.net_index >= 0 && static_cast<size_t>(c.net_index) >= seen.size())) fail("parent out of range");
    c.seed = integer<uint64_t>(field(line, "seed"), "seed");
    for (float& x : b.in[net].observe) x = number(line, "observe");
    for (float& x : b.in[net].inner) x = number(line, "inner");
    end_row(line);
}
void file_mode(Api& api, const fs::path& input, const fs::path& output, uint32_t requested_n, uint64_t seed) {
    if (fs::exists(output) && fs::equivalent(input, output)) fail("input and output must be different files");
    std::ifstream in(input);
    if (!in) fail("cannot open input");
    auto n = header(in);
    if (requested_n && requested_n != n) fail("--nets does not match input header");
    Session session(api, n, seed);
    Batch b(n);
    std::ofstream out(output);
    if (!out) fail("cannot open output");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "ATTNLSTM_ACTIONS_V1 " << n << '\n' << std::setprecision(std::numeric_limits<float>::max_digits10);
    string text;
    uint64_t step = 0, line_number = 1;
    while (std::getline(in, text)) {
        std::vector<bool> seen(n, false);
        for (uint32_t i = 0; i < n; ++i) {
            ++line_number;
            if (i && !std::getline(in, text)) fail("truncated step " + std::to_string(step) + ": missing net row");
            try { parse_row(text, step, b, seen); }
            catch (const std::exception& e) { fail("input line " + std::to_string(line_number) + ": " + e.what()); }
        }
        session.run_one_step(step, n,
            [&](uint32_t i, attnlstm_input& input_row, attnlstm_ctrl& control) {
                input_row = b.in[i]; control = b.ctrl[i];
            }, [&](uint32_t i, const attnlstm_output& action) {
                out << step << ' ' << i;
                for (float x : action.act) out << ' ' << x;
                out << '\n';
            });
        ++step;
    }
    if (in.bad()) fail("error reading input");
    if (!step) fail("input contains no complete tick");
    out.close();
    session.close();
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    try {
        const char* usage = "Usage: attnlstm_example [--file INPUT OUTPUT] [--nets N] [--seed S]";
        uint32_t requested_n = 0;  // unset: use the file header, or one random net
        uint64_t seed = 42;
        bool have_seed = false, have_file = false;
        fs::path input, output;
        for (int i = 1; i < argc; ++i) {
            std::wstring opt = argv[i];
            if (opt == L"--file" && !have_file && i + 2 < argc) {
                input = argv[++i]; output = argv[++i]; have_file = true;
            } else if (opt == L"--nets" && !requested_n && i + 1 < argc) {
                requested_n = net_count(fs::path(argv[++i]).u8string());
            } else if (opt == L"--seed" && !have_seed && i + 1 < argc) {
                seed = integer<uint64_t>(fs::path(argv[++i]).u8string(), "seed"); have_seed = true;
            } else fail(usage);
        }
        Api api;
        std::cout << "\nRun\n  Mode: " << (have_file ? "file" : "random") << "\n  Seed: " << seed << '\n';
        if(have_file) std::cout << "  Input: " << input.u8string() << "\n  Output: " << output.u8string() << '\n';
        else std::cout << "  Networks: " << (requested_n ? requested_n : 1) << '\n';
        std::cout << '\n';
        if (have_file) file_mode(api, input, output, requested_n, seed);
        else random_mode(api, requested_n ? requested_n : 1, seed);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "attnlstm_example: " << e.what() << '\n';
        return 1;
    }
}

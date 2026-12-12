/**
 * @file logger.hpp
 * @brief ecoSim 公共单头文件日志模块（C++17，兼容 MSVC / GCC / Clang 及 CUDA .cu 主机端代码）
 *
 * 主要特性：
 *   1. 环境变量控制与默认等级：运行期默认日志等级为 `Level::Info`；构造时自动读取环境变量
 *      `ECOSIM_LOG_LEVEL`（TRACE/DEBUG/INFO/WARN/ERROR/FATAL/OFF 或 0..6）覆盖默认等级，以及可选的
 *      `ECOSIM_LOG_FILE`（非空时自动以追加模式重定向至指定文件）。
 *   2. 编译期与运行期双层过滤：支持通过 `ECOSIM_LOG_ACTIVE_LEVEL` 在编译期零开销剔除低等级日志，
 *      运行期通过 `std::atomic<Level>` 无锁快速短路（未命中时不求值格式化参数）。
 *   3. 按等级裁剪位置前缀：`[文件名:行号]` 仅在 `TRACE` 与 `DEBUG` 等级输出；`INFO` 及以上等级仅保留
 *      `时间 [等级] [线程] [模块]` 前缀，兼顾调试定位与常规运行日志整洁度。
 *   4. 并发安全与行缓冲：前端采用 `thread_local` 栈/静态缓冲无锁拼装完整单行（含秒级时间戳缓存，
 *      常规长度零堆分配）；后端互斥锁内仅做整行连续字节写入，提供逐行刷盘（`FlushPolicy::EveryLine`，
 *      修正 Windows UCRT `_IOLBF` 退化为全缓冲的问题）与批行缓冲（`FlushPolicy::BufferedLines`）两种策略。
 *   5. 输出重定向：支持线程安全地重定向至 `stderr`（默认）、`stdout`、文件、`std::ostream` 或 C 回调函数
 *      （可用于自定义界面终端或跨 DLL 边界汇聚日志）。
 *
 * 推荐用法（多模块协作优先使用显式模块宏 `ECOSIM_MOD_LOG_*`，彻底避免跨头文件宏重定义冲突）：
 * @code
 *   #include "logger.hpp"
 *
 *   namespace ecosim::agent {
 *   inline constexpr const char* kLogMod = "Agent";
 *
 *   void init(unsigned count) {
 *       ECOSIM_MOD_LOG_INFO(kLogMod, "Initialized %u entities", count);
 *       ECOSIM_MOD_LOG_DEBUG(kLogMod, "Detailed trace with file:line");
 *   }
 *   } // namespace ecosim::agent
 * @endcode
 *
 * @note GPU `__device__` 算子内部不直接调用本模块；建议采用 workspace 状态位/错误码标记，
 *       在主机端同步或回收结果时通过 `ECOSIM_MOD_LOG_WARN` / `ECOSIM_MOD_LOG_ERROR` 统一记录。
 */

#pragma once

#ifndef ECOSIM_LOGGER_HPP_
#define ECOSIM_LOGGER_HPP_

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <share.h>
#endif

#if defined(_MSC_VER) && (_MSC_VER >= 1900)
#include <sal.h>
#define ECOSIM_LOG_PRINTF_FMT _Printf_format_string_
#define ECOSIM_LOG_PRINTF_ATTR(fmt_idx, arg_idx)
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#define ECOSIM_LOG_PRINTF_FMT
#define ECOSIM_LOG_PRINTF_ATTR(fmt_idx, arg_idx) \
    __attribute__((format(printf, fmt_idx, arg_idx)))
#else
#define ECOSIM_LOG_PRINTF_FMT
#define ECOSIM_LOG_PRINTF_ATTR(fmt_idx, arg_idx)
#endif

// ---- 编译期日志等级阈值（0=Trace .. 6=Off，默认保留全部等级交由运行期过滤） ----
#ifndef ECOSIM_LOG_ACTIVE_LEVEL
#define ECOSIM_LOG_ACTIVE_LEVEL 0
#endif

// ---- 当前编译单元默认模块名 ----
#ifndef ECOSIM_LOG_MODULE
#define ECOSIM_LOG_MODULE "ecoSim"
#endif

namespace ecosim {
namespace log {

/**
 * @brief 日志等级枚举（数值越大优先级越高）。
 */
enum class Level : int {
    Trace = 0,
    Debug = 1,
    Info  = 2,
    Warn  = 3,
    Error = 4,
    Fatal = 5,
    Off   = 6
};

/**
 * @brief 应用层行缓冲刷盘策略。
 */
enum class FlushPolicy : int {
    EveryLine     = 0, ///< 严格行缓冲：每写入完整一行立即触发底层 flush（默认，实时可见、崩溃不丢行）
    BufferedLines = 1  ///< 批行缓冲：仅按完整 '\n' 行攒入内存缓冲，满容量/达高优先级阈值/析构时统一刷盘
};

/**
 * @brief 自定义或跨 DLL 汇聚使用的平坦字节流回调签名。
 * @param user_data 用户上下文指针（调用方管理生命周期）
 * @param level     当前日志行的等级
 * @param line      以 '\n' 结尾的完整日志行首地址（不一定以 '\0' 结尾）
 * @param length    日志行字节长度
 */
using SinkCallback = void (*)(void* user_data,
                              Level level,
                              const char* line,
                              std::size_t length) noexcept;

namespace detail {

/// 单行内联 TLS 缓冲容量（常规日志在此容量内零堆分配）。
inline constexpr std::size_t kInlineLineBytes = 1024;
/// 单行最大允许字节数上限（防止异常格式参数引发无限扩容，超出时安全截断）。
inline constexpr std::size_t kMaxLineBytes = 64 * 1024;
/// 批行缓冲默认容量（16 KB）。
inline constexpr std::size_t kDefaultBatchBufferBytes = 16 * 1024;

/**
 * @brief 编译期提取源文件路径的文件名部分（剥离 '/' 与 '\\' 目录前缀，避免泄露本地绝对路径）。
 */
constexpr const char* file_basename(const char* path) noexcept {
    if (!path) {
        return "?";
    }
    const char* base = path;
    for (const char* p = path; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') {
            base = p + 1;
        }
    }
    return base;
}

/**
 * @brief 返回固定 5 字符宽度的等级标签。
 */
constexpr const char* level_tag(Level lvl) noexcept {
    switch (lvl) {
    case Level::Trace: return "TRACE";
    case Level::Debug: return "DEBUG";
    case Level::Info:  return "INFO ";
    case Level::Warn:  return "WARN ";
    case Level::Error: return "ERROR";
    case Level::Fatal: return "FATAL";
    default:           return "OFF  ";
    }
}

inline char ascii_tolower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

inline bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (ascii_tolower(a[i]) != ascii_tolower(b[i])) {
            return false;
        }
    }
    return true;
}

/**
 * @brief 线程安全地读取环境变量副本（规避 MSVC `std::getenv` C4996 警告与并发竞争）。
 */
inline bool read_env_var(const char* name, std::string& out) noexcept {
    out.clear();
    if (!name || name[0] == '\0') {
        return false;
    }
#if defined(_MSC_VER)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) {
        return false;
    }
    struct FreeGuard {
        char* p;
        ~FreeGuard() { std::free(p); }
    } guard{buf};
    try {
        out.assign(buf, (len > 0 && buf[len - 1] == '\0') ? (len - 1) : std::strlen(buf));
        return true;
    } catch (...) {
        return false;
    }
#else
    const char* val = std::getenv(name);
    if (!val) {
        return false;
    }
    try {
        out.assign(val);
        return true;
    } catch (...) {
        return false;
    }
#endif
}

/**
 * @brief 跨平台线程安全本地时间转换。
 */
inline bool localtime_safe(std::time_t sec, std::tm& out_tm) noexcept {
#if defined(_WIN32)
    return ::localtime_s(&out_tm, &sec) == 0;
#else
    return ::localtime_r(&sec, &out_tm) != nullptr;
#endif
}

/**
 * @brief 线程本地无锁格式化缓存。
 * @note 保持平凡析构（trivially destructible），避免进程退出阶段静态对象析构打日志时触发 TLS 生命周期悬垂。
 */
struct TlsScratch {
    std::time_t cached_sec;
    char time_prefix[20];
    std::uint32_t thread_seq;
    char line_buf[kInlineLineBytes];
};

inline std::uint32_t next_thread_seq() noexcept {
    static std::atomic<std::uint32_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

inline TlsScratch& tls_scratch() noexcept {
    thread_local TlsScratch tls{
        static_cast<std::time_t>(-1),
        "1970-01-01 00:00:00",
        0,
        {}
    };
    if (tls.thread_seq == 0) {
        tls.thread_seq = next_thread_seq();
    }
    return tls;
}

/**
 * @brief 规范化行尾：去除末尾多余的 '\r' / '\n' 并补齐单个 '\n'。
 * @return 含末尾 '\n' 的最终字节数。
 */
inline std::size_t finalize_newline(char* buf, std::size_t len, std::size_t capacity) noexcept {
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
        --len;
    }
    if (len + 1 > capacity) {
        len = capacity - 1;
    }
    buf[len] = '\n';
    return len + 1;
}

} // namespace detail

/**
 * @brief 解析字符串形式的日志等级（大小写不敏感，支持名称与数字 0..6）。
 * @param[in]  text 待解析文本
 * @param[out] out  解析成功时写入对应等级
 * @return 解析成功返回 true，否则返回 false 且不修改 @p out。
 */
inline bool parse_level(std::string_view text, Level& out) noexcept {
    const std::string_view s = detail::trim_ascii(text);
    if (s.empty()) {
        return false;
    }
    if (detail::iequals_ascii(s, "trace") || s == "0") {
        out = Level::Trace;
        return true;
    }
    if (detail::iequals_ascii(s, "debug") || s == "1") {
        out = Level::Debug;
        return true;
    }
    if (detail::iequals_ascii(s, "info") || s == "2") {
        out = Level::Info;
        return true;
    }
    if (detail::iequals_ascii(s, "warn") || detail::iequals_ascii(s, "warning") || s == "3") {
        out = Level::Warn;
        return true;
    }
    if (detail::iequals_ascii(s, "error") || detail::iequals_ascii(s, "err") || s == "4") {
        out = Level::Error;
        return true;
    }
    if (detail::iequals_ascii(s, "fatal") || detail::iequals_ascii(s, "critical") || s == "5") {
        out = Level::Fatal;
        return true;
    }
    if (detail::iequals_ascii(s, "off") || detail::iequals_ascii(s, "none") ||
        detail::iequals_ascii(s, "silent") || s == "6") {
        out = Level::Off;
        return true;
    }
    return false;
}

/**
 * @brief 全局统一日志管理器（C++17 inline Meyers 单例）。
 *
 * @details
 * - 在同一可执行镜像（含静态库 `.lib`/`.a`、头文件模块及 `.cu` 主机代码）内，链接器通过 COMDAT
 *   自动合并 `Logger::instance()` 为进程唯一实例。
 * - 若存在跨动态库（DLL）共享同一日志流的需求，可在 DLL 初始化时调用
 *   `Logger::instance().redirect_to_callback(&Logger::forward_sink_callback, host_logger_ptr)`。
 */
class Logger {
public:
    /// 未设置 `ECOSIM_LOG_LEVEL` 环境变量时的运行期默认日志等级（INFO）。
    static constexpr Level kDefaultLevel = Level::Info;
    /// 环境变量名：初始日志等级（例如 `ECOSIM_LOG_LEVEL=DEBUG`）。
    static constexpr const char* kEnvLogLevel = "ECOSIM_LOG_LEVEL";
    /// 环境变量名：初始重定向文件路径（例如 `ECOSIM_LOG_FILE=logs/ecosim.log`）。
    static constexpr const char* kEnvLogFile  = "ECOSIM_LOG_FILE";

    /**
     * @brief 获取全局唯一日志单例。
     */
    static Logger& instance() noexcept {
        static Logger inst;
        return inst;
    }

    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;
    Logger(Logger&&) = delete;
    Logger& operator=(Logger&&) = delete;

    // ---- 等级控制 ----

    /**
     * @brief 动态设置运行期最低输出等级（无锁原子更新）。
     */
    void set_level(Level lvl) noexcept {
        level_.store(lvl, std::memory_order_relaxed);
    }

    /**
     * @brief 获取当前运行期最低输出等级。
     */
    Level level() const noexcept {
        return level_.load(std::memory_order_relaxed);
    }

    /**
     * @brief 快速判定给定等级是否需要输出（供宏短路调用）。
     */
    bool should_log(Level lvl) const noexcept {
        const Level cur = level_.load(std::memory_order_relaxed);
        return lvl != Level::Off && static_cast<int>(lvl) >= static_cast<int>(cur);
    }

    /**
     * @brief 重新从环境变量 `ECOSIM_LOG_LEVEL` 与 `ECOSIM_LOG_FILE` 加载配置。
     * @note 若环境变量未设置，对应项保持当前配置不变（首次构造时默认 `Level::Info` 与 `stderr`）。
     */
    void reload_env() noexcept {
        std::string val;
        if (detail::read_env_var(kEnvLogLevel, val)) {
            Level parsed = Level::Info;
            if (parse_level(val, parsed)) {
                set_level(parsed);
            }
        }
        if (detail::read_env_var(kEnvLogFile, val)) {
            const std::string_view trimmed = detail::trim_ascii(val);
            if (!trimmed.empty()) {
                try {
                    const std::string path(trimmed);
                    (void)redirect_to_file(path.c_str(), true);
                } catch (...) {
                }
            }
        }
    }

    // ---- 行缓冲策略控制 ----

    /**
     * @brief 设置应用层行缓冲与刷盘策略。
     * @param policy          `EveryLine`（逐行立即刷盘）或 `BufferedLines`（按完整行批量缓冲）
     * @param buffer_capacity `BufferedLines` 模式下的字节容量（最小自动对齐至 1024 字节）
     */
    void set_flush_policy(FlushPolicy policy,
                          std::size_t buffer_capacity = detail::kDefaultBatchBufferBytes) noexcept {
        if (destroyed_flag().load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        flush_locked();
        flush_policy_ = policy;
        if (policy == FlushPolicy::BufferedLines) {
            const std::size_t cap = (buffer_capacity < detail::kInlineLineBytes)
                                        ? detail::kInlineLineBytes
                                        : buffer_capacity;
            try {
                batch_buf_.reserve(cap);
                batch_capacity_ = cap;
            } catch (...) {
                flush_policy_ = FlushPolicy::EveryLine;
                batch_capacity_ = 0;
            }
        }
    }

    /**
     * @brief 获取当前行缓冲刷盘策略。
     */
    FlushPolicy flush_policy() const noexcept {
        if (destroyed_flag().load(std::memory_order_acquire)) {
            return FlushPolicy::EveryLine;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        return flush_policy_;
    }

    /**
     * @brief 设置在 `BufferedLines` 模式下触发立即刷盘的等级阈值（默认为 `Level::Warn`）。
     */
    void set_auto_flush_level(Level lvl) noexcept {
        auto_flush_level_.store(lvl, std::memory_order_relaxed);
    }

    /**
     * @brief 立即将所有已缓冲的完整日志行刷入底层输出目标。
     */
    void flush() noexcept {
        if (destroyed_flag().load(std::memory_order_acquire)) {
            std::fflush(stderr);
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        flush_locked();
    }

    // ---- 输出重定向 ----

    /**
     * @brief 重定向输出至标准错误流 `stderr`（默认目标）。
     */
    void redirect_to_stderr() noexcept {
        if (destroyed_flag().load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        reset_sink_locked();
        sink_kind_ = SinkKind::File;
        file_sink_ = stderr;
    }

    /**
     * @brief 重定向输出至标准输出流 `stdout`。
     */
    void redirect_to_stdout() noexcept {
        if (destroyed_flag().load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        reset_sink_locked();
        sink_kind_ = SinkKind::File;
        file_sink_ = stdout;
    }

    /**
     * @brief 重定向输出至指定文件路径（由 `Logger` 托管文件句柄生命周期）。
     * @param file_path 目标文件路径（UTF-8 / 本地窄字符路径）
     * @param append    为 true 时追加写入，为 false 时截断重写
     * @return 打开成功并完成切换返回 true；失败时保持原输出目标不变并返回 false。
     */
    bool redirect_to_file(const char* file_path, bool append = true) noexcept {
        if (!file_path || file_path[0] == '\0' ||
            destroyed_flag().load(std::memory_order_acquire)) {
            return false;
        }
        const char* mode = append ? "ab" : "wb";
        std::lock_guard<std::mutex> lock(mutex_);

        std::FILE* fp = open_file_handle(file_path, mode);
        if (!fp && owns_file_ && file_sink_) {
            // Windows _SH_DENYWR 下重开同一正在使用的日志文件时，需先释放旧句柄再重试
            const std::string prev_path = owned_file_path_;
            reset_sink_locked();
            fp = open_file_handle(file_path, mode);
            if (!fp) {
                // 目标路径确实无法打开：尝试恢复原日志文件（追加模式），否则安全退回 stderr
                std::FILE* restored =
                    prev_path.empty() ? nullptr : open_file_handle(prev_path.c_str(), "ab");
                if (restored) {
                    sink_kind_ = SinkKind::File;
                    file_sink_ = restored;
                    owns_file_ = true;
                    owned_file_path_ = prev_path;
                } else {
                    sink_kind_ = SinkKind::File;
                    file_sink_ = stderr;
                }
                return false;
            }
        }
        if (!fp) {
            return false;
        }

        reset_sink_locked();
        sink_kind_ = SinkKind::File;
        file_sink_ = fp;
        owns_file_ = true;
        try {
            owned_file_path_.assign(file_path);
        } catch (...) {
            owned_file_path_.clear();
        }
        return true;
    }

    /**
     * @brief 重定向输出至外部 `std::ostream`（例如单元测试中的 `std::ostringstream`）。
     * @warning 调用方拥有 @p os 的所有权，须确保其在日志输出期间有效，或在销毁前切回 `redirect_to_stderr()`。
     */
    void redirect_to_stream(std::ostream& os) noexcept {
        if (destroyed_flag().load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        reset_sink_locked();
        sink_kind_ = SinkKind::Stream;
        stream_sink_ = &os;
    }

    /**
     * @brief 重定向输出至自定义 C 风格回调函数。
     * @param cb        回调函数指针；传入 `nullptr` 时退回默认的 `stderr`
     * @param user_data 透传给回调的用户上下文指针（调用方管理生命周期）
     */
    void redirect_to_callback(SinkCallback cb, void* user_data = nullptr) noexcept {
        if (destroyed_flag().load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        reset_sink_locked();
        if (!cb) {
            sink_kind_ = SinkKind::File;
            file_sink_ = stderr;
            return;
        }
        sink_kind_ = SinkKind::Callback;
        callback_sink_ = cb;
        callback_user_data_ = user_data;
    }

    /**
     * @brief 供跨 DLL 边界转发日志的内置静态回调适配器。
     * @details 在子 DLL 中调用：
     * `Logger::instance().redirect_to_callback(&Logger::forward_sink_callback, host_logger_ptr);`
     * 即可将 DLL 内已格式化好的日志行零堆拷贝地写入宿主进程的 `Logger` 行缓冲器。
     */
    static void forward_sink_callback(void* target_logger,
                                      Level level,
                                      const char* line,
                                      std::size_t length) noexcept {
        if (!target_logger || !line || length == 0) {
            return;
        }
        static_cast<Logger*>(target_logger)->emit_formatted_line(level, line, length);
    }

    // ---- 核心日志写入接口 ----

    /**
     * @brief 按 `printf` 风格格式化并输出单行日志（自动附带时间戳、等级、线程、模块、文件与行号前缀）。
     */
    ECOSIM_LOG_PRINTF_ATTR(6, 7)
    void logf(Level lvl,
              const char* module,
              const char* file,
              int line,
              ECOSIM_LOG_PRINTF_FMT const char* fmt,
              ...) noexcept {
        if (!should_log(lvl)) {
            return;
        }
        std::va_list args;
        va_start(args, fmt);
        vlogf(lvl, module, file, line, fmt, args);
        va_end(args);
    }

    /**
     * @brief `va_list` 版本的 `printf` 格式化日志输出。
     */
    void vlogf(Level lvl,
               const char* module,
               const char* file,
               int line,
               const char* fmt,
               std::va_list args) noexcept {
        if (!should_log(lvl)) {
            return;
        }
        if (!fmt) {
            fmt = "(null)";
        }

        detail::TlsScratch& tls = detail::tls_scratch();
        const std::size_t prefix_len =
            format_prefix(tls, tls.line_buf, sizeof(tls.line_buf), lvl, module, file, line);

        // 预留至少 2 字节用于末尾 '\n' 与 '\0'
        const std::size_t inline_avail =
            (prefix_len + 2 <= sizeof(tls.line_buf)) ? (sizeof(tls.line_buf) - prefix_len - 1) : 0;

        std::va_list args_copy;
        va_copy(args_copy, args);
        const int written = std::vsnprintf(tls.line_buf + prefix_len, inline_avail, fmt, args);

        if (written < 0) {
            va_end(args_copy);
            static constexpr char kFmtErr[] = "[format error]";
            const std::size_t copy_n =
                (prefix_len + sizeof(kFmtErr) < sizeof(tls.line_buf))
                    ? (sizeof(kFmtErr) - 1)
                    : 0;
            if (copy_n > 0) {
                std::memcpy(tls.line_buf + prefix_len, kFmtErr, copy_n);
            }
            const std::size_t total =
                detail::finalize_newline(tls.line_buf, prefix_len + copy_n, sizeof(tls.line_buf));
            emit_formatted_line(lvl, tls.line_buf, total);
            return;
        }

        if (static_cast<std::size_t>(written) < inline_avail) {
            va_end(args_copy);
            const std::size_t total = detail::finalize_newline(
                tls.line_buf, prefix_len + static_cast<std::size_t>(written), sizeof(tls.line_buf));
            emit_formatted_line(lvl, tls.line_buf, total);
            return;
        }

        // 超出 TLS 内联缓冲容量：按需分配受限堆缓冲重新格式化（上限 kMaxLineBytes）
        const std::size_t needed_payload = static_cast<std::size_t>(written);
        std::size_t alloc_size = prefix_len + needed_payload + 2;
        bool truncated = false;
        if (alloc_size > detail::kMaxLineBytes) {
            alloc_size = detail::kMaxLineBytes;
            truncated = true;
        }

        try {
            std::unique_ptr<char[]> dyn_buf(new char[alloc_size]);
            std::memcpy(dyn_buf.get(), tls.line_buf, prefix_len);
            const std::size_t dyn_avail = alloc_size - prefix_len - 1;
            const int n2 = std::vsnprintf(dyn_buf.get() + prefix_len, dyn_avail, fmt, args_copy);
            va_end(args_copy);

            std::size_t used = prefix_len;
            if (n2 > 0) {
                const std::size_t payload_written =
                    (static_cast<std::size_t>(n2) < dyn_avail)
                        ? static_cast<std::size_t>(n2)
                        : (dyn_avail > 0 ? dyn_avail - 1 : 0);
                used += payload_written;
            }
            if (truncated) {
                static constexpr char kTruncSuffix[] = " ...[truncated]";
                constexpr std::size_t kSuffixLen = sizeof(kTruncSuffix) - 1;
                if (alloc_size > kSuffixLen + 2) {
                    if (used > alloc_size - kSuffixLen - 1) {
                        used = alloc_size - kSuffixLen - 1;
                    }
                    std::memcpy(dyn_buf.get() + used, kTruncSuffix, kSuffixLen);
                    used += kSuffixLen;
                }
            }
            const std::size_t total = detail::finalize_newline(dyn_buf.get(), used, alloc_size);
            emit_formatted_line(lvl, dyn_buf.get(), total);
        } catch (...) {
            va_end(args_copy);
            // 极端内存不足时回退发送内联截断缓冲，保证绝不抛出异常或丢弃告警
            const std::size_t fallback_used =
                (inline_avail > 0) ? (prefix_len + inline_avail - 1) : prefix_len;
            const std::size_t total =
                detail::finalize_newline(tls.line_buf, fallback_used, sizeof(tls.line_buf));
            emit_formatted_line(lvl, tls.line_buf, total);
        }
    }

    /**
     * @brief 直接输出未经 `printf` 解析的纯文本消息（规避动态字符串中含有 '%' 时的格式串风险）。
     */
    void log_text(Level lvl,
                  const char* module,
                  const char* file,
                  int line,
                  std::string_view message) noexcept {
        if (!should_log(lvl)) {
            return;
        }
        detail::TlsScratch& tls = detail::tls_scratch();
        const std::size_t prefix_len =
            format_prefix(tls, tls.line_buf, sizeof(tls.line_buf), lvl, module, file, line);

        if (prefix_len + message.size() + 1 <= sizeof(tls.line_buf)) {
            if (!message.empty()) {
                std::memcpy(tls.line_buf + prefix_len, message.data(), message.size());
            }
            const std::size_t total = detail::finalize_newline(
                tls.line_buf, prefix_len + message.size(), sizeof(tls.line_buf));
            emit_formatted_line(lvl, tls.line_buf, total);
            return;
        }

        std::size_t alloc_size = prefix_len + message.size() + 1;
        if (alloc_size > detail::kMaxLineBytes) {
            alloc_size = detail::kMaxLineBytes;
        }
        try {
            std::unique_ptr<char[]> dyn_buf(new char[alloc_size]);
            std::memcpy(dyn_buf.get(), tls.line_buf, prefix_len);
            const std::size_t copy_len =
                (message.size() <= alloc_size - prefix_len - 1)
                    ? message.size()
                    : (alloc_size - prefix_len - 1);
            if (copy_len > 0) {
                std::memcpy(dyn_buf.get() + prefix_len, message.data(), copy_len);
            }
            const std::size_t total =
                detail::finalize_newline(dyn_buf.get(), prefix_len + copy_len, alloc_size);
            emit_formatted_line(lvl, dyn_buf.get(), total);
        } catch (...) {
            const std::size_t copy_len =
                (sizeof(tls.line_buf) > prefix_len + 1) ? (sizeof(tls.line_buf) - prefix_len - 1) : 0;
            if (copy_len > 0) {
                std::memcpy(tls.line_buf + prefix_len, message.data(), copy_len);
            }
            const std::size_t total =
                detail::finalize_newline(tls.line_buf, prefix_len + copy_len, sizeof(tls.line_buf));
            emit_formatted_line(lvl, tls.line_buf, total);
        }
    }

private:
    enum class SinkKind : int {
        File     = 0,
        Stream   = 1,
        Callback = 2
    };

    Logger() noexcept
        : level_(kDefaultLevel),
          auto_flush_level_(Level::Warn),
          flush_policy_(FlushPolicy::EveryLine),
          batch_capacity_(0),
          sink_kind_(SinkKind::File),
          file_sink_(stderr),
          owns_file_(false),
          stream_sink_(nullptr),
          callback_sink_(nullptr),
          callback_user_data_(nullptr) {
        reload_env();
    }

    ~Logger() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        reset_sink_locked();
        file_sink_ = stderr;
        sink_kind_ = SinkKind::File;
        destroyed_flag().store(true, std::memory_order_release);
    }

    /// 平凡静态标记，防止其他全局静态对象在 `~Logger()` 之后打日志时访问已析构的 `mutex_`。
    static std::atomic<bool>& destroyed_flag() noexcept {
        static std::atomic<bool> flag{false};
        return flag;
    }

    /**
     * @brief 在线程本地缓冲区无锁生成标准前缀：
     * - `TRACE` / `DEBUG`：`YYYY-MM-DD HH:MM:SS.mmm [LEVEL] [T:0001] [Module] [file.cpp:123] `
     * - `INFO` 及以上等级：`YYYY-MM-DD HH:MM:SS.mmm [LEVEL] [T:0001] [Module] `
     */
    static std::size_t format_prefix(detail::TlsScratch& tls,
                                     char* buf,
                                     std::size_t cap,
                                     Level lvl,
                                     const char* module,
                                     const char* file,
                                     int line) noexcept {
        if (!module || module[0] == '\0') {
            module = "ecoSim";
        }

        const auto now = std::chrono::system_clock::now();
        const auto ms_total = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  now.time_since_epoch())
                                  .count();
        std::time_t sec = static_cast<std::time_t>(ms_total / 1000);
        int msec = static_cast<int>(ms_total % 1000);
        if (msec < 0) {
            msec += 1000;
            --sec;
        }

        if (sec != tls.cached_sec) {
            std::tm tm_val{};
            if (detail::localtime_safe(sec, tm_val)) {
                if (std::strftime(tls.time_prefix, sizeof(tls.time_prefix),
                                  "%Y-%m-%d %H:%M:%S", &tm_val) == 19) {
                    tls.cached_sec = sec;
                }
            }
        }

        // 写入 23 字节固定长度时间戳："YYYY-MM-DD HH:MM:SS.mmm"
        if (cap < 64) {
            return 0;
        }
        std::memcpy(buf, tls.time_prefix, 19);
        buf[19] = '.';
        buf[20] = static_cast<char>('0' + (msec / 100) % 10);
        buf[21] = static_cast<char>('0' + (msec / 10) % 10);
        buf[22] = static_cast<char>('0' + (msec % 10));

        const bool show_source_loc =
            static_cast<int>(lvl) <= static_cast<int>(Level::Debug);
        int rest = 0;
        if (show_source_loc) {
            if (!file || file[0] == '\0') {
                file = "?";
            }
            if (line < 0) {
                line = 0;
            }
            rest = std::snprintf(
                buf + 23,
                cap - 23,
                " [%s] [T:%04u] [%s] [%s:%d] ",
                detail::level_tag(lvl),
                static_cast<unsigned>(tls.thread_seq),
                module,
                file,
                line);
        } else {
            rest = std::snprintf(
                buf + 23,
                cap - 23,
                " [%s] [T:%04u] [%s] ",
                detail::level_tag(lvl),
                static_cast<unsigned>(tls.thread_seq),
                module);
        }

        if (rest <= 0) {
            return 23;
        }
        const std::size_t total = 23 + static_cast<std::size_t>(rest);
        return (total < cap) ? total : (cap - 1);
    }

    /**
     * @brief 将已拼装完毕的完整单行提交至共享行缓冲与输出目标。
     */
    void emit_formatted_line(Level lvl, const char* data, std::size_t len) noexcept {
        if (!data || len == 0) {
            return;
        }
        if (destroyed_flag().load(std::memory_order_acquire)) {
            (void)std::fwrite(data, 1, len, stderr);
            std::fflush(stderr);
            return;
        }

        const bool force_flush =
            static_cast<int>(lvl) >=
            static_cast<int>(auto_flush_level_.load(std::memory_order_relaxed));

        std::lock_guard<std::mutex> lock(mutex_);
        if (sink_kind_ == SinkKind::Callback && callback_sink_) {
            // 回调模式下每行携带独立等级信息，先排空历史缓冲再逐行回调
            flush_batch_buffer_locked();
            callback_sink_(callback_user_data_, lvl, data, len);
            return;
        }

        if (flush_policy_ == FlushPolicy::EveryLine || batch_capacity_ == 0) {
            flush_batch_buffer_locked();
            write_raw_to_sink_locked(lvl, data, len);
            flush_sink_device_locked();
            return;
        }

        // BufferedLines 模式：严格按整行边界入缓冲，绝不把单行拆成两次写出
        if (batch_buf_.size() + len > batch_capacity_) {
            flush_batch_buffer_locked();
        }
        if (len >= batch_capacity_) {
            write_raw_to_sink_locked(lvl, data, len);
            flush_sink_device_locked();
            return;
        }

        try {
            batch_buf_.insert(batch_buf_.end(), data, data + len);
        } catch (...) {
            write_raw_to_sink_locked(lvl, data, len);
            flush_sink_device_locked();
            return;
        }

        if (force_flush) {
            flush_locked();
        }
    }

    void write_raw_to_sink_locked(Level lvl, const char* data, std::size_t len) noexcept {
        if (len == 0) {
            return;
        }
        switch (sink_kind_) {
        case SinkKind::File:
            if (file_sink_) {
                (void)std::fwrite(data, 1, len, file_sink_);
            }
            break;
        case SinkKind::Stream:
            if (stream_sink_) {
                try {
                    stream_sink_->write(data, static_cast<std::streamsize>(len));
                } catch (...) {
                }
            }
            break;
        case SinkKind::Callback:
            if (callback_sink_) {
                callback_sink_(callback_user_data_, lvl, data, len);
            }
            break;
        }
    }

    void flush_batch_buffer_locked() noexcept {
        if (!batch_buf_.empty()) {
            write_raw_to_sink_locked(Level::Info, batch_buf_.data(), batch_buf_.size());
            batch_buf_.clear();
        }
    }

    void flush_sink_device_locked() noexcept {
        if (sink_kind_ == SinkKind::File && file_sink_) {
            std::fflush(file_sink_);
        } else if (sink_kind_ == SinkKind::Stream && stream_sink_) {
            try {
                stream_sink_->flush();
            } catch (...) {
            }
        }
    }

    void flush_locked() noexcept {
        flush_batch_buffer_locked();
        flush_sink_device_locked();
    }

    static std::FILE* open_file_handle(const char* file_path, const char* mode) noexcept {
#if defined(_WIN32)
        // 允许外部工具（如 VS Code、Get-Content -Wait）在程序运行期共享只读查看日志
        return ::_fsopen(file_path, mode, _SH_DENYWR);
#else
        return std::fopen(file_path, mode);
#endif
    }

    void reset_sink_locked() noexcept {
        flush_locked();
        if (owns_file_ && file_sink_ && file_sink_ != stderr && file_sink_ != stdout) {
            std::fclose(file_sink_);
        }
        owns_file_ = false;
        owned_file_path_.clear();
        file_sink_ = nullptr;
        stream_sink_ = nullptr;
        callback_sink_ = nullptr;
        callback_user_data_ = nullptr;
    }

    std::atomic<Level> level_;
    std::atomic<Level> auto_flush_level_;
    mutable std::mutex mutex_;
    FlushPolicy flush_policy_;
    std::size_t batch_capacity_;
    std::vector<char> batch_buf_;
    SinkKind sink_kind_;
    std::FILE* file_sink_;
    bool owns_file_;
    std::string owned_file_path_;
    std::ostream* stream_sink_;
    SinkCallback callback_sink_;
    void* callback_user_data_;
};

} // namespace log
} // namespace ecosim

// ---- 内部通用发射宏（仅 TRACE/DEBUG 提取编译期文件名与行号，INFO 及以上免嵌入路径字面量） ----
#define ECOSIM_LOG_DISPATCH_LOC_(lvl, mod, ...)                                          \
    do {                                                                                 \
        if (::ecosim::log::Logger::instance().should_log(lvl)) {                         \
            constexpr const char* ecosim_log_file_ =                                     \
                ::ecosim::log::detail::file_basename(__FILE__);                          \
            ::ecosim::log::Logger::instance().logf(                                      \
                (lvl), (mod), ecosim_log_file_, __LINE__, __VA_ARGS__);                  \
        }                                                                                \
    } while (0)

#define ECOSIM_LOG_DISPATCH_NOLOC_(lvl, mod, ...)                                        \
    do {                                                                                 \
        if (::ecosim::log::Logger::instance().should_log(lvl)) {                         \
            ::ecosim::log::Logger::instance().logf(                                      \
                (lvl), (mod), nullptr, 0, __VA_ARGS__);                                  \
        }                                                                                \
    } while (0)

// ---- 显式指定模块名的日志宏（项目多模块协作推荐首选接口，无任何宏命名冲突） ----
#if ECOSIM_LOG_ACTIVE_LEVEL <= 0
#define ECOSIM_MOD_LOG_TRACE(mod, ...) \
    ECOSIM_LOG_DISPATCH_LOC_(::ecosim::log::Level::Trace, (mod), __VA_ARGS__)
#else
#define ECOSIM_MOD_LOG_TRACE(mod, ...) ((void)0)
#endif

#if ECOSIM_LOG_ACTIVE_LEVEL <= 1
#define ECOSIM_MOD_LOG_DEBUG(mod, ...) \
    ECOSIM_LOG_DISPATCH_LOC_(::ecosim::log::Level::Debug, (mod), __VA_ARGS__)
#else
#define ECOSIM_MOD_LOG_DEBUG(mod, ...) ((void)0)
#endif

#if ECOSIM_LOG_ACTIVE_LEVEL <= 2
#define ECOSIM_MOD_LOG_INFO(mod, ...) \
    ECOSIM_LOG_DISPATCH_NOLOC_(::ecosim::log::Level::Info, (mod), __VA_ARGS__)
#else
#define ECOSIM_MOD_LOG_INFO(mod, ...) ((void)0)
#endif

#if ECOSIM_LOG_ACTIVE_LEVEL <= 3
#define ECOSIM_MOD_LOG_WARN(mod, ...) \
    ECOSIM_LOG_DISPATCH_NOLOC_(::ecosim::log::Level::Warn, (mod), __VA_ARGS__)
#else
#define ECOSIM_MOD_LOG_WARN(mod, ...) ((void)0)
#endif

#if ECOSIM_LOG_ACTIVE_LEVEL <= 4
#define ECOSIM_MOD_LOG_ERROR(mod, ...) \
    ECOSIM_LOG_DISPATCH_NOLOC_(::ecosim::log::Level::Error, (mod), __VA_ARGS__)
#else
#define ECOSIM_MOD_LOG_ERROR(mod, ...) ((void)0)
#endif

#if ECOSIM_LOG_ACTIVE_LEVEL <= 5
#define ECOSIM_MOD_LOG_FATAL(mod, ...) \
    ECOSIM_LOG_DISPATCH_NOLOC_(::ecosim::log::Level::Fatal, (mod), __VA_ARGS__)
#else
#define ECOSIM_MOD_LOG_FATAL(mod, ...) ((void)0)
#endif

// ---- 使用默认模块名（ECOSIM_LOG_MODULE，默认 "ecoSim"）的简写宏（仅适合独立 .cpp 入口/测试） ----
#define ECOSIM_LOG_TRACE(...) ECOSIM_MOD_LOG_TRACE(ECOSIM_LOG_MODULE, __VA_ARGS__)
#define ECOSIM_LOG_DEBUG(...) ECOSIM_MOD_LOG_DEBUG(ECOSIM_LOG_MODULE, __VA_ARGS__)
#define ECOSIM_LOG_INFO(...)  ECOSIM_MOD_LOG_INFO(ECOSIM_LOG_MODULE, __VA_ARGS__)
#define ECOSIM_LOG_WARN(...)  ECOSIM_MOD_LOG_WARN(ECOSIM_LOG_MODULE, __VA_ARGS__)
#define ECOSIM_LOG_ERROR(...) ECOSIM_MOD_LOG_ERROR(ECOSIM_LOG_MODULE, __VA_ARGS__)
#define ECOSIM_LOG_FATAL(...) ECOSIM_MOD_LOG_FATAL(ECOSIM_LOG_MODULE, __VA_ARGS__)

#endif // ECOSIM_LOGGER_HPP_

#pragma once
#include <cstdio>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace test_report {
// Color only the status tag on a real Windows console. Pipes and files get plain text.
inline void result(bool ok, const char* name) {
    FILE* out = ok ? stdout : stderr;
    std::fflush(stdout);
#ifdef _WIN32
    HANDLE h = GetStdHandle(ok ? STD_OUTPUT_HANDLE : STD_ERROR_HANDLE);
    CONSOLE_SCREEN_BUFFER_INFO saved{};
    bool color = GetConsoleScreenBufferInfo(h, &saved) &&
        SetConsoleTextAttribute(h, (saved.wAttributes & ~0x0f) | FOREGROUND_INTENSITY |
                                  (ok ? FOREGROUND_GREEN : FOREGROUND_RED));
#endif
    std::fputs(ok ? "[PASS]" : "[FAIL]", out);
#ifdef _WIN32
    if (color) { std::fflush(out); SetConsoleTextAttribute(h, saved.wAttributes); }
#endif
    std::fprintf(out," %s\n",name);
}
}

#include "anima_win32.h"
#ifdef _WIN32
#include <cstdint>
#include <filesystem>
#include <limits>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
namespace Anima::win32 {
size_t available_mb() {
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return (std::numeric_limits<size_t>::max)();
    const size_t mb = static_cast<size_t>(status.ullAvailPhys / 1048576);
    return mb > 300 ? mb - 300 : 0;
}
void advise(const std::vector<std::pair<void*, size_t>>& buffers, bool read_ahead) {
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const uintptr_t page = info.dwPageSize;
    struct Range { PVOID address; SIZE_T bytes; };
    using PrefetchFn = BOOL (WINAPI *)(HANDLE, ULONG_PTR, Range*, ULONG);
    static auto prefetch = reinterpret_cast<PrefetchFn>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"));
    std::vector<Range> ranges;
    for (const auto& buffer : buffers) {
        if (!buffer.first || !buffer.second) continue;
        uintptr_t a = reinterpret_cast<uintptr_t>(buffer.first), b = a + buffer.second;
        a = read_ahead ? a / page * page : (a + page - 1) / page * page;
        b = read_ahead ? (b + page - 1) / page * page : b / page * page;
        if (b <= a) continue;
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(a), &mbi, sizeof(mbi)) ||
            mbi.State != MEM_COMMIT || mbi.Type != MEM_MAPPED) continue;
        if (b > reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize) continue;
        if (read_ahead) ranges.push_back({reinterpret_cast<void*>(a), b-a});
        // ERROR_NOT_LOCKED is expected: unlocked pages are removed from
        // the working set without discarding their backing data.
        else VirtualUnlock(reinterpret_cast<void*>(a), b-a);
    }
    if (prefetch && !ranges.empty()) prefetch(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
}
bool replace_file(const std::string& source, const std::string& destination) {
    return MoveFileExW(std::filesystem::u8path(source).c_str(), std::filesystem::u8path(destination).c_str(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
}
void remove_file(const std::string& path) {
    DeleteFileW(std::filesystem::u8path(path).c_str());
}
}
#endif
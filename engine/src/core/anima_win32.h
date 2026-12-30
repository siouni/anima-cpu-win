#ifndef ANIMA_WIN32_H
#define ANIMA_WIN32_H
#ifdef _WIN32
#include <cstddef>
#include <string>
#include <utility>
#include <vector>
namespace Anima::win32 {
    size_t available_mb();
    void advise(const std::vector<std::pair<void*, size_t>>& buffers, bool prefetch);
    bool replace_file(const std::string& source, const std::string& destination);
    void remove_file(const std::string& path);
}
#endif
#endif
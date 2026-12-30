#include "io_util.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace tscc {

namespace {

bool is_regular_file(const std::string& path) {
    struct stat st{};
    return (::stat(path.c_str(), &st) == 0) && S_ISREG(st.st_mode);
}

std::string escape_dep_spaces(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == ' ') out += "\\ ";
        else out += c;
    }
    return out;
}

uint64_t current_tid() {
    uint64_t tid = 0;
    ::pthread_threadid_np(nullptr, &tid);
    return tid;
}

} // namespace

std::string resolve_path(const std::string& cwd, const std::string& path) {
    if (path.empty()) return {};
    fs::path p(path);
    if (p.is_absolute() || cwd.empty()) {
        return p.lexically_normal().string();
    }
    return (fs::path(cwd) / p).lexically_normal().string();
}

bool resolve_parser_header(
    const std::string& cwd,
    const std::string& input_path,
    const std::vector<std::string>& include_dirs,
    std::string& out_header
) {
    // (a) dirname(input_path)/tree_sitter/parser.h (preserving clang's relative/absolute spelling)
    fs::path inp(input_path);
    fs::path parent = inp.parent_path();
    std::string cand_a_disp = (parent.empty()
        ? fs::path("tree_sitter/parser.h")
        : (parent / "tree_sitter/parser.h")).lexically_normal().string();
    if (is_regular_file(resolve_path(cwd, cand_a_disp))) {
        out_header = cand_a_disp;
        return true;
    }

    // (b) each inc_dir/tree_sitter/parser.h (preserving inc_dir's relative/absolute spelling)
    for (const auto& inc : include_dirs) {
        if (inc.empty()) continue;
        std::string cand_b_disp = (fs::path(inc) / "tree_sitter/parser.h").lexically_normal().string();
        if (is_regular_file(resolve_path(cwd, cand_b_disp))) {
            out_header = cand_b_disp;
            return true;
        }
    }

    return false;
}

std::string format_make_depfile(
    const std::string& target,
    const std::string& input,
    const std::string& resolved_header
) {
    return escape_dep_spaces(target) + ": " +
           escape_dep_spaces(input) + " " +
           escape_dep_spaces(resolved_header) + "\n";
}

bool write_raw_atomic(
    const std::string& path,
    const void* data,
    size_t size,
    mode_t mode,
    std::string& err
) {
    std::string tmp_path = path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(current_tid());
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, mode);
    if (fd < 0) {
        err = "Failed to open temp output file for writing: " + tmp_path + " (" + std::strerror(errno) + ")";
        return false;
    }
    if (::fchmod(fd, mode) != 0) {
        int e = errno;
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = "Failed to set permissions on temp file: " + tmp_path + " (" + std::strerror(e) + ")";
        return false;
    }

    const auto* p = static_cast<const uint8_t*>(data);
    size_t rem = size;
    while (rem > 0) {
        ssize_t n = ::write(fd, p, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            err = "Failed to write output file: " + path + " (" + std::strerror(e) + ")";
            return false;
        }
        p += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }

    if (::close(fd) != 0) {
        int e = errno;
        ::unlink(tmp_path.c_str());
        err = "Failed to close temp output file: " + tmp_path + " (" + std::strerror(e) + ")";
        return false;
    }

    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        int e = errno;
        ::unlink(tmp_path.c_str());
        err = "Failed to rename temp output file to " + path + " (" + std::strerror(e) + ")";
        return false;
    }
    return true;
}

bool write_string_atomic(
    const std::string& path,
    const std::string& content,
    mode_t mode,
    std::string& err
) {
    return write_raw_atomic(path, content.data(), content.size(), mode, err);
}

} // namespace tscc

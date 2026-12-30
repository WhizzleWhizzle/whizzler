#pragma once

#include <cstddef>
#include <string>
#include <sys/types.h>
#include <vector>

namespace tscc {

// Resolve `path` relative to `cwd` if `path` is relative and `cwd` is non-empty.
std::string resolve_path(const std::string& cwd, const std::string& path);

// Resolve "tree_sitter/parser.h" by checking:
//   (a) dirname(resolved_input)/tree_sitter/parser.h
//   (b) each inc_dir/tree_sitter/parser.h (resolving relative inc_dir against cwd)
// Returns true and sets out_header if found as a regular file.
bool resolve_parser_header(
    const std::string& cwd,
    const std::string& resolved_input,
    const std::vector<std::string>& include_dirs,
    std::string& out_header
);

// Format a standard Make depfile: `<target>: <input> <resolved_header>\n`
// escaping spaces as `\ `.
std::string format_make_depfile(
    const std::string& target,
    const std::string& input,
    const std::string& resolved_header
);

// Atomically write raw bytes to `<path>.tmp.<pid>.<tid>` beside `path` with `mode`, then rename.
bool write_raw_atomic(
    const std::string& path,
    const void* data,
    size_t size,
    mode_t mode,
    std::string& err
);

bool write_string_atomic(
    const std::string& path,
    const std::string& content,
    mode_t mode,
    std::string& err
);

} // namespace tscc

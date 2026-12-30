#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace tscc {

// Evaluate a tree-sitter `static inline bool fn(int32_t c) { return (...); }`
// character-set helper into an exact sorted list of disjoint closed int32_t
// intervals [lo, hi] covering [-2147483648, 2147483647].
// Fails closed (returns false with reason) on any unsupported C construct.
bool eval_inline_char_set(
    const uint8_t* src,
    size_t body_start,
    size_t body_end,
    std::vector<std::pair<int32_t, int32_t>>& out_ranges,
    std::string& err
);

} // namespace tscc

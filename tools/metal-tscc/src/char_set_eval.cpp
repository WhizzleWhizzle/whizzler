#include "char_set_eval.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace tscc {

namespace {

constexpr int64_t kI32Min = static_cast<int64_t>(std::numeric_limits<int32_t>::min());
constexpr int64_t kI32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());

struct Range {
    int64_t lo;
    int64_t hi;
};

using RangeSet = std::vector<Range>;

RangeSet rs_normalize(RangeSet r) {
    if (r.size() <= 1) return r;
    std::sort(r.begin(), r.end(), [](const Range& a, const Range& b) {
        return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi;
    });
    RangeSet out;
    out.reserve(r.size());
    for (const auto& cur : r) {
        if (cur.lo > cur.hi) continue;
        if (!out.empty() && cur.lo <= out.back().hi + 1) {
            if (cur.hi > out.back().hi) out.back().hi = cur.hi;
        } else {
            out.push_back(cur);
        }
    }
    return out;
}

RangeSet rs_union(const RangeSet& a, const RangeSet& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    RangeSet merged;
    merged.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    auto push = [&](const Range& r) {
        if (!merged.empty() && r.lo <= merged.back().hi + 1) {
            if (r.hi > merged.back().hi) merged.back().hi = r.hi;
        } else {
            merged.push_back(r);
        }
    };
    while (i < a.size() && j < b.size()) {
        if (a[i].lo <= b[j].lo) push(a[i++]);
        else push(b[j++]);
    }
    while (i < a.size()) push(a[i++]);
    while (j < b.size()) push(b[j++]);
    return merged;
}

RangeSet rs_intersect_one(const RangeSet& dom, int64_t lo, int64_t hi) {
    if (lo > hi || dom.empty()) return {};
    RangeSet out;
    for (const auto& r : dom) {
        if (r.hi < lo) continue;
        if (r.lo > hi) break;
        int64_t a = std::max(r.lo, lo);
        int64_t b = std::min(r.hi, hi);
        if (a <= b) out.push_back({a, b});
    }
    return out;
}

// Compute dom \ sub (both sorted disjoint)
RangeSet rs_diff(const RangeSet& dom, const RangeSet& sub) {
    if (dom.empty() || sub.empty()) return dom;
    RangeSet out;
    out.reserve(dom.size() + sub.size());
    size_t j = 0;
    for (const auto& d : dom) {
        int64_t cur = d.lo;
        while (j < sub.size() && sub[j].hi < cur) ++j;
        size_t k = j;
        while (k < sub.size() && sub[k].lo <= d.hi) {
            if (sub[k].lo > cur) {
                out.push_back({cur, sub[k].lo - 1});
            }
            if (sub[k].hi >= d.hi) {
                cur = d.hi + 1;
                break;
            }
            cur = sub[k].hi + 1;
            ++k;
        }
        if (cur <= d.hi) {
            out.push_back({cur, d.hi});
        }
    }
    return out;
}

enum class CmpOp { None, Eq, Ne, Lt, Le, Gt, Ge };

struct Parser {
    const uint8_t* s;
    size_t p;
    size_t end;
    std::string err;

    static inline bool is_sp(uint8_t c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
    static inline bool is_dig(uint8_t c) { return c >= '0' && c <= '9'; }
    static inline bool is_id0(uint8_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
    static inline bool is_id(uint8_t c) { return is_id0(c) || is_dig(c); }

    void skip_ws() {
        while (p < end) {
            if (is_sp(s[p])) { ++p; continue; }
            if (p + 1 < end && s[p] == '/' && s[p + 1] == '/') {
                p += 2;
                while (p < end && s[p] != '\n') ++p;
                continue;
            }
            if (p + 1 < end && s[p] == '/' && s[p + 1] == '*') {
                p += 2;
                while (p + 1 < end && !(s[p] == '*' && s[p + 1] == '/')) ++p;
                if (p + 1 < end) p += 2;
                continue;
            }
            break;
        }
    }

    bool fail(const char* msg) {
        if (err.empty()) err = msg;
        return false;
    }

    bool parse_char_or_int(int64_t& out) {
        skip_ws();
        if (p >= end) return fail("Unexpected EOF in char set literal");
        if (s[p] == '\'') {
            ++p;
            if (p >= end) return fail("Unterminated char literal");
            uint32_t ch = 0;
            if (s[p] == '\\') {
                ++p;
                if (p >= end) return fail("Unterminated char escape");
                uint8_t e = s[p++];
                switch (e) {
                    case 'n':  ch = '\n'; break;
                    case 'r':  ch = '\r'; break;
                    case 't':  ch = '\t'; break;
                    case 'f':  ch = '\f'; break;
                    case 'v':  ch = '\v'; break;
                    case 'b':  ch = '\b'; break;
                    case 'a':  ch = '\a'; break;
                    case '\\': ch = '\\'; break;
                    case '\'': ch = '\''; break;
                    case '"':  ch = '"';  break;
                    case '?':  ch = '?';  break;
                    case '0': case '1': case '2': case '3':
                    case '4': case '5': case '6': case '7': {
                        ch = uint32_t(e - '0');
                        for (int k = 0; k < 2 && p < end && s[p] >= '0' && s[p] <= '7'; ++k) {
                            ch = (ch << 3) | uint32_t(s[p++] - '0');
                        }
                        break;
                    }
                    case 'x': {
                        ch = 0;
                        while (p < end) {
                            uint8_t c = s[p];
                            uint32_t d;
                            if (c >= '0' && c <= '9') d = c - '0';
                            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
                            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
                            else break;
                            ch = (ch << 4) | d;
                            ++p;
                        }
                        break;
                    }
                    default: ch = e; break;
                }
            } else {
                ch = s[p++];
            }
            if (p >= end || s[p] != '\'') return fail("Expected closing quote in char literal");
            ++p;
            out = static_cast<int64_t>(ch);
            return true;
        }

        bool neg = false;
        if (s[p] == '-') { neg = true; ++p; skip_ws(); }
        if (p >= end) return fail("Expected integer literal");
        int64_t v = 0;
        if (p + 1 < end && s[p] == '0' && (s[p + 1] == 'x' || s[p + 1] == 'X')) {
            p += 2;
            size_t cnt = 0;
            while (p < end) {
                uint8_t c = s[p];
                int64_t d;
                if (c >= '0' && c <= '9') d = c - '0';
                else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
                else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
                else break;
                v = (v << 4) | d;
                ++p; ++cnt;
            }
            if (cnt == 0) return fail("Invalid hex literal");
        } else if (is_dig(s[p])) {
            while (p < end && is_dig(s[p])) {
                v = v * 10 + (s[p] - '0');
                ++p;
            }
        } else {
            return fail("Expected numeric/char literal in char set");
        }
        out = neg ? -v : v;
        return true;
    }

    CmpOp peek_consume_cmp() {
        skip_ws();
        if (p + 1 < end) {
            if (s[p] == '=' && s[p + 1] == '=') { p += 2; return CmpOp::Eq; }
            if (s[p] == '!' && s[p + 1] == '=') { p += 2; return CmpOp::Ne; }
            if (s[p] == '<' && s[p + 1] == '=') { p += 2; return CmpOp::Le; }
            if (s[p] == '>' && s[p + 1] == '=') { p += 2; return CmpOp::Ge; }
        }
        if (p < end && s[p] == '<') { ++p; return CmpOp::Lt; }
        if (p < end && s[p] == '>') { ++p; return CmpOp::Gt; }
        return CmpOp::None;
    }

    static CmpOp flip_cmp(CmpOp op) {
        switch (op) {
            case CmpOp::Lt: return CmpOp::Gt;
            case CmpOp::Le: return CmpOp::Ge;
            case CmpOp::Gt: return CmpOp::Lt;
            case CmpOp::Ge: return CmpOp::Le;
            default: return op;
        }
    }

    static RangeSet eval_cmp(const RangeSet& dom, CmpOp op, int64_t k) {
        switch (op) {
            case CmpOp::Lt: return rs_intersect_one(dom, kI32Min, k - 1);
            case CmpOp::Le: return rs_intersect_one(dom, kI32Min, k);
            case CmpOp::Gt: return rs_intersect_one(dom, k + 1, kI32Max);
            case CmpOp::Ge: return rs_intersect_one(dom, k, kI32Max);
            case CmpOp::Eq: return rs_intersect_one(dom, k, k);
            case CmpOp::Ne: return rs_diff(dom, {{k, k}});
            default: return {};
        }
    }

    // Grammar:
    //   ternary := or_expr ( '?' ternary ':' ternary )?
    //   or_expr := and_expr ( '||' and_expr )*
    //   and_expr := unary ( '&&' unary )*
    //   unary := '!' unary | '(' ternary ')' | atom
    //   atom := 'true' | 'false' | 'c' cmp lit | lit cmp 'c'
    bool parse_ternary(const RangeSet& dom, RangeSet& out) {
        RangeSet cond_t;
        if (!parse_or(dom, cond_t)) return false;
        skip_ws();
        if (p < end && s[p] == '?') {
            ++p;
            RangeSet t_branch;
            if (!parse_ternary(cond_t, t_branch)) return false;
            skip_ws();
            if (p >= end || s[p] != ':') return fail("Expected ':' in ternary");
            ++p;
            RangeSet cond_f = rs_diff(dom, cond_t);
            RangeSet f_branch;
            if (!parse_ternary(cond_f, f_branch)) return false;
            out = rs_union(t_branch, f_branch);
            return true;
        }
        out = std::move(cond_t);
        return true;
    }

    bool parse_or(const RangeSet& dom, RangeSet& out) {
        RangeSet acc;
        if (!parse_and(dom, acc)) return false;
        RangeSet rem = rs_diff(dom, acc);
        while (true) {
            skip_ws();
            if (p + 1 < end && s[p] == '|' && s[p + 1] == '|') {
                p += 2;
                RangeSet rhs;
                if (!parse_and(rem, rhs)) return false;
                acc = rs_union(acc, rhs);
                rem = rs_diff(rem, rhs);
            } else {
                break;
            }
        }
        out = std::move(acc);
        return true;
    }

    bool parse_and(const RangeSet& dom, RangeSet& out) {
        RangeSet cur;
        if (!parse_unary(dom, cur)) return false;
        while (true) {
            skip_ws();
            if (p + 1 < end && s[p] == '&' && s[p + 1] == '&') {
                p += 2;
                RangeSet next;
                if (!parse_unary(cur, next)) return false;
                cur = std::move(next);
            } else {
                break;
            }
        }
        out = std::move(cur);
        return true;
    }

    bool parse_unary(const RangeSet& dom, RangeSet& out) {
        skip_ws();
        if (p >= end) return fail("Unexpected EOF in char set expression");
        if (s[p] == '!' && !(p + 1 < end && s[p + 1] == '=')) {
            ++p;
            RangeSet inner;
            if (!parse_unary(dom, inner)) return false;
            out = rs_diff(dom, inner);
            return true;
        }
        if (s[p] == '(') {
            ++p;
            if (!parse_ternary(dom, out)) return false;
            skip_ws();
            if (p >= end || s[p] != ')') return fail("Expected ')' in char set expression");
            ++p;
            return true;
        }

        // Atom: true, false, c OP lit, or lit OP c
        if (is_id0(s[p])) {
            size_t st = p;
            while (p < end && is_id(s[p])) ++p;
            std::string_view id(reinterpret_cast<const char*>(s + st), p - st);
            if (id == "true") { out = dom; return true; }
            if (id == "false") { out.clear(); return true; }
            if (id != "c") return fail("Unsupported identifier in char set helper");
            CmpOp op = peek_consume_cmp();
            if (op == CmpOp::None) return fail("Expected comparison operator after 'c'");
            int64_t rhs = 0;
            if (!parse_char_or_int(rhs)) return false;
            out = eval_cmp(dom, op, rhs);
            return true;
        }

        int64_t lhs = 0;
        if (!parse_char_or_int(lhs)) return false;
        CmpOp op = peek_consume_cmp();
        if (op == CmpOp::None) return fail("Expected comparison operator after literal");
        skip_ws();
        if (p >= end || s[p] != 'c' || (p + 1 < end && is_id(s[p + 1]))) {
            return fail("Expected 'c' on RHS of comparison in char set helper");
        }
        ++p;
        out = eval_cmp(dom, flip_cmp(op), lhs);
        return true;
    }
};

} // namespace

bool eval_inline_char_set(
    const uint8_t* src,
    size_t body_start,
    size_t body_end,
    std::vector<std::pair<int32_t, int32_t>>& out_ranges,
    std::string& err
) {
    out_ranges.clear();
    Parser ps{src, body_start, body_end, {}};
    ps.skip_ws();
    if (ps.p + 6 > ps.end || std::string_view(reinterpret_cast<const char*>(src + ps.p), 6) != "return" ||
        (ps.p + 6 < ps.end && Parser::is_id(src[ps.p + 6]))) {
        err = "Expected 'return' in static inline char set helper";
        return false;
    }
    ps.p += 6;

    RangeSet full = {{kI32Min, kI32Max}};
    RangeSet res;
    if (!ps.parse_ternary(full, res)) {
        err = ps.err.empty() ? "Failed parsing static inline char set helper" : ps.err;
        return false;
    }
    ps.skip_ws();
    if (ps.p >= ps.end || src[ps.p] != ';') {
        err = "Expected ';' after return expression in static inline char set helper";
        return false;
    }
    ++ps.p;
    ps.skip_ws();
    if (ps.p != ps.end) {
        err = "Unexpected trailing tokens in static inline char set helper";
        return false;
    }

    res = rs_normalize(std::move(res));
    out_ranges.reserve(res.size());
    for (const auto& r : res) {
        if (r.lo < kI32Min || r.hi > kI32Max || r.lo > r.hi) {
            err = "Out-of-range int32 interval in static inline char set helper";
            return false;
        }
        out_ranges.emplace_back(static_cast<int32_t>(r.lo), static_cast<int32_t>(r.hi));
    }
    return true;
}

} // namespace tscc

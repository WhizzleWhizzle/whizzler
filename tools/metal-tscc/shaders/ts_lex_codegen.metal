#include "ts_common.h"
#include "ts_arm64_enc.h"

// Register allocation inside ts_lex / ts_lex_keywords:
//   w19 = state (uint16_t)
//   w20 = lookahead (int32_t)
//   x21 = lexer (TSLexer*)
//   w22 = result (bool)
//   w23 = eof (bool)
//   x24 = lexer->advance
//   x25 = lexer->mark_end
//   x26 = lexer->eof
// Scratch: x0..x15

static constant uint32_t REG_STATE = 19u;
static constant uint32_t REG_LOOK  = 20u;
static constant uint32_t REG_LEXER = 21u;
static constant uint32_t REG_RES   = 22u;
static constant uint32_t REG_EOF   = 23u;
static constant uint32_t REG_MARK  = 25u;

static constant int32_t LBL_FALL = -1;
static constant uint32_t MAX_EXPR_NODES = 112u;
static constant uint32_t MAX_OP_STACK   = 48u;
static constant uint32_t MAX_VAL_STACK  = 64u;
static constant uint32_t MAX_LOCAL_LBLS = 128u;
static constant uint32_t MAX_PATCHES    = 160u;
static constant uint32_t MAX_EMIT_WORK  = 96u;
static constant uint32_t MAX_ADV_PAIRS  = 96u;

enum ExprKind : uint8_t {
    EK_EOF       = 1u,
    EK_CMP       = 2u, // lookahead OP imm (a = Arm64Cond, b = val)
    EK_RANGE_IN  = 3u, // A <= lookahead && lookahead <= B (a = A, b = B)
    EK_RANGE_OUT = 4u, // lookahead < A || B < lookahead (a = A, b = B)
    EK_SET       = 5u, // set_contains(cr_local_idx=a, len=b, lookahead)
    EK_NOT       = 6u, // !child (a = child)
    EK_AND       = 7u, // left && right (a = left, b = right)
    EK_OR        = 8u, // left || right (a = left, b = right)
};

struct ExprNode {
    uint8_t kind;
    uint8_t pad0;
    uint16_t pad1;
    int32_t a;
    int32_t b;
};

struct LocalPatch {
    uint16_t word_off;
    uint8_t  lbl_id;
    uint8_t  patch_kind; // 0 = B, 1 = B.cond (cond in aux), 2 = CBZ (reg in aux), 3 = CBNZ (reg in aux)
    uint8_t  aux;
};

struct EmitWork {
    uint8_t  is_bind; // 0 = eval node, 1 = bind label
    uint8_t  node_or_lbl;
    int16_t  t_lbl;
    int16_t  f_lbl;
};

struct CaseEmitter {
    device uint32_t*  code_out;
    device CaseFixup* fixup_out;
    device uint32_t*  adv_out;
    uint32_t code_base;
    uint32_t code_cap;
    uint32_t code_len;
    uint32_t fixup_base;
    uint32_t fixup_cap;
    uint32_t fixup_len;
    uint32_t adv_base;
    uint32_t adv_cap;
    uint32_t adv_len;
    uint32_t err;

    int32_t    lbl_pos[MAX_LOCAL_LBLS];
    uint32_t   num_lbls;
    LocalPatch patches[MAX_PATCHES];
    uint32_t   num_patches;

    TS_INLINE void emit(uint32_t insn) {
        if (err != TS_ERR_OK) return;
        if (code_len >= code_cap) {
            err = TS_ERR_LEX_CODE_OVERFLOW;
            return;
        }
        code_out[code_base + code_len] = insn;
        ++code_len;
    }

    TS_INLINE void add_fixup(uint32_t word_off, uint32_t kind, uint32_t aux = 0u, uint32_t aux2 = 0u) {
        if (err != TS_ERR_OK) return;
        if (fixup_len >= fixup_cap) {
            err = TS_ERR_LEX_FIXUP_OVERFLOW;
            return;
        }
        CaseFixup fx;
        fx.word_off = word_off;
        fx.kind = kind;
        fx.aux = aux;
        fx.aux2 = aux2;
        fixup_out[fixup_base + fixup_len] = fx;
        ++fixup_len;
    }

    TS_INLINE int32_t new_lbl() {
        if (num_lbls >= MAX_LOCAL_LBLS) {
            err = TS_ERR_LEX_EXPR_OVERFLOW;
            return 0;
        }
        uint32_t id = num_lbls++;
        lbl_pos[id] = -1;
        return int32_t(id);
    }

    TS_INLINE void bind_lbl(int32_t lbl) {
        if (lbl >= 0 && uint32_t(lbl) < num_lbls) {
            lbl_pos[lbl] = int32_t(code_len);
        }
    }

    TS_INLINE void emit_b_lbl(int32_t lbl) {
        if (err != TS_ERR_OK) return;
        if (num_patches >= MAX_PATCHES) { err = TS_ERR_LEX_EXPR_OVERFLOW; return; }
        patches[num_patches++] = { uint16_t(code_len), uint8_t(lbl), 0u, 0u };
        emit(enc_b(0));
    }

    TS_INLINE void emit_bcond_lbl(uint32_t cond, int32_t lbl) {
        if (err != TS_ERR_OK) return;
        if (num_patches >= MAX_PATCHES) { err = TS_ERR_LEX_EXPR_OVERFLOW; return; }
        patches[num_patches++] = { uint16_t(code_len), uint8_t(lbl), 1u, uint8_t(cond) };
        emit(enc_b_cond(cond, 0));
    }

    TS_INLINE void emit_cbz_lbl(uint32_t reg, int32_t lbl) {
        if (err != TS_ERR_OK) return;
        if (num_patches >= MAX_PATCHES) { err = TS_ERR_LEX_EXPR_OVERFLOW; return; }
        patches[num_patches++] = { uint16_t(code_len), uint8_t(lbl), 2u, uint8_t(reg) };
        emit(enc_cbz_w(reg, 0));
    }

    TS_INLINE void emit_cbnz_lbl(uint32_t reg, int32_t lbl) {
        if (err != TS_ERR_OK) return;
        if (num_patches >= MAX_PATCHES) { err = TS_ERR_LEX_EXPR_OVERFLOW; return; }
        patches[num_patches++] = { uint16_t(code_len), uint8_t(lbl), 3u, uint8_t(reg) };
        emit(enc_cbnz_w(reg, 0));
    }

    TS_INLINE void resolve_local_patches() {
        if (err != TS_ERR_OK) return;
        for (uint32_t i = 0u; i < num_patches; ++i) {
            LocalPatch lp = patches[i];
            int32_t target = lbl_pos[lp.lbl_id];
            if (target < 0) { err = TS_ERR_LEX_SYNTAX; return; }
            int32_t rel = target - int32_t(lp.word_off);
            uint32_t insn = 0u;
            if (lp.patch_kind == 0u) insn = enc_b(rel);
            else if (lp.patch_kind == 1u) insn = enc_b_cond(lp.aux, rel);
            else if (lp.patch_kind == 2u) insn = enc_cbz_w(lp.aux, rel);
            else insn = enc_cbnz_w(lp.aux, rel);
            code_out[code_base + lp.word_off] = insn;
        }
    }

    TS_INLINE void emit_load_u32(uint32_t rd, uint32_t val) {
        emit(enc_movz_w(rd, val & 0xFFFFu, 0u));
        if ((val >> 16u) != 0u) {
            emit(enc_movk_w(rd, (val >> 16u) & 0xFFFFu, 1u));
        }
    }

    TS_INLINE void emit_cmp_u32(uint32_t rn, uint32_t val) {
        if (val <= 4095u) {
            emit(enc_cmp_imm_w(rn, val, 0u));
        } else if ((val & 0xFFFu) == 0u && (val >> 12u) <= 4095u) {
            emit(enc_cmp_imm_w(rn, val >> 12u, 1u));
        } else {
            emit_load_u32(9u, val);
            emit(enc_cmp_reg_w(rn, 9u));
        }
    }

    TS_INLINE void emit_sub_u32(uint32_t rd, uint32_t rn, uint32_t val) {
        if (val == 0u) {
            if (rd != rn) emit(enc_mov_w(rd, rn));
        } else if (val <= 4095u) {
            emit(enc_sub_imm_w(rd, rn, val, 0u));
        } else if ((val & 0xFFFu) == 0u && (val >> 12u) <= 4095u) {
            emit(enc_sub_imm_w(rd, rn, val >> 12u, 1u));
        } else {
            emit_load_u32(9u, val);
            emit(enc_sub_reg_w(rd, rn, 9u));
        }
    }

    TS_INLINE void emit_action_advance(uint32_t target_state, bool is_skip) {
        emit(enc_movz_w(REG_STATE, target_state & 0xFFFFu, 0u));
        add_fixup(code_len, is_skip ? FIXUP_B_NEXT_SKIP : FIXUP_B_NEXT_ADV);
        emit(enc_b(0));
    }

    TS_INLINE void emit_action_accept(uint32_t sym) {
        emit(enc_movz_w(REG_RES, 1u, 0u));
        emit(enc_movz_w(0u, sym & 0xFFFFu, 0u));
        emit(enc_strh_uoff_w(0u, REG_LEXER, 4u));
        emit(enc_mov_x(0u, REG_LEXER));
        emit(enc_blr(REG_MARK));
    }

    TS_INLINE void emit_action_end_state() {
        add_fixup(code_len, FIXUP_B_EPILOGUE);
        emit(enc_b(0));
    }
};

// Operator tokens for shunting-yard parser
enum OpTok : uint8_t {
    OP_LPAREN = 1u,
    OP_OR     = 2u, // prec 1
    OP_AND    = 3u, // prec 2
    OP_NOT    = 4u, // prec 3 (unary right-assoc)
};

TS_INLINE uint32_t op_prec(uint8_t op) {
    if (op == OP_OR) return 1u;
    if (op == OP_AND) return 2u;
    if (op == OP_NOT) return 3u;
    return 0u;
}

TS_INLINE bool apply_op(
    uint8_t op,
    thread ExprNode* nodes,
    thread uint32_t& node_cnt,
    thread uint8_t* val_stk,
    thread uint32_t& val_top
) {
    if (op == OP_NOT) {
        if (val_top < 1u) return false;
        uint8_t c = val_stk[val_top - 1u];
        if (nodes[c].kind == EK_NOT) {
            val_stk[val_top - 1u] = uint8_t(nodes[c].a);
            return true;
        }
        if (node_cnt >= MAX_EXPR_NODES) return false;
        uint8_t id = uint8_t(node_cnt++);
        nodes[id] = { EK_NOT, 0u, 0u, int32_t(c), 0 };
        val_stk[val_top - 1u] = id;
        return true;
    }
    if (val_top < 2u) return false;
    uint8_t r = val_stk[--val_top];
    uint8_t l = val_stk[val_top - 1u];

    // Peephole fuse: (A <= lookahead && lookahead <= B) -> EK_RANGE_IN(A, B)
    if (op == OP_AND && nodes[l].kind == EK_CMP && nodes[r].kind == EK_CMP) {
        int32_t lo = 0, hi = -1;
        if (nodes[l].a == int32_t(COND_GE) && nodes[r].a == int32_t(COND_LE)) {
            lo = nodes[l].b; hi = nodes[r].b;
        } else if (nodes[l].a == int32_t(COND_LE) && nodes[r].a == int32_t(COND_GE)) {
            lo = nodes[r].b; hi = nodes[l].b;
        }
        if (lo >= 0 && hi >= lo && uint32_t(hi - lo) < 0x40000000u) {
            if (node_cnt >= MAX_EXPR_NODES) return false;
            uint8_t id = uint8_t(node_cnt++);
            nodes[id] = { EK_RANGE_IN, 0u, 0u, lo, hi };
            val_stk[val_top - 1u] = id;
            return true;
        }
    }
    // Peephole fuse: (lookahead < A || B < lookahead) -> EK_RANGE_OUT(A, B)
    if (op == OP_OR && nodes[l].kind == EK_CMP && nodes[r].kind == EK_CMP) {
        int32_t lo = 0, hi = -1;
        if (nodes[l].a == int32_t(COND_LT) && nodes[r].a == int32_t(COND_GT)) {
            lo = nodes[l].b; hi = nodes[r].b;
        } else if (nodes[l].a == int32_t(COND_GT) && nodes[r].a == int32_t(COND_LT)) {
            lo = nodes[r].b; hi = nodes[l].b;
        }
        if (lo >= 0 && hi >= lo && uint32_t(hi - lo) < 0x40000000u) {
            if (node_cnt >= MAX_EXPR_NODES) return false;
            uint8_t id = uint8_t(node_cnt++);
            nodes[id] = { EK_RANGE_OUT, 0u, 0u, lo, hi };
            val_stk[val_top - 1u] = id;
            return true;
        }
    }

    if (node_cnt >= MAX_EXPR_NODES) return false;
    uint8_t id = uint8_t(node_cnt++);
    nodes[id] = { (op == OP_AND) ? EK_AND : EK_OR, 0u, 0u, int32_t(l), int32_t(r) };
    val_stk[val_top - 1u] = id;
    return true;
}

// Parse comparison operator at p: returns 0 if none; else Arm64Cond (EQ,NE,LT,LE,GT,GE)
TS_INLINE uint32_t parse_cmp_op(const device uint8_t* src, thread uint32_t& p, uint32_t end) {
    p = ts_skip_ws(src, p, end);
    if (p >= end) return 0xFFu;
    if (p + 1u < end) {
        if (src[p] == '=' && src[p + 1u] == '=') { p += 2u; return COND_EQ; }
        if (src[p] == '!' && src[p + 1u] == '=') { p += 2u; return COND_NE; }
        if (src[p] == '<' && src[p + 1u] == '=') { p += 2u; return COND_LE; }
        if (src[p] == '>' && src[p + 1u] == '=') { p += 2u; return COND_GE; }
    }
    if (src[p] == '<') { ++p; return COND_LT; }
    if (src[p] == '>') { ++p; return COND_GT; }
    return 0xFFu;
}

TS_INLINE uint32_t flip_cmp_op(uint32_t c) {
    if (c == COND_LT) return COND_GT;
    if (c == COND_LE) return COND_GE;
    if (c == COND_GT) return COND_LT;
    if (c == COND_GE) return COND_LE;
    return c; // EQ, NE symmetric
}

// Parse a boolean condition inside `if ( ... )` (p starts right after '(')
// Advances p past matching ')'. Returns root AST node index, or -1 on error.
TS_INLINE int32_t parse_bool_expr(
    const device uint8_t*       src,
    thread uint32_t&            p,
    uint32_t                    end,
    const device CharRangeDesc* cr_descs,
    uint32_t                    cr_base,
    uint32_t                    cr_count,
    thread ExprNode*            nodes,
    thread uint32_t&            node_cnt,
    thread uint32_t&            err_out
) {
    uint8_t op_stk[MAX_OP_STACK];
    uint8_t val_stk[MAX_VAL_STACK];
    uint32_t op_top = 0u;
    uint32_t val_top = 0u;
    int32_t paren_depth = 1; // already consumed outer '(' of if (
    bool expect_atom = true;

    while (p < end) {
        p = ts_skip_ws(src, p, end);
        if (p >= end) { err_out = TS_ERR_LEX_SYNTAX; return -1; }

        if (expect_atom) {
            if (src[p] == '(') {
                ++p;
                ++paren_depth;
                if (op_top >= MAX_OP_STACK) { err_out = TS_ERR_LEX_EXPR_OVERFLOW; return -1; }
                op_stk[op_top++] = OP_LPAREN;
                continue;
            }
            if (src[p] == '!' && !(p + 1u < end && src[p + 1u] == '=')) {
                ++p;
                if (op_top >= MAX_OP_STACK) { err_out = TS_ERR_LEX_EXPR_OVERFLOW; return -1; }
                op_stk[op_top++] = OP_NOT;
                continue;
            }

            // Atom: eof, set_contains(...), lookahead OP val, or val OP lookahead
            if (node_cnt >= MAX_EXPR_NODES || val_top >= MAX_VAL_STACK) {
                err_out = TS_ERR_LEX_EXPR_OVERFLOW;
                return -1;
            }

            if (ts_match_lit(src, p, end, "eof", 3u) && (p + 3u >= end || !ts_is_ident_cont(src[p + 3u]))) {
                p += 3u;
                uint8_t id = uint8_t(node_cnt++);
                nodes[id] = { EK_EOF, 0u, 0u, 0, 0 };
                val_stk[val_top++] = id;
                expect_atom = false;
                continue;
            }

            if (ts_match_lit(src, p, end, "set_contains(", 13u)) {
                p += 13u;
                p = ts_skip_ws(src, p, end);
                uint32_t name_start = p;
                while (p < end && ts_is_ident_cont(src[p])) ++p;
                uint64_t nh = ts_dual_hash_dev(src, name_start, p - name_start);
                int32_t cr_idx = -1;
                for (uint32_t i = 0u; i < cr_count; ++i) {
                    if (cr_descs[cr_base + i].name_hash == nh) {
                        cr_idx = int32_t(cr_descs[cr_base + i].cr_local_idx);
                        break;
                    }
                }
                if (cr_idx < 0) { err_out = TS_ERR_LEX_UNKNOWN_CR; return -1; }
                while (p < end && src[p] != ',') ++p;
                if (p < end) ++p;
                uint32_t cr_len = 0u;
                if (!ts_parse_u32(src, p, end, cr_len)) { err_out = TS_ERR_LEX_SYNTAX; return -1; }
                while (p < end && src[p] != ')') ++p;
                if (p >= end) { err_out = TS_ERR_LEX_SYNTAX; return -1; }
                ++p;
                uint8_t id = uint8_t(node_cnt++);
                nodes[id] = { EK_SET, 0u, 0u, cr_idx, int32_t(cr_len) };
                val_stk[val_top++] = id;
                expect_atom = false;
                continue;
            }

            if (ts_match_lit(src, p, end, "lookahead", 9u) && (p + 9u >= end || !ts_is_ident_cont(src[p + 9u]))) {
                p += 9u;
                uint32_t cmp = parse_cmp_op(src, p, end);
                if (cmp == 0xFFu) { err_out = TS_ERR_LEX_SYNTAX; return -1; }
                int32_t rhs = 0;
                if (!ts_parse_char_or_int(src, p, end, rhs)) { err_out = TS_ERR_LEX_SYNTAX; return -1; }
                uint8_t id = uint8_t(node_cnt++);
                nodes[id] = { EK_CMP, 0u, 0u, int32_t(cmp), rhs };
                val_stk[val_top++] = id;
                expect_atom = false;
                continue;
            }

            // Legacy inline character-set helper call: <ident>(lookahead)
            if (ts_is_ident_start(src[p])) {
                uint32_t id_start = p;
                uint32_t q = p;
                while (q < end && ts_is_ident_cont(src[q])) ++q;
                uint32_t id_len = q - id_start;
                uint32_t q2 = ts_skip_ws(src, q, end);
                if (q2 < end && src[q2] == '(') {
                    q2 = ts_skip_ws(src, q2 + 1u, end);
                    if (ts_match_lit(src, q2, end, "lookahead", 9u) &&
                        (q2 + 9u >= end || !ts_is_ident_cont(src[q2 + 9u]))) {
                        q2 = ts_skip_ws(src, q2 + 9u, end);
                        if (q2 < end && src[q2] == ')') {
                            uint64_t nh = ts_dual_hash_dev(src, id_start, id_len);
                            int32_t cr_idx = -1;
                            uint32_t cr_len = 0u;
                            for (uint32_t i = 0u; i < cr_count; ++i) {
                                if (cr_descs[cr_base + i].name_hash == nh) {
                                    cr_idx = int32_t(cr_descs[cr_base + i].cr_local_idx);
                                    cr_len = cr_descs[cr_base + i].pair_cap;
                                    break;
                                }
                            }
                            if (cr_idx < 0) { err_out = TS_ERR_LEX_UNKNOWN_CR; return -1; }
                            p = q2 + 1u;
                            uint8_t id = uint8_t(node_cnt++);
                            nodes[id] = { EK_SET, 0u, 0u, cr_idx, int32_t(cr_len) };
                            val_stk[val_top++] = id;
                            expect_atom = false;
                            continue;
                        }
                    }
                }
                err_out = TS_ERR_LEX_SYNTAX;
                return -1;
            }

            // Otherwise: literal OP lookahead
            int32_t lhs = 0;
            if (!ts_parse_char_or_int(src, p, end, lhs)) { err_out = TS_ERR_LEX_SYNTAX; return -1; }
            uint32_t cmp = parse_cmp_op(src, p, end);
            if (cmp == 0xFFu) { err_out = TS_ERR_LEX_SYNTAX; return -1; }
            p = ts_skip_ws(src, p, end);
            if (!ts_match_lit(src, p, end, "lookahead", 9u)) { err_out = TS_ERR_LEX_SYNTAX; return -1; }
            p += 9u;
            uint8_t id = uint8_t(node_cnt++);
            nodes[id] = { EK_CMP, 0u, 0u, int32_t(flip_cmp_op(cmp)), lhs };
            val_stk[val_top++] = id;
            expect_atom = false;
            continue;
        } else {
            // Expect binary operator or ')'
            if (src[p] == ')') {
                ++p;
                --paren_depth;
                if (paren_depth == 0) {
                    // Drain remaining operators
                    while (op_top > 0u) {
                        uint8_t op = op_stk[--op_top];
                        if (op == OP_LPAREN) { err_out = TS_ERR_LEX_SYNTAX; return -1; }
                        if (!apply_op(op, nodes, node_cnt, val_stk, val_top)) {
                            err_out = TS_ERR_LEX_SYNTAX;
                            return -1;
                        }
                    }
                    if (val_top != 1u) { err_out = TS_ERR_LEX_SYNTAX; return -1; }
                    return int32_t(val_stk[0]);
                }
                while (op_top > 0u && op_stk[op_top - 1u] != OP_LPAREN) {
                    uint8_t op = op_stk[--op_top];
                    if (!apply_op(op, nodes, node_cnt, val_stk, val_top)) {
                        err_out = TS_ERR_LEX_SYNTAX;
                        return -1;
                    }
                }
                if (op_top == 0u || op_stk[op_top - 1u] != OP_LPAREN) {
                    err_out = TS_ERR_LEX_SYNTAX;
                    return -1;
                }
                --op_top; // pop '('
                // Apply any unary '!' directly before this '('
                while (op_top > 0u && op_stk[op_top - 1u] == OP_NOT) {
                    --op_top;
                    if (!apply_op(OP_NOT, nodes, node_cnt, val_stk, val_top)) {
                        err_out = TS_ERR_LEX_SYNTAX;
                        return -1;
                    }
                }
                continue;
            }

            uint8_t binop = 0u;
            if (p + 1u < end && src[p] == '&' && src[p + 1u] == '&') {
                binop = OP_AND; p += 2u;
            } else if (p + 1u < end && src[p] == '|' && src[p + 1u] == '|') {
                binop = OP_OR; p += 2u;
            } else {
                err_out = TS_ERR_LEX_SYNTAX;
                return -1;
            }

            uint32_t bp = op_prec(binop);
            while (op_top > 0u && op_stk[op_top - 1u] != OP_LPAREN && op_prec(op_stk[op_top - 1u]) >= bp) {
                uint8_t top_op = op_stk[--op_top];
                if (!apply_op(top_op, nodes, node_cnt, val_stk, val_top)) {
                    err_out = TS_ERR_LEX_SYNTAX;
                    return -1;
                }
            }
            if (op_top >= MAX_OP_STACK) { err_out = TS_ERR_LEX_EXPR_OVERFLOW; return -1; }
            op_stk[op_top++] = binop;
            expect_atom = true;
        }
    }
    err_out = TS_ERR_LEX_SYNTAX;
    return -1;
}

// Emit short-circuiting ARM64 code for boolean AST root (iterative, ZERO recursion!)
TS_INLINE void emit_bool_expr(
    thread CaseEmitter& em,
    const thread ExprNode* nodes,
    uint8_t root,
    int32_t true_lbl,
    int32_t false_lbl
) {
    EmitWork stk[MAX_EMIT_WORK];
    uint32_t top = 0u;
    stk[top++] = { 0u, root, int16_t(true_lbl), int16_t(false_lbl) };

    while (top > 0u && em.err == TS_ERR_OK) {
        EmitWork w = stk[--top];
        if (w.is_bind) {
            em.bind_lbl(int32_t(w.node_or_lbl));
            continue;
        }

        ExprNode n = nodes[w.node_or_lbl];
        int32_t tl = int32_t(w.t_lbl);
        int32_t fl = int32_t(w.f_lbl);

        if (n.kind == EK_NOT) {
            if (top >= MAX_EMIT_WORK) { em.err = TS_ERR_LEX_EXPR_OVERFLOW; return; }
            stk[top++] = { 0u, uint8_t(n.a), int16_t(fl), int16_t(tl) };
            continue;
        }

        if (n.kind == EK_AND) {
            if (fl != LBL_FALL) {
                // Eval L -> (FALL, fl), then R -> (tl, fl)
                if (top + 2u > MAX_EMIT_WORK) { em.err = TS_ERR_LEX_EXPR_OVERFLOW; return; }
                stk[top++] = { 0u, uint8_t(n.b), int16_t(tl), int16_t(fl) };
                stk[top++] = { 0u, uint8_t(n.a), int16_t(LBL_FALL), int16_t(fl) };
            } else {
                // fl == FALL, tl != FALL -> alloc L_fail; eval L -> (FALL, L_fail), R -> (tl, FALL), bind L_fail
                int32_t l_fail = em.new_lbl();
                if (top + 3u > MAX_EMIT_WORK) { em.err = TS_ERR_LEX_EXPR_OVERFLOW; return; }
                stk[top++] = { 1u, uint8_t(l_fail), 0, 0 };
                stk[top++] = { 0u, uint8_t(n.b), int16_t(tl), int16_t(LBL_FALL) };
                stk[top++] = { 0u, uint8_t(n.a), int16_t(LBL_FALL), int16_t(l_fail) };
            }
            continue;
        }

        if (n.kind == EK_OR) {
            if (tl != LBL_FALL) {
                // Eval L -> (tl, FALL), then R -> (tl, fl)
                if (top + 2u > MAX_EMIT_WORK) { em.err = TS_ERR_LEX_EXPR_OVERFLOW; return; }
                stk[top++] = { 0u, uint8_t(n.b), int16_t(tl), int16_t(fl) };
                stk[top++] = { 0u, uint8_t(n.a), int16_t(tl), int16_t(LBL_FALL) };
            } else {
                // tl == FALL, fl != FALL -> alloc L_succ; eval L -> (L_succ, FALL), R -> (FALL, fl), bind L_succ
                int32_t l_succ = em.new_lbl();
                if (top + 3u > MAX_EMIT_WORK) { em.err = TS_ERR_LEX_EXPR_OVERFLOW; return; }
                stk[top++] = { 1u, uint8_t(l_succ), 0, 0 };
                stk[top++] = { 0u, uint8_t(n.b), int16_t(LBL_FALL), int16_t(fl) };
                stk[top++] = { 0u, uint8_t(n.a), int16_t(l_succ), int16_t(LBL_FALL) };
            }
            continue;
        }

        // Leaf atoms
        if (n.kind == EK_EOF) {
            if (tl == LBL_FALL) {
                em.emit_cbz_lbl(REG_EOF, fl);
            } else if (fl == LBL_FALL) {
                em.emit_cbnz_lbl(REG_EOF, tl);
            } else {
                em.emit_cbnz_lbl(REG_EOF, tl);
                em.emit_b_lbl(fl);
            }
        } else if (n.kind == EK_CMP) {
            uint32_t cond = uint32_t(n.a);
            if (n.b >= 0) {
                em.emit_cmp_u32(REG_LOOK, uint32_t(n.b));
            } else {
                // Negative int32_t constant (rare, handle cleanly)
                em.emit_load_u32(9u, uint32_t(n.b));
                em.emit(enc_cmp_reg_w(REG_LOOK, 9u));
            }
            if (tl == LBL_FALL) {
                em.emit_bcond_lbl(arm64_invert_cond(cond), fl);
            } else if (fl == LBL_FALL) {
                em.emit_bcond_lbl(cond, tl);
            } else {
                em.emit_bcond_lbl(cond, tl);
                em.emit_b_lbl(fl);
            }
        } else if (n.kind == EK_RANGE_IN || n.kind == EK_RANGE_OUT) {
            uint32_t lo = uint32_t(n.a);
            uint32_t span = uint32_t(n.b - n.a);
            em.emit_sub_u32(8u, REG_LOOK, lo);
            em.emit_cmp_u32(8u, span);
            uint32_t cond = (n.kind == EK_RANGE_IN) ? COND_LS : COND_HI;
            if (tl == LBL_FALL) {
                em.emit_bcond_lbl(arm64_invert_cond(cond), fl);
            } else if (fl == LBL_FALL) {
                em.emit_bcond_lbl(cond, tl);
            } else {
                em.emit_bcond_lbl(cond, tl);
                em.emit_b_lbl(fl);
            }
        } else if (n.kind == EK_SET) {
            // Call _ts_set_contains(x0=&cr, w1=len, w2=lookahead) -> w0 (0/1)
            em.add_fixup(em.code_len, FIXUP_ADRP_CHAR_RANGE, uint32_t(n.a));
            em.emit(enc_adrp(0u));
            em.add_fixup(em.code_len, FIXUP_ADD_CHAR_RANGE, uint32_t(n.a));
            em.emit(enc_add_imm_x(0u, 0u, 0u));
            em.emit_load_u32(1u, uint32_t(n.b));
            em.emit(enc_mov_w(2u, REG_LOOK));
            em.add_fixup(em.code_len, FIXUP_BL_SET_CONTAINS);
            em.emit(enc_bl(0));
            if (tl == LBL_FALL) {
                em.emit_cbz_lbl(0u, fl);
            } else if (fl == LBL_FALL) {
                em.emit_cbnz_lbl(0u, tl);
            } else {
                em.emit_cbnz_lbl(0u, tl);
                em.emit_b_lbl(fl);
            }
        }
    }
}

// Parse & emit a single action statement: ADVANCE(s), SKIP(s), ACCEPT_TOKEN(sym), END_STATE()
TS_INLINE bool parse_and_emit_action(
    const device uint8_t*     src,
    thread uint32_t&          p,
    uint32_t                  end,
    const device EnumHTEntry* ht,
    uint32_t                  ht_base,
    uint32_t                  ht_mask,
    thread CaseEmitter&       em
) {
    p = ts_skip_ws(src, p, end);
    if (ts_match_lit(src, p, end, "ADVANCE(", 8u)) {
        p += 8u;
        uint32_t st = 0u;
        if (!ts_parse_u32(src, p, end, st)) { em.err = TS_ERR_LEX_SYNTAX; return false; }
        while (p < end && src[p] != ')') ++p;
        if (p < end) ++p;
        p = ts_skip_ws(src, p, end);
        if (p < end && src[p] == ';') ++p;
        em.emit_action_advance(st, false);
        return true;
    }
    if (ts_match_lit(src, p, end, "SKIP(", 5u)) {
        p += 5u;
        uint32_t st = 0u;
        if (!ts_parse_u32(src, p, end, st)) { em.err = TS_ERR_LEX_SYNTAX; return false; }
        while (p < end && src[p] != ')') ++p;
        if (p < end) ++p;
        p = ts_skip_ws(src, p, end);
        if (p < end && src[p] == ';') ++p;
        em.emit_action_advance(st, true);
        return true;
    }
    if (ts_match_lit(src, p, end, "ACCEPT_TOKEN(", 13u)) {
        p += 13u;
        p = ts_skip_ws(src, p, end);
        uint32_t sym = 0u;
        if (ts_is_digit(src[p])) {
            if (!ts_parse_u32(src, p, end, sym)) { em.err = TS_ERR_LEX_SYNTAX; return false; }
        } else {
            uint32_t s0 = p;
            while (p < end && ts_is_ident_cont(src[p])) ++p;
            uint64_t h = ts_dual_hash_dev(src, s0, p - s0);
            if (!ts_ht_lookup(ht, ht_base, ht_mask, h, sym)) {
                em.err = TS_ERR_LEX_UNKNOWN_SYM;
                return false;
            }
        }
        while (p < end && src[p] != ')') ++p;
        if (p < end) ++p;
        p = ts_skip_ws(src, p, end);
        if (p < end && src[p] == ';') ++p;
        em.emit_action_accept(sym);
        return true;
    }
    if (ts_match_lit(src, p, end, "END_STATE()", 11u)) {
        p += 11u;
        p = ts_skip_ws(src, p, end);
        if (p < end && src[p] == ';') ++p;
        em.emit_action_end_state();
        return true;
    }
    em.err = TS_ERR_LEX_SYNTAX;
    return false;
}

// ============================================================================
// GPU Stage 3: Compile ALL 18,620 `case N:` arms in parallel to Apple ARM64!
// ============================================================================
kernel void k_codegen_lex_cases(
    const device uint8_t*       src       [[buffer(0)]],
    const device FileGPUDesc*   files     [[buffer(1)]],
    const device EnumHTEntry*   ht        [[buffer(2)]],
    const device CharRangeDesc* cr_descs  [[buffer(3)]],
    const device LexCaseJob*    jobs      [[buffer(4)]],
    device uint32_t*            code_out  [[buffer(5)]],
    device CaseFixup*           fixup_out [[buffer(6)]],
    device uint32_t*            adv_out   [[buffer(7)]],
    device LexCaseResult*       results   [[buffer(8)]],
    device atomic_uint*         err_buf   [[buffer(9)]],
    constant uint32_t&          num_jobs  [[buffer(10)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_jobs) return;
    LexCaseJob job = jobs[tid];
    FileGPUDesc fd = files[job.file_id];

    CaseEmitter em;
    em.code_out    = code_out;
    em.fixup_out   = fixup_out;
    em.adv_out     = adv_out;
    em.code_base   = job.code_base;
    em.code_cap    = job.code_cap;
    em.code_len    = 0u;
    em.fixup_base  = job.fixup_base;
    em.fixup_cap   = job.fixup_cap;
    em.fixup_len   = 0u;
    em.adv_base    = job.adv_base;
    em.adv_cap     = job.adv_cap;
    em.adv_len     = 0u;
    em.err         = TS_ERR_OK;
    em.num_lbls    = 0u;
    em.num_patches = 0u;

    uint32_t p = job.body_start;
    uint32_t end = job.body_end;

    ExprNode nodes[MAX_EXPR_NODES];

    while (p < end && em.err == TS_ERR_OK) {
        p = ts_skip_ws(src, p, end);
        if (p >= end) break;

        if (ts_match_lit(src, p, end, "if", 2u) && (p + 2u < end && !ts_is_ident_cont(src[p + 2u]))) {
            p += 2u;
            p = ts_skip_ws(src, p, end);
            if (p >= end || src[p] != '(') { em.err = TS_ERR_LEX_SYNTAX; break; }
            ++p;

            uint32_t node_cnt = 0u;
            uint32_t parse_err = TS_ERR_OK;
            int32_t root = parse_bool_expr(src, p, end, cr_descs, fd.cr_base, fd.cr_count, nodes, node_cnt, parse_err);
            if (root < 0 || parse_err != TS_ERR_OK) {
                em.err = (parse_err != TS_ERR_OK) ? parse_err : TS_ERR_LEX_SYNTAX;
                break;
            }

            int32_t l_after = em.new_lbl();
            emit_bool_expr(em, nodes, uint8_t(root), LBL_FALL, l_after);
            if (em.err != TS_ERR_OK) break;

            p = ts_skip_ws(src, p, end);
            if (p < end && src[p] == '{') {
                ++p;
                while (p < end && em.err == TS_ERR_OK) {
                    p = ts_skip_ws(src, p, end);
                    if (p < end && src[p] == '}') { ++p; break; }
                    if (!parse_and_emit_action(src, p, end, ht, fd.ht_base, fd.ht_mask, em)) break;
                }
            } else {
                parse_and_emit_action(src, p, end, ht, fd.ht_base, fd.ht_mask, em);
            }
            em.bind_lbl(l_after);
            em.resolve_local_patches();
            em.num_lbls = 0u;
            em.num_patches = 0u;
            continue;
        }

        if (ts_match_lit(src, p, end, "ADVANCE_MAP(", 12u)) {
            p += 12u;
            uint32_t pairs[MAX_ADV_PAIRS]; // packed: (target << 16) | key
            uint32_t npairs = 0u;

            while (p < end) {
                p = ts_skip_ws(src, p, end);
                if (p >= end) { em.err = TS_ERR_LEX_SYNTAX; break; }
                if (src[p] == ')') { ++p; break; }
                if (src[p] == ',') { ++p; continue; }

                int32_t key = 0;
                if (!ts_parse_char_or_int(src, p, end, key)) { em.err = TS_ERR_LEX_SYNTAX; break; }
                p = ts_skip_ws(src, p, end);
                if (p >= end || src[p] != ',') { em.err = TS_ERR_LEX_SYNTAX; break; }
                ++p;
                uint32_t st = 0u;
                if (!ts_parse_u32(src, p, end, st)) { em.err = TS_ERR_LEX_SYNTAX; break; }

                // Deduplicate keeping first occurrence (matches C linear scan)
                uint16_t k16 = uint16_t(key);
                bool dup = false;
                for (uint32_t i = 0u; i < npairs; ++i) {
                    if ((pairs[i] & 0xFFFFu) == uint32_t(k16)) { dup = true; break; }
                }
                if (!dup) {
                    if (npairs >= MAX_ADV_PAIRS) { em.err = TS_ERR_LEX_ADV_OVERFLOW; break; }
                    pairs[npairs++] = ((st & 0xFFFFu) << 16u) | uint32_t(k16);
                }
                p = ts_skip_ws(src, p, end);
                if (p < end && src[p] == ',') ++p;
            }
            p = ts_skip_ws(src, p, end);
            if (p < end && src[p] == ';') ++p;
            if (em.err != TS_ERR_OK) break;

            if (npairs <= 4u) {
                // Inline fast compares for tiny maps
                for (uint32_t i = 0u; i < npairs; ++i) {
                    uint32_t k = pairs[i] & 0xFFFFu;
                    uint32_t st = (pairs[i] >> 16u) & 0xFFFFu;
                    int32_t l_next = em.new_lbl();
                    em.emit_cmp_u32(REG_LOOK, k);
                    em.emit_bcond_lbl(COND_NE, l_next);
                    em.emit_action_advance(st, false);
                    em.bind_lbl(l_next);
                }
                em.resolve_local_patches();
                em.num_lbls = 0u;
                em.num_patches = 0u;
            } else {
                // Insertion-sort ascending by key for O(log N) binary search in _ts_adv_map
                for (uint32_t i = 1u; i < npairs; ++i) {
                    uint32_t cur = pairs[i];
                    uint32_t ck = cur & 0xFFFFu;
                    uint32_t j = i;
                    while (j > 0u && (pairs[j - 1u] & 0xFFFFu) > ck) {
                        pairs[j] = pairs[j - 1u];
                        --j;
                    }
                    pairs[j] = cur;
                }
                if (em.adv_len + npairs > em.adv_cap) {
                    em.err = TS_ERR_LEX_ADV_OVERFLOW;
                    break;
                }
                uint32_t tbl_rel_off = em.adv_len;
                for (uint32_t i = 0u; i < npairs; ++i) {
                    em.adv_out[em.adv_base + em.adv_len++] = pairs[i];
                }
                // Call _ts_adv_map(x0=&table, w1=npairs, w2=lookahead) -> w0 = target or -1
                em.add_fixup(em.code_len, FIXUP_ADRP_ADV_TABLE, tbl_rel_off, npairs);
                em.emit(enc_adrp(0u));
                em.add_fixup(em.code_len, FIXUP_ADD_ADV_TABLE, tbl_rel_off, npairs);
                em.emit(enc_add_imm_x(0u, 0u, 0u));
                em.emit(enc_movz_w(1u, npairs, 0u));
                em.emit(enc_mov_w(2u, REG_LOOK));
                em.add_fixup(em.code_len, FIXUP_BL_ADV_MAP);
                em.emit(enc_bl(0));
                // If w0 >= 0 (bit 31 == 0): state = w0; goto next_advance
                em.emit(enc_tbnz_w(0u, 31u, 3)); // skip next 2 insns (mov + b) -> land at +3
                em.emit(enc_mov_w(REG_STATE, 0u));
                em.add_fixup(em.code_len, FIXUP_B_NEXT_ADV);
                em.emit(enc_b(0));
            }
            continue;
        }

        // Plain statement: ADVANCE / SKIP / ACCEPT_TOKEN / END_STATE
        if (!parse_and_emit_action(src, p, end, ht, fd.ht_base, fd.ht_mask, em)) {
            break;
        }
    }

    em.resolve_local_patches();

    if (em.err != TS_ERR_OK) {
        ts_record_err(err_buf, em.err, job.file_id, p - fd.src_off);
    }

    results[tid].code_words  = em.code_len;
    results[tid].fixup_count = em.fixup_len;
    results[tid].adv_words   = em.adv_len;
    results[tid].error_code  = em.err;
}

//! Hand-written recursive-descent textual parser for `wz-ir` with precise
//! `(line, col)` diagnostics and 100% lossless round-trip with [`crate::print::print_module`].

use core::fmt;
use std::collections::HashMap;

use wz_target::{
    Arch, Arm64Features, CallingConv, CpuFeatures, OptLevel, TargetSpec, X86_64Features,
};

use crate::func::{
    Function, FunctionMeta, Linkage, RegionKind, StackSlot, ValueRange, Visibility,
};
use crate::ids::{BlockId, DataId, FuncId, InstId, RegionId, SlotId, ValueId};
use crate::inst::{
    AbiExt, AsmData, AsmOperandKind, AsmOptions, AtomicOrder, AtomicRmwOp, CallData, CallTarget,
    ConstData, EhAux, EhClause, FCmpPred, GlobalRef, ICmpPred, Inst, InstFlags, Opcode, ParamAttrs,
    ParamKind, RetAttrs, ShuffleMask, Signature, SwitchData, TrapCode, ValueFlags, ValueMeta,
};
use crate::module::{
    DataObject, DataReloc, DataRelocKind, DataSection, ExternFunc, FuncAlias, FuncEntry, Module,
};
use crate::types::{LaneType, TypeId, VecWidth};

/// Structured syntax or semantic-resolution error returned by [`parse_module`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParseError {
    /// 1-based source line number.
    pub line: usize,
    /// 1-based source column number.
    pub col: usize,
    /// Human-readable error message.
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "parse error at {}:{}: {}",
            self.line, self.col, self.message
        )
    }
}

impl std::error::Error for ParseError {}

// ===========================================================================
// Lexer
// ===========================================================================

#[derive(Clone, Debug, Eq, PartialEq)]
enum TokKind {
    Ident(String),
    Sym(String),   // @name or @"..."
    Local(String), // %name
    Str(String),   // "..."
    Int(String),   // 123, -45, 0x1a2b
    Float(String), // 1.5, -2.0e3
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    LAngle,
    RAngle,
    Comma,
    Colon,
    Eq,
    Arrow, // ->
    Dots,  // ...
    Plus,
    Minus,
    Eof,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokKind,
    line: usize,
    col: usize,
}

struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn err(&self, msg: impl Into<String>) -> ParseError {
        ParseError {
            line: self.line,
            col: self.col,
            message: msg.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.src.get(self.pos + offset).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(b)
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'#')
                || (self.peek() == Some(b'/') && self.peek_at(1) == Some(b'/'))
                || self.peek() == Some(b';')
            {
                while let Some(b) = self.bump() {
                    if b == b'\n' {
                        break;
                    }
                }
                continue;
            }
            break;
        }
    }

    fn read_quoted_string(&mut self) -> Result<String, ParseError> {
        let start_line = self.line;
        let start_col = self.col;
        debug_assert_eq!(self.bump(), Some(b'"'));
        let mut out = String::new();
        while let Some(b) = self.bump() {
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = self.bump().ok_or(ParseError {
                    line: start_line,
                    col: start_col,
                    message: "unterminated escape sequence in string literal".to_owned(),
                })?;
                match esc {
                    b'\\' => out.push('\\'),
                    b'"' => out.push('"'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'0' => out.push('\0'),
                    b'u' => {
                        if self.bump() != Some(b'{') {
                            return Err(self.err("expected '{' after \\u"));
                        }
                        let mut hex = String::new();
                        let mut closed = false;
                        while let Some(hb) = self.bump() {
                            if hb == b'}' {
                                closed = true;
                                break;
                            }
                            hex.push(hb as char);
                        }
                        if !closed {
                            return Err(self.err("unterminated \\u{...} escape (expected '}')"));
                        }
                        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                            return Err(self.err("invalid \\u{...} hex escape"));
                        }
                        let cp = u32::from_str_radix(&hex, 16)
                            .map_err(|_| self.err("invalid \\u{...} hex escape"))?;
                        let ch = char::from_u32(cp)
                            .ok_or_else(|| self.err("invalid unicode scalar in \\u{...}"))?;
                        out.push(ch);
                    }
                    other => {
                        return Err(
                            self.err(format!("unknown string escape '\\{}'", other as char))
                        );
                    }
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                // Multi-byte UTF-8 sequence: step back 1 and decode char from str slice
                self.pos -= 1;
                self.col -= 1;
                let rest = std::str::from_utf8(&self.src[self.pos..])
                    .map_err(|_| self.err("invalid UTF-8 in string literal"))?;
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("unexpected EOF"))?;
                self.pos += ch.len_utf8();
                self.col += 1;
                out.push(ch);
            }
        }
        Err(ParseError {
            line: start_line,
            col: start_col,
            message: "unterminated string literal".to_owned(),
        })
    }

    fn read_ident_bytes(&mut self, allow_dot: bool, allow_dash: bool) -> String {
        let start = self.pos;
        while let Some(b) = self.peek() {
            let ok = b.is_ascii_alphanumeric()
                || b == b'_'
                || b == b'$'
                || (allow_dot && b == b'.')
                || (allow_dash && b == b'-');
            if ok {
                self.bump();
            } else {
                break;
            }
        }
        String::from_utf8_lossy(&self.src[start..self.pos]).into_owned()
    }

    fn tokenize(mut self) -> Result<Vec<Token>, ParseError> {
        let mut tokens = Vec::new();
        loop {
            self.skip_ws_and_comments();
            let line = self.line;
            let col = self.col;
            let Some(b) = self.peek() else {
                tokens.push(Token {
                    kind: TokKind::Eof,
                    line,
                    col,
                });
                return Ok(tokens);
            };

            let kind = match b {
                b'(' => {
                    self.bump();
                    TokKind::LParen
                }
                b')' => {
                    self.bump();
                    TokKind::RParen
                }
                b'[' => {
                    self.bump();
                    TokKind::LBracket
                }
                b']' => {
                    self.bump();
                    TokKind::RBracket
                }
                b'{' => {
                    self.bump();
                    TokKind::LBrace
                }
                b'}' => {
                    self.bump();
                    TokKind::RBrace
                }
                b'<' => {
                    self.bump();
                    TokKind::LAngle
                }
                b'>' => {
                    self.bump();
                    TokKind::RAngle
                }
                b',' => {
                    self.bump();
                    TokKind::Comma
                }
                b':' => {
                    self.bump();
                    TokKind::Colon
                }
                b'=' => {
                    self.bump();
                    TokKind::Eq
                }
                b'+' => {
                    self.bump();
                    TokKind::Plus
                }
                b'-' => {
                    if self.peek_at(1) == Some(b'>') {
                        self.bump();
                        self.bump();
                        TokKind::Arrow
                    } else if self.peek_at(1).is_some_and(|c| c.is_ascii_digit()) {
                        self.read_number()?
                    } else {
                        self.bump();
                        TokKind::Minus
                    }
                }
                b'.' => {
                    if self.peek_at(1) == Some(b'.') && self.peek_at(2) == Some(b'.') {
                        self.bump();
                        self.bump();
                        self.bump();
                        TokKind::Dots
                    } else {
                        return Err(self.err("unexpected '.'"));
                    }
                }
                b'"' => TokKind::Str(self.read_quoted_string()?),
                b'@' => {
                    self.bump();
                    if self.peek() == Some(b'"') {
                        TokKind::Sym(self.read_quoted_string()?)
                    } else {
                        let name = self.read_ident_bytes(true, false);
                        if name.is_empty() {
                            return Err(self.err("expected symbol name after '@'"));
                        }
                        TokKind::Sym(name)
                    }
                }
                b'%' => {
                    self.bump();
                    let name = self.read_ident_bytes(false, false);
                    if name.is_empty() {
                        return Err(self.err("expected local name after '%'"));
                    }
                    TokKind::Local(name)
                }
                c if c.is_ascii_digit() => self.read_number()?,
                c if c.is_ascii_alphabetic() || c == b'_' => {
                    // Allow '.' inside identifiers for dotted opcodes like `const.i64`, `add.nsw`, `icmp.sgt`
                    // Stop before `...` or non-ident chars
                    let mut s = String::new();
                    while let Some(ch) = self.peek() {
                        if ch.is_ascii_alphanumeric() || ch == b'_' || ch == b'-' {
                            s.push(ch as char);
                            self.bump();
                        } else if ch == b'.'
                            && self
                                .peek_at(1)
                                .is_some_and(|n| n.is_ascii_alphanumeric() || n == b'_')
                        {
                            s.push('.');
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    TokKind::Ident(s)
                }
                other => {
                    return Err(self.err(format!("unexpected character '{}'", other as char)));
                }
            };
            tokens.push(Token { kind, line, col });
        }
    }

    fn read_number(&mut self) -> Result<TokKind, ParseError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.bump();
        }
        if self.peek() == Some(b'0') && matches!(self.peek_at(1), Some(b'x' | b'X')) {
            self.bump();
            self.bump();
            let hex_start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_hexdigit() || b == b'_' {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.pos == hex_start {
                return Err(self.err("expected hex digits after 0x"));
            }
            return Ok(TokKind::Int(
                String::from_utf8_lossy(&self.src[start..self.pos]).into_owned(),
            ));
        }

        let mut is_float = false;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.bump();
            } else {
                break;
            }
        }
        if self.peek() == Some(b'.') && self.peek_at(1).is_some_and(|c| c.is_ascii_digit()) {
            is_float = true;
            self.bump();
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.bump();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.bump();
            }
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        let s = String::from_utf8_lossy(&self.src[start..self.pos]).into_owned();
        if is_float {
            Ok(TokKind::Float(s))
        } else {
            Ok(TokKind::Int(s))
        }
    }
}

// ===========================================================================
// Intermediate AST for clean two-pass symbol / block / value resolution
// ===========================================================================

enum ParsedGlobalRef {
    Data(String),
    Func(String),
}

struct ParsedReloc {
    offset: u32,
    target: ParsedGlobalRef,
    addend: i64,
    kind: DataRelocKind,
    line: usize,
    col: usize,
}

struct ParsedData {
    name: String,
    align: u32,
    section: DataSection,
    linkage: Linkage,
    visibility: Visibility,
    writable: bool,
    bytes: Vec<u8>,
    relocs: Vec<ParsedReloc>,
}

struct ParsedExtern {
    name: String,
    sig: Signature,
    linkage: Linkage,
    visibility: Visibility,
}

struct ParsedAlias {
    name: String,
    target: String,
    linkage: Linkage,
    visibility: Visibility,
    line: usize,
    col: usize,
}

enum ParsedDecl {
    Extern(ParsedExtern),
    Func(Box<ParsedFunc>),
}

struct ParsedSlot {
    local_name: String,
    slot: StackSlot,
}

enum ParsedRegionKind {
    Loop {
        header: String,
        latches: Vec<String>,
        depth: u16,
    },
    Cold,
    EhScope {
        pad_block: Option<String>,
        pad_pos: usize,
        pad_raw: Option<u32>,
        is_funclet: bool,
    },
}

struct ParsedRegion {
    name: String,
    parent: Option<String>,
    kind: ParsedRegionKind,
    line: usize,
    col: usize,
}

struct ParsedBranchWeight {
    block: String,
    true_weight: u32,
    false_weight: u32,
    line: usize,
    col: usize,
}

struct ParsedValueRange {
    val: String,
    range: ValueRange,
    line: usize,
    col: usize,
}

struct ParsedParamDeref {
    param_idx: u32,
    bytes: u32,
    align: u32,
}

enum ParsedCallTarget {
    Direct(String),
    Indirect(Signature),
}

enum ParsedEhClause {
    Catch(ParsedGlobalRef),
    CatchAll,
    Filter(Vec<ParsedGlobalRef>),
}

enum ParsedAsmOp {
    In {
        constraint: String,
        value: String,
    },
    Out {
        constraint: String,
        ty: TypeId,
    },
    InOut {
        constraint: String,
        in_value: String,
        out_ty: TypeId,
    },
    LateOut {
        constraint: String,
        ty: TypeId,
    },
    InLateOut {
        constraint: String,
        in_value: String,
        out_ty: TypeId,
    },
    Sym(ParsedGlobalRef),
    Const(i128),
}

enum ParsedInstBody {
    ConstInt(u128),
    ConstFloat(u128),
    ConstZero,
    ConstUndef,
    ConstPoison,
    ConstVec(Vec<u8>),
    Phi(Vec<(String, String)>),
    ExtractResult(String, u16),
    Jump(String),
    Branch(String, String, String),
    Switch(String, String, Vec<(u128, String)>),
    Return(Vec<String>),
    Unreachable,
    Trap(TrapCode),
    Call {
        op: Opcode,
        target: ParsedCallTarget,
        callee_ptr: Option<String>,
        args: Vec<String>,
        normal_bb: Option<String>,
        unwind_bb: Option<String>,
        fixed_arg_count: Option<u16>,
        funclet: Option<String>,
    },
    LandingPad {
        personality: String,
        is_cleanup: bool,
        clauses: Vec<ParsedEhClause>,
    },
    Resume(String),
    CatchSwitch {
        parent_pad: Option<String>,
        handlers: Vec<String>,
        unwind_dest: Option<String>,
    },
    CatchPad {
        switch_token: String,
        args: Vec<String>,
    },
    CleanupPad {
        parent_pad: Option<String>,
        args: Vec<String>,
    },
    CatchRet(String, String),
    CleanupRet(String, Option<String>),
    ValOps {
        op: Opcode,
        flags: InstFlags,
        aux: u16,
        vals: Vec<String>,
    },
    SlotOp(Opcode, String),
    GlobalAddr(ParsedGlobalRef),
    MemLoad {
        op: Opcode,
        flags: InstFlags,
        aux: u16,
        ptr: String,
        align: u32,
    },
    MemStore {
        op: Opcode,
        flags: InstFlags,
        aux: u16,
        ptr: String,
        val: String,
        align: u32,
    },
    MemBulk {
        op: Opcode,
        flags: InstFlags,
        a: String,
        b: String,
        c: String,
        align: u32,
    },
    AtomicCmpXchg {
        flags: InstFlags,
        aux: u16,
        ptr: String,
        expected: String,
        desired: String,
        align: u32,
    },
    Fence {
        flags: InstFlags,
        aux: u16,
    },
    VecShuffle(String, String, Vec<u8>),
    VecMaskedLoad {
        ptr: String,
        mask: String,
        passthru: String,
        align: u32,
    },
    VecMaskedStore {
        ptr: String,
        mask: String,
        val: String,
        align: u32,
    },
    InlineAsm {
        template: String,
        operands: Vec<ParsedAsmOp>,
        clobbers: Vec<String>,
        options: AsmOptions,
    },
}

struct ParsedInst {
    result: Option<(String, TypeId, ValueFlags)>,
    body: ParsedInstBody,
    line: usize,
    col: usize,
}

struct ParsedBlock {
    name: String,
    region: Option<String>,
    cold: bool,
    insts: Vec<ParsedInst>,
    line: usize,
    col: usize,
}

struct ParsedFunc {
    name: String,
    params: Vec<(String, TypeId, ValueFlags)>,
    sig: Signature,
    opt_level: OptLevel,
    cold: bool,
    inline_hint: bool,
    no_inline: bool,
    always_inline: bool,
    linkage: Linkage,
    visibility: Visibility,
    address_significant: bool,
    personality: Option<String>,
    features: Option<CpuFeatures>,
    slots: Vec<ParsedSlot>,
    regions: Vec<ParsedRegion>,
    branch_weights: Vec<ParsedBranchWeight>,
    value_ranges: Vec<ParsedValueRange>,
    param_deref: Vec<ParsedParamDeref>,
    blocks: Vec<ParsedBlock>,
    line: usize,
    col: usize,
}

// ===========================================================================
// Recursive-Descent Parser
// ===========================================================================

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

struct ParsedModuleAst {
    target: TargetSpec,
    global_asm: Vec<String>,
    datas: Vec<ParsedData>,
    decls: Vec<ParsedDecl>,
    aliases: Vec<ParsedAlias>,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn cur(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_kind(&self) -> &TokKind {
        &self.cur().kind
    }

    fn peek_next_kind(&self) -> &TokKind {
        &self.tokens[(self.pos + 1).min(self.tokens.len() - 1)].kind
    }

    fn bump(&mut self) -> Token {
        let tok = self.cur().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn err(&self, msg: impl Into<String>) -> ParseError {
        let t = self.cur();
        ParseError {
            line: t.line,
            col: t.col,
            message: msg.into(),
        }
    }

    fn err_at(&self, line: usize, col: usize, msg: impl Into<String>) -> ParseError {
        ParseError {
            line,
            col,
            message: msg.into(),
        }
    }

    fn expect(&mut self, expected: &TokKind) -> Result<Token, ParseError> {
        if self.peek_kind() == expected {
            Ok(self.bump())
        } else {
            Err(self.err(format!(
                "expected {expected:?}, found {:?}",
                self.peek_kind()
            )))
        }
    }

    fn expect_ident(&mut self) -> Result<String, ParseError> {
        match self.bump() {
            Token {
                kind: TokKind::Ident(s),
                ..
            } => Ok(s),
            other => Err(self.err_at(
                other.line,
                other.col,
                format!("expected identifier, found {:?}", other.kind),
            )),
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<(), ParseError> {
        let t = self.cur().clone();
        match &t.kind {
            TokKind::Ident(s) if s == kw => {
                self.bump();
                Ok(())
            }
            _ => Err(self.err_at(
                t.line,
                t.col,
                format!("expected keyword '{kw}', found {:?}", t.kind),
            )),
        }
    }

    fn try_kw(&mut self, kw: &str) -> bool {
        if matches!(self.peek_kind(), TokKind::Ident(s) if s == kw) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect_sym(&mut self) -> Result<String, ParseError> {
        match self.bump() {
            Token {
                kind: TokKind::Sym(s),
                ..
            } => Ok(s),
            other => Err(self.err_at(
                other.line,
                other.col,
                format!("expected @symbol, found {:?}", other.kind),
            )),
        }
    }

    fn expect_local(&mut self) -> Result<String, ParseError> {
        match self.bump() {
            Token {
                kind: TokKind::Local(s),
                ..
            } => Ok(s),
            other => Err(self.err_at(
                other.line,
                other.col,
                format!("expected %local, found {:?}", other.kind),
            )),
        }
    }

    fn expect_str(&mut self) -> Result<String, ParseError> {
        match self.bump() {
            Token {
                kind: TokKind::Str(s),
                ..
            } => Ok(s),
            other => Err(self.err_at(
                other.line,
                other.col,
                format!("expected string literal, found {:?}", other.kind),
            )),
        }
    }

    fn expect_u128(&mut self) -> Result<u128, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(ref s) => parse_u128_literal(s)
                .ok_or_else(|| self.err_at(tok.line, tok.col, format!("invalid integer '{s}'"))),
            _ => Err(self.err_at(
                tok.line,
                tok.col,
                format!("expected integer literal, found {:?}", tok.kind),
            )),
        }
    }

    fn expect_i128(&mut self) -> Result<i128, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(ref s) => parse_i128_literal(s).ok_or_else(|| {
                self.err_at(tok.line, tok.col, format!("invalid signed integer '{s}'"))
            }),
            _ => Err(self.err_at(
                tok.line,
                tok.col,
                format!("expected integer literal, found {:?}", tok.kind),
            )),
        }
    }

    fn expect_u32(&mut self) -> Result<u32, ParseError> {
        let t = self.cur().clone();
        let v = self.expect_u128()?;
        u32::try_from(v)
            .map_err(|_| self.err_at(t.line, t.col, format!("integer {v} overflows u32")))
    }

    fn expect_u16(&mut self) -> Result<u16, ParseError> {
        let t = self.cur().clone();
        let v = self.expect_u128()?;
        u16::try_from(v)
            .map_err(|_| self.err_at(t.line, t.col, format!("integer {v} overflows u16")))
    }

    fn expect_u8(&mut self) -> Result<u8, ParseError> {
        let t = self.cur().clone();
        let v = self.expect_u128()?;
        u8::try_from(v).map_err(|_| self.err_at(t.line, t.col, format!("integer {v} overflows u8")))
    }

    fn expect_bool(&mut self) -> Result<bool, ParseError> {
        let t = self.cur().clone();
        let s = self.expect_ident()?;
        match s.as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(self.err_at(t.line, t.col, format!("expected bool, found '{s}'"))),
        }
    }

    fn parse_type(&mut self) -> Result<TypeId, ParseError> {
        self.parse_type_inner(0)
    }

    fn parse_type_inner(&mut self, depth: u8) -> Result<TypeId, ParseError> {
        let t = self.cur().clone();
        if *self.peek_kind() == TokKind::LParen {
            if depth >= 1 {
                return Err(self.err_at(t.line, t.col, "nested pair types are not supported"));
            }
            self.bump();
            let a = self.parse_type_inner(depth + 1)?;
            self.expect(&TokKind::Comma)?;
            let b = self.parse_type_inner(depth + 1)?;
            if *self.peek_kind() == TokKind::Comma {
                let mut elems = vec![a, b];
                while *self.peek_kind() == TokKind::Comma {
                    self.bump();
                    elems.push(self.parse_type_inner(depth + 1)?);
                }
                self.expect(&TokKind::RParen)?;
                if (elems.len() == 3 || elems.len() == 4)
                    && elems.iter().all(|&e| e == elems[0])
                    && let Some(mt) = TypeId::multi(elems[0], elems.len() as u8)
                {
                    return Ok(mt);
                }
                return Err(self.err_at(
                    t.line,
                    t.col,
                    format!("invalid multi-return tuple type ({elems:?})"),
                ));
            }
            self.expect(&TokKind::RParen)?;
            return TypeId::pair(a, b).ok_or_else(|| {
                self.err_at(t.line, t.col, format!("invalid pair type ({a}, {b})"))
            });
        }
        let name = self.expect_ident()?;
        match name.as_str() {
            "void" => Ok(TypeId::VOID),
            "i1" => Ok(TypeId::I1),
            "i8" => Ok(TypeId::I8),
            "i16" => Ok(TypeId::I16),
            "i32" => Ok(TypeId::I32),
            "i64" => Ok(TypeId::I64),
            "i128" => Ok(TypeId::I128),
            "f16" => Ok(TypeId::F16),
            "f32" => Ok(TypeId::F32),
            "f64" => Ok(TypeId::F64),
            "f128" => Ok(TypeId::F128),
            "ptr" => Ok(TypeId::PTR),
            "token" => Ok(TypeId::TOKEN),
            "v128" | "v256" | "v512" => {
                let width = match name.as_str() {
                    "v128" => VecWidth::V128,
                    "v256" => VecWidth::V256,
                    _ => VecWidth::V512,
                };
                self.expect(&TokKind::LAngle)?;
                let lane_tok = self.cur().clone();
                let lane_name = self.expect_ident()?;
                let lane = parse_lane_type(&lane_name).ok_or_else(|| {
                    self.err_at(
                        lane_tok.line,
                        lane_tok.col,
                        format!("invalid vector lane type '{lane_name}'"),
                    )
                })?;
                self.expect(&TokKind::RAngle)?;
                Ok(TypeId::vec(width, lane))
            }
            _ => Err(self.err_at(t.line, t.col, format!("unknown type '{name}'"))),
        }
    }

    /// Parses an optional `-> T [ext]` / `-> [T [ext], T [ext]]` return clause.
    fn parse_returns(&mut self) -> Result<(Vec<TypeId>, Vec<RetAttrs>), ParseError> {
        if *self.peek_kind() != TokKind::Arrow {
            return Ok((Vec::new(), Vec::new()));
        }
        self.bump();
        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            let mut rets = Vec::new();
            let mut attrs = Vec::new();
            if *self.peek_kind() != TokKind::RBracket {
                loop {
                    rets.push(self.parse_type()?);
                    attrs.push(RetAttrs {
                        ext: self.parse_abi_ext()?,
                    });
                    if *self.peek_kind() == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
            Ok((rets, canonical_ret_attrs(attrs)))
        } else {
            let ty_tok = self.cur().clone();
            let ty = self.parse_type()?;
            let ext = self.parse_abi_ext()?;
            if ty.is_void() {
                if ext != AbiExt::None {
                    return Err(self.err_at(
                        ty_tok.line,
                        ty_tok.col,
                        "void return cannot carry an extension attribute",
                    ));
                }
                Ok((Vec::new(), Vec::new()))
            } else {
                Ok((vec![ty], canonical_ret_attrs(vec![RetAttrs { ext }])))
            }
        }
    }

    /// Parses an optional single `zext` / `sext` keyword.
    fn parse_abi_ext(&mut self) -> Result<AbiExt, ParseError> {
        let mut ext = AbiExt::None;
        while let TokKind::Ident(kw) = self.peek_kind() {
            let new = match kw.as_str() {
                "zext" => AbiExt::Zext,
                "sext" => AbiExt::Sext,
                _ => break,
            };
            let t = self.bump();
            if ext != AbiExt::None {
                return Err(self.err_at(t.line, t.col, "duplicate extension attribute"));
            }
            ext = new;
        }
        Ok(ext)
    }

    /// Parses optional parameter ABI attributes following a parameter type:
    /// `sret` | `byval(size, align)` then optional `zext` | `sext`.
    fn parse_param_attrs(&mut self) -> Result<ParamAttrs, ParseError> {
        let mut attrs = ParamAttrs::PLAIN;
        let mut kind_set = false;
        while let TokKind::Ident(kw) = self.peek_kind() {
            let kind = match kw.as_str() {
                "sret" => {
                    self.bump();
                    ParamKind::SRet
                }
                "byval" => {
                    self.bump();
                    self.expect(&TokKind::LParen)?;
                    let size = self.expect_u32()?;
                    self.expect(&TokKind::Comma)?;
                    let align = self.expect_u32()?;
                    self.expect(&TokKind::RParen)?;
                    ParamKind::ByVal { size, align }
                }
                _ => break,
            };
            if kind_set {
                let t = self.cur().clone();
                return Err(self.err_at(t.line, t.col, "conflicting parameter kind attributes"));
            }
            kind_set = true;
            attrs.kind = kind;
        }
        attrs.ext = self.parse_abi_ext()?;
        Ok(attrs)
    }

    fn parse_features(&mut self, arch: Arch) -> Result<CpuFeatures, ParseError> {
        self.expect(&TokKind::LBracket)?;
        let mut names = Vec::new();
        if *self.peek_kind() != TokKind::RBracket {
            loop {
                let tok = self.cur().clone();
                let ident = self.expect_ident()?;
                names.push((ident, tok.line, tok.col));
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RBracket)?;
        match arch {
            Arch::AArch64 => {
                let mut f = Arm64Features::default();
                for (name, line, col) in names {
                    match name.as_str() {
                        "neon" => f.neon = true,
                        "dotprod" => f.dotprod = true,
                        "lse" => f.lse = true,
                        "fp16" => f.fp16 = true,
                        "crc" => f.crc = true,
                        "sha2" => f.sha2 = true,
                        "rcpc" => f.rcpc = true,
                        _ => {
                            return Err(self.err_at(
                                line,
                                col,
                                format!("unknown AArch64 feature '{name}'"),
                            ));
                        }
                    }
                }
                Ok(CpuFeatures::AArch64(f))
            }
            Arch::X86_64 => {
                let mut f = X86_64Features::default();
                for (name, line, col) in names {
                    match name.as_str() {
                        "sse3" => f.sse3 = true,
                        "ssse3" => f.ssse3 = true,
                        "sse41" | "sse4.1" => f.sse41 = true,
                        "sse42" | "sse4.2" => f.sse42 = true,
                        "popcnt" => f.popcnt = true,
                        "bmi1" => f.bmi1 = true,
                        "bmi2" => f.bmi2 = true,
                        "lzcnt" => f.lzcnt = true,
                        "f16c" => f.f16c = true,
                        "avx" => f.avx = true,
                        "avx2" => f.avx2 = true,
                        "fma" => f.fma = true,
                        "avx512f" => f.avx512f = true,
                        "avx512bw" => f.avx512bw = true,
                        "avx512dq" => f.avx512dq = true,
                        "avx512vl" => f.avx512vl = true,
                        "avx512vbmi" => f.avx512vbmi = true,
                        "avx512vpopcntdq" => f.avx512vpopcntdq = true,
                        "xsave_xgetbv" | "xsave" | "xgetbv" => f.xsave_xgetbv = true,
                        _ => {
                            return Err(self.err_at(
                                line,
                                col,
                                format!("unknown x86_64 feature '{name}'"),
                            ));
                        }
                    }
                }
                Ok(CpuFeatures::X86_64(f))
            }
        }
    }

    fn parse_global_ref(&mut self) -> Result<ParsedGlobalRef, ParseError> {
        let t = self.cur().clone();
        let kind = self.expect_ident()?;
        self.expect(&TokKind::Colon)?;
        let sym = self.expect_sym()?;
        match kind.as_str() {
            "data" => Ok(ParsedGlobalRef::Data(sym)),
            "func" => Ok(ParsedGlobalRef::Func(sym)),
            _ => Err(self.err_at(
                t.line,
                t.col,
                format!("expected 'data:' or 'func:', found '{kind}'"),
            )),
        }
    }

    fn parse_value_flags(&mut self) -> Result<ValueFlags, ParseError> {
        if *self.peek_kind() != TokKind::LBracket {
            return Ok(ValueFlags::NONE);
        }
        self.bump();
        let mut flags = ValueFlags::NONE;
        while *self.peek_kind() != TokKind::RBracket {
            let t = self.cur().clone();
            let kw = self.expect_ident()?;
            let bit = match kw.as_str() {
                "dead" => ValueFlags::IS_DEAD,
                "nonnull" => ValueFlags::NON_NULL,
                "noundef" => ValueFlags::NO_UNDEF,
                "zext" => ValueFlags::ZERO_EXT,
                "sext" => ValueFlags::SIGN_EXT,
                "const" => ValueFlags::CONST,
                "noalias" => ValueFlags::NO_ALIAS,
                "readonly" => ValueFlags::READ_ONLY,
                _ => {
                    return Err(self.err_at(t.line, t.col, format!("unknown value flag '{kw}'")));
                }
            };
            flags = flags.union(bit);
        }
        self.expect(&TokKind::RBracket)?;
        Ok(flags)
    }

    fn parse_sig_inline(&mut self) -> Result<Signature, ParseError> {
        self.expect_kw("sig")?;
        self.expect(&TokKind::LParen)?;
        self.expect(&TokKind::LParen)?;
        let mut params = Vec::new();
        let mut param_attrs = Vec::new();
        let mut variadic = false;
        if *self.peek_kind() != TokKind::RParen {
            loop {
                if *self.peek_kind() == TokKind::Dots {
                    self.bump();
                    variadic = true;
                    break;
                }
                params.push(self.parse_type()?);
                param_attrs.push(self.parse_param_attrs()?);
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RParen)?;
        let (returns, ret_attrs) = self.parse_returns()?;
        self.expect_kw("cc")?;
        self.expect(&TokKind::Eq)?;
        let cc_tok = self.cur().clone();
        let cc_str = self.expect_ident()?;
        let calling_conv = parse_cc(&cc_str).ok_or_else(|| {
            self.err_at(
                cc_tok.line,
                cc_tok.col,
                format!("unknown calling conv '{cc_str}'"),
            )
        })?;
        self.expect(&TokKind::RParen)?;
        Ok(Signature {
            params,
            returns,
            calling_conv,
            variadic,
            param_attrs: canonical_param_attrs(param_attrs),
            ret_attrs,
        })
    }

    fn parse_module_ast(&mut self) -> Result<ParsedModuleAst, ParseError> {
        self.expect_kw("target")?;
        self.expect(&TokKind::Eq)?;
        let t_tok = self.cur().clone();
        let triple = self.expect_str()?;
        let mut target = TargetSpec::parse(&triple)
            .map_err(|e| self.err_at(t_tok.line, t_tok.col, e.to_string()))?;

        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            self.expect_kw("features")?;
            self.expect(&TokKind::Eq)?;
            let feats = self.parse_features(target.arch)?;
            target = target
                .with_features(feats)
                .map_err(|e| self.err_at(t_tok.line, t_tok.col, e.to_string()))?;
            self.expect(&TokKind::RBracket)?;
        }

        let mut global_asm = Vec::new();
        let mut datas = Vec::new();
        let mut decls = Vec::new();
        let mut aliases = Vec::new();

        while *self.peek_kind() != TokKind::Eof {
            let t = self.cur().clone();
            let kw = self.expect_ident()?;
            match kw.as_str() {
                "global_asm" => {
                    global_asm.push(self.expect_str()?);
                }
                "data" => {
                    datas.push(self.parse_data()?);
                }
                "extern" => {
                    self.expect_kw("func")?;
                    decls.push(ParsedDecl::Extern(self.parse_extern()?));
                }
                "func" => {
                    decls.push(ParsedDecl::Func(Box::new(self.parse_func(
                        target.arch,
                        t.line,
                        t.col,
                    )?)));
                }
                "alias" => {
                    aliases.push(self.parse_alias(t.line, t.col)?);
                }
                _ => {
                    return Err(self.err_at(
                        t.line,
                        t.col,
                        format!("unexpected top-level item '{kw}'"),
                    ));
                }
            }
        }
        Ok(ParsedModuleAst {
            target,
            global_asm,
            datas,
            decls,
            aliases,
        })
    }

    fn parse_data(&mut self) -> Result<ParsedData, ParseError> {
        let name = self.expect_sym()?;
        self.expect_kw("align")?;
        let align = self.expect_u32()?;
        let sec_tok = self.cur().clone();
        let sec_str = self.expect_ident()?;
        let section = DataSection::parse(&sec_str).ok_or_else(|| {
            self.err_at(
                sec_tok.line,
                sec_tok.col,
                format!("unknown data section '{sec_str}'"),
            )
        })?;
        let mut linkage = Linkage::External;
        let mut visibility = Visibility::Default;
        let mut writable = !matches!(section, DataSection::Rodata);

        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let ktok = self.cur().clone();
                let key = self.expect_ident()?;
                self.expect(&TokKind::Eq)?;
                match key.as_str() {
                    "linkage" => {
                        let v = self.expect_ident()?;
                        linkage = Linkage::parse(&v).ok_or_else(|| {
                            self.err_at(ktok.line, ktok.col, format!("unknown linkage '{v}'"))
                        })?;
                    }
                    "vis" => {
                        let v = self.expect_ident()?;
                        visibility = Visibility::parse(&v).ok_or_else(|| {
                            self.err_at(ktok.line, ktok.col, format!("unknown visibility '{v}'"))
                        })?;
                    }
                    "writable" => {
                        writable = self.expect_bool()?;
                    }
                    _ => {
                        return Err(self.err_at(
                            ktok.line,
                            ktok.col,
                            format!("unknown data attribute '{key}'"),
                        ));
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }

        self.expect(&TokKind::Eq)?;
        self.expect(&TokKind::LBracket)?;
        let mut bytes = Vec::new();
        if *self.peek_kind() != TokKind::RBracket {
            loop {
                bytes.push(self.expect_u8()?);
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RBracket)?;

        let mut relocs = Vec::new();
        if self.try_kw("relocs") {
            self.expect(&TokKind::LBracket)?;
            if *self.peek_kind() != TokKind::RBracket {
                loop {
                    let rt = self.cur().clone();
                    let offset = self.expect_u32()?;
                    self.expect(&TokKind::Arrow)?;
                    let target = self.parse_global_ref()?;
                    let addend = if *self.peek_kind() == TokKind::Plus {
                        self.bump();
                        let v = self.expect_u128()?;
                        i64::try_from(v).map_err(|_| {
                            self.err_at(rt.line, rt.col, "reloc addend overflows i64")
                        })?
                    } else if *self.peek_kind() == TokKind::Minus {
                        self.bump();
                        let v = self.expect_u128()?;
                        const MIN_ABS: u128 = (i64::MIN as u64) as u128;
                        if v > MIN_ABS {
                            return Err(self.err_at(rt.line, rt.col, "reloc addend overflows i64"));
                        }
                        if v == MIN_ABS { i64::MIN } else { -(v as i64) }
                    } else {
                        0
                    };
                    let kind = match self.peek_kind() {
                        TokKind::Sym(tag) if tag == "imgrel32" => {
                            self.bump();
                            DataRelocKind::ImgRel32
                        }
                        TokKind::Sym(tag) if tag == "absptr" => {
                            self.bump();
                            DataRelocKind::AbsPtr
                        }
                        _ => DataRelocKind::AbsPtr,
                    };
                    relocs.push(ParsedReloc {
                        offset,
                        target,
                        addend,
                        kind,
                        line: rt.line,
                        col: rt.col,
                    });
                    if *self.peek_kind() == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }

        Ok(ParsedData {
            name,
            align,
            section,
            linkage,
            visibility,
            writable,
            bytes,
            relocs,
        })
    }

    fn parse_extern(&mut self) -> Result<ParsedExtern, ParseError> {
        let name = self.expect_sym()?;
        self.expect(&TokKind::LParen)?;
        let mut params = Vec::new();
        let mut param_attrs = Vec::new();
        let mut variadic = false;
        if *self.peek_kind() != TokKind::RParen {
            loop {
                if *self.peek_kind() == TokKind::Dots {
                    self.bump();
                    variadic = true;
                    break;
                }
                params.push(self.parse_type()?);
                param_attrs.push(self.parse_param_attrs()?);
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RParen)?;
        let (returns, ret_attrs) = self.parse_returns()?;
        let mut cc = CallingConv::C;
        let mut linkage = Linkage::External;
        let mut visibility = Visibility::Default;

        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let kt = self.cur().clone();
                let key = self.expect_ident()?;
                self.expect(&TokKind::Eq)?;
                match key.as_str() {
                    "cc" => {
                        let v = self.expect_ident()?;
                        cc = parse_cc(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown calling conv '{v}'"))
                        })?;
                    }
                    "linkage" => {
                        let v = self.expect_ident()?;
                        linkage = Linkage::parse(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown linkage '{v}'"))
                        })?;
                    }
                    "vis" => {
                        let v = self.expect_ident()?;
                        visibility = Visibility::parse(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown visibility '{v}'"))
                        })?;
                    }
                    _ => {
                        return Err(self.err_at(
                            kt.line,
                            kt.col,
                            format!("unknown extern attribute '{key}'"),
                        ));
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }

        Ok(ParsedExtern {
            name,
            sig: Signature {
                params,
                returns,
                calling_conv: cc,
                variadic,
                param_attrs: canonical_param_attrs(param_attrs),
                ret_attrs,
            },
            linkage,
            visibility,
        })
    }

    fn parse_alias(&mut self, line: usize, col: usize) -> Result<ParsedAlias, ParseError> {
        let name = self.expect_sym()?;
        self.expect(&TokKind::Eq)?;
        let target = self.expect_sym()?;
        let mut linkage = Linkage::External;
        let mut visibility = Visibility::Default;

        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let kt = self.cur().clone();
                let key = self.expect_ident()?;
                self.expect(&TokKind::Eq)?;
                match key.as_str() {
                    "linkage" => {
                        let v = self.expect_ident()?;
                        linkage = Linkage::parse(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown linkage '{v}'"))
                        })?;
                    }
                    "vis" => {
                        let v = self.expect_ident()?;
                        visibility = Visibility::parse(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown visibility '{v}'"))
                        })?;
                    }
                    _ => {
                        return Err(self.err_at(
                            kt.line,
                            kt.col,
                            format!("unknown alias attribute '{key}'"),
                        ));
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }

        Ok(ParsedAlias {
            name,
            target,
            linkage,
            visibility,
            line,
            col,
        })
    }

    fn parse_func(
        &mut self,
        arch: Arch,
        line: usize,
        col: usize,
    ) -> Result<ParsedFunc, ParseError> {
        let name = self.expect_sym()?;
        self.expect(&TokKind::LParen)?;
        let mut params = Vec::new();
        let mut param_tys = Vec::new();
        let mut param_attrs = Vec::new();
        let mut variadic = false;
        if *self.peek_kind() != TokKind::RParen {
            loop {
                if *self.peek_kind() == TokKind::Dots {
                    self.bump();
                    variadic = true;
                    break;
                }
                let pname = self.expect_local()?;
                self.expect(&TokKind::Colon)?;
                let ty = self.parse_type()?;
                param_attrs.push(self.parse_param_attrs()?);
                let vflags = self.parse_value_flags()?;
                params.push((pname, ty, vflags));
                param_tys.push(ty);
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RParen)?;
        let (returns, ret_attrs) = self.parse_returns()?;

        let mut opt_level = OptLevel::Default;
        let mut calling_conv = CallingConv::Rust;
        let mut cold = false;
        let mut inline_hint = false;
        let mut no_inline = false;
        let mut always_inline = false;
        let mut linkage = Linkage::External;
        let mut visibility = Visibility::Default;
        let mut address_significant = true;
        let mut personality = None;
        let mut features = None;

        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let kt = self.cur().clone();
                let key = self.expect_ident()?;
                self.expect(&TokKind::Eq)?;
                match key.as_str() {
                    "opt" => {
                        let v = self.expect_ident()?;
                        opt_level = OptLevel::parse(&v).map_err(|_| {
                            self.err_at(kt.line, kt.col, format!("unknown opt level '{v}'"))
                        })?;
                    }
                    "cc" => {
                        let v = self.expect_ident()?;
                        calling_conv = parse_cc(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown calling conv '{v}'"))
                        })?;
                    }
                    "cold" => cold = self.expect_bool()?,
                    "inline_hint" => inline_hint = self.expect_bool()?,
                    "no_inline" => no_inline = self.expect_bool()?,
                    "always_inline" => always_inline = self.expect_bool()?,
                    "linkage" => {
                        let v = self.expect_ident()?;
                        linkage = Linkage::parse(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown linkage '{v}'"))
                        })?;
                    }
                    "vis" => {
                        let v = self.expect_ident()?;
                        visibility = Visibility::parse(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown visibility '{v}'"))
                        })?;
                    }
                    "addr_sig" => address_significant = self.expect_bool()?,
                    "personality" => personality = Some(self.expect_sym()?),
                    "features" => features = Some(self.parse_features(arch)?),
                    _ => {
                        return Err(self.err_at(
                            kt.line,
                            kt.col,
                            format!("unknown function attribute '{key}'"),
                        ));
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }

        self.expect(&TokKind::LBrace)?;

        let mut slots = Vec::new();
        let mut regions = Vec::new();
        let mut branch_weights = Vec::new();
        let mut value_ranges = Vec::new();
        let mut param_deref = Vec::new();
        let mut blocks = Vec::new();

        // Header declarations: slot / region / branch_weight / value_range / param_deref
        while *self.peek_kind() != TokKind::RBrace {
            if matches!(self.peek_kind(), TokKind::Ident(s) if s == "slot")
                && matches!(self.peek_next_kind(), TokKind::Local(_))
            {
                self.bump();
                slots.push(self.parse_slot()?);
            } else if matches!(self.peek_kind(), TokKind::Ident(s) if s == "region")
                && matches!(self.peek_next_kind(), TokKind::Ident(_))
            {
                let rt = self.bump();
                regions.push(self.parse_region(rt.line, rt.col)?);
            } else if matches!(self.peek_kind(), TokKind::Ident(s) if s == "branch_weight")
                && matches!(self.peek_next_kind(), TokKind::Ident(_))
            {
                let bt = self.bump();
                branch_weights.push(self.parse_branch_weight(bt.line, bt.col)?);
            } else if matches!(self.peek_kind(), TokKind::Ident(s) if s == "value_range")
                && matches!(self.peek_next_kind(), TokKind::Local(_))
            {
                let vt = self.bump();
                value_ranges.push(self.parse_value_range(vt.line, vt.col)?);
            } else if matches!(self.peek_kind(), TokKind::Ident(s) if s == "param_deref")
                && matches!(self.peek_next_kind(), TokKind::Int(_))
            {
                self.bump();
                param_deref.push(self.parse_param_deref()?);
            } else {
                break;
            }
        }

        // Basic blocks
        while *self.peek_kind() != TokKind::RBrace {
            blocks.push(self.parse_block()?);
        }
        self.expect(&TokKind::RBrace)?;

        Ok(ParsedFunc {
            name,
            params,
            sig: Signature {
                params: param_tys,
                returns,
                calling_conv,
                variadic,
                param_attrs: canonical_param_attrs(param_attrs),
                ret_attrs,
            },
            opt_level,
            cold,
            inline_hint,
            no_inline,
            always_inline,
            linkage,
            visibility,
            address_significant,
            personality,
            features,
            slots,
            regions,
            branch_weights,
            value_ranges,
            param_deref,
            blocks,
            line,
            col,
        })
    }

    fn parse_slot(&mut self) -> Result<ParsedSlot, ParseError> {
        let local_name = self.expect_local()?;
        self.expect(&TokKind::Colon)?;
        self.expect_kw("size")?;
        let size = self.expect_u32()?;
        self.expect(&TokKind::Comma)?;
        self.expect_kw("align")?;
        let align = self.expect_u32()?;
        let mut addr_taken = false;
        let mut name = None;
        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let kt = self.cur().clone();
                let key = self.expect_ident()?;
                self.expect(&TokKind::Eq)?;
                match key.as_str() {
                    "addr_taken" => addr_taken = self.expect_bool()?,
                    "name" => name = Some(self.expect_str()?),
                    _ => {
                        return Err(self.err_at(
                            kt.line,
                            kt.col,
                            format!("unknown slot attribute '{key}'"),
                        ));
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }
        Ok(ParsedSlot {
            local_name,
            slot: StackSlot {
                size,
                align,
                addr_taken,
                name,
            },
        })
    }

    fn parse_region(&mut self, line: usize, col: usize) -> Result<ParsedRegion, ParseError> {
        let name = self.expect_ident()?;
        let mut parent = None;
        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            self.expect_kw("parent")?;
            self.expect(&TokKind::Eq)?;
            parent = Some(self.expect_ident()?);
            self.expect(&TokKind::RBracket)?;
        }
        self.expect(&TokKind::Colon)?;
        let kt = self.cur().clone();
        let kind_kw = self.expect_ident()?;
        let kind = match kind_kw.as_str() {
            "loop" => {
                self.expect(&TokKind::LParen)?;
                self.expect_kw("header")?;
                self.expect(&TokKind::Eq)?;
                let header = self.expect_ident()?;
                let mut latches = Vec::new();
                let mut depth = 1u16;
                while *self.peek_kind() == TokKind::Comma {
                    self.bump();
                    let fk = self.expect_ident()?;
                    self.expect(&TokKind::Eq)?;
                    match fk.as_str() {
                        "latches" => {
                            self.expect(&TokKind::LBracket)?;
                            if *self.peek_kind() != TokKind::RBracket {
                                loop {
                                    latches.push(self.expect_ident()?);
                                    if *self.peek_kind() == TokKind::Comma {
                                        self.bump();
                                    } else {
                                        break;
                                    }
                                }
                            }
                            self.expect(&TokKind::RBracket)?;
                        }
                        "depth" => depth = self.expect_u16()?,
                        _ => {
                            return Err(self.err(format!("unknown loop region field '{fk}'")));
                        }
                    }
                }
                self.expect(&TokKind::RParen)?;
                ParsedRegionKind::Loop {
                    header,
                    latches,
                    depth,
                }
            }
            "cold" => ParsedRegionKind::Cold,
            "eh_scope" => {
                self.expect(&TokKind::LParen)?;
                let mut pad_block = None;
                let mut pad_pos = 0usize;
                let mut pad_raw = None;
                let mut is_funclet = false;
                loop {
                    let fk = self.expect_ident()?;
                    self.expect(&TokKind::Eq)?;
                    match fk.as_str() {
                        "pad" => {
                            let bb = self.expect_ident()?;
                            self.expect(&TokKind::Colon)?;
                            let pos = self.expect_u32()? as usize;
                            pad_block = Some(bb);
                            pad_pos = pos;
                        }
                        "pad_raw" => {
                            pad_raw = Some(self.expect_u32()?);
                        }
                        "funclet" => {
                            is_funclet = self.expect_bool()?;
                        }
                        _ => {
                            return Err(self.err(format!("unknown eh_scope field '{fk}'")));
                        }
                    }
                    if *self.peek_kind() == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&TokKind::RParen)?;
                ParsedRegionKind::EhScope {
                    pad_block,
                    pad_pos,
                    pad_raw,
                    is_funclet,
                }
            }
            _ => {
                return Err(self.err_at(
                    kt.line,
                    kt.col,
                    format!("unknown region kind '{kind_kw}'"),
                ));
            }
        };
        Ok(ParsedRegion {
            name,
            parent,
            kind,
            line,
            col,
        })
    }

    fn parse_branch_weight(
        &mut self,
        line: usize,
        col: usize,
    ) -> Result<ParsedBranchWeight, ParseError> {
        let block = self.expect_ident()?;
        self.expect(&TokKind::Colon)?;
        let true_weight = self.expect_u32()?;
        self.expect(&TokKind::Comma)?;
        let false_weight = self.expect_u32()?;
        Ok(ParsedBranchWeight {
            block,
            true_weight,
            false_weight,
            line,
            col,
        })
    }

    fn parse_value_range(
        &mut self,
        line: usize,
        col: usize,
    ) -> Result<ParsedValueRange, ParseError> {
        let val = self.expect_local()?;
        self.expect(&TokKind::Colon)?;
        self.expect(&TokKind::LBracket)?;
        let lo = self.expect_u128()?;
        self.expect(&TokKind::Comma)?;
        let hi = self.expect_u128()?;
        self.expect(&TokKind::RBracket)?;
        Ok(ParsedValueRange {
            val,
            range: ValueRange { lo, hi },
            line,
            col,
        })
    }

    fn parse_param_deref(&mut self) -> Result<ParsedParamDeref, ParseError> {
        let param_idx = self.expect_u32()?;
        self.expect(&TokKind::Colon)?;
        let bytes = self.expect_u32()?;
        self.expect(&TokKind::Comma)?;
        let align = self.expect_u32()?;
        Ok(ParsedParamDeref {
            param_idx,
            bytes,
            align,
        })
    }

    fn is_block_header_start(&self) -> bool {
        if !matches!(self.peek_kind(), TokKind::Ident(_)) {
            return false;
        }
        if *self.peek_next_kind() == TokKind::Colon {
            return true;
        }
        if *self.peek_next_kind() == TokKind::LBracket {
            // Scan forward to matching ']' and check if followed by ':'
            let mut i = self.pos + 1;
            let mut depth = 0usize;
            while i < self.tokens.len() {
                match self.tokens[i].kind {
                    TokKind::LBracket => depth += 1,
                    TokKind::RBracket => {
                        depth -= 1;
                        if depth == 0 {
                            return matches!(
                                self.tokens.get(i + 1).map(|t| &t.kind),
                                Some(TokKind::Colon)
                            );
                        }
                    }
                    TokKind::Eof => return false,
                    _ => {}
                }
                i += 1;
            }
        }
        false
    }

    fn parse_block(&mut self) -> Result<ParsedBlock, ParseError> {
        let bt = self.cur().clone();
        let name = self.expect_ident()?;
        let mut region = None;
        let mut cold = false;
        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let kt = self.cur().clone();
                let key = self.expect_ident()?;
                match key.as_str() {
                    "region" => {
                        self.expect(&TokKind::Eq)?;
                        region = Some(self.expect_ident()?);
                    }
                    "cold" => cold = true,
                    _ => {
                        return Err(self.err_at(
                            kt.line,
                            kt.col,
                            format!("unknown block attribute '{key}'"),
                        ));
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }
        self.expect(&TokKind::Colon)?;

        let mut insts = Vec::new();
        while *self.peek_kind() != TokKind::RBrace
            && *self.peek_kind() != TokKind::Eof
            && !self.is_block_header_start()
        {
            insts.push(self.parse_inst()?);
        }

        Ok(ParsedBlock {
            name,
            region,
            cold,
            insts,
            line: bt.line,
            col: bt.col,
        })
    }

    fn parse_call_attrs(&mut self) -> Result<(Option<u16>, Option<String>), ParseError> {
        let mut fixed = None;
        let mut funclet = None;
        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let kt = self.cur().clone();
                let key = self.expect_ident()?;
                self.expect(&TokKind::Eq)?;
                match key.as_str() {
                    "fixed" => fixed = Some(self.expect_u16()?),
                    "funclet" => funclet = Some(self.expect_local()?),
                    _ => {
                        return Err(self.err_at(
                            kt.line,
                            kt.col,
                            format!("unknown call attribute '{key}'"),
                        ));
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }
        Ok((fixed, funclet))
    }

    fn parse_paren_local_list(&mut self) -> Result<Vec<String>, ParseError> {
        self.expect(&TokKind::LParen)?;
        let mut vals = Vec::new();
        if *self.peek_kind() != TokKind::RParen {
            loop {
                vals.push(self.expect_local()?);
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RParen)?;
        Ok(vals)
    }

    fn parse_bracket_local_list(&mut self) -> Result<Vec<String>, ParseError> {
        self.expect(&TokKind::LBracket)?;
        let mut vals = Vec::new();
        if *self.peek_kind() != TokKind::RBracket {
            loop {
                vals.push(self.expect_local()?);
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RBracket)?;
        Ok(vals)
    }

    fn parse_mem_flags(&mut self) -> Result<InstFlags, ParseError> {
        if *self.peek_kind() != TokKind::LBracket {
            return Ok(InstFlags::NONE);
        }
        self.bump();
        let mut flags = InstFlags::NONE;
        while *self.peek_kind() != TokKind::RBracket {
            let kt = self.cur().clone();
            let kw = self.expect_ident()?;
            match kw.as_str() {
                "volatile" => flags = flags.union(InstFlags::VOLATILE),
                "nontemporal" => flags = flags.union(InstFlags::NONTEMPORAL),
                _ => {
                    return Err(self.err_at(kt.line, kt.col, format!("unknown mem flag '{kw}'")));
                }
            }
        }
        self.expect(&TokKind::RBracket)?;
        Ok(flags)
    }

    fn parse_fast_math_flags(&mut self) -> Result<InstFlags, ParseError> {
        if *self.peek_kind() != TokKind::LBracket {
            return Ok(InstFlags::NONE);
        }
        self.bump();
        let mut flags = InstFlags::NONE;
        while *self.peek_kind() != TokKind::RBracket {
            let kt = self.cur().clone();
            let kw = self.expect_ident()?;
            match kw.as_str() {
                "nnan" => flags = flags.union(InstFlags::FM_NNAN),
                "ninf" => flags = flags.union(InstFlags::FM_NINF),
                "nsz" => flags = flags.union(InstFlags::FM_NSZ),
                "arcp" => flags = flags.union(InstFlags::FM_ARCP),
                "contract" => flags = flags.union(InstFlags::FM_CONTRACT),
                "reassoc" => flags = flags.union(InstFlags::FM_REASSOC),
                _ => {
                    return Err(self.err_at(
                        kt.line,
                        kt.col,
                        format!("unknown fast-math flag '{kw}'"),
                    ));
                }
            }
        }
        self.expect(&TokKind::RBracket)?;
        Ok(flags)
    }

    #[allow(clippy::too_many_lines)]
    fn parse_inst(&mut self) -> Result<ParsedInst, ParseError> {
        let start = self.cur().clone();
        let result = if matches!(self.peek_kind(), TokKind::Local(_)) {
            let vname = self.expect_local()?;
            self.expect(&TokKind::Colon)?;
            let ty = self.parse_type()?;
            let vflags = self.parse_value_flags()?;
            self.expect(&TokKind::Eq)?;
            Some((vname, ty, vflags))
        } else {
            None
        };

        let op_tok = self.cur().clone();
        let op_raw = self.expect_ident()?;
        let parts: Vec<&str> = op_raw.split('.').collect();
        let head = parts[0];

        let body = match head {
            "const" => {
                let val = self.expect_u128()?;
                ParsedInstBody::ConstInt(val)
            }
            "const_float" => {
                let fty = result.as_ref().map(|(_, t, _)| *t).unwrap_or(TypeId::F64);
                let bits = self.parse_float_bits(fty)?;
                ParsedInstBody::ConstFloat(bits)
            }
            "const_zero" => ParsedInstBody::ConstZero,
            "undef" => ParsedInstBody::ConstUndef,
            "poison" => ParsedInstBody::ConstPoison,
            "const_vec" => {
                self.expect(&TokKind::LBracket)?;
                let mut bytes = Vec::new();
                if *self.peek_kind() != TokKind::RBracket {
                    loop {
                        bytes.push(self.expect_u8()?);
                        if *self.peek_kind() == TokKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokKind::RBracket)?;
                ParsedInstBody::ConstVec(bytes)
            }
            "phi" => {
                let mut pairs = Vec::new();
                while *self.peek_kind() == TokKind::LBracket {
                    self.bump();
                    let bb = self.expect_ident()?;
                    self.expect(&TokKind::Colon)?;
                    let val = self.expect_local()?;
                    self.expect(&TokKind::RBracket)?;
                    pairs.push((bb, val));
                    if *self.peek_kind() == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
                ParsedInstBody::Phi(pairs)
            }
            "extract_result" => {
                let v = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let idx = self.expect_u16()?;
                ParsedInstBody::ExtractResult(v, idx)
            }
            "jmp" => ParsedInstBody::Jump(self.expect_ident()?),
            "br" => {
                let c = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let t = self.expect_ident()?;
                self.expect(&TokKind::Comma)?;
                let e = self.expect_ident()?;
                ParsedInstBody::Branch(c, t, e)
            }
            "switch" => {
                let scrut = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("default")?;
                let def_bb = self.expect_ident()?;
                self.expect(&TokKind::LBracket)?;
                let mut cases = Vec::new();
                if *self.peek_kind() != TokKind::RBracket {
                    loop {
                        let k = self.expect_u128()?;
                        self.expect(&TokKind::Arrow)?;
                        let target = self.expect_ident()?;
                        cases.push((k, target));
                        if *self.peek_kind() == TokKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokKind::RBracket)?;
                ParsedInstBody::Switch(scrut, def_bb, cases)
            }
            "ret" => {
                let mut vals = Vec::new();
                if matches!(self.peek_kind(), TokKind::Local(_)) {
                    loop {
                        vals.push(self.expect_local()?);
                        if *self.peek_kind() == TokKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                ParsedInstBody::Return(vals)
            }
            "unreachable" => ParsedInstBody::Unreachable,
            "trap" => {
                let code_str = parts.get(1).copied().unwrap_or("abort");
                let code = TrapCode::parse(code_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown trap code '{code_str}'"),
                    )
                })?;
                ParsedInstBody::Trap(code)
            }
            "call" => {
                let callee = self.expect_sym()?;
                let args = self.parse_paren_local_list()?;
                let (fixed, funclet) = self.parse_call_attrs()?;
                ParsedInstBody::Call {
                    op: Opcode::Call,
                    target: ParsedCallTarget::Direct(callee),
                    callee_ptr: None,
                    args,
                    normal_bb: None,
                    unwind_bb: None,
                    fixed_arg_count: fixed,
                    funclet,
                }
            }
            "indirect_call" => {
                let ptr = self.expect_local()?;
                let sig = self.parse_sig_inline()?;
                let args = self.parse_paren_local_list()?;
                let (fixed, funclet) = self.parse_call_attrs()?;
                ParsedInstBody::Call {
                    op: Opcode::IndirectCall,
                    target: ParsedCallTarget::Indirect(sig),
                    callee_ptr: Some(ptr),
                    args,
                    normal_bb: None,
                    unwind_bb: None,
                    fixed_arg_count: fixed,
                    funclet,
                }
            }
            "tail_call" => {
                let (target, callee_ptr) = if self.try_kw("indirect") {
                    let ptr = self.expect_local()?;
                    let sig = self.parse_sig_inline()?;
                    (ParsedCallTarget::Indirect(sig), Some(ptr))
                } else {
                    (ParsedCallTarget::Direct(self.expect_sym()?), None)
                };
                let args = self.parse_paren_local_list()?;
                let (fixed, funclet) = self.parse_call_attrs()?;
                ParsedInstBody::Call {
                    op: Opcode::TailCall,
                    target,
                    callee_ptr,
                    args,
                    normal_bb: None,
                    unwind_bb: None,
                    fixed_arg_count: fixed,
                    funclet,
                }
            }
            "invoke" => {
                let (target, callee_ptr) = if self.try_kw("indirect") {
                    let ptr = self.expect_local()?;
                    let sig = self.parse_sig_inline()?;
                    (ParsedCallTarget::Indirect(sig), Some(ptr))
                } else {
                    (ParsedCallTarget::Direct(self.expect_sym()?), None)
                };
                let args = self.parse_paren_local_list()?;
                self.expect_kw("to")?;
                let normal = self.expect_ident()?;
                self.expect_kw("unwind")?;
                let unwind = self.expect_ident()?;
                let (fixed, funclet) = self.parse_call_attrs()?;
                ParsedInstBody::Call {
                    op: Opcode::Invoke,
                    target,
                    callee_ptr,
                    args,
                    normal_bb: Some(normal),
                    unwind_bb: Some(unwind),
                    fixed_arg_count: fixed,
                    funclet,
                }
            }
            "landingpad" => {
                self.expect_kw("personality")?;
                self.expect(&TokKind::Eq)?;
                let personality = self.expect_sym()?;
                self.expect_kw("cleanup")?;
                self.expect(&TokKind::Eq)?;
                let is_cleanup = self.expect_bool()?;
                self.expect(&TokKind::LBracket)?;
                let mut clauses = Vec::new();
                if *self.peek_kind() != TokKind::RBracket {
                    loop {
                        let ct = self.cur().clone();
                        let ck = self.expect_ident()?;
                        match ck.as_str() {
                            "catch" => {
                                clauses.push(ParsedEhClause::Catch(self.parse_global_ref()?));
                            }
                            "catch_all" => clauses.push(ParsedEhClause::CatchAll),
                            "filter" => {
                                self.expect(&TokKind::LBracket)?;
                                let mut gs = Vec::new();
                                if *self.peek_kind() != TokKind::RBracket {
                                    loop {
                                        gs.push(self.parse_global_ref()?);
                                        if *self.peek_kind() == TokKind::Comma {
                                            self.bump();
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                self.expect(&TokKind::RBracket)?;
                                clauses.push(ParsedEhClause::Filter(gs));
                            }
                            _ => {
                                return Err(self.err_at(
                                    ct.line,
                                    ct.col,
                                    format!("unknown landingpad clause '{ck}'"),
                                ));
                            }
                        }
                        if *self.peek_kind() == TokKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokKind::RBracket)?;
                ParsedInstBody::LandingPad {
                    personality,
                    is_cleanup,
                    clauses,
                }
            }
            "resume" => ParsedInstBody::Resume(self.expect_local()?),
            "catchswitch" => {
                let mut parent_pad = None;
                let mut handlers = Vec::new();
                let mut unwind_dest = None;
                while *self.peek_kind() == TokKind::LBracket {
                    self.bump();
                    let kt = self.cur().clone();
                    let key = self.expect_ident()?;
                    match key.as_str() {
                        "parent" => {
                            self.expect(&TokKind::Eq)?;
                            parent_pad = Some(self.expect_local()?);
                        }
                        "handlers" => {
                            if *self.peek_kind() != TokKind::RBracket {
                                loop {
                                    handlers.push(self.expect_ident()?);
                                    if *self.peek_kind() == TokKind::Comma {
                                        self.bump();
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                        "unwind" => {
                            unwind_dest = Some(self.expect_ident()?);
                        }
                        _ => {
                            return Err(self.err_at(
                                kt.line,
                                kt.col,
                                format!("unknown catchswitch section '{key}'"),
                            ));
                        }
                    }
                    self.expect(&TokKind::RBracket)?;
                }
                ParsedInstBody::CatchSwitch {
                    parent_pad,
                    handlers,
                    unwind_dest,
                }
            }
            "catchpad" => {
                let sw = self.expect_local()?;
                let args = self.parse_bracket_local_list()?;
                ParsedInstBody::CatchPad {
                    switch_token: sw,
                    args,
                }
            }
            "cleanuppad" => {
                let mut parent_pad = None;
                // Check if first `[...]` is `[parent=%tok]`
                if *self.peek_kind() == TokKind::LBracket
                    && matches!(self.peek_next_kind(), TokKind::Ident(s) if s == "parent")
                {
                    self.bump();
                    self.expect_kw("parent")?;
                    self.expect(&TokKind::Eq)?;
                    parent_pad = Some(self.expect_local()?);
                    self.expect(&TokKind::RBracket)?;
                }
                let args = self.parse_bracket_local_list()?;
                ParsedInstBody::CleanupPad { parent_pad, args }
            }
            "catchret" => {
                let pad = self.expect_local()?;
                self.expect_kw("to")?;
                let target = self.expect_ident()?;
                ParsedInstBody::CatchRet(pad, target)
            }
            "cleanupret" => {
                let pad = self.expect_local()?;
                let unwind = if self.try_kw("unwind") {
                    Some(self.expect_ident()?)
                } else {
                    None
                };
                ParsedInstBody::CleanupRet(pad, unwind)
            }

            // Integer / Bitwise / Vector binary ops
            "add" | "sub" | "mul" | "sdiv" | "udiv" | "srem" | "urem" | "and" | "or" | "xor"
            | "shl" | "lshr" | "ashr" | "rotl" | "rotr" | "vec_add_sats" | "vec_add_satu"
            | "vec_sub_sats" | "vec_sub_satu" | "vec_swizzle" => {
                let op = match head {
                    "add" => Opcode::Add,
                    "sub" => Opcode::Sub,
                    "mul" => Opcode::Mul,
                    "sdiv" => Opcode::SDiv,
                    "udiv" => Opcode::UDiv,
                    "srem" => Opcode::SRem,
                    "urem" => Opcode::URem,
                    "and" => Opcode::And,
                    "or" => Opcode::Or,
                    "xor" => Opcode::Xor,
                    "shl" => Opcode::Shl,
                    "lshr" => Opcode::LShr,
                    "ashr" => Opcode::AShr,
                    "rotl" => Opcode::Rotl,
                    "rotr" => Opcode::Rotr,
                    "vec_add_sats" => Opcode::VecAddSatS,
                    "vec_add_satu" => Opcode::VecAddSatU,
                    "vec_sub_sats" => Opcode::VecSubSatS,
                    "vec_sub_satu" => Opcode::VecSubSatU,
                    _ => Opcode::VecSwizzle,
                };
                let flags = parse_int_flag_suffixes(&parts[1..], op_tok.line, op_tok.col)?;
                let a = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let b = self.expect_local()?;
                ParsedInstBody::ValOps {
                    op,
                    flags,
                    aux: 0,
                    vals: vec![a, b],
                }
            }

            // Unary int / bitwise / cast / SIMD ops
            "neg" | "not" | "clz" | "ctz" | "popcnt" | "bswap" | "bitrev" | "trunc" | "zext"
            | "sext" | "ptrtoint" | "inttoptr" | "bitcast" | "fptrunc" | "fpext" | "sitofp"
            | "uitofp" | "fptosi" | "fptoui" | "fptosi_sat" | "fptoui_sat" | "vec_splat"
            | "vec_reduce_add" | "vec_reduce_min" | "vec_reduce_max" | "vec_reduce_umin"
            | "vec_reduce_umax" | "vec_reduce_and" | "vec_reduce_or" | "vec_reduce_xor"
            | "vec_popcnt" | "vec_movemask" => {
                let op = match head {
                    "neg" => Opcode::Neg,
                    "not" => Opcode::Not,
                    "clz" => Opcode::Clz,
                    "ctz" => Opcode::Ctz,
                    "popcnt" => Opcode::Popcnt,
                    "bswap" => Opcode::Bswap,
                    "bitrev" => Opcode::BitRev,
                    "trunc" => Opcode::Trunc,
                    "zext" => Opcode::ZExt,
                    "sext" => Opcode::SExt,
                    "ptrtoint" => Opcode::PtrToInt,
                    "inttoptr" => Opcode::IntToPtr,
                    "bitcast" => Opcode::Bitcast,
                    "fptrunc" => Opcode::FPTrunc,
                    "fpext" => Opcode::FPExt,
                    "sitofp" => Opcode::SIToFP,
                    "uitofp" => Opcode::UIToFP,
                    "fptosi" => Opcode::FPToSI,
                    "fptoui" => Opcode::FPToUI,
                    "fptosi_sat" => Opcode::FPToSISat,
                    "fptoui_sat" => Opcode::FPToUISat,
                    "vec_splat" => Opcode::VecSplat,
                    "vec_reduce_add" => Opcode::VecReduceAdd,
                    "vec_reduce_min" => Opcode::VecReduceMin,
                    "vec_reduce_max" => Opcode::VecReduceMax,
                    "vec_reduce_umin" => Opcode::VecReduceUMin,
                    "vec_reduce_umax" => Opcode::VecReduceUMax,
                    "vec_reduce_and" => Opcode::VecReduceAnd,
                    "vec_reduce_or" => Opcode::VecReduceOr,
                    "vec_reduce_xor" => Opcode::VecReduceXor,
                    "vec_popcnt" => Opcode::VecPopcnt,
                    _ => Opcode::VecMovemask,
                };
                let flags = parse_int_flag_suffixes(&parts[1..], op_tok.line, op_tok.col)?;
                let a = self.expect_local()?;
                ParsedInstBody::ValOps {
                    op,
                    flags,
                    aux: 0,
                    vals: vec![a],
                }
            }

            "add_overflow" | "sub_overflow" | "mul_overflow" => {
                let op = match head {
                    "add_overflow" => Opcode::AddOverflow,
                    "sub_overflow" => Opcode::SubOverflow,
                    _ => Opcode::MulOverflow,
                };
                let flags = match parts.get(1).copied() {
                    Some("s") => InstFlags::SIGNED,
                    Some("u") | None => InstFlags::NONE,
                    Some(other) => {
                        return Err(self.err_at(
                            op_tok.line,
                            op_tok.col,
                            format!("expected .s or .u on {head}, found '.{other}'"),
                        ));
                    }
                };
                let a = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let b = self.expect_local()?;
                ParsedInstBody::ValOps {
                    op,
                    flags,
                    aux: 0,
                    vals: vec![a, b],
                }
            }

            "add_carry" | "sub_borrow" | "select" => {
                let op = match head {
                    "add_carry" => Opcode::AddCarry,
                    "sub_borrow" => Opcode::SubBorrow,
                    _ => Opcode::Select,
                };
                let a = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let b = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let c = self.expect_local()?;
                ParsedInstBody::ValOps {
                    op,
                    flags: InstFlags::NONE,
                    aux: 0,
                    vals: vec![a, b, c],
                }
            }

            "icmp" => {
                let pred_str = parts.get(1).copied().ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        "expected predicate suffix on icmp.<pred>",
                    )
                })?;
                let pred = ICmpPred::parse(pred_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown icmp predicate '{pred_str}'"),
                    )
                })?;
                let a = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let b = self.expect_local()?;
                ParsedInstBody::ValOps {
                    op: Opcode::ICmp,
                    flags: InstFlags::NONE,
                    aux: pred as u16,
                    vals: vec![a, b],
                }
            }

            // Float binary ops
            "fadd" | "fsub" | "fmul" | "fdiv" | "frem" | "fmin" | "fmax" | "fcopysign" => {
                let op = match head {
                    "fadd" => Opcode::FAdd,
                    "fsub" => Opcode::FSub,
                    "fmul" => Opcode::FMul,
                    "fdiv" => Opcode::FDiv,
                    "frem" => Opcode::FRem,
                    "fmin" => Opcode::FMin,
                    "fmax" => Opcode::FMax,
                    _ => Opcode::FCopySign,
                };
                let a = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let b = self.expect_local()?;
                let flags = self.parse_fast_math_flags()?;
                ParsedInstBody::ValOps {
                    op,
                    flags,
                    aux: 0,
                    vals: vec![a, b],
                }
            }

            // Float unary ops
            "fneg" | "fabs" | "fsqrt" | "fceil" | "ffloor" | "ftrunc" | "fround" => {
                let op = match head {
                    "fneg" => Opcode::FNeg,
                    "fabs" => Opcode::FAbs,
                    "fsqrt" => Opcode::FSqrt,
                    "fceil" => Opcode::FCeil,
                    "ffloor" => Opcode::FFloor,
                    "ftrunc" => Opcode::FTrunc,
                    _ => Opcode::FRound,
                };
                let a = self.expect_local()?;
                let flags = self.parse_fast_math_flags()?;
                ParsedInstBody::ValOps {
                    op,
                    flags,
                    aux: 0,
                    vals: vec![a],
                }
            }

            "fma" => {
                let a = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let b = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let c = self.expect_local()?;
                let flags = self.parse_fast_math_flags()?;
                ParsedInstBody::ValOps {
                    op: Opcode::Fma,
                    flags,
                    aux: 0,
                    vals: vec![a, b, c],
                }
            }

            "fcmp" => {
                let pred_str = parts.get(1).copied().ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        "expected predicate suffix on fcmp.<pred>",
                    )
                })?;
                let pred = FCmpPred::parse(pred_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown fcmp predicate '{pred_str}'"),
                    )
                })?;
                let a = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let b = self.expect_local()?;
                let flags = self.parse_fast_math_flags()?;
                ParsedInstBody::ValOps {
                    op: Opcode::FCmp,
                    flags,
                    aux: pred as u16,
                    vals: vec![a, b],
                }
            }

            // Memory, Lifetimes & Atomics
            "slot_addr" => ParsedInstBody::SlotOp(Opcode::AddrOfSlot, self.expect_local()?),
            "lifetime_start" => ParsedInstBody::SlotOp(Opcode::LifetimeStart, self.expect_local()?),
            "lifetime_end" => ParsedInstBody::SlotOp(Opcode::LifetimeEnd, self.expect_local()?),
            "global_addr" => ParsedInstBody::GlobalAddr(self.parse_global_ref()?),
            "ptr_offset" => {
                let a = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let b = self.expect_local()?;
                ParsedInstBody::ValOps {
                    op: Opcode::PtrOffset,
                    flags: InstFlags::NONE,
                    aux: 0,
                    vals: vec![a, b],
                }
            }
            "load" => {
                let ptr = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                let flags = self.parse_mem_flags()?;
                ParsedInstBody::MemLoad {
                    op: Opcode::Load,
                    flags,
                    aux: 0,
                    ptr,
                    align,
                }
            }
            "store" => {
                let ptr = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let val = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                let flags = self.parse_mem_flags()?;
                ParsedInstBody::MemStore {
                    op: Opcode::Store,
                    flags,
                    aux: 0,
                    ptr,
                    val,
                    align,
                }
            }
            "memcpy" | "memmove" | "memset" => {
                let op = match head {
                    "memcpy" => Opcode::Memcpy,
                    "memmove" => Opcode::Memmove,
                    _ => Opcode::Memset,
                };
                let a = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let b = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let c = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                let flags = self.parse_mem_flags()?;
                ParsedInstBody::MemBulk {
                    op,
                    flags,
                    a,
                    b,
                    c,
                    align,
                }
            }
            "atomic_load" => {
                let ord_str = parts.get(1).copied().ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        "expected ordering on atomic_load.<ord>",
                    )
                })?;
                let ord = AtomicOrder::parse(ord_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown atomic order '{ord_str}'"),
                    )
                })?;
                let ptr = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                ParsedInstBody::MemLoad {
                    op: Opcode::AtomicLoad,
                    flags: InstFlags::NONE,
                    aux: ord as u16,
                    ptr,
                    align,
                }
            }
            "atomic_store" => {
                let ord_str = parts.get(1).copied().ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        "expected ordering on atomic_store.<ord>",
                    )
                })?;
                let ord = AtomicOrder::parse(ord_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown atomic order '{ord_str}'"),
                    )
                })?;
                let ptr = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let val = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                ParsedInstBody::MemStore {
                    op: Opcode::AtomicStore,
                    flags: InstFlags::NONE,
                    aux: ord as u16,
                    ptr,
                    val,
                    align,
                }
            }
            "atomic_rmw" => {
                let rmw_str = parts.get(1).copied().ok_or_else(|| {
                    self.err_at(op_tok.line, op_tok.col, "expected atomic_rmw.<op>.<ord>")
                })?;
                let ord_str = parts.get(2).copied().ok_or_else(|| {
                    self.err_at(op_tok.line, op_tok.col, "expected atomic_rmw.<op>.<ord>")
                })?;
                let rmw = AtomicRmwOp::parse(rmw_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown atomic_rmw op '{rmw_str}'"),
                    )
                })?;
                let ord = AtomicOrder::parse(ord_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown atomic order '{ord_str}'"),
                    )
                })?;
                let ptr = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let val = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                ParsedInstBody::MemStore {
                    op: Opcode::AtomicRmw,
                    flags: InstFlags::NONE.with_atomic_order(ord),
                    aux: rmw as u16,
                    ptr,
                    val,
                    align,
                }
            }
            "atomic_cmpxchg" => {
                let succ_str = parts.get(1).copied().ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        "expected atomic_cmpxchg.<succ>.<fail>",
                    )
                })?;
                let fail_str = parts.get(2).copied().ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        "expected atomic_cmpxchg.<succ>.<fail>",
                    )
                })?;
                let succ = AtomicOrder::parse(succ_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown atomic order '{succ_str}'"),
                    )
                })?;
                let fail = AtomicOrder::parse(fail_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown atomic order '{fail_str}'"),
                    )
                })?;
                let weak = self.try_kw("weak");
                let ptr = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let expected = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let desired = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                ParsedInstBody::AtomicCmpXchg {
                    flags: if weak {
                        InstFlags::WEAK
                    } else {
                        InstFlags::NONE
                    },
                    aux: (succ as u16) | ((fail as u16) << 8),
                    ptr,
                    expected,
                    desired,
                    align,
                }
            }
            "fence" => {
                let ord_str = parts
                    .get(1)
                    .copied()
                    .ok_or_else(|| self.err_at(op_tok.line, op_tok.col, "expected fence.<ord>"))?;
                let ord = AtomicOrder::parse(ord_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown atomic order '{ord_str}'"),
                    )
                })?;
                let st = self.try_kw("single_thread");
                ParsedInstBody::Fence {
                    flags: if st {
                        InstFlags::SINGLE_THREAD
                    } else {
                        InstFlags::NONE
                    },
                    aux: ord as u16,
                }
            }

            // Remaining SIMD
            "vec_extract" => {
                let v = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let lane = self.expect_u16()?;
                ParsedInstBody::ValOps {
                    op: Opcode::VecExtractLane,
                    flags: InstFlags::NONE,
                    aux: lane,
                    vals: vec![v],
                }
            }
            "vec_insert" => {
                let v = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let lane = self.expect_u16()?;
                self.expect(&TokKind::Comma)?;
                let s = self.expect_local()?;
                ParsedInstBody::ValOps {
                    op: Opcode::VecInsertLane,
                    flags: InstFlags::NONE,
                    aux: lane,
                    vals: vec![v, s],
                }
            }
            "vec_shuffle" => {
                let a = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let b = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect(&TokKind::LBracket)?;
                let mut lanes = Vec::new();
                if *self.peek_kind() != TokKind::RBracket {
                    loop {
                        lanes.push(self.expect_u8()?);
                        if *self.peek_kind() == TokKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokKind::RBracket)?;
                ParsedInstBody::VecShuffle(a, b, lanes)
            }
            "vec_sdot" | "vec_udot" | "vec_sad_zero" => {
                let op = match head {
                    "vec_sdot" => Opcode::VecSDot,
                    "vec_udot" => Opcode::VecUDot,
                    _ => Opcode::VecSadZero,
                };
                let mut vals = vec![self.expect_local()?];
                while *self.peek_kind() == TokKind::Comma {
                    self.bump();
                    vals.push(self.expect_local()?);
                }
                ParsedInstBody::ValOps {
                    op,
                    flags: InstFlags::NONE,
                    aux: 0,
                    vals,
                }
            }
            "vec_select" => {
                let msb = self.try_kw("msb");
                let m = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let t = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let f = self.expect_local()?;
                ParsedInstBody::ValOps {
                    op: Opcode::VecSelect,
                    flags: if msb {
                        InstFlags::MSB_SELECT
                    } else {
                        InstFlags::NONE
                    },
                    aux: 0,
                    vals: vec![m, t, f],
                }
            }
            "vec_masked_load" => {
                let ptr = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let mask = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let passthru = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                ParsedInstBody::VecMaskedLoad {
                    ptr,
                    mask,
                    passthru,
                    align,
                }
            }
            "vec_masked_store" => {
                let ptr = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let mask = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let val = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                ParsedInstBody::VecMaskedStore {
                    ptr,
                    mask,
                    val,
                    align,
                }
            }

            "inline_asm" => self.parse_inline_asm()?,

            _ => {
                return Err(self.err_at(
                    op_tok.line,
                    op_tok.col,
                    format!("unknown instruction opcode '{op_raw}'"),
                ));
            }
        };

        Ok(ParsedInst {
            result,
            body,
            line: start.line,
            col: start.col,
        })
    }

    fn parse_float_bits(&mut self, ty: TypeId) -> Result<u128, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(ref s) => {
                if s.starts_with("0x") || s.starts_with("0X") {
                    parse_u128_literal(s).ok_or_else(|| {
                        self.err_at(tok.line, tok.col, format!("invalid hex float bits '{s}'"))
                    })
                } else {
                    let v: f64 = s.parse().map_err(|_| {
                        self.err_at(tok.line, tok.col, format!("invalid float literal '{s}'"))
                    })?;
                    Ok(float_f64_to_ty_bits(v, ty))
                }
            }
            TokKind::Float(ref s) => {
                let v: f64 = s.parse().map_err(|_| {
                    self.err_at(tok.line, tok.col, format!("invalid float literal '{s}'"))
                })?;
                Ok(float_f64_to_ty_bits(v, ty))
            }
            TokKind::Ident(ref s) => {
                let v = match s.as_str() {
                    "inf" => f64::INFINITY,
                    "nan" => f64::NAN,
                    _ => {
                        return Err(self.err_at(
                            tok.line,
                            tok.col,
                            format!("invalid float literal '{s}'"),
                        ));
                    }
                };
                Ok(float_f64_to_ty_bits(v, ty))
            }
            TokKind::Minus => {
                let next = self.expect_ident()?;
                if next == "inf" {
                    Ok(float_f64_to_ty_bits(f64::NEG_INFINITY, ty))
                } else {
                    Err(self.err_at(tok.line, tok.col, format!("invalid float '-{next}'")))
                }
            }
            _ => Err(self.err_at(
                tok.line,
                tok.col,
                format!("expected float literal, found {:?}", tok.kind),
            )),
        }
    }

    fn parse_inline_asm(&mut self) -> Result<ParsedInstBody, ParseError> {
        let template = self.expect_str()?;
        let mut operands = Vec::new();
        let mut clobbers = Vec::new();
        let mut options = AsmOptions::default();

        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let kt = self.cur().clone();
                let sec = self.expect_ident()?;
                match sec.as_str() {
                    "operands" => {
                        self.expect(&TokKind::LParen)?;
                        if *self.peek_kind() != TokKind::RParen {
                            loop {
                                let ot = self.cur().clone();
                                let ok = self.expect_ident()?;
                                self.expect(&TokKind::LParen)?;
                                let op = match ok.as_str() {
                                    "in" => {
                                        let constraint = self.expect_str()?;
                                        self.expect(&TokKind::Comma)?;
                                        let value = self.expect_local()?;
                                        ParsedAsmOp::In { constraint, value }
                                    }
                                    "out" => {
                                        let constraint = self.expect_str()?;
                                        self.expect(&TokKind::Comma)?;
                                        let ty = self.parse_type()?;
                                        ParsedAsmOp::Out { constraint, ty }
                                    }
                                    "inout" => {
                                        let constraint = self.expect_str()?;
                                        self.expect(&TokKind::Comma)?;
                                        let in_value = self.expect_local()?;
                                        self.expect(&TokKind::Comma)?;
                                        let out_ty = self.parse_type()?;
                                        ParsedAsmOp::InOut {
                                            constraint,
                                            in_value,
                                            out_ty,
                                        }
                                    }
                                    "lateout" => {
                                        let constraint = self.expect_str()?;
                                        self.expect(&TokKind::Comma)?;
                                        let ty = self.parse_type()?;
                                        ParsedAsmOp::LateOut { constraint, ty }
                                    }
                                    "inlateout" => {
                                        let constraint = self.expect_str()?;
                                        self.expect(&TokKind::Comma)?;
                                        let in_value = self.expect_local()?;
                                        self.expect(&TokKind::Comma)?;
                                        let out_ty = self.parse_type()?;
                                        ParsedAsmOp::InLateOut {
                                            constraint,
                                            in_value,
                                            out_ty,
                                        }
                                    }
                                    "sym" => ParsedAsmOp::Sym(self.parse_global_ref()?),
                                    "const" => ParsedAsmOp::Const(self.expect_i128()?),
                                    _ => {
                                        return Err(self.err_at(
                                            ot.line,
                                            ot.col,
                                            format!("unknown inline_asm operand '{ok}'"),
                                        ));
                                    }
                                };
                                self.expect(&TokKind::RParen)?;
                                operands.push(op);
                                if *self.peek_kind() == TokKind::Comma {
                                    self.bump();
                                } else {
                                    break;
                                }
                            }
                        }
                        self.expect(&TokKind::RParen)?;
                    }
                    "clobbers" => {
                        self.expect(&TokKind::LParen)?;
                        if *self.peek_kind() != TokKind::RParen {
                            loop {
                                clobbers.push(self.expect_str()?);
                                if *self.peek_kind() == TokKind::Comma {
                                    self.bump();
                                } else {
                                    break;
                                }
                            }
                        }
                        self.expect(&TokKind::RParen)?;
                    }
                    "options" => {
                        self.expect(&TokKind::LParen)?;
                        if *self.peek_kind() != TokKind::RParen {
                            loop {
                                let ot = self.cur().clone();
                                let o = self.expect_ident()?;
                                match o.as_str() {
                                    "pure" => options.pure_asm = true,
                                    "nomem" => options.nomem = true,
                                    "readonly" => options.readonly = true,
                                    "preserves_flags" => options.preserves_flags = true,
                                    "noreturn" => options.noreturn = true,
                                    "nostack" => options.nostack = true,
                                    "att_syntax" => options.att_syntax = true,
                                    "may_unwind" => options.may_unwind = true,
                                    _ => {
                                        return Err(self.err_at(
                                            ot.line,
                                            ot.col,
                                            format!("unknown inline_asm option '{o}'"),
                                        ));
                                    }
                                }
                                if *self.peek_kind() == TokKind::Comma {
                                    self.bump();
                                } else {
                                    break;
                                }
                            }
                        }
                        self.expect(&TokKind::RParen)?;
                    }
                    _ => {
                        return Err(self.err_at(
                            kt.line,
                            kt.col,
                            format!("unknown inline_asm section '{sec}'"),
                        ));
                    }
                }
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                }
            }
            self.expect(&TokKind::RBracket)?;
        }

        Ok(ParsedInstBody::InlineAsm {
            template,
            operands,
            clobbers,
            options,
        })
    }
}

// ===========================================================================
// Helper parsers
// ===========================================================================

fn parse_u128_literal(s: &str) -> Option<u128> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        let cleaned: String = hex.chars().filter(|&c| c != '_').collect();
        u128::from_str_radix(&cleaned, 16).ok()
    } else if s.starts_with('-') {
        let signed = s.parse::<i128>().ok()?;
        Some(signed as u128)
    } else {
        s.parse::<u128>().ok()
    }
}

fn parse_i128_literal(s: &str) -> Option<i128> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        let cleaned: String = hex.chars().filter(|&c| c != '_').collect();
        u128::from_str_radix(&cleaned, 16).ok().map(|u| u as i128)
    } else {
        s.parse::<i128>().ok()
    }
}

fn parse_lane_type(s: &str) -> Option<LaneType> {
    match s {
        "i8" => Some(LaneType::I8),
        "i16" => Some(LaneType::I16),
        "i32" => Some(LaneType::I32),
        "i64" => Some(LaneType::I64),
        "f16" => Some(LaneType::F16),
        "f32" => Some(LaneType::F32),
        "f64" => Some(LaneType::F64),
        _ => None,
    }
}

fn parse_cc(s: &str) -> Option<CallingConv> {
    match s {
        "c" => Some(CallingConv::C),
        "rust" => Some(CallingConv::Rust),
        "sysv64" => Some(CallingConv::SysV64),
        "win64" => Some(CallingConv::Win64),
        "aapcs64" => Some(CallingConv::Aapcs64),
        "apple_aapcs64" | "apple-aapcs64" => Some(CallingConv::AppleAapcs64),
        "fast" => Some(CallingConv::Fast),
        "tail" => Some(CallingConv::Tail),
        "cold" => Some(CallingConv::Cold),
        "preserve_most" | "preserve-most" => Some(CallingConv::PreserveMost),
        "preserve_all" | "preserve-all" => Some(CallingConv::PreserveAll),
        "naked" => Some(CallingConv::Naked),
        _ => None,
    }
}

fn parse_int_flag_suffixes(
    suffixes: &[&str],
    line: usize,
    col: usize,
) -> Result<InstFlags, ParseError> {
    let mut flags = InstFlags::NONE;
    for &s in suffixes {
        match s {
            "wrap" => {}
            "nsw" => flags = flags.union(InstFlags::NSW),
            "nuw" => flags = flags.union(InstFlags::NUW),
            "exact" => flags = flags.union(InstFlags::EXACT),
            other => {
                return Err(ParseError {
                    line,
                    col,
                    message: format!("unknown arithmetic flag suffix '.{other}'"),
                });
            }
        }
    }
    Ok(flags)
}

fn float_f64_to_ty_bits(v: f64, ty: TypeId) -> u128 {
    match ty {
        TypeId::F32 => (v as f32).to_bits() as u128,
        TypeId::F64 => v.to_bits() as u128,
        TypeId::F16 => crate::interp::f32_to_f16_bits(v as f32) as u128,
        TypeId::F128 => crate::interp::f64_to_f128_bits(v),
        _ => v.to_bits() as u128,
    }
}

// ===========================================================================
// Public parse_module & AST-to-IR resolution
// ===========================================================================

/// Parses canonical textual `wz-ir` syntax into a [`Module`].
pub fn parse_module(input: &str) -> Result<Module, ParseError> {
    let tokens = Lexer::new(input).tokenize()?;
    let mut parser = Parser::new(tokens);
    let ParsedModuleAst {
        target,
        global_asm,
        datas: parsed_datas,
        decls: parsed_decls,
        aliases: parsed_aliases,
    } = parser.parse_module_ast()?;

    // Pre-assign DataId and FuncId maps in exact source order
    let mut data_map: HashMap<String, DataId> = HashMap::new();
    for (idx, d) in parsed_datas.iter().enumerate() {
        let did = DataId::from_usize(idx);
        if data_map.insert(d.name.clone(), did).is_some() {
            return Err(ParseError {
                line: 1,
                col: 1,
                message: format!("duplicate data symbol '@{}'", d.name),
            });
        }
    }

    let mut func_map: HashMap<String, FuncId> = HashMap::new();
    for (idx, decl) in parsed_decls.iter().enumerate() {
        let fid = FuncId::from_usize(idx);
        let name = match decl {
            ParsedDecl::Extern(e) => &e.name,
            ParsedDecl::Func(f) => &f.name,
        };
        if func_map.insert(name.clone(), fid).is_some() {
            return Err(ParseError {
                line: 1,
                col: 1,
                message: format!("duplicate function symbol '@{name}'"),
            });
        }
    }

    let resolve_gref =
        |g: &ParsedGlobalRef, line: usize, col: usize| -> Result<GlobalRef, ParseError> {
            match g {
                ParsedGlobalRef::Data(name) => data_map
                    .get(name)
                    .copied()
                    .map(GlobalRef::Data)
                    .ok_or_else(|| ParseError {
                        line,
                        col,
                        message: format!("undefined data symbol '@{name}'"),
                    }),
                ParsedGlobalRef::Func(name) => func_map
                    .get(name)
                    .copied()
                    .map(GlobalRef::Func)
                    .ok_or_else(|| ParseError {
                        line,
                        col,
                        message: format!("undefined function symbol '@{name}'"),
                    }),
            }
        };

    let mut module = Module::new(target);
    module.global_asm = global_asm;

    for (idx, pd) in parsed_datas.into_iter().enumerate() {
        let mut relocs = Vec::with_capacity(pd.relocs.len());
        for pr in pd.relocs {
            relocs.push(DataReloc {
                offset: pr.offset,
                target: resolve_gref(&pr.target, pr.line, pr.col)?,
                addend: pr.addend,
                kind: pr.kind,
            });
        }
        module.data_objects.push(DataObject {
            id: DataId::from_usize(idx),
            name: pd.name,
            align: pd.align,
            section: pd.section,
            linkage: pd.linkage,
            visibility: pd.visibility,
            writable: pd.writable,
            bytes: pd.bytes,
            relocs,
        });
    }

    for (idx, decl) in parsed_decls.into_iter().enumerate() {
        let fid = FuncId::from_usize(idx);
        match decl {
            ParsedDecl::Extern(pe) => {
                let ext_idx = module.extern_funcs.len() as u32;
                module.extern_funcs.push(ExternFunc {
                    id: fid,
                    name: pe.name,
                    sig: pe.sig,
                    linkage: pe.linkage,
                    visibility: pe.visibility,
                });
                module.func_index.push(FuncEntry::Extern(ext_idx));
            }
            ParsedDecl::Func(pf) => {
                let func = resolve_function(fid, *pf, target.features, &func_map, &data_map)?;
                let fn_idx = module.functions.len() as u32;
                module.functions.push(func);
                module.func_index.push(FuncEntry::Defined(fn_idx));
            }
        }
    }

    for pa in parsed_aliases {
        let target = *func_map.get(&pa.target).ok_or_else(|| ParseError {
            line: pa.line,
            col: pa.col,
            message: format!("undefined alias target function '@{}'", pa.target),
        })?;
        module.aliases.push(FuncAlias {
            name: pa.name,
            target,
            linkage: pa.linkage,
            visibility: pa.visibility,
        });
    }

    Ok(module)
}

fn parse_canonical_v_index(name: &str) -> Option<usize> {
    let digits = name.strip_prefix('v')?;
    if digits.is_empty() || (digits.len() > 1 && digits.starts_with('0')) {
        return None;
    }
    digits.parse::<usize>().ok()
}

fn resolve_function(
    fid: FuncId,
    pf: ParsedFunc,
    default_features: CpuFeatures,
    func_map: &HashMap<String, FuncId>,
    data_map: &HashMap<String, DataId>,
) -> Result<Function, ParseError> {
    let personality = match pf.personality {
        Some(ref name) => Some(*func_map.get(name).ok_or_else(|| ParseError {
            line: pf.line,
            col: pf.col,
            message: format!("undefined personality function '@{name}'"),
        })?),
        None => None,
    };

    let meta = FunctionMeta {
        opt_level: pf.opt_level,
        calling_conv: pf.sig.calling_conv,
        target_features: pf.features.unwrap_or(default_features),
        cold: pf.cold,
        inline_hint: pf.inline_hint,
        no_inline: pf.no_inline,
        always_inline: pf.always_inline,
        personality,
        linkage: pf.linkage,
        visibility: pf.visibility,
        address_significant: pf.address_significant,
        pin_identity: false,
    };

    // Map blocks, slots, regions
    let mut block_map: HashMap<String, BlockId> = HashMap::new();
    for (idx, pb) in pf.blocks.iter().enumerate() {
        let bb = BlockId::from_usize(idx);
        if block_map.insert(pb.name.clone(), bb).is_some() {
            return Err(ParseError {
                line: pb.line,
                col: pb.col,
                message: format!("duplicate block label '{}'", pb.name),
            });
        }
    }

    let mut slot_map: HashMap<String, SlotId> = HashMap::new();
    for (idx, ps) in pf.slots.iter().enumerate() {
        let sid = SlotId::from_usize(idx);
        if slot_map.insert(ps.local_name.clone(), sid).is_some() {
            return Err(ParseError {
                line: pf.line,
                col: pf.col,
                message: format!("duplicate stack slot '%{}'", ps.local_name),
            });
        }
    }

    let mut region_map: HashMap<String, RegionId> = HashMap::new();
    for (idx, pr) in pf.regions.iter().enumerate() {
        let rid = RegionId::from_usize(idx);
        if region_map.insert(pr.name.clone(), rid).is_some() {
            return Err(ParseError {
                line: pr.line,
                col: pr.col,
                message: format!("duplicate region '{}'", pr.name),
            });
        }
    }

    // Collect all value definitions (params + inst results) and check if canonical %v0..%vN
    let mut all_val_defs: Vec<(String, TypeId, ValueFlags, usize, usize)> = Vec::new();
    for (name, ty, vflags) in &pf.params {
        all_val_defs.push((
            name.clone(),
            *ty,
            vflags.union(ValueFlags::IS_PARAM),
            pf.line,
            pf.col,
        ));
    }
    for pb in &pf.blocks {
        for pi in &pb.insts {
            if let Some((ref name, ty, vflags)) = pi.result {
                all_val_defs.push((name.clone(), ty, vflags, pi.line, pi.col));
            }
        }
    }

    let total_vals = all_val_defs.len();
    let mut is_canonical_bijection = true;
    let mut seen_canon = vec![false; total_vals];
    for (pos, (name, _, _, _, _)) in all_val_defs.iter().enumerate() {
        if let Some(vidx) = parse_canonical_v_index(name)
            && vidx < total_vals
            && !seen_canon[vidx]
        {
            if pos < pf.params.len() && vidx != pos {
                is_canonical_bijection = false;
                break;
            }
            seen_canon[vidx] = true;
        } else {
            is_canonical_bijection = false;
            break;
        }
    }

    let mut val_map: HashMap<String, ValueId> = HashMap::with_capacity(total_vals);
    let mut values_vec = vec![
        ValueMeta {
            def: 0,
            ty: TypeId::INVALID,
            flags: ValueFlags::NONE,
        };
        total_vals
    ];

    for (seq, (name, ty, flags, line, col)) in all_val_defs.into_iter().enumerate() {
        let assigned = if is_canonical_bijection {
            parse_canonical_v_index(&name).unwrap()
        } else {
            seq
        };
        let vid = ValueId::from_usize(assigned);
        if val_map.insert(name.clone(), vid).is_some() {
            return Err(ParseError {
                line,
                col,
                message: format!("duplicate SSA value definition '%{name}'"),
            });
        }
        values_vec[assigned] = ValueMeta {
            def: if seq < pf.params.len() {
                seq as u32
            } else {
                u32::MAX
            },
            ty,
            flags,
        };
    }

    let params_vec: Vec<ValueId> = pf.params.iter().map(|(n, _, _)| val_map[n]).collect();

    let mut func = Function {
        id: fid,
        name: pf.name,
        sig: pf.sig,
        meta,
        params: params_vec,
        blocks: Vec::with_capacity(pf.blocks.len()),
        insts: Vec::new(),
        inst_links: Vec::new(),
        values: values_vec,
        operand_pool: Vec::new(),
        cfg_edges: Vec::new(),
        slots: pf.slots.into_iter().map(|s| s.slot).collect(),
        regions: Vec::with_capacity(pf.regions.len()),
        aux_consts: Vec::new(),
        aux_calls: Vec::new(),
        aux_switches: Vec::new(),
        aux_eh: Vec::new(),
        aux_shuffles: Vec::new(),
        aux_asm: Vec::new(),
        branch_weights: Vec::new(),
        value_ranges: Vec::new(),
        param_deref: Vec::new(),
    };

    // Create blocks
    for pb in &pf.blocks {
        let bb = func.create_block();
        func.blocks[bb.index()].cold = pb.cold;
        if let Some(ref rname) = pb.region {
            let rid = *region_map.get(rname).ok_or_else(|| ParseError {
                line: pb.line,
                col: pb.col,
                message: format!("undefined region '{rname}'"),
            })?;
            func.blocks[bb.index()].region = rid;
        }
    }

    let lookup_val = |name: &str, line: usize, col: usize| -> Result<ValueId, ParseError> {
        val_map.get(name).copied().ok_or_else(|| ParseError {
            line,
            col,
            message: format!("undefined SSA value '%{name}'"),
        })
    };
    let lookup_bb = |name: &str, line: usize, col: usize| -> Result<BlockId, ParseError> {
        block_map.get(name).copied().ok_or_else(|| ParseError {
            line,
            col,
            message: format!("undefined basic block '{name}'"),
        })
    };
    let lookup_slot = |name: &str, line: usize, col: usize| -> Result<SlotId, ParseError> {
        slot_map.get(name).copied().ok_or_else(|| ParseError {
            line,
            col,
            message: format!("undefined stack slot '%{name}'"),
        })
    };
    let lookup_func = |name: &str, line: usize, col: usize| -> Result<FuncId, ParseError> {
        func_map.get(name).copied().ok_or_else(|| ParseError {
            line,
            col,
            message: format!("undefined function '@{name}'"),
        })
    };
    let lookup_gref =
        |g: &ParsedGlobalRef, line: usize, col: usize| -> Result<GlobalRef, ParseError> {
            match g {
                ParsedGlobalRef::Data(n) => data_map
                    .get(n)
                    .copied()
                    .map(GlobalRef::Data)
                    .ok_or_else(|| ParseError {
                        line,
                        col,
                        message: format!("undefined data symbol '@{n}'"),
                    }),
                ParsedGlobalRef::Func(n) => func_map
                    .get(n)
                    .copied()
                    .map(GlobalRef::Func)
                    .ok_or_else(|| ParseError {
                        line,
                        col,
                        message: format!("undefined function '@{n}'"),
                    }),
            }
        };

    // Track per-block InstIds to resolve EhScope { pad=bb:pos }
    let mut block_inst_ids: Vec<Vec<InstId>> = vec![Vec::new(); pf.blocks.len()];

    for (bb_idx, pb) in pf.blocks.into_iter().enumerate() {
        let bb = BlockId::from_usize(bb_idx);
        for pi in pb.insts {
            let line = pi.line;
            let col = pi.col;
            let res_vid = match pi.result {
                Some((ref vname, _, _)) => val_map[vname],
                None => ValueId::INVALID,
            };

            let inst = match pi.body {
                ParsedInstBody::ConstInt(v) => {
                    let idx = func.aux_consts.len() as u32;
                    func.aux_consts.push(ConstData::Int(v));
                    Inst {
                        op: Opcode::ConstInt,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start: idx,
                        ops_len: 0,
                        aux: 0,
                    }
                }
                ParsedInstBody::ConstFloat(bits) => {
                    let idx = func.aux_consts.len() as u32;
                    func.aux_consts.push(ConstData::Float(bits));
                    Inst {
                        op: Opcode::ConstFloat,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start: idx,
                        ops_len: 0,
                        aux: 0,
                    }
                }
                ParsedInstBody::ConstZero => Inst {
                    op: Opcode::ConstZero,
                    flags: InstFlags::NONE,
                    result: res_vid,
                    ops_start: 0,
                    ops_len: 0,
                    aux: 0,
                },
                ParsedInstBody::ConstUndef => Inst {
                    op: Opcode::ConstUndef,
                    flags: InstFlags::NONE,
                    result: res_vid,
                    ops_start: 0,
                    ops_len: 0,
                    aux: 0,
                },
                ParsedInstBody::ConstPoison => Inst {
                    op: Opcode::ConstPoison,
                    flags: InstFlags::NONE,
                    result: res_vid,
                    ops_start: 0,
                    ops_len: 0,
                    aux: 0,
                },
                ParsedInstBody::ConstVec(raw) => {
                    if raw.len() > 64 {
                        return Err(ParseError {
                            line,
                            col,
                            message: format!("const_vec length {} > 64 bytes", raw.len()),
                        });
                    }
                    let mut bytes = [0u8; 64];
                    bytes[..raw.len()].copy_from_slice(&raw);
                    let idx = func.aux_consts.len() as u32;
                    func.aux_consts.push(ConstData::Vec {
                        bytes,
                        len: raw.len() as u8,
                    });
                    Inst {
                        op: Opcode::ConstVec,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start: idx,
                        ops_len: 0,
                        aux: 0,
                    }
                }
                ParsedInstBody::Phi(pairs) => {
                    let mut words = Vec::with_capacity(pairs.len() * 2);
                    for (bn, vn) in pairs {
                        words.push(lookup_bb(&bn, line, col)?.raw());
                        words.push(lookup_val(&vn, line, col)?.raw());
                    }
                    let (ops_start, ops_len) = func.push_operands(&words);
                    Inst {
                        op: Opcode::Phi,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::ExtractResult(vn, idx) => {
                    let v = lookup_val(&vn, line, col)?;
                    let (ops_start, ops_len) = func.push_operands(&[v.raw()]);
                    Inst {
                        op: Opcode::ExtractResult,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: idx,
                    }
                }
                ParsedInstBody::Jump(target) => {
                    let t = lookup_bb(&target, line, col)?;
                    let (ops_start, ops_len) = func.push_operands(&[t.raw()]);
                    Inst {
                        op: Opcode::Jump,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::Branch(c, t, e) => {
                    let cv = lookup_val(&c, line, col)?;
                    let tb = lookup_bb(&t, line, col)?;
                    let eb = lookup_bb(&e, line, col)?;
                    let (ops_start, ops_len) = func.push_operands(&[cv.raw(), tb.raw(), eb.raw()]);
                    Inst {
                        op: Opcode::Branch,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::Switch(scrut, def_bb, cases) => {
                    let sv = lookup_val(&scrut, line, col)?;
                    let db = lookup_bb(&def_bb, line, col)?;
                    let mut resolved_cases = Vec::with_capacity(cases.len());
                    for (k, bn) in cases {
                        resolved_cases.push((k, lookup_bb(&bn, line, col)?));
                    }
                    let aux = u16::try_from(func.aux_switches.len()).map_err(|_| ParseError {
                        line,
                        col,
                        message: "switch auxiliary table overflow (> u16::MAX)".to_owned(),
                    })?;
                    func.aux_switches.push(SwitchData {
                        cases: resolved_cases,
                    });
                    let (ops_start, ops_len) = func.push_operands(&[sv.raw(), db.raw()]);
                    Inst {
                        op: Opcode::Switch,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                ParsedInstBody::Return(vals) => {
                    let mut words = Vec::with_capacity(vals.len());
                    for vn in vals {
                        words.push(lookup_val(&vn, line, col)?.raw());
                    }
                    let (ops_start, ops_len) = func.push_operands(&words);
                    Inst {
                        op: Opcode::Return,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::Unreachable => Inst {
                    op: Opcode::Unreachable,
                    flags: InstFlags::NONE,
                    result: res_vid,
                    ops_start: 0,
                    ops_len: 0,
                    aux: 0,
                },
                ParsedInstBody::Trap(code) => Inst {
                    op: Opcode::Trap,
                    flags: InstFlags::NONE,
                    result: res_vid,
                    ops_start: 0,
                    ops_len: 0,
                    aux: code as u16,
                },
                ParsedInstBody::Call {
                    op,
                    target,
                    callee_ptr,
                    args,
                    normal_bb,
                    unwind_bb,
                    fixed_arg_count,
                    funclet,
                } => {
                    let ct = match target {
                        ParsedCallTarget::Direct(sym) => {
                            CallTarget::Direct(lookup_func(&sym, line, col)?)
                        }
                        ParsedCallTarget::Indirect(sig) => CallTarget::Indirect(sig),
                    };
                    let ft = match funclet {
                        Some(ref fn_tok) => Some(lookup_val(fn_tok, line, col)?),
                        None => None,
                    };
                    let aux = u16::try_from(func.aux_calls.len()).map_err(|_| ParseError {
                        line,
                        col,
                        message: "call auxiliary table overflow (> u16::MAX)".to_owned(),
                    })?;
                    func.aux_calls.push(CallData {
                        target: ct,
                        fixed_arg_count,
                        funclet: ft,
                    });
                    let mut words = Vec::new();
                    if let (Some(n), Some(u)) = (normal_bb, unwind_bb) {
                        words.push(lookup_bb(&n, line, col)?.raw());
                        words.push(lookup_bb(&u, line, col)?.raw());
                    }
                    if let Some(ptr) = callee_ptr {
                        words.push(lookup_val(&ptr, line, col)?.raw());
                    }
                    for a in args {
                        words.push(lookup_val(&a, line, col)?.raw());
                    }
                    let (ops_start, ops_len) = func.push_operands(&words);
                    Inst {
                        op,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                ParsedInstBody::LandingPad {
                    personality,
                    is_cleanup,
                    clauses,
                } => {
                    let pers = lookup_func(&personality, line, col)?;
                    let mut rclauses = Vec::with_capacity(clauses.len());
                    for cl in clauses {
                        rclauses.push(match cl {
                            ParsedEhClause::Catch(g) => {
                                EhClause::Catch(lookup_gref(&g, line, col)?)
                            }
                            ParsedEhClause::CatchAll => EhClause::CatchAll,
                            ParsedEhClause::Filter(gs) => {
                                let mut rgs = Vec::with_capacity(gs.len());
                                for g in gs {
                                    rgs.push(lookup_gref(&g, line, col)?);
                                }
                                EhClause::Filter(rgs)
                            }
                        });
                    }
                    let aux = u16::try_from(func.aux_eh.len()).map_err(|_| ParseError {
                        line,
                        col,
                        message: "EH auxiliary table overflow (> u16::MAX)".to_owned(),
                    })?;
                    func.aux_eh.push(EhAux::LandingPad {
                        personality: pers,
                        is_cleanup,
                        clauses: rclauses,
                    });
                    Inst {
                        op: Opcode::LandingPad,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start: 0,
                        ops_len: 0,
                        aux,
                    }
                }
                ParsedInstBody::Resume(v) => {
                    let val = lookup_val(&v, line, col)?;
                    let (ops_start, ops_len) = func.push_operands(&[val.raw()]);
                    Inst {
                        op: Opcode::Resume,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::CatchSwitch {
                    parent_pad,
                    handlers,
                    unwind_dest,
                } => {
                    let pp = match parent_pad {
                        Some(ref p) => Some(lookup_val(p, line, col)?),
                        None => None,
                    };
                    let mut hs = Vec::with_capacity(handlers.len());
                    for h in handlers {
                        hs.push(lookup_bb(&h, line, col)?);
                    }
                    let ud = match unwind_dest {
                        Some(ref u) => Some(lookup_bb(u, line, col)?),
                        None => None,
                    };
                    let aux = u16::try_from(func.aux_eh.len()).map_err(|_| ParseError {
                        line,
                        col,
                        message: "EH auxiliary table overflow (> u16::MAX)".to_owned(),
                    })?;
                    func.aux_eh.push(EhAux::CatchSwitch {
                        parent_pad: pp,
                        handlers: hs,
                        unwind_dest: ud,
                    });
                    Inst {
                        op: Opcode::CatchSwitch,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start: 0,
                        ops_len: 0,
                        aux,
                    }
                }
                ParsedInstBody::CatchPad { switch_token, args } => {
                    let mut words = Vec::with_capacity(1 + args.len());
                    words.push(lookup_val(&switch_token, line, col)?.raw());
                    for a in args {
                        words.push(lookup_val(&a, line, col)?.raw());
                    }
                    let (ops_start, ops_len) = func.push_operands(&words);
                    Inst {
                        op: Opcode::CatchPad,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::CleanupPad { parent_pad, args } => {
                    let mut words = Vec::new();
                    let flags = if let Some(ref p) = parent_pad {
                        words.push(lookup_val(p, line, col)?.raw());
                        InstFlags::HAS_PARENT_PAD
                    } else {
                        InstFlags::NONE
                    };
                    for a in args {
                        words.push(lookup_val(&a, line, col)?.raw());
                    }
                    let (ops_start, ops_len) = func.push_operands(&words);
                    Inst {
                        op: Opcode::CleanupPad,
                        flags,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::CatchRet(pad, target) => {
                    let pv = lookup_val(&pad, line, col)?;
                    let tb = lookup_bb(&target, line, col)?;
                    let (ops_start, ops_len) = func.push_operands(&[pv.raw(), tb.raw()]);
                    Inst {
                        op: Opcode::CatchRet,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::CleanupRet(pad, unwind) => {
                    let pv = lookup_val(&pad, line, col)?;
                    let (flags, words) = match unwind {
                        Some(ref u) => (
                            InstFlags::HAS_UNWIND_DEST,
                            vec![pv.raw(), lookup_bb(u, line, col)?.raw()],
                        ),
                        None => (InstFlags::NONE, vec![pv.raw()]),
                    };
                    let (ops_start, ops_len) = func.push_operands(&words);
                    Inst {
                        op: Opcode::CleanupRet,
                        flags,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::ValOps {
                    op,
                    flags,
                    aux,
                    vals,
                } => {
                    let mut words = Vec::with_capacity(vals.len());
                    for vn in vals {
                        words.push(lookup_val(&vn, line, col)?.raw());
                    }
                    let (ops_start, ops_len) = func.push_operands(&words);
                    Inst {
                        op,
                        flags,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                ParsedInstBody::SlotOp(op, sname) => {
                    let sid = lookup_slot(&sname, line, col)?;
                    let (ops_start, ops_len) = func.push_operands(&[sid.raw()]);
                    Inst {
                        op,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::GlobalAddr(gref) => {
                    let (flags, raw_id) = match lookup_gref(&gref, line, col)? {
                        GlobalRef::Data(d) => (InstFlags::NONE, d.raw()),
                        GlobalRef::Func(f) => (InstFlags::GLOBAL_IS_FUNC, f.raw()),
                    };
                    let (ops_start, ops_len) = func.push_operands(&[raw_id]);
                    Inst {
                        op: Opcode::AddrOfGlobal,
                        flags,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::MemLoad {
                    op,
                    flags,
                    aux,
                    ptr,
                    align,
                } => {
                    let pv = lookup_val(&ptr, line, col)?;
                    let (ops_start, ops_len) = func.push_operands(&[pv.raw(), align]);
                    Inst {
                        op,
                        flags,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                ParsedInstBody::MemStore {
                    op,
                    flags,
                    aux,
                    ptr,
                    val,
                    align,
                } => {
                    let pv = lookup_val(&ptr, line, col)?;
                    let vv = lookup_val(&val, line, col)?;
                    let (ops_start, ops_len) = func.push_operands(&[pv.raw(), vv.raw(), align]);
                    Inst {
                        op,
                        flags,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                ParsedInstBody::MemBulk {
                    op,
                    flags,
                    a,
                    b,
                    c,
                    align,
                } => {
                    let av = lookup_val(&a, line, col)?;
                    let bv = lookup_val(&b, line, col)?;
                    let cv = lookup_val(&c, line, col)?;
                    let (ops_start, ops_len) =
                        func.push_operands(&[av.raw(), bv.raw(), cv.raw(), align]);
                    Inst {
                        op,
                        flags,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::AtomicCmpXchg {
                    flags,
                    aux,
                    ptr,
                    expected,
                    desired,
                    align,
                } => {
                    let pv = lookup_val(&ptr, line, col)?;
                    let ev = lookup_val(&expected, line, col)?;
                    let dv = lookup_val(&desired, line, col)?;
                    let (ops_start, ops_len) =
                        func.push_operands(&[pv.raw(), ev.raw(), dv.raw(), align]);
                    Inst {
                        op: Opcode::AtomicCmpXchg,
                        flags,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                ParsedInstBody::Fence { flags, aux } => Inst {
                    op: Opcode::Fence,
                    flags,
                    result: res_vid,
                    ops_start: 0,
                    ops_len: 0,
                    aux,
                },
                ParsedInstBody::VecShuffle(a, b, lanes) => {
                    let av = lookup_val(&a, line, col)?;
                    let bv = lookup_val(&b, line, col)?;
                    let sm = ShuffleMask::from_slice(&lanes).ok_or_else(|| ParseError {
                        line,
                        col,
                        message: "vec_shuffle mask exceeds 64 lanes".to_owned(),
                    })?;
                    let aux = u16::try_from(func.aux_shuffles.len()).map_err(|_| ParseError {
                        line,
                        col,
                        message: "shuffle auxiliary table overflow (> u16::MAX)".to_owned(),
                    })?;
                    func.aux_shuffles.push(sm);
                    let (ops_start, ops_len) = func.push_operands(&[av.raw(), bv.raw()]);
                    Inst {
                        op: Opcode::VecShuffle,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                ParsedInstBody::VecMaskedLoad {
                    ptr,
                    mask,
                    passthru,
                    align,
                } => {
                    let pv = lookup_val(&ptr, line, col)?;
                    let mv = lookup_val(&mask, line, col)?;
                    let passv = lookup_val(&passthru, line, col)?;
                    let (ops_start, ops_len) =
                        func.push_operands(&[pv.raw(), mv.raw(), passv.raw(), align]);
                    Inst {
                        op: Opcode::VecMaskedLoad,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::VecMaskedStore {
                    ptr,
                    mask,
                    val,
                    align,
                } => {
                    let pv = lookup_val(&ptr, line, col)?;
                    let mv = lookup_val(&mask, line, col)?;
                    let vv = lookup_val(&val, line, col)?;
                    let (ops_start, ops_len) =
                        func.push_operands(&[pv.raw(), mv.raw(), vv.raw(), align]);
                    Inst {
                        op: Opcode::VecMaskedStore,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                ParsedInstBody::InlineAsm {
                    template,
                    operands,
                    clobbers,
                    options,
                } => {
                    let mut rops = Vec::with_capacity(operands.len());
                    for op in operands {
                        rops.push(match op {
                            ParsedAsmOp::In { constraint, value } => AsmOperandKind::In {
                                constraint,
                                value: lookup_val(&value, line, col)?,
                            },
                            ParsedAsmOp::Out { constraint, ty } => {
                                AsmOperandKind::Out { constraint, ty }
                            }
                            ParsedAsmOp::InOut {
                                constraint,
                                in_value,
                                out_ty,
                            } => AsmOperandKind::InOut {
                                constraint,
                                in_value: lookup_val(&in_value, line, col)?,
                                out_ty,
                            },
                            ParsedAsmOp::LateOut { constraint, ty } => {
                                AsmOperandKind::LateOut { constraint, ty }
                            }
                            ParsedAsmOp::InLateOut {
                                constraint,
                                in_value,
                                out_ty,
                            } => AsmOperandKind::InLateOut {
                                constraint,
                                in_value: lookup_val(&in_value, line, col)?,
                                out_ty,
                            },
                            ParsedAsmOp::Sym(g) => AsmOperandKind::Sym(lookup_gref(&g, line, col)?),
                            ParsedAsmOp::Const(c) => AsmOperandKind::Const(c),
                        });
                    }
                    let aux = u16::try_from(func.aux_asm.len()).map_err(|_| ParseError {
                        line,
                        col,
                        message: "inline asm auxiliary table overflow (> u16::MAX)".to_owned(),
                    })?;
                    func.aux_asm.push(AsmData {
                        template,
                        operands: rops,
                        clobbers,
                        options,
                    });
                    Inst {
                        op: Opcode::InlineAsm,
                        flags: InstFlags::NONE,
                        result: res_vid,
                        ops_start: 0,
                        ops_len: 0,
                        aux,
                    }
                }
            };

            let inst_id = func.append_inst(bb, inst);
            if res_vid.is_valid() {
                func.values[res_vid.index()].def = inst_id.raw();
            }
            block_inst_ids[bb_idx].push(inst_id);
        }
    }

    // Resolve regions after all instructions exist (so EhScope pad=bb:pos resolves cleanly)
    for (idx, pr) in pf.regions.into_iter().enumerate() {
        let rid = RegionId::from_usize(idx);
        let parent = match pr.parent {
            Some(ref pname) => *region_map.get(pname).ok_or_else(|| ParseError {
                line: pr.line,
                col: pr.col,
                message: format!("undefined parent region '{pname}'"),
            })?,
            None => RegionId::INVALID,
        };
        let kind = match pr.kind {
            ParsedRegionKind::Loop {
                header,
                latches,
                depth,
            } => {
                let h = lookup_bb(&header, pr.line, pr.col)?;
                let mut ls = Vec::with_capacity(latches.len());
                for l in latches {
                    ls.push(lookup_bb(&l, pr.line, pr.col)?);
                }
                RegionKind::Loop {
                    header: h,
                    latches: ls,
                    depth,
                }
            }
            ParsedRegionKind::Cold => RegionKind::Cold,
            ParsedRegionKind::EhScope {
                pad_block,
                pad_pos,
                pad_raw,
                is_funclet,
            } => {
                let pad_inst = if let Some(ref bname) = pad_block {
                    let bb = lookup_bb(bname, pr.line, pr.col)?;
                    *block_inst_ids[bb.index()]
                        .get(pad_pos)
                        .ok_or_else(|| ParseError {
                            line: pr.line,
                            col: pr.col,
                            message: format!(
                                "eh_scope pad {bname}:{pad_pos} out of bounds for block"
                            ),
                        })?
                } else {
                    InstId::new(pad_raw.unwrap_or(u32::MAX))
                };
                RegionKind::EhScope {
                    pad_inst,
                    is_funclet,
                }
            }
        };
        func.regions.push(crate::func::Region {
            id: rid,
            parent,
            kind,
        });
    }

    for pbw in pf.branch_weights {
        let bb = lookup_bb(&pbw.block, pbw.line, pbw.col)?;
        func.branch_weights
            .push((bb, pbw.true_weight, pbw.false_weight));
    }
    for pvr in pf.value_ranges {
        let vid = lookup_val(&pvr.val, pvr.line, pvr.col)?;
        func.value_ranges.push((vid, pvr.range));
    }
    for ppd in pf.param_deref {
        func.param_deref
            .push((ppd.param_idx, ppd.bytes, ppd.align));
    }

    func.recompute_cfg();
    Ok(func)
}

/// Collapses an all-plain parsed parameter attribute list to the canonical empty form.
fn canonical_param_attrs(attrs: Vec<ParamAttrs>) -> Vec<ParamAttrs> {
    if attrs.iter().all(ParamAttrs::is_plain) {
        Vec::new()
    } else {
        attrs
    }
}

/// Collapses an all-plain parsed return attribute list to the canonical empty form.
fn canonical_ret_attrs(attrs: Vec<RetAttrs>) -> Vec<RetAttrs> {
    if attrs.iter().all(RetAttrs::is_plain) {
        Vec::new()
    } else {
        attrs
    }
}

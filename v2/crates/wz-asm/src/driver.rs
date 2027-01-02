//! Target-agnostic `global_asm!` assembly driver (`ArchAsmEmitter`).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_obj::{
    Linkage as ObjLinkage, ObjSymbolId, RelocKind as ObjRelocKind, Relocation,
    SectionKind as ObjSectionKind, UnwindRecord, Visibility as ObjVisibility,
};
use wz_target::{Arch, ObjectFormat, TargetSpec};

use crate::AsmError;
use crate::cfi::{CfiBuilder, CfiDirective, parse_cfi_directive};
use crate::directives::{
    SectionState, SyntaxMode, parse_align_directive, parse_comm_directive, parse_expr_list,
    parse_fill_directive, parse_section_spec, parse_string_data_directive, parse_symbol_list,
    parse_syntax_directive,
};
use crate::expr::{ExprEnv, ExprValue, RelocModifier, eval_expr};
use crate::lexer::{CommentStyle, is_valid_symbol_name, split_csv_respecting_quotes};
use crate::macros::MacroPreprocessor;
use crate::seh::{SehBuilder, SehDirective, parse_seh_directive};

/// Maximum byte count accepted by a single `.zero` / `.space` / `.skip` / `.fill` directive
/// in an initialized data section (16 MiB).
pub const MAX_INIT_ZERO_FILL: u64 = 16 * 1024 * 1024;

/// One function symbol assembled from module-level `global_asm!`.
#[derive(Clone, Debug)]
pub struct GlobalAsmFunction {
    pub sym: ObjSymbolId,
    /// Exact linker symbol name as written in the assembly (`verbatim_name: true`).
    pub name: String,
    pub linkage: ObjLinkage,
    pub visibility: ObjVisibility,
    pub section_override: Option<String>,
    pub comdat: Option<String>,
    pub bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<Relocation>,
    /// Platform unwind metadata synthesized from `.cfi_*` (DWARF) or `.seh_*` (Windows).
    pub unwind: Option<UnwindRecord>,
}

/// One static data object (or zero-byte section anchor) assembled from `global_asm!`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAsmData {
    pub sym: ObjSymbolId,
    pub name: String,
    pub linkage: ObjLinkage,
    pub visibility: ObjVisibility,
    pub section: ObjSectionKind,
    pub section_override: Option<String>,
    pub comdat: Option<String>,
    pub bytes: Vec<u8>,
    pub zero_fill_len: u64,
    pub align: u32,
    pub relocs: Vec<Relocation>,
    pub retained: bool,
}

/// An external symbol referenced solely by `global_asm!` (not already declared by IR).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAsmExtern {
    pub sym: ObjSymbolId,
    pub name: String,
    pub weak_import: bool,
}

/// A symbol alias defined via `.set alias, target` or `.equ alias, target`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAsmAlias {
    pub name: String,
    pub target: String,
    pub linkage: ObjLinkage,
    pub visibility: ObjVisibility,
}

/// Passthrough assembler metadata directives collected by the driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlobalAsmDirective {
    Symver { name: String, version: String },
    SubsectionsViaSymbols,
}

/// An interior function entry point (e.g. Mach-O `.alt_entry` or global label inside
/// an active `.cfi_startproc`/`.seh_proc`) bound at `offset` bytes inside `target`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAsmFunctionAlias {
    pub sym: ObjSymbolId,
    pub target: ObjSymbolId,
    pub name: String,
    pub linkage: ObjLinkage,
    pub visibility: ObjVisibility,
    pub offset: u64,
    pub alt_entry: bool,
}

/// Complete assembled output of all `global_asm!` blocks in a module.
#[derive(Clone, Debug, Default)]
pub struct GlobalAsmOutput {
    pub functions: Vec<GlobalAsmFunction>,
    pub function_aliases: Vec<GlobalAsmFunctionAlias>,
    pub data_objects: Vec<GlobalAsmData>,
    pub extern_syms: Vec<GlobalAsmExtern>,
    pub weak_extern_syms: Vec<ObjSymbolId>,
    pub aliases: Vec<GlobalAsmAlias>,
    pub directives: Vec<GlobalAsmDirective>,
}

/// One parsed statement/event inside a `.text` function body handed to [`ArchAsmEmitter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FnEvent {
    NumericLabel(u32),
    LocalLabel(String),
    Align { align: u32, fill: u8 },
    Instruction {
        mnemonic: String,
        operands: String,
        syntax: SyntaxMode,
        raw_stmt: String,
    },
    RawBytes(Vec<u8>),
    Cfi(CfiDirective),
    Seh(SehDirective),
}

/// Input bundle passed to [`ArchAsmEmitter::assemble_function`].
pub struct FunctionAsmInput<'a> {
    pub name: &'a str,
    pub align: u32,
    pub events: &'a [FnEvent],
    pub equ_env: &'a ExprEnv,
    pub target: TargetSpec,
}

/// Result returned by [`ArchAsmEmitter::assemble_function`].
#[derive(Clone, Debug)]
pub struct AssembledFunctionBody {
    pub bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<Relocation>,
    /// Final post-relaxation byte offset of each event in `FunctionAsmInput::events`.
    /// Must have length `input.events.len()`.
    pub event_offsets: Vec<u32>,
}

/// Callback interface allowing [`ArchAsmEmitter`] to resolve linker symbols to `ObjSymbolId`.
pub trait SymbolResolver {
    /// Resolves `name` to an existing or freshly allocated `ObjSymbolId`.
    fn resolve(&mut self, name: &str) -> ObjSymbolId;
    /// Returns `true` if `name` is defined within the current module or `global_asm!` unit.
    fn is_defined_locally(&self, name: &str) -> bool;
}

/// Target-specific machine-code emitter plugged into [`assemble_global_asm`].
pub trait ArchAsmEmitter {
    fn arch(&self) -> Arch;
    fn default_syntax(&self) -> SyntaxMode {
        SyntaxMode::Intel
    }
    fn default_text_align(&self) -> u32 {
        match self.arch() {
            Arch::AArch64 => 4,
            _ => 1,
        }
    }
    /// Assembles one parsed `.text` function body into bytes, relocations, and per-event offsets.
    fn assemble_function(
        &mut self,
        input: &FunctionAsmInput<'_>,
        resolver: &mut dyn SymbolResolver,
    ) -> Result<AssembledFunctionBody, AsmError>;
}

/// Pre-existing IR symbol table passed into [`assemble_global_asm`].
#[derive(Clone, Debug, Default)]
pub struct ExistingSymbols {
    /// Existing `extern_funcs` linker names -> `ObjSymbolId` (reused in-place if defined by `global_asm!`).
    pub extern_funcs: FxHashMap<String, ObjSymbolId>,
    /// Existing `extern` static/data linker names -> `ObjSymbolId` (reused in-place if defined by `global_asm!`).
    pub extern_data: FxHashMap<String, ObjSymbolId>,
    /// All existing module symbols (defined funcs, extern funcs, data objects) -> `ObjSymbolId`.
    pub all_syms: FxHashMap<String, ObjSymbolId>,
}

#[derive(Clone, Debug)]
struct RawFunc {
    name: String,
    align: u32,
    section_override: Option<String>,
    comdat: Option<String>,
    events: Vec<FnEvent>,
    interior_syms: Vec<(String, usize)>,
}

#[derive(Clone, Debug)]
enum DataItem {
    Bytes(Vec<u8>),
    Zero { count: u64, fill: u8 },
    Align { align: u32, fill: u8, max_skip: Option<u32> },
    Label(String),
    Reloc32 { sym: String, addend: i64, imgrel: bool },
    Reloc64 { sym: String, addend: i64 },
    SymDiff { width: u8, lhs: String, rhs: String, addend: i64 },
}

#[derive(Clone, Debug)]
struct RawData {
    name: Option<String>,
    section: ObjSectionKind,
    section_override: Option<String>,
    comdat: Option<String>,
    align: u32,
    retained: bool,
    allow_empty: bool,
    force_linkage: Option<ObjLinkage>,
    items: Vec<DataItem>,
}

struct DriverResolver<'a> {
    all_syms: &'a mut FxHashMap<String, ObjSymbolId>,
    seen_defined: &'a FxHashSet<String>,
    weaks: &'a FxHashSet<String>,
    next_sym: &'a mut u32,
    extra_externs: &'a mut Vec<GlobalAsmExtern>,
}

impl SymbolResolver for DriverResolver<'_> {
    fn resolve(&mut self, name: &str) -> ObjSymbolId {
        if let Some(&sym) = self.all_syms.get(name) {
            return sym;
        }
        let sym = ObjSymbolId(*self.next_sym);
        *self.next_sym += 1;
        self.all_syms.insert(name.to_owned(), sym);
        self.extra_externs.push(GlobalAsmExtern {
            sym,
            name: name.to_owned(),
            weak_import: self.weaks.contains(name),
        });
        sym
    }

    fn is_defined_locally(&self, name: &str) -> bool {
        self.seen_defined.contains(name)
    }
}

fn is_local_label_name(name: &str, obj_fmt: ObjectFormat) -> bool {
    name.starts_with(".L")
        || (obj_fmt == ObjectFormat::MachO && (name.starts_with("LBB") || name.starts_with("Ltmp")))
}

/// Computes the canonical linker name of an IR symbol on `obj_fmt`.
pub fn linker_name_for_ir(name: &str, obj_fmt: ObjectFormat) -> String {
    if let Some(stripped) = name.strip_prefix('\x01') {
        stripped.to_owned()
    } else if obj_fmt == ObjectFormat::MachO {
        let mut s = String::with_capacity(name.len() + 1);
        s.push('_');
        s.push_str(name);
        s
    } else {
        name.to_owned()
    }
}

/// Assembles all `blocks` of module-level `global_asm!` using `emitter`.
pub fn assemble_global_asm(
    blocks: &[String],
    target: TargetSpec,
    existing: &ExistingSymbols,
    next_sym: &mut u32,
    emitter: &mut dyn ArchAsmEmitter,
) -> Result<GlobalAsmOutput, AsmError> {
    if blocks.iter().all(|s| s.trim().is_empty()) {
        return Ok(GlobalAsmOutput::default());
    }

    let arch = target.arch;
    let obj_fmt = target.object_format();
    let comment_style = CommentStyle::for_arch(arch);

    let mut preproc = MacroPreprocessor::new();
    let pre = preproc.preprocess_blocks(blocks, comment_style)?;
    let mut equ_env = pre.equ_env;

    let mut syntax = emitter.default_syntax();
    let mut globals: FxHashSet<String> = FxHashSet::default();
    let mut locals: FxHashSet<String> = FxHashSet::default();
    let mut weaks: FxHashSet<String> = FxHashSet::default();
    let mut weak_order: Vec<String> = Vec::new();
    let mut hiddens: FxHashSet<String> = FxHashSet::default();
    let mut protecteds: FxHashSet<String> = FxHashSet::default();
    let mut retained_syms: FxHashSet<String> = FxHashSet::default();
    let mut alt_entries: FxHashSet<String> = FxHashSet::default();
    let mut raw_aliases: Vec<(String, String)> = Vec::new();
    let mut directives: Vec<GlobalAsmDirective> = Vec::new();

    let mut raw_funcs: Vec<RawFunc> = Vec::new();
    let mut raw_data: Vec<RawData> = Vec::new();
    let mut current_func: Option<RawFunc> = None;
    let mut current_data: Option<RawData> = None;
    let mut pending_fn_events: Vec<FnEvent> = Vec::new();
    let mut cfi_active = false;
    let mut seh_active = false;

    let mut current_section = SectionState::Text {
        override_spec: None,
        comdat: None,
    };
    let mut prev_section = current_section.clone();
    let mut section_stack: Vec<(SectionState, SectionState)> = Vec::new();
    let mut section_had_items = false;
    let mut pending_align: u32 = current_section.default_align(arch);

    let finish_items = |current_func: &mut Option<RawFunc>,
                        current_data: &mut Option<RawData>,
                        raw_funcs: &mut Vec<RawFunc>,
                        raw_data: &mut Vec<RawData>| {
        if let Some(f) = current_func.take() {
            raw_funcs.push(f);
        }
        if let Some(d) = current_data.take() {
            raw_data.push(d);
        }
    };

    let leave_section = |current_section: &SectionState,
                         section_had_items: bool,
                         current_func: &mut Option<RawFunc>,
                         current_data: &mut Option<RawData>,
                         raw_funcs: &mut Vec<RawFunc>,
                         raw_data: &mut Vec<RawData>| {
        finish_items(current_func, current_data, raw_funcs, raw_data);
        if !section_had_items
            && let SectionState::Data {
                kind,
                override_spec,
                comdat,
                retained,
                emit_empty_anchor: true,
            } = current_section
        {
            raw_data.push(RawData {
                name: None,
                section: kind.clone(),
                section_override: override_spec.clone(),
                comdat: comdat.clone(),
                align: 1,
                retained: *retained,
                allow_empty: true,
                force_linkage: None,
                items: Vec::new(),
            });
        }
    };

    fn ensure_current_data<'a>(
        current_data: &'a mut Option<RawData>,
        current_section: &SectionState,
        pending_align: &mut u32,
        section_had_items: &mut bool,
    ) -> Result<&'a mut RawData, AsmError> {
        let SectionState::Data {
            kind,
            override_spec,
            comdat,
            retained,
            ..
        } = current_section
        else {
            return Err(AsmError::unsupported(
                "data directive outside a data section",
            ));
        };
        *section_had_items = true;
        if current_data.is_none() {
            *current_data = Some(RawData {
                name: None,
                section: kind.clone(),
                section_override: override_spec.clone(),
                comdat: comdat.clone(),
                align: (*pending_align).max(1),
                retained: *retained,
                allow_empty: false,
                force_linkage: None,
                items: Vec::new(),
            });
            *pending_align = 1;
        }
        Ok(current_data.as_mut().unwrap())
    }

    for line in &pre.lines {
        let mut stmt = line.trim();
        if stmt.is_empty() {
            continue;
        }

        // Consume leading labels (`foo: bar: inst`).
        while let Some(colon) = stmt.find(':') {
            // A relocation operand in ".4byte :imgrel:symbol" is not a label.
            let prefix = &stmt[..colon];
            if prefix.ends_with(char::is_whitespace)
                && let Some((modifier, _)) = stmt[colon + 1..].split_once(':')
                && RelocModifier::from_colon_prefix(modifier).is_some()
            {
                break;
            }
            let head = prefix.trim();
            if head.is_empty() || head.contains(char::is_whitespace) || head.starts_with('"') {
                break;
            }
            if head.bytes().all(|b| b.is_ascii_digit()) {
                let num: u32 = head.parse().map_err(|_| {
                    AsmError::unsupported(format!("numeric label `{head}`"))
                })?;
                if !current_section.is_text() {
                    return Err(AsmError::unsupported("numeric label outside .text section"));
                }
                let Some(cur) = current_func.as_mut() else {
                    return Err(AsmError::unsupported(
                        "numeric label before any function symbol",
                    ));
                };
                cur.events.push(FnEvent::NumericLabel(num));
                stmt = stmt[colon + 1..].trim();
                continue;
            }
            if !is_valid_symbol_name(head) {
                break;
            }
            match &current_section {
                SectionState::Text {
                    override_spec,
                    comdat,
                } => {
                    section_had_items = true;
                    if is_local_label_name(head, obj_fmt)
                        && !globals.contains(head)
                        && !weaks.contains(head)
                        && !alt_entries.contains(head)
                        && let Some(cur) = current_func.as_mut()
                    {
                        cur.events.push(FnEvent::LocalLabel(head.to_owned()));
                    } else if let Some(cur) = current_func.as_mut()
                        && (alt_entries.contains(head) || cfi_active || seh_active)
                    {
                        let ev_idx = cur.events.len();
                        cur.events.push(FnEvent::LocalLabel(head.to_owned()));
                        cur.interior_syms.push((head.to_owned(), ev_idx));
                    } else {
                        finish_items(
                            &mut current_func,
                            &mut current_data,
                            &mut raw_funcs,
                            &mut raw_data,
                        );
                        cfi_active = false;
                        seh_active = false;
                        let mut events = std::mem::take(&mut pending_fn_events);
                        if !events.is_empty() {
                            // Keep any pre-label `.seh_proc` / `.cfi_startproc`.
                        }
                        let min_align = emitter.default_text_align();
                        current_func = Some(RawFunc {
                            name: head.to_owned(),
                            align: pending_align.max(min_align),
                            section_override: override_spec.clone(),
                            comdat: comdat.clone(),
                            events: std::mem::take(&mut events),
                            interior_syms: Vec::new(),
                        });
                        pending_align = min_align;
                    }
                }
                SectionState::Data {
                    kind,
                    override_spec,
                    comdat,
                    retained,
                    ..
                } => {
                    section_had_items = true;
                    if is_local_label_name(head, obj_fmt)
                        && !globals.contains(head)
                        && !weaks.contains(head)
                        && let Some(cur) = current_data.as_mut()
                    {
                        cur.items.push(DataItem::Label(head.to_owned()));
                    } else {
                        finish_items(
                            &mut current_func,
                            &mut current_data,
                            &mut raw_funcs,
                            &mut raw_data,
                        );
                        current_data = Some(RawData {
                            name: Some(head.to_owned()),
                            section: kind.clone(),
                            section_override: override_spec.clone(),
                            comdat: comdat.clone(),
                            align: pending_align.max(1),
                            retained: *retained,
                            allow_empty: false,
                            force_linkage: None,
                            items: Vec::new(),
                        });
                        pending_align = 1;
                    }
                }
                SectionState::Ignored => {
                    return Err(AsmError::unsupported(format!(
                        "label `{head}` inside ignored section"
                    )));
                }
            }
            stmt = stmt[colon + 1..].trim();
            if stmt.is_empty() {
                break;
            }
        }
        if stmt.is_empty() {
            continue;
        }

        // Directives starting with `.`.
        if stmt.starts_with('.') {
            let mut sp = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
            let dir = sp.next().unwrap_or("").to_ascii_lowercase();
            let arg = sp.next().unwrap_or("").trim();

            if let Some(new_syn) = parse_syntax_directive(&dir) {
                syntax = new_syn;
                continue;
            }

            if dir.starts_with(".cfi_") {
                let cfi_dir = parse_cfi_directive(&dir, arg, arch, &equ_env)?;
                match cfi_dir {
                    CfiDirective::StartProc { .. } => cfi_active = true,
                    CfiDirective::EndProc => cfi_active = false,
                    _ => {}
                }
                if let Some(cur) = current_func.as_mut() {
                    cur.events.push(FnEvent::Cfi(cfi_dir));
                } else {
                    pending_fn_events.push(FnEvent::Cfi(cfi_dir));
                }
                continue;
            }

            if dir.starts_with(".seh_") {
                if obj_fmt != ObjectFormat::Coff {
                    return Err(AsmError::unsupported(format!(
                        "`{dir}` is only supported on PE/COFF targets"
                    )));
                }
                let seh_dir = parse_seh_directive(&dir, arg, arch, &equ_env)?;
                match seh_dir {
                    SehDirective::Proc(_) => seh_active = true,
                    SehDirective::EndProc => seh_active = false,
                    _ => {}
                }
                if let Some(cur) = current_func.as_mut() {
                    cur.events.push(FnEvent::Seh(seh_dir));
                } else {
                    pending_fn_events.push(FnEvent::Seh(seh_dir));
                }
                continue;
            }

            match dir.as_str() {
                ".inst" => {
                    if !current_section.is_text() {
                        return Err(AsmError::unsupported("`.inst` outside .text section"));
                    }
                    let Some(cur) = current_func.as_mut() else {
                        return Err(AsmError::unsupported("`.inst` before any function symbol"));
                    };
                    cur.events.push(FnEvent::Instruction {
                        mnemonic: ".inst".to_owned(),
                        operands: arg.to_owned(),
                        syntax,
                        raw_stmt: stmt.to_owned(),
                    });
                }
                ".text" => {
                    leave_section(
                        &current_section,
                        section_had_items,
                        &mut current_func,
                        &mut current_data,
                        &mut raw_funcs,
                        &mut raw_data,
                    );
                    prev_section = current_section;
                    current_section = SectionState::Text {
                        override_spec: None,
                        comdat: None,
                    };
                    section_had_items = false;
                    pending_align = current_section.default_align(arch);
                }
                ".data" | ".rodata" | ".bss" | ".tdata" | ".tbss" | ".const" | ".const_data" => {
                    leave_section(
                        &current_section,
                        section_had_items,
                        &mut current_func,
                        &mut current_data,
                        &mut raw_funcs,
                        &mut raw_data,
                    );
                    let kind = match dir.as_str() {
                        ".rodata" | ".const" => ObjSectionKind::Rodata,
                        ".const_data" => ObjSectionKind::DataRelRo,
                        ".bss" => ObjSectionKind::Bss,
                        ".tdata" => ObjSectionKind::TlsData,
                        ".tbss" => ObjSectionKind::TlsBss,
                        _ => ObjSectionKind::Data,
                    };
                    prev_section = current_section;
                    current_section = SectionState::Data {
                        kind,
                        override_spec: None,
                        comdat: None,
                        retained: false,
                        emit_empty_anchor: false,
                    };
                    section_had_items = false;
                    pending_align = current_section.default_align(arch);
                }
                ".section" => {
                    leave_section(
                        &current_section,
                        section_had_items,
                        &mut current_func,
                        &mut current_data,
                        &mut raw_funcs,
                        &mut raw_data,
                    );
                    let next_sec = parse_section_spec(arg, obj_fmt)?;
                    prev_section = current_section;
                    current_section = next_sec;
                    section_had_items = false;
                    pending_align = current_section.default_align(arch);
                }
                ".pushsection" => {
                    leave_section(
                        &current_section,
                        section_had_items,
                        &mut current_func,
                        &mut current_data,
                        &mut raw_funcs,
                        &mut raw_data,
                    );
                    let next_sec = parse_section_spec(arg, obj_fmt)?;
                    section_stack.push((current_section.clone(), prev_section.clone()));
                    prev_section = current_section;
                    current_section = next_sec;
                    section_had_items = false;
                    pending_align = current_section.default_align(arch);
                }
                ".popsection" => {
                    leave_section(
                        &current_section,
                        section_had_items,
                        &mut current_func,
                        &mut current_data,
                        &mut raw_funcs,
                        &mut raw_data,
                    );
                    let Some((saved_cur, saved_prev)) = section_stack.pop() else {
                        return Err(AsmError::unsupported(
                            "`.popsection` with empty section stack",
                        ));
                    };
                    current_section = saved_cur;
                    prev_section = saved_prev;
                    section_had_items = false;
                    pending_align = current_section.default_align(arch);
                }
                ".previous" => {
                    leave_section(
                        &current_section,
                        section_had_items,
                        &mut current_func,
                        &mut current_data,
                        &mut raw_funcs,
                        &mut raw_data,
                    );
                    std::mem::swap(&mut current_section, &mut prev_section);
                    section_had_items = false;
                    pending_align = current_section.default_align(arch);
                }
                ".globl" | ".global" => {
                    for sym in parse_symbol_list(&dir, arg)? {
                        globals.insert(sym);
                    }
                }
                ".local" => {
                    for sym in parse_symbol_list(&dir, arg)? {
                        locals.insert(sym);
                    }
                }
                ".weak" | ".weak_definition" | ".weak_reference" => {
                    for sym in parse_symbol_list(&dir, arg)? {
                        if weaks.insert(sym.clone()) {
                            weak_order.push(sym);
                        }
                    }
                }
                ".private_extern" => {
                    for sym in parse_symbol_list(&dir, arg)? {
                        globals.insert(sym.clone());
                        hiddens.insert(sym);
                    }
                }
                ".hidden" | ".internal" => {
                    for sym in parse_symbol_list(&dir, arg)? {
                        hiddens.insert(sym);
                    }
                }
                ".protected" => {
                    for sym in parse_symbol_list(&dir, arg)? {
                        protecteds.insert(sym);
                    }
                }
                ".no_dead_strip" => {
                    for sym in parse_symbol_list(&dir, arg)? {
                        retained_syms.insert(sym);
                    }
                }
                ".alt_entry" => {
                    for sym in parse_symbol_list(&dir, arg)? {
                        alt_entries.insert(sym);
                    }
                }
                ".comm" | ".lcomm" => {
                    let (sym, size, align) = parse_comm_directive(&dir, arg, &equ_env)?;
                    let linkage = if dir == ".lcomm" {
                        ObjLinkage::Local
                    } else {
                        ObjLinkage::Common
                    };
                    raw_data.push(RawData {
                        name: Some(sym),
                        section: ObjSectionKind::Bss,
                        section_override: None,
                        comdat: None,
                        align,
                        retained: false,
                        allow_empty: size == 0,
                        force_linkage: Some(linkage),
                        items: if size > 0 {
                            vec![DataItem::Zero { count: size, fill: 0 }]
                        } else {
                            Vec::new()
                        },
                    });
                }
                ".symver" => {
                    let parts = split_csv_respecting_quotes(arg);
                    if parts.len() != 2 {
                        return Err(AsmError::new(format!(
                            "`.symver` expects `name, alias@@VER`, got `{arg}`"
                        )));
                    }
                    directives.push(GlobalAsmDirective::Symver {
                        name: parts[0].trim().to_owned(),
                        version: parts[1].trim().to_owned(),
                    });
                }
                ".set" | ".equ" | ".equiv" => {
                    if let Some((lhs_raw, rhs_raw)) = arg.split_once(',') {
                        let lhs = lhs_raw.trim();
                        let rhs = rhs_raw.trim();
                        if let Ok(val) = eval_expr(rhs, &equ_env) {
                            equ_env.define_equ(lhs.to_owned(), val.clone());
                            if let ExprValue::Sym {
                                name: target_name,
                                addend: 0,
                                modifier: None,
                            } = val
                            {
                                raw_aliases.push((lhs.to_owned(), target_name));
                            }
                        }
                    }
                }
                ".align" | ".p2align" | ".balign" => {
                    let spec = parse_align_directive(&dir, arg, arch, obj_fmt, &equ_env)?;
                    if current_section.is_data() {
                        if let Some(cur) = current_data.as_mut() {
                            cur.align = cur.align.max(spec.align);
                            if !cur.items.is_empty() {
                                cur.items.push(DataItem::Align {
                                    align: spec.align,
                                    fill: spec.fill,
                                    max_skip: spec.max_skip,
                                });
                            }
                        } else {
                            pending_align = pending_align.max(spec.align);
                        }
                    } else if current_section.is_text() {
                        let min_align = emitter.default_text_align();
                        let text_bytes = spec.align.max(min_align);
                        if let Some(cur) = current_func.as_mut() {
                            let has_code = cur.events.iter().any(|e| {
                                matches!(e, FnEvent::Instruction { .. } | FnEvent::RawBytes(_))
                            });
                            if !has_code {
                                cur.align = cur.align.max(text_bytes);
                            } else {
                                cur.events.push(FnEvent::Align {
                                    align: text_bytes,
                                    fill: spec.fill,
                                });
                            }
                        } else {
                            pending_align = pending_align.max(text_bytes);
                        }
                    }
                }
                ".byte" => {
                    let exprs = parse_expr_list(&dir, arg, &equ_env)?;
                    if current_section.is_text() {
                        let Some(cur) = current_func.as_mut() else {
                            return Err(AsmError::unsupported(
                                "`.byte` in .text before any function symbol",
                            ));
                        };
                        let mut out = Vec::with_capacity(exprs.len());
                        for e in exprs {
                            let v = e.as_abs().ok_or_else(|| {
                                AsmError::unsupported("non-constant `.byte` in .text")
                            })?;
                            out.push((v as i64 & 0xff) as u8);
                        }
                        cur.events.push(FnEvent::RawBytes(out));
                    } else {
                        let cur = ensure_current_data(
                            &mut current_data,
                            &current_section,
                            &mut pending_align,
                            &mut section_had_items,
                        )?;
                        if cur.section.is_bss() {
                            return Err(AsmError::unsupported("`.byte` inside BSS section"));
                        }
                        for e in exprs {
                            match e {
                                ExprValue::Abs(v) => {
                                    cur.items.push(DataItem::Bytes(vec![(v as i64 & 0xff) as u8]));
                                }
                                ExprValue::SymDiff { lhs, rhs, addend } => {
                                    cur.items.push(DataItem::SymDiff {
                                        width: 1,
                                        lhs,
                                        rhs,
                                        addend,
                                    });
                                }
                                _ => {
                                    return Err(AsmError::unsupported(format!(
                                        "symbolic `.byte` operand `{arg}`"
                                    )));
                                }
                            }
                        }
                    }
                }
                ".2byte" | ".short" | ".hword" | ".value"
                | ".word" if dir != ".word" || arch == Arch::X86_64 => {
                    let exprs = parse_expr_list(&dir, arg, &equ_env)?;
                    if current_section.is_text() {
                        let Some(cur) = current_func.as_mut() else {
                            return Err(AsmError::unsupported(format!(
                                "`{dir}` in .text before any function symbol"
                            )));
                        };
                        let mut out = Vec::with_capacity(exprs.len() * 2);
                        for e in exprs {
                            let v = e.as_abs().ok_or_else(|| {
                                AsmError::unsupported(format!("non-constant `{dir}` in .text"))
                            })?;
                            out.extend_from_slice(&(v as u16).to_le_bytes());
                        }
                        cur.events.push(FnEvent::RawBytes(out));
                    } else {
                        let cur = ensure_current_data(
                            &mut current_data,
                            &current_section,
                            &mut pending_align,
                            &mut section_had_items,
                        )?;
                        if cur.section.is_bss() {
                            return Err(AsmError::unsupported(format!(
                                "`{dir}` inside BSS section"
                            )));
                        }
                        for e in exprs {
                            match e {
                                ExprValue::Abs(v) => {
                                    cur.items
                                        .push(DataItem::Bytes((v as u16).to_le_bytes().to_vec()));
                                }
                                ExprValue::SymDiff { lhs, rhs, addend } => {
                                    cur.items.push(DataItem::SymDiff {
                                        width: 2,
                                        lhs,
                                        rhs,
                                        addend,
                                    });
                                }
                                _ => {
                                    return Err(AsmError::unsupported(format!(
                                        "symbolic `{dir}` operand `{arg}`"
                                    )));
                                }
                            }
                        }
                    }
                }
                ".4byte" | ".long" | ".word" | ".int" | ".rva" => {
                    let is_rva = dir == ".rva";
                    if is_rva && obj_fmt != ObjectFormat::Coff {
                        return Err(AsmError::unsupported(
                            "`.rva` is only supported on PE/COFF targets",
                        ));
                    }
                    let exprs = parse_expr_list(&dir, arg, &equ_env)?;
                    if current_section.is_text() && !is_rva {
                        let Some(cur) = current_func.as_mut() else {
                            return Err(AsmError::unsupported(format!(
                                "`{dir}` in .text before any function symbol"
                            )));
                        };
                        let mut out = Vec::with_capacity(exprs.len() * 4);
                        for e in exprs {
                            let v = e.as_abs().ok_or_else(|| {
                                AsmError::unsupported(format!("non-constant `{dir}` in .text"))
                            })?;
                            out.extend_from_slice(&(v as u32).to_le_bytes());
                        }
                        cur.events.push(FnEvent::RawBytes(out));
                    } else {
                        let cur = ensure_current_data(
                            &mut current_data,
                            &current_section,
                            &mut pending_align,
                            &mut section_had_items,
                        )?;
                        if cur.section.is_bss() {
                            return Err(AsmError::unsupported(format!(
                                "`{dir}` inside BSS section"
                            )));
                        }
                        for e in exprs {
                            match e {
                                ExprValue::Abs(v) => {
                                    cur.items
                                        .push(DataItem::Bytes((v as u32).to_le_bytes().to_vec()));
                                }
                                ExprValue::Sym {
                                    name,
                                    addend,
                                    modifier,
                                } => {
                                    let imgrel = is_rva
                                        || matches!(modifier, Some(RelocModifier::ImgRel));
                                    if imgrel && obj_fmt != ObjectFormat::Coff {
                                        return Err(AsmError::unsupported(
                                            "image-relative data requires PE/COFF",
                                        ));
                                    }
                                    cur.items.push(DataItem::Reloc32 {
                                        sym: name,
                                        addend,
                                        imgrel,
                                    });
                                }
                                ExprValue::SymDiff { lhs, rhs, addend } => {
                                    cur.items.push(DataItem::SymDiff {
                                        width: 4,
                                        lhs,
                                        rhs,
                                        addend,
                                    });
                                }
                            }
                        }
                    }
                }
                ".8byte" | ".quad" | ".xword" => {
                    let exprs = parse_expr_list(&dir, arg, &equ_env)?;
                    let cur = ensure_current_data(
                        &mut current_data,
                        &current_section,
                        &mut pending_align,
                        &mut section_had_items,
                    )?;
                    if cur.section.is_bss() {
                        return Err(AsmError::unsupported(format!("`{dir}` inside BSS section")));
                    }
                    for e in exprs {
                        match e {
                            ExprValue::Abs(v) => {
                                cur.items
                                    .push(DataItem::Bytes((v as u64).to_le_bytes().to_vec()));
                            }
                            ExprValue::Sym { name, addend, .. } => {
                                cur.items.push(DataItem::Reloc64 { sym: name, addend });
                            }
                            ExprValue::SymDiff { lhs, rhs, addend } => {
                                cur.items.push(DataItem::SymDiff {
                                    width: 8,
                                    lhs,
                                    rhs,
                                    addend,
                                });
                            }
                        }
                    }
                }
                ".zero" | ".space" | ".skip" => {
                    let cur = ensure_current_data(
                        &mut current_data,
                        &current_section,
                        &mut pending_align,
                        &mut section_had_items,
                    )?;
                    let parts = split_csv_respecting_quotes(arg);
                    let count_raw = eval_expr(parts.first().copied().unwrap_or(""), &equ_env)?
                        .as_abs()
                        .ok_or_else(|| {
                            AsmError::unsupported(format!("`{dir}` non-constant size `{arg}`"))
                        })?;
                    let count = u64::try_from(count_raw).map_err(|_| {
                        AsmError::unsupported(format!("`{dir}` negative size `{arg}`"))
                    })?;
                    let fill = match parts.get(1).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                        Some(f_str) => {
                            let v = eval_expr(f_str, &equ_env)?.as_abs().ok_or_else(|| {
                                AsmError::unsupported(format!("`{dir}` fill `{f_str}`"))
                            })?;
                            (v as i64 & 0xff) as u8
                        }
                        None => 0u8,
                    };
                    if cur.section.is_bss() && fill != 0 {
                        return Err(AsmError::unsupported(format!(
                            "`{dir}` non-zero fill inside BSS/zerofill section"
                        )));
                    }
                    if !cur.section.is_bss() && count > MAX_INIT_ZERO_FILL {
                        return Err(AsmError::unsupported(format!(
                            "`{dir} {count}` exceeds {MAX_INIT_ZERO_FILL}-byte cap"
                        )));
                    }
                    cur.items.push(DataItem::Zero { count, fill });
                }
                ".fill" => {
                    let cur = ensure_current_data(
                        &mut current_data,
                        &current_section,
                        &mut pending_align,
                        &mut section_had_items,
                    )?;
                    if cur.section.is_bss() {
                        return Err(AsmError::unsupported("`.fill` inside BSS section"));
                    }
                    let bytes =
                        parse_fill_directive(arg, &equ_env, MAX_INIT_ZERO_FILL as usize)?;
                    cur.items.push(DataItem::Bytes(bytes));
                }
                ".ascii" | ".asciz" | ".string" => {
                    let cur = ensure_current_data(
                        &mut current_data,
                        &current_section,
                        &mut pending_align,
                        &mut section_had_items,
                    )?;
                    if cur.section.is_bss() {
                        return Err(AsmError::unsupported(format!(
                            "`{dir}` inside BSS/zerofill section"
                        )));
                    }
                    let bytes = parse_string_data_directive(&dir, arg)?;
                    cur.items.push(DataItem::Bytes(bytes));
                }
                // The section declaration already supplies the COFF selection group.
                ".linkonce"
                    if obj_fmt == ObjectFormat::Coff
                        && arg.trim().eq_ignore_ascii_case("discard")
                        && matches!(
                            &current_section,
                            SectionState::Text { comdat: Some(_), .. }
                                | SectionState::Data { comdat: Some(_), .. }
                        ) => {}
                ".subsections_via_symbols" => {
                    directives.push(GlobalAsmDirective::SubsectionsViaSymbols);
                }
                ".type" | ".size" | ".ident" | ".file" | ".loc" | ".arch" | ".cpu" | ".fpu"
                | ".def" | ".scl" | ".endef" => {}
                _ => {
                    return Err(AsmError::unsupported(format!("directive `{dir}`")));
                }
            }
            continue;
        }

        if !current_section.is_text() {
            return Err(AsmError::unsupported(format!(
                "instruction outside .text section: `{stmt}`"
            )));
        }
        let Some(cur) = current_func.as_mut() else {
            return Err(AsmError::unsupported(format!(
                "instruction before any function symbol: `{stmt}`"
            )));
        };
        let mut sp = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
        let mnemonic = sp.next().unwrap_or("").to_owned();
        let operands = sp.next().unwrap_or("").trim().to_owned();
        cur.events.push(FnEvent::Instruction {
            mnemonic,
            operands,
            syntax,
            raw_stmt: stmt.to_owned(),
        });
    }

    leave_section(
        &current_section,
        section_had_items,
        &mut current_func,
        &mut current_data,
        &mut raw_funcs,
        &mut raw_data,
    );

    if raw_funcs.is_empty()
        && raw_data.is_empty()
        && weak_order.is_empty()
        && raw_aliases.is_empty()
    {
        return Ok(GlobalAsmOutput {
            directives,
            ..GlobalAsmOutput::default()
        });
    }

    // Assign ObjSymbolIds to all top-level defined symbols first so intra-module refs resolve.
    let mut all_syms = existing.all_syms.clone();
    let mut seen_defined: FxHashSet<String> = FxHashSet::default();

    let lookup_existing_ext = |name: &str| {
        existing
            .extern_funcs
            .get(name)
            .or_else(|| existing.extern_data.get(name))
            .copied()
    };

    let mut assigned_fn_syms: Vec<(ObjSymbolId, Vec<ObjSymbolId>)> =
        Vec::with_capacity(raw_funcs.len());
    for rf in &raw_funcs {
        if !seen_defined.insert(rf.name.clone()) {
            return Err(AsmError::unsupported(format!(
                "duplicate global_asm symbol `{}`",
                rf.name
            )));
        }
        let sym = if let Some(ext_sym) = lookup_existing_ext(&rf.name) {
            ext_sym
        } else {
            let id = ObjSymbolId(*next_sym);
            *next_sym += 1;
            id
        };
        all_syms.insert(rf.name.clone(), sym);
        let mut interior_ids = Vec::with_capacity(rf.interior_syms.len());
        for (isym_name, _) in &rf.interior_syms {
            if !seen_defined.insert(isym_name.clone()) {
                return Err(AsmError::unsupported(format!(
                    "duplicate global_asm symbol `{isym_name}`"
                )));
            }
            let isym = if let Some(ext_sym) = lookup_existing_ext(isym_name) {
                ext_sym
            } else {
                let id = ObjSymbolId(*next_sym);
                *next_sym += 1;
                id
            };
            all_syms.insert(isym_name.clone(), isym);
            interior_ids.push(isym);
        }
        assigned_fn_syms.push((sym, interior_ids));
    }

    let mut synth_data_idx = 0u32;
    let mut assigned_data_syms: Vec<(ObjSymbolId, String)> = Vec::with_capacity(raw_data.len());
    for rd in &raw_data {
        let name = if let Some(ref explicit) = rd.name {
            if !seen_defined.insert(explicit.clone()) {
                return Err(AsmError::unsupported(format!(
                    "duplicate global_asm symbol `{explicit}`"
                )));
            }
            explicit.clone()
        } else {
            let prefix = if obj_fmt == ObjectFormat::MachO {
                if rd.allow_empty && rd.items.is_empty() {
                    "l__wz_gasm_anchor_"
                } else {
                    "l__wz_gasm_data_"
                }
            } else if rd.allow_empty && rd.items.is_empty() {
                ".L__wz_gasm_anchor_"
            } else {
                ".L__wz_gasm_data_"
            };
            loop {
                let candidate = format!("{prefix}{synth_data_idx}");
                synth_data_idx += 1;
                if !all_syms.contains_key(&candidate) && seen_defined.insert(candidate.clone()) {
                    break candidate;
                }
            }
        };
        let sym = if let Some(&ext_sym) = existing.extern_data.get(&name) {
            ext_sym
        } else {
            let id = ObjSymbolId(*next_sym);
            *next_sym += 1;
            id
        };
        all_syms.insert(name.clone(), sym);
        assigned_data_syms.push((sym, name));
    }

    let mut extra_externs: Vec<GlobalAsmExtern> = Vec::new();

    // Assemble each function body via `ArchAsmEmitter`, then build DWARF/SEH unwind metadata.
    let mut out_funcs = Vec::with_capacity(raw_funcs.len());
    let mut out_fn_aliases: Vec<GlobalAsmFunctionAlias> = Vec::new();
    for (rf, (sym, interior_ids)) in raw_funcs.into_iter().zip(assigned_fn_syms) {
        if !rf.events.iter().any(|e| {
            matches!(e, FnEvent::Instruction { .. } | FnEvent::RawBytes(_))
        }) {
            return Err(AsmError::unsupported(format!(
                "empty global_asm function symbol `{}`",
                rf.name
            )));
        }

        let assembled = {
            let mut resolver = DriverResolver {
                all_syms: &mut all_syms,
                seen_defined: &seen_defined,
                weaks: &weaks,
                next_sym,
                extra_externs: &mut extra_externs,
            };
            let input = FunctionAsmInput {
                name: &rf.name,
                align: rf.align,
                events: &rf.events,
                equ_env: &equ_env,
                target,
            };
            emitter.assemble_function(&input, &mut resolver)?
        };

        let unwind = build_function_unwind(
            arch,
            obj_fmt,
            &rf.events,
            &assembled.event_offsets,
            &mut |sym_name| {
                let mut resolver = DriverResolver {
                    all_syms: &mut all_syms,
                    seen_defined: &seen_defined,
                    weaks: &weaks,
                    next_sym,
                    extra_externs: &mut extra_externs,
                };
                resolver.resolve(sym_name)
            },
        )?;

        for ((isym_name, ev_idx), isym_id) in rf.interior_syms.into_iter().zip(interior_ids) {
            let offset = u64::from(assembled.event_offsets.get(ev_idx).copied().unwrap_or(0));
            let isym_linkage = compute_linkage(&isym_name, &weaks, &globals, &locals, None);
            let isym_vis = compute_visibility(&isym_name, isym_linkage, &hiddens, &protecteds);
            let is_alt = alt_entries.contains(&isym_name);
            out_fn_aliases.push(GlobalAsmFunctionAlias {
                sym: isym_id,
                target: sym,
                name: isym_name,
                linkage: isym_linkage,
                visibility: isym_vis,
                offset,
                alt_entry: is_alt,
            });
        }

        let linkage = compute_linkage(&rf.name, &weaks, &globals, &locals, None);
        let visibility = compute_visibility(&rf.name, linkage, &hiddens, &protecteds);

        out_funcs.push(GlobalAsmFunction {
            sym,
            name: rf.name,
            linkage,
            visibility,
            section_override: rf.section_override,
            comdat: rf.comdat,
            bytes: assembled.bytes,
            align: rf.align.max(assembled.align),
            relocs: assembled.relocs,
            unwind,
        });
    }

    // Assemble each static data object, resolving local `L2 - L1` differences cleanly.
    let mut out_data = Vec::with_capacity(raw_data.len());
    for (rd, (sym, name)) in raw_data.into_iter().zip(assigned_data_syms) {
        if rd.items.is_empty() && !rd.allow_empty {
            return Err(AsmError::unsupported(format!(
                "empty global_asm data symbol `{name}`"
            )));
        }

        let is_bss = rd.section.is_bss();
        let mut bytes: Vec<u8> = Vec::new();
        let mut zero_fill_len: u64 = 0;
        let mut relocs: Vec<Relocation> = Vec::new();
        let mut align = rd.align.max(1);
        let mut label_offsets: FxHashMap<String, u64> = FxHashMap::default();
        label_offsets.insert(name.clone(), 0);
        let mut pending_diffs: Vec<(usize, u8, String, String, i64)> = Vec::new();

        for item in rd.items {
            match item {
                DataItem::Label(lbl) => {
                    let off = if is_bss {
                        zero_fill_len
                    } else {
                        bytes.len() as u64
                    };
                    label_offsets.insert(lbl, off);
                }
                DataItem::Bytes(b) => {
                    bytes.extend_from_slice(&b);
                }
                DataItem::Zero { count, fill } => {
                    if is_bss {
                        zero_fill_len = zero_fill_len
                            .checked_add(count)
                            .ok_or_else(|| AsmError::new("BSS size overflow"))?;
                    } else {
                        let new_len = bytes
                            .len()
                            .checked_add(count as usize)
                            .ok_or_else(|| AsmError::new("data section size overflow"))?;
                        if new_len as u64 > MAX_INIT_ZERO_FILL {
                            return Err(AsmError::unsupported(
                                "initialized data exceeds size cap",
                            ));
                        }
                        bytes.resize(new_len, fill);
                    }
                }
                DataItem::Align {
                    align: a,
                    fill,
                    max_skip,
                } => {
                    let cur_len = if is_bss {
                        zero_fill_len
                    } else {
                        bytes.len() as u64
                    };
                    let mask = u64::from(a - 1);
                    let rem = cur_len & mask;
                    let pad = if rem == 0 { 0 } else { u64::from(a) - rem };
                    if max_skip.is_none_or(|m| pad <= u64::from(m)) {
                        align = align.max(a);
                        if is_bss {
                            zero_fill_len = zero_fill_len
                                .checked_add(pad)
                                .ok_or_else(|| AsmError::new("BSS align overflow"))?;
                        } else if pad > 0 {
                            bytes.resize(bytes.len() + pad as usize, fill);
                        }
                    }
                }
                DataItem::Reloc32 {
                    sym: target_name,
                    addend,
                    imgrel,
                } => {
                    let offset = u32::try_from(bytes.len())
                        .map_err(|_| AsmError::new("data relocation offset overflow"))?;
                    let target_sym = {
                        let mut resolver = DriverResolver {
                            all_syms: &mut all_syms,
                            seen_defined: &seen_defined,
                            weaks: &weaks,
                            next_sym,
                            extra_externs: &mut extra_externs,
                        };
                        resolver.resolve(&target_name)
                    };
                    let kind = if imgrel && obj_fmt == ObjectFormat::Coff {
                        ObjRelocKind::CoffAddr32Nb
                    } else {
                        ObjRelocKind::Abs32
                    };
                    bytes.extend_from_slice(&0u32.to_le_bytes());
                    relocs.push(Relocation {
                        offset,
                        symbol: target_sym,
                        kind,
                        addend,
                    });
                }
                DataItem::Reloc64 {
                    sym: target_name,
                    addend,
                } => {
                    let offset = u32::try_from(bytes.len())
                        .map_err(|_| AsmError::new("data relocation offset overflow"))?;
                    let target_sym = {
                        let mut resolver = DriverResolver {
                            all_syms: &mut all_syms,
                            seen_defined: &seen_defined,
                            weaks: &weaks,
                            next_sym,
                            extra_externs: &mut extra_externs,
                        };
                        resolver.resolve(&target_name)
                    };
                    bytes.extend_from_slice(&0u64.to_le_bytes());
                    relocs.push(Relocation {
                        offset,
                        symbol: target_sym,
                        kind: ObjRelocKind::Abs64,
                        addend,
                    });
                }
                DataItem::SymDiff {
                    width,
                    lhs,
                    rhs,
                    addend,
                } => {
                    let pos = bytes.len();
                    let cur_off = pos as u64;
                    let lhs_res = if lhs == "." {
                        Some(cur_off)
                    } else {
                        label_offsets.get(&lhs).copied()
                    };
                    let rhs_res = if rhs == "." {
                        Some(cur_off)
                    } else {
                        label_offsets.get(&rhs).copied()
                    };
                    bytes.resize(pos + usize::from(width), 0);
                    if let (Some(lo), Some(ro)) = (lhs_res, rhs_res) {
                        let diff = (lo as i128) - (ro as i128) + i128::from(addend);
                        patch_le_int(&mut bytes, pos, width, diff);
                    } else {
                        let lhs_eff = if lhs == "." {
                            let synth = format!("__wz_dot_{pos}");
                            label_offsets.insert(synth.clone(), cur_off);
                            synth
                        } else {
                            lhs
                        };
                        let rhs_eff = if rhs == "." {
                            let synth = format!("__wz_dot_{pos}");
                            label_offsets.insert(synth.clone(), cur_off);
                            synth
                        } else {
                            rhs
                        };
                        pending_diffs.push((pos, width, lhs_eff, rhs_eff, addend));
                    }
                }
            }
        }

        for (pos, width, lhs, rhs, addend) in pending_diffs {
            let lhs_off = label_offsets.get(&lhs).copied();
            let rhs_off = label_offsets.get(&rhs).copied();
            match (lhs_off, rhs_off) {
                (Some(lo), Some(ro)) => {
                    let diff = (lo as i128) - (ro as i128) + i128::from(addend);
                    patch_le_int(&mut bytes, pos, width, diff);
                }
                (None, Some(ro)) => {
                    let offset = u32::try_from(pos)
                        .map_err(|_| AsmError::new("data relocation offset overflow"))?;
                    let target_sym = {
                        let mut resolver = DriverResolver {
                            all_syms: &mut all_syms,
                            seen_defined: &seen_defined,
                            weaks: &weaks,
                            next_sym,
                            extra_externs: &mut extra_externs,
                        };
                        resolver.resolve(&lhs)
                    };
                    if width == 4 && obj_fmt != ObjectFormat::MachO {
                        let rel_addend = addend.wrapping_sub((ro as i64).wrapping_sub(pos as i64));
                        relocs.push(Relocation {
                            offset,
                            symbol: target_sym,
                            kind: ObjRelocKind::PcRel32,
                            addend: rel_addend,
                        });
                    } else if width == 8 && obj_fmt == ObjectFormat::MachO {
                        relocs.push(Relocation {
                            offset,
                            symbol: sym,
                            kind: ObjRelocKind::Subtractor64,
                            addend: 0,
                        });
                        relocs.push(Relocation {
                            offset,
                            symbol: target_sym,
                            kind: ObjRelocKind::Abs64,
                            addend: addend.wrapping_sub(ro as i64),
                        });
                    } else {
                        return Err(AsmError::unsupported(format!(
                            "cross-section symbol difference `{lhs} - {rhs}` of width {width} on {obj_fmt:?}"
                        )));
                    }
                }
                _ => {
                    return Err(AsmError::new(format!(
                        "unresolved label in symbol difference `{lhs} - {rhs}`"
                    )));
                }
            }
        }
        relocs.sort_by_key(|r| r.offset);

        let linkage = if rd.name.is_none() {
            ObjLinkage::Local
        } else {
            compute_linkage(&name, &weaks, &globals, &locals, rd.force_linkage)
        };
        let visibility = compute_visibility(&name, linkage, &hiddens, &protecteds);
        let retained = rd.retained || retained_syms.contains(&name);

        out_data.push(GlobalAsmData {
            sym,
            name,
            linkage,
            visibility,
            section: rd.section,
            section_override: rd.section_override,
            comdat: rd.comdat,
            bytes,
            zero_fill_len,
            align,
            relocs,
            retained,
        });
    }

    // Collect symbol aliases whose target was defined in this module/global_asm.
    let mut aliases = Vec::new();
    for (alias_name, target_name) in raw_aliases {
        if !seen_defined.contains(&alias_name) && all_syms.contains_key(&target_name) {
            let linkage = compute_linkage(&alias_name, &weaks, &globals, &locals, None);
            let visibility = compute_visibility(&alias_name, linkage, &hiddens, &protecteds);
            aliases.push(GlobalAsmAlias {
                name: alias_name,
                target: target_name,
                linkage,
                visibility,
            });
        }
    }

    // Any `.weak` / `.weak_reference` symbol not defined inside `global_asm!` marks an
    // external reference weak.
    let mut weak_extern_syms: Vec<ObjSymbolId> = Vec::new();
    let mut seen_weak_extern_syms: FxHashSet<u32> = FxHashSet::default();
    for sym_name in weak_order {
        if seen_defined.contains(&sym_name) {
            continue;
        }
        if let Some(&existing_sym) = all_syms.get(&sym_name) {
            if let Some(ext) = extra_externs.iter_mut().find(|e| e.sym == existing_sym) {
                ext.weak_import = true;
            } else if seen_weak_extern_syms.insert(existing_sym.0) {
                weak_extern_syms.push(existing_sym);
            }
        } else {
            let sym = ObjSymbolId(*next_sym);
            *next_sym += 1;
            all_syms.insert(sym_name.clone(), sym);
            extra_externs.push(GlobalAsmExtern {
                sym,
                name: sym_name,
                weak_import: true,
            });
        }
    }

    Ok(GlobalAsmOutput {
        functions: out_funcs,
        function_aliases: out_fn_aliases,
        data_objects: out_data,
        extern_syms: extra_externs,
        weak_extern_syms,
        aliases,
        directives,
    })
}

fn build_function_unwind(
    arch: Arch,
    obj_fmt: ObjectFormat,
    events: &[FnEvent],
    event_offsets: &[u32],
    resolve_sym: &mut dyn FnMut(&str) -> ObjSymbolId,
) -> Result<Option<UnwindRecord>, AsmError> {
    if obj_fmt == ObjectFormat::Coff {
        let mut seh = SehBuilder::new(arch);
        for (idx, ev) in events.iter().enumerate() {
            if let FnEvent::Seh(d) = ev {
                let pc = event_offsets.get(idx).copied().unwrap_or(0);
                seh.apply(pc, d)?;
            }
        }
        return seh.finish(resolve_sym);
    }

    let mut cfi = CfiBuilder::new(arch);
    for (idx, ev) in events.iter().enumerate() {
        if let FnEvent::Cfi(d) = ev {
            let pc = event_offsets.get(idx).copied().unwrap_or(0);
            cfi.apply(pc, d)?;
        }
    }
    cfi.finish(resolve_sym)
}

fn compute_linkage(
    name: &str,
    weaks: &FxHashSet<String>,
    globals: &FxHashSet<String>,
    locals: &FxHashSet<String>,
    forced: Option<ObjLinkage>,
) -> ObjLinkage {
    if let Some(l) = forced {
        return l;
    }
    if locals.contains(name) && !globals.contains(name) && !weaks.contains(name) {
        ObjLinkage::Local
    } else if weaks.contains(name) {
        ObjLinkage::Weak
    } else if globals.contains(name) {
        ObjLinkage::Global
    } else {
        ObjLinkage::Local
    }
}

fn compute_visibility(
    name: &str,
    linkage: ObjLinkage,
    hiddens: &FxHashSet<String>,
    protecteds: &FxHashSet<String>,
) -> ObjVisibility {
    if linkage == ObjLinkage::Local {
        ObjVisibility::Default
    } else if hiddens.contains(name) {
        ObjVisibility::Hidden
    } else if protecteds.contains(name) {
        ObjVisibility::Protected
    } else {
        ObjVisibility::Default
    }
}

fn patch_le_int(buf: &mut [u8], pos: usize, width: u8, val: i128) {
    match width {
        1 => buf[pos] = (val as i64 & 0xff) as u8,
        2 => buf[pos..pos + 2].copy_from_slice(&(val as u16).to_le_bytes()),
        4 => buf[pos..pos + 4].copy_from_slice(&(val as u32).to_le_bytes()),
        8 => buf[pos..pos + 8].copy_from_slice(&(val as u64).to_le_bytes()),
        _ => {}
    }
}

use super::{DebugFormat, EmitOptions, ObjectOptions, OptLevel, WzTargetMachine};

impl WzTargetMachine {
    pub fn emit_options(&self, opt_level: OptLevel) -> EmitOptions {
        let fold_at_level = opt_level.is_optimized();
        let object_options = ObjectOptions {
            fold_identical: fold_at_level,
            fold_rodata: fold_at_level,
            fold_relro: fold_at_level,
            cold_section_split: fold_at_level,
            emit_per_symbol_comdats: true,
            macho_platform: self.macho_platform,
            macho_min_os: self.macho_min_os,
            strip_local_symbols: self.strip_local_symbols,
            debug_format: if self.emit_debug {
                DebugFormat::Auto
            } else {
                DebugFormat::None
            },
            ..ObjectOptions::default()
        };
        EmitOptions {
            opt_level,
            pic: self.pic,
            emit_debug: self.emit_debug,
            object_options,
        }
    }
}

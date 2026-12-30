# `metal-tscc` — Apple Silicon Metal GPU Compiler for Production `tree-sitter` Grammars

`metal-tscc` compiles real production `tree-sitter` `parser.c` files (ABI v14 & v15) directly into native Apple ARM64 Mach-O `.o` object files on Apple Silicon Metal GPUs (`MTLResourceStorageModeShared` unified memory), linking cleanly against the real `tree-sitter` C runtime (`tree-sitter-0.26.13`) and optional grammar `scanner.c` external scanners.

## Architecture

1. **GPU Stage 0 (`shaders/ts_scan.metal` — `k_find_sections`)**: Coalesced 16-byte (`uint4`) SWAR newline scanner across the entire unified-memory source slab (`~0.6–1.2 ms` GPU for 160 MB / 4.61M LOC), locating all top-level column-0 declarations so the host CPU never scans the 150 MB of parse tables.
2. **Host Metadata & Dual-Hash Enum Table (`src/meta_parse.cpp`)**: Parses only the small header/tail metadata (`#define`s, `enum`s, symbol/field names, metadata, alias sequences, external scanner tables, reserved words, supertypes, `TSLanguage`), validates strict ABI v14/v15 structure (failing closed on non-tree-sitter files), and builds a collision-verified 64-bit `(djb2_32 << 32) | fnv1a_32` open-addressed GPU hash table.
3. **GPU Stage 1 (`shaders/ts_scan.metal`)**: 512-byte chunked SWAR pre-scans across `ts_parse_table`, `ts_small_parse_table`, `ts_parse_actions`, and `ts_lex` / `ts_lex_keywords` `case N:` anchors.
4. **GPU Stage 2 (`shaders/ts_tables.metal`)**: Massively parallel table materialization across all 32 GPU cores directly into unified memory: `ts_parse_table`, `ts_small_parse_table`, `ts_parse_actions` (exact 8B `TSParseActionEntry` union with signed `dynamic_precedence`), `ts_lex_modes` (4B `TSLexMode` v14 / 6B `TSLexerMode` v15), `ts_small_parse_table_map`, `ts_primary_state_ids`, and `TSCharacterRange` arrays.
5. **GPU Stage 3 (`shaders/ts_lex_codegen.metal`)**: 1 GPU thread per `case N:` arm (all 18,620 arms across 25 grammars in `~2.1 ms` GPU!), parsing iterative shunting-yard boolean ASTs with fused unsigned range checks (`A <= lookahead && lookahead <= B`), short-circuit ARM64 branch emission, O(log N) sorted binary-search `ADVANCE_MAP` tables, and `set_contains` helper calls.
6. **Stage 4 (`src/macho.cpp`, `src/gpu_pipeline.mm`)**: Parallel assembly stitching with O(1) PC-relative `switch (state)` jump tables, callee-saved `TSLexer` callback caching (`advance`, `mark_end`, `eof`), `MTLBinaryArchive` PSO caching, and spec-compliant Apple ARM64 Mach-O `.o` emission (`__TEXT,__text`, `__TEXT,__const`, `__TEXT,__cstring`, `__DATA_CONST,__const`).

## Build, Verify & Benchmark

```sh
cd tools/metal-tscc
make -j8

# Drop-in single-file compiler mode (fails closed on non-tree-sitter files)
./build/metal-tscc -c path/to/parser.c -o parser.o

# Batch GPU mode across multiple grammars
./build/metal-tscc --batch -o /tmp/out_objs path/to/grammar1/src/parser.c path/to/grammar2/src/parser.c

# End-to-end verification of ALL 25 real production grammars vs Apple clang -O0
# linked against real tree-sitter-0.26.13 C runtime (100% bit-identical S-expr trees + fail-closed tests)
make verify

# Full compile-time & runtime parse-speed benchmark suite (25 grammars, 4.61M LOC, 160.28 MB)
make bench
```

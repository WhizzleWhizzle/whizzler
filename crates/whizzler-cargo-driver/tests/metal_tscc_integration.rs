#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

//! End-to-end integration tests for `WHIZZLER_CC_METAL=1` (`metal-tscc` resident
//! Apple Silicon Metal daemon + `nativecc` depot caching + fail-closed `clang` fallback).

use std::path::{Path, PathBuf};
use std::process::Command;

const MINI_PARSER_H: &str = r#"#ifndef TREE_SITTER_PARSER_H_
#define TREE_SITTER_PARSER_H_
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#define ts_builtin_sym_error ((TSSymbol)-1)
#define ts_builtin_sym_end 0
typedef uint16_t TSStateId;
typedef uint16_t TSSymbol;
typedef uint16_t TSFieldId;
typedef struct TSLanguage TSLanguage;
typedef struct { TSFieldId field_id; uint8_t child_index; bool inherited; } TSFieldMapEntry;
typedef struct { uint16_t index; uint16_t length; } TSFieldMapSlice;
typedef struct { bool visible; bool named; bool supertype; } TSSymbolMetadata;
typedef struct TSLexer TSLexer;
struct TSLexer {
  int32_t lookahead;
  TSSymbol result_symbol;
  void (*advance)(TSLexer *, bool);
  void (*mark_end)(TSLexer *);
  uint32_t (*get_column)(TSLexer *);
  bool (*is_at_included_range_start)(const TSLexer *);
  bool (*eof)(const TSLexer *);
  void (*log)(const TSLexer *, const char *, ...);
};
typedef enum { TSParseActionTypeShift, TSParseActionTypeReduce, TSParseActionTypeAccept, TSParseActionTypeRecover } TSParseActionType;
typedef union {
  struct { uint8_t type; TSStateId state; bool extra; bool repetition; } shift;
  struct { uint8_t type; uint8_t child_count; TSSymbol symbol; int16_t dynamic_precedence; uint16_t production_id; } reduce;
  uint8_t type;
} TSParseAction;
typedef struct { uint16_t lex_state; uint16_t external_lex_state; } TSLexMode;
typedef union { TSParseAction action; struct { uint8_t count; bool reusable; } entry; } TSParseActionEntry;
struct TSLanguage {
  uint32_t version; uint32_t symbol_count; uint32_t alias_count; uint32_t token_count;
  uint32_t external_token_count; uint32_t state_count; uint32_t large_state_count;
  uint32_t production_id_count; uint32_t field_count; uint16_t max_alias_sequence_length;
  const uint16_t *parse_table; const uint16_t *small_parse_table; const uint32_t *small_parse_table_map;
  const TSParseActionEntry *parse_actions; const char * const *symbol_names; const char * const *field_names;
  const TSFieldMapSlice *field_map_slices; const TSFieldMapEntry *field_map_entries;
  const TSSymbolMetadata *symbol_metadata; const TSSymbol *public_symbol_map;
  const uint16_t *alias_map; const TSSymbol *alias_sequences; const TSLexMode *lex_modes;
  bool (*lex_fn)(TSLexer *, TSStateId); bool (*keyword_lex_fn)(TSLexer *, TSStateId);
  TSSymbol keyword_capture_token;
  struct { const bool *states; const TSSymbol *symbol_map; void *(*create)(void); void (*destroy)(void *);
    bool (*scan)(void *, TSLexer *, const bool *); unsigned (*serialize)(void *, char *);
    void (*deserialize)(void *, const char *, unsigned); } external_scanner;
  const TSStateId *primary_state_ids;
};
#define START_LEXER() bool result = false; bool skip = false; bool eof = false; int32_t lookahead; goto start; next_state: lexer->advance(lexer, skip); start: skip = false; lookahead = lexer->lookahead;
#define ADVANCE(s) { state = s; goto next_state; }
#define SKIP(s) { skip = true; state = s; goto next_state; }
#define ACCEPT_TOKEN(sym) result = true; lexer->result_symbol = sym; lexer->mark_end(lexer);
#define END_STATE() return result;
#define STATE(id) id
#define SMALL_STATE(id) ((id) - LARGE_STATE_COUNT)
#define ACTIONS(id) id
#define SHIFT(s) {{ .shift = { .type = TSParseActionTypeShift, .state = (s) } }}
#define REDUCE(sym, c, p, pid) {{ .reduce = { .type = TSParseActionTypeReduce, .symbol = sym, .child_count = c, .dynamic_precedence = p, .production_id = pid } }}
#define RECOVER() {{ .type = TSParseActionTypeRecover }}
#define ACCEPT_INPUT() {{ .type = TSParseActionTypeAccept }}
#endif
"#;

const MINI_PARSER_C: &str = r#"#include "tree_sitter/parser.h"

#define LANGUAGE_VERSION 14
#define STATE_COUNT 3
#define LARGE_STATE_COUNT 2
#define SYMBOL_COUNT 3
#define ALIAS_COUNT 0
#define TOKEN_COUNT 2
#define EXTERNAL_TOKEN_COUNT 0
#define FIELD_COUNT 0
#define MAX_ALIAS_SEQUENCE_LENGTH 1
#define PRODUCTION_ID_COUNT 1

enum ts_symbol_identifiers {
  sym_tok = 1,
  sym_root = 2,
};

static const char * const ts_symbol_names[] = {
  [ts_builtin_sym_end] = "end",
  [sym_tok] = "tok",
  [sym_root] = "root",
};

static const TSSymbol ts_symbol_map[] = {
  [ts_builtin_sym_end] = ts_builtin_sym_end,
  [sym_tok] = sym_tok,
  [sym_root] = sym_root,
};

static const TSSymbolMetadata ts_symbol_metadata[] = {
  [ts_builtin_sym_end] = { .visible = false, .named = true },
  [sym_tok] = { .visible = true, .named = true },
  [sym_root] = { .visible = true, .named = true },
};

static const TSSymbol ts_alias_sequences[PRODUCTION_ID_COUNT][MAX_ALIAS_SEQUENCE_LENGTH] = {
  [0] = {0},
};

static const uint16_t ts_non_terminal_alias_map[] = {
  0,
};

static const TSStateId ts_primary_state_ids[STATE_COUNT] = {
  [0] = 0,
  [1] = 1,
  [2] = 2,
};

static bool ts_lex(TSLexer *lexer, TSStateId state) {
  START_LEXER();
  eof = lexer->eof(lexer);
  switch (state) {
    case 0:
      if (eof) ADVANCE(1);
      if (lookahead == 'a') ADVANCE(2);
      END_STATE();
    case 1:
      ACCEPT_TOKEN(ts_builtin_sym_end);
      END_STATE();
    case 2:
      ACCEPT_TOKEN(sym_tok);
      END_STATE();
    default:
      return false;
  }
}

static const TSLexMode ts_lex_modes[STATE_COUNT] = {
  [0] = {.lex_state = 0},
  [1] = {.lex_state = 0},
  [2] = {.lex_state = 0},
};

static const uint16_t ts_parse_table[LARGE_STATE_COUNT][SYMBOL_COUNT] = {
  [STATE(0)] = {
    [ts_builtin_sym_end] = ACTIONS(1),
    [sym_tok] = ACTIONS(3),
  },
  [STATE(1)] = {
    [ts_builtin_sym_end] = ACTIONS(5),
  },
};

static const uint16_t ts_small_parse_table[] = {
  [0] = 1,
    ACTIONS(5), 1,
      ts_builtin_sym_end,
};

static const uint32_t ts_small_parse_table_map[] = {
  [SMALL_STATE(2)] = 0,
};

static const TSParseActionEntry ts_parse_actions[] = {
  [0] = {.entry = {.count = 0, .reusable = false}},
  [1] = {.entry = {.count = 1, .reusable = false}}, RECOVER(),
  [3] = {.entry = {.count = 1, .reusable = true}}, SHIFT(1),
  [5] = {.entry = {.count = 1, .reusable = true}}, ACCEPT_INPUT(),
};

#define TS_PUBLIC __attribute__((visibility("default")))

TS_PUBLIC const TSLanguage *tree_sitter_mini(void) {
  static const TSLanguage language = {
    .version = LANGUAGE_VERSION,
    .symbol_count = SYMBOL_COUNT,
    .alias_count = ALIAS_COUNT,
    .token_count = TOKEN_COUNT,
    .external_token_count = EXTERNAL_TOKEN_COUNT,
    .state_count = STATE_COUNT,
    .large_state_count = LARGE_STATE_COUNT,
    .production_id_count = PRODUCTION_ID_COUNT,
    .field_count = FIELD_COUNT,
    .max_alias_sequence_length = MAX_ALIAS_SEQUENCE_LENGTH,
    .parse_table = &ts_parse_table[0][0],
    .small_parse_table = ts_small_parse_table,
    .small_parse_table_map = ts_small_parse_table_map,
    .parse_actions = ts_parse_actions,
    .symbol_names = ts_symbol_names,
    .symbol_metadata = ts_symbol_metadata,
    .public_symbol_map = ts_symbol_map,
    .alias_map = ts_non_terminal_alias_map,
    .alias_sequences = &ts_alias_sequences[0][0],
    .lex_modes = ts_lex_modes,
    .lex_fn = ts_lex,
    .primary_state_ids = ts_primary_state_ids,
  };
  return &language;
}
"#;

const HARNESS_C: &str = r#"#include <stdio.h>
#include <string.h>
#include "tree_sitter/parser.h"
extern const TSLanguage *tree_sitter_mini(void);
extern int regular_helper(int x);
int main(void) {
  const TSLanguage *lang = tree_sitter_mini();
  if (!lang || lang->version != 14 || lang->symbol_count != 3) return 2;
  if (strcmp(lang->symbol_names[1], "tok") != 0) return 3;
  if (regular_helper(20) != 42) return 4;
  printf("OK:%u:%s:%d\n", lang->version, lang->symbol_names[1], regular_helper(20));
  return 0;
}
"#;

fn find_metal_tscc() -> Option<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let p = manifest_dir.join("../../tools/metal-tscc/build/metal-tscc");
    p.is_file().then_some(p)
}

#[test]
fn metal_tscc_default_on_lazy_starts_caches_in_depot_and_respects_opt_out() {
    let Some(metal_bin) = find_metal_tscc() else {
        eprintln!("skipping metal_tscc_integration: tools/metal-tscc/build/metal-tscc not built");
        return;
    };
    let whizzler_bin = PathBuf::from(env!("CARGO_BIN_EXE_whizzler"));
    let tmp = std::env::temp_dir()
        .canonicalize()
        .unwrap()
        .join(format!("wz-metal-tscc-it-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let home = tmp.join("home");
    let src_dir = tmp.join("proj/src");
    let hdr_dir = src_dir.join("tree_sitter");
    std::fs::create_dir_all(&hdr_dir).unwrap();
    std::fs::write(hdr_dir.join("parser.h"), MINI_PARSER_H).unwrap();
    std::fs::write(src_dir.join("parser.c"), MINI_PARSER_C).unwrap();
    std::fs::write(src_dir.join("helper.c"), "int regular_helper(int x) { return x * 2 + 2; }\n").unwrap();
    std::fs::write(src_dir.join("harness.c"), HARNESS_C).unwrap();

    // Prepare nativecc environment with WHIZZLER_CC_METAL UNSET (default-on on Apple Silicon!).
    let depot_root = home.join("store");
    whizzler_depot::claim_root_dir(&depot_root).unwrap();
    // Allow written files to quiesce for depot caching.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let depot = whizzler_depot::Depot::natives_at(&depot_root);
    let mut env = whizzler_conductor::envplan::child::ConductorEnv::inherit();
    env.remove("WHIZZLER_CC_METAL");
    env.set("WHIZZLER_HOME", home.as_os_str());
    env.set("WHIZZLER_CC_BUILTIN", "1");
    env.set("WHIZZLER_CC_METAL_BIN", metal_bin.as_os_str());
    env.set("WHIZZLER_EXPLAIN", "1");
    let session_log = tmp.join("session.log");
    env.set("__WHIZZLER_SESSION", session_log.as_os_str());

    let ctx = whizzler_conductor::seams::Ctx {
        voice: whizzler_conductor::voice::Voice::for_stderr(),
        knobs: whizzler_conductor::envplan::knobs::Knobs::read(&env),
        home: home.clone(),
        cwd: tmp.join("proj"),
        self_exe: whizzler_bin.clone(),
        toolchain_arg: None,
    };
    assert!(ctx.knobs.cc_metal, "cc_metal must default to on when WHIZZLER_CC_METAL is unset");
    whizzler_conductor::nativecc::prepare(&ctx, Some(&depot), &mut env);
    let sock_path = PathBuf::from(
        env.present_value("__WHIZZLER_CC_METAL_SOCK")
            .expect("prepare() must export __WHIZZLER_CC_METAL_SOCK by default on Apple Silicon"),
    );
    assert!(
        !sock_path.exists(),
        "daemon must start lazily on first parser.c, not eagerly during prepare()"
    );

    let cc_path = PathBuf::from(env.present_value("__WHIZZLER_NATIVE_WRAPPERS").unwrap()).join("cc");
    let run_cc = |run_env: &whizzler_conductor::envplan::child::ConductorEnv, args: &[&str]| {
        let mut cmd = Command::new(&cc_path);
        cmd.args(args).current_dir(tmp.join("proj"));
        run_env.apply(&mut cmd);
        let out = cmd.output().expect("spawn cc alias");
        assert!(
            out.status.success(),
            "cc {:?} failed: stderr={}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };

    // 1. Regular C file (helper.c) -> compiles via clang and does NOT spawn metal-tscc daemon!
    run_cc(&env, &["-O0", "-fPIC", "-c", "src/helper.c", "-o", "helper.o"]);
    assert!(tmp.join("proj/helper.o").is_file());
    assert!(
        !sock_path.exists(),
        "regular non-tree-sitter C compile must not spawn the metal-tscc daemon"
    );

    // 2. Cold miss on parser.c -> lazily spawns metal-tscc daemon, compiles on Metal GPU & shelves in depot!
    run_cc(&env, &["-O0", "-fPIC", "-Isrc", "-std=c11", "-c", "src/parser.c", "-o", "parser1.o"]);
    assert!(tmp.join("proj/parser1.o").is_file());
    assert!(sock_path.exists(), "parser.c miss must lazily start the metal-tscc daemon");

    // 3. Second compile of parser.c -> depot cache hit!
    run_cc(&env, &["-O0", "-fPIC", "-Isrc", "-std=c11", "-c", "src/parser.c", "-o", "parser2.o"]);
    assert_eq!(
        std::fs::read(tmp.join("proj/parser1.o")).unwrap(),
        std::fs::read(tmp.join("proj/parser2.o")).unwrap(),
        "depot cache hit must reproduce identical object bytes"
    );

    // 4. Link metal-tscc's parser1.o + clang's helper.o + harness.c and execute!
    let exe_out = tmp.join("proj/mini_test");
    let link = Command::new("/usr/bin/clang")
        .args([
            "-Isrc",
            "src/harness.c",
            "parser1.o",
            "helper.o",
            "-o",
            exe_out.to_str().unwrap(),
        ])
        .current_dir(tmp.join("proj"))
        .output()
        .expect("link mini_test");
    assert!(
        link.status.success(),
        "link failed: {}",
        String::from_utf8_lossy(&link.stderr)
    );
    let run_out = Command::new(&exe_out).output().expect("run mini_test");
    assert!(run_out.status.success());
    assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "OK:14:tok:42");

    // Verify session explain log recorded BOTH the Metal GPU hit (miss #1) AND the depot cache hit (run #2)!
    let log_text = std::fs::read_to_string(&session_log).unwrap_or_default();
    assert!(
        log_text.contains("metal-tscc GPU hit"),
        "expected metal-tscc GPU hit in session log, got:\n{log_text}"
    );
    assert!(
        log_text.contains("cc\thit\tsrc/parser.c"),
        "expected depot cache hit on 2nd parser.c compile, got:\n{log_text}"
    );

    // 5. `whizzler pool shutdown` cleanly stops the metal-tscc daemon!
    let shutdown = Command::new(&whizzler_bin)
        .args(["pool", "shutdown"])
        .env("WHIZZLER_HOME", &home)
        .output()
        .expect("whizzler pool shutdown");
    assert!(shutdown.status.success());
    let mut gone = false;
    for _ in 0..30 {
        if !sock_path.exists() {
            gone = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(gone, "metal-tscc socket {} should be removed on pool shutdown", sock_path.display());

    // 6. Opt-out (`WHIZZLER_CC_METAL=0`) must NOT export socket, must NOT start daemon,
    // and must miss the Metal depot key & compile with clang cleanly!
    let mut env_off = whizzler_conductor::envplan::child::ConductorEnv::inherit();
    env_off.set("WHIZZLER_HOME", home.as_os_str());
    env_off.set("WHIZZLER_CC_BUILTIN", "1");
    env_off.set("WHIZZLER_CC_METAL", "0");
    env_off.set("WHIZZLER_CC_METAL_BIN", metal_bin.as_os_str());
    env_off.set("WHIZZLER_EXPLAIN", "1");
    let session_off = tmp.join("session_off.log");
    env_off.set("__WHIZZLER_SESSION", session_off.as_os_str());
    let ctx_off = whizzler_conductor::seams::Ctx {
        voice: whizzler_conductor::voice::Voice::for_stderr(),
        knobs: whizzler_conductor::envplan::knobs::Knobs::read(&env_off),
        home: home.clone(),
        cwd: tmp.join("proj"),
        self_exe: whizzler_bin.clone(),
        toolchain_arg: None,
    };
    assert!(!ctx_off.knobs.cc_metal, "WHIZZLER_CC_METAL=0 must disable cc_metal");
    whizzler_conductor::nativecc::prepare(&ctx_off, Some(&depot), &mut env_off);
    assert!(
        env_off.present_value("__WHIZZLER_CC_METAL_SOCK").is_none(),
        "prepare() must not export __WHIZZLER_CC_METAL_SOCK when WHIZZLER_CC_METAL=0"
    );
    run_cc(&env_off, &["-O0", "-fPIC", "-Isrc", "-std=c11", "-c", "src/parser.c", "-o", "parser_clang.o"]);
    assert!(tmp.join("proj/parser_clang.o").is_file());
    assert!(!sock_path.exists(), "WHIZZLER_CC_METAL=0 must not start the metal-tscc daemon");
    let off_log = std::fs::read_to_string(&session_off).unwrap_or_default();
    assert!(
        !off_log.contains("metal-tscc GPU hit"),
        "WHIZZLER_CC_METAL=0 must not use metal-tscc, got:\n{off_log}"
    );
    assert!(
        off_log.contains("cc\tmiss\tsrc/parser.c"),
        "WHIZZLER_CC_METAL=0 must use a distinct depot key and compile fresh with clang, got:\n{off_log}"
    );
    let exe_off = tmp.join("proj/mini_test_off");
    let link_off = Command::new("/usr/bin/clang")
        .args(["-Isrc", "src/harness.c", "parser_clang.o", "helper.o", "-o", exe_off.to_str().unwrap()])
        .current_dir(tmp.join("proj"))
        .output()
        .expect("link mini_test_off");
    assert!(link_off.status.success());
    let out_off = Command::new(&exe_off).output().expect("run mini_test_off");
    assert!(out_off.status.success());
    assert_eq!(String::from_utf8_lossy(&out_off.stdout).trim(), "OK:14:tok:42");

    let _ = std::fs::remove_dir_all(&tmp);
}
